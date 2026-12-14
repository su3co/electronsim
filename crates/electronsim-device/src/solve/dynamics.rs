//! Charge storage in each finite volume. Positive particle flux leaves a box,
//! so dN/dt enters both continuity equations with a positive sign. Donor
//! electrons and acceptor holes participate when the dopant charge changes.
use super::*;
pub mod noise;
use anyhow::ensure;
use num_complex::Complex64 as Complex;
use std::f64::consts::TAU;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransientControls {
    /// Time held at each requested voltage after the initial DC bias, seconds.
    pub duration: f64,
    /// Local error tolerance in volts.
    pub tolerance: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Spectrum {
    pub frequency: f64,
    #[serde(skip_serializing_if="Option::is_none")]
    pub noise: Option<noise::Noise>,
    pub y: Vec<Vec<Complex>>,
    /// Gauss-law electrode charge divided by the applied small-signal voltage.
    pub charge_response: Vec<Vec<Complex>>,
}

pub fn cutoff(spectrum: &[Spectrum], gate: usize, drain: usize) -> Option<f64> {
    let gain = |s: &Spectrum| (s.y[drain][gate].norm()/s.y[gate][gate].norm()).ln();
    for pair in spectrum.windows(2) {
        let (a,b) = (gain(&pair[0]), gain(&pair[1]));
        if a.is_finite() && b.is_finite() && a >= 0.0 && b <= 0.0 && a > b {
            return Some((pair[0].frequency.ln()+a/(a-b)*(pair[1].frequency/pair[0].frequency).ln()).exp());
        }
    }
    None
}

fn softplus(x: f64) -> f64 { x.max(0.0) + (-x.abs()).exp().ln_1p() }

// exp(a)-exp(b), with both divided by exp(scale). This retains a tiny
// density change even when the absolute density would underflow.
fn difference(a: f64, b: f64, scale: f64) -> f64 {
    if a == b { return 0.0; }
    if a > b { -(a-scale).exp()*(b-a).exp_m1() }
    else { (b-scale).exp()*(a-b).exp_m1() }
}

#[derive(Clone, Copy, Default)]
struct Population {
    free: f64,            // log number of carriers in this box
    slope: f64,           // log dN/d(signed potential)
    dopant: f64,          // log number of incompletely ionized dopants
    z: f64,               // bound fraction = logistic(z)
    dopant_slope: f64,
    // Separate histories for states with the shared and the edge-band time.
    trap: [f64;2],
    trap_slope: [f64;2],  // log equilibrium derivatives
}

impl Population {
    fn scale(&self, rate: f64) -> f64 {
        self.slope.max(self.dopant_slope).max(self.trap_slope[0]).max(self.trap_slope[1]) + rate.ln()
    }

    fn trap_response(&self, factors:[Complex;2], scale:f64) -> Complex {
        (0..2).map(|j| factors[j]*(self.trap_slope[j]-scale).exp()).sum()
    }

    fn trap_change(&self, old:&Self) -> f64 {
        (self.trap[0]-old.trap[0])+(self.trap[1]-old.trap[1])
    }

    fn derivative(&self, scale: f64) -> f64 {
        (self.slope-scale).exp() + (self.dopant_slope-scale).exp()
    }

    fn change(&self, previous: &Self, scale: f64) -> f64 {
        let free = difference(self.free, previous.free, scale);
        if self.z == previous.z || self.dopant == f64::NEG_INFINITY { return free; }
        // logistic(b)-logistic(a) = logistic(b) logistic(-a) [1-exp(a-b)] for b >= a.
        let (hi,lo) = (self.z.max(previous.z),self.z.min(previous.z));
        let bound = (self.dopant-softplus(-hi)-softplus(lo)-scale).exp() * -(lo-hi).exp_m1();
        free + (self.z-previous.z).signum()*bound
    }
}

type Populations = Vec<[Population;2]>;

impl Simulation {
    fn dynamic_copy(&self) -> Result<Self> {
        ensure!(self.device.z.is_empty(), VOLUME_ANALYSES);
        ensure!(self.heat.is_none(), "dynamic transport requires an isothermal operating point");
        ensure!(!self.material.physics.quantum, "dynamic transport currently requires classical carrier statistics without quantum confinement");
        let mut sim = Self::build(self.device.clone(), self.material.clone(), self.controls.clone(), true)?;
        sim.state = self.state.clone();
        sim.bias = self.bias.clone();
        sim.refresh_mobility();
        Ok(sim)
    }

    fn trap_times(&self) -> [[f64;2];2] {
        let t=self.material.physics.interface_traps.unwrap_or_default();
        [t.acceptor,t.donor].map(|b| [t.time_constant,b.edge_time_constant.unwrap_or(t.time_constant)])
    }

    fn populations(&self) -> Populations {
        let m = &self.material;
        (0..self.device.nodes()).map(|i| [0,1].map(|c| {
            if !self.geometry.semi[i] { return Population::default(); }
            let energy = if c == 0 { self.state.psi[i]-self.state.phi[c][i] } else { self.state.phi[c][i]-self.state.psi[i]-m.gap };
            let eta = energy/m.vt;
            let (l,d,_) = m.all[c].eval(eta);
            let area = self.geometry.area[i];
            let free = m.ln_states[c]+l+area.ln();
            let kind = if c == 0 { Carrier::Electron } else { Carrier::Hole };
            let dopant = if self.level[c][i].is_nan() { f64::NEG_INFINITY } else {
                (area * if c == 0 { self.device.donors[i] } else { self.device.acceptors[i] }).ln()
            };
            let z = if dopant.is_finite() { eta+self.level[c][i]+m.ln_degeneracy(kind) } else { 0.0 };
            let mut trap = [0.;2];
            let mut trap_slope = [f64::NEG_INFINITY;2];
            if let Some(traps) = m.physics.interface_traps.filter(|_|self.geometry.interface_length[i]>0.) {
                let mut band = if c==0 { traps.acceptor } else { traps.donor };
                let face=self.geometry.interface_length[i];
                if band.edge_time_constant.is_some() {
                    let (count,slope)=band.edge_occupation(energy,m.vt,m.gap);
                    trap[1]=count*face;
                    trap_slope[1]=slope+face.ln();
                    band.edge=0.;
                }
                let shared=band.occupied(Dual::var(energy,0),m.vt,m.gap)*face;
                trap[0]=shared.v;
                trap_slope[0]=shared.d[0].ln();
            }
            Population { free, slope:free+(d/m.vt).ln(), z, dopant,
                dopant_slope:dopant-softplus(z)-softplus(-z)-m.vt.ln(), trap, trap_slope }
        })).collect()
    }

    fn time_scales(&self, tops: &mut [Vec<f64>;2], pop: &Populations, rate: f64) {
        for c in 0..2 {
            if !self.solved[c] { continue; }
            for (i,p) in pop.iter().enumerate() {
                if self.phi_index[i] != NONE {
                    tops[c][i] = tops[c][i].max(p[c].scale(rate));
                }
            }
        }
    }

    // Terminal particle current and charge exchanged by a held carrier.
    // The coefficients multiply voltage differences, preserving common mode.
    fn current_tangent(&self, pop:&Populations, iw:Complex, trap_factor:[[Complex;2];2], mut add:impl FnMut(usize,usize,usize,Complex)) {
        let unit = Q*self.device.width;
        for e in &self.geometry.edges {
            let (a,b) = (self.contact_of[e.a],self.contact_of[e.b]);
            if a==b || e.c_semi<=0.0 { continue; }
            for c in 0..2 {
                if !self.solved[c] { continue; }
                let (ln,m) = self.flux(c,e);
                let cols = [self.columns[e.a][0],self.columns[e.b][0],self.columns[e.a][c+1],self.columns[e.b][c+1]];
                let sign = if c==0 {-1.} else {1.};
                let mut stamp = |col,derivative| {
                    let amps = Complex::from(sign*unit*(ln.v.exp()*derivative));
                    if a!=NONE { add(a,col,cols[0],amps); }
                    if b!=NONE { add(b,col,cols[0],-amps); }
                };
                for (j,col) in cols.iter().enumerate() { stamp(*col,ln.d[j]*m.v+m.d[j]); }
                self.mobility_derivatives(e,c,m.v,stamp);
            }
        }
        // A carrier held in equilibrium throughout the device exchanges
        // its charge directly with the selected reservoir.
        for (i,p) in pop.iter().enumerate().filter(|(i,_)| self.phi_index[*i]!=NONE) {
            for c in 0..2 {
                if !self.solved[c] {
                    add(self.reference[c],self.columns[i][0],self.columns[i][c+1], -iw*unit*(p[c].derivative(0.)+p[c].trap_response(trap_factor[c],0.)));
                }
            }
        }
    }

    /// The complex short-circuit terminal admittance for frequencies in Hz.
    pub fn admittance(&self, frequencies: &[f64]) -> Result<Vec<Spectrum>> {
        ensure!(frequencies.iter().all(|f| f.is_finite() && *f>0.0) && frequencies.windows(2).all(|f| f[1]>f[0]),
            "frequencies must be positive, finite and strictly increasing");
        let mut sim = self.dynamic_copy()?;
        let pop = sim.populations();
        let (_, steady_scale) = sim.coupled_equations(false,None);
        let mut symbolic=None;
        frequencies.iter().map(|&frequency| {
            let w = TAU*frequency;
            let iw = Complex::new(0.0,w);
            let trap_factor = sim.trap_times().map(|times| times.map(|tau| 1.0/(1.0+iw*tau)));
            let mut scales = steady_scale.clone();
            sim.time_scales(&mut scales,&pop,w);
            let mut re = sim.small_signal();
            let mut im = sim.small_signal();
            sim.assemble(true,Some(&scales),Some(&mut re));
            for (i,p) in pop.iter().enumerate().filter(|(i,_)| sim.phi_index[*i]!=NONE) {
                let cols = sim.columns[i];
                for c in 0..2 {
                    let sign = if c==0 {1.0} else {-1.0};
                    let mut pair = |row, v: Complex| {
                        re.add(row,cols[0],v.re); re.add(row,cols[c+1],-v.re);
                        im.add(row,cols[0],v.im); im.add(row,cols[c+1],-v.im);
                    };
                    if sim.psi_index[i]!=NONE {
                        pair(cols[0], Q/sim.diagonal[i]*p[c].trap_response(trap_factor[c].map(|f| f-1.),0.));
                    }
                    if sim.solved[c] {
                        let scale = scales[c][i]-w.ln();
                        pair(cols[c+1], Complex::i()*sign*(p[c].derivative(scale) + p[c].trap_response(trap_factor[c],scale)));
                    }
                }
            }
            let n = re.matrix.pattern.n;
            let mut pattern = re.matrix.pattern.clone();
            let mut values: Vec<Complex> = re.matrix.values.iter().map(|&v| v.into()).collect();
            for (k,&(r,c)) in im.matrix.pattern.entries.iter().enumerate() {
                let index = pattern.slot(r as usize,c as usize);
                if index==values.len() { values.push(Complex::default()); }
                values[index].im += im.matrix.values[k];
            }
            let count = sim.bias.len();
            let mut result = Spectrum { frequency, noise:None, y:vec![vec![Complex::default();count];count],
                charge_response:vec![vec![Complex::default();count];count] };
            // The admittance and its balanced noise adjoint share the same
            // sparsity. Reuse storage and ordering across the sweep, checking
            // the slot order before reusing a previous symbolic analysis.
            if symbolic.as_ref().is_none_or(|(entries,_)| *entries!=pattern.entries) {
                symbolic=Some((pattern.entries.clone(),General::new(&pattern,false)?));
            }
            let lu=&mut symbolic.as_mut().unwrap().1;
            if n>0 { lu.factor_unchecked(&values).map_err(|_| anyhow::anyhow!("singular AC system at {frequency} Hz"))?; }
            let mut current = Vec::new();
            sim.current_tangent(&pop,iw,trap_factor,|k,a,b,v| current.push((k,a,b,v)));
            for drive in 0..count {
                let mut x: Vec<_> = re.rhs[drive].iter().zip(&im.rhs[drive]).map(|(&r,&i)| Complex::new(r,i)).collect();
                if n>0 { lu.solve(&mut x,false); }
                ensure!(x.iter().all(|v| v.is_finite()),"nonfinite AC response at {frequency} Hz");
                let part = |imag: bool| {
                    let v: Vec<_> = x.iter().map(|v| if imag {v.im} else {v.re}).collect();
                    sim.gauss_charges(Some((&v,&re.lift,if imag {NONE} else {drive})))
                };
                for (k,(r,i)) in part(false).into_iter().zip(part(true)).enumerate() {
                    result.charge_response[k][drive] = Complex::new(r,i);
                    result.y[k][drive] = iw*Complex::new(r,i);
                }
                let drop = |a:usize,b:usize| {
                    let base = i32::from(re.lift[a]==drive)-i32::from(re.lift[b]==drive);
                    x.get(a).copied().unwrap_or_default()-x.get(b).copied().unwrap_or_default()+base as f64
                };
                for &(k,a,b,v) in &current {
                    result.y[k][drive] += v*drop(a,b);
                }
            }
            if let Some(settings) = &sim.controls.noise {
                result.noise = Some(sim.terminal_noise(settings,&result,&pattern,lu,&values,&current,&scales,&pop)?);
            }
            Ok(result)
        }).collect()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TimePoint {
    pub time: f64,
    pub bias: Vec<f64>,
    pub charge: Vec<f64>,
    pub current: Vec<f64>,
    pub transferred: Vec<f64>,
}

struct History {
    state: State,
    pop: Populations,
    charge: Vec<f64>,
    // Integral of the ohmic current over the latest accepted step.
    injection: Vec<f64>,
    transferred: Vec<f64>,
    h: f64,
}

// Variable-step BDF2 differentiates differences of consecutive counts.
// The first interval of each voltage plateau starts with backward Euler.
#[derive(Clone, Copy)]
struct Bdf<'a> {
    old: &'a History,
    older: &'a History,
    rate: f64,
    memory: f64,
}

impl Simulation {
    fn time_step(&mut self, old: &History, older: Option<&History>, h: f64, bias: &[f64]) -> Result<(History,Vec<f64>)> {
        let ratio = if older.is_some() { h/old.h } else { 0.0 };
        let rate = (1.0+2.0*ratio)/((1.0+ratio)*h);
        let memory = ratio*ratio/(1.0+2.0*ratio);
        let bdf = Bdf { old, older:older.unwrap_or(old), rate, memory };
        self.state.clone_from(&old.state);
        self.bias.clone_from_slice(bias);
        self.hold_contacts();

        let mut polished = false;
        for _ in 0..self.controls.max_iterations.min(80) {
            let mut pop = self.populations();
            let (_,mut scales) = self.coupled_equations(false,None);
            self.time_scales(&mut scales,&pop,rate);
            self.time_scales(&mut scales,&old.pop,rate);
            self.time_scales(&mut scales,&bdf.older.pop,rate);
            let mut ac = self.small_signal();
            let (mut residual,_) = self.assemble(true,Some(&scales),Some(&mut ac));
            self.store_charge(bdf,&scales,&mut pop,&mut ac,&mut residual);
            residual.iter_mut().for_each(|v| *v = -*v);
            if !residual.is_empty() { ac.matrix.solve(&mut residual)?; }
            let max = residual.iter().fold(0.0f64, |a,v| a.max(v.abs()));
            // The terminal flux at a conducting reservoir can be more sensitive
            // to roundoff than the internal potentials. Resolve its last update.
            if max < self.controls.tolerance*self.material.vt && (polished || max==0.) {
                return Ok(self.time_contacts(pop,bdf,h,bias));
            }
            polished = max < self.controls.tolerance*self.material.vt;
            // Bound a Newton update of log density before exponentiation.
            let mut change = 0.0f64;
            for (i,cols) in self.columns.iter().enumerate().filter(|(i,_)| self.geometry.semi[*i]) {
                let d = |k:usize| residual.get(cols[k]).copied().unwrap_or(0.0);
                for c in 0..2 {
                    let slope = pop[i][c].slope-pop[i][c].free;
                    change = change.max((d(0)-d(c+1)).abs()*slope.exp());
                }
            }
            let step = (3.0/change).min(1.0);
            for (i,col) in self.columns.iter().enumerate() {
                if let Some(v) = residual.get(col[0]) { self.state.psi[i] += step*v; }
                for c in 0..2 {
                    if let Some(v) = residual.get(col[c+1]) { self.state.phi[c][i] += step*v; }
                }
            }
        }
        bail!("transient Newton iteration did not converge")
    }

    fn store_charge(&self, b:Bdf, scales:&[Vec<f64>;2], pop:&mut Populations, ac:&mut SmallSignal, r:&mut [f64]) {
        let factor=self.trap_times().map(|times| times.map(|tau| 1./(1.+tau*b.rate)));
        for (i,pair) in pop.iter_mut().enumerate().filter(|(i,_)| self.phi_index[*i]!=NONE) {
            let cols = self.columns[i];
            for (c,p) in pair.iter_mut().enumerate() {
                let sign = if c==0 {1.0} else {-1.0};
                let (old,older) = (&b.old.pop[i][c],&b.older.pop[i][c]);
                let mut correction=0.;
                let mut trap_rate=0.;
                let mut poisson_slope=0.;
                let mut storage_slope=0.;
                let scale=if self.solved[c] { scales[c][i]-b.rate.ln() } else { 0. };
                for j in 0..2 {
                    let history=old.trap[j]+b.memory*(old.trap[j]-older.trap[j]);
                    let equilibrium=p.trap[j];
                    let f=factor[c][j];
                    let dt=f*(equilibrium-history);
                    p.trap[j]=history+dt;
                    correction+=p.trap[j]-equilibrium;
                    poisson_slope+=(f-1.)*p.trap_slope[j].exp();
                    if self.solved[c] {
                        if dt!=0. { trap_rate+=dt.signum()*(dt.abs().ln()-scale).exp(); }
                        storage_slope+=f*(p.trap_slope[j]-scale).exp();
                    }
                }
                let k=self.psi_index[i];
                if k!=NONE {
                    let q=Q/self.diagonal[i];
                    r[k]+=sign*q*correction;
                    let d=q*poisson_slope;
                    ac.add(k,cols[0],d); ac.add(k,cols[c+1],-d);
                }
                if self.solved[c] {
                    let k=cols[c+1];
                    r[k]+=p.change(old,scale)-b.memory*old.change(older,scale)+trap_rate;
                    let d=sign*(p.derivative(scale)+storage_slope);
                    ac.add(k,cols[0],d); ac.add(k,cols[c+1],-d);
                }
            }
        }
    }

    fn time_contacts(&self, pop: Populations, b:Bdf, h:f64, bias:&[f64]) -> (History,Vec<f64>) {
        let unit = Q*self.device.width;
        let charge = self.contact_charges();
        let mut faradaic = vec![0.0; bias.len()];
        for e in self.geometry.edges.iter().filter(|e| e.c_semi>0.0 && self.contact_of[e.a]!=self.contact_of[e.b]) {
            for c in 0..2 {
                if !self.solved[c] { continue; }
                let (ln,m) = self.flux(c,e);
                let amp = unit*ln.v.exp()*m.v*if c==0 {-1.0} else {1.0};
                if self.contact_of[e.a]!=NONE { faradaic[self.contact_of[e.a]] += amp; }
                if self.contact_of[e.b]!=NONE { faradaic[self.contact_of[e.b]] -= amp; }
            }
        }
        let mut injection = faradaic.iter().zip(&b.old.injection).map(|(i,q)| i/b.rate+b.memory*q).collect::<Vec<_>>();
        for (i,pair) in pop.iter().enumerate().filter(|(i,_)| self.phi_index[*i]!=NONE) {
            for (c,p) in pair.iter().enumerate() {
                if !self.solved[c] {
                    let old = &b.old.pop[i][c];
                    let delta = unit*if c==0 {-1.0} else {1.0}*(p.change(old,0.0)+p.trap_change(old));
                    // This reservoir exchanges only the change in its carrier population.
                    injection[self.reference[c]] += delta;
                    if b.memory!=0.0 {
                        let older = &b.older.pop[i][c];
                        injection[self.reference[c]] -= b.memory*unit*if c==0 {-1.0} else {1.0}*(old.change(older,0.0)+old.trap_change(older));
                    }
                }
            }
        }
        let mut transferred = b.old.transferred.clone();
        let current = (0..bias.len()).map(|k| {
            let delta = charge[k]-b.old.charge[k]+injection[k];
            transferred[k] += delta;
            b.rate*(delta-b.memory*(b.old.charge[k]-b.older.charge[k]+b.old.injection[k]))
        }).collect();
        (History { state:self.state.clone(), pop, charge, injection, transferred, h },current)
    }

    /// Ideal voltage steps following an initial DC operating point. Accepted
    /// steps include the displacement impulse of an abrupt voltage change.
    pub fn transient(&self, levels:&[Vec<f64>], controls:&TransientControls) -> Result<Vec<TimePoint>> {
        ensure!(controls.duration.is_finite() && controls.duration>0.0 && controls.tolerance.is_finite() && controls.tolerance>0.0,
            "transient duration and voltage error tolerance must be positive and finite");
        let mut sim = self.dynamic_copy()?;
        let zeros = vec![0.0; self.bias.len()];
        let mut old = History { state:sim.state.clone(),pop:sim.populations(),charge:sim.contact_charges(),h:0.,injection:zeros.clone(),transferred:zeros.clone() };
        let mut time = 0.0;
        let mut trace = vec![TimePoint { time,bias:sim.bias.clone(),charge:old.charge.clone(),current:self.terminals().iter().map(|t|t.current).collect(),transferred:zeros }];
        for bias in levels {
            ensure!(bias.len()==self.bias.len() && bias.iter().all(|v| v.is_finite()),"invalid transient bias");
            let end = time+controls.duration;
            ensure!(end.is_finite() && end>time,"transient end time is outside floating-point resolution");
            let mut older = None;
            // An ideal voltage edge can excite fast dielectric and diffusion
            // modes even when the requested hold spans many decades longer.
            let mut h = controls.duration/16.0;
            for e in sim.geometry.edges.iter().filter(|e| e.c_semi>0.) {
                for c in 0..2 {
                    if sim.solved[c] {
                        let diffusion_time = e.len*e.len*(sim.bulk_rate[e.a][c]+sim.bulk_rate[e.b][c])/(2.*sim.material.vt);
                        h = h.min(diffusion_time);
                    }
                }
            }
            for tau in sim.trap_times().into_iter().flatten().filter(|&t| t>0.) {
                h = h.min(tau/8.);
            }
            // At a later event the earliest representable output is one ulp away.
            h = h.max(time.next_up()-time);
            let mut retries = 0;
            while time < end {
                h = h.min(end-time);
                ensure!(time+h>time,"transient step is below floating-point resolution at {time} s");
                let attempt = (|| -> Result<_> {
                    let full = sim.time_step(&old,older.as_ref(),h,bias)?;
                    let (half,_) = sim.time_step(&old,older.as_ref(),h/2.,bias)?;
                    let (fine,_) = sim.time_step(&half,Some(&old),h/2.,bias)?;
                    let a = &full.0.state;
                    let b = &fine.state;
                    let error = a.psi.iter().zip(&b.psi).chain(a.phi.iter().flatten().zip(b.phi.iter().flatten()))
                        .map(|(a,b)| (a-b).abs()).fold(0.0,f64::max);
                    ensure!(error<=controls.tolerance,"local potential error {error} V");
                    Ok((full,error))
                })();
                match attempt {
                    Ok(((next,current),error)) => {
                        retries = 0;
                        time += h;
                        trace.push(TimePoint { time,bias:bias.clone(),charge:next.charge.clone(),current,transferred:next.transferred.clone() });
                        older = Some(std::mem::replace(&mut old,next));
                        h *= (0.9*(controls.tolerance/error).cbrt()).clamp(0.6,2.0);
                    }
                    Err(e) => {
                        h *= 0.5;
                        retries += 1;
                        if retries>60 || time+h==time { return Err(e.context(format!("transient at {time} s"))); }
                    }
                }
            }
        }
        Ok(trace)
    }
}
