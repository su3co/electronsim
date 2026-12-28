//! Charge storage in each finite volume. Positive particle flux leaves a box,
//! so dN/dt enters both continuity equations with a positive sign. Donor
//! electrons and acceptor holes participate when the dopant charge changes.
use super::*;
pub mod noise;
mod ac;
mod supply;
pub mod probes;
use std::collections::BTreeMap;

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hold {
    pub duration:f64,
    #[serde(default)] pub ramp:bool,
    #[serde(default)] pub bias:BTreeMap<String,f64>,
    #[serde(default)] pub floating:Vec<String>,
}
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
    pub optical_response:Option<Vec<Complex>>,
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

#[derive(Clone, Copy, Default)]
struct Population {
    occupation: f64,      // log occupation before the volume and density-of-states factors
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

    fn trap_change(&self, old:&Self) -> f64 {
        (self.trap[0]-old.trap[0])+(self.trap[1]-old.trap[1])
    }

    fn derivative(&self, scale: f64) -> f64 {
        (self.slope-scale).exp() + (self.dopant_slope-scale).exp()
    }

    fn change(&self, previous: &Self, scale: f64) -> f64 {
        // Subtract the logarithms before adding the common box volume. Small
        // changes must be independent of the units or the extrusion width.
        let diff=self.occupation-previous.occupation;
        let free=if diff>0. {-(self.free-scale).exp()*(-diff).exp_m1()}
            else if diff<0. {(previous.free-scale).exp()*diff.exp_m1()} else {0.};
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
        ensure!(self.heat.is_none(), "dynamic transport requires an isothermal operating point");
        ensure!(!self.material.physics.quantum, "dynamic transport currently requires classical carrier statistics without quantum confinement");
        // A single-reservoir device can acquire new dynamic carrier unknowns.
        // Complex AC uses CPU LU. A real transient attaches its selected
        // backend to the completed dynamic topology.
        let mut controls=self.controls.clone();
        controls.device="cpu".into();
        let mut sim = Self::build(self.device.clone(), self.material.clone(), controls, true,self.surfaces.clone())?;
        sim.state = self.state.clone();
        sim.bias = self.bias.clone();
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
            Population { occupation:l, free, slope:free+(d/m.vt).ln(), z, dopant,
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

    // Physical KCL stamps. A term carries coefficient * (Va - Vb) from
    // receiving row u to row v. Use differences even for the modulation of
    // a nonzero drift current, so a common mode drops out on each edge.
    fn ac_network(&self,pop:&Populations,iw:Complex,traps:[[Complex;2];2]) -> ac::Network {
        let width=self.device.width;
        let unit=(Q*width).ln();
        let mut net=ac::Network::new(self.coupled.pattern.n,self.bias.len());
        for e in &self.geometry.edges {
            let (a,b)=(self.columns[e.a],self.columns[e.b]);
            net.add(a[0],b[0],a[0],b[0],iw,(width*e.c_eps).ln());
            if e.c_semi<=0. {continue;}
            for c in 0..2 {
                if !self.solved[c] {continue;}
                let (ln,m)=self.flux(c,e);
                let sign=if c==0 {-1.} else {1.};
                let scale=ln.v+unit;
                let d=|j:usize|sign*(m.d[j]+m.v*ln.d[j]);
                let (fa,fb)=(a[c+1],b[c+1]);
                net.add(fa,fb,fa,fb,Complex::from(-(d(1)+d(3))),scale);
                if m.v!=0. {
                    net.add(fa,fb,a[0],fa,Complex::from(d(0)),scale);
                    net.add(fa,fb,b[0],fb,Complex::from(d(1)),scale);
                    self.mobility_derivatives(e,c,m.v,|col,value| {
                        if col!=NONE {net.add(fa,fb,col,fa,Complex::from(sign*value),scale);}
                    });
                }
            }
        }
        for (i,pair) in pop.iter().enumerate().filter(|(i,_)|self.geometry.semi[*i]) {
            let cols=self.columns[i];
            for c in 0..2 {
                let p=&pair[c];
                for (coef,log) in [(iw,p.slope),(iw,p.dopant_slope),(iw*traps[c][0],p.trap_slope[0]),(iw*traps[c][1],p.trap_slope[1])] {
                    net.add(cols[0],cols[c+1],cols[0],cols[c+1],coef,unit+log);
                }
            }
            if self.recombines() && self.phi_index[i]!=NONE {
                let (ln,m)=self.recombination(i);
                let scale=ln.v+unit;
                let d=|j:usize| -(m.d[j]+m.v*ln.d[j]);
                net.add(cols[1],cols[2],cols[0],cols[1],Complex::from(d(0)),scale);
                net.add(cols[1],cols[2],cols[1],cols[2],Complex::from(-d(2)),scale);
            }
        }
        net
    }

    /// The complex short-circuit terminal admittance for frequencies in Hz.
    pub fn admittance(&self, frequencies: &[f64]) -> Result<Vec<Spectrum>> {
        Ok(self.profiled_admittance(frequencies)?.0)
    }

    pub(crate) fn profiled_admittance(&self,frequencies:&[f64]) -> Result<(Vec<Spectrum>,f64,f64)> {
        self.check_selected_device()?;
        ensure!(frequencies.iter().all(|f| f.is_finite() && *f>0.0) && frequencies.windows(2).all(|f| f[1]>f[0]),
            "frequencies must be positive, finite and strictly increasing");
        let start=std::time::Instant::now();
        let (spectrum,noise_seconds)=self.dynamic_copy()?.linear_spectrum(frequencies)?;
        Ok((spectrum,start.elapsed().as_secs_f64()-noise_seconds,noise_seconds))
    }

    // A calibrated point has already returned its DC observables. Release
    // the real factors before allocating the complex factors on its fine mesh.
    pub(crate) fn into_admittance(self,frequencies:&[f64]) -> Result<Vec<Spectrum>> {
        let dynamic=self.dynamic_copy()?;
        drop(self);
        Ok(dynamic.linear_spectrum(frequencies)?.0)
    }

    // With all carrier reservoirs at one voltage the exact isothermal
    // DC Fermi levels are constant, including under a biased oxide gate.
    // Newton roundoff in those levels would stamp spurious drift sources.
    fn hold_equilibrium(&mut self) -> Option<f64> {
        let mut reservoirs=self.device.contacts.iter().zip(&self.bias)
            .filter(|(c,_)|c.barrier.is_none()).map(|(_,v)|*v);
        let equilibrium=reservoirs.next().filter(|v|(self.log_pairs.is_empty() || !self.log_light.is_finite()) && reservoirs.all(|w|w==*v) &&
            (0..2).all(|c|self.solved[c] || self.bias[self.reference[c]]==*v));
        if let Some(v)=equilibrium {for phi in &mut self.state.phi {phi.fill(v);}}
        equilibrium
    }

    fn linear_spectrum(mut self,frequencies:&[f64]) -> Result<(Vec<Spectrum>,f64)> {
        let equilibrium=self.hold_equilibrium();
        self.refresh_mobility();
        let mut noise_seconds=0.;
        let pop = self.populations();
        let n=self.coupled.pattern.n;
        let count=self.bias.len();
        let mut lift=vec![NONE;n];
        for (k,region) in self.region.iter().enumerate() {
            for &i in region {
                let majority=usize::from(self.device.donors[i]<self.device.acceptors[i]);
                let c=self.columns[i][majority+1];
                if c<n {lift[c]=k;}
            }
        }
        lift.extend(0..count);
        let mut symbolic=None;
        let spectrum=frequencies.iter().map(|&frequency| {
            let iw=Complex::new(0.,TAU*frequency);
            let traps=self.trap_times().map(|times|times.map(|tau|1./(1.+iw*tau)));
            let net=self.ac_network(&pop,iw,traps);
            let mut units=vec![0.;n+count];
            let fields=net.solve(&lift,&units,false,&mut symbolic)?;
            let mut result=Spectrum {frequency,optical_response:None,y:net.admittance(&fields),noise:None,
                charge_response:vec![vec![Complex::default();count];count]};
            for drive in 0..count {
                let (x,lift)=fields.voltage(drive);
                let charges=|imag:bool| {
                    let v=x.iter().map(|a|if imag {a.im} else {a.re}).collect::<Vec<_>>();
                    self.gauss_charges(Some(Tangent {x:&v,lift,drive:if imag {n+count} else {drive}}))
                };
                for (k,(r,i)) in charges(false).into_iter().zip(charges(true)).enumerate() {
                    result.charge_response[k][drive]=Complex::new(r,i);
                }
            }
            drop(fields);
            if self.controls.noise.is_some() || !self.log_pairs.is_empty() {
                let start=std::time::Instant::now();
                // Solve for charge-conjugate Poisson weights and current-
                // conjugate carrier weights. Under bias the physical Poisson
                // test voltage grows as 1/ω while their charge response is finite.
                let controlled=net.controlled();
                if controlled {
                    for (i,&r) in self.psi_index.iter().enumerate() {
                        if r!=NONE {
                            let c=iw.im*self.device.width*self.diagonal[i];
                            units[r]=if c>0. && c.is_finite() {c.ln()} else {iw.im.ln()+self.device.width.ln()+self.diagonal[i].ln()};
                        }
                    }
                }
                let weight=net.solve(&lift,&units,true,&mut symbolic)?;
                if !self.log_pairs.is_empty() {
                    let mut response=vec![Complex::default();count];
                    for (i,&pairs) in self.log_pairs.iter().enumerate() {
                        if self.phi_index[i]==NONE {continue;}
                        let cols=self.columns[i];
                        let current=(pairs+(Q*self.device.width).ln()).exp();
                        for (k,h) in response.iter_mut().enumerate() {*h+=current*weight.drop(k,cols[1],cols[2]);}
                    }
                    result.optical_response=Some(response);
                }
                if let Some(cfg)=&self.controls.noise {
                    result.noise=Some(self.terminal_noise(cfg,&result,&weight,&pop,equilibrium.is_some() && !controlled)?);
                }
                noise_seconds+=start.elapsed().as_secs_f64();
            }
            Ok(result)
        }).collect::<Result<_>>()?;
        Ok((spectrum,noise_seconds))
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TimePoint {
    #[serde(skip_serializing_if="BTreeMap::is_empty")]
    pub carrier_counts:BTreeMap<String,[f64;2]>,
    pub time: f64,
    #[serde(skip_serializing_if="Option::is_none")]
    pub light_scale: Option<f64>,
    pub bias: Vec<f64>,
    pub charge: Vec<f64>,
    pub current: Vec<f64>,
    pub transferred: Vec<f64>,
    /// Integrated charge entering through conducting reservoirs, in contact order.
    pub injected: Vec<f64>,
}

#[derive(Clone,Debug,Serialize)]
pub struct TransientProfile {
    pub device:String,
    #[serde(skip_serializing_if="Option::is_none")] pub device_reason:Option<String>,
    /// Why sparse LU took over from GMRES.
    #[serde(skip_serializing_if="Option::is_none")] pub solver_reason:Option<String>,
    pub seconds:f64, pub accepted_steps:usize, pub rejected_steps:usize, pub linear:LinearProfile,
}

struct TimeSolver {jacobian:SmallSignal, profile:TransientProfile}

struct History {
    bias: Vec<f64>,
    state: State,
    pop: Populations,
    charge: Vec<f64>,
    // Integral of the ohmic current over the latest accepted step.
    injection: Vec<f64>,
    displacement: Vec<f64>,
    injected: Vec<f64>,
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
    fn seed_light_step(&mut self, old:&History, h:f64) {
        if !self.log_light.is_finite() {return;}
        let residence=h.min(1e-12);
        self.seed_generated_carriers(residence);
        // In frozen silicon most of a new population can occupy dopants
        // before it enters the mobile band. Limit the predictor by the
        // total available pairs, including the change in bound occupation.
        let m=&self.material;
        for (i,&pairs) in self.log_pairs.iter().enumerate() {
            if self.phi_index[i]==NONE {continue;}
            for c in 0..2 {
                let previous=old.pop[i][c];
                let from=old.state.phi[c][i];
                let guess=self.state.phi[c][i];
                if guess==from || !previous.dopant.is_finite() {continue;}
                let target=pairs+self.log_light+residence.ln();
                let scale=previous.dopant.max(target).max(previous.free);
                let required=(target-scale).exp();
                let sign=if c==0 {1.} else {-1.};
                let gap=if c==0 {0.} else {m.gap};
                let kind=if c==0 {Carrier::Electron} else {Carrier::Hole};
                let stored=|phi:f64| {
                    let eta=(sign*(self.state.psi[i]-phi)-gap)/m.vt;
                    let mut p=previous;
                    p.occupation=m.all[c].eval(eta).0;
                    p.free=p.occupation+m.ln_states[c]+self.geometry.area[i].ln();
                    p.z=eta+self.level[c][i]+m.ln_degeneracy(kind);
                    p.change(&previous,scale)
                };
                if stored(guess)>required {
                    let (mut lo,mut hi)=(from,guess);
                    for _ in 0..52 {
                        let mid=lo+0.5*(hi-lo);
                        if mid==lo || mid==hi {break;}
                        if stored(mid)>required {hi=mid;} else {lo=mid;}
                    }
                    self.state.phi[c][i]=lo;
                }
            }
        }
    }

    fn terminal_step(&mut self, solver:&mut TimeSolver, old:&History, older:Option<&History>, h:f64, bias:&[f64], free:&[usize], released:&[f64]) -> Result<(History,Vec<f64>)> {
        if free.is_empty() {return self.time_step(solver,old,older,h,bias,false);}
        let mut start=bias.to_vec();
        for &k in free {
            start[k]=old.bias[k];
            if let Some(previous)=older.filter(|_|!self.controls.waveform.is_empty()) {
                start[k]+=(h/old.h).min(2.)*(old.bias[k]-previous.bias[k]);
            }
        }
        let mut warm=false;
        let vt=self.material.vt;
        let tolerance=vt*self.controls.tolerance;
        let evaluate=|v:&[f64]| {
            // Perturbed terminal voltages refer to the same time step and
            // history. Reuse the previous nonlinear solution as a guess.
            let step=match self.time_step(solver,old,older,h,v,warm) {
                Err(_) if warm=>self.time_step(solver,old,older,h,v,false)?,
                result=>result?,
            };
            warm=true;
            // Use the integrated terminal equation so the finite Newton
            // tolerance cannot accumulate charge over a floating plateau.
            let residual=step.0.transferred.iter().zip(released).map(|(q,target)|q-target).collect();
            Ok((residual,step))
        };
        if let [k]=free {return super::floating::open_scalar(&start,*k,vt,tolerance,evaluate);}
        Ok(super::floating::open_circuit(&start,free,vt,tolerance,evaluate)?.1)
    }

    fn time_step(&mut self, solver:&mut TimeSolver, old: &History, older: Option<&History>, h: f64, bias: &[f64], warm:bool) -> Result<(History,Vec<f64>)> {
        let ratio = if older.is_some() { h/old.h } else { 0.0 };
        let rate = (1.0+2.0*ratio)/((1.0+ratio)*h);
        let memory = ratio*ratio/(1.0+2.0*ratio);
        let bdf = Bdf { old, older:older.unwrap_or(old), rate, memory };
        if !warm {
            self.state.clone_from(&old.state);
            if let Some(previous)=older.filter(|_|!self.controls.waveform.is_empty()) {
                // Continue the accepted potential slopes within this hold.
                // The history is reset at every change of waveform segment.
                let predict_ratio=ratio.min(2.);
                let predict=|u:&mut [f64],last:&[f64]| {
                    for (x,p) in u.iter_mut().zip(last) {*x+=predict_ratio*(*x-p);}
                };
                predict(&mut self.state.psi,&previous.state.psi);
                for c in 0..2 {predict(&mut self.state.phi[c],&previous.state.phi[c]);}
            }
        }
        self.bias.clone_from_slice(bias);
        self.hold_contacts();
        if !warm && !self.log_pairs.is_empty() {self.seed_light_step(old,h);}

        let mut polished = false;
        let mut last_update=0.;
        for _ in 0..self.controls.max_iterations.min(80) {
            let mut pop = self.populations();
            let (_,mut scales) = self.coupled_equations(false,None);
            self.time_scales(&mut scales,&pop,rate);
            self.time_scales(&mut scales,&old.pop,rate);
            self.time_scales(&mut scales,&bdf.older.pop,rate);
            let ac=&mut solver.jacobian;
            ac.matrix.begin();
            let (mut residual,_) = self.assemble(true,Some(&scales),Some(ac));
            let start=std::time::Instant::now();
            self.store_charge(bdf,&scales,&mut pop,ac,&mut residual);
            ac.matrix.record_assembly(start,true);
            ac.matrix.profile.newton_iterations+=1;
            residual.iter_mut().for_each(|v| *v = -*v);
            if !residual.is_empty() && let Err(error)=ac.matrix.solve(&mut residual) {
                #[cfg(feature="gpu")]
                if ac.matrix.budget.is_some() {
                    solver.profile.device_reason=Some(format!("{}: {error:#}",solver.profile.device));
                    solver.profile.device="cpu".into();
                    ac.matrix.reset_to_cpu();
                    // No Newton update has been applied. Restamp exactly this iterate.
                    continue;
                }
                if self.takes_direct(&ac.matrix,&error)? {
                    solver.profile.solver_reason=Some(format!("{error:#}"));
                    ac.matrix.solve_directly();
                    continue;
                }
                return Err(error);
            }
            let max = residual.iter().fold(0.0f64, |a,v| a.max(v.abs()));
            last_update=max;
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
            if change>3. && !self.controls.waveform.is_empty() {
                // Damp large density changes in their own box. A trial
                // that removes more carriers than are present must leave
                // a positive population for the next linearization.
                let potential=self.psi_index.iter().filter_map(|&j|residual.get(j)).fold(0.0f64,|a,v|a.max(v.abs()));
                let relax=(3.*self.material.vt/potential).min(1.);
                for (i,col) in self.columns.iter().enumerate() {
                    let dpsi=residual.get(col[0]).copied().unwrap_or(0.)*relax;
                    self.state.psi[i]+=dpsi;
                    for c in 0..2 {
                        if let Some(v)=residual.get(col[c+1]) {
                            let slope=(pop[i][c].slope-pop[i][c].free).exp();
                            let diff=(dpsi-relax*v)*slope;
                            self.state.phi[c][i]+=if diff.abs()>1. {
                                let bounded=(1.+diff.abs().ln()).min(3.).copysign(diff);
                                dpsi-bounded/slope
                            } else {relax*v};
                        }
                    }
                }
                continue;
            }
            let step = (3.0/change).min(1.0);
            for (i,col) in self.columns.iter().enumerate() {
                if let Some(v) = residual.get(col[0]) { self.state.psi[i] += step*v; }
                for c in 0..2 {
                    if let Some(v) = residual.get(col[c+1]) { self.state.phi[c][i] += step*v; }
                }
            }
        }
        bail!("transient Newton iteration did not converge (last update {last_update:e} V)")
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
        // Difference the potentials at each node before integrating the
        // surface flux. Subtracting two full electrode charges loses small
        // displacement currents late in a voltage plateau.
        let dv=|i:usize| self.state.psi[i]-b.old.state.psi[i];
        let displacement=self.integrate_gauss(|e|dv(e.a)-dv(e.b),|i| {
            let change=|c:usize| pop[i][c].change(&b.old.pop[i][c],0.)+pop[i][c].trap_change(&b.old.pop[i][c]);
            change(1)-change(0)
        });
        let injected = b.old.injected.iter().zip(&injection).map(|(total,step)| total+step).collect();
        let mut transferred = b.old.transferred.clone();
        let current = (0..bias.len()).map(|k| {
            let delta = displacement[k]+injection[k];
            transferred[k] += delta;
            b.rate*(delta-b.memory*(b.old.displacement[k]+b.old.injection[k]))
        }).collect();
        (History { bias:bias.to_vec(),state:self.state.clone(), pop, charge, displacement, injection, injected, transferred, h },current)
    }

    /// Ideal voltage steps following an initial DC operating point. Accepted
    /// steps include the displacement impulse of an abrupt voltage change.
    pub fn transient(&self, levels:&[Vec<f64>], controls:&TransientControls) -> Result<Vec<TimePoint>> {
        Ok(self.transient_analysis(levels,controls)?.0)
    }

    pub(crate) fn profiled_transient(&mut self,levels:&[Vec<f64>],controls:&TransientControls) -> Result<(Vec<TimePoint>,TransientProfile)> {
        let result=self.transient_analysis(levels,controls)?;
        #[cfg(feature="gpu")]
        if self.controls.device!=result.1.device {
            self.continue_on_cpu(result.1.device_reason.clone().expect("automatic transient fallback"));
        }
        if let Some(reason)=&result.1.solver_reason {self.continue_directly(reason.clone());}
        Ok(result)
    }

    fn transient_analysis(&self,levels:&[Vec<f64>],controls:&TransientControls) -> Result<(Vec<TimePoint>,TransientProfile)> {
        self.check_selected_device()?;
        ensure!(self.empty_dot.is_empty(),"a fixed-occupancy dot has no transient transport equations");
        let start=std::time::Instant::now();
        ensure!(controls.duration.is_finite() && controls.duration>0.0 && controls.tolerance.is_finite() && controls.tolerance>0.0,
            "transient duration and voltage error tolerance must be positive and finite");
        let mut sim = self.dynamic_copy()?;
        // Measure potentials from the initial voltage of a released reservoir.
        // The relative quasi-Fermi gradients carrying its tiny ohmic current
        // would otherwise lose bits to the common reset voltage.
        let gauge=if let Some(name)=self.controls.floating.iter().flatten().chain(self.controls.waveform.iter().flat_map(|hold|&hold.floating)).next() {
            self.bias[self.device.contact(name)?]
        } else {0.};
        if gauge!=0. {
            for value in sim.state.psi.iter_mut().chain(sim.state.phi.iter_mut().flatten()).chain(sim.bias.iter_mut()) {*value-=gauge;}
            sim.hold_contacts();
        }
        sim.refresh_mobility();
        // The copy supplies the dynamic carrier unknowns. Share the selected
        // adapter and its live allocation budget with the original DC system.
        let mut matrix=Stamps::new(sim.coupled.pattern.n,!self.device.z.is_empty());
        matrix.groups=sim.coupled.groups.take();
        #[cfg(feature="gpu")]
        {
            matrix.adapter=self.coupled.adapter.clone();
            matrix.budget=self.coupled.budget.clone();
            if matrix.pattern.n==self.coupled.pattern.n {matrix.grid_coordinates=self.coupled.grid_coordinates.clone();}
        }
        let mut solver=TimeSolver {jacobian:SmallSignal {lift:vec![],rhs:vec![],matrix},
            profile:TransientProfile {device:self.selected_device.clone(),device_reason:self.device_reason.clone(),solver_reason:None,seconds:0.,
                accepted_steps:0,rejected_steps:0,linear:LinearProfile::default()}};
        let probes=probes::Probes::new(&sim)?;
        let zeros = vec![0.0; self.bias.len()];
        let mut old = History { bias:sim.bias.clone(),state:sim.state.clone(),pop:sim.populations(),charge:sim.contact_charges(),h:0.,displacement:zeros.clone(),injection:zeros.clone(),injected:zeros.clone(),transferred:zeros.clone() };
        let mut time = 0.0;
        let light=self.controls.light.as_ref();
        let mut trace = vec![TimePoint { carrier_counts:probes.counts(&old.pop),time,light_scale:light.map(|l|l.dc),bias:self.bias.clone(),charge:old.charge.clone(),current:self.terminals().iter().map(|t|t.current).collect(),injected:zeros.clone(),transferred:zeros }];
        let fixed_bias;
        let levels=if levels.is_empty() && light.is_some_and(|l|!l.levels.is_empty() || l.sine.is_some()) {
            fixed_bias=vec![self.bias.clone();light.unwrap().levels.len().max(1)];
            fixed_bias.as_slice()
        } else {levels};
        ensure!(light.is_none_or(|l|l.levels.is_empty() || l.levels.len()==levels.len()),
            "transient light levels need one entry per bias after the initial DC point");
        for (plateau,bias) in levels.iter().enumerate() {
            let driven=bias;
            let shifted;
            let bias=if gauge==0. {bias} else {
                shifted=bias.iter().map(|v|v-gauge).collect(); &shifted
            };
            let released=old.transferred.clone();
            let hold=self.controls.waveform.get(plateau);
            let duration=hold.map_or(controls.duration,|h|h.duration);
            let free=if let Some(hold)=hold {self.floating_names(&hold.floating,false)?}
                else {self.floating_at(if self.controls.floating.len()==1 {0} else {plateau+1})?};
            ensure!(bias.len()==self.bias.len() && bias.iter().all(|v| v.is_finite()),"invalid transient bias");
            let start_time=time;
            let start_voltage=old.bias.clone();
            let ramp=hold.is_some_and(|h|h.ramp);
            let at_time=|t:f64| {
                let fraction=((t-start_time)/duration).clamp(0.,1.);
                start_voltage.iter().zip(bias).map(|(a,b)|a+(b-a)*fraction).collect::<Vec<_>>()
            };
            let end = time+duration;
            ensure!(end.is_finite() && end>time,"transient end time is outside floating-point resolution");
            let mut older = None;
            // An ideal voltage edge can excite fast dielectric and diffusion
            // modes even when the requested hold spans many decades longer.
            let mut h = duration/16.0;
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
            let mut first_order=false;
            while time < end {
                if let Some(s)=light.and_then(|l|l.sine.as_ref()) {h=h.min(1./(32.*s.frequency));}
                h = h.min(end-time);
                ensure!(time+h>time,"transient step is below floating-point resolution at {time} s");
                let mut solved=false;
                let history=if first_order {None} else {older.as_ref()};
                let half_history=if first_order {None} else {Some(&old)};
                let attempt = (|| -> Result<_> {
                    if let Some(l)=light {sim.log_light=l.scale(plateau,time+h).ln();}
                    let end_voltage=ramp.then(||at_time(time+h));
                    let mid_voltage=ramp.then(||at_time(time+h/2.));
                    let end_bias=end_voltage.as_deref().unwrap_or(bias);
                    let mid_bias=mid_voltage.as_deref().unwrap_or(bias);
                    let full = sim.terminal_step(&mut solver,&old,history,h,end_bias,&free,&released)?;
                    if let Some(l)=light {sim.log_light=l.scale(plateau,time+h/2.).ln();}
                    let (half,_) = sim.terminal_step(&mut solver,&old,history,h/2.,mid_bias,&free,&released)?;
                    if let Some(l)=light {sim.log_light=l.scale(plateau,time+h).ln();}
                    let (fine,_) = sim.terminal_step(&mut solver,&half,half_history,h/2.,end_bias,&free,&released)?;
                    solved=true;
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
                        if sim.trace_steps {eprintln!("accepted transient step at {:.8e} s, h={h:.4e} s, error {error:.4e} V",time+h);}
                        time += h;
                        let mut voltage=if ramp && time<end {next.bias.iter().map(|v|v+gauge).collect()} else {driven.clone()};
                        for &k in &free {voltage[k]=next.bias[k]+gauge;}
                        trace.push(TimePoint { carrier_counts:probes.counts(&next.pop),time,light_scale:light.map(|l|l.scale(plateau,time)),bias:voltage,charge:next.charge.clone(),current,injected:next.injected.clone(),transferred:next.transferred.clone() });
                        older = Some(std::mem::replace(&mut old,next));
                        // Round the proposed growth so roundoff in equivalent meshes
                        // does not drift into different output times. Each trial still
                        // passes the original unrounded voltage-error test.
                        let factor=controls.tolerance/error;
                        let growth=(0.9*if first_order {factor.sqrt()} else {factor.cbrt()}).clamp(0.6,2.0);
                        first_order=false;
                        h *= (growth*1024.).round()/1024.;
                    }
                    Err(e) => {
                        if sim.trace_steps {eprintln!("rejected transient step at {time:.8e} s, h={h:.4e} s: {e}");}
                        solver.profile.rejected_steps+=1;
                        // BDF2 can extrapolate a rapidly disappearing carrier
                        // population below zero. Retry the same interval by
                        // backward Euler and still require step doubling to
                        // meet the original error tolerance.
                        if !solved && !first_order && older.is_some() && !free.is_empty() && hold.is_some() {
                            first_order=true;
                            continue;
                        }
                        first_order=false;
                        h *= 0.5;
                        retries += 1;
                        if retries>60 || time+h==time { return Err(e.context(format!("transient at {time} s"))); }
                    }
                }
            }
        }
        solver.profile.accepted_steps=trace.len()-1;
        solver.profile.linear=solver.jacobian.matrix.profile;
        #[cfg(feature="gpu")]
        if let Some(gpu)=&solver.jacobian.matrix.gpu {
            let count=gpu.take_fenced_submissions();
            solver.profile.linear.device_submissions+=count;
            solver.profile.linear.device_host_waits+=count;
        }
        drop(solver.jacobian);
        drop(sim);
        solver.profile.seconds=start.elapsed().as_secs_f64();
        Ok((trace,solver.profile))
    }
}
