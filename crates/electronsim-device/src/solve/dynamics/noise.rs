//! One-sided short-circuit terminal spectra by the impedance-field method
//! (Shockley, Copeland & James, 1966). The AC operator is the same one
//! used for admittance, including mobile, ionized and trapped charge.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct NoiseControls {
    /// Store the contribution of each grid point, in electrical grid order.
    pub spatial:bool,
    pub oxide_traps:Option<OxideTraps>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OxideTraps {
    /// Independent near-interface states per cm³ per eV. Their occupied
    /// charge couples to the adjoining Si surface in the dilute limit.
    pub density:f64,
    #[serde(default)]
    pub carrier:TrapCarrier,
    /// tau(z) = tau0 exp(z/lambda), lengths in cm and time in seconds.
    pub lambda:f64,
    pub depth:f64,
    pub tau0:f64,
}

#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum TrapCarrier { #[default] Electron, Hole }

impl NoiseControls {
    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(t) = &self.oxide_traps {
            ensure!(t.density>=0. && t.density.is_finite() && [t.lambda,t.depth,t.tau0].iter().all(|&v| v>0. && v.is_finite()),
                "oxide trap density must be nonnegative and lengths and time positive");
        }
        Ok(())
    }
}

type Matrix = Vec<Vec<Complex>>;

#[derive(Clone, Debug, Serialize)]
pub struct Noise {
    /// S_ij = E[I_i I_j*] in A²/Hz for the specified width.
    pub current:Matrix,
    pub sources:BTreeMap<&'static str,Matrix>,
    #[serde(skip_serializing_if="Vec::is_empty")]
    pub nodes:Vec<Matrix>,
    /// Drain noise divided by squared gate-to-drain short-circuit gain.
    pub gate_referred:Option<f64>,
}

// Compute z exp(l) without first forming an unrepresentable row divisor.
fn scaled(z:Complex,l:f64) -> Complex {
    let abs = z.norm();
    if abs==0. { Complex::default() } else { (z/abs)*(abs.ln()+l).exp() }
}

impl OxideTraps {
    // Integral of 4 tau/(1+omega² tau²) over a uniform tunnelling depth
    // (McWhorter, 1957). Use the complementary angle on the high side.
    fn time_integral(&self, w:f64) -> f64 {
        let lo = w.ln()+self.tau0.ln();
        let span = self.depth/self.lambda;
        let hi = lo+span;
        let interval = -(-span).exp_m1();
        let angle = if lo>=0. { ((-lo).exp()*interval).atan2(1.+(-lo-hi).exp()) }
            else if hi<=0. { (hi.exp()*interval).atan2(1.+(hi+lo).exp()) }
            else { interval.atan2((-hi).exp()+lo.exp()) };
        4.*self.lambda*angle/w
    }
}

impl Noise {
    fn add(&mut self, source:&'static str, nodes:&[usize], h:&[Complex]) {
        let part = self.sources.get_mut(source).unwrap();
        for (i,&a) in h.iter().enumerate() {
            for (j,&b) in h.iter().enumerate() {
                let psd = a*b.conj();
                part[i][j] += psd;
                self.current[i][j] += psd;
                if !self.nodes.is_empty() {
                    for &node in nodes { self.nodes[node][i][j] += psd/(nodes.len() as f64); }
                }
            }
        }
    }
}

impl Simulation {
    pub(super) fn terminal_noise(&self, cfg:&NoiseControls, ac:&Spectrum, pattern:&Pattern, values:&[Complex],
        current:&[(usize,usize,usize,Complex)], scales:&[Vec<f64>;2], pop:&Populations) -> Result<Noise> {
        let n = self.coupled.pattern.n;
        let contacts = self.bias.len();
        let w = TAU*ac.frequency;
        let iw = Complex::new(0.,w);
        let width = self.device.width;
        let mut fields = vec![vec![Complex::default();n];contacts];
        let mut add = |terminal:usize,a:usize,b:usize,d:Complex| {
            if a<n { fields[terminal][a]+=d; }
            if b<n { fields[terminal][b]-=d; }
        };
        for &(k,a,b,v) in current { add(k,a,b,v); }
        for e in &self.geometry.edges {
            let (a,b) = (self.contact_of[e.a],self.contact_of[e.b]);
            if a==b { continue; }
            let (u,v) = (self.columns[e.a][0],self.columns[e.b][0]);
            let displacement = iw*(width*e.c_eps);
            if a!=NONE { add(a,u,v,displacement); }
            if b!=NONE { add(b,v,u,displacement); }
        }
        // All three potentials at an ohmic node are imposed. Its local
        // Gauss charge thus has no columns among the internal unknowns.
        // Solve for terminal current per physical source ampere. Transposing
        // the voltage-scaled DC system directly would put the row scale into
        // the adjoint itself: roundoff from another node could then exceed a
        // minority field by thousands of decades. Restore physical current
        // rows in logs, and scale each column before taking any exponential.
        let mut row_scale = vec![0.;n];
        for c in 0..2 {
            if !self.solved[c] { continue; }
            for i in 0..self.device.nodes() {
                if self.phi_index[i]!=NONE { row_scale[self.columns[i][c+1]] = scales[c][i]+(Q*width).ln(); }
            }
        }
        let mut column_scale = vec![f64::NEG_INFINITY;n];
        for (&(r,c),v) in pattern.entries.iter().zip(values) {
            column_scale[c as usize] = column_scale[c as usize].max(row_scale[r as usize]+v.norm().ln());
        }
        let balanced:Vec<_> = pattern.entries.iter().zip(values).map(|(&(r,c),&v)|
            scaled(v,row_scale[r as usize]-column_scale[c as usize])).collect();
        if n>0 {
            let mut lu = General::new(pattern,false)?;
            lu.factor_unchecked(&balanced).map_err(|_| anyhow::anyhow!("singular noise adjoint"))?;
            for h in &mut fields {
                for (v,&scale) in h.iter_mut().zip(&column_scale) { *v=scaled(*v,-scale); }
                lu.solve(h,true);
                ensure!(h.iter().all(|v| v.is_finite()),"nonfinite adjoint noise field");
            }
        }
        let matrix = vec![vec![Complex::default();contacts];contacts];
        let mut noise = Noise { current:matrix.clone(), gate_referred:None,
            nodes:if cfg.spatial { vec![matrix.clone();self.device.nodes()] } else { vec![] },
            sources:["electron_diffusion","hole_diffusion","bulk_recombination","interface_traps","band_edge_traps","oxide_traps"]
                .map(|k|(k,matrix.clone())).into() };
        let carrier_field = |k:usize,i:usize,c:usize,log_amp:f64| {
            let row = self.columns[i][c+1];
            if row<n { scaled(fields[k][row],log_amp+Q.ln()) }
            else { Complex::default() }
        };
        for e in self.geometry.edges.iter().filter(|e| e.c_semi>0.) {
            for c in 0..2 {
                if !self.solved[c] { continue; }
                let t = self.edge_terms::<0>(c,e);
                let g = t.enhancement;
                let delta=t.delta.v.abs();
                let (forward,m) = Self::net_flux(t);
                // The Langevin diffusion strength is 4 kT times the edge
                // conductivity. The SG edge carries I = G (Fb - Fa), so G
                // uses the logarithmic mean of its two directional rates.
                // Their arithmetic mean would add a mesh-dependent factor
                // (delta/2) coth(delta/2) even in a uniform biased bar.
                let mean=if delta==0. {1.} else {m.v.abs()/delta};
                let log_amp=0.5*(forward.v+(4.*width/g).ln()+mean.ln());
                let sign = if c==0 {-1.} else {1.};
                let h:Vec<_> = (0..contacts).map(|k| {
                    let face = i32::from(self.contact_of[e.a]==k)-i32::from(self.contact_of[e.b]==k);
                    scaled(Complex::from(f64::from(face)*Q*sign),log_amp)
                        - carrier_field(k,e.a,c,log_amp) + carrier_field(k,e.b,c,log_amp)
                }).collect();
                noise.add(if c==0 {"electron_diffusion"} else {"hole_diffusion"},&[e.a,e.b],&h);
            }
        }
        let times = self.trap_times();
        for (i,p) in pop.iter().enumerate().filter(|(i,_)| self.phi_index[*i]!=NONE) {
            if self.recombines() {
                let (a,split) = self.recombination_terms(i);
                let log_amp = 0.5*((2.*width).ln()+a.v+softplus(-split.v));
                let h:Vec<_> = (0..contacts).map(|k| -carrier_field(k,i,0,log_amp)-carrier_field(k,i,1,log_amp)).collect();
                noise.add("bulk_recombination",&[i],&h);
            }
            let face = self.geometry.interface_length[i];
            if face<=0. { continue; }
            for c in 0..2 {
                // vt times the differential occupied DOS is the sum of
                // independent f(1-f) variances over the states.
                let interface = |j:usize| {
                    let tau=times[c][j];
                    (4.*width*self.material.vt).ln()+tau.ln()+p[c].trap_slope[j]-2.*(w*tau).hypot(1.).ln()
                };
                let s_oxide = cfg.oxide_traps.as_ref().filter(|t| c==t.carrier as usize)
                    .map_or(f64::NEG_INFINITY,|t| (t.density*width*face*self.material.vt*t.time_integral(w)).ln());
                let sign = if c==0 {1.} else {-1.};
                for (source,log_psd) in [("interface_traps",interface(0)),("band_edge_traps",interface(1)),("oxide_traps",s_oxide)] {
                    if log_psd==f64::NEG_INFINITY { continue; }
                    let amp = 0.5*log_psd;
                    let h:Vec<_> = (0..contacts).map(|k| {
                        let electrostatic = self.psi_index[i];
                        let charge = if electrostatic==NONE { Complex::default() }
                            else { scaled(fields[k][electrostatic],amp)*(sign*Q/(width*self.diagonal[i])) };
                        let exchange = if self.solved[c] { carrier_field(k,i,c,amp) }
                            else if k==self.reference[c] { scaled(Complex::from(sign*Q),amp) } else { Complex::default() };
                        -charge-iw*exchange
                    }).collect();
                    noise.add(source,&[i],&h);
                }
            }
        }
        ensure!(noise.current.iter().flatten().all(|v| v.is_finite()),"unrepresentable current-noise spectrum at {} Hz",ac.frequency);
        if let (Ok(g),Ok(d)) = (self.device.contact("gate"),self.device.contact("drain")) {
            let gain = ac.y[d][g].norm();
            if gain>0. { noise.gate_referred = Some((noise.current[d][d].re.sqrt()/gain).powi(2)).filter(|v| v.is_finite()); }
        }
        Ok(noise)
    }
}
