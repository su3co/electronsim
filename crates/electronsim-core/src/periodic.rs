//! Shooting on two successive MNA solutions. BDF2 needs the charge at both
//! points, even at the seam of the period. Differentiating each implicit
//! step gives A dx = (2 C1 dx1 - C2 dx2 / 2) / h.

use crate::analysis::TranResult;
use crate::circuit::{Kind, Waveform};
use crate::engine::{Engine, Load};
use crate::sparse::StepFactor;
use crate::periodic_grid::EventGrid;
use anyhow::{Context, Result, anyhow, bail, ensure};
use faer::{Mat, MatMut, MatRef, Par, dyn_stack::{MemStack, StackReq}, linalg::solvers::Solve, matrix_free::LinOp};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PssOptions {
    pub period: Option<f64>,
    pub steps: usize,
    pub tstab: f64,
    pub oscillator: bool,
    pub phase: Option<String>,
}

impl Default for PssOptions {
    fn default() -> Self { Self { period: None, steps: 256, tstab: 0.0, oscillator: false, phase: None } }
}

#[derive(Clone, Debug)]
pub struct PssResult {
    pub start_time: f64,
    pub period: f64,
    pub time: Vec<f64>,
    pub x: Vec<Vec<f64>>,
    /// One row per signal, DC through the highest nonnegative FFT bin.
    pub harmonics: Vec<Vec<Complex64>>,
    pub(crate) resolved: Option<(EventGrid,Vec<Vec<f64>>)>,
    pub iterations: usize,
    pub mismatch: f64,
    pub matrix_free: bool,
}

struct Step {
    factor: Arc<StepFactor>,
    history: [f64;2],
    dt: f64,
    charge: Vec<f64>,
    // -F_static at the orbit point, the forcing for a unit change of log period.
    period_rhs: Vec<f64>,
}

pub(crate) struct Sweep {
    pub(crate) wave: Vec<Vec<f64>>,
    initial_c: [Vec<f64>; 2],
    steps: Vec<Step>,
    h: f64,
}

impl Sweep {
    pub(crate) fn charge_at(&self, i:usize) -> &[f64] { &self.steps[i].charge }

    /// Propagate a cost on the two final history states back by one step.
    /// u is its derivative with respect to a current on the step RHS.
    pub(crate) fn reverse(&self, i:usize, entries:&[(u32,u32)], w:&mut [f64], u:&mut [f64]) {
        let n = u.len();
        u.copy_from_slice(&w[n..]);
        self.steps[i].factor.transpose(u);
        let c1 = if i>=1 { &self.steps[i-1].charge } else { &self.initial_c[1] };
        let c2 = if i>=2 { &self.steps[i-2].charge } else { &self.initial_c[i] };
        w.copy_within(0..n,n);
        w[..n].fill(0.0);
        for (slot,&(r,c)) in entries.iter().enumerate() {
            let a = u[r as usize]/self.h;
            w[c as usize] -= 0.5*c2[slot]*a;
            w[n+c as usize] += 2.0*c1[slot]*a;
        }
    }
}

struct Boundary<'a> {
    sweep: &'a Sweep,
    entries: &'a [(u32,u32)],
    phase: Option<usize>,
    scale: Vec<f64>,
}

impl Boundary<'_> {
    // Return (I-M)v and, for an oscillator, the bordered phase equation.
    fn product(&self, scaled: &[f64]) -> Vec<f64> {
        let v: Vec<_> = scaled.iter().zip(&self.scale).map(|(x,s)| x*s).collect();
        let n = self.sweep.wave[0].len();
        let mut older = v[..n].to_vec();
        let mut last = v[n..2*n].to_vec();
        let mut next = vec![0.0; n];
        let [mut c2, mut c1] = self.sweep.initial_c.each_ref().map(Vec::as_slice);

        for step in &self.sweep.steps {
            next.fill(0.0);
            if self.phase.is_some() {
                for (r, b) in next.iter_mut().zip(&step.period_rhs) { *r = v[2*n] * b; }
            }
            for (k, &(r,c)) in self.entries.iter().enumerate() {
                next[r as usize] += (step.history[0]*c1[k]*last[c as usize] - step.history[1]*c2[k]*older[c as usize]) / step.dt;
            }
            step.factor.solve(&mut next);
            std::mem::swap(&mut older, &mut last);
            std::mem::swap(&mut last, &mut next);
            c2 = c1;
            c1 = &step.charge;
        }
        let mut y: Vec<_> = older.iter().chain(&last).enumerate().map(|(i,x)| (v[i]-x)/self.scale[i]).collect();
        if let Some(k) = self.phase { y.push(v[n+k]/self.scale[n+k]); }
        y
    }

    fn correction(&self, rhs: &[f64], large: bool) -> Result<Vec<f64>> {
        let m = rhs.len();
        let b = Mat::from_fn(m,1,|i,_| rhs[i]);
        let solution = if large {
            let mut x = Mat::zeros(m,1);
            faer_gmres::restarted_gmres(self,b.as_ref(),x.as_mut(),32.min(m),8,1e-9,1e-14,None,Par::Seq)
                .map_err(|e| anyhow!("shooting boundary GMRES: {e}"))?;
            x
        } else {
            let mut a = Mat::zeros(m,m);
            let mut unit = vec![0.0;m];
            for k in 0..m {
                unit[k] = 1.0;
                for (i,x) in self.product(&unit).into_iter().enumerate() { a[(i,k)] = x; }
                unit[k] = 0.0;
            }
            a.partial_piv_lu().solve(&b)
        };
        let dx: Vec<_> = self.scale.iter().enumerate().map(|(i,s)| solution[(i,0)] * s).collect();
        ensure!(dx.iter().all(|v| v.is_finite()), "singular shooting boundary (undetermined periodic state)");
        Ok(dx)
    }
}

impl std::fmt::Debug for Boundary<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("shooting boundary") }
}

impl LinOp<f64> for Boundary<'_> {
    fn nrows(&self) -> usize { self.scale.len() }
    fn ncols(&self) -> usize { self.scale.len() }
    fn apply_scratch(&self, _: usize, _: Par) -> StackReq { StackReq::empty() }
    fn apply(&self, mut out: MatMut<f64>, rhs: MatRef<f64>, _: Par, _: &mut MemStack) {
        for j in 0..rhs.ncols() {
            let v: Vec<_> = (0..rhs.nrows()).map(|i| rhs[(i,j)]).collect();
            for (i,x) in self.product(&v).into_iter().enumerate() { out[(i,j)] = x; }
        }
    }
    fn conj_apply(&self, out: MatMut<f64>, rhs: MatRef<f64>, par: Par, mem: &mut MemStack) {
        self.apply(out,rhs,par,mem);
    }
}

fn interpolate(tr: &TranResult, time: f64) -> Vec<f64> {
    let hi = tr.time.partition_point(|t| *t < time).clamp(1,tr.time.len()-1);
    let f = ((time-tr.time[hi-1])/(tr.time[hi]-tr.time[hi-1])).clamp(0.0,1.0);
    tr.x[hi-1].iter().zip(&tr.x[hi]).map(|(a,b)| a + f*(b-a)).collect()
}

fn oscillator_seed(tr: &TranResult, phase: Option<usize>, nodes: usize, steps: usize) -> Result<(usize,f64,f64,Vec<f64>)> {
    let late = tr.time.partition_point(|t| *t < 0.5*tr.time.last().unwrap());
    let range = |k: usize| tr.x[late..].iter().map(|x| x[k]).fold((f64::INFINITY,f64::NEG_INFINITY),|(l,h),v| (l.min(v),h.max(v)));
    let k = phase.or_else(|| (0..nodes).max_by(|&i,&j| {
        let (a,b) = range(i); let (c,d) = range(j); (b-a).total_cmp(&(d-c))
    })).context("an oscillator needs a phase node")?;
    let (lo,hi) = range(k);
    ensure!(hi-lo > 1e-8, "oscillator did not start: no resolved voltage swing on the phase node; supply .ic and sufficient tstab");
    let level = 0.5*(lo+hi);
    let mut crossings = vec![];
    for i in 1..tr.time.len() {
        let (a,b) = (tr.x[i-1][k],tr.x[i][k]);
        if a < level && b >= level { crossings.push(tr.time[i-1]+(level-a)/(b-a)*(tr.time[i]-tr.time[i-1])); }
    }
    ensure!(crossings.len() >= 3, "oscillator did not start or tstab was too short: fewer than three rising crossings");
    let t = crossings[crossings.len()-1];
    let period = t - crossings[crossings.len()-2];
    let mut pair = interpolate(tr,t-period/steps as f64);
    pair.extend(interpolate(tr,t));
    Ok((k,level,period,pair))
}

impl Engine {
    fn drive_period(&self, opts: &PssOptions) -> Result<(f64,f64)> {
        let mut periods = vec![];
        let mut delay = 0.0_f64;
        for d in &self.ckt.devices {
            match &d.kind {
                Kind::Vsource { src, .. } | Kind::Isource { src, .. } => {
                    let Some(w) = &src.wave else { continue };
                    ensure!(!opts.oscillator, "free-running PSS has an external drive on {}",d.name);
                    let (p,td) = match w {
                        Waveform::Sin { freq, theta, td, .. } if *theta == 0.0 && *freq > 0.0 => (1.0/freq,*td),
                        Waveform::Pulse { per, td, .. } if *per > 0.0 => (*per,*td),
                        _ => bail!("PSS needs a repeating source; {} has no undamped periodic waveform",d.name),
                    };
                    periods.push(p);
                    delay = delay.max(td);
                }
                Kind::Behav { prog,.. } if prog.uses_time() => {
                    ensure!(!opts.oscillator && opts.period.is_some(), "{} uses time; specify its driving period for PSS",d.name);
                }
                _ => {}
            }
        }
        let common = |p: f64| periods.iter().all(|s| { let r = p/s; r.round() >= 1.0 && (r-r.round()).abs() < 1e-9 });
        let longest = periods.iter().copied().fold(0.0,f64::max);
        let p = opts.period.or_else(|| (opts.oscillator && opts.tstab>0.0).then_some(opts.tstab/20.0)).or_else(|| (1..=1024).map(|m| m as f64 * longest).find(|p| *p > 0.0 && common(*p)))
            .ok_or_else(|| anyhow!("PSS needs a period or commensurate source waveforms (an oscillator takes a period estimate)"))?;
        ensure!(p.is_finite() && p > 0.0 && common(p), "PSS period must be positive and commensurate with every drive");
        Ok((p,delay))
    }

    pub(crate) fn shoot(&mut self, start: &[f64], period: f64, base: f64, steps: usize, autonomous: bool) -> Result<Sweep> {
        self.shoot_grid(start,period,base,steps,autonomous,None)
    }

    fn shoot_grid(&mut self, start:&[f64], period:f64, base:f64, steps:usize, autonomous:bool, grid:Option<&EventGrid>) -> Result<Sweep> {
        let n = self.n;
        let h = period / steps as f64;
        let gmin = self.ckt.options.gmin;
        let mut ac = self.complex_solver_for_batch();
        let ns=grid.map_or(steps,|g|g.time.len()-1);
        let seam_h=grid.map_or(h,|g|period-g.time[ns-1]);
        let mut initial_c = [vec![],vec![]];
        for (j,x) in start.chunks_exact(n).enumerate() {
            let ld = Load { time: base - (1-j) as f64*seam_h, tran_op: true, ..Load::dc(gmin) };
            self.load_at_bias(x,&ld)?;
            self.accept(x);
            self.load_ac(x,1.0,&mut ac);
            initial_c[j] = ac.values.iter().map(|z| z.im).collect();
        }
        let mut x = start[n..].to_vec();
        let mut sweep = Sweep { wave: vec![x.clone()], initial_c, steps: Vec::with_capacity(steps), h };
        let check_time = self.ckt.devices.iter().any(|d| matches!(&d.kind,Kind::Behav {prog,..} if prog.uses_time()));
        for i in 1..=ns {
            let ld = grid.map_or_else(||Load::gear(h,h,base + period*(i as f64/steps as f64),gmin), |g|g.load(i,base,gmin));
            self.newton(&mut x,ld,self.ckt.options.itl4.max(30)).with_context(|| format!("PSS step {i}/{steps}"))?;
            self.load(&x,&ld);
            if check_time { self.check_formula_period(period)?; }
            self.accept(&x);
            let factor = if self.linear && i > 1 && grid.is_none() {
                sweep.steps[0].factor.clone()
            } else {
                self.solver.factor()?;
                Arc::new(self.solver.save_factor())
            };
            self.load_ac(&x,1.0,&mut ac);
            let charge = ac.values.iter().map(|z| z.im).collect();
            let mut period_rhs = vec![];
            if autonomous {
                self.load(&x,&Load { a0: 0.0, a2: 0.0, ..ld });
                period_rhs = self.rhs.clone();
                for (&(r,c),g) in self.solver.pattern.entries.iter().zip(&self.solver.values) {
                    period_rhs[r as usize] -= g*x[c as usize];
                }
            }
            let dt=grid.map_or(h,|g|g.time[i]-g.time[i-1]);
            let history=if grid.is_none() {[2.,0.5]} else {[(ld.a0+ld.a2)*dt,ld.a2*dt]};
            sweep.steps.push(Step {factor,charge,period_rhs,history,dt});
            sweep.wave.push(x.clone());
        }
        Ok(sweep)
    }

    /// Driven or autonomous periodic steady state by Newton shooting.
    pub fn pss(&mut self, opts: &PssOptions) -> Result<PssResult> {
        self.check_periodic_devices("PSS")?;
        ensure!(opts.steps >= 8 && opts.tstab.is_finite() && opts.tstab >= 0.0, "PSS needs at least eight steps and a nonnegative tstab");
        ensure!(opts.oscillator || opts.phase.is_none(), "a phase node applies to free-running PSS");
        let (mut period,delay) = self.drive_period(opts)?;
        let n = self.n;
        ensure!(n > 0, "PSS needs at least one circuit unknown");
        let mut base = opts.tstab.max(delay);
        let mut phase = None;
        let mut level = 0.0;
        let h = period/opts.steps as f64;
        let mut state = if opts.oscillator {
            let k = opts.phase.as_ref().map(|node| self.ckt.find_node(node).and_then(|k| k.checked_sub(1))
                .with_context(|| format!("unknown oscillator phase node {node}"))).transpose()?;
            if base == 0.0 { base = 20.0*period; }
            let startup_h = period/64.0;
            let tr = self.tran(startup_h,base,0.0,Some(startup_h),true)?;
            let (k,l,p,pair) = oscillator_seed(&tr,k,self.ckt.nodes.len()-1,opts.steps)?;
            phase = Some(k); level = l; period = p; base = 0.0;
            pair
        } else if base > 0.0 {
            let tr = self.tran(h,base,0.0,Some(h),false)?;
            let mut pair = interpolate(&tr,base-h);
            pair.extend(tr.x.last().unwrap());
            pair
        } else {
            let x = self.op_for(true)?.x;
            [x.as_slice(),x.as_slice()].concat()
        };
        let matrix_free = self.n > 200;
        let mut last_error = f64::INFINITY;
        let mut previous = state.clone();
        let mut previous_period = period;
        let mut correction = vec![];
        let mut damping = 1.0;
        let mut iteration = 0;
        let mut grid:Option<EventGrid>=None;
        loop {
            let sweep = self.shoot_grid(&state,period,base,opts.steps,opts.oscillator,grid.as_ref())?;
            let end = &sweep.wave[sweep.wave.len()-2..];
            let mut scale: Vec<_> = (0..2*n).map(|i| state[i].abs().max(end[i/n][i%n].abs()).max(if self.is_voltage[i%n] { 1.0 } else { 1e-3 })).collect();
            let mut rhs: Vec<_> = end.iter().flatten().zip(&state).zip(&scale).map(|((a,b),s)| (a-b)/s).collect();
            if let Some(k) = phase { rhs.push((level-state[n+k])/scale[n+k]); scale.push(1.0); }
            let mismatch = rhs.iter().map(|v| v.abs()).fold(0.0,f64::max);
            if mismatch < 1e-10 {
                if let Some(k) = phase {
                    let swing = sweep.wave.iter().map(|x| (x[k]-level).abs()).fold(0.0,f64::max);
                    ensure!(swing > 1e-8, "oscillator shooting collapsed to a DC solution");
                }
                if !opts.oscillator && grid.is_none() && let Some(mesh)=self.event_grid(&sweep.wave,base,period) {
                    // The shooting seam stores two consecutive internal states.
                    let t=mesh.time[mesh.time.len()-2];
                    let j=((t/h) as usize).min(opts.steps-1);
                    for (i,v) in state[..n].iter_mut().enumerate() {
                        *v=sweep.wave[j][i]+(t/h-j as f64)*(sweep.wave[j+1][i]-sweep.wave[j][i]);
                    }
                    grid=Some(mesh);
                    last_error=f64::INFINITY;
                    continue;
                }
                let (wave,resolved)=if let Some(mesh)=grid {
                    (mesh.output.iter().map(|&i|sweep.wave[i].clone()).collect(),Some((mesh,sweep.wave)))
                } else {(sweep.wave,None)};
                let fft = rustfft::FftPlanner::new().plan_fft_forward(opts.steps);
                let harmonics = (0..n).map(|s| {
                    let mut z: Vec<_> = wave[..opts.steps].iter().map(|x| Complex64::from(x[s])).collect();
                    fft.process(&mut z);
                    z.truncate(opts.steps/2+1);
                    for bin in &mut z { *bin /= opts.steps as f64; }
                    z
                }).collect();
                let time = (0..=opts.steps).map(|j| period*j as f64/opts.steps as f64).collect();
                return Ok(PssResult { start_time:base, period, time, x:wave, resolved, harmonics, iterations: iteration, mismatch, matrix_free });
            }
            if mismatch < last_error {
                ensure!(iteration < 20, "shooting failed after {iteration} Newton updates, scaled mismatch {mismatch:.3e}");
                correction = Boundary { sweep: &sweep, entries: &self.solver.pattern.entries, phase, scale }.correction(&rhs,matrix_free)?;
                previous.clone_from(&state);
                previous_period = period;
                last_error = mismatch;
                damping = 1.0;
                iteration += 1;
            } else {
                damping *= 0.5;
                ensure!(damping >= 1.0/1024.0, "shooting line search failed, scaled mismatch {mismatch:.3e}");
            }
            for i in 0..2*n { state[i] = previous[i]+damping*correction[i]; }
            if opts.oscillator { period = previous_period*(damping*correction[2*n]).clamp(-0.5,0.5).exp(); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse;

    #[test]
    fn shooting_closes_both_gear_history_points_and_resolves_the_rc_phase() {
        let mut e = Engine::new(parse("RC\nV1 in 0 sin(0 1 1)\nR1 in out 1\nC1 out 0 1\n").unwrap()).unwrap();
        let k = e.unknown("v(out)").unwrap();
        let exact = Complex64::new(0.,-0.5)/Complex64::new(1.0,std::f64::consts::TAU);
        for steps in [128,256] {
            let r = e.pss(&PssOptions { steps,..Default::default() }).unwrap();
            let err = (r.harmonics[k][1]/exact-1.0).norm();
            assert!(err < 14.0/(steps as f64).powi(2),"{err}");
            assert_eq!(r.iterations,1);
        }
    }

    #[test]
    fn an_autonomous_cubic_conductance_sustains_the_van_der_pol_cycle() {
        let mut e = Engine::new(parse("van der Pol\nL1 x 0 1\nC1 x 0 1\nB1 x 0 i=0.1*(v(x)**3/3-v(x))\n.ic v(x)=1\n").unwrap()).unwrap();
        let r = e.pss(&PssOptions { oscillator:true, period:Some(6.3), steps:512, ..Default::default() }).unwrap();
        let pn = e.phase_noise_at(&r,&[1e-3],PhaseMethod::Auto).unwrap();
        let iter=e.phase_noise_at(&r,&[1e-3],PhaseMethod::Iterative).unwrap();
        for (a,b) in pn.meta["ppv"].as_array().unwrap().iter().zip(iter.meta["ppv"].as_array().unwrap()) {
            for (x,y) in a.as_array().unwrap().iter().zip(b.as_array().unwrap()) {
                assert!((x.as_f64().unwrap()-y.as_f64().unwrap()).abs()<1e-6);
            }
        }
        assert!((pn.meta["normalization_error"].as_f64().unwrap()) < 1e-4);
        assert!((r.period-6.2871).abs() < 0.001,"{}",r.period);
        assert!((r.x.iter().map(|x| x[0]).fold(0.0,f64::max)-2.0001).abs() < 0.001);
    }
}

#[derive(Clone,Copy,Debug,Default,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum PhaseMethod { #[default] Auto, Dense, Iterative }

/// Far-from-linewidth single-sideband phase noise. The Floquet matrix is the
/// monodromy of the two-history BDF map, including its computational modes.
impl Engine {
    pub fn phase_noise(&mut self, opts:&PssOptions, offsets:&[f64]) -> Result<crate::run::Table> {
        ensure!(opts.oscillator,"phase noise needs a free-running .pss");
        let orbit = self.pss(opts)?;
        self.phase_noise_at(&orbit,offsets,PhaseMethod::Auto)
    }

    pub(crate) fn phase_noise_at(&mut self, orbit:&PssResult, offsets:&[f64], method:PhaseMethod) -> Result<crate::run::Table> {
        ensure!(!offsets.is_empty() && offsets.iter().all(|f| f.is_finite() && *f>0.),"phase-noise offsets must be positive");
        let steps = orbit.x.len()-1;
        let start = [orbit.x[steps-1].as_slice(),orbit.x[0].as_slice()].concat();
        let sweep = self.shoot(&start,orbit.period,0.0,steps,false)?;
        let n = self.n;
        let m = 2*n;
        let entries = &self.solver.pattern.entries;
        let scale: Vec<_> = (0..m).map(|i| if self.is_voltage[i%n] { 1.0 } else { 1e-3 }).collect();
        let boundary = Boundary { sweep:&sweep, entries, phase:None, scale };
        let iterative=matches!(method,PhaseMethod::Iterative) || matches!(method,PhaseMethod::Auto) && n>200;
        let (mut w,multipliers,modes,adjoint_periods)=if iterative {
            // The tangent has a nonzero projection onto the neutral left
            // vector. Use it as a starting covector in scaled coordinates.
            let mut w:Vec<_>=(0..m).map(|i| {
                let j=i/n;
                (orbit.x[(steps+j)%steps][i%n]-orbit.x[steps+j-2][i%n])/boundary.scale[i].powi(2)
            }).collect();
            let norm=|w:&[f64]| w.iter().zip(&boundary.scale).map(|(v,s)| (v*s).powi(2)).sum::<f64>().sqrt();
            let mut u=vec![0.;n];
            let mut rounds=0;
            let multiplier=loop {
                let size=norm(&w);
                ensure!(size>0. && size.is_finite(),"degenerate iterative phase vector");
                for v in &mut w {*v/=size;}
                let old=w.clone();
                for i in (0..steps).rev() {sweep.reverse(i,entries,&mut w,&mut u);}
                rounds+=1;
                let gain=norm(&w);
                let error=w.iter().zip(old).zip(&boundary.scale).map(|((a,b),s)| ((a/gain-b)*s).powi(2)).sum::<f64>().sqrt();
                if error<1e-10 {
                    ensure!((gain-1.).abs()<1e-4,"dominant adjoint multiplier {gain} is not neutral; refine the orbit or select dense modes");
                    break gain;
                }
                ensure!(rounds<256,"neutral adjoint iteration failed after {rounds} periods, residual {error}");
            };
            (w,vec![Complex64::from(multiplier)],vec![],rounds)
        } else {
            let mut monodromy = Mat::<f64>::identity(m,m);
            let mut v = vec![0.;m];
            for col in 0..m {
                v[col]=1.;
                for (row,z) in boundary.product(&v).iter().enumerate() { monodromy[(row,col)] -= z; }
                v[col]=0.;
            }
            let eigen = monodromy.eigen().map_err(|e| anyhow!("Floquet decomposition: {e:?}"))?;
            let multipliers:Vec<_> = (0..m).map(|k| eigen.S()[k]).collect();
            let modes:Vec<Vec<_>> = (0..m).map(|k| (0..m).map(|i| eigen.U()[(i,k)]*boundary.scale[i]).collect()).collect();
            let left = monodromy.transpose().eigen().map_err(|e| anyhow!("adjoint Floquet decomposition: {e:?}"))?;
            let k = (0..m).min_by(|&a,&b| (left.S()[a]-1.).norm().total_cmp(&(left.S()[b]-1.).norm())).unwrap();
            ensure!((left.S()[k]-1.).norm()<1e-4,"no neutral Floquet multiplier (closest {}); refine the PSS mesh",left.S()[k]);
            let w:Vec<_> = (0..m).map(|i| left.U()[(i,k)].re/boundary.scale[i]).collect();
            (w,multipliers,modes,0)
        };
        let mut ppv = vec![vec![];steps];
        let mut products = vec![0.;steps];
        for i in (0..steps).rev() {
            let mut u = vec![0.;n];
            sweep.reverse(i,entries,&mut w,&mut u);
            for z in &mut u { *z /= sweep.h; }
            let j = (i+1)%steps;
            let velocity:Vec<_> = (0..n).map(|k| {
                (orbit.x[(j+steps-2)%steps][k]-8.*orbit.x[(j+steps-1)%steps][k]
                    +8.*orbit.x[(j+1)%steps][k]-orbit.x[(j+2)%steps][k])/(12.*sweep.h)
            }).collect();
            for (slot,&(r,c)) in entries.iter().enumerate() {
                products[j] += u[r as usize]*sweep.steps[i].charge[slot]*velocity[c as usize];
            }
            ppv[j] = u;
        }
        let norm = products.iter().sum::<f64>()/steps as f64;
        ensure!(norm.is_finite() && norm.abs()>f64::MIN_POSITIVE,"phase vector is orthogonal to the orbit tangent");
        // A single scale leaves variation in u^T C xdot visible to the caller.
        let normalization_error = products.iter().map(|z| (z/norm-1.).abs()).fold(0.,f64::max);
        for u in &mut ppv { for v in u { *v /= norm; } }
        let sources = self.noise_sources(&orbit.x[0]);
        let mut white = vec![0.;sources.len()];
        // Allocate a trace only for sources with nonzero flicker on the orbit.
        let mut traces=vec![Vec::<Complex64>::new();sources.len()];
        for (j,u) in ppv.iter().enumerate() {
            self.accept_switches(&orbit.x[j]);
            let local = self.noise_sources(&orbit.x[j]);
            let a = self.model_noise(1.);
            let b = self.model_noise(10.);
            let check = self.model_noise(100.);
            let at = |k:i32| if k<0 {0.} else {u[k as usize]};
            for (i,s) in local.iter().enumerate() {
                let projection = at(s.p)-at(s.n);
                let (sw,kf) = if let Some((e,ix)) = s.model {
                    let get = |a:&[(usize,Vec<f64>)]| a.iter().find(|(idx,_)| *idx==e).unwrap().1[ix];
                    let (s1,s10,s100) = (get(&a),get(&b),get(&check));
                    let kf = ((s1-s10)/0.9).max(0.);
                    let sw = (s10-kf*0.1).max(0.);
                    ensure!((sw+0.01*kf-s100).abs()<=1e-5*s100.abs()+1e-14*s1.abs(),"{} {} is not white plus 1/f; its colored spectrum needs a different oscillator projection",s.device,s.kind);
                    (sw,kf)
                } else { (s.white,s.flicker) };
                white[i] += projection.powi(2)*sw/steps as f64;
                if kf>0. {
                    if traces[i].is_empty() {traces[i].resize(steps,Complex64::default());}
                    traces[i][j].re=projection*kf.sqrt()/steps as f64;
                }
            }
        }
        let f0=1./orbit.period;
        let fft=rustfft::FftPlanner::new().plan_fft_forward(steps);
        let mut harmonics=vec![0.;steps/2+1];
        let mut total_density=vec![0.;offsets.len()];
        let source_white=white.iter().sum::<f64>();
        let mut folded_white=0.;
        let mut names=vec!["l".into()];
        let mut data=vec![vec![]];
        for (i,mut trace) in traces.into_iter().enumerate() {
            let mut density=vec![white[i];offsets.len()];
            if !trace.is_empty() {
                fft.process(&mut trace);
                for k in 0..harmonics.len() {
                    // Pair the two signs of each harmonic. The Nyquist bin
                    // is present only once and is shared between the signs.
                    let pair=if k==0 || 2*k==steps {1.} else {2.};
                    let power=pair*trace[k].norm_sqr();
                    if power==0. {continue;}
                    harmonics[k]+=power;
                    let hz=k as f64*f0;
                    let exponent=sources[i].exponent;
                    if k>0 {folded_white+=power/hz.powf(exponent);}
                    for (&offset,d) in offsets.iter().zip(&mut density) {
                        ensure!(offset!=hz,"phase-noise offset coincides with a folded 1/f pole at {hz} Hz");
                        *d+=power*if k==0 {offset.powf(-exponent)} else {0.5*((hz+offset).powf(-exponent)+(hz-offset).abs().powf(-exponent))};
                    }
                }
            }
            for (d,sum) in density.iter().zip(&mut total_density) {*sum+=d;}
            let s=&sources[i];
            names.push(format!("l({}:{})",s.device,s.kind));
            data.push(density.iter().zip(offsets).map(|(d,f)| 0.5*(f0/f).powi(2)*d).collect());
        }
        let total_white=source_white+folded_white;
        let total_flicker=harmonics[0];
        data[0]=total_density.iter().zip(offsets).map(|(d,f)| 10.*(0.5*(f0/f).powi(2)*d).log10()).collect();
        Ok(crate::run::Table {kind:"phasenoise".into(),sweep_name:"offset".into(),sweep:offsets.to_vec(),names,data,imag:None,
            meta:serde_json::json!({"period":orbit.period,"time": &orbit.time[..steps],"ppv_names":self.names,"ppv":ppv,
                "adjoint_periods":adjoint_periods,"phase_method":if iterative {"iterative"} else {"dense"},
                "normalization_error":normalization_error,"multipliers":multipliers,"modes":modes,
                "projected_white":source_white,"flicker_harmonics":harmonics,
                "corner": if total_white>0. && sources.iter().all(|s| s.exponent==1. || s.flicker==0.) {Some(total_flicker/total_white)} else {None},
                "white_period_jitter":(0.5*orbit.period*total_white).sqrt(),
                "phase_diffusion":0.25*(std::f64::consts::TAU*f0).powi(2)*total_white}) })
    }
}
