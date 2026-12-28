//! Periodic steady state by shooting: Newton's method on the state at the
//! start of a period, which one period of integration must return to
//! (Aprille and Trick, Proc. IEEE 60, 1972). The period is integrated with
//! the step control of the transient analysis, and the sensitivity of the
//! end state is carried along the same steps: differentiating each implicit
//! step gives A dx = alpha C1 dx1 - beta C2 dx2.
//!
//! The phase noise of a free-running circuit is computed on equal steps of
//! the two-step backward differentiation formula, which needs the charge at
//! two points, also at the seam of the period.

use crate::analysis::{LocalError, Rule, TranResult};
use crate::circuit::{Kind, Waveform};
use crate::engine::{Engine, Load};
use crate::kept::on_own_threads;
use crate::sparse::StepFactor;
use crate::periodic_grid::EventGrid;
use anyhow::{Context, Result, anyhow, bail, ensure};
use faer::{Mat, MatMut, MatRef, Par, dyn_stack::{MemStack, StackReq}, linalg::solvers::{PartialPivLu, Solve}, matrix_free::LinOp};
use num_complex::Complex64;
use rayon::prelude::*;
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
    pub method: PssMethod,
}

impl Default for PssOptions {
    fn default() -> Self { Self { period: None, steps: 256, tstab: 0.0, oscillator: false, phase: None, method: PssMethod::Gear } }
}

/// The integration formula of the period sweep: second-order backward
/// differences, or the trapezoidal rule, which has no numerical damping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all="lowercase")]
pub enum PssMethod { #[default] Gear, Trap }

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
    /// Time steps of the period, the output samples and those the step control added.
    pub points: usize,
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

pub(crate) fn interpolate(tr: &TranResult, time: f64) -> Vec<f64> {
    let hi = tr.time.partition_point(|t| *t < time).clamp(1,tr.time.len()-1);
    let f = ((time-tr.time[hi-1])/(tr.time[hi]-tr.time[hi-1])).clamp(0.0,1.0);
    tr.x[hi-1].iter().zip(&tr.x[hi]).map(|(a,b)| a + f*(b-a)).collect()
}

fn oscillator_seed(tr: &TranResult, phase: Option<usize>, nodes: usize) -> Result<(usize,f64,f64,f64)> {
    let late = tr.time.partition_point(|t| *t < 0.5*tr.time.last().unwrap());
    let range = |k: usize| tr.x[late..].iter().map(|x| x[k]).fold((f64::INFINITY,f64::NEG_INFINITY),|(l,h),v| (l.min(v),h.max(v)));
    let k = phase.or_else(|| (0..nodes).max_by(|&i,&j| {
        let (a,b) = range(i); let (c,d) = range(j); (b-a).total_cmp(&(d-c))
    })).context("an oscillator needs a phase node")?;
    let (lo,hi) = range(k);
    ensure!(hi-lo > 1e-8, "oscillator did not start: no resolved voltage swing on the phase node; supply .ic and sufficient tstab");
    // the time and the slope of each rising crossing of a level
    let rising = |level: f64| (1..tr.time.len()).filter_map(|i| {
        let (a,b,dt) = (tr.x[i-1][k],tr.x[i][k],tr.time[i]-tr.time[i-1]);
        (a < level && b >= level).then(|| (tr.time[i-1]+(level-a)/(b-a)*dt,(b-a)/dt))
    }).collect::<Vec<_>>();
    let last_two = |c: &[(f64,f64)]| (c[c.len()-1].0,c[c.len()-1].0-c[c.len()-2].0,c[c.len()-1].1);
    let mut level = 0.5*(lo+hi);
    let crossings = rising(level);
    ensure!(crossings.len() >= 3, "oscillator did not start or tstab was too short: fewer than three rising crossings");
    let (mut t,mut period,mut slope) = last_two(&crossings);
    // A node that jumps through the middle of its swing (a relaxation
    // oscillation) makes a poor start: the smallest error of the period
    // moves the end of the period across the whole jump. The orbit then
    // starts on the level, a tenth of the swing apart, that the node
    // rises through most slowly.
    if slope > 50.0*(hi-lo)/period {
        for tenth in (1..10).filter(|i| *i != 5) {
            let other = lo+(hi-lo)*tenth as f64/10.0;
            let c = rising(other);
            if c.len() < 3 { continue; }
            let (t2,p2,s2) = last_two(&c);
            if (p2/period-1.0).abs() < 0.05 && s2 < slope { (level,t,period,slope) = (other,t2,p2,s2); }
        }
    }
    Ok((k,level,period,t))
}

/// What every sweep of one shooting analysis has in common.
struct Setup {
    /// Time at which the period starts.
    base: f64,
    steps: usize,
    method: PssMethod,
    autonomous: bool,
    /// The times a sweep steps onto, as fractions of the period, each with
    /// whether a source has a corner there.
    marks: Vec<(f64,bool)>,
}

impl Setup {
    /// Length of the last interval of the period, which the history of its first step spans.
    fn seam(&self) -> f64 { 1.0-self.marks[self.marks.len()-2].0 }

    /// Whether a sweep took the last interval in one step.
    fn closes_history(&self, run: &Period) -> bool {
        (1.0-run.phase[run.phase.len()-2]-self.seam()).abs() <= 1e-9*self.seam()
    }
}

/// Where a period starts from.
#[derive(Clone)]
struct Start {
    state: Vec<f64>,
    /// The orbit one last interval before the start: the history the
    /// two-step formula takes its first step with. Without it the period
    /// starts with a short backward-Euler step.
    prior: Option<Vec<f64>>,
    /// What the switches with hysteresis remember.
    memory: Vec<bool>,
    /// The largest amount each charge and flux has had (zero: not known).
    held: Vec<[f64; 2]>,
}

/// One accepted step of the period sweep, with what its linearisation
/// needs: A dx = alpha C1 dx1 - beta C2 dx2, and - G1 dx1 for the
/// trapezoidal rule, whose previous current is minus the static residual.
struct Leg {
    factor: Arc<StepFactor>,
    rule: Rule,
    alpha: f64,
    beta: f64,
    charge: Vec<f64>,
    conductance: Vec<f64>,
    // Forcing for a unit change of log period (free-running circuits).
    period_rhs: Vec<f64>,
    // The step was taken without the points before it.
    fresh: bool,
    // The step ends on a corner of a source.
    corner: bool,
    // The step ends where a switch with hysteresis changes.
    crossing: Option<Crossing>,
    // The step ends between a crossing and the next fixed time point, and
    // keeps its length when the crossing moves.
    follows: bool,
    // Forcing for a unit move in time of the point before the step and of
    // the one before that, where such a point moves.
    before: [Vec<f64>;2],
}

impl Leg {
    fn moves(&self) -> bool { self.follows || self.crossing.is_some() }
}

/// A time point of the sweep where the control of a switch with hysteresis
/// meets its threshold. The point moves with the state: a change of the
/// control moves it by what brings the control back to the threshold.
struct Crossing {
    /// The two unknowns of the control.
    control: (i32,i32),
    /// The change of the solution for a unit move of the point in time.
    velocity: Vec<f64>,
}

impl Crossing {
    fn of(&self, x: &[f64]) -> f64 {
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        v(self.control.0)-v(self.control.1)
    }
}

/// One period integrated from a start with the step control of the
/// transient analysis. Times are fractions of the period.
struct Period {
    phase: Vec<f64>,
    wave: Vec<Vec<f64>>,
    legs: Vec<Leg>,
    // The first step used the point before the start, which is then an
    // unknown of the periodic orbit as the start itself is.
    history: bool,
    // Charge derivatives at the point before the start and at the start.
    start_charge: [Vec<f64>;2],
    // Largest magnitude of each unknown over the period.
    peak: Vec<f64>,
    // Largest amount of each charge and flux, over this period and those before it.
    held: Vec<[f64; 2]>,
    // What the switches with hysteresis remembered before the period and
    // what they remember after it.
    memory: [Vec<bool>;2],
}

impl Period {
    /// The change of the end state for a change `v` of the start and `dp`
    /// of the log period, on the time steps of this sweep. With `history`
    /// both hold the point before and then the point itself.
    fn tangent(&self, entries: &[(u32,u32)], v: &[f64], dp: f64) -> Vec<f64> {
        let n = self.wave[0].len();
        let (mut older,mut last) = if self.history { (v[..n].to_vec(),v[n..].to_vec()) } else { (vec![0.0; n],v.to_vec()) };
        let mut next = vec![0.0; n];
        let [mut c2,mut c1] = self.start_charge.each_ref().map(Vec::as_slice);
        let mut g1: &[f64] = &[];
        // how far the last point, and the one before it, move in time
        let mut moved = [0.0;2];
        for leg in &self.legs {
            next.fill(0.0);
            if dp != 0.0 { for (r,b) in next.iter_mut().zip(&leg.period_rhs) { *r = dp*b; } }
            for (by,forcing) in moved.iter().zip(&leg.before) { for (r,b) in next.iter_mut().zip(forcing) { *r += by*b; } }
            for (k,&(r,c)) in entries.iter().enumerate() {
                let mut a = leg.alpha*c1[k];
                if leg.rule == Rule::Trap { a -= g1[k]; }
                let mut y = a*last[c as usize];
                if leg.beta != 0.0 { y -= leg.beta*c2[k]*older[c as usize]; }
                next[r as usize] += y;
            }
            leg.factor.solve(&mut next);
            moved = [leg.crossing.as_ref().map_or(if leg.follows { moved[0] } else { 0.0 },|c| {
                let by = -c.of(&next)/c.of(&c.velocity);
                for (x,v) in next.iter_mut().zip(&c.velocity) { *x += by*v; }
                by
            }),moved[0]];
            std::mem::swap(&mut older,&mut last);
            std::mem::swap(&mut last,&mut next);
            c2 = c1;
            c1 = &leg.charge;
            g1 = &leg.conductance;
        }
        if self.history { older.extend(last); older } else { last }
    }

    /// The start of the period after this one.
    fn end(&self, setup: &Setup) -> Start {
        let ns = self.wave.len()-1;
        let two_step = setup.method == PssMethod::Gear && setup.closes_history(self);
        Start {
            state: self.wave[ns].clone(),
            prior: two_step.then(|| self.wave[ns-1].clone()),
            memory: self.memory[1].clone(),
            held: self.held.clone(),
        }
    }

    /// The fractions of the period at which an unknown rises through a level.
    fn rises(&self, k: usize, level: f64) -> impl Iterator<Item = f64> {
        (1..self.wave.len()).filter_map(move |i| {
            let (a,b,from,to) = (self.wave[i-1][k],self.wave[i][k],self.phase[i-1],self.phase[i]);
            (a < level && b >= level).then(|| from+(level-a)/(b-a)*(to-from))
        })
    }

    /// The orbit at a fraction of the period, on straight lines between the points.
    fn at(&self, fraction: f64) -> Vec<f64> {
        let hi = self.phase.partition_point(|p| *p < fraction).clamp(1,self.phase.len()-1);
        let f = (fraction-self.phase[hi-1])/(self.phase[hi]-self.phase[hi-1]);
        self.wave[hi-1].iter().zip(&self.wave[hi]).map(|(a,b)| a+f*(b-a)).collect()
    }
}

/// The Newton equations of shooting on the start of the period: (I - M) dx,
/// with the period column and the phase condition of a free-running circuit.
struct Closure<'a> {
    run: &'a Period,
    entries: &'a [(u32,u32)],
    phase: Option<usize>,
    scale: Vec<f64>,
}

impl Closure<'_> {
    fn product(&self, scaled: &[f64]) -> Vec<f64> {
        let v: Vec<_> = scaled.iter().zip(&self.scale).map(|(x,s)| x*s).collect();
        let m = v.len()-self.phase.is_some() as usize;
        let end = self.run.tangent(self.entries,&v[..m],if self.phase.is_some() { v[m] } else { 0.0 });
        let mut y: Vec<_> = end.iter().enumerate().map(|(i,x)| (v[i]-x)/self.scale[i]).collect();
        if let Some(k) = self.phase {
            let k = m-self.run.wave[0].len()+k;
            y.push(v[k]/self.scale[k]);
        }
        y
    }

    /// The Newton matrix, factored: for the circuits small enough to form it.
    fn factor(&self) -> PartialPivLu<f64> {
        let m = self.scale.len();
        on_own_threads(|| {
            let columns: Vec<_> = (0..m).into_par_iter().map(|k| {
                let mut unit = vec![0.0;m];
                unit[k] = 1.0;
                self.product(&unit)
            }).collect();
            Mat::from_fn(m,m,|i,k| columns[k][i]).partial_piv_lu()
        })
    }

    /// The Newton correction for a closure error, by the factored matrix
    /// or, without one, by GMRES on the products.
    fn correction(&self, error: &[f64], factor: Option<&PartialPivLu<f64>>) -> Result<Vec<f64>> {
        let m = error.len();
        // (the phase condition is scaled as the node it holds)
        let scale = |i: usize| match self.phase { Some(k) if i+1 == m => self.scale[m-1-self.run.wave[0].len()+k], _ => self.scale[i] };
        let b = Mat::from_fn(m,1,|i,_| error[i]/scale(i));
        let solution = match factor {
            Some(lu) => lu.solve(&b),
            None => {
                let mut x = Mat::zeros(m,1);
                faer_gmres::restarted_gmres(self,b.as_ref(),x.as_mut(),32.min(m),8,1e-9,1e-14,None,Par::Seq)
                    .map_err(|e| anyhow!("shooting boundary GMRES: {e}"))?;
                x
            }
        };
        let dx: Vec<_> = self.scale.iter().enumerate().map(|(i,s)| solution[(i,0)] * s).collect();
        ensure!(dx.iter().all(|v| v.is_finite()), "singular shooting boundary (undetermined periodic state)");
        Ok(dx)
    }
}

impl std::fmt::Debug for Closure<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("shooting closure") }
}

impl LinOp<f64> for Closure<'_> {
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

/// The times a sweep must step onto, as fractions of the period: the
/// evenly spaced output samples, further points to resolve (`soft`) and the
/// corners of the sources.
fn sweep_marks(steps: usize, soft: &[f64], corners: &[f64]) -> Vec<(f64,bool)> {
    let near = 1e-8/steps as f64;
    let mut all: Vec<(f64,bool,bool)> = (1..=steps).map(|j| (j as f64/steps as f64,false,true)).collect();
    all.extend(soft.iter().map(|&f| (f,false,false)));
    all.extend(corners.iter().map(|&f| (f,true,false)));
    all.retain(|m| m.0 > near && m.0 < 1.0+near);
    all.sort_by(|a,b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64,bool,bool)> = Vec::with_capacity(all.len());
    for m in all {
        match out.last_mut() {
            // An output sample keeps its exact time when another point falls on it.
            Some(last) if m.0-last.0 < near => *last = (if m.2 { m.0 } else { last.0 },last.1 || m.1,last.2 || m.2),
            _ => out.push(m),
        }
    }
    out.into_iter().map(|m| (m.0,m.1)).collect()
}

/// The closure error of a shooting iterate is judged against the tolerances
/// of a transient step, reduced by this ratio (the convention of shooting
/// solvers: `steadyratio` in Spectre's PSS has the same role and size).
const STEADY: f64 = 1e-3;

/// The first step of a period that starts without history, as a fraction of
/// the output interval: one less than a power of two, so that doubled steps
/// end on the first sample. Backward Euler takes (w h)^2/2 of the amplitude
/// of an oscillation at w; so short, once a period, that is less than one
/// part in 10^7 at a hundred steps a period.
const START: usize = 255;

/// After this many updates an oscillator whose period is known to less than half an output interval is taken as found
/// (see `at_resolution` in [`Engine::pss`]).
const PATIENCE: usize = 30;

/// The most periods shooting lets a circuit run on where Newton's method does not lead to the orbit.
const RUN_ON: usize = 256;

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
        let shortest = periods.iter().copied().fold(p,f64::min);
        ensure!(p/shortest <= 1e6, "the PSS period, {p:.3e} s, holds {:.1e} periods of the fastest source, more than the million this analysis takes; the period is in seconds, not a frequency",p/shortest);
        Ok((p,delay))
    }

    /// Corners of the pulse sources within a period that starts on a
    /// multiple of the period, as fractions of it.
    fn corners(&self, period: f64) -> Vec<f64> {
        let mut out = vec![];
        for d in &self.ckt.devices {
            let (Kind::Vsource { src, .. } | Kind::Isource { src, .. }) = &d.kind else { continue };
            let Some(Waveform::Pulse { td, tr, tf, pw, per, .. }) = &src.wave else { continue };
            if per.is_nan() || *per <= 0.0 { continue; }
            let repeats = (period/per).round().max(1.0) as usize;
            for c in [0.0,*tr,tr+pw,tr+pw+tf] {
                let first = (td+c).rem_euclid(*per);
                out.extend((0..repeats).map(|j| (first+j as f64*per)/period));
            }
        }
        out.retain(|f| *f > 0.0 && *f < 1.0);
        out.sort_by(f64::total_cmp);
        out
    }

    /// Integrate one period as the transient analysis does: the method,
    /// steps chosen by the local error, and a step that does not converge
    /// taken again shorter. The history of the two-step formula runs across
    /// the start of the period and across the corners of the sources as
    /// long as the error of the first step behind them allows it; otherwise,
    /// and always with the trapezoidal rule, the integration starts afresh
    /// there with a short backward-Euler step. Where the step control asks
    /// for no more points the steps are the output intervals, and the sum
    /// of the charge currents over the closed orbit is exactly zero: no
    /// charge is lost or invented in a mean current.
    ///
    /// With `plan`, the time steps of an earlier sweep are taken again for
    /// as long as the step control accepts them, which makes the end state a
    /// smooth function of the start state.
    fn sweep(&mut self, setup: &Setup, from: &Start, period: f64, plan: Option<&Period>) -> Result<Period> {
        let n = self.n;
        let o = self.ckt.options.clone();
        let gmin = o.gmin;
        let Setup { base,steps,.. } = *setup;
        let use_trap = setup.method == PssMethod::Trap;
        let hmax = 1.0/steps as f64;
        let hmin = 1e-13*(base+period)/period;
        self.landing = STEADY;
        // (output intervals of full length share one step length to the last bit)
        let seconds = |width: f64| if (width-hmax).abs() <= 1e-9*hmax { period/steps as f64 } else { width*period };
        let mut ac = self.complex_solver_for_batch();
        let mut start_charge = [vec![],vec![]];
        let mut xprev: Option<(Vec<f64>,f64)> = None;
        let mut error = LocalError::new(from.held.clone());
        // (the point `x` before the first step, `step` after the one before it)
        let start_at = |e: &mut Engine, error: &mut LocalError, x: &[f64], time: f64, step: Option<f64>| -> Result<()> {
            e.load_at_bias(x,&Load { time, tran_op: true, ..Load::dc(gmin) })?;
            e.load(x,&Load { dc: false, time, ..Load::dc(gmin) });
            error.join(e,x,step);
            e.accept(x);
            Ok(())
        };
        if let Some(prior) = &from.prior {
            start_at(self,&mut error,prior,base-setup.seam()*period,None)?;
            self.load_in_time(prior,1.0,&mut ac);
            start_charge[0] = ac.values.iter().map(|z| z.im).collect();
            xprev = Some((prior.clone(),seconds(setup.seam())));
        }
        // A switch with hysteresis starts the period in the state the period before left it in.
        self.set_switch_memory(&from.memory);
        start_at(self,&mut error,&from.state,base,xprev.as_ref().map(|(_,seam)| *seam))?;
        self.take_breakpoints();
        self.load_in_time(&from.state,1.0,&mut ac);
        start_charge[1] = ac.values.iter().map(|z| z.im).collect();
        let check_time = self.ckt.devices.iter().any(|d| matches!(&d.kind,Kind::Behav {prog,..} if prog.uses_time()));
        let mut x = from.state.clone();
        let mut run = Period { phase: vec![0.0], wave: vec![x.clone()], legs: vec![], history: false, start_charge, peak: x.iter().map(|v| v.abs()).collect(), held: vec![], memory: [from.memory.clone(),vec![]] };
        let mut marks = setup.marks.clone();
        let mut next_mark = 0usize;
        let mut plan = plan;
        let mut t = 0.0;
        let mut h = hmax;
        let mut trap = false;
        // The step starts at the start of the period or on a corner: what lies before may not describe what follows.
        let mut edge = true;
        let mut afresh = xprev.is_none();
        let mut last_static: Vec<f64> = vec![];
        // a linear circuit has one matrix for each step length
        let mut factors: Vec<(u64,Arc<StepFactor>)> = vec![];
        // the marks a switch with hysteresis asked for: where its control would cross the threshold
        let mut crossings: Vec<f64> = vec![];
        // how far the last point lies from where the plan had it
        let mut drift = 0.0;
        while t < 1.0-1e-12 {
            while next_mark < marks.len() && marks[next_mark].0 <= t*(1.0+1e-12)+1e-300 { next_mark += 1; }
            if std::mem::take(&mut afresh) {
                xprev = None;
                if self.jumps.1 { error.forget(); } else { error.corner(); }
                trap = false;
                h = if t == 0.0 { hmax/START as f64 } else {
                    let gap = marks[next_mark..].iter().find(|m| m.1).map_or(1.0,|m| m.0)-t;
                    h.min(0.05*gap.max(hmin*100.0)).min(hmax/10.0)
                }.max(hmin*10.0);
            }
            let done = run.legs.len();
            // A step up to a fixed time point takes up what the crossing before it has moved.
            plan = plan.filter(|p| p.legs.get(done).is_some_and(|leg| {
                let planned = p.phase[done+1]-p.phase[done];
                leg.moves() || (0.3..1.7).contains(&((p.phase[done+1]-t)/planned))
            }));
            let after_crossing = run.legs.last().is_some_and(Leg::moves);
            let (mut width,mut tn,rule,corner,crosses,follows) = if let Some(p) = plan {
                let leg = &p.legs[done];
                if leg.fresh && xprev.take().is_some() { error.corner(); }
                let planned = p.phase[done+1]+if leg.moves() { drift } else { 0.0 };
                (planned-t,planned,leg.rule,leg.corner,leg.crossing.is_some(),leg.follows)
            } else {
                h = h.min(hmax);
                let (target,corner) = marks.get(next_mark).copied().unwrap_or((1.0,false));
                let rule = if xprev.is_none() || use_trap && !trap { Rule::Euler } else if use_trap && !error.rings { Rule::Trap } else { Rule::Gear };
                // Equal steps to the next time to step onto: one step where
                // the step control, which takes a step again only when it
                // should have been markedly shorter, can be expected to
                // accept it, and none longer than 2.3 times the step before
                // (the two-step formula is stable up to a ratio of 2.414).
                let mut pieces = ((target-t)/h-0.5).ceil();
                if let Some((_,before)) = &xprev { pieces = pieces.max(((target-t)*period/(2.0*before)-0.15).ceil()); }
                if pieces <= 1.0 { (target-t,target,rule,corner,crossings.contains(&target),false) } else { ((target-t)/pieces,t+(target-t)/pieces,rule,false,false,after_crossing) }
            };
            let mut dt = seconds(width);
            let mut time = base+tn*period;
            let fresh = xprev.is_none();
            let xp: Option<Vec<f64>> = xprev.as_ref().map(|(xo,ho)| (0..n).map(|i| x[i]+(x[i]-xo[i])*dt/ho).collect());
            let mut xn = xp.clone().unwrap_or_else(|| x.clone());
            let behind = xprev.as_ref().map(|(_,ho)| *ho);
            let formula = |dt: f64, ho: f64, time: f64| match rule {
                Rule::Gear if behind.is_some() => Load::gear(dt,ho,time,gmin),
                _ => Load { dc: false, a0: if rule == Rule::Trap { 2.0/dt } else { 1.0/dt }, trap: rule == Rule::Trap, time, ..Load::dc(gmin) },
            };
            let ho = behind.unwrap_or(dt);
            let mut ld = formula(dt,ho,time);
            if let Err(e) = self.newton(&mut xn,ld,o.itl4.max(30)) {
                plan = None;
                trap = false;
                if edge && !fresh { afresh = true; continue; }
                h = width/8.0;
                ensure!(h >= hmin, "the time step fell below {:.3e} s at {:.6e} s after the start of the period ({e})",hmin*period,t*period);
                continue;
            }
            // The local error of the step, by the measure of the transient analysis.
            let (fit,own) = error.fit(self,&xn,&ld,dt,rule).unwrap_or((2.0,true));
            // (the steps of a plan were chosen on an orbit beside this one: they stand up to twice that error)
            let least = if own && rule != Rule::Euler { 0.6 } else { 0.45 }*if plan.is_some() { 0.8 } else { 1.0 };
            if fit < least && width > 32.0*hmin {
                plan = None;
                if edge && !fresh { afresh = true; } else { h = width*fit.clamp(0.2,0.7); }
                continue;
            }
            // Where the step ends on the crossing of a switch, its end is moved to
            // the time at which the control meets the threshold. The next time to
            // step onto stays beyond it.
            let mut crossing = None;
            if crosses {
                let beyond = match plan { Some(p) => (done+1..p.legs.len()).find(|&i| !p.legs[i].moves()).map(|i| p.phase[i+1]), None => marks[next_mark..].iter().map(|m| m.0).find(|f| *f > tn && !crossings.contains(f)) }.unwrap_or(1.0);
                for _ in 0..12 {
                    let Some((p,q,left,near)) = self.nearest_crossing(&xn) else { break };
                    let mut velocity = self.forcing(&xn,&formula,[dt,ho,time],[1.0,0.0,1.0]);
                    self.load(&xn,&ld);
                    self.solver.factor()?;
                    self.solver.save_factor().solve(&mut velocity);
                    let found = Crossing { control: (p,q), velocity };
                    let shift = left/found.of(&found.velocity);
                    if !shift.is_finite() || shift <= -0.9*dt || tn+shift/period >= beyond-10.0*hmin { break; }
                    if left.abs() < 0.1*near || shift.abs() <= 4.0*f64::EPSILON*time {
                        self.expect_crossing();
                        crossing = Some(found);
                        break;
                    }
                    let mut moved = xn.clone();
                    for (x,v) in moved.iter_mut().zip(&found.velocity) { *x += shift*v; }
                    let to = (dt+shift,tn+shift/period);
                    let shifted = formula(to.0,ho,base+to.1*period);
                    if self.newton(&mut moved,shifted,o.itl4.max(30)).is_err() { break; }
                    (xn,ld,dt,tn,time,width) = (moved,shifted,to.0,to.1,base+to.1*period,width+shift/period);
                }
                error.fit(self,&xn,&ld,dt,rule);
            }
            let mut period_rhs = vec![];
            if setup.autonomous {
                // minus the static residual: the charge derivative of the step, which scales with 1/period
                self.load(&xn,&Load { a0: 0.0, a2: 0.0, trap: false, ..ld });
                let now = self.remainder(&xn);
                period_rhs.clone_from(&now);
                if rule == Rule::Trap { for (a,b) in period_rhs.iter_mut().zip(&last_static) { *a += b; } }
                last_static = now;
            }
            let mut before = [vec![],vec![]];
            if after_crossing { before[0] = self.forcing(&xn,&formula,[dt,ho,time],if follows { [0.0,1.0,1.0] } else { [-1.0,1.0,0.0] }); }
            if done > 1 && !fresh && run.legs[done-2].moves() { before[1] = self.forcing(&xn,&formula,[dt,ho,time],[0.0,-1.0,0.0]); }
            self.load(&xn,&ld);
            if check_time { self.check_formula_period(period)?; }
            self.accept(&xn);
            error.accept();
            if !self.jumps.1 { crossing = None; }
            if crosses && crossing.is_none() { plan = None; }
            let key = ld.a0.to_bits();
            let factor = if let Some((_,f)) = factors.iter().find(|(k,_)| self.linear && *k == key) {
                f.clone()
            } else {
                self.solver.factor()?;
                let f = Arc::new(self.solver.save_factor());
                if self.linear && factors.len() < 64 { factors.push((key,f.clone())); }
                f
            };
            self.load_in_time(&xn,1.0,&mut ac);
            let charge = ac.values.iter().map(|z| z.im).collect();
            let conductance = if use_trap { ac.values.iter().map(|z| z.re).collect() } else { vec![] };
            let (alpha,beta) = match rule { Rule::Euler => (1.0/dt,0.0), Rule::Trap => (2.0/dt,0.0), Rule::Gear => (ld.a0+ld.a2,ld.a2) };
            if done == 0 { run.history = !fresh; }
            run.legs.push(Leg { factor, rule, alpha, beta, charge, conductance, period_rhs, fresh, corner, crossing, follows, before });
            if let Some(p) = plan { drift = tn-p.phase[done+1]; }
            for i in 0..n {
                run.peak[i] = run.peak[i].max(xn[i].abs());
            }
            t = tn;
            run.phase.push(tn);
            run.wave.push(xn.clone());
            xprev = Some((std::mem::replace(&mut x,xn),dt));
            h = width*fit.clamp(0.3,2.0);
            edge = corner;
            // Behind a switch that has just changed the integration starts afresh:
            // the slopes of before would be carried on, in a curve as smooth as
            // the error estimate expects.
            if corner && use_trap || self.jumps.1 { afresh = true; } else { trap = use_trap; }
            // Time points asked for by elements come before the next one of the plan.
            let requests = self.take_requests();
            // (a new prediction of a crossing takes the place of the one before)
            if run.legs[done].crossing.is_some() || requests.iter().any(|r| r.1) {
                marks.retain(|m| m.0 <= t || m.1 || !crossings.contains(&m.0));
                next_mark = next_mark.min(marks.len());
                crossings.clear();
            }
            for (wanted,crosses) in requests {
                let f = (wanted-base)/period;
                // (the plan has this crossing, and will find where it is now)
                if crosses && plan.is_some_and(|p| (done+1..p.legs.len().min(done+5)).any(|i| p.legs[i].crossing.is_some() && (p.phase[i+1]+drift-f).abs() < width)) { continue; }
                // The crossing was asked for a millionth of the way beyond the threshold. Where the switching instants
                // were located before, one of their times is the same instant, and a step from one to the other would
                // be too short for the conductances in it to count beside the capacitances.
                if crosses {
                    let sample = |m: f64| (m*steps as f64-(m*steps as f64).round()).abs() < 1e-8;
                    marks.retain(|m| m.0 <= t || m.1 || sample(m.0) || (m.0-f).abs() > 3e-6*(f-t));
                    next_mark = next_mark.min(marks.len());
                }
                let i = marks.partition_point(|m| m.0 < f);
                let near = |m: Option<&(f64,bool)>| m.is_some_and(|m| (m.0-f).abs() <= 1e-9*hmax);
                if f <= t+10.0*hmin || f >= 1.0 || near(marks.get(i)) || i > 0 && near(marks.get(i-1)) { continue; }
                marks.insert(i,(f,false));
                if crosses { crossings.push(f); }
                if plan.is_some_and(|p| p.phase.get(done+2).is_some_and(|next| *next > f)) { plan = None; }
            }
        }
        run.memory[1] = self.switch_memory();
        run.held = error.peak().to_vec();
        Ok(run)
    }

    /// What a unit move of the points of a step in time adds to the right side
    /// of its linearised equations at the solution `x`. `at` holds the step,
    /// the step before it and the time, `rate` how each of them changes.
    fn forcing(&mut self, x: &[f64], formula: &impl Fn(f64,f64,f64) -> Load, at: [f64;3], rate: [f64;3]) -> Vec<f64> {
        let by = 1e-5*at[0].min(at[1]);
        let mut side = |by: f64| {
            let [dt,ho,time] = std::array::from_fn(|i| at[i]+by*rate[i]);
            self.load(x,&formula(dt,ho,time));
            let mut r = self.rhs.clone();
            for (&(i,j),g) in self.solver.pattern.entries.iter().zip(&self.solver.values) { r[i as usize] -= g*x[j as usize]; }
            r
        };
        let (ahead,back) = (side(by),side(-by));
        ahead.iter().zip(&back).map(|(a,b)| (a-b)/(2.0*by)).collect()
    }

    /// One period on time steps of its own choice. Its history is kept only
    /// where the period ends with the interval the history spans, so that
    /// both points can be closed.
    fn free_sweep(&mut self, setup: &Setup, from: &Start, period: f64) -> Result<Period> {
        let run = self.sweep(setup,from,period,None)?;
        if run.history && !setup.closes_history(&run) { return self.sweep(setup,&Start { prior: None, ..from.clone() },period,None); }
        Ok(run)
    }

    /// Uniform two-history BDF2 steps from two successive orbit samples: the
    /// linearisation the periodic noise analyses propagate.
    pub(crate) fn shoot(&mut self, start: &[f64], period: f64, base: f64, steps: usize, autonomous: bool) -> Result<Sweep> {
        let n = self.n;
        let h = period / steps as f64;
        let gmin = self.ckt.options.gmin;
        let mut ac = self.complex_solver_for_batch();
        let mut initial_c = [vec![],vec![]];
        for (j,x) in start.chunks_exact(n).enumerate() {
            let ld = Load { time: base - (1-j) as f64*h, tran_op: true, ..Load::dc(gmin) };
            self.load_at_bias(x,&ld)?;
            self.accept(x);
            self.load_in_time(x,1.0,&mut ac);
            initial_c[j] = ac.values.iter().map(|z| z.im).collect();
        }
        let mut x = start[n..].to_vec();
        let mut sweep = Sweep { wave: vec![x.clone()], initial_c, steps: Vec::with_capacity(steps), h };
        let check_time = self.ckt.devices.iter().any(|d| matches!(&d.kind,Kind::Behav {prog,..} if prog.uses_time()));
        for i in 1..=steps {
            let ld = Load::gear(h,h,base + period*(i as f64/steps as f64),gmin);
            self.newton(&mut x,ld,self.ckt.options.itl4.max(30))
                .with_context(|| format!("step {i} of the {steps} equal steps the periodic noise analysis takes along the orbit (a finer orbit, steps=N, resolves a faster edge)"))?;
            self.load(&x,&ld);
            if check_time { self.check_formula_period(period)?; }
            self.accept(&x);
            let factor = if self.linear && i > 1 {
                sweep.steps[0].factor.clone()
            } else {
                self.solver.factor()?;
                Arc::new(self.solver.save_factor())
            };
            self.load_in_time(&x,1.0,&mut ac);
            let charge = ac.values.iter().map(|z| z.im).collect();
            let mut period_rhs = vec![];
            if autonomous {
                self.load(&x,&Load { a0: 0.0, a2: 0.0, ..ld });
                period_rhs = self.rhs.clone();
                for (&(r,c),g) in self.solver.pattern.entries.iter().zip(&self.solver.values) {
                    period_rhs[r as usize] -= g*x[c as usize];
                }
            }
            sweep.steps.push(Step {factor,charge,period_rhs,history:[2.,0.5],dt:h});
            sweep.wave.push(x.clone());
        }
        Ok(sweep)
    }

    /// The tolerance of a transient step on each unknown, for signals of
    /// the given peak size (a voltage counts as at least a hundredth of the
    /// largest one, as in the step control of the transient analysis).
    fn step_tolerance(&self, peak: &[f64]) -> Vec<f64> {
        let o = &self.ckt.options;
        let floor = 0.01*peak.iter().zip(&self.is_voltage).filter(|(_,v)| **v).map(|(p,_)| *p).fold(0.0,f64::max);
        peak.iter().zip(&self.is_voltage).map(|(p,v)| if *v { o.reltol*p.max(floor)+o.vntol } else { o.reltol*p+o.abstol }).collect()
    }

    /// Driven or autonomous periodic steady state by Newton shooting.
    pub fn pss(&mut self, opts: &PssOptions) -> Result<PssResult> {
        self.check_periodic_devices("PSS")?;
        ensure!(opts.steps >= 8 && opts.tstab.is_finite() && opts.tstab >= 0.0, "PSS needs at least eight steps and a nonnegative tstab");
        ensure!(opts.oscillator || opts.phase.is_none(), "a phase node applies to free-running PSS");
        if let Some(name) = self.ckt.devices.iter().find(|d| matches!(d.kind,Kind::Behav {mode:crate::circuit::BMode::Derivative {backward:true},..})).filter(|_| opts.method==PssMethod::Trap).map(|d| d.name.split('#').next().unwrap_or_default()) {
            anyhow::bail!("PSS with method=trap does not support ddt() in the formula of {name}, which is taken by backward differences: use method=gear");
        }
        let (mut period,delay) = self.drive_period(opts)?;
        let n = self.n;
        ensure!(n > 0, "PSS needs at least one circuit unknown");
        let steps = opts.steps;
        let corners = if opts.oscillator { vec![] } else { self.corners(period) };
        let mut setup = Setup { base: 0.0, steps, method: opts.method, autonomous: opts.oscillator, marks: sweep_marks(steps,&[],&corners) };
        let two_step = opts.method == PssMethod::Gear;
        let mut phase = None;
        let mut level = 0.0;
        // The orbit a transient ends on: its state at `time`, the one before it, and the largest values of its last period.
        let from_transient = |tr: &TranResult, time: f64, period: f64, seam: f64, memory: Vec<bool>| {
            Start {
                state: interpolate(tr,time),
                prior: two_step.then(|| interpolate(tr,time-seam*period)),
                memory,
                held: vec![[0.0; 2]; n],
            }
        };
        let mut at = if opts.oscillator {
            let k = opts.phase.as_ref().map(|node| self.ckt.find_node(node).and_then(|k| k.checked_sub(1))
                .with_context(|| format!("unknown oscillator phase node {node}"))).transpose()?;
            let span = if opts.tstab > 0.0 { opts.tstab } else { 20.0*period };
            let startup_h = period/64.0;
            let tr = self.tran(startup_h,span,0.0,Some(startup_h),true)?;
            let (k,l,p,t) = oscillator_seed(&tr,k,self.ckt.nodes.len()-1)?;
            phase = Some(k); level = l; period = p;
            from_transient(&tr,t,p,setup.seam(),self.switch_memory())
        } else {
            // The orbit starts on a multiple of the period, after tstab and
            // after every source has started: its time axis is the netlist's
            // time less a whole number of periods.
            setup.base = (opts.tstab.max(delay)/period*(1.0-1e-12)).ceil()*period;
            if setup.base > 0.0 {
                let h = period/steps as f64;
                let tr = self.tran(h,setup.base,setup.base-period,Some(h),false)?;
                from_transient(&tr,setup.base,period,setup.seam(),self.switch_memory())
            } else {
                let x = self.op_for(true)?.x;
                Start { prior: two_step.then(|| x.clone()), state: x, memory: self.switch_memory(), held: vec![[0.0; 2]; n] }
            }
        };
        // Switch transitions are located on a first orbit and resolved on a second.
        let mut locate = !opts.oscillator && self.ckt.devices.iter().any(|d| matches!(d.kind,Kind::Switch {..}));
        // The time steps are chosen once more on the converged orbit, which stands if the new steps do not lead to another.
        let mut settled = false;
        let mut found: Option<(Start,f64,Period)> = None;
        let matrix_free = n > 200;
        let entries = self.solver.pattern.entries.clone();
        // The end of a period less its start, with the point before each when `pair`, and the phase condition.
        let gap = |run: &Period, at: &Start, pair: bool| {
            let ns = run.wave.len()-1;
            let mut r = vec![];
            if let Some(prior) = at.prior.as_ref().filter(|_| pair) { r.extend(run.wave[ns-1].iter().zip(prior).map(|(a,b)| a-b)); }
            r.extend(run.wave[ns].iter().zip(&at.state).map(|(a,b)| a-b));
            if let Some(k) = phase { r.push(level-at.state[k]); }
            r
        };
        let free = phase.is_some() as usize;
        // (the phase condition is judged as its node is)
        let largest_ratio = |r: &[f64], tol: &[f64]| r.iter().enumerate().map(|(i,v)| v.abs()/tol[if i+free < r.len() { i%n } else { phase.unwrap_or(i%n) }]).fold(0.0,f64::max);
        // The closure error as the next period carries it. What an unknown
        // without memory holds at the end of a period (the voltage across an
        // inductor a diode has just released) jumps when the orbit changes
        // regime, and has no influence on the period that follows.
        let carried = |run: &Period, error: &[f64]| {
            let m = error.len()-free;
            let mut r = run.tangent(&entries,&error[..m],0.0);
            r.extend(&error[m..]);
            r
        };
        let mut run = self.free_sweep(&setup,&at,period).context("PSS, the first period")?;
        let mut iteration = 0;
        // the last full Newton update reduced the closure error by less than half
        let mut slow = false;
        // this period starts where a Newton update put it
        let mut updated = false;
        // Newton updates in a row along which no step brought the orbit nearer to closing
        let mut stuck = 0u32;
        // periods the circuit ran on in place of a Newton update
        let mut run_on = 0;
        loop {
            // (the period was started without the point before it, or could not use it)
            if !run.history { at.prior = None; }
            let m = if run.history { 2*n } else { n };
            let error = gap(&run,&at,run.history);
            let tol = self.step_tolerance(&run.peak);
            let mut converged = self.linear && updated && largest_ratio(&error,&tol) <= STEADY;
            // the circuit runs on for a period, as a transient would
            let mut advance = false;
            if !converged {
                let point: Vec<f64> = at.prior.iter().flatten().chain(&at.state).copied().collect();
                let end: Vec<f64> = run.wave[run.wave.len()-m/n..].concat();
                let mut scale: Vec<_> = (0..m).map(|i| point[i].abs().max(end[i].abs()).max(if self.is_voltage[i%n] { 1.0 } else { 1e-3 })).collect();
                if phase.is_some() { scale.push(1.0); }
                let closure = Closure { run: &run, entries: &entries, phase, scale };
                let factor = (!matrix_free).then(|| closure.factor());
                let correction = closure.correction(&error,factor.as_ref())?;
                // The update is within the tolerance: the orbit is found, and the update is still applied.
                let reltol = self.ckt.options.reltol;
                let within = |ratio: f64| (0..m).all(|i| correction[i].abs() <= ratio*tol[i%n]) && (!opts.oscillator || correction[m].abs() <= ratio*reltol);
                let small = within(STEADY);
                // The size of a Newton correction as the next period carries it, and of its change of the period.
                let moved = |d: &[f64], tol: &[f64]| {
                    let end = run.tangent(&entries,&d[..m],0.0);
                    (0..m).map(|i| end[i].abs()/tol[i%n]).fold(0.0,f64::max).max(if opts.oscillator { d[m].abs()/reltol } else { 0.0 })
                };
                // A relaxation oscillator switches within a step or two, and where the steps lie moves that instant
                // from one sweep to the next: the period then has no more digits than these, however often the start
                // is updated. Such an orbit is found when its start stands and its period does to a part of a step.
                let at_resolution = opts.oscillator && iteration >= PATIENCE
                    && (0..m).all(|i| correction[i].abs() <= tol[i%n]) && correction[m].abs() <= 0.5/steps as f64;
                if at_resolution || slow && within(1.0) {
                    // (`slow`: rounding in the sweep keeps the closure error where it is)
                    converged = true;
                } else if opts.oscillator && correction[m].abs() > 0.1 {
                    // The period of a running oscillator is known better than that.
                    advance = true;
                } else {
                    let mut damping = 1.0;
                    let accepted = loop {
                        let mut prior: Vec<_> = (0..m).map(|i| point[i]+damping*correction[i]).collect();
                        let state = prior.split_off(m-n);
                        let trial = Start { state, prior: run.history.then_some(prior), memory: run.memory[1].clone(), held: run.held.clone() };
                        let trial_period = if opts.oscillator { period*(damping*correction[m]).clamp(-0.5,0.5).exp() } else { period };
                        // A trial the sweep cannot integrate, or cannot start from, is a step too long.
                        if let Ok(next) = self.sweep(&setup,&trial,trial_period,Some(&run)) && (!run.history || setup.closes_history(&next)) {
                            // Both closure errors on the scale of the larger signals of the two orbits.
                            let both: Vec<_> = run.peak.iter().zip(&next.peak).map(|(a,b)| a.max(*b)).collect();
                            let common = self.step_tolerance(&both);
                            let after = gap(&next,&trial,run.history);
                            let (now,then) = (largest_ratio(&carried(&run,&error),&common),largest_ratio(&carried(&run,&after),&common));
                            // An orbit that closes within the tolerance of a transient step can
                            // still be far from the periodic one (a resonator of high quality
                            // factor returns to within the tolerance from far off its steady
                            // amplitude), and its closure error then no longer measures the
                            // distance. The step is judged there by the Newton correction it
                            // leaves on the same linearisation (the natural monotonicity test,
                            // Deuflhard, Newton Methods for Nonlinear Problems, section 3.3).
                            let natural = then >= now && now <= 1.0 && closure.correction(&after,factor.as_ref())
                                .is_ok_and(|left| moved(&left,&common) <= (1.0-0.25*damping)*moved(&correction,&common));
                            if then < now || then <= STEADY || (small && damping == 1.0) || natural { break Some((trial,trial_period,next,if now > 0.0 { then/now } else { 1.0 },natural)); }
                        }
                        damping *= 0.5;
                        if damping < 1.0/16.0 { break None; }
                    };
                    match accepted {
                        // (the update did not improve an orbit that already closes to rounding)
                        Some((_,_,_,reduction,_)) if small && reduction >= 1.0 => converged = true,
                        Some((trial,trial_period,next,reduction,natural)) => {
                            slow = damping == 1.0 && reduction > 0.5 && !natural;
                            stuck = 0;
                            at = trial;
                            period = trial_period;
                            run = next;
                            updated = true;
                            iteration += 1;
                            converged = small;
                        }
                        None if within(1.0) => converged = true,
                        // No step along the Newton direction brings the orbit nearer to
                        // closing (the direction of one regime does not hold in the next).
                        None => advance = true,
                    }
                }
                // Where the end of the period hangs on its start by a large factor (a
                // comparator that switches within one time step), a small update does not
                // make the orbit close.
                if converged && !at_resolution && largest_ratio(&gap(&run,&at,run.history),&self.step_tolerance(&run.peak)) > 1.0 { (converged,advance) = (false,true); }
            }
            if !converged && (advance || iteration >= 50) && let Some(orbit) = found.take() {
                (at,period,run) = orbit;
                (converged,advance) = (true,false);
            }
            let mut periods = 0;
            if advance {
                // One period after the first failure, twice as many after each further one in a row.
                periods = 1 << stuck.min(5);
                stuck += 1;
            } else if converged && run.memory[0] != run.memory[1] {
                // A switch with hysteresis ends the period of a periodic orbit in the state it began it in.
                converged = false;
                periods = 1;
            }
            run_on += periods;
            ensure!(converged || iteration < 50 && run_on <= RUN_ON, "shooting failed after {iteration} updates of the start state and {run_on} periods, closure error {:.3e} times the tolerance of a transient step; start nearer the steady state with a longer tstab, or resolve the fastest transition with more steps or a smaller reltol",
                largest_ratio(&gap(&run,&at,run.history),&self.step_tolerance(&run.peak)));
            let after = || format!("PSS, a period after {iteration} updates of the start state");
            if let Some(k) = phase && periods > 0 {
                // A free-running circuit does not keep the period it is given. The first sweep
                // runs to where the phase node rises through its level, each further one from
                // there to the next rise, which is its period.
                for j in 0..=periods {
                    at = run.end(&setup);
                    // (the point before the start lies an interval of this period behind it, not of that one)
                    let ahead = self.free_sweep(&setup,&Start { prior: None, ..at.clone() },1.5*period).with_context(after)?;
                    let next = ahead.rises(k,level).map(|f| 1.5*f).filter(|f| *f > 0.25).min_by(|a,b| (a-1.0).abs().total_cmp(&(b-1.0).abs())).unwrap_or(1.0)*period;
                    run = self.free_sweep(&setup,&at,next).with_context(after)?;
                    if j > 0 { period = next; }
                }
            } else {
                for _ in 0..periods {
                    at = run.end(&setup);
                    run = self.free_sweep(&setup,&at,period).with_context(after)?;
                }
            }
            if periods > 0 {
                (slow,updated) = (false,false);
                iteration += 1;
            }
            if !converged { continue; }
            let out: Vec<usize> = (0..=steps).map(|j| {
                let f = j as f64/steps as f64;
                run.phase.partition_point(|p| *p < f-1e-9/steps as f64)
            }).collect();
            if std::mem::take(&mut locate) {
                let uniform: Vec<Vec<f64>> = out.iter().map(|&i| run.wave[i].clone()).collect();
                if let Some(mesh) = self.event_grid(&uniform,setup.base,period) {
                    let soft: Vec<f64> = mesh.time.iter().map(|t| t/period).collect();
                    let resolved = sweep_marks(steps,&soft,&corners);
                    if resolved.len() > setup.marks.len() {
                        setup.marks = resolved;
                        let mut next = run.end(&setup);
                        next.prior = two_step.then(|| run.at(1.0-setup.seam()));
                        at = next;
                        run = self.free_sweep(&setup,&at,period).context("PSS, resolving the switch transitions")?;
                        (slow,updated,settled) = (false,false,true);
                        continue;
                    }
                }
            }
            // The step control added points on the way here, for the orbits it met: the orbit
            // must not depend on that way, so its steps are chosen afresh.
            let points = run.phase.len()-1;
            if points > steps && !settled {
                settled = true;
                let next = run.end(&setup);
                let chosen = self.free_sweep(&setup,&next,period).context("PSS, the steps of the converged orbit")?;
                let same = chosen.history == run.history && chosen.phase.len() == run.phase.len() && chosen.phase.iter().zip(&run.phase).all(|(a,b)| (a-b).abs() <= 1e-9/steps as f64);
                if !same {
                    found = Some((std::mem::replace(&mut at,next),period,std::mem::replace(&mut run,chosen)));
                    (slow,updated) = (false,false);
                    continue;
                }
            }
            if let Some(k) = phase {
                let swing = run.wave.iter().map(|x| (x[k]-level).abs()).fold(0.0,f64::max);
                ensure!(swing > 1e-8, "oscillator shooting collapsed to a DC solution");
            }
            // (the last sweep may have been a trial: the engine is left as the orbit leaves it)
            self.set_switch_memory(&run.memory[1]);
            let size = |i: usize| if self.is_voltage[i] { 1.0 } else { 1e-3 };
            let mismatch = run.wave[points].iter().zip(&at.state).enumerate().map(|(i,(a,b))| (a-b).abs()/a.abs().max(b.abs()).max(size(i))).fold(0.0,f64::max);
            let mesh = EventGrid { time: run.phase.iter().map(|f| f*period).collect(), output: out };
            let wave: Vec<Vec<f64>> = mesh.output.iter().map(|&i| run.wave[i].clone()).collect();
            let fft = rustfft::FftPlanner::new().plan_fft_forward(steps);
            let harmonics = (0..n).map(|s| {
                let mut z: Vec<_> = wave[..steps].iter().map(|x| Complex64::from(x[s])).collect();
                fft.process(&mut z);
                z.truncate(steps/2+1);
                for bin in &mut z { *bin /= steps as f64; }
                z
            }).collect();
            let time = (0..=steps).map(|j| period*j as f64/steps as f64).collect();
            let resolved = (points > steps).then_some((mesh,run.wave));
            return Ok(PssResult { start_time: setup.base, period, time, x: wave, resolved, harmonics, iterations: iteration, mismatch, matrix_free, points });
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
            // (one update of the first period, one more of the period that the history runs through)
            assert!(r.iterations <= 2 && r.points == steps && r.mismatch < 1e-13,"{} updates, {} points, {:e}",r.iterations,r.points,r.mismatch);
        }
    }

    #[test]
    fn a_period_with_moving_switching_instants_has_the_sensitivity_of_its_differences() {
        // A relaxation oscillation: the switch discharges the capacitor from
        // 7 V to 3 V, at instants that depend on the start and the period.
        let mut e = Engine::new(parse("t\nv1 a 0 10\nr1 a x 10k\nc1 x 0 10n\ns1 x 0 x 0 sw\n.model sw sw(ron=50 roff=1e12 vt=5 vh=2)\n.options reltol=1e-5\n").unwrap()).unwrap();
        let n = e.n;
        let k = e.unknown("v(x)").unwrap();
        let entries = e.solver.pattern.entries.clone();
        for method in [PssMethod::Gear,PssMethod::Trap] {
            let setup = Setup { base: 0.0, steps: 128, method, autonomous: true, marks: sweep_marks(128,&[],&[]) };
            let mut state = vec![0.0;n];
            state[e.unknown("v(a)").unwrap()] = 10.0;
            state[k] = 5.0;
            state[e.unknown("i(v1)").unwrap()] = -5e-4;
            let start = Start { state, prior: None, memory: vec![false], held: vec![[0.0; 2]; n] };
            let period = 8.5e-5;
            let run = e.sweep(&setup,&start,period,None).unwrap();
            assert_eq!(run.legs.iter().filter(|l| l.crossing.is_some()).count(),2);
            let mut end = |dv: f64, dp: f64| {
                let mut from = start.clone();
                from.state[k] += dv;
                let moved = e.sweep(&setup,&from,period*dp.exp(),Some(&run)).unwrap();
                assert_eq!(moved.legs.len(),run.legs.len());
                moved.wave.last().unwrap()[k]
            };
            let by = 1e-4;
            let mut unit = vec![0.0;n];
            unit[k] = 1.0;
            for (differences,tangent) in [
                ((end(by,0.0)-end(-by,0.0))/(2.0*by),run.tangent(&entries,&unit,0.0)[k]),
                ((end(0.0,by)-end(0.0,-by))/(2.0*by),run.tangent(&entries,&vec![0.0;n],1.0)[k]),
            ] {
                // (the instants are found to some 1e-8 V, and the differences are of 1e-4 V)
                assert!((differences/tangent-1.0).abs() < 1e-4,"{differences} {tangent}");
            }
        }
    }

    #[test]
    fn a_period_with_capacitors_between_open_switches() {
        // C1 takes a charge from the supply through the output and gives it to the output, once in 1 us each. Between
        // the two it hangs on the off conductances of the switches, and the voltage it has against ground moves by
        // volts from step to step; no charge depends on it.
        let mut e = Engine::new(parse("converter\nVin in 0 5\nVp1 p1 0 pulse(0 1 9n 2n 2n 478n 1u)\nVp2 p2 0 pulse(0 1 509n 2n 2n 478n 1u)\n\
            S1 in a p1 0 sw\nS2 b out p1 0 sw\nS3 a out p2 0 sw\nS4 b 0 p2 0 sw\nC1 a b 10n\nCo out 0 1u\nRl out 0 250\n.model sw sw (ron=1 roff=1e12 vt=0.5 vh=0.1)\n").unwrap()).unwrap();
        for method in [PssMethod::Gear,PssMethod::Trap] {
            let r = e.pss(&PssOptions { steps: 200, method, ..Default::default() }).unwrap();
            let [a,b,out] = ["v(a)","v(b)","v(out)"].map(|k| e.unknown(k).unwrap());
            let (time,x) = match &r.resolved { Some((mesh,x)) => (mesh.time.as_slice(),x.as_slice()), None => (r.time.as_slice(),r.x.as_slice()) };
            let mean = time.windows(2).zip(x.windows(2)).map(|(t,x)| (t[1]-t[0])*(x[0][out]+x[1][out])/2.0).sum::<f64>()/1e-6;
            // the output is half the supply behind 1 / (4 f C1) = 25 ohm (the transfers are complete)
            assert!((mean/(2.5*250.0/275.0)-1.0).abs() < 2e-3,"{method:?}: {mean} V");
            // what the load takes in a period is what C1 brings, twice the charge it moves
            let held: Vec<f64> = x.iter().map(|x| x[a]-x[b]).collect();
            let swing = held.iter().copied().fold(f64::MIN,f64::max)-held.iter().copied().fold(f64::MAX,f64::min);
            assert!((2.0*10e-9*swing/(mean/250.0*1e-6)-1.0).abs() < 1e-3,"{method:?}: {swing} V on C1");
        }
    }

    /// A relaxation oscillator that switches in 0.2 ns, within one step: where the steps lie moves the switching
    /// instant, and shooting stopped with "failed" for two of four first guesses of the period.
    #[test]
    fn a_relaxation_oscillator_closes_to_a_part_of_a_step() {
        // An op-amp astable: 5 V rails, a gain of 1e4 and 1 us behind a tanh, thresholds at half the output,
        // 10 kohm and 100 nF. Its period from the exponentials between the switching events, integrated
        // through each event with a relative tolerance of 1e-12:
        let exact = 2.1978829718173e-3;
        let net = "* op-amp astable\nBx 0 x I = 0.005*tanh(2000*v(p,n))\nRx x 0 1k\nCx x 0 1n\nEo out 0 x 0 1\nR1 out p 10k\nR2 p 0 10k\nR out n 10k\nC n 0 100n\n.ic v(x)=5 v(n)=0\n.options reltol=1e-6\n";
        for guess in [1.0,1.0+1e-9] {
            let mut e = Engine::new(parse(net).unwrap()).unwrap();
            let r = e.pss(&PssOptions { oscillator: true, period: Some(exact*guess), steps: 2048, phase: Some("n".into()), ..Default::default() }).unwrap();
            assert!((r.period/exact-1.0).abs() < 1e-4,"{guess}: {}",r.period);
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

    /// The orbit of a free-running circuit on the discretisation its phase
    /// noise is computed on: equal steps of the two-step backward
    /// differentiation formula, with both history points closed. Newton
    /// from the samples of the given orbit; the period is that of this
    /// discretisation.
    fn even_orbit(&mut self, orbit:&PssResult) -> Result<(Sweep,f64)> {
        let n = self.n;
        let steps = orbit.x.len()-1;
        let mut state = [orbit.x[steps-1].as_slice(),orbit.x[0].as_slice()].concat();
        let mut period = orbit.period;
        // the phase is held where the orbit starts, on the voltage that swings most
        let swing = |k:usize| orbit.x.iter().map(|x| x[k]).fold(f64::NEG_INFINITY,f64::max)-orbit.x.iter().map(|x| x[k]).fold(f64::INFINITY,f64::min);
        let k = (0..n).filter(|&k| self.is_voltage[k]).max_by(|&a,&b| swing(a).total_cmp(&swing(b))).context("phase noise needs a node voltage")?;
        let level = orbit.x[0][k];
        let matrix_free = n > 200;
        let mut last = f64::INFINITY;
        for _ in 0..20 {
            let sweep = self.shoot(&state,period,0.0,steps,true)?;
            let end = &sweep.wave[sweep.wave.len()-2..];
            let mut scale: Vec<_> = (0..2*n).map(|i| state[i].abs().max(end[i/n][i%n].abs()).max(if self.is_voltage[i%n] { 1.0 } else { 1e-3 })).collect();
            let mut rhs: Vec<_> = end.iter().flatten().zip(&state).zip(&scale).map(|((a,b),s)| (a-b)/s).collect();
            rhs.push((level-state[n+k])/scale[n+k]);
            scale.push(1.0);
            let mismatch = rhs.iter().map(|v| v.abs()).fold(0.0,f64::max);
            // closed, or as near to closed as the rounding of the sweep allows
            if mismatch < 1e-10 || (mismatch >= last && last < 1e-7) { return Ok((sweep,period)); }
            ensure!(mismatch < last, "the orbit does not close on {steps} equal steps (closure error {mismatch:.3e}); phase noise needs a finer orbit (steps=N)");
            last = mismatch;
            let correction = Boundary { sweep: &sweep, entries: &self.solver.pattern.entries, phase: Some(k), scale }.correction(&rhs,matrix_free)?;
            for i in 0..2*n { state[i] += correction[i]; }
            period *= correction[2*n].clamp(-0.5,0.5).exp();
        }
        bail!("the orbit did not close on {steps} equal steps; phase noise needs a finer orbit (steps=N)")
    }

    pub(crate) fn phase_noise_at(&mut self, orbit:&PssResult, offsets:&[f64], method:PhaseMethod) -> Result<crate::run::Table> {
        ensure!(!offsets.is_empty() && offsets.iter().all(|f| f.is_finite() && *f>0.),"phase-noise offsets must be positive");
        let steps = orbit.x.len()-1;
        let changes = self.switching_along(orbit.resolved.as_ref().map_or(&orbit.x,|(_,x)| x));
        self.check_switching_instants("phase noise",&changes,None)?;
        self.refuse_hertz("phase noise")?;
        let (sweep,period) = self.even_orbit(orbit)?;
        let wave = &sweep.wave;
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
                (wave[(steps+j)%steps][i%n]-wave[steps+j-2][i%n])/boundary.scale[i].powi(2)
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
                (wave[(j+steps-2)%steps][k]-8.*wave[(j+steps-1)%steps][k]
                    +8.*wave[(j+1)%steps][k]-wave[(j+2)%steps][k])/(12.*sweep.h)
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
        let sources = self.noise_sources(&wave[0]);
        let mut white = vec![0.;sources.len()];
        // Allocate a trace only for sources with nonzero flicker on the orbit.
        let mut traces=vec![Vec::<Complex64>::new();sources.len()];
        for (j,u) in ppv.iter().enumerate() {
            self.accept_switches(&wave[j]);
            let local = self.noise_sources(&wave[j]);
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
        let f0=1./period;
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
            meta:serde_json::json!({"period":period,"time": (0..steps).map(|j| period*j as f64/steps as f64).collect::<Vec<_>>(),"ppv_names":self.names,"ppv":ppv,
                "adjoint_periods":adjoint_periods,"phase_method":if iterative {"iterative"} else {"dense"},
                "normalization_error":normalization_error,"multipliers":multipliers,"modes":modes,
                "projected_white":source_white,"flicker_harmonics":harmonics,
                "corner": if total_white>0. && sources.iter().all(|s| s.exponent==1. || s.flicker==0.) {Some(total_flicker/total_white)} else {None},
                "white_period_jitter":(0.5*period*total_white).sqrt(),
                "phase_diffusion":0.25*(std::f64::consts::TAU*f0).powi(2)*total_white}) })
    }
}
