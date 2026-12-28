//! The circuit equations: modified nodal analysis of a [`Circuit`].
//!
//! Unknowns are the node voltages (ground excluded), the internal nodes of
//! devices with series resistances, and the branch currents of voltage
//! sources and inductors. Every nonlinear device is a set of *branches*: a
//! current or a charge between two nodes that depends on a few controlling
//! voltages. A device evaluates its branches (value and derivatives); one
//! routine stamps them, for the Newton iteration of DC and transient
//! analyses and for the small-signal matrices of AC and noise analyses.

use crate::analysis::Stall;
use crate::behav::{BVar, Program};
use crate::block::{Block, Law, corner, last_four};
use crate::circuit::*;
use crate::kept::Kept;
use crate::line::Line;
use crate::models::*;
use crate::osdi;
use crate::sparse::{Pattern, Solver};
use anyhow::{Context, Result, bail};
use num_complex::Complex64;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Slot marker of an entry in a ground row or column.
const NONE: usize = usize::MAX;

fn slot(p: &mut Pattern, r: i32, c: i32) -> usize {
    if r < 0 || c < 0 { NONE } else { p.slot(r as usize, c as usize) }
}

/// Slots `(p,cp) (p,cn) (n,cp) (n,cn)`: a current from `p` to `n`
/// controlled by the voltage between `cp` and `cn`.
fn quad(pat: &mut Pattern, p: i32, n: i32, cp: i32, cn: i32) -> [usize; 4] {
    [slot(pat, p, cp), slot(pat, p, cn), slot(pat, n, cp), slot(pat, n, cn)]
}

#[derive(Clone, Debug)]
struct Ctrl {
    cp: i32,
    cn: i32,
    s: [usize; 4],
}

/// A current (or, with `charge`, a charge) from `p` to `n`.
#[derive(Clone, Debug)]
struct Branch {
    p: i32,
    n: i32,
    ctrl: Vec<Ctrl>,
    /// Index of the charge state.
    charge: Option<usize>,
}

/// The charges and fluxes of the circuit, seen from its equations.
#[derive(Debug, Default)]
struct Storage {
    /// The equation each state enters with a plus and the one it enters with
    /// a minus: the nodes of a charge, the branch equation of a flux.
    rows: Vec<[i32; 2]>,
    /// The controlling node pairs of the states with a branch of their own,
    /// one state after the other from `starts`.
    controls: Vec<[i32; 2]>,
    starts: Vec<usize>,
    /// The equations that hold a state.
    held: Vec<usize>,
}

/// What an equation holds at a time point: the charge at a node or the flux
/// of a branch, and the current (voltage) that charges it. `amount`: how much
/// the capacitances there (the inductances) hold, whatever its sign; `least`:
/// the smallest amount that the tolerances tell from none, `vntol` times the
/// capacitance, `abstol` times the inductance.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Held {
    pub(crate) charge: f64,
    pub(crate) current: f64,
    pub(crate) amount: f64,
    pub(crate) least: f64,
}

impl Storage {
    fn of(elems: &[Elem], states: usize) -> Storage {
        let mut rows = vec![[-1; 2]; states];
        let mut by = vec![vec![]; states];
        for e in elems {
            let mut branch = |b: &Branch| {
                if let Some(st) = b.charge {
                    rows[st] = [b.p, b.n];
                    by[st] = b.ctrl.iter().map(|c| [c.cp, c.cn]).collect();
                }
            };
            match e {
                Elem::Cap { a, b, st, .. } => (rows[*st], by[*st]) = ([*a, *b], vec![[*a, *b]]),
                Elem::Ind { br, st, .. } => rows[*st] = [-1, *br as i32],
                Elem::Diode { chg, .. } => branch(chg),
                Elem::Bjt { br, cs, cx, .. } => br.iter().chain(cs.as_deref()).chain(cx.as_deref()).for_each(branch),
                Elem::Cryo(m) => m.charges.iter().for_each(branch),
                Elem::Mos { wires, .. } => wires.br.iter().chain(wires.meyer.iter().map(|m| &m.br)).for_each(branch),
                Elem::Fet { br, meyer, .. } => br.iter().chain(meyer.iter().map(|m| &m.br)).for_each(branch),
                Elem::Behav { br, .. } => branch(br),
                Elem::Osdi(o) => o.charge.iter().for_each(|&(l, st)| rows[st] = [o.glob[l], -1]),
                _ => {}
            }
        }
        let mut starts = vec![0; states + 1];
        for st in 0..states {
            starts[st + 1] = starts[st] + by[st].len();
        }
        let mut held: Vec<usize> = rows.iter().flatten().filter(|r| **r >= 0).map(|r| *r as usize).collect();
        held.sort_unstable();
        held.dedup();
        Storage { rows, controls: by.concat(), starts, held }
    }

    /// The entries of `controls` that belong to a state.
    fn controls(&self, st: usize) -> std::ops::Range<usize> {
        self.starts[st]..self.starts[st + 1]
    }
}

#[derive(Debug)]
struct Photocurrent {
    branch: Branch,
    response: Vec<[f64;2]>,
}

impl Photocurrent {
    // Optical power in W is read without loading the source. Treat a negative
    // input as darkness. At zero use the right derivative for an AC probe.
    fn at(&self, voltage:f64, power:f64) -> (f64,[f64;2]) {
        let (r,dr)=crate::models::curve_value(&self.response,voltage);
        (-r*power.max(0.),[-dr*power.max(0.),if power>=0. {-r} else {0.}])
    }
}

/// A Meyer gate capacitance: a capacitance (not a charge) that depends on
/// the bias, integrated with the mean of two time points as in SPICE.
#[derive(Clone, Debug)]
struct Meyer {
    /// The two nodes, with all voltages the capacitance depends on.
    br: Branch,
    s: [usize; 4],
    st: usize,
    overlap: f64,
}

/// What such a capacitance keeps from one time point to the next.
#[derive(Clone, Copy, Debug, Default)]
struct Gate {
    /// Half capacitance at the previous accepted time point, and now.
    half1: f64,
    half0: f64,
    /// Voltage at the previous accepted time point.
    v1: f64,
}

/// The branches of a MOSFET with their places in the matrix, for the
/// analyses that write them one by one. The load of a solution, which a
/// large circuit repeats for every transistor, does without them: it reads
/// the parameters that equal transistors share and the state of each.
#[derive(Debug)]
struct Wires {
    br: Vec<Branch>,
    meyer: Vec<Meyer>,
    res: Vec<([usize; 4], f64)>,
}

/// The parameters of the transistors of a circuit, each set once however
/// many transistors have it.
#[derive(Default)]
struct Shared(HashMap<[u64; 6], Vec<Arc<MosOp>>>);

impl Shared {
    fn get(&mut self, op: MosOp) -> Arc<MosOp> {
        let alike = self.0.entry([op.beta, op.vto, op.cox, op.cbd, op.cbs, op.isd].map(f64::to_bits)).or_default();
        // (where they differ in something else, as in a statistical analysis, not all are compared with all)
        if let Some(same) = alike.iter().rev().take(8).find(|known| ***known == op) {
            return same.clone();
        }
        alike.push(Arc::new(op));
        alike[alike.len() - 1].clone()
    }
}

/// What the branches between the inner nodes of a MOSFET (gate, drain, bulk
/// and source, in this order) add to the equations of these nodes. They are
/// gathered here and written once: the channel, two junctions and up to six
/// charges share the sixteen entries of the matrix.
#[derive(Default)]
struct Inner {
    g: [[f64; 4]; 4],
    i: [f64; 4],
}

impl Inner {
    /// A branch from node `p` to node `n` with the equivalent source `ieq`
    /// and the slopes `g` to the voltages of the first three nodes against
    /// the fourth.
    #[inline]
    fn add(&mut self, p: usize, n: usize, ieq: f64, g: [f64; 3]) {
        for k in 0..3 {
            self.g[p][k] += g[k];
            self.g[n][k] -= g[k];
        }
        let sum = g[0] + g[1] + g[2];
        self.g[p][3] -= sum;
        self.g[n][3] += sum;
        self.i[p] -= ieq;
        self.i[n] += ieq;
    }
}

#[derive(Debug)]
#[allow(dead_code)]
enum Elem {
    /// `gac`: the conductance in the small-signal analyses; `kt4`: 4 k T at the temperature of the resistor (0 for a noiseless one).
    Res { a: i32, b: i32, s: [usize; 4], g: f64, gac: f64, kt4: f64 },
    Cap { a: i32, b: i32, s: [usize; 4], c: f64, st: usize, ic: Option<f64> },
    Ind { a: i32, b: i32, br: usize, s: [usize; 4], sbb: usize, l: f64, st: usize, coupled: Vec<(usize, f64, usize)>, ic: Option<f64> },
    Vsrc { p: i32, n: i32, br: usize, s: [usize; 4], src: Source },
    Isrc { p: i32, n: i32, src: Source },
    Vcvs { p: i32, n: i32, br: usize, s: [usize; 6], gain: f64 },
    Vccs { s: [usize; 4], gm: f64 },
    Cccs { s: [usize; 2], gain: f64 },
    Ccvs { br: usize, s: [usize; 5], r: f64 },
    Diode { photo: Option<Box<Photocurrent>>, op: Box<DiodeOp>, cur: Branch, chg: Branch, rs: Option<[usize; 4]>, vold: f64 },
    /// `cs`: the charge of the substrate junction, `sub`: its current and its last voltage; `cx`: the part of the
    /// base-collector capacitance between the external base and the internal collector (`xcjc` below 1); `rb`: a base
    /// resistance that depends on the current.
    Bjt { op: Box<BjtOp>, br: Vec<Branch>, res: Vec<([usize; 4], f64)>, vbe: f64, vbc: f64, cs: Option<Box<Branch>>, sub: Option<Box<(Branch, f64)>>, cx: Option<Box<Branch>>, rb: Option<Box<Branch>> },
    Cryo(Box<CryoElem>),
    /// `at`: gate, drain, bulk and source; `inner`: the entries of the matrix between them; `st`: the first of its
    /// charges (the two junctions, then the gate); `von`: the threshold voltage of the last load.
    Mos { op: Arc<MosOp>, at: [i32; 4], inner: Box<[u32; 16]>, st: usize, gate: [Gate; 3], vgs: f64, vds: f64, vbs: f64, von: f64, wires: Box<Wires> },
    /// A JFET or a MESFET. `br`: the channel current, the two gate junctions and (JFET) their charges;
    /// `meyer`: the gate capacitances of the MESFET, which are no charges of their own voltages.
    Fet { op: Box<FetOp>, br: Vec<Branch>, meyer: Vec<Meyer>, gate: [Gate; 2], res: Vec<([usize; 4], f64)>, vgs: f64, vgd: f64 },
    /// `width`: the half-width of the smooth step of a switch without a state (`None`: a switch with a state). `on`
    /// and `at`: the state and the control at the last accepted point; `now` and `flips`: the state in the
    /// iterations of the solution in hand and how often it changed there; `during`: the state in that solution or,
    /// once a point is accepted, in the step that led to it (its thermal noise is that of this state); `seen`:
    /// time and control at the last accepted time point. Of a smooth switch: `vc`, the control voltage the last
    /// load evaluated it at; `rise`, the last long step up of its control in the solve under way (from, to); and
    /// `answers`, whether the control has been seen to fall back after one.
    Switch { br: Branch, model: SwitchModel, on: bool, at: f64, now: bool, flips: u32, during: bool, seen: Option<(f64, f64)>, width: Option<f64>, vc: f64, rise: Option<(f64, f64)>, answers: bool },
    /// A formula source. `br` holds the terminals and, as its controls, the
    /// variables of the formula. `vs` is set for a voltage: the branch
    /// unknown, the slots of the source and those of the formula's
    /// derivatives in the branch equation. `grad` keeps the derivatives of
    /// the last load (the small-signal analyses use them).
    /// `res`: a resistor written as a formula (the current `v / r`): what its current is divided by at the temperature
    /// of the element, and 4 k T there (0 for a noiseless one). `rate`: of a derivative in time,
    /// the entry 1 of its equation and whether it is taken from the values alone.
    Behav { br: Branch, vs: Option<Box<(usize, [usize; 4], Vec<[usize; 2]>)>>, prog: Box<Program>, work: Vec<f64>, grad: Vec<f64>, xv: Vec<f64>, res: Option<(f64, f64)>, rate: Option<(usize, bool)> },
    /// An ideal transmission line: the currents into its two ports are
    /// unknowns. `hist` holds, at the accepted time points, the time and the
    /// waves `v + z0 i` that left each port; `w` the waves of the last load.
    Tline { ports: [i32; 4], b1: usize, b2: usize, s: Box<[usize; 16]>, z0: f64, td: f64, hist: Vec<[f64; 3]>, w: [f64; 2] },
    /// A linear block given by its scattering matrix ([`crate::block`]).
    Block(Box<Block>),
    /// A compact model from an OSDI library.
    Osdi(Box<OsdiElem>),
}

#[derive(Debug)]
struct CryoElem {
    nodes:[i32;4],
    card:cryo_ekv::Card,
    temperature:f64,
    current:Branch,
    charges:[Branch;4],
    previous:[f64;4],
}

impl CryoElem {
    fn volts(&self,x:&[f64]) -> [f64;4] {
        let v=self.nodes.map(|n| if n<0 {0.} else {x[n as usize]});
        v.map(|a| a-v[3])
    }

    fn at(&self,x:&[f64]) -> cryo_ekv::OperatingPoint {
        self.card.at(self.temperature,self.volts(x))
    }
}

/// An OSDI device in the circuit. The device numbers its unknowns locally
/// (0 is ground); `glob` gives the unknown of the circuit for each.
#[derive(Debug)]
struct OsdiElem {
    name: String,
    glob: Vec<i32>,
    /// Matrix slot of each Jacobian entry.
    slots: Vec<usize>,
    /// Local index and charge state of each unknown that carries a charge.
    charge: Vec<(usize, usize)>,
    /// Local indices of the device's voltages (its terminals and its
    /// internal nodes), and how many of them are terminals.
    volts: Vec<usize>,
    terminals: usize,
    state: std::cell::RefCell<OsdiState>,
}

#[derive(Debug)]
struct OsdiState {
    inst: osdi::Instance,
    /// Compiled models can omit terms driven by a noise-only branch current
    /// from their large-signal residual, while retaining its Jacobian column.
    probes: Vec<NoiseProbe>,
    /// The local iterate at which the small-signal Jacobians, the noise and
    /// the operating-point variables in `inst` were evaluated, and whether
    /// that was for a noise analysis.
    small_at: Option<(Vec<f64>, bool)>,
    /// What the model's evaluation returned (limiting, a stop it asks for).
    ret: u32,
    /// The model limits its own voltages (`$limit`): seen on a first
    /// iteration, where every limiting function reports.
    own_limits: bool,
    /// `inst.x` holds the voltages of an evaluation of this solve.
    evaluated: bool,
    /// Work space: the voltages of the last evaluation, the current into
    /// each local unknown.
    work: Vec<f64>,
}

#[derive(Debug)]
struct NoiseProbe {
    local: usize,
    bias: f64,
    displacement: f64,
    charge_entries: Vec<(usize,usize)>,
}

/// From this many compiled models on, their evaluations of one load run on
/// several threads: an evaluation takes microseconds, and a few of them do
/// not pay for the hand-over.
const PARALLEL_MODELS: usize = 48;
/// Threads of the model evaluations, and the devices each should have at
/// least. Measured on a counter of 182 PSP transistors with 128 hardware
/// threads (`scripts/bench_ihp_counter.py`): 4.3 s on one thread, 2.5 s on
/// four, 1.8 s on eight, 2.2 s on sixteen; on all of them the threads mostly
/// wait for one another.
const MODEL_THREADS: usize = 8;
const MODELS_PER_THREAD: usize = 24;

/// The conductance (siemens) that holds a node at the voltage of its
/// `.nodeset` or `.ic` while an operating point is searched: the value
/// SPICE uses.
const HOLD: f64 = 1e10;

/// The part of the size of an equation's terms that rounding can leave as
/// its residual: three digits above the precision of the arithmetic.
const ROUNDING: f64 = 1e-13;

/// The loads after which the device limiters are taken to have reached a
/// solution the iteration returns to.
const SETTLE: usize = 20;

/// The iterations Newton's method gets for a time point that a shorter step
/// did not make easier (the least of SPICE, whatever `itl4` says).
pub(crate) const ITERATIONS: usize = 100;

/// The most corrections iterative refinement makes to one solution (LAPACK's
/// `ITMAX`).
const REFINEMENTS: usize = 5;

/// The longest step (volts) a compiled model without limiting of its own
/// takes between two evaluations of a DC solution, or half the largest
/// voltage across it so far when that is more. SPICE keeps a Newton step
/// from carrying a transistor far past the region its linearisation
/// describes: `fetlim` lets a gate that turns on reach half a volt above
/// threshold, `pnjlim` lets a junction move freely up to its critical
/// voltage. A model compiled from Verilog-A asks for this with `$limit`;
/// most transistor models (BSIM4, BSIM-CMG, PSP) do not, and their first
/// iterations then land volts outside the supplies, from where the
/// iteration can settle on a solution of the equations that no circuit
/// reaches. The step is measured on the device's own voltages: what all its
/// terminals share (a stack that rises together) is not counted, and every
/// voltage is shortened by the same factor, so the device is evaluated on
/// the line between its last point and the one the iteration asks for. As
/// with SPICE's limiting the equations are linearised at the voltages the
/// device was evaluated at, another iteration follows, and no solution is
/// accepted while a step is shortened.
const MODEL_STEP: f64 = 0.5;

/// Shorten a long step of the voltages `volts` of a compiled model from `last` to `x`: `x` is moved back on the
/// line between the two until no voltage across the device changes by more than twice [`MODEL_STEP`], or than the
/// largest one across it at `last`. Says whether it did.
pub(crate) fn shorten(last: &[f64], x: &mut [f64], volts: &[usize]) -> bool {
    let (mut lo, mut hi, mut vlo, mut vhi) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &l in volts {
        let d = x[l] - last[l];
        (lo, hi) = (lo.min(d), hi.max(d));
        (vlo, vhi) = (vlo.min(last[l]), vhi.max(last[l]));
    }
    let (change, allowed) = (0.5 * (hi - lo), MODEL_STEP.max(0.5 * (vhi - vlo)));
    if change <= allowed {
        return false;
    }
    for &l in volts {
        x[l] = last[l] + allowed / change * (x[l] - last[l]);
    }
    true
}

/// The threads that evaluate compiled models: a pool of their own, so that
/// their number does not follow the machine's. `ELECTRONSIM_THREADS` sets
/// it (1: no threads). A process forked from one that has the pool starts
/// its own: the threads are not inherited (see [`Kept`]).
fn model_pool() -> Option<Arc<rayon::ThreadPool>> {
    static POOL: Kept<Option<Arc<rayon::ThreadPool>>> = Kept::new();
    POOL.with(|kept| {
        if kept.is_empty() {
            let asked = std::env::var("ELECTRONSIM_THREADS").ok().and_then(|v| v.parse::<usize>().ok());
            let n = asked.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(MODEL_THREADS));
            let threads = || rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("electronsim-models-{i}")).build();
            kept.push(if n < 2 { None } else { threads().ok().map(Arc::new) });
        }
        kept[0].clone()
    })
}

impl OsdiElem {
    /// Evaluate the model at the iterate `x` and load its own Jacobian and
    /// right-hand side: everything of a load that one device computes from
    /// its voltages alone, so that the devices can do it side by side.
    fn evaluate(&mut self, x: &[f64], ld: &Load) {
        use osdi::abi::*;
        let st = self.state.get_mut();
        st.small_at = None;
        // A model without limiting of its own, in a DC solution: the step of its voltages since its last
        // evaluation is shortened when it is long (see `MODEL_STEP`).
        let damped = ld.dc && !ld.init && st.evaluated && !st.own_limits && !self.volts.is_empty();
        if damped {
            st.work.copy_from_slice(&st.inst.x);
        }
        for (l, g) in self.glob.iter().enumerate() {
            st.inst.x[l] = if *g < 0 { 0.0 } else { x[*g as usize] };
        }
        let shortened = damped && shorten(&st.work, &mut st.inst.x, &self.volts);
        st.evaluated = true;
        if ld.noise_corrector {
            for probe in &mut st.probes {
                probe.displacement=st.inst.x[probe.local]-probe.bias;
                st.inst.x[probe.local]=probe.bias;
            }
        }
        let mut flags = CALC_RESIST_RESIDUAL | CALC_RESIST_JACOBIAN | CALC_RESIST_LIM_RHS | ENABLE_LIM;
        // The load that starts a transient from initial conditions (`uic`): no operating point is solved,
        // and the charges at the given voltages are the history of the first step.
        let from_ic = ld.dc && ld.uic;
        if from_ic && ld.init {
            // the limiting functions start from their initial values, as before the first iteration of an
            // operating point; the model is then evaluated at the voltages themselves (ngspice does the
            // same in two loads: one that initialises the junctions, and the first of the transient, which
            // takes the charges at the initial voltages as those of the time point before)
            st.inst.eval(flags | INIT_LIM | ANALYSIS_TRAN, ld.time, ld.gmin, ld.src_scale);
        } else if ld.init {
            flags |= INIT_LIM;
        }
        // the operating point a transient starts from, and a start from initial conditions, also give the charges
        let with_charges = ld.tran_op || from_ic;
        if ld.dc {
            flags |= if with_charges { ANALYSIS_TRAN | ANALYSIS_IC | ANALYSIS_STATIC | CALC_REACT_RESIDUAL } else { ANALYSIS_DC | ANALYSIS_STATIC };
        } else {
            flags |= ANALYSIS_TRAN | CALC_REACT_RESIDUAL | CALC_REACT_JACOBIAN | CALC_REACT_LIM_RHS;
        }
        st.ret = st.inst.eval(flags, ld.time, ld.gmin, ld.src_scale);
        if ld.init {
            st.own_limits = st.ret & EVAL_RET_FLAG_LIM != 0;
        }
        if shortened {
            st.ret |= EVAL_RET_FLAG_LIM;
        }
        if ld.dc {
            st.inst.load_dc();
            if with_charges {
                st.inst.charges();
            }
        } else {
            // J + a0 dq/dx; the currents of the charges follow from the integration rule, in the engine
            st.inst.load_tran(ld.a0);
            // Keep the full G+a0*C columns on the left, with the intercept
            // evaluated at the predicted probe current. Charge history must
            // also include the corresponding C times the current increment.
            if ld.noise_corrector && st.probes.iter().any(|p| !p.charge_entries.is_empty()) {
                st.inst.load_capacitances();
                for p in &st.probes {
                    for &(row,k) in &p.charge_entries {
                        let dq=st.inst.jac_react[k]*p.displacement;
                        st.inst.q[row]+=dq;
                        st.inst.rhs[row]+=ld.a0*dq;
                    }
                }
            }
        }
    }

    /// Evaluate the model for the small-signal analyses at the solution `x`
    /// (once: the frequencies of a sweep share the operating point).
    ///
    /// With `noise` it is evaluated as in a noise analysis: a model may work
    /// out its densities only where `analysis("noise")` is true (the public
    /// BSIM4 does for `tnoimod=1`, whose channel has no thermal noise
    /// otherwise). The matrices asked for after that at the same solution
    /// belong to the noise analysis too, and the densities stay in place.
    fn small_signal(&self, st: &mut OsdiState, x: &[f64], gmin: f64, noise: bool) {
        let local: Vec<f64> = self.glob.iter().map(|g| if *g < 0 { 0.0 } else { x[*g as usize] }).collect();
        if st.small_at.as_ref().is_some_and(|(at, for_noise)| *at == local && (*for_noise || !noise)) {
            return;
        }
        st.inst.x.copy_from_slice(&local);
        use osdi::abi::*;
        st.inst.eval(CALC_RESIST_JACOBIAN | CALC_REACT_JACOBIAN | CALC_NOISE | CALC_OP | if noise { ANALYSIS_NOISE } else { ANALYSIS_AC }, 0.0, gmin, 1.0);
        st.inst.load_small_signal();
        st.small_at = Some((local, noise));
    }
}

/// The waves that left the two ports of a line at time `t`, from its
/// history (linear interpolation; before the first point, its values).
fn delayed(hist: &[[f64; 3]], t: f64) -> (f64, f64) {
    let k = hist.partition_point(|p| p[0] <= t);
    if k == 0 {
        return (hist[0][1], hist[0][2]);
    }
    if k == hist.len() {
        let l = hist[k - 1];
        return (l[1], l[2]);
    }
    let (a, b) = (hist[k - 1], hist[k]);
    let f = (t - a[0]) / (b[0] - a[0]);
    (a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]))
}

/// What one load of the equations is for.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    /// DC: capacitors open, inductors shorted.
    pub dc: bool,
    /// Coefficient of the present charge in its time derivative.
    pub a0: f64,
    /// Coefficient of the charge two accepted steps back (BDF2).
    pub a2: f64,
    pub trap: bool,
    pub time: f64,
    /// Factor on the independent sources (source stepping).
    pub src_scale: f64,
    pub gmin: f64,
    /// Conductance from every node to ground (gmin stepping).
    pub gshunt: f64,
    /// First iteration: junctions start from their initial voltages.
    pub init: bool,
    /// Transient from given initial conditions: charges start from `.ic`
    /// and the `ic=` of the elements.
    pub uic: bool,
    /// The operating point that starts a transient: sources take the value
    /// of their waveform at time zero.
    pub tran_op: bool,
    pub(crate) noise_corrector: bool,
}

impl Load {
    /// A time step of the length `h` that ends at `time`: backward Euler,
    /// and the trapezoidal rule.
    pub(crate) fn euler(h: f64, time: f64, gmin: f64) -> Load {
        Load { dc: false, a0: 1.0 / h, time, ..Load::dc(gmin) }
    }

    pub(crate) fn trap(h: f64, time: f64, gmin: f64) -> Load {
        Load { dc: false, a0: 2.0 / h, trap: true, time, ..Load::dc(gmin) }
    }

    pub(crate) fn gear(h: f64, previous: f64, time: f64, gmin: f64) -> Load {
        let fraction = h / (h + previous);
        Load { dc: false, a0: (1.0 + fraction) / h, a2: fraction / previous, time, ..Load::dc(gmin) }
    }

    pub fn dc(gmin: f64) -> Load {
        Load { dc: true, a0: 0.0, a2: 0.0, trap: false, time: 0.0, src_scale: 1.0, gmin, gshunt: 0.0, init: false, uic: false, tran_op: false, noise_corrector: false }
    }
}

/// A noise current source between two unknowns.
#[derive(Clone, Debug)]
pub struct NoiseSource {
    pub device: String,
    pub kind: String,
    pub p: i32,
    pub n: i32,
    /// White density (A^2/Hz).
    pub white: f64,
    /// Flicker density at 1 Hz (A^2/Hz), falling as 1/f^exponent.
    pub flicker: f64,
    pub exponent: f64,
    /// A source of an OSDI device (element and source index): its density
    /// at each frequency comes from the model ([`Engine::model_noise`]).
    pub model: Option<(usize, usize)>,
}

pub struct Engine {
    pub ckt: Circuit,
    /// Names of the unknowns: `v(node)`, `i(device)`.
    pub names: Vec<String>,
    /// Number of unknowns.
    pub n: usize,
    /// Unknowns that are voltages (nodes and internal nodes).
    pub is_voltage: Vec<bool>,
    /// Unknowns that are the derivative of something in time (of `ddt()` in
    /// a formula). Volts per second and the like have no tolerance of their
    /// own: what the formula makes of them is judged.
    pub(crate) is_rate: Vec<bool>,
    /// The voltages that say how long a time step may be, beside the charges
    /// and fluxes: all but those of the nodes that a source sets to a formula
    /// with `ddt()`. Such a voltage jumps where the slope of the
    /// differentiated signal does, however short the step, and no charge
    /// depends on it but through voltages that are judged themselves. (For
    /// the same reason the equation of such a node, and that of a derivative
    /// of a derivative, is none of [`Engine::holding`].)
    pub(crate) judged: Vec<bool>,
    /// The frequency that `hertz` stands for in the formulas (zero without
    /// one), and whether a formula uses it.
    pub(crate) hertz: Option<f64>,
    pub(crate) uses_hertz: bool,
    /// The times of the last two accepted points.
    times: [f64; 2],
    elems: Vec<Elem>,
    hysteretic: Vec<usize>,
    /// Whether a switch changed its state in the step to the last accepted point, and whether one changes at
    /// it: the voltages of the circuit jump in the one step or in the next.
    pub(crate) jumps: (bool, bool),
    /// The switches without hysteresis.
    smooth: Vec<usize>,
    /// Every element is linear: one solution of the equations is the
    /// solution, and the matrix changes with the time step only.
    pub linear: bool,
    pub solver: Solver<f64>,
    pub rhs: Vec<f64>,
    /// Charge (or flux) of each storage branch: this iteration, previous step.
    pub(crate) q0: Vec<f64>,
    pub(crate) q1: Vec<f64>,
    q2: Vec<f64>,
    /// Current (or inductor voltage) of each storage branch.
    pub(crate) i0: Vec<f64>,
    pub(crate) i1: Vec<f64>,
    /// Where the charges and fluxes stand in the equations and what controls
    /// them, and for each of the controls the derivative of the charge and
    /// the voltage it was taken at in the last load.
    storage: Storage,
    tangent: Vec<[f64; 2]>,
    /// The magnitude of each charge or flux in the last load, and the
    /// smallest one that counts.
    size: Vec<[f64; 2]>,
    /// The nodes whose equation holds the current of a source that sets a
    /// voltage (or of a line): that current may jump.
    pub(crate) closed: Vec<bool>,
    diag: Vec<usize>,
    /// A device limited its voltages in the last load.
    pub noncon: bool,
    /// The reference of the residual test, from the last load: for a node,
    /// the largest current an element puts into it; for a branch equation,
    /// its largest voltage.
    flow: Vec<f64>,
    /// Residual and size of the terms of each equation (work space of the
    /// residual test).
    residual: Vec<f64>,
    terms: Vec<f64>,
    /// Nodes held at a voltage through a large conductance in DC loads:
    /// `.nodeset` during the first pass of an operating point, `.ic` in the
    /// operating point a transient starts from (unknown and volts).
    pub(crate) held: Vec<(usize, f64)>,
    /// The solution `gshunt` ties every node to, instead of ground (the
    /// pseudo-transient search of the operating point).
    pub(crate) anchor: Option<Vec<f64>>,
    /// What stood in the way of the last load, for the message of a failed
    /// solve (a formula without a value at the iterate).
    pub(crate) blame: Option<String>,
    /// What an analysis found worth telling (a solution that rounding
    /// leaves uncertain).
    pub warnings: Vec<String>,
    /// Solutions of the linearised equations so far: the iterations of
    /// every Newton solve, counted for what an operating point reports.
    pub(crate) solves: usize,
    /// The solver holds the factorisation of the matrix of the last load.
    pub(crate) factored: bool,
    /// The last Newton solve ended with this equation or this current above
    /// its tolerance, the iteration having come to rest.
    pub(crate) rested: Option<Stall>,
    pub temp: f64,
    /// Time of the last load.
    pub time: f64,
    /// Its coefficient of the charges (the reciprocal of the step, or twice that).
    a0: f64,
    /// Times at which an element asked for a time point (a corner of a wave
    /// arriving at the end of a transmission line or, with `true`, the
    /// control of a switch at its threshold); the transient analysis takes
    /// them with [`Engine::take_breakpoints`].
    bp_req: Vec<(f64, bool)>,
    /// The longest step of the transient analysis over the relative error
    /// its step control allows.
    pub(crate) coarse: f64,
    /// A corner of a wave on a transmission line asks for a time point where
    /// it arrives if the wave bends by more than this part of the largest one
    /// over a step: a tenth of the relative error allowed.
    pub(crate) least: f64,
    /// Those of the second kind that the analysis has taken.
    crossings: Vec<f64>,
    /// When the control of a switch without hysteresis is next at an end of
    /// its transition, on a straight line through the last two time points,
    /// and whether it leaves the transition there.
    pub(crate) transition: Option<(f64, bool)>,
    /// How near the threshold, relative to it, the control of a switch with
    /// a state must come for the end of a step to count as the crossing:
    /// this part of `reltol`. A transient takes 1; shooting, which needs the
    /// end of a period as a smooth function of its start, less.
    pub(crate) landing: f64,
    /// A model stopped the evaluation (`$fatal`, `$finish`): the message.
    pub fault: Option<String>,
    /// What solves the systems of a frequency sweep as a batch (a GPU),
    /// when the caller named one; the sweep runs frequency by frequency
    /// here otherwise.
    pub batch: Option<std::sync::Arc<dyn crate::batch::Device>>,
    /// How to read the netlist of the circuit at another temperature, for a
    /// DC sweep of the temperature of a circuit whose values are
    /// expressions of it ([`Circuit::uses_temper`]).
    pub reread: Option<Reread>,
}

/// The circuit of a netlist at a temperature (degrees C).
pub type Reread = std::sync::Arc<dyn Fn(f64) -> Result<Circuit> + Send + Sync>;

fn idx(node: Node) -> i32 {
    node as i32 - 1
}

/// The name of an unknown, for a message (`-1` is ground).
fn name_of(names: &[String], i: i32) -> &str {
    if i < 0 { "ground" } else { names[i as usize].as_str() }
}

impl Engine {
    pub fn new(ckt: Circuit) -> Result<Engine> {
        let temp = ckt.options.temp;
        let tnom = ckt.options.tnom;
        let mut names: Vec<String> = ckt.nodes.iter().skip(1).map(|n| format!("v({n})")).collect();
        let mut is_voltage = vec![true; names.len()];
        // extra unknowns, in device order
        let mut extra: Vec<Vec<i32>> = vec![vec![]; ckt.devices.len()];
        // OSDI devices are set up first: which internal nodes a model keeps depends on its parameters
        let mut prepared: Vec<Option<osdi::Instance>> = ckt.devices.iter().map(|_| None).collect();
        for (di, d) in ckt.devices.iter().enumerate() {
            let mut add = |name: String, volt: bool| -> i32 {
                names.push(name);
                is_voltage.push(volt);
                names.len() as i32 - 1
            };
            match &d.kind {
                Kind::Inductor { .. } | Kind::Vsource { .. } | Kind::Vcvs { .. } | Kind::Ccvs { .. } | Kind::Behav { mode: BMode::Voltage | BMode::Derivative { .. }, .. } => extra[di].push(add(format!("i({})", d.name), false)),
                Kind::Tline { .. } => {
                    extra[di].push(add(format!("i({}#1)", d.name), false));
                    extra[di].push(add(format!("i({}#2)", d.name), false));
                }
                Kind::Nport { ports, .. } | Kind::Line { ports, .. } => {
                    for k in 0..ports.len() {
                        extra[di].push(add(format!("i({}#{})", d.name, k + 1), false));
                    }
                }
                Kind::Diode { model, .. } if model.rs > 0.0 => extra[di].push(add(format!("v({}#anode)", d.name), true)),
                Kind::Osdi(dev) => {
                    let inst = osdi::Instance::new(dev, &d.name, temp + 273.15, ckt.options.gmin, tnom)?;
                    for int in &inst.internals {
                        extra[di].push(if int.is_flow { add(format!("i({}#{})", d.name, int.name.to_ascii_lowercase()), false) } else { add(format!("v({}#{})", d.name, int.name.to_ascii_lowercase()), true) });
                    }
                    prepared[di] = Some(inst);
                }
                Kind::Bjt { model, .. } => {
                    for (r, tag) in [(model.rc, "collector"), (model.rb, "base"), (model.re, "emitter")] {
                        extra[di].push(if r > 0.0 { add(format!("v({}#{tag})", d.name), true) } else { -2 });
                    }
                }
                Kind::Fet { model, .. } => {
                    for (r, tag) in [(model.rd, "drain"), (model.rs, "source")] {
                        extra[di].push(if r > 0.0 { add(format!("v({}#{tag})", d.name), true) } else { -2 });
                    }
                }
                Kind::Mosfet { model, .. } => {
                    for (r, tag) in [(model.rd, "drain"), (model.rs, "source")] {
                        extra[di].push(if r > 0.0 { add(format!("v({}#{tag})", d.name), true) } else { -2 });
                    }
                }
                _ => {}
            }
        }
        let n = names.len();
        if n == 0 {
            bail!("the circuit has no node besides ground");
        }
        let mut pat = Pattern::new(n);
        let mut nstate = 0usize;
        let mut state = || {
            nstate += 1;
            nstate - 1
        };
        let mut elems = vec![];
        let mut shared = Shared::default();
        let branch_of = |di: usize| -> Result<usize> {
            let carries = matches!(ckt.devices[di].kind, Kind::Inductor { .. } | Kind::Vsource { .. } | Kind::Vcvs { .. } | Kind::Ccvs { .. } | Kind::Behav { mode: BMode::Voltage | BMode::Derivative { .. }, .. } | Kind::Tline { .. });
            match extra[di].first() {
                Some(b) if *b >= 0 && carries => Ok(*b as usize),
                _ => bail!("{} carries no branch current (a voltage source, an inductor or a source that sets a voltage does)", ckt.devices[di].name),
            }
        };
        for (di, d) in ckt.devices.iter().enumerate() {
            let e = match &d.kind {
                Kind::Osdi(dev) => {
                    let inst = prepared[di].take().expect("the device was set up above");
                    let mut glob = vec![-1i32; inst.nlocal];
                    for (t, l) in inst.terminals.iter().enumerate() {
                        glob[*l] = idx(dev.nodes[t]);
                    }
                    for (k, int) in inst.internals.iter().enumerate() {
                        glob[int.local] = extra[di][k];
                    }
                    let slots = inst.entries.iter().map(|(r, c)| slot(&mut pat, glob[*r], glob[*c])).collect();
                    let charge = inst.charged.iter().map(|l| (*l, state())).collect();
                    let probes=inst.internals.iter().filter(|i| i.is_flow && inst.noise.iter().any(|s| s.p==i.local || s.n==i.local))
                        .map(|i| NoiseProbe {local:i.local,bias:0.,displacement:0.,charge_entries:inst.capacitance_column(i.local)}).collect();
                    let mut volts: Vec<usize> = vec![];
                    for l in inst.terminals.iter().copied().chain(inst.internals.iter().filter(|i| !i.is_flow).map(|i| i.local)) {
                        if l != 0 && !volts.contains(&l) {
                            volts.push(l);
                        }
                    }
                    let terminals = volts.iter().filter(|l| inst.terminals.contains(l)).count();
                    let work = vec![0.0; inst.nlocal];
                    Elem::Osdi(Box::new(OsdiElem { name: d.name.clone(), glob, slots, charge, volts, terminals, state: std::cell::RefCell::new(OsdiState { inst, probes, small_at: None, ret: 0, own_limits: false, evaluated: false, work }) }))
                }
                Kind::Resistor { a, b, r, tc1, tc2 } => {
                    let own = d.passive.clone().unwrap_or_default();
                    let (t, factor) = own.at(temp, tnom, *tc1, *tc2);
                    anyhow::ensure!(factor > 0.0 && factor.is_finite(), "{}: its temperature coefficients make the resistance {:e} ohm at {t} C", d.name, r * factor);
                    let (a, b) = (idx(*a), idx(*b));
                    let g = 1.0 / (r * factor);
                    Elem::Res { a, b, s: quad(&mut pat, a, b, a, b), g, gac: own.ac.map_or(g, |r| 1.0 / (r * factor)), kt4: if own.noiseless { 0.0 } else { 4.0 * BOLTZMANN * (t + 273.15) } }
                }
                Kind::Capacitor { a, b, c, ic, tc1, tc2 } => {
                    let factor = d.passive.clone().unwrap_or_default().at(temp, tnom, *tc1, *tc2).1;
                    let (a, b) = (idx(*a), idx(*b));
                    Elem::Cap { a, b, s: quad(&mut pat, a, b, a, b), c: *c * factor, st: state(), ic: *ic }
                }
                Kind::Inductor { a, b, l, ic } => {
                    let factor = d.passive.clone().unwrap_or_default().at(temp, tnom, 0.0, 0.0).1;
                    let (a, b) = (idx(*a), idx(*b));
                    let br = extra[di][0];
                    let s = [slot(&mut pat, a, br), slot(&mut pat, b, br), slot(&mut pat, br, a), slot(&mut pat, br, b)];
                    Elem::Ind { a, b, br: br as usize, s, sbb: slot(&mut pat, br, br), l: *l * factor, st: state(), coupled: vec![], ic: *ic }
                }
                Kind::Mutual { .. } => continue,
                Kind::Vsource { p, n, src } => {
                    let (p, n) = (idx(*p), idx(*n));
                    let br = extra[di][0];
                    Elem::Vsrc { p, n, br: br as usize, s: [slot(&mut pat, p, br), slot(&mut pat, n, br), slot(&mut pat, br, p), slot(&mut pat, br, n)], src: src.clone() }
                }
                Kind::Isource { p, n, src } => Elem::Isrc { p: idx(*p), n: idx(*n), src: src.clone() },
                Kind::Vcvs { p, n, cp, cn, gain } => {
                    let (p, n, cp, cn) = (idx(*p), idx(*n), idx(*cp), idx(*cn));
                    let br = extra[di][0];
                    let s = [slot(&mut pat, p, br), slot(&mut pat, n, br), slot(&mut pat, br, p), slot(&mut pat, br, n), slot(&mut pat, br, cp), slot(&mut pat, br, cn)];
                    Elem::Vcvs { p, n, br: br as usize, s, gain: *gain }
                }
                Kind::Vccs { p, n, cp, cn, gm } => Elem::Vccs { s: quad(&mut pat, idx(*p), idx(*n), idx(*cp), idx(*cn)), gm: *gm },
                Kind::Cccs { p, n, ctrl, gain } => {
                    let cbr = branch_of(*ctrl)? as i32;
                    Elem::Cccs { s: [slot(&mut pat, idx(*p), cbr), slot(&mut pat, idx(*n), cbr)], gain: *gain }
                }
                Kind::Ccvs { p, n, ctrl, r } => {
                    let (p, n) = (idx(*p), idx(*n));
                    let cbr = branch_of(*ctrl)? as i32;
                    let br = extra[di][0];
                    Elem::Ccvs { br: br as usize, s: [slot(&mut pat, p, br), slot(&mut pat, n, br), slot(&mut pat, br, p), slot(&mut pat, br, n), slot(&mut pat, br, cbr)], r: *r }
                }
                Kind::Diode { a, k, model, area, optical } => {
                    let op = Box::new(DiodeOp::new(model, *area, temp, tnom));
                    let (a, k) = (idx(*a), idx(*k));
                    let ai = if op.gs > 0.0 { extra[di][0] } else { a };
                    let rs = if op.gs > 0.0 { Some(quad(&mut pat, a, ai, a, ai)) } else { None };
                    let mk = |pat: &mut Pattern, charge| Branch { p: ai, n: k, ctrl: vec![Ctrl { cp: ai, cn: k, s: quad(pat, ai, k, ai, k) }], charge };
                    let cur = mk(&mut pat, None);
                    let chg = mk(&mut pat, Some(state()));
                    let photo=optical.map(|node| {
                        let cp=idx(node);
                        let mut branch=mk(&mut pat,None);
                        branch.ctrl.push(Ctrl {cp,cn:-1,s:quad(&mut pat,ai,k,cp,-1)});
                        Box::new(Photocurrent {branch,response:model.responsivity.clone()})
                    });
                    Elem::Diode { vold: op.v0, op, cur, chg, rs, photo }
                }
                Kind::Bjt { c, b, e, s, model, area } => {
                    let op = Box::new(BjtOp::new(model, *area, temp, tnom));
                    let (c, b, e, s) = (idx(*c), idx(*b), idx(*e), idx(*s));
                    let pick = |k: usize, ext: i32| if extra[di][k] >= 0 { extra[di][k] } else { ext };
                    let (ci, bi, ei) = (pick(0, c), pick(1, b), pick(2, e));
                    let mut res = vec![];
                    for (ext, int, g) in [(c, ci, op.gc), (b, bi, if op.rbi == 0.0 { op.gb } else { 0.0 }), (e, ei, op.ge)] {
                        if g > 0.0 {
                            res.push((quad(&mut pat, ext, int, ext, int), g));
                        }
                    }
                    let mut mk = |p: i32, n: i32, ctrls: &[(i32, i32)], charge: Option<usize>| Branch { p, n, ctrl: ctrls.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                    // transport current c' -> e', the two junction currents, the two charges
                    let br = vec![mk(ci, ei, &[(bi, ei), (bi, ci)], None), mk(bi, ei, &[(bi, ei)], None), mk(bi, ci, &[(bi, ci)], None), mk(bi, ei, &[(bi, ei), (bi, ci)], Some(state())), mk(bi, ci, &[(bi, ci)], Some(state()))];
                    // the junction to the substrate, at the collector or at the base: its capacitance and its current
                    let well = if op.m.subs > 0.0 { ci } else { bi };
                    let cs = if op.cjs > 0.0 { Some(Box::new(mk(s, well, &[(s, well)], Some(state())))) } else { None };
                    let sub = if op.iss > 0.0 { Some(Box::new((mk(s, well, &[(s, well)], None), 0.0))) } else { None };
                    let rb = if op.rbi != 0.0 { Some(Box::new(mk(b, bi, &[(b, bi), (bi, ei), (bi, ci)], None))) } else { None };
                    let cx = if op.cjx != 0.0 { Some(Box::new(mk(b, ci, &[(b, ci)], Some(state())))) } else { None };
                    Elem::Bjt { vbe: op.vcrit + op.lift[0] * op.vt, vbc: 0.0, op, br, res, cs, sub, cx, rb }
                }
                Kind::Fet { d: dn, g, s, model, area } => {
                    let op = Box::new(FetOp::new(model, *area, temp, tnom));
                    let (dn, g, s) = (idx(*dn), idx(*g), idx(*s));
                    let pick = |k: usize, ext: i32| if extra[di][k] >= 0 { extra[di][k] } else { ext };
                    let (dp, sp) = (pick(0, dn), pick(1, s));
                    let mut res = vec![];
                    for (ext, int, gc) in [(dn, dp, op.gd), (s, sp, op.gs)] {
                        if gc > 0.0 {
                            res.push((quad(&mut pat, ext, int, ext, int), gc));
                        }
                    }
                    let mut mk = |p: i32, n: i32, ctrls: &[(i32, i32)], charge: Option<usize>| Branch { p, n, ctrl: ctrls.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                    // channel current d' -> s', the two gate junctions
                    let mut br = vec![mk(dp, sp, &[(g, sp), (g, dp)], None), mk(g, sp, &[(g, sp)], None), mk(g, dp, &[(g, dp)], None)];
                    let mut meyer = vec![];
                    if !model.mesfet {
                        br.push(mk(g, sp, &[(g, sp)], Some(state())));
                        br.push(mk(g, dp, &[(g, dp)], Some(state())));
                    } else if op.cgs != 0.0 || op.cgd != 0.0 {
                        for n in [sp, dp] {
                            let st = state();
                            meyer.push(Meyer { br: mk(g, n, &[(g, sp), (g, dp)], Some(st)), s: mk(g, n, &[(g, n)], None).ctrl[0].s, st, overlap: 0.0 });
                        }
                    }
                    Elem::Fet { vgs: -1.0, vgd: -1.0, op, br, meyer, gate: Default::default(), res }
                }
                Kind::CryoEkv { nodes,card,scale } => {
                    let temperature=temp+273.15;
                    anyhow::ensure!(temperature>0. && temperature.is_finite() && *scale>0. && scale.is_finite(),"invalid EKV temperature or instance scale");
                    let nodes=nodes.map(idx);
                    let mut card=(**card).clone();
                    card.beta0*=scale;
                    card.cox_wl*=scale;
                    card.overlap*=scale;
                    card.kf/=scale;
                    if let Some(table)=&mut card.noise {
                        for k in table.gate_flicker.iter_mut().chain(&mut table.measured_gate_flicker) { *k/=scale; }
                    }
                    card.validate()?;
                    let mut mk=|p,n,charge| Branch { p,n,charge,ctrl:nodes[..3].iter().map(|&cp| Ctrl { cp,cn:nodes[3],s:quad(&mut pat,p,n,cp,nodes[3]) }).collect() };
                    let current=mk(nodes[0],nodes[2],None);
                    let charges=nodes.map(|p| mk(p,-1,Some(state())));
                    Elem::Cryo(Box::new(CryoElem { nodes,card,temperature,current,charges,previous:[0.;4] }))
                }
                Kind::Mosfet { d: dn, g, s, b, model, w, l, ad, as_, pd, ps, m } => {
                    let op = shared.get(MosOp::new(model, *w, *l, *ad, *as_, *pd, *ps, *m, temp, tnom));
                    // (the surface potential falls with temperature, as the energy gap does)
                    anyhow::ensure!(op.phi > 0.0, "{}: the surface potential of its model is {:.3} V at {temp} C; the level-1 equations need a positive one", d.name, op.phi);
                    let (dn, g, s, b) = (idx(*dn), idx(*g), idx(*s), idx(*b));
                    let pick = |k: usize, ext: i32| if extra[di][k] >= 0 { extra[di][k] } else { ext };
                    let (dint, sint) = (pick(0, dn), pick(1, s));
                    let mut res = vec![];
                    for (ext, int, gc) in [(dn, dint, op.gd), (s, sint, op.gs)] {
                        if gc > 0.0 {
                            res.push((quad(&mut pat, ext, int, ext, int), gc));
                        }
                    }
                    let mut mk = |p: i32, n: i32, ctrls: &[(i32, i32)], charge: Option<usize>| Branch { p, n, ctrl: ctrls.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                    // channel d' -> s' controlled by vgs, vds, vbs; bulk diodes; bulk charges
                    let mut br = vec![mk(dint, sint, &[(g, sint), (dint, sint), (b, sint)], None), mk(b, dint, &[(b, dint)], None), mk(b, sint, &[(b, sint)], None)];
                    let st = state();
                    br.push(mk(b, dint, &[(b, dint)], Some(st)));
                    br.push(mk(b, sint, &[(b, sint)], Some(state())));
                    let mut meyer = vec![];
                    if op.conserved_charge {
                        for p in [g,dint,b] {
                            br.push(mk(p,sint,&[(g,sint),(dint,sint),(b,sint)],Some(state())));
                        }
                    } else if op.has_gate_capacitance() {
                        for (p, n, overlap) in [(g, sint, op.cgso), (g, dint, op.cgdo), (g, b, op.cgbo)] {
                            let st = state();
                            meyer.push(Meyer { br: mk(p, n, &[(g, sint), (dint, sint), (b, sint)], Some(st)), s: mk(p, n, &[(p, n)], None).ctrl[0].s, st, overlap });
                        }
                    }
                    let at = [g, dint, b, sint];
                    let place = |k: usize| (at[k / 4] >= 0 && at[k % 4] >= 0).then(|| pat.find(at[k / 4] as usize, at[k % 4] as usize)).flatten();
                    let inner = Box::new(std::array::from_fn(|k| place(k).map_or(u32::MAX, |s| s as u32)));
                    Elem::Mos { vgs: op.vto * op.polarity, vds: 0.0, vbs: -1.0, von: 0.0, op, at, inner, st, gate: Default::default(), wires: Box::new(Wires { br, meyer, res }) }
                }
                Kind::Switch { p, n, cp, cn, model, initially_on } => {
                    let (p, n, cp, cn) = (idx(*p), idx(*n), idx(*cp), idx(*cn));
                    let br = Branch { p, n, ctrl: vec![Ctrl { cp: p, cn: n, s: quad(&mut pat, p, n, p, n) }, Ctrl { cp, cn, s: quad(&mut pat, p, n, cp, cn) }], charge: None };
                    // a positive hysteresis gives the switch a state; without one it is a smooth step of 1 mV, or of |vh|
                    let width = (model.vh <= 0.0).then(|| model.vh.abs().max(1e-3));
                    Elem::Switch { br, model: model.clone(), on: *initially_on, at: f64::NAN, now: *initially_on, flips: 0, during: *initially_on, seen: None, width, vc: f64::NEG_INFINITY, rise: None, answers: false }
                }
                Kind::CSwitch { p, n, ctrl, model, initially_on } => {
                    let (p, n) = (idx(*p), idx(*n));
                    let cbr = branch_of(*ctrl)? as i32;
                    let br = Branch { p, n, ctrl: vec![Ctrl { cp: p, cn: n, s: quad(&mut pat, p, n, p, n) }, Ctrl { cp: cbr, cn: -1, s: quad(&mut pat, p, n, cbr, -1) }], charge: None };
                    // the control is the current of the source; a negative hysteresis asks for a smooth step of |ih|
                    let width = (model.vh < 0.0).then(|| model.vh.abs());
                    Elem::Switch { br, model: model.clone(), on: *initially_on, at: f64::NAN, now: *initially_on, flips: 0, during: *initially_on, seen: None, width, vc: f64::NEG_INFINITY, rise: None, answers: false }
                }
                Kind::Behav { p, n, mode, prog } => {
                    let (p, n) = (idx(*p), idx(*n));
                    let mut cols: Vec<(i32, i32)> = vec![];
                    for var in &prog.vars {
                        cols.push(match var {
                            BVar::V(a, b) => (idx(*a), idx(*b)),
                            BVar::I(name) => {
                                let t = ckt.find_device(name).ok_or_else(|| anyhow::anyhow!("{}: i({name}) refers to an element that does not exist", d.name))?;
                                (branch_of(t)? as i32, -1)
                            }
                        });
                    }
                    let nv = cols.len();
                    if *mode == BMode::Voltage {
                        let b = extra[di][0];
                        let s = [slot(&mut pat, p, b), slot(&mut pat, n, b), slot(&mut pat, b, p), slot(&mut pat, b, n)];
                        let cs: Vec<[usize; 2]> = cols.iter().map(|(cp, cn)| [slot(&mut pat, b, *cp), slot(&mut pat, b, *cn)]).collect();
                        let br = Branch { p, n, ctrl: cols.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: [NONE; 4] }).collect(), charge: None };
                        Elem::Behav { br, vs: Some(Box::new((b as usize, s, cs))), prog: Box::new(prog.clone()), work: vec![], grad: vec![0.0; nv], xv: vec![0.0; nv], res: None, rate: None }
                    } else if let BMode::Derivative { backward } = mode {
                        // the unknown b of the equation 1 b - d(prog)/dt = 0: a charge that flows into the row of b
                        let b = extra[di][0];
                        let br = Branch { p: -1, n: b, ctrl: cols.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, -1, b, *cp, *cn) }).collect(), charge: Some(state()) };
                        Elem::Behav { br, vs: None, prog: Box::new(prog.clone()), work: vec![], grad: vec![0.0; nv], xv: vec![0.0; nv], res: None, rate: Some((slot(&mut pat, b, b), *backward)) }
                    } else {
                        let charge = if *mode == BMode::Charge { Some(state()) } else { None };
                        let br = Branch { p, n, ctrl: cols.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                        // a resistor written as a formula: its temperature law divides the current
                        let res = match d.passive.as_ref().filter(|_| *mode == BMode::Current) {
                            Some(own) => {
                                let (t, factor) = own.at(temp, tnom, 0.0, 0.0);
                                anyhow::ensure!(factor > 0.0 && factor.is_finite(), "{}: its temperature coefficients multiply the resistance by {factor:e} at {t} C", d.name);
                                Some((factor, if own.noiseless { 0.0 } else { 4.0 * BOLTZMANN * (t + 273.15) }))
                            }
                            None => None,
                        };
                        Elem::Behav { br, vs: None, prog: Box::new(prog.clone()), work: vec![], grad: vec![0.0; nv], xv: vec![0.0; nv], res, rate: None }
                    }
                }
                Kind::Tline { p1, n1, p2, n2, z0, td } => {
                    let (p1, n1, p2, n2) = (idx(*p1), idx(*n1), idx(*p2), idx(*n2));
                    let (b1, b2) = (extra[di][0], extra[di][1]);
                    let s = [
                        slot(&mut pat, p1, b1),
                        slot(&mut pat, n1, b1),
                        slot(&mut pat, p2, b2),
                        slot(&mut pat, n2, b2),
                        slot(&mut pat, b1, p1),
                        slot(&mut pat, b1, n1),
                        slot(&mut pat, b1, b1),
                        slot(&mut pat, b1, p2),
                        slot(&mut pat, b1, n2),
                        slot(&mut pat, b1, b2),
                        slot(&mut pat, b2, p2),
                        slot(&mut pat, b2, n2),
                        slot(&mut pat, b2, b2),
                        slot(&mut pat, b2, p1),
                        slot(&mut pat, b2, n1),
                        slot(&mut pat, b2, b1),
                    ];
                    Elem::Tline { ports: [p1, n1, p2, n2], b1: b1 as usize, b2: b2 as usize, s: Box::new(s), z0: *z0, td: *td, hist: vec![], w: [0.0; 2] }
                }
                Kind::Line { ports, r, l, g, c, len } => {
                    let whole = |m: &[f64]| m.iter().map(|x| x * len).collect::<Vec<f64>>();
                    let line = Line::new(ports.len() / 2, &whole(r), &whole(l), &whole(g), &whole(c)).with_context(|| d.name.clone())?;
                    let (u, w) = line.waves();
                    let ports = ports.iter().map(|(p, n)| (idx(*p), idx(*n))).collect();
                    Elem::Block(Box::new(Block::new(&mut pat, slot, ports, &extra[di], u, w, Law::Line { line, kelvin: temp + 273.15, model: Default::default() })))
                }
                Kind::Nport { ports, net, model } => {
                    // a = v + z0 i
                    let n = ports.len();
                    let diagonal = |x: f64| (0..n * n).map(|k| if k % (n + 1) == 0 { x } else { 0.0 }).collect::<Vec<f64>>();
                    let ports = ports.iter().map(|(p, n)| (idx(*p), idx(*n))).collect();
                    Elem::Block(Box::new(Block::new(&mut pat, slot, ports, &extra[di], diagonal(1.0), diagonal(net.z0), Law::table(net, model))))
                }
            };
            elems.push(e);
        }
        // mutual inductances couple the branch equations of two inductors
        for d in &ckt.devices {
            if let Kind::Mutual { l1, l2, k } = &d.kind {
                let (b1, b2) = (branch_of(*l1)?, branch_of(*l2)?);
                let lv = |i: usize| if let Kind::Inductor { l, .. } = &ckt.devices[i].kind { *l } else { 0.0 };
                let m = k * (lv(*l1) * lv(*l2)).sqrt();
                let (s12, s21) = (pat.slot(b1, b2), pat.slot(b2, b1));
                for e in elems.iter_mut() {
                    if let Elem::Ind { br, coupled, .. } = e {
                        if *br == b1 {
                            coupled.push((b2, m, s12));
                        } else if *br == b2 {
                            coupled.push((b1, m, s21));
                        }
                    }
                }
            }
        }
        // diagonal of every voltage unknown (gmin stepping needs it in the pattern)
        let diag: Vec<usize> = (0..n).map(|i| if is_voltage[i] { pat.slot(i, i) } else { NONE }).collect();
        let mut is_rate = vec![false; n];
        // (what jumps wherever the slope of a signal under `ddt()` does)
        let mut jumping = vec![false; n];
        for (d, extra) in ckt.devices.iter().zip(&extra) {
            let Kind::Behav { p, n, mode, prog } = &d.kind else { continue };
            let of_rate = prog.vars.iter().any(|v| matches!(v, BVar::I(name) if ckt.find_device(name).is_some_and(|d| matches!(ckt.devices[d].kind, Kind::Behav { mode: BMode::Derivative { backward: true }, .. }))));
            match mode {
                BMode::Derivative { .. } => {
                    is_rate[extra[0] as usize] = true;
                    jumping[extra[0] as usize] = of_rate;
                }
                BMode::Voltage if of_rate && (*p == 0) != (*n == 0) => jumping[p.max(n) - 1] = true,
                _ => {}
            }
        }
        let judged = is_voltage.iter().zip(&jumping).map(|(voltage, jumps)| *voltage && !jumps).collect();
        let solver = Solver::new(pat, names.clone());
        // the matrix of linear elements changes with the time step only: the solver may keep a factorisation
        let linear = elems.iter().all(|e| matches!(e, Elem::Res { .. } | Elem::Cap { .. } | Elem::Ind { .. } | Elem::Vsrc { .. } | Elem::Isrc { .. } | Elem::Vcvs { .. } | Elem::Vccs { .. } | Elem::Cccs { .. } | Elem::Ccvs { .. } | Elem::Tline { .. } | Elem::Block(_)));
        let mut solver = solver;
        solver.reuse = linear;
        solver.method = ckt.options.solver;
        let hysteretic=elems.iter().enumerate().filter_map(|(i,e)| matches!(e,Elem::Switch {width:None,..}).then_some(i)).collect();
        let mut storage = Storage::of(&elems, nstate);
        storage.held.retain(|i| !jumping[*i]);
        let tangent = vec![[0.0; 2]; storage.controls.len()];
        // the equations of nodes that the current of a source closes: it may jump, and the currents of the charges there with it
        let mut jumps: Vec<bool> = is_voltage.iter().map(|v| !v).collect();
        elems.iter().for_each(|e| if let Elem::Ind { br, .. } = e { jumps[*br] = false });
        let mut closed = vec![false; n];
        for (r, c) in &solver.pattern.entries {
            closed[*r as usize] |= is_voltage[*r as usize] && jumps[*c as usize];
        }
        let smooth=elems.iter().enumerate().filter_map(|(i,e)| matches!(e,Elem::Switch {width:Some(_),..}).then_some(i)).collect();
        let uses_hertz = ckt.devices.iter().any(|d| matches!(&d.kind, Kind::Behav { prog, .. } if prog.uses_hertz()));
        Ok(Engine { ckt, names, n, is_voltage, is_rate, judged, hertz: None, uses_hertz, times: [0.0; 2], elems, hysteretic, smooth, jumps: (false, false), linear, solver, a0: 0.0, rhs: vec![0.0; n], q0: vec![0.0; nstate], q1: vec![0.0; nstate], q2: vec![0.0; nstate], i0: vec![0.0; nstate], i1: vec![0.0; nstate], storage, tangent, size: vec![[0.0; 2]; nstate], closed, diag, noncon: false, flow: vec![0.0; n], residual: vec![0.0; n], terms: vec![0.0; n], held: vec![], anchor: None, blame: None, warnings: vec![], solves: 0, factored: false, rested: None, temp, time: 0.0, bp_req: vec![], coarse: f64::INFINITY, least: 0.0, crossings: vec![], transition: None, landing: 1.0, fault: None, batch: None, reread: None })
    }

    #[inline]
    fn add(&mut self, s: usize, v: f64) {
        if s != NONE {
            self.solver.values[s] += v;
        }
    }
    #[inline]
    fn radd(&mut self, r: i32, v: f64) {
        if r >= 0 {
            self.rhs[r as usize] += v;
        }
    }
    #[inline]
    fn quad_add(&mut self, s: &[usize; 4], g: f64) {
        self.add(s[0], g);
        self.add(s[1], -g);
        self.add(s[2], -g);
        self.add(s[3], g);
    }

    /// Note the current `i` an element carries from `p` to `n`: the residual
    /// test refers the currents into a node to the largest of them.
    #[inline]
    fn carry(&mut self, p: i32, n: i32, i: f64) {
        let i = i.abs();
        if p >= 0 && i > self.flow[p as usize] {
            self.flow[p as usize] = i;
        }
        if n >= 0 && i > self.flow[n as usize] {
            self.flow[n as usize] = i;
        }
    }

    /// Stamp a branch: `value` is its current or charge at the controlling
    /// voltages `vc`, `der` the derivatives.
    fn derivative(&self, ld: &Load, st: usize, q: f64) -> f64 {
        ld.a0 * (q - self.q1[st]) - ld.a2 * (self.q1[st] - self.q2[st]) - if ld.trap { self.i1[st] } else { 0.0 }
    }

    /// The two-step backward difference over a step of the trapezoidal rule.
    /// That rule makes a derivative from the one before it, and what is wrong
    /// with the first alternates in sign ever after: in a derivative that is
    /// differentiated once more it would grow with every step. The first step
    /// after a corner is one of backward Euler, so that the point behind the
    /// last one is on this side of it.
    fn backward(&self, ld: &Load) -> Load {
        let (h, behind) = (2.0 / ld.a0, self.times[0] - self.times[1]);
        if behind > 0.0 { Load::gear(h, behind, ld.time, ld.gmin) } else { Load { a0: 1.0 / h, trap: false, ..*ld } }
    }

    fn stamp(&mut self, b: &Branch, value: f64, der: &[f64], vc: &[f64], ld: &Load) {
        let Some((ieq, scale)) = self.branch((b.p, b.n), b.charge, value, der, vc, ld) else { return };
        for (c, d) in b.ctrl.iter().zip(der) {
            self.quad_add(&c.s, d * scale);
        }
        self.radd(b.p, -ieq);
        self.radd(b.n, ieq);
    }

    /// The current of a branch as the equations take it: its equivalent
    /// source, and the factor from `der` to the conductances. A charge is
    /// noted on the way; in a DC solution it has no current.
    #[inline]
    fn branch(&mut self, (p, n): (i32, i32), charge: Option<usize>, value: f64, der: &[f64], vc: &[f64], ld: &Load) -> Option<(f64, f64)> {
        let (i, scale) = match charge {
            None => (value, 1.0),
            Some(st) => {
                self.q0[st] = value;
                if ld.dc {
                    self.i0[st] = 0.0;
                    return None;
                }
                let mut c = 0.0;
                for (t, (d, v)) in self.tangent[self.storage.controls(st)].iter_mut().zip(der.iter().zip(vc)) {
                    *t = [*d, *v];
                    c += d.abs();
                }
                self.size[st] = [value.abs(), self.ckt.options.vntol * c];
                let i = self.derivative(ld, st, value);
                self.i0[st] = i;
                (i, ld.a0)
            }
        };
        self.carry(p, n, i);
        Some((der.iter().zip(vc).fold(i, |ieq, (d, v)| ieq - d * scale * v), scale))
    }

    /// The same for a charge `q` between two nodes that their own voltage
    /// `v` controls, with the capacitance `c`.
    #[allow(clippy::too_many_arguments)]
    fn stamp_charge(&mut self, p: i32, n: i32, st: usize, s: &[usize; 4], c: f64, q: f64, v: f64, ld: &Load) {
        self.q0[st] = q;
        if ld.dc {
            self.i0[st] = 0.0;
            return;
        }
        self.tangent[self.storage.starts[st]] = [c, v];
        self.size[st] = [q.abs(), self.ckt.options.vntol * c.abs()];
        let i = self.derivative(ld, st, q);
        self.i0[st] = i;
        self.carry(p, n, i);
        let g = ld.a0 * c;
        self.quad_add(s, g);
        self.radd(p, g * v - i);
        self.radd(n, i - g * v);
    }

    /// Bring what is stored at a time point to the solution `x` of the
    /// equations as the last load, at `at`, linearised them: the charges and
    /// fluxes, their amounts and currents, and the waves of lines. These
    /// are the charges of the solution up to the square of the last
    /// correction, and they are the ones that satisfy Kirchhoff's current
    /// law there to the last digit: a node without a path for a current
    /// keeps its charge over any number of steps, however loose the
    /// tolerances of the iteration. (With the charges of the iterate
    /// before the solution, as SPICE keeps them, it gains or loses the
    /// capacitance times the last correction in every step.)
    pub(crate) fn settle(&mut self, at: &[f64], x: &[f64], ld: &Load) {
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let backward = if ld.trap { self.backward(ld) } else { *ld };
        for st in 0..self.q0.len() {
            let mut dq = 0.0;
            for k in self.storage.controls(st) {
                let ([p, n], [c, was]) = (self.storage.controls[k], self.tangent[k]);
                dq += c * (v(p) - v(n) - was);
            }
            self.q0[st] += dq;
            self.i0[st] += ld.a0 * dq;
            self.size[st][0] = self.size[st][0].max(self.q0[st].abs());
        }
        for e in self.elems.iter_mut() {
            match e {
                Elem::Ind { a, b, br, l, st, coupled, .. } => {
                    let fluxes = || std::iter::once(*l * x[*br]).chain(coupled.iter().map(|(ob, m, _)| m * x[*ob]));
                    self.q0[*st] = fluxes().sum();
                    self.i0[*st] = v(*a) - v(*b);
                    self.size[*st][0] = fluxes().map(f64::abs).sum();
                }
                Elem::Osdi(o) if !o.charge.is_empty() => {
                    let inst = &mut o.state.get_mut().inst;
                    inst.load_capacitances();
                    // (each local node: the change of its charge, and its capacitance)
                    let mut change = vec![[0.0f64; 2]; inst.nlocal];
                    for ((r, c), jac) in inst.entries.iter().zip(&inst.jac_react) {
                        if o.glob[*c] >= 0 {
                            let g = o.glob[*c] as usize;
                            change[*r][0] += jac * (x[g] - at[g]);
                        }
                        if r == c {
                            change[*r][1] += jac.abs();
                        }
                    }
                    for (l, st) in &o.charge {
                        let [dq, c] = change[*l];
                        self.q0[*st] += dq;
                        self.i0[*st] += ld.a0 * dq;
                        self.size[*st] = [self.q0[*st].abs(), self.ckt.options.vntol * c];
                    }
                }
                Elem::Behav { br: Branch { charge: Some(st), .. }, rate: Some((_, true)), .. } => {
                    self.i0[*st] = backward.a0 * (self.q0[*st] - self.q1[*st]) - backward.a2 * (self.q1[*st] - self.q2[*st]);
                }
                Elem::Tline { ports, b1, b2, z0, w, .. } => *w = [v(ports[0]) - v(ports[1]) + *z0 * x[*b1], v(ports[2]) - v(ports[3]) + *z0 * x[*b2]],
                _ => {}
            }
        }
    }

    /// What the last load leaves of its equations at `x`: the right-hand
    /// side less the matrix times `x`.
    pub(crate) fn remainder(&self, x: &[f64]) -> Vec<f64> {
        let mut left = self.rhs.clone();
        for (&(r, c), g) in self.solver.pattern.entries.iter().zip(&self.solver.values) {
            left[r as usize] -= g * x[c as usize];
        }
        left
    }

    /// The equations that hold a charge or a flux.
    pub(crate) fn holding(&self) -> &[usize] {
        &self.storage.held
    }

    /// What each equation holds, at the end of the step in hand (`now`) or at
    /// the last accepted point.
    pub(crate) fn held(&self, now: bool, sum: &mut [Held]) {
        sum.fill(Held::default());
        let (charges, currents) = if now { (&self.q0, &self.i0) } else { (&self.q1, &self.i1) };
        for (((q, i), [amount, least]), rows) in charges.iter().zip(currents).zip(&self.size).zip(&self.storage.rows) {
            for (row, sign) in rows.iter().zip([1.0, -1.0]) {
                if *row >= 0 {
                    let to = &mut sum[*row as usize];
                    to.charge += sign * q;
                    to.current += sign * i;
                    to.amount += amount;
                    to.least += least;
                }
            }
        }
    }

    /// Fill the matrix and the right-hand side for the iterate `x`.
    pub fn load(&mut self, x: &[f64], ld: &Load) {
        self.solver.clear();
        self.factored = false;
        self.rhs.iter_mut().for_each(|v| *v = 0.0);
        self.flow.iter_mut().for_each(|v| *v = 0.0);
        self.noncon = false;
        self.blame = None;
        // (a time step solved anew: at another time, or with another length or rule)
        let fresh = !ld.dc && (ld.time != self.time || ld.a0 != self.a0);
        self.time = ld.time;
        self.a0 = ld.a0;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let mut astable = false;
        let mut elems = std::mem::take(&mut self.elems);
        // the compiled models first: each evaluates from its own voltages into its own memory
        {
            let mut models: Vec<&mut OsdiElem> = elems.iter_mut().filter_map(|e| if let Elem::Osdi(o) = e { Some(&mut **o) } else { None }).collect();
            // (not from a thread that is itself one of many, as the samples of a Monte Carlo run are)
            let pool = if models.len() >= PARALLEL_MODELS && rayon::current_thread_index().is_none() { model_pool() } else { None };
            match pool {
                Some(pool) => {
                    let parts = pool.current_num_threads().min((models.len() / MODELS_PER_THREAD).max(2));
                    let chunk = models.len().div_ceil(parts);
                    pool.install(|| models.par_chunks_mut(chunk).for_each(|part| part.iter_mut().for_each(|o| o.evaluate(x, ld))));
                }
                None => models.iter_mut().for_each(|o| o.evaluate(x, ld)),
            }
        }
        for e in elems.iter_mut() {
            match e {
                Elem::Res { a, b, s, g, .. } => {
                    let s = *s;
                    self.quad_add(&s, *g);
                    self.carry(*a, *b, *g * (v(*a) - v(*b)));
                }
                Elem::Cap { a, b, s, c, st, ic } => {
                    let vab = if ld.uic { ic.unwrap_or(v(*a) - v(*b)) } else { v(*a) - v(*b) };
                    self.stamp_charge(*a, *b, *st, s, *c, *c * vab, vab, ld);
                }
                Elem::Ind { a, b, br, s, sbb, l, st, coupled, .. } => {
                    // current a -> b through the branch
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    let mut flux = *l * x[*br];
                    let mut size = flux.abs();
                    for (ob, m, _) in coupled.iter() {
                        flux += m * x[*ob];
                        size += (m * x[*ob]).abs();
                    }
                    self.size[*st] = [size, self.ckt.options.abstol * *l];
                    self.q0[*st] = flux;
                    self.carry(*a, *b, x[*br]);
                    if ld.dc {
                        self.i0[*st] = 0.0;
                    } else {
                        // v = a0 (flux - flux1) - v1 (trapezoidal)
                        self.add(*sbb, -ld.a0 * *l);
                        for (_, m, sl) in coupled.iter() {
                            self.add(*sl, -ld.a0 * m);
                        }
                        let hist = self.derivative(ld, *st, 0.0);
                        self.rhs[*br] += hist;
                        self.i0[*st] = v(*a) - v(*b);
                    }
                }
                Elem::Vsrc { p, n, br, s, src } => {
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    let val = if ld.dc && !ld.tran_op { src.dc_value() } else { src.at(ld.time) };
                    self.rhs[*br] += val * ld.src_scale;
                    self.carry(*p, *n, x[*br]);
                }
                Elem::Isrc { p, n, src } => {
                    let val = if ld.dc && !ld.tran_op { src.dc_value() } else { src.at(ld.time) } * ld.src_scale;
                    self.radd(*p, -val);
                    self.radd(*n, val);
                    self.carry(*p, *n, val);
                }
                Elem::Vcvs { p, n, br, s, gain } => {
                    self.carry(*p, *n, x[*br]);
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    self.add(s[4], -*gain);
                    self.add(s[5], *gain);
                }
                Elem::Vccs { s, gm } => {
                    let s = *s;
                    self.quad_add(&s, *gm);
                }
                Elem::Cccs { s, gain } => {
                    self.add(s[0], *gain);
                    self.add(s[1], -*gain);
                }
                Elem::Ccvs { s, r, .. } => {
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    self.add(s[4], -*r);
                }
                Elem::Diode { op, cur, chg, rs, vold, photo } => {
                    if let Some(s) = rs {
                        let s = *s;
                        self.quad_add(&s, op.gs);
                    }
                    let mut vd = v(cur.p) - v(cur.n);
                    if ld.init {
                        vd = op.v0;
                    } else {
                        let (lim, limited) = if op.bv > 0.0 && vd < (-op.bvt + 10.0 * op.vtebrk).min(0.0) {
                            // reverse breakdown: limit on the mirrored characteristic
                            let (l, f) = pnjlim(-(vd + op.bvt), -(*vold + op.bvt), op.vtebrk, op.vcrit);
                            (-(l + op.bvt), f)
                        } else {
                            pnjlim_from(op.vfrom, vd, *vold, op.vlim, op.vcrit)
                        };
                        vd = lim;
                        self.noncon |= limited;
                    }
                    *vold = vd;
                    let (i, g) = op.current(vd, ld.gmin);
                    self.stamp(cur, i, &[g], &[vd], ld);
                    if let Some(light)=photo {
                        let power=v(light.branch.ctrl[1].cp);
                        let (iph,deriv)=light.at(vd,power);
                        self.stamp(&light.branch,iph,&deriv,&[vd,power],ld);
                    }
                    let (q, c) = op.charge(vd, i - ld.gmin * vd, g - ld.gmin);
                    self.stamp(chg, q, &[c], &[vd], ld);
                }
                Elem::Bjt { op, br, res, vbe, vbc, cs, sub, cx, rb } => {
                    for (s, g) in res.iter() {
                        let s = *s;
                        self.quad_add(&s, *g);
                    }
                    let pol = op.polarity;
                    let (bi, ei, ci) = (br[1].p, br[1].n, br[2].n);
                    let (mut ve, mut vc) = (pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)));
                    let mut held = ld.init;
                    if ld.init {
                        ve = if op.m.off { 0.0 } else { op.vcrit + op.lift[0] * op.vt };
                        vc = 0.0;
                    } else {
                        let (l1, f1) = pnjlim_from(op.lift[0] * op.m.nf * op.vt, ve, *vbe, op.m.nf * op.vt, op.vcrit);
                        let (l2, f2) = pnjlim_from(op.lift[0] * op.m.nr * op.vt, vc, *vbc, op.m.nr * op.vt, op.vcrit);
                        ve = l1;
                        vc = l2;
                        held = f1 || f2;
                        self.noncon |= held;
                    }
                    *vbe = ve;
                    *vbc = vc;
                    let e = op.eval(ve, vc, ld.gmin);
                    // currents in the device frame: multiply by the polarity;
                    // derivatives with respect to node voltages are unchanged
                    let (pve, pvc) = (pol * ve, pol * vc);
                    self.stamp(&br[0], pol * e.it, &[e.dit_dvbe, e.dit_dvbc], &[pve, pvc], ld);
                    self.stamp(&br[1], pol * e.ibe, &[e.gpi], &[pve], ld);
                    self.stamp(&br[2], pol * e.ibc, &[e.gmu], &[pvc], ld);
                    self.stamp(&br[3], pol * e.qbe, &[e.cbe_dvbe, e.cbe_dvbc], &[pve, pvc], ld);
                    self.stamp(&br[4], pol * e.qbc, &[e.cbc], &[pvc], ld);
                    if let Some(b) = rb {
                        // (while the junctions are held back, the resistance stays that of their voltages)
                        let vr = v(b.p) - v(b.n);
                        let d = if held { 0.0 } else { pol * vr };
                        self.stamp(b, e.gb * vr, &[e.gb, d * e.dgb_dvbe, d * e.dgb_dvbc], &[vr, pve, pvc], ld);
                    }
                    let sign = op.substrate_sign();
                    if let Some(b) = cs {
                        // (in forward bias the capacitance goes on in a straight line from 0 V, as in SPICE: `fc` is for the other two)
                        let vs = sign * (v(b.p) - v(b.n));
                        let (q, c) = depletion(vs, op.cjs, op.m.vjs, op.m.mjs, 0.0);
                        self.stamp(b, sign * q, &[c], &[sign * vs], ld);
                    }
                    if let Some((b, vold)) = sub.as_deref_mut() {
                        let mut vs = sign * (v(b.p) - v(b.n));
                        if ld.init {
                            vs = 0.0;
                        } else {
                            let vt = op.m.ns * op.vt;
                            let (lim, limited) = pnjlim_from(op.lift_sub * vt, vs, *vold, vt, op.vcrit_sub);
                            vs = lim;
                            self.noncon |= limited;
                        }
                        *vold = vs;
                        let (i, g) = op.substrate(vs, ld.gmin);
                        self.stamp(b, sign * i, &[g], &[sign * vs], ld);
                    }
                    if let Some(b) = cx {
                        let vx = pol * (v(b.p) - v(b.n));
                        let (q, c) = depletion(vx, op.cjx, op.m.vjc, op.m.mjc, op.m.fc);
                        self.stamp(b, pol * q, &[c], &[pol * vx], ld);
                    }
                }
                Elem::Fet { op, br, meyer, gate, res, vgs, vgd } => {
                    for (s, g) in res.iter() {
                        let s = *s;
                        self.quad_add(&s, *g);
                    }
                    let pol = op.polarity;
                    let (g, sp, dp) = (br[1].p, br[1].n, br[2].n);
                    let (mut vs, mut vd) = (pol * (v(g) - v(sp)), pol * (v(g) - v(dp)));
                    if ld.init {
                        // (as SPICE: both junctions reverse-biased by 1 V)
                        vs = -1.0;
                        vd = -1.0;
                    } else {
                        let (l1, f1) = pnjlim_from(op.vfrom, vs, *vgs, op.vte, op.vcrit);
                        let (l2, f2) = pnjlim_from(op.vfrom, vd, *vgd, op.vte, op.vcrit);
                        let (l1, l2) = (fetlim(l1, *vgs, op.vto), fetlim(l2, *vgd, op.vto));
                        self.noncon |= f1 || f2 || (l1 - vs).abs() > 1e-9 * (1.0 + vs.abs()) || (l2 - vd).abs() > 1e-9 * (1.0 + vd.abs());
                        vs = l1;
                        vd = l2;
                    }
                    *vgs = vs;
                    *vgd = vd;
                    let e = op.eval(vs, vd, ld.gmin);
                    let (pvs, pvd) = (pol * vs, pol * vd);
                    self.stamp(&br[0], pol * e.id, &[e.gm + e.gds, -e.gds], &[pvs, pvd], ld);
                    self.stamp(&br[1], pol * e.igs, &[e.ggs], &[pvs], ld);
                    self.stamp(&br[2], pol * e.igd, &[e.ggd], &[pvd], ld);
                    if let [.., qs, qd] = &br[3..] {
                        self.stamp(qs, pol * e.qgs, &[e.cgs], &[pvs], ld);
                        self.stamp(qd, pol * e.qgd, &[e.cgd], &[pvd], ld);
                    }
                    // the gate capacitances of the MESFET, integrated as Meyer's
                    let volts = [pvs, pvd];
                    for (k, ((m, was), c)) in meyer.iter().zip(gate.iter_mut()).zip([e.cgs, e.cgd]).enumerate() {
                        was.half0 = 0.5 * c;
                        if ld.dc {
                            self.q0[m.st] = c * volts[k];
                            self.i0[m.st] = 0.0;
                            continue;
                        }
                        let c = was.half0 + was.half1;
                        let since = volts[k] - was.v1;
                        let mut der = e.slopes[k].map(|d| 0.5 * pol * d * since);
                        der[k] += c;
                        self.stamp(&m.br, self.q1[m.st] + c * since, &der, &volts, ld);
                        self.size[m.st][0] = (c * volts[k]).abs();
                    }
                }
                Elem::Cryo(m) => {
                    let actual=m.volts(x);
                    let mut volts=actual;
                    if ld.init && !ld.uic && actual==[0.;4] {
                        // At a cold all-zero Newton guess both channels may
                        // underflow. Start the tangent in inversion at Vds=0.
                        volts[1]=(m.card.vth0+0.1)*if m.card.polarity==cryo_ekv::Polarity::N {1.} else {-1.};
                    } else if !ld.init {
                        for (k,v) in volts[..3].iter_mut().enumerate() {
                            *v=v.clamp(m.previous[k]-0.25,m.previous[k]+0.25);
                        }
                    }
                    self.noncon |= volts!=actual;
                    m.previous=volts;
                    let op=m.card.at(m.temperature,volts);
                    self.stamp(&m.current,op.id,&op.did_dv,&volts,ld);
                    for (k,br) in m.charges.iter().enumerate() {
                        self.stamp(br,op.charge[k],&op.dq_dv[k],&volts,ld);
                    }
                }
                Elem::Mos { op, at, inner, st, gate, vgs, vds, vbs, von: threshold, wires } => {
                    if op.gd > 0.0 || op.gs > 0.0 {
                        for (s, g) in &wires.res {
                            self.quad_add(s, *g);
                        }
                    }
                    let pol = op.polarity;
                    let [g, d, b, s] = *at;
                    let (mut vg, mut vd, mut vb) = (pol * (v(g) - v(s)), pol * (v(d) - v(s)), pol * (v(b) - v(s)));
                    if ld.init {
                        vg = op.vto * pol;
                        vd = 0.0;
                        vb = -1.0;
                        if op.vto * pol <= 0.0 {
                            // depletion device or zero threshold: start on
                            vg = op.vto * pol + 0.5;
                        }
                    } else {
                        // limit in the frame of the conducting direction, as SPICE does
                        let von = *threshold;
                        // (a limited gate or drain voltage, like a limited junction, asks for another iteration
                        // of a DC solution: the equations are then not those of the iterate)
                        let limited;
                        if *vds >= 0.0 {
                            let (lg, ld) = (fetlim(vg, *vgs, von), limvds(vd, *vds));
                            limited = lg != vg || ld != vd;
                            vg = lg;
                            vd = ld;
                        } else {
                            let vgd = fetlim(vg - vd, *vgs - *vds, von);
                            let ld = -limvds(-vd, -*vds);
                            limited = vgd != vg - vd || ld != vd;
                            if limited {
                                vd = ld;
                                vg = vgd + vd;
                            }
                        }
                        let (lb, f) = if vd >= 0.0 { pnjlim_from(op.vfrom, vb, *vbs, op.vt, vcrit(op.iss.max(1e-30), op.vt)) } else { (pnjlim_from(op.vfrom, vb - vd, *vbs - *vds, op.vt, vcrit(op.isd.max(1e-30), op.vt)).0 + vd, false) };
                        vb = lb;
                        self.noncon |= f || (ld.dc && limited);
                    }
                    *vgs = vg;
                    *vds = vd;
                    *vbs = vb;
                    let e = op.eval(vg, vd, vb);
                    *threshold = e.von;
                    let by = [pol * vg, pol * vd, pol * vb];
                    let mut sum = Inner::default();
                    let mut put = |engine: &mut Self, (p, n): (usize, usize), charge: Option<usize>, value: f64, der: [f64; 3]| {
                        if let Some((ieq, k)) = engine.branch((at[p], at[n]), charge, value, &der, &by, ld) {
                            sum.add(p, n, ieq, der.map(|d| d * k));
                        }
                    };
                    put(self, (1, 3), None, pol * e.ids, [e.gm, e.gds, e.gmbs]);
                    if op.conserved_charge {
                        for (k, q) in op.terminal_charges(vg, vd, vb).into_iter().enumerate() {
                            put(self, (k, 3), Some(*st + 2 + k), pol * q.v, q.d);
                        }
                    } else if op.has_gate_capacitance() {
                        // Meyer capacitances, in the frame of the conducting direction
                        let overlap = [op.cgso, op.cgdo, op.cgbo];
                        for (k, (was, half)) in gate.iter_mut().zip(op.gate_capacitances(vg, vd, &e)).enumerate() {
                            let st = *st + 2 + k;
                            let volts = if k == 0 { by[0] } else { by[0] - by[k] };
                            was.half0 = half.v;
                            if ld.dc {
                                self.q0[st] = (2.0 * half.v + overlap[k]) * volts;
                                self.i0[st] = 0.0;
                                continue;
                            }
                            let c = half.v + was.half1 + overlap[k];
                            // The current of the capacitance follows its own voltage and, through the capacitance,
                            // all the others. That part, `dC/dv dv/dt`, does not become small with the time step:
                            // without it in the matrix the iterations do not converge at a fast edge, however
                            // short the step.
                            let since = volts - was.v1;
                            let mut der = half.d.map(|d| pol * d * since);
                            der[0] += c;
                            if k > 0 {
                                der[k] -= c;
                            }
                            put(self, (0, if k == 0 { 3 } else { k }), Some(st), self.q1[st] + c * since, der);
                            // (the charge sums what has flowed: it says nothing of what the capacitance holds)
                            self.size[st][0] = (c * volts).abs();
                        }
                    }
                    // the junctions between the bulk and the drain and source, each with its charge
                    for (k, (v, is, c, side)) in [(vb - vd, op.isd, op.cbd, op.cbdsw), (vb, op.iss, op.cbs, op.cbssw)].into_iter().enumerate() {
                        let end = if k == 0 { 1 } else { 3 };
                        let (i, g) = op.bulk_diode(v, is, ld.gmin);
                        let (q, c) = op.bulk_charge(v, c, side);
                        for (charge, value, slope) in [(None, i, g), (Some(*st + k), q, c)] {
                            if let Some((ieq, scale)) = self.branch((b, at[end]), charge, pol * value, &[slope], &[pol * v], ld) {
                                let g = slope * scale;
                                sum.add(2, end, ieq, [0.0, if k == 0 { -g } else { 0.0 }, g]);
                            }
                        }
                    }
                    for (s, g) in inner.iter().zip(sum.g.as_flattened()) {
                        if *s != u32::MAX {
                            self.solver.values[*s as usize] += g;
                        }
                    }
                    for (n, i) in at.iter().zip(sum.i) {
                        self.radd(*n, i);
                    }
                }
                Elem::Switch { br, model, on, at, now, flips, during, width, vc, rise, answers, .. } => {
                    let vsw = v(br.p) - v(br.n);
                    let mut vctl = v(br.ctrl[1].cp) - v(br.ctrl[1].cn);
                    // A switch with a state is on above its upper threshold, off below its lower one, and between
                    // them as it was.
                    //
                    // In a DC solution it is, as in SPICE, in the state it came with at the first iterate (a
                    // guess, not a solution) and then follows its control, between the thresholds as in the
                    // iteration before. Where no state agrees with its own effect on the control (a relaxation
                    // oscillator that senses its own node) the iterations would turn it on and off without end:
                    // after `SWITCH_FLIPS` changes the point a transient starts from holds the state it came
                    // with, and a DC analysis, which has no answer, stops with the name of the switch.
                    //
                    // A time step starts in the state of the last accepted point, and a control that passes
                    // the threshold in the course of the step changes the state at the end of it, once the
                    // point is accepted (`foresee_switching` cuts the step to end there). A control that the
                    // step takes past the threshold by more than it had to go (the crossing, on the straight
                    // line from the accepted point, lies in the first half of the step) has jumped at the
                    // start of the step, as the voltage across a freewheeling switch does when the other
                    // switch of a converter opens: the state then changes in the iterations, for the whole
                    // step. A switch that undoes that change within the step holds its accepted state after
                    // `STEP_FLIPS` changes.
                    if width.is_none() {
                        // (the first iterate of a solution is a guess: nothing is read from it)
                        let guess = ld.init || fresh;
                        if guess {
                            (*now, *flips) = (*on, 0);
                        }
                        let want = switch_on(model, vctl, *now);
                        if want != *now && !guess && (ld.dc || want == *on || switches_early(model, *at, vctl, *on)) {
                            let limit = if ld.dc { SWITCH_FLIPS } else { STEP_FLIPS };
                            *flips = flips.saturating_add(1);
                            let to = if *flips <= limit { want } else { *on };
                            if to != *now {
                                *now = to;
                                self.noncon = true;
                            }
                            astable |= ld.dc && !ld.tran_op && *flips > limit;
                        }
                        *during = *now;
                    }
                    if let Some(w) = *width {
                        // The conductance of the smooth switch grows across its transition like the current of a
                        // junction with voltage. Where the switch is controlled by a voltage it changes itself
                        // (its own, for an ideal diode), the control is limited on its way up through the
                        // transition as SPICE limits a junction voltage: without that the iteration turns the
                        // switch on and off for ever. A control that takes back more than half of a long step up
                        // within one solve shows that it is such a switch. One that does not answer to the switch
                        // (a clock) needs no limit, and gets none.
                        let limited = if ld.init { vctl } else { switch_limit(model, w, vctl, *vc) };
                        if limited != vctl {
                            if *answers {
                                self.noncon = true;
                                vctl = limited;
                            } else {
                                *rise = Some((*vc, vctl));
                            }
                        } else if let Some((from, to)) = *rise && (to - vctl) / (to - from) > 0.5 {
                            *answers = true;
                        }
                    }
                    let (g, dg) = switch_conductance(model, *width, vctl, *now);
                    let was = std::mem::replace(vc, vctl);
                    // A switch that its own voltage controls (an ideal diode) carries less current the larger that
                    // voltage while it turns off: past the largest reverse current of its transition the solution
                    // jumps to the open switch, and the slope there leads Newton's iteration back. It is replaced
                    // by a chord, which has the same solutions and is never negative: the conductance of the open
                    // switch on the way there, the conductance as it is on the way back.
                    let own = if (br.ctrl[1].cp, br.ctrl[1].cn) == (br.p, br.n) { 1.0 } else if (br.ctrl[1].cp, br.ctrl[1].cn) == (br.n, br.p) { -1.0 } else { 0.0 };
                    let partials = if g + own * dg * vsw >= 0.0 {
                        [g, dg * vsw]
                    } else if g < switch_conductance(model, *width, was, *now).0 {
                        [1.0 / model.ron.max(model.roff), 0.0]
                    } else {
                        [g, 0.0]
                    };
                    self.stamp(br, g * vsw, &partials, &[vsw, vctl], ld);
                }
                Elem::Behav { br, vs, prog, work, grad, xv, res, rate } => {
                    for (k, c) in br.ctrl.iter().enumerate() {
                        xv[k] = v(c.cp) - v(c.cn);
                    }
                    let mut val = prog.eval_at(xv, ld.time, self.temp, self.hertz.unwrap_or(0.0), work, grad);
                    if let Some((factor, _)) = res {
                        val /= *factor;
                        grad.iter_mut().for_each(|g| *g /= *factor);
                    }
                    if !(val.is_finite() && grad.iter().all(|g| g.is_finite())) {
                        // The formula has no value at this iterate (a division by a voltage that is still zero at
                        // the starting point, the logarithm of one). The source stays out of this iteration and
                        // another is asked for: the next iterate has the voltages the rest of the circuit gives,
                        // and no solution is accepted where the formula has no value.
                        val = 0.0;
                        grad.iter_mut().for_each(|g| *g = 0.0);
                        self.noncon = true;
                        if self.blame.is_none() {
                            self.blame = Some(format!("the formula of the source between {} and {} has no finite value at the iterate", name_of(&self.names, br.p), name_of(&self.names, br.n)));
                        }
                    }
                    match vs.as_deref_mut() {
                        // a current or a charge from p to n
                        None => {
                            match rate {
                                Some((_, true)) if ld.trap => self.stamp(br, val, grad, xv, &self.backward(ld)),
                                _ => self.stamp(br, val, grad, xv, ld),
                            }
                            // (a charge or flux that a current controls: the tolerance is that of a current)
                            if let Some(st) = br.charge {
                                let tolerance = |cp: i32| if cp < 0 || self.is_voltage[cp as usize] { self.ckt.options.vntol } else { self.ckt.options.abstol };
                                self.size[st][1] = br.ctrl.iter().zip(grad.iter()).map(|(c, g)| tolerance(c.cp) * g.abs()).sum();
                            }
                            if let Some((unit, _)) = rate {
                                self.add(*unit, 1.0);
                            }
                        }
                        // a voltage: v(p) - v(n) = f, linearised about this iterate
                        Some((b, s, cs)) => {
                            self.carry(br.p, br.n, x[*b]);
                            // (the equation of the source is judged against the voltage it sets)
                            self.flow[*b] = val.abs().max((v(br.p) - v(br.n)).abs());
                            self.add(s[0], 1.0);
                            self.add(s[1], -1.0);
                            self.add(s[2], 1.0);
                            self.add(s[3], -1.0);
                            let mut eq = val;
                            for (k, c) in cs.iter().enumerate() {
                                self.add(c[0], -grad[k]);
                                self.add(c[1], grad[k]);
                                eq -= grad[k] * xv[k];
                            }
                            self.rhs[*b] += eq;
                        }
                    }
                }
                Elem::Tline { ports, b1, b2, s, z0, td, hist, w } => {
                    let (v1, v2) = (v(ports[0]) - v(ports[1]), v(ports[2]) - v(ports[3]));
                    *w = [v1 + *z0 * x[*b1], v2 + *z0 * x[*b2]];
                    self.carry(ports[0], ports[1], x[*b1]);
                    self.carry(ports[2], ports[3], x[*b2]);
                    // the currents into the two ports
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    // v - z0 i at a port is the wave v + z0 i that left the
                    // other port a delay earlier. `lam` is the part of it
                    // that belongs to this time point: all of it in DC, none
                    // when the delay reaches back before the last time
                    // point, a fraction when the step is longer than the delay.
                    let (lam, e1, e2) = if ld.dc || hist.is_empty() {
                        (1.0, 0.0, 0.0)
                    } else {
                        let last = hist[hist.len() - 1];
                        let t_left = ld.time - *td;
                        if t_left >= last[0] {
                            let h = ld.time - last[0];
                            let lam = if h > 0.0 { ((t_left - last[0]) / h).clamp(0.0, 1.0) } else { 0.0 };
                            (lam, (1.0 - lam) * last[2], (1.0 - lam) * last[1])
                        } else {
                            let (w1, w2) = delayed(hist, t_left);
                            (0.0, w2, w1)
                        }
                    };
                    self.add(s[4], 1.0);
                    self.add(s[5], -1.0);
                    self.add(s[6], -*z0);
                    self.add(s[7], -lam);
                    self.add(s[8], lam);
                    self.add(s[9], -lam * *z0);
                    self.add(s[10], 1.0);
                    self.add(s[11], -1.0);
                    self.add(s[12], -*z0);
                    self.add(s[13], -lam);
                    self.add(s[14], lam);
                    self.add(s[15], -lam * *z0);
                    self.rhs[*b1] += e1;
                    self.rhs[*b2] += e2;
                }
                Elem::Osdi(o) => {
                    use osdi::abi::*;
                    // (evaluated above: what is left is what touches the circuit's own arrays)
                    let st = o.state.get_mut();
                    let ret = st.ret;
                    if ret & EVAL_RET_FLAG_LIM != 0 {
                        self.noncon = true;
                    }
                    if ret & (EVAL_RET_FLAG_FATAL | EVAL_RET_FLAG_FINISH | EVAL_RET_FLAG_STOP) != 0 && self.fault.is_none() {
                        self.fault = Some(format!("{}: the model stopped the simulation{}", o.name, if ret & EVAL_RET_FLAG_FATAL != 0 { " with a fatal error" } else { "" }));
                    }
                    if ld.dc {
                        for (l, cs) in &o.charge {
                            self.q0[*cs] = st.inst.q[*l];
                            self.i0[*cs] = 0.0;
                        }
                    } else {
                        // the currents of the charges by the integration rule
                        for (l, cs) in &o.charge {
                            let q = st.inst.q[*l];
                            self.q0[*cs] = q;
                            let i = self.derivative(ld, *cs, q);
                            self.i0[*cs] = i;
                            st.inst.rhs[*l] -= i;
                        }
                    }
                    for (k, sl) in o.slots.iter().enumerate() {
                        let val = st.inst.jac[k];
                        self.add(*sl, val);
                    }
                    for (l, g) in o.glob.iter().enumerate() {
                        let val = st.inst.rhs[l];
                        self.radd(*g, val);
                    }
                    if ld.dc {
                        // The current the device puts into each of its unknowns: what its Jacobian and right-hand
                        // side say at the voltages it was evaluated at. A terminal refers its node to that
                        // current; an internal node, where the model's own branches meet and only their sum is
                        // known, to the largest current through a terminal: an imbalance there is an error of the
                        // device's currents by as much.
                        st.work.iter_mut().zip(&st.inst.rhs).for_each(|(w, r)| *w = -*r);
                        for (k, (r, c)) in st.inst.entries.iter().enumerate() {
                            st.work[*r] += st.inst.jac[k] * st.inst.x[*c];
                        }
                        let through = o.volts[..o.terminals].iter().fold(0.0f64, |m, l| m.max(st.work[*l].abs()));
                        for (k, l) in o.volts.iter().enumerate() {
                            let g = o.glob[*l];
                            if g >= 0 {
                                let i = if k < o.terminals { st.work[*l].abs() } else { through };
                                if i > self.flow[g as usize] {
                                    self.flow[g as usize] = i;
                                }
                            }
                        }
                    }
                }
                Elem::Block(b) => {
                    let c = b.load((!ld.dc).then_some(ld.time), |s, v| self.add(s, v));
                    for (row, c) in b.currents.iter().zip(c) {
                        self.rhs[*row] += c;
                    }
                }
            }
        }
        self.elems = elems;
        if astable && self.fault.is_none() {
            let names = self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).map(|d| d.name.as_str());
            let name = self.elems.iter().zip(names).find_map(|(e, name)| matches!(e, Elem::Switch { flips, .. } if *flips > SWITCH_FLIPS).then_some(name)).unwrap_or("a switch");
            self.fault = Some(format!("the switch {name} has no state in a DC solution: on, it takes its control below its lower threshold, and off, above its upper one (a transient analysis starts it in its initial state)"));
        }
        if ld.gshunt > 0.0 {
            match self.anchor.take() {
                None => {
                    for (i, xi) in x.iter().enumerate().take(self.n) {
                        if self.is_voltage[i] {
                            let s = self.diag[i];
                            self.add(s, ld.gshunt);
                            self.flow[i] = self.flow[i].max((ld.gshunt * xi).abs());
                        }
                    }
                }
                // (the conductance of a capacitor from every node to ground over one backward Euler step
                // from the anchor)
                Some(anchor) => {
                    for i in 0..self.n {
                        if self.is_voltage[i] {
                            let s = self.diag[i];
                            self.add(s, ld.gshunt);
                            self.rhs[i] += ld.gshunt * anchor[i];
                            self.flow[i] = self.flow[i].max((ld.gshunt * (x[i] - anchor[i])).abs());
                        }
                    }
                    self.anchor = Some(anchor);
                }
            }
        }
        if ld.dc {
            for k in 0..self.held.len() {
                let (i, volts) = self.held[k];
                let s = self.diag[i];
                self.add(s, HOLD);
                self.rhs[i] += HOLD * volts * ld.src_scale;
                self.flow[i] = self.flow[i].max((HOLD * (x[i] - volts * ld.src_scale)).abs());
            }
        }
    }

    /// The equation that is furthest from holding at the iterate `x` of
    /// the last load, if one is out of tolerance: its unknown, its residual
    /// and the tolerance. For a node the equation is Kirchhoff's current
    /// law, and it holds when the currents into the node sum to less than
    /// `reltol` of the largest of them plus `abstol` (the residue criterion
    /// of Spectre; SPICE tests the current of each nonlinear device the same
    /// way). For the equation of a branch that sets a voltage the reference
    /// is that voltage, with `vntol`. No sum is asked to be smaller than
    /// rounding leaves it (`ROUNDING` of the size of its terms).
    ///
    /// The residual is the matrix of the load times `x` less its right-hand
    /// side, which is the residual of the equations when every device was
    /// evaluated at `x` (no limiting: `noncon` is false). `current` is what
    /// the caller adds to the right-hand side.
    pub(crate) fn unbalanced(&mut self, x: &[f64], current: &[f64]) -> Option<(usize, f64, f64)> {
        self.residuals(x, current);
        let o = &self.ckt.options;
        let mut worst: Option<(usize, f64, f64)> = None;
        let mut most = 1.0;
        for i in 0..self.n {
            let tol = o.reltol * self.flow[i] + if self.is_voltage[i] { o.abstol } else { o.vntol } + ROUNDING * self.terms[i];
            let r = self.residual[i];
            // (a residual that is not a number holds nowhere)
            let ratio = if r.is_finite() && tol.is_finite() { r.abs() / tol } else { f64::INFINITY };
            if ratio > most {
                most = ratio;
                worst = Some((i, r, tol));
            }
        }
        worst
    }

    /// The residual of every equation of the last load at `x`, and the sum
    /// of the sizes of its terms.
    pub(crate) fn residuals(&mut self, x: &[f64], current: &[f64]) {
        for (i, r) in self.rhs.iter().enumerate() {
            let b = *r + current.get(i).copied().unwrap_or(0.0);
            self.residual[i] = -b;
            self.terms[i] = b.abs();
        }
        for (k, (r, c)) in self.solver.pattern.entries.iter().enumerate() {
            let t = self.solver.values[k] * x[*c as usize];
            self.residual[*r as usize] += t;
            self.terms[*r as usize] += t.abs();
        }
    }

    /// Iterative refinement of `x`, the solution of the equations of the
    /// last load by the last factorisation (`current` is what the caller
    /// added to the right-hand side): while an equation is left with more
    /// than the rounding of its terms, the residual is solved for a
    /// correction, as long as each correction halves what is left
    /// (LAPACK's `xGERFS`). The solution of a factorisation whose entries
    /// grow in the elimination (a long line of gain stages closed into a
    /// ring) is off by that growth times the precision of the arithmetic,
    /// which can be more than the tolerances; refined, it is right to the
    /// conditioning of the equations themselves.
    pub(crate) fn refine(&mut self, x: &mut [f64], current: &[f64]) {
        let mut last = f64::INFINITY;
        for _ in 0..REFINEMENTS {
            self.residuals(x, current);
            // (the largest residual against the size of the terms of its equation)
            let left = (0..self.n).map(|i| if self.terms[i] > 0.0 { self.residual[i].abs() / self.terms[i] } else { 0.0 }).fold(0.0f64, f64::max);
            if !(left > ROUNDING && 2.0 * left <= last) {
                return;
            }
            let mut correction = self.residual.clone();
            self.solver.solve(&mut correction);
            if correction.iter().any(|d| !d.is_finite()) {
                return;
            }
            x.iter_mut().zip(&correction).for_each(|(x, d)| *x -= d);
            last = left;
        }
    }

    /// Say so when the last Newton solve was accepted at rest above a
    /// tolerance (once per unknown). `uncertain`: [`Engine::note_rounding`]
    /// has already said that rounding leaves voltages of this solution
    /// uncertain, which is why they did not stand still.
    pub(crate) fn note_rest(&mut self, uncertain: bool) {
        let (i, r, tol) = match self.rested.take() {
            Some(Stall::Balance(off)) => off,
            Some(Stall::Change(i, ..)) if uncertain && self.is_voltage[i] => return,
            Some(Stall::Change(i, d, tol)) => {
                let start = format!("{} is uncertain", self.names[i]);
                if !self.warnings.iter().any(|w| w.starts_with(&start)) {
                    let (unit, why) = if self.is_voltage[i] {
                        ("V", "rounding alone moves it, and it does not come to rest (conductances many orders of magnitude apart at one node, as between two transistors that are off)")
                    } else {
                        ("A", "it is the difference of currents that rounding leaves uncertain by as much (the conductances of a wire or inside a compact model beside it are large)")
                    };
                    self.warnings.push(format!("{start} by about {d:.1e} {unit} where the tolerance is {tol:.1e} {unit}: {why}"));
                }
                return;
            }
            _ => return,
        };
        let start = if self.is_voltage[i] { format!("the currents into {} sum to", self.names[i].trim_start_matches("v(").trim_end_matches(')')) } else { format!("the equation of {} is left with", self.names[i]) };
        if !self.warnings.iter().any(|w| w.starts_with(&start)) {
            let unit = if self.is_voltage[i] { "A" } else { "V" };
            self.warnings.push(format!("{start} {:.1e} {unit} where the tolerance is {tol:.1e} {unit}: the iteration came to rest there, the solution moving by less than its tolerances (the current of a device has a step at this point, or the tolerance is below what the arithmetic of the models resolves)", r.abs()));
        }
    }

    /// How far rounding alone can move a node voltage of the solution `x`
    /// of the last load, when that is more than its tolerance: the unknown,
    /// the size of the error and the tolerance. Every equation is known to the
    /// rounding of its terms, a few units of the machine precision times
    /// their sizes `w = (|A| |x| + |b|)`; the solution moves by up to
    /// `|A^-1| w` (the forward error bound of LAPACK's `xGERFS`, after
    /// Skeel). Its largest component relative to the tolerances is the
    /// norm of a matrix that is only known through solutions with the
    /// factorised matrix and its transpose, and is estimated from a few of
    /// them by the method of Hager and Higham (LAPACK's `xLACON`).
    ///
    /// The matrix is the one of the last load (at `x`, or at an iterate
    /// within the tolerances of it), factorised here unless the solver
    /// still holds its factors (a linear circuit, solved once).
    pub(crate) fn rounding_reach(&mut self, x: &[f64]) -> Option<(usize, f64, f64)> {
        let n = self.n;
        if n == 0 || (!self.factored && self.solver.factor().is_err()) {
            return None;
        }
        self.residuals(x, &[]);
        let o = &self.ckt.options;
        let w = self.rounding_of_terms();
        // (one over the tolerance of each voltage; nothing is asked of a current, see `note_rounding`)
        let per: Vec<f64> = (0..n).map(|i| if self.is_voltage[i] { 1.0 / (o.reltol * x[i].abs() + o.vntol) } else { 0.0 }).collect();
        if w.iter().chain(&per).any(|v| !v.is_finite()) {
            return None;
        }
        // the 1-norm of B = W A^-T D^-1 (the infinity norm of D^-1 A^-1 W), D the tolerances
        let forward = |e: &Engine, v: &[f64]| -> Vec<f64> {
            let mut y: Vec<f64> = v.iter().zip(&per).map(|(v, d)| v * d).collect();
            e.solver.solve_transposed(&mut y);
            y.iter_mut().zip(&w).for_each(|(y, w)| *y *= w);
            y
        };
        let adjoint = |e: &Engine, v: &[f64]| -> Vec<f64> {
            let mut z: Vec<f64> = v.iter().zip(&w).map(|(v, w)| v * w).collect();
            e.solver.solve(&mut z);
            z.iter_mut().zip(&per).for_each(|(z, d)| *z *= d);
            z
        };
        let norm1 = |v: &[f64]| v.iter().map(|v| v.abs()).sum::<f64>();
        // (each round after the first measures one column: the error of one unknown over its tolerance)
        let mut v = vec![1.0 / n as f64; n];
        let (mut est, mut at, mut column) = (0.0f64, 0usize, 0usize);
        for round in 0..5 {
            let y = forward(self, &v);
            let size = norm1(&y);
            if !size.is_finite() {
                return None;
            }
            if round > 0 {
                if size <= est {
                    break;
                }
                (est, at) = (size, column);
            }
            let sign: Vec<f64> = y.iter().map(|y| if *y < 0.0 { -1.0 } else { 1.0 }).collect();
            let z = adjoint(self, &sign);
            let (j, top) = z.iter().enumerate().fold((0, 0.0f64), |m, (i, z)| if z.abs() > m.1 { (i, z.abs()) } else { m });
            if round > 0 && top <= z.iter().zip(&v).map(|(z, v)| z * v).sum::<f64>() {
                break;
            }
            column = j;
            v.iter_mut().for_each(|v| *v = 0.0);
            v[j] = 1.0;
        }
        (est > 1.0 && per[at] > 0.0).then(|| (at, est / per[at], 1.0 / per[at]))
    }

    /// What rounding can leave in each equation of the last load: half a unit
    /// of the machine precision of its terms (of the last
    /// [`Engine::residuals`]) for each of them.
    fn rounding_of_terms(&self) -> Vec<f64> {
        let mut filled = vec![1.0f64; self.n];
        for (r, _) in &self.solver.pattern.entries {
            filled[*r as usize] += 1.0;
        }
        (0..self.n).map(|i| filled[i] * 0.5 * f64::EPSILON * self.terms[i]).collect()
    }

    /// How far rounding alone can move the unknown `i` of the solution just
    /// refined: the bound of [`Engine::rounding_reach`] for one unknown,
    /// which takes one solution with the transposed matrix. In a time step,
    /// what the smallest charges that count (`least` in [`Held`]) can move it
    /// comes on top. That is much where the step is short: the current of a
    /// source beside a capacitance is known to that charge over the step, and
    /// the arithmetic of a transistor's charges need not resolve more.
    pub(crate) fn rounding_of(&self, i: usize) -> f64 {
        let mut y = vec![0.0; self.n];
        y[i] = 1.0;
        self.solver.solve_transposed(&mut y);
        let mut held = vec![Held::default(); self.n];
        self.held(true, &mut held);
        y.iter().zip(self.rounding_of_terms()).zip(&held).map(|((y, w), held)| y.abs() * (w + self.a0 * held.least)).sum()
    }

    /// Say so when rounding leaves a node voltage of the accepted solution
    /// `x` uncertain by more than its tolerance (once per node). Nothing is
    /// said of the current of a branch: beside a milliohm wire it is known
    /// to the rounding of the voltages times the conductance of the wire,
    /// picoamperes in an ordinary circuit, which says nothing about how
    /// well the equations determine the solution. Returns whether it is so.
    pub(crate) fn note_rounding(&mut self, x: &[f64]) -> bool {
        let Some((i, reach, tol)) = self.rounding_reach(x) else { return false };
        let start = format!("{} is uncertain", self.names[i]);
        if !self.warnings.iter().any(|w| w.starts_with(&start)) {
            self.warnings.push(format!("{start} by about {reach:.1e} V, more than its tolerance of {tol:.1e} V: the circuit equations determine it through numbers that cancel to the last digits of the arithmetic (conductances many orders of magnitude apart at one node, as a leak behind milliohm wires)"));
        }
        true
    }

    /// A transistor or a diode with a terminal outside the voltages of the
    /// circuit's sources by more than their whole range, in the solution
    /// `x`: what to say of it. A circuit of sources, resistors, diodes and
    /// transistors alone has every node between its sources, and a compact
    /// model evaluated far outside can satisfy its equations at voltages no
    /// device reaches. (Current sources and controlled sources can put a
    /// node there for good reasons: this is a question to ask of a solution,
    /// not a verdict.) Nothing is said of a circuit without voltage sources.
    pub(crate) fn outside(&self, x: &[f64]) -> Option<String> {
        let v = |node: Node| if node == 0 { 0.0 } else { x[node - 1] };
        let (mut lo, mut hi, mut sources) = (0.0f64, 0.0f64, false);
        for d in &self.ckt.devices {
            if let Kind::Vsource { p, n, .. } = &d.kind {
                sources = true;
                for node in [*p, *n] {
                    (lo, hi) = (lo.min(v(node)), hi.max(v(node)));
                }
            }
        }
        let span = hi - lo;
        if !sources || span.is_nan() || span <= 0.0 {
            return None;
        }
        let mut worst: Option<(&str, Node, f64)> = None;
        for d in &self.ckt.devices {
            let nodes: Vec<Node> = match &d.kind {
                Kind::Diode { a, k, .. } => vec![*a, *k],
                Kind::Bjt { c, b, e, s, .. } => vec![*c, *b, *e, *s],
                Kind::Mosfet { d, g, s, b, .. } => vec![*d, *g, *s, *b],
                Kind::Fet { d, g, s, .. } => vec![*d, *g, *s],
                Kind::CryoEkv { nodes, .. } => nodes.to_vec(),
                Kind::Osdi(dev) => dev.nodes.clone(),
                _ => continue,
            };
            for node in nodes {
                let far = (lo - v(node)).max(v(node) - hi);
                if far > span && worst.is_none_or(|(_, _, most)| far > most) {
                    worst = Some((&d.name, node, far));
                }
            }
        }
        worst.map(|(device, node, _)| format!("{} = {:.6} V at {device}, outside the voltages of the sources ({lo} to {hi} V) by more than their range", self.names[node - 1], v(node)))
    }

    /// Whether two solutions agree within the tolerances of the iteration.
    pub(crate) fn same(&self, a: &[f64], b: &[f64]) -> bool {
        let o = &self.ckt.options;
        (0..self.n).all(|i| (a[i] - b[i]).abs() <= o.reltol * a[i].abs().max(b[i].abs()) + if self.is_voltage[i] { o.vntol } else { o.abstol })
    }

    /// Add a warning of an analysis, once.
    pub(crate) fn warn(&mut self, text: String) {
        if !self.warnings.contains(&text) {
            self.warnings.push(text);
        }
    }

    /// Start a Newton solve from a solution that is not the one of the
    /// last load (a continuation step that failed and returns to the last
    /// point that converged): the memory the devices limit their steps
    /// from is brought to `x`, as SPICE restores its state vector with the
    /// solution. Hysteretic switches return to their accepted state, and
    /// the equations are loaded at `x` until no device limits any more.
    pub(crate) fn restart_at(&mut self, x: &[f64], ld: &Load) {
        self.begin_solve();
        for e in self.elems.iter_mut() {
            if let Elem::Osdi(o) = e {
                o.state.get_mut().evaluated = false;
            }
        }
        for _ in 0..SETTLE {
            self.load(x, ld);
            if !self.noncon {
                break;
            }
        }
    }

    /// A Newton solve begins: a switch with hysteresis starts from the
    /// state of the last accepted point, and a smooth one has made no step.
    pub(crate) fn begin_solve(&mut self) {
        for &i in &self.hysteretic {
            if let Elem::Switch { on, now, flips, .. } = &mut self.elems[i] {
                (*now, *flips) = (*on, 0);
            }
        }
        for &i in &self.smooth {
            if let Elem::Switch { rise, .. } = &mut self.elems[i] {
                *rise = None;
            }
        }
    }

    /// The circuit with every switch starting in the state that the last solution left it in.
    pub(crate) fn circuit_as_it_stands(&self) -> Circuit {
        let mut ckt = self.ckt.clone();
        for (e, d) in self.elems.iter().zip(ckt.devices.iter_mut().filter(|d| !matches!(d.kind, Kind::Mutual { .. }))) {
            if let (Elem::Switch { now, .. }, Kind::Switch { initially_on, .. } | Kind::CSwitch { initially_on, .. }) = (e, &mut d.kind) {
                *initially_on = *now;
            }
        }
        ckt
    }

    // Trial Newton iterates and rejected steps cannot change switch memory.
    pub(crate) fn accept_switches(&mut self,x:&[f64]) {
        self.jumps=(false,false);
        let v=|i:i32| if i<0 {0.} else {x[i as usize]};
        let due=self.at_crossing();
        let reltol=self.landing*self.ckt.options.reltol;
        for &i in &self.hysteretic {
            if let Elem::Switch {br,model,on,at,now,flips,during,..}=&mut self.elems[i] {
                let vc=v(br.ctrl[1].cp)-v(br.ctrl[1].cn);
                // (`now`: the state the solution settled in. The points of a stored orbit come without a
                // solution: the state in the step between two of them follows from the rule of the step.)
                *during=if *now==*on && *flips==0 && switch_on(model,vc,*on)!=*on && switches_early(model,*at,vc,*on) {!*on} else {*now};
                let before=*on;
                *on=switch_on(model,vc,*now);
                // The end of a step that was cut to the crossing is the crossing. The path of the control is not
                // straight and may end short of the threshold: within the relative tolerance of a voltage it is
                // there. (Steps to what is left would be shorter by orders of magnitude each time, until the
                // rounding of C/h hides the conductances that hold an island of capacitors.)
                let threshold=if *now {model.vt-model.vh} else {model.vt+model.vh};
                if due && *on==*now && (threshold-vc)*(vc-*at)>=0. && (threshold-vc).abs()<reltol*threshold.abs().max(at.abs()) && switch_on(model,vc,!*now)!=*now {
                    *on = !*now;
                }
                *at=vc;
                self.jumps.0|=*during!=before;
                self.jumps.1|=*on!=*during;
                (*now,*flips)=(*on,0);
            }
        }
    }

    /// A switch with a state changes it at an accepted time point. Where its
    /// control heads for the threshold and would reach it within the next
    /// step or two, the analysis is asked for a time point there, so that
    /// the step ends at the crossing and the switch changes on time.
    fn foresee_switching(&mut self,x:&[f64]) {
        let v=|i:i32| if i<0 {0.} else {x[i as usize]};
        let time=self.time;
        let reltol=self.ckt.options.reltol;
        for &i in &self.hysteretic {
            if let Elem::Switch {br,model,on,seen,..}=&mut self.elems[i] {
                let vc=v(br.ctrl[1].cp)-v(br.ctrl[1].cn);
                if let Some((t0,v0))=*seen && time>t0 {
                    let threshold=if *on {model.vt-model.vh} else {model.vt+model.vh};
                    // (a millionth beyond the crossing of the straight line, to land past the threshold)
                    let dt=(threshold-vc)*(time-t0)/(vc-v0)*(1.+1e-6);
                    if dt>0. && dt<=2.1*(time-t0) {
                        self.bp_req.push((time+dt.max(reltol*(time-t0)),true));
                    }
                }
                *seen=Some((time,vc));
            }
        }
        // A switch without hysteresis changes its conductance by all its decades between the two ends of its
        // transition, and the solution with it. (A control within half of the half-width of an end is there.)
        self.transition=None;
        for &i in &self.smooth {
            if let Elem::Switch {br,model,width:Some(w),seen,..}=&mut self.elems[i] {
                let vc=v(br.ctrl[1].cp)-v(br.ctrl[1].cn);
                if let Some((t0,v0))=*seen && time>t0 && vc!=v0 {
                    let way=(vc-v0).signum();
                    let ends=[(model.vt-way* *w,false),(model.vt+way* *w,true)];
                    if let Some((end,leaves))=ends.into_iter().find(|(end,_)| way*(end-vc)>0.5* *w) {
                        let at=time+(end-vc)*(time-t0)/(vc-v0);
                        if self.transition.is_none_or(|(first,_)| at<first) {
                            self.transition=Some((at,leaves));
                        }
                    }
                }
                *seen=Some((time,vc));
            }
        }
    }

    /// How far a step to `x` took the control of a switch without
    /// hysteresis beyond the end of its transition that it met first, from
    /// before it, and the part of the step after which it was there (on a
    /// straight line). Of several such switches, the first.
    pub(crate) fn overshoot(&self,x:&[f64]) -> Option<(f64,f64)> {
        let v=|i:i32| if i<0 {0.} else {x[i as usize]};
        self.smooth.iter().filter_map(|&i| {
            let Elem::Switch {br,model,width:Some(w),seen:Some((_,v0)),..}=&self.elems[i] else {return None};
            let vc=v(br.ctrl[1].cp)-v(br.ctrl[1].cn);
            let way=(vc-v0).signum();
            let end=model.vt-way*w;
            (way*(end-v0)>0.5*w && way*(vc-end)>0.5*w).then(|| (way*(vc-end),(end-v0)/(vc-v0)))
        }).min_by(|a,b| a.1.total_cmp(&b.1))
    }

    /// The state each switch with hysteresis remembers, in element order.
    pub(crate) fn switch_memory(&self) -> Vec<bool> {
        self.hysteretic.iter().map(|&i| matches!(&self.elems[i],Elem::Switch {on:true,..})).collect()
    }

    pub(crate) fn set_switch_memory(&mut self,states:&[bool]) {
        for (&i,&state) in self.hysteretic.iter().zip(states) {
            if let Elem::Switch {on,now,flips,during,..}=&mut self.elems[i] { (*on,*now,*during,*flips)=(state,state,state,0); }
        }
    }

    /// Accept the last load as a time point: its charges and currents
    /// become the history of the next step.
    pub fn accept(&mut self, x: &[f64]) {
        self.accept_switches(x);
        self.foresee_switching(x);
        std::mem::swap(&mut self.q2, &mut self.q1);
        self.q1.copy_from_slice(&self.q0);
        self.i1.copy_from_slice(&self.i0);
        self.times = [self.time, self.times[0]];
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let time = self.time;
        for e in self.elems.iter_mut() {
            match e {
                Elem::Mos { at, gate, .. } => {
                    let [g, d, b, s] = at.map(v);
                    for (gate, n) in gate.iter_mut().zip([s, d, b]) {
                        *gate = Gate { half1: gate.half0, v1: g - n, ..*gate };
                    }
                }
                Elem::Fet { meyer, gate, .. } => {
                    for (gate, m) in gate.iter_mut().zip(meyer) {
                        *gate = Gate { half1: gate.half0, v1: v(m.br.p) - v(m.br.n), ..*gate };
                    }
                }
                Elem::Tline { hist, w, td, .. } => {
                    // a new analysis starts a new history
                    if hist.last().is_some_and(|l| time <= l[0]) {
                        hist.clear();
                    }
                    hist.push([time, w[0], w[1]]);
                    // A corner in a wave that left a port arrives at the
                    // other port a delay later: ask for a time point
                    // there, so that the edge is not smeared over a step.
                    if hist.len() > 1 {
                        for k in [1, 2] {
                            let p = last_four(hist.len(), |j| (hist[j][0], hist[j][k]));
                            if corner(p, || self.least * hist.iter().fold(0.0, |m: f64, w| m.max(w[1].abs()).max(w[2].abs()))) {
                                self.bp_req.push((p[2].0 + *td, false));
                            }
                        }
                    }
                    // drop what no later step can ask for (one point older than a delay is kept)
                    let old = hist.partition_point(|p| p[0] < time - *td);
                    if old > 256 {
                        hist.drain(0..old - 1);
                    }
                }
                Elem::Block(b) => b.accept(time, x, self.coarse, self.least, |t| self.bp_req.push((t, false))),
                _ => {}
            }
        }
    }

    /// Start a transient from the DC solution `x`: charges from the
    /// operating point, no current in the capacitors, no voltage across the
    /// inductors.
    pub fn start_transient(&mut self, x: &[f64], gmin: f64) {
        let ld = Load { tran_op: true, ..Load::dc(gmin) };
        // a load without limiting side effects: the solution is converged
        self.load(x, &ld);
        self.bp_req.clear();
        self.crossings.clear();
        self.accept(x);
        self.i1.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Start a transient from initial conditions (`uic`), as SPICE does,
    /// without an operating point: the capacitances of the circuit are
    /// charged to the voltages of `.ic`, zero at the other nodes, a capacitor
    /// with a voltage of its own (`ic=`) to that one, and an inductor carries
    /// its `ic=` or nothing. Returns the solution of the circuit at time
    /// zero with these charges: the sources have their values, and
    /// capacitances in parallel have shared their charges, as they do in the
    /// first step of SPICE. It is found with a time step that is too short
    /// for a current to change a charge, `instant`. (Where that has no
    /// solution, the voltages themselves are returned.)
    pub fn start_uic(&mut self, instant: f64) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for (node, val) in &self.ckt.ics {
            if *node > 0 {
                x[*node - 1] = *val;
            }
        }
        for e in self.elems.iter() {
            if let Elem::Ind { br, ic: Some(i), .. } = e {
                x[*br] = *i;
            }
        }
        self.charge_to(&x, instant);
        let mut solution = x.clone();
        if self.newton(&mut solution, Load::euler(instant, 0.0, self.ckt.options.gmin), ITERATIONS).is_err() {
            self.charge_to(&x, 0.0);
            self.i1.iter_mut().for_each(|v| *v = 0.0);
            // (the sources come on within the first step, however short it is)
            self.jumps.0 = true;
            return x;
        }
        self.accept(&solution);
        self.currents_at(&mut solution, instant);
        solution
    }

    /// The charges of the voltages `x` as the point before a transient.
    fn charge_to(&mut self, x: &[f64], before: f64) {
        let ld = Load { init: true, uic: true, time: -before, ..Load::dc(self.ckt.options.gmin) };
        let states: Vec<bool> = self.hysteretic.iter().map(|&i| matches!(self.elems[i], Elem::Switch { on: true, .. })).collect();
        self.load(x, &ld);
        for _ in 0..SETTLE {
            self.load(x, &Load { init: false, ..ld });
            if !self.noncon {
                break;
            }
        }
        self.bp_req.clear();
        self.crossings.clear();
        self.accept(x);
        // these voltages are no solution (a source has not given its own yet): a switch keeps the state it
        // comes with, and in the first step it follows its control
        for (&i, state) in self.hysteretic.iter().zip(states) {
            if let Elem::Switch { on, at, now, seen, .. } = &mut self.elems[i] {
                (*on, *now, *at, *seen) = (state, state, f64::NAN, None);
            }
        }
    }

    /// Give the charges of the last accepted point the currents that flow
    /// into them there, from a time step too short to change anything:
    /// where a transient does not start from a steady state these are not
    /// zero. Brings `x` to the solution with them. Returns whether it has one.
    pub(crate) fn currents_at(&mut self, x: &mut Vec<f64>, instant: f64) -> bool {
        // (twice the step, so that it differs from the one before)
        let found = self.newton(x, Load::euler(2.0 * instant, 0.0, self.ckt.options.gmin), ITERATIONS).is_ok();
        self.i1.copy_from_slice(&self.i0);
        if !found {
            self.i1.iter_mut().for_each(|v| *v = 0.0);
        }
        found
    }

    /// Change the value of an independent source (DC sweeps, source stepping).
    pub fn set_source(&mut self, name: &str, value: f64) -> Result<()> {
        let di = self.ckt.find_device(name).ok_or_else(|| anyhow::anyhow!("no source named {name:?}"))?;
        let mut hit = false;
        if let Kind::Vsource { src, .. } | Kind::Isource { src, .. } = &mut self.ckt.devices[di].kind {
            src.dc = value;
            src.wave = None;
            hit = true;
        }
        if !hit {
            bail!("{name} is not an independent source");
        }
        // the prepared elements are in device order without the couplings
        let pos = self.ckt.devices[..di].iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).count();
        if let Elem::Vsrc { src, .. } | Elem::Isrc { src, .. } = &mut self.elems[pos] {
            src.dc = value;
            src.wave = None;
        }
        Ok(())
    }

    /// The independent source `name` as it stands, to put back with
    /// [`Engine::put_source`] after an analysis that changes its value.
    pub fn source(&self, name: &str) -> Result<Source> {
        let di = self.ckt.find_device(name).ok_or_else(|| anyhow::anyhow!("no source named {name:?}"))?;
        match &self.ckt.devices[di].kind {
            Kind::Vsource { src, .. } | Kind::Isource { src, .. } => Ok(src.clone()),
            _ => bail!("{name} is not an independent source"),
        }
    }

    /// Give the independent source `name` the value and waveform `to`.
    pub fn put_source(&mut self, name: &str, to: &Source) -> Result<()> {
        let di = self.ckt.find_device(name).ok_or_else(|| anyhow::anyhow!("no source named {name:?}"))?;
        match &mut self.ckt.devices[di].kind {
            Kind::Vsource { src, .. } | Kind::Isource { src, .. } => *src = to.clone(),
            _ => bail!("{name} is not an independent source"),
        }
        let pos = self.ckt.devices[..di].iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).count();
        if let Elem::Vsrc { src, .. } | Elem::Isrc { src, .. } = &mut self.elems[pos] {
            *src = to.clone();
        }
        Ok(())
    }

    /// Give the resistor `name` the resistance `r` that its line would say.
    pub fn set_resistance(&mut self, name: &str, r: f64) -> Result<()> {
        let di = self.ckt.find_device(name).ok_or_else(|| anyhow::anyhow!("no resistor named {name:?}"))?;
        if !(r != 0.0 && r.is_finite()) {
            bail!("{name}: a resistor of {r} ohm");
        }
        let r = r * self.ckt.devices[di].passive.as_ref().and_then(|own| own.share).unwrap_or(1.0);
        let Kind::Resistor { r: now, .. } = &mut self.ckt.devices[di].kind else { bail!("{name} is not a resistor with a value") };
        let change = *now / r;
        *now = r;
        let pos = self.ckt.devices[..di].iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).count();
        if let Elem::Res { g, gac, .. } = &mut self.elems[pos] {
            // (the resistance of the small-signal analyses is another one when the line gives it)
            if self.ckt.devices[di].passive.as_ref().is_none_or(|own| own.ac.is_none()) {
                *gac *= change;
            }
            *g *= change;
        }
        Ok(())
    }

    /// The resistance of the resistor `name` in the circuit with the
    /// conductances it has at its temperature, to put back with
    /// [`Engine::put_resistance`] after a sweep.
    pub(crate) fn resistance(&self, name: &str) -> Option<[f64; 3]> {
        let di = self.ckt.find_device(name)?;
        let Kind::Resistor { r, .. } = self.ckt.devices[di].kind else { return None };
        let pos = self.ckt.devices[..di].iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).count();
        let Elem::Res { g, gac, .. } = self.elems[pos] else { return None };
        Some([r, g, gac])
    }

    pub(crate) fn put_resistance(&mut self, name: &str, to: [f64; 3]) {
        let Some(di) = self.ckt.find_device(name) else { return };
        let pos = self.ckt.devices[..di].iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).count();
        if let (Kind::Resistor { r, .. }, Elem::Res { g, gac, .. }) = (&mut self.ckt.devices[di].kind, &mut self.elems[pos]) {
            (*r, *g, *gac) = (to[0], to[1], to[2]);
        }
    }

    /// The same circuit at another temperature, its switches as `last` left them.
    pub(crate) fn at_temperature(&self, temp: f64, last: &Engine) -> Result<Engine> {
        if temp.is_nan() || temp <= -273.15 {
            bail!("the temperature {temp} C is not above absolute zero (-273.15 C)");
        }
        let mut ckt = match &self.reread {
            Some(read) if self.ckt.uses_temper => read(temp)?,
            None if self.ckt.uses_temper => bail!("values of this circuit are expressions of its temperature: for a sweep of the temperature the netlist is needed (run::simulate, or Engine::reread)"),
            _ => self.ckt.clone(),
        };
        ckt.options.temp = temp;
        for (d, before) in ckt.devices.iter_mut().zip(&last.circuit_as_it_stands().devices) {
            if let (Kind::Switch { initially_on: on, .. } | Kind::CSwitch { initially_on: on, .. }, Kind::Switch { initially_on: held, .. } | Kind::CSwitch { initially_on: held, .. }) = (&mut d.kind, &before.kind) {
                *on = *held;
            }
        }
        let e = Engine::new(ckt)?;
        if e.names != self.names {
            bail!("at {temp} C the circuit has other nodes or elements than at {} C", self.temp);
        }
        Ok(e)
    }

    /// Whether the last point is one that a switch asked for, to meet its threshold there.
    pub(crate) fn at_crossing(&self) -> bool {
        self.crossings.iter().any(|t| (t - self.time).abs() <= 1e-12 * self.time)
    }

    /// Take the end of the last load for the crossing of a switch.
    pub(crate) fn expect_crossing(&mut self) { self.crossings.push(self.time); }

    /// Of the switches with a state whose control heads for the threshold
    /// in the last step, the one that ends the step nearest to it: the two
    /// unknowns of the control, what it has left to go, and how little of
    /// that counts as the crossing.
    pub(crate) fn nearest_crossing(&self, x: &[f64]) -> Option<(i32, i32, f64, f64)> {
        let reltol = self.landing * self.ckt.options.reltol;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        self.hysteretic.iter().filter_map(|&i| {
            let Elem::Switch { br, model, on, now, at, .. } = &self.elems[i] else { return None };
            let c = &br.ctrl[1];
            let (vc, threshold) = (v(c.cp) - v(c.cn), if *on { model.vt - model.vh } else { model.vt + model.vh });
            (now == on && (threshold - at) * (vc - at) > 0.0).then(|| ((c.cp, c.cn, threshold - vc, reltol * threshold.abs().max(at.abs())), ((threshold - vc) / (vc - at)).abs()))
        }).min_by(|a, b| a.1.total_cmp(&b.1)).map(|c| c.0)
    }

    /// The time points elements asked for since the last call.
    pub fn take_breakpoints(&mut self) -> Vec<f64> { self.take_requests().into_iter().map(|r| r.0).collect() }

    /// The time points elements asked for since the last call, each with
    /// whether it is the crossing of a switch.
    pub(crate) fn take_requests(&mut self) -> Vec<(f64, bool)> {
        self.crossings.retain(|t| *t > self.time);
        self.crossings.extend(self.bp_req.iter().filter(|b| b.1).map(|b| b.0));
        std::mem::take(&mut self.bp_req)
    }

    /// At an imposed voltage a junction limiter may take several loads to
    /// reach the sample. The level-1 FET limits Vgs and Vds independently.
    pub(crate) fn load_at_bias(&mut self,x:&[f64],ld:&Load) -> Result<()> {
        let v=|i:i32| if i<0 {0.} else {x[i as usize]};
        for _ in 0..self.ckt.options.itl1 {
            self.load(x,ld);
            if let Some(message)=self.fault.take() { anyhow::bail!("{message}"); }
            if !self.noncon && self.elems.iter().all(|e| match e {
                Elem::Mos {op,at,vgs,vds,vbs,..} => {
                    let [g,d,b,s]=at.map(v);
                    [(*vgs,g),(*vds,d),(*vbs,b)].iter()
                        .all(|(actual,node)| (actual-op.polarity*(node-s)).abs()<=1e-13*(1.+actual.abs()))
                }
                _ => true,
            }) { return Ok(()); }
        }
        anyhow::bail!("device limiting did not settle at the prescribed circuit bias")
    }

    /// Check a time-dependent residual and its state derivatives one period apart.
    pub(crate) fn check_formula_period(&self, period: f64) -> Result<()> {
        for e in &self.elems {
            if let Elem::Behav { prog,xv,grad,res,.. } = e && prog.uses_time() {
                let mut work = vec![];
                let mut other = vec![0.;xv.len()];
                let next = prog.eval(xv,self.time+period,self.temp,&mut work,&mut other);
                if let Some((factor,_)) = res { other.iter_mut().for_each(|g| *g /= *factor); }
                let now = prog.eval(xv,self.time,self.temp,&mut work,&mut vec![0.;xv.len()]);
                let agrees = |a:f64,b:f64| (a-b).abs()<=1e-10*(1.0+a.abs().max(b.abs()));
                if !agrees(now,next) || grad.iter().zip(&other).any(|(&a,&b)| !agrees(a,b)) {
                    anyhow::bail!("behavioural formula {} does not repeat over the specified period",prog.source);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn check_periodic_devices(&self, analysis: &str) -> Result<()> {
        let charge_history=matches!(analysis,"PSS"|"transient noise moment");
        for (element, device) in self.elems.iter().zip(self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. }))) {
            let why = match element {
                Elem::Switch {width:None,..} if analysis=="HB" => "its switching thresholds depend on the previous state",
                Elem::Tline { .. } if charge_history => "the propagating wave has a delay history outside the lumped state",
                Elem::Block(_) if charge_history => "the waves inside the block are a history outside the lumped state",
                Elem::Mos { op, .. } if op.cox != 0.0 && !op.conserved_charge => "Meyer gate charge is path dependent and has no terminal charge Jacobian",
                Elem::Fet { meyer, .. } if !meyer.is_empty() => "the gate charge of the MESFET is path dependent and has no terminal charge Jacobian",
                _ => continue,
            };
            anyhow::bail!("{analysis} does not support {}: {why}", device.name);
        }
        Ok(())
    }

    /// Which of the switches with a state change it along a periodic orbit.
    pub(crate) fn switching_along(&self, orbit: &[Vec<f64>]) -> Vec<bool> {
        self.hysteretic.iter().map(|&i| {
            let Elem::Switch { br, model, .. } = &self.elems[i] else { return false };
            let c = &br.ctrl[1];
            let v = |x: &[f64], i: i32| if i < 0 { 0.0 } else { x[i as usize] };
            // A periodic control that reaches both thresholds changes the switch twice. (The point on
            // a crossing meets the threshold within a small part of `reltol`, from either side.)
            let near = (self.ckt.options.reltol * model.vt.abs().max(model.vh)).min(0.1 * model.vh);
            let from_middle = || orbit.iter().map(|x| v(x, c.cp) - v(x, c.cn) - model.vt);
            from_middle().any(|d| d >= model.vh - near) && from_middle().any(|d| d <= near - model.vh)
        }).collect()
    }

    /// Refuse a linearisation about a waveform where a switch with a state
    /// changes it at an instant that the signal or the noise moves: the
    /// linearisation holds the instants fixed, and what their motion does to
    /// the output, all of the gain of a pulse-width modulator, would be
    /// missing from the result without a word. Where voltage sources set the
    /// control (a clock), nothing moves the instants. `changes` tells which
    /// of the switches with a state change it, `signal` the source that
    /// carries the signal.
    pub(crate) fn check_switching_instants(&self, analysis: &str, changes: &[bool], signal: Option<&str>) -> Result<()> {
        if !changes.contains(&true) { return Ok(()); }
        // the nodes whose voltages independent sources set, directly or through controlled ones
        let mut set = vec![false; self.ckt.nodes.len()];
        set[0] = true;
        loop {
            let mut more = false;
            for d in &self.ckt.devices {
                let (p, n, follows) = match &d.kind {
                    Kind::Vsource { p, n, .. } => (*p, *n, signal.is_none_or(|s| !d.name.eq_ignore_ascii_case(s))),
                    Kind::Vcvs { p, n, cp, cn, .. } => (*p, *n, set[*cp] && set[*cn]),
                    Kind::Behav { p, n, mode: crate::circuit::BMode::Voltage, prog } => (*p, *n, prog.vars.iter().all(|v| matches!(v, crate::behav::BVar::V(a, b) if set[*a] && set[*b]))),
                    _ => continue,
                };
                if follows && set[p] != set[n] { (set[p], set[n], more) = (true, true, true); }
            }
            if !more { break; }
        }
        let devices: Vec<_> = self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).collect();
        for (&i, _) in self.hysteretic.iter().zip(changes).filter(|c| *c.1) {
            if matches!(&devices[i].kind, Kind::Switch { cp, cn, .. } if set[*cp] && set[*cn]) { continue; }
            anyhow::bail!("{analysis} does not support {}: with hysteresis (vh > 0) it switches at instants that move with the signal, which the linearisation leaves out; without (vh = 0) it changes along a smooth step, and its instants are included", devices[i].name);
        }
        Ok(())
    }

    /// Keep delay lines and measured multiports in the frequency domain
    /// throughout HB. Their exact AC stamps include phase delay and, outside
    /// a measured band, the same fitted model as ordinary AC analysis.
    pub(crate) fn with_harmonic_networks<T>(&mut self,omega:&[f64],
        solve:impl FnOnce(&mut Self,Vec<Vec<(usize,Complex64)>>)->Result<T>) -> Result<T> {
        let distributed:Vec<_>=self.elems.iter().map(|e|matches!(e,Elem::Tline {..}|Elem::Block(_))).collect();
        if !distributed.contains(&true) { return solve(self,vec![]); }
        let mut local=vec![]; let mut network=vec![];
        for (e,&frequency) in std::mem::take(&mut self.elems).into_iter().zip(&distributed) {
            if frequency {network.push(e);} else {local.push(e);}
        }
        self.elems=network;
        let mut ac=self.complex_solver_for_batch();
        let zero=vec![0.;self.n];
        let blocks=omega.iter().map(|&w| {
            self.load_ac(&zero,w.abs(),&mut ac);
            ac.values.iter().take(ac.pattern.len()).enumerate().filter(|(_,a)|a.norm_sqr()>0.)
                .map(|(slot,&a)|(slot,if w<0. {a.conj()} else {a})).collect()
        }).collect();
        let mut network=std::mem::replace(&mut self.elems,local).into_iter();
        let result=solve(self,blocks);
        let mut local=std::mem::take(&mut self.elems).into_iter();
        self.elems=distributed.into_iter().map(|frequency| if frequency {network.next()} else {local.next()}.unwrap()).collect();
        result
    }

    /// Terminal charges in the same MNA rows as the static residual.
    /// The inductor equation is a voltage drop minus a flux derivative.
    pub(crate) fn terminal_charge(&self) -> Vec<f64> {
        let mut q = vec![0.;self.n];
        let mut add = |p:i32,n:i32,st:usize| {
            if p>=0 { q[p as usize] += self.q0[st]; }
            if n>=0 { q[n as usize] -= self.q0[st]; }
        };
        for e in &self.elems {
            let mut branch = |b:&Branch| { if let Some(st)=b.charge { add(b.p,b.n,st); } };
            match e {
                Elem::Cap { a,b,st,.. } => add(*a,*b,*st),
                Elem::Ind { br,st,.. } => add(-1,*br as i32,*st),
                Elem::Diode { chg,.. } => branch(chg),
                Elem::Bjt { br,cs,cx,.. } => br.iter().chain(cs.as_deref()).chain(cx.as_deref()).for_each(branch),
                Elem::Cryo(m) => m.charges.iter().for_each(branch),
                Elem::Mos { wires,.. } => wires.br.iter().chain(wires.meyer.iter().map(|m| &m.br)).for_each(branch),
                Elem::Fet { br,meyer,.. } => br.iter().chain(meyer.iter().map(|m| &m.br)).for_each(branch),
                Elem::Behav { br,.. } => branch(br),
                Elem::Osdi(o) => { for &(l,st) in &o.charge { add(o.glob[l],-1,st); } }
                _ => {}
            }
        }
        q
    }

    /// Whether an element reads its past between stored time points.
    pub(crate) fn has_delays(&self) -> bool {
        self.elems.iter().any(|e| match e {
            Elem::Tline { .. } => true,
            Elem::Block(b) => b.has_delay(),
            _ => false,
        })
    }

    /// Whether there is a line, whose waves the transient noise does not carry.
    pub(crate) fn has_lines(&self) -> bool {
        self.elems.iter().any(|e| match e {
            Elem::Tline { .. } => true,
            Elem::Block(b) => matches!(b.law, Law::Line { .. }),
            _ => false,
        })
    }

    /// Whether the small-signal equations of an element are not of the form `G + j w C`.
    pub(crate) fn is_distributed(&self) -> bool {
        self.elems.iter().any(|e| match e {
            Elem::Tline { .. } | Elem::Block(_) => true,
            Elem::Bjt { op, .. } => op.delay != 0.0,
            _ => false,
        })
    }

    /// The noise of the blocks that have a noise of their own, at the
    /// frequency `f`: the block and what its noise is, the rows of its
    /// equations and the correlation of what the noise adds to them.
    pub(crate) fn block_noise(&self, f: f64) -> Vec<([&str; 2], &[usize], Vec<Complex64>)> {
        let names = self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).map(|d| d.name.as_str());
        self.elems.iter().zip(names).filter_map(|(e, name)| match e {
            Elem::Block(b) => b.law.noise(f).map(|(kind, w)| ([name, kind], &b.currents[..], w)),
            _ => None,
        }).collect()
    }

    /// Tell the independent sources which transient analysis runs: its print
    /// step and its end are the SPICE defaults of the waveform parameters
    /// that a netlist leaves out. `None`: no transient analysis runs.
    pub(crate) fn source_defaults(&mut self, tran: Option<(f64, f64)>) {
        for e in &mut self.elems {
            if let Elem::Vsrc { src, .. } | Elem::Isrc { src, .. } = e {
                src.tran = tran;
            }
        }
    }

    /// Times at which a source has a corner, sorted, up to `tstop`.
    pub fn breakpoints(&self, tstop: f64) -> Vec<f64> {
        let mut b = vec![];
        for e in &self.elems {
            if let Elem::Vsrc { src, .. } | Elem::Isrc { src, .. } = e {
                b.extend(src.breakpoints(tstop));
            }
        }
        b.retain(|t| *t > 0.0 && *t < tstop);
        b.sort_by(|a, b| a.partial_cmp(b).unwrap());
        b.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * tstop);
        b
    }

    /// The small-signal system at the operating point `x` and angular
    /// frequency `omega`: fills `solver` (same pattern) and returns the
    /// right-hand side of the AC sources.
    pub fn load_ac(&mut self, x: &[f64], omega: f64, solver: &mut Solver<Complex64>) -> Vec<Complex64> {
        self.load_linear(x, omega, true, solver)
    }

    /// The small-signal system `G + j w C` of the equations in time: as [`Engine::load_ac`], without the excess
    /// phase of the bipolar transistors, which the analyses in time do not have.
    pub(crate) fn load_in_time(&mut self, x: &[f64], omega: f64, solver: &mut Solver<Complex64>) -> Vec<Complex64> {
        self.load_linear(x, omega, false, solver)
    }

    /// `excess`: with the excess phase of the bipolar transistors.
    fn load_linear(&mut self, x: &[f64], omega: f64, excess: bool, solver: &mut Solver<Complex64>) -> Vec<Complex64> {
        solver.clear();
        let mut rhs = vec![Complex64::new(0.0, 0.0); self.n];
        let gmin = self.ckt.options.gmin;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let j = Complex64::new(0.0, omega);
        let add = |solver: &mut Solver<Complex64>, s: usize, val: Complex64| {
            if s != NONE {
                solver.values[s] += val;
            }
        };
        let quadc = |solver: &mut Solver<Complex64>, s: &[usize; 4], g: Complex64| {
            add(solver, s[0], g);
            add(solver, s[1], -g);
            add(solver, s[2], -g);
            add(solver, s[3], g);
        };
        let one = Complex64::new(1.0, 0.0);
        let branch = |solver: &mut Solver<Complex64>, b: &Branch, der: &[f64]| {
            let f = if b.charge.is_some() { j } else { one };
            for (k, c) in b.ctrl.iter().enumerate() {
                quadc(solver, &c.s, f * der[k]);
            }
        };
        for e in &self.elems {
            match e {
                Elem::Res { s, gac, .. } => quadc(solver, s, one * *gac),
                Elem::Cap { s, c, .. } => quadc(solver, s, j * *c),
                Elem::Ind { s, sbb, l, coupled, .. } => {
                    add(solver, s[0], one);
                    add(solver, s[1], -one);
                    add(solver, s[2], one);
                    add(solver, s[3], -one);
                    add(solver, *sbb, -j * *l);
                    for (_, m, sl) in coupled {
                        add(solver, *sl, -j * *m);
                    }
                }
                Elem::Vsrc { br, s, src, .. } => {
                    add(solver, s[0], one);
                    add(solver, s[1], -one);
                    add(solver, s[2], one);
                    add(solver, s[3], -one);
                    rhs[*br] += Complex64::from_polar(src.ac_mag, src.ac_phase.to_radians());
                }
                Elem::Isrc { p, n, src } => {
                    let val = Complex64::from_polar(src.ac_mag, src.ac_phase.to_radians());
                    if *p >= 0 {
                        rhs[*p as usize] -= val;
                    }
                    if *n >= 0 {
                        rhs[*n as usize] += val;
                    }
                }
                Elem::Vcvs { s, gain, .. } => {
                    add(solver, s[0], one);
                    add(solver, s[1], -one);
                    add(solver, s[2], one);
                    add(solver, s[3], -one);
                    add(solver, s[4], -one * *gain);
                    add(solver, s[5], one * *gain);
                }
                Elem::Vccs { s, gm } => quadc(solver, s, one * *gm),
                Elem::Cccs { s, gain } => {
                    add(solver, s[0], one * *gain);
                    add(solver, s[1], -one * *gain);
                }
                Elem::Ccvs { s, r, .. } => {
                    add(solver, s[0], one);
                    add(solver, s[1], -one);
                    add(solver, s[2], one);
                    add(solver, s[3], -one);
                    add(solver, s[4], -one * *r);
                }
                Elem::Diode { op, cur, chg, rs, photo, .. } => {
                    if let Some(s) = rs {
                        quadc(solver, s, one * op.gs);
                    }
                    let vd = v(cur.p) - v(cur.n);
                    let (i, g) = op.current(vd, gmin);
                    branch(solver, cur, &[g]);
                    if let Some(light)=photo {
                        branch(solver,&light.branch,&light.at(vd,v(light.branch.ctrl[1].cp)).1);
                    }
                    let (_, c) = op.charge(vd, i - gmin * vd, g - gmin);
                    branch(solver, chg, &[c]);
                }
                Elem::Bjt { op, br, res, cs, sub, cx, rb, .. } => {
                    for (s, g) in res {
                        quadc(solver, s, one * *g);
                    }
                    let pol = op.polarity;
                    let (bi, ei, ci) = (br[1].p, br[1].n, br[2].n);
                    let ev = op.eval(pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)), gmin);
                    // the transport current follows the emitter junction with the excess phase, as in SPICE
                    let late = if excess && op.delay != 0.0 { Complex64::from_polar(1.0, -omega * op.delay) } else { one };
                    quadc(solver, &br[0].ctrl[0].s, late * ev.dit_dvbe);
                    quadc(solver, &br[0].ctrl[1].s, one * ev.dit_dvbc);
                    branch(solver, &br[1], &[ev.gpi]);
                    branch(solver, &br[2], &[ev.gmu]);
                    branch(solver, &br[3], &[ev.cbe_dvbe, ev.cbe_dvbc]);
                    branch(solver, &br[4], &[ev.cbc]);
                    if let Some(b) = cs {
                        let (_, c) = depletion(op.substrate_sign() * (v(b.p) - v(b.n)), op.cjs, op.m.vjs, op.m.mjs, 0.0);
                        branch(solver, b, &[c]);
                    }
                    if let Some((b, _)) = sub.as_deref() {
                        branch(solver, b, &[op.substrate(op.substrate_sign() * (v(b.p) - v(b.n)), gmin).1]);
                    }
                    if let Some(b) = rb {
                        let d = pol * (v(b.p) - v(b.n));
                        branch(solver, b, &[ev.gb, d * ev.dgb_dvbe, d * ev.dgb_dvbc]);
                    }
                    if let Some(b) = cx {
                        let (_, c) = depletion(pol * (v(b.p) - v(b.n)), op.cjx, op.m.vjc, op.m.mjc, op.m.fc);
                        branch(solver, b, &[c]);
                    }
                }
                Elem::Fet { op, br, meyer, res, .. } => {
                    for (s, g) in res {
                        quadc(solver, s, one * *g);
                    }
                    let pol = op.polarity;
                    let (g, sp, dp) = (br[1].p, br[1].n, br[2].n);
                    let ev = op.eval(pol * (v(g) - v(sp)), pol * (v(g) - v(dp)), gmin);
                    branch(solver, &br[0], &[ev.gm + ev.gds, -ev.gds]);
                    branch(solver, &br[1], &[ev.ggs]);
                    branch(solver, &br[2], &[ev.ggd]);
                    if let [.., qs, qd] = &br[3..] {
                        branch(solver, qs, &[ev.cgs]);
                        branch(solver, qd, &[ev.cgd]);
                    }
                    for (m, c) in meyer.iter().zip([ev.cgs, ev.cgd]) {
                        quadc(solver, &m.s, j * c);
                    }
                }
                Elem::Cryo(m) => {
                    let op=m.at(x);
                    branch(solver,&m.current,&op.did_dv);
                    for (k,b) in m.charges.iter().enumerate() { branch(solver,b,&op.dq_dv[k]); }
                }
                Elem::Mos { op, at, wires, .. } => {
                    let Wires { br, meyer, res } = &**wires;
                    for (s, g) in res {
                        quadc(solver, s, one * *g);
                    }
                    let pol = op.polarity;
                    let [g, d, b, s] = *at;
                    let (vg, vd, vb) = (pol * (v(g) - v(s)), pol * (v(d) - v(s)), pol * (v(b) - v(s)));
                    let ev = op.eval(vg, vd, vb);
                    branch(solver, &br[0], &[ev.gm, ev.gds, ev.gmbs]);
                    let vbd = vb - vd;
                    branch(solver, &br[1], &[op.bulk_diode(vbd, op.isd, gmin).1]);
                    branch(solver, &br[2], &[op.bulk_diode(vb, op.iss, gmin).1]);
                    branch(solver, &br[3], &[op.bulk_charge(vbd, op.cbd, op.cbdsw).1]);
                    branch(solver, &br[4], &[op.bulk_charge(vb, op.cbs, op.cbssw).1]);
                    if op.conserved_charge {
                        for (br,q) in br[5..].iter().zip(op.terminal_charges(vg,vd,vb)) { branch(solver,br,&q.d); }
                        continue;
                    }
                    for (m, half) in meyer.iter().zip(op.gate_capacitances(vg, vd, &ev)) {
                        quadc(solver, &m.s, j * (2.0 * half.v + m.overlap));
                    }
                }
                Elem::Switch { br, model, on, width, .. } => {
                    let vsw = v(br.p) - v(br.n);
                    let (g, dg) = switch_conductance(model, *width, v(br.ctrl[1].cp) - v(br.ctrl[1].cn), *on);
                    branch(solver, br, &[g, dg * vsw]);
                }
                Elem::Behav { br, vs, grad, rate, .. } => match vs.as_deref() {
                    None => {
                        branch(solver, br, grad);
                        if let Some((unit, _)) = rate {
                            add(solver, *unit, one);
                        }
                    }
                    Some((_, s, cs)) => {
                        add(solver, s[0], one);
                        add(solver, s[1], -one);
                        add(solver, s[2], one);
                        add(solver, s[3], -one);
                        for (k, c) in cs.iter().enumerate() {
                            add(solver, c[0], -one * grad[k]);
                            add(solver, c[1], one * grad[k]);
                        }
                    }
                },
                Elem::Tline { s, z0, td, .. } => {
                    // v - z0 i at a port = exp(-j omega td) (v + z0 i) of the other port
                    let ph = Complex64::from_polar(1.0, -omega * *td);
                    add(solver, s[0], one);
                    add(solver, s[1], -one);
                    add(solver, s[2], one);
                    add(solver, s[3], -one);
                    for r in [4usize, 10] {
                        add(solver, s[r], one);
                        add(solver, s[r + 1], -one);
                        add(solver, s[r + 2], -one * *z0);
                        add(solver, s[r + 3], -ph);
                        add(solver, s[r + 4], ph);
                        add(solver, s[r + 5], -ph * *z0);
                    }
                }
                Elem::Osdi(o) => {
                    let mut st = o.state.borrow_mut();
                    o.small_signal(&mut st, x, gmin, false);
                    for (k, sl) in o.slots.iter().enumerate() {
                        add(solver, *sl, Complex64::new(st.inst.jac[k], omega * st.inst.jac_react[k]));
                    }
                }
                Elem::Block(b) => b.load_ac(omega, |s, v| add(solver, s, v)),
            }
        }
        rhs
    }

    pub(crate) fn save_noise_probe_bias(&mut self,x:&[f64]) {
        for e in &mut self.elems {
            if let Elem::Osdi(o)=e {
                for p in &mut o.state.get_mut().probes {
                    p.bias=x[o.glob[p.local] as usize];
                }
            }
        }
    }

    /// The noise sources of the circuit at the operating point `x`.
    pub fn noise_sources(&self, x: &[f64]) -> Vec<NoiseSource> {
        let kt4 = 4.0 * BOLTZMANN * (self.temp + 273.15);
        let gmin = self.ckt.options.gmin;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let mut out = vec![];
        let names: Vec<&str> = self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).map(|d| d.name.as_str()).collect();
        let thermal = |out: &mut Vec<NoiseSource>, name: &str, kind: &'static str, p: i32, n: i32, g: f64| out.push(NoiseSource { device: name.into(), kind: kind.into(), p, n, white: kt4 * g, flicker: 0.0, exponent:1., model: None });
        for (ei, (e, name)) in self.elems.iter().zip(names).enumerate() {
            match e {
                Elem::Osdi(o) => {
                    // the model evaluates its sources at the operating point; their densities are asked per frequency
                    let mut st = o.state.borrow_mut();
                    o.small_signal(&mut st, x, gmin, true);
                    // A compiled model may give several distinct injections the
                    // same label. Keep each observable in the named result.
                    let mut labels = std::collections::HashMap::new();
                    for (k, nb) in st.inst.noise.iter().enumerate() {
                        let count = labels.entry(&nb.name).or_insert(0);
                        *count += 1;
                        let kind = if *count == 1 { nb.name.clone() } else { format!("{}#{}",nb.name,count) };
                        out.push(NoiseSource { device: name.into(), kind, p: o.glob[nb.p], n: o.glob[nb.n], white: 0.0, flicker: 0.0, exponent:1., model: Some((ei, k)) });
                    }
                }
                Elem::Switch { br, model, during, width, .. } => thermal(&mut out,name,"thermal",br.p,br.n,switch_conductance(model,*width,v(br.ctrl[1].cp)-v(br.ctrl[1].cn),*during).0),
                // (ngspice's density too is that of the resistance of the operating point where `ac=` gives another)
                Elem::Res { a, b, g, kt4, .. } => {
                    if *kt4 > 0.0 {
                        out.push(NoiseSource { device: name.into(), kind: "thermal".into(), p: *a, n: *b, white: kt4 * g, flicker: 0.0, exponent: 1., model: None });
                    }
                }
                // a resistor written as a formula: Nyquist's noise of the conductance it has at the operating point,
                // its current over its voltage (where no current flows, the slope of the current in that voltage)
                Elem::Behav { br, prog, res: Some((factor, kt4)), .. } if *kt4 > 0.0 => {
                    let xv: Vec<f64> = br.ctrl.iter().map(|c| v(c.cp) - v(c.cn)).collect();
                    let (mut work, mut grad) = (vec![], vec![0.0; xv.len()]);
                    let i = prog.eval_at(&xv, 0.0, self.temp, self.hertz.unwrap_or(0.0), &mut work, &mut grad) / factor;
                    let vd = v(br.p) - v(br.n);
                    let g = if vd.abs() > 1e-6 {
                        i / vd
                    } else {
                        br.ctrl.iter().zip(&grad).map(|(c, g)| if (c.cp, c.cn) == (br.p, br.n) { g / factor } else if (c.cp, c.cn) == (br.n, br.p) { -g / factor } else { 0.0 }).sum()
                    };
                    if g > 0.0 {
                        out.push(NoiseSource { device: name.into(), kind: "thermal".into(), p: br.p, n: br.n, white: kt4 * g, flicker: 0.0, exponent: 1., model: None });
                    }
                }
                Elem::Diode { op, cur, rs, photo, .. } => {
                    let vd = v(cur.p) - v(cur.n);
                    let i = op.current(vd, if photo.is_some() || !op.dark_curve.is_empty() {0.} else {gmin}).0;
                    if let Some(light)=photo {
                        let iph=light.at(vd,v(light.branch.ctrl[1].cp)).0;
                        out.push(NoiseSource {device:name.into(),kind:"photocurrent".into(),p:cur.p,n:cur.n,white:shot(iph),flicker:0.,exponent:1., model:None});
                    }
                    out.push(NoiseSource { device: name.into(), kind: "shot".into(), p: cur.p, n: cur.n, white: shot(i), flicker: op.kf * i.abs().powf(op.af), exponent:1., model: None });
                    if rs.is_some() {
                        // between the external anode and the junction
                        let ext = self.ckt.find_device(name).and_then(|d| if let Kind::Diode { a, .. } = &self.ckt.devices[d].kind { Some(idx(*a)) } else { None }).unwrap_or(-1);
                        thermal(&mut out, name, "thermal rs", ext, cur.p, op.gs);
                    }
                }
                Elem::Bjt { op, br, sub, .. } => {
                    let pol = op.polarity;
                    let (ci, bi, ei) = (br[0].p, br[1].p, br[1].n);
                    let ev = op.eval(pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)), gmin);
                    out.push(NoiseSource { device: name.into(), kind: "shot ic".into(), p: ci, n: ei, white: shot(ev.it), flicker: 0.0, exponent:1., model: None });
                    out.push(NoiseSource { device: name.into(), kind: "shot ib".into(), p: bi, n: ei, white: shot(ev.ibe), flicker: op.m.kf * ev.ibe.abs().powf(op.m.af), exponent:1., model: None });
                    if let Some((b, _)) = sub.as_deref() {
                        let i = op.substrate(op.substrate_sign() * (v(b.p) - v(b.n)), 0.0).0;
                        out.push(NoiseSource { device: name.into(), kind: "shot isub".into(), p: b.p, n: b.n, white: shot(i), flicker: 0.0, exponent: 1., model: None });
                    }
                    if let Some(d) = self.ckt.find_device(name) {
                        if let Kind::Bjt { c, b, e, .. } = &self.ckt.devices[d].kind {
                            for (ext, int, g, kind) in [(idx(*c), ci, op.gc, "thermal rc"), (idx(*b), bi, if op.rbi == 0.0 { op.gb } else { ev.gb }, "thermal rb"), (idx(*e), ei, op.ge, "thermal re")] {
                                if g > 0.0 {
                                    thermal(&mut out, name, kind, ext, int, g);
                                }
                            }
                        }
                    }
                }
                Elem::Fet { op, br, .. } => {
                    let pol = op.polarity;
                    let (g, sp, dp) = (br[1].p, br[1].n, br[2].n);
                    let ev = op.eval(pol * (v(g) - v(sp)), pol * (v(g) - v(dp)), gmin);
                    // (flicker noise on the current of the drain terminal, as SPICE)
                    out.push(NoiseSource { device: name.into(), kind: "channel".into(), p: dp, n: sp, white: kt4 * ev.noise, flicker: op.m.kf * (ev.id - ev.igd).abs().powf(op.m.af), exponent: 1., model: None });
                    if let Some(Kind::Fet { d, s, .. }) = self.ckt.find_device(name).map(|i| &self.ckt.devices[i].kind) {
                        for (ext, int, gc, kind) in [(idx(*d), dp, op.gd, "thermal rd"), (idx(*s), sp, op.gs, "thermal rs")] {
                            if gc > 0.0 {
                                thermal(&mut out, name, kind, ext, int, gc);
                            }
                        }
                    }
                }
                Elem::Cryo(m) => {
                    let op=m.at(x);
                    let (white,flicker)=m.card.drain_noise(m.temperature,m.volts(x),&op);
                    out.push(NoiseSource {device:name.into(),kind:"channel".into(),p:m.current.p,n:m.current.n,white,flicker:0.,exponent:1., model:None});
                    if m.card.kf>0. || m.card.noise.is_some() {
                        out.push(NoiseSource { device:name.into(),kind:"flicker".into(),p:m.current.p,n:m.current.n,
                            white:0.,flicker,exponent:1., model:None });
                    }
                }
                Elem::Mos { op, at, .. } => {
                    let pol = op.polarity;
                    let [g, d, b, s] = *at;
                    let ev = op.eval(pol * (v(g) - v(s)), pol * (v(d) - v(s)), pol * (v(b) - v(s)));
                    let (conductance,flicker,exponent)=op.channel_noise(&ev,pol*(v(d)-v(s)));
                    out.push(NoiseSource { device:name.into(),kind:"channel".into(),p:d,n:s,white:kt4*conductance,flicker,exponent,model:None });
                    if (op.gd>0. || op.gs>0.) && let Some(i)=self.ckt.find_device(name)
                        && let Kind::Mosfet {d:ext_d,s:ext_s,..}=&self.ckt.devices[i].kind {
                        if op.gd>0. {thermal(&mut out,name,"thermal rd",idx(*ext_d),d,op.gd);}
                        if op.gs>0. {thermal(&mut out,name,"thermal rs",idx(*ext_s),s,op.gs);}
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Densities (A^2/Hz) at the frequency `f` of the noise sources that a
    /// model computes itself (those with `model` set), as
    /// `(element, densities of its sources)`. [`Engine::noise_sources`] has
    /// evaluated the models at the operating point.
    pub fn model_noise(&self, f: f64) -> Vec<(usize, Vec<f64>)> {
        let mut out = vec![];
        for (ei, e) in self.elems.iter().enumerate() {
            if let Elem::Osdi(o) = e {
                out.push((ei, o.state.borrow_mut().inst.noise_density(f)));
            }
        }
        out
    }

    /// Operating-point data of the nonlinear devices at the solution `x`.
    pub fn op_info(&self, x: &[f64]) -> Vec<(String, Vec<(String, f64)>)> {
        let mut all: Vec<(String, Vec<(String, f64)>)> = self.builtin_op_info(x).into_iter().map(|(n, v)| (n, v.into_iter().map(|(k, x)| (k.to_string(), x)).collect())).collect();
        let gmin = self.ckt.options.gmin;
        for e in &self.elems {
            if let Elem::Osdi(o) = e {
                let mut st = o.state.borrow_mut();
                o.small_signal(&mut st, x, gmin, false);
                all.push((o.name.clone(), st.inst.opvars()));
            }
        }
        all
    }

    fn builtin_op_info(&self, x: &[f64]) -> Vec<(String, Vec<(&'static str, f64)>)> {
        let gmin = self.ckt.options.gmin;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let names: Vec<&str> = self.ckt.devices.iter().filter(|d| !matches!(d.kind, Kind::Mutual { .. })).map(|d| d.name.as_str()).collect();
        let mut out = vec![];
        for (e, name) in self.elems.iter().zip(names) {
            match e {
                Elem::Diode { op, cur, photo, .. } => {
                    let vd = v(cur.p) - v(cur.n);
                    let (i, g) = op.current(vd, gmin);
                    let mut info=vec![("vd",vd),("id",i),("gd",g),("cd",op.charge(vd,i,g).1)];
                    if let Some(light)=photo {
                        let (iph,deriv)=light.at(vd,v(light.branch.ctrl[1].cp));
                        info[1].1+=iph; info[2].1+=deriv[0];
                        info.push(("iph",iph));
                    }
                    out.push((name.to_string(),info));
                }
                Elem::Bjt { op, br, .. } => {
                    let pol = op.polarity;
                    let (ci, bi, ei) = (br[0].p, br[1].p, br[1].n);
                    let (vbe, vbc) = (pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)));
                    let ev = op.eval(vbe, vbc, gmin);
                    let (ic, ib) = (ev.it - ev.ibc, ev.ibe + ev.ibc);
                    out.push((name.to_string(), vec![("vbe", pol * vbe), ("vbc", pol * vbc), ("vce", pol * (vbe - vbc)), ("ic", pol * ic), ("ib", pol * ib), ("gm", ev.dit_dvbe + ev.dit_dvbc), ("gpi", ev.gpi), ("go", -ev.dit_dvbc), ("beta", if ib != 0.0 { ic / ib } else { 0.0 }), ("cpi", ev.cbe_dvbe), ("cmu", ev.cbc)]));
                }
                Elem::Fet { op, br, .. } => {
                    let pol = op.polarity;
                    let (g, sp, dp) = (br[1].p, br[1].n, br[2].n);
                    let (vgs, vgd) = (pol * (v(g) - v(sp)), pol * (v(g) - v(dp)));
                    let ev = op.eval(vgs, vgd, gmin);
                    out.push((name.to_string(), vec![("vgs", pol * vgs), ("vds", pol * (vgs - vgd)), ("id", pol * (ev.id - ev.igd)), ("ig", pol * (ev.igs + ev.igd)), ("gm", ev.gm), ("gds", ev.gds), ("cgs", ev.cgs), ("cgd", ev.cgd)]));
                }
                Elem::Cryo(m) => {
                    let op=m.at(x);
                    let mut vars=vec![("id",op.id),("gm",op.did_dv[1]),("gds",op.did_dv[0]),("gmbs",op.did_dv[3]),
                        ("qd",op.charge[0]),("qg",op.charge[1]),("qs",op.charge[2]),("qb",op.charge[3])];
                    if let Some(log)=op.ln_abs_id { vars.push(("ln_abs_id",log)); }
                    out.push((name.to_string(),vars));
                }
                Elem::Mos { op, at, .. } => {
                    let pol = op.polarity;
                    let [g, d, b, s] = *at;
                    let (vg, vd, vb) = (pol * (v(g) - v(s)), pol * (v(d) - v(s)), pol * (v(b) - v(s)));
                    let ev = op.eval(vg, vd, vb);
                    let region = if ev.ids == 0.0 { 0.0 } else if vd.abs() >= ev.vdsat { 2.0 } else { 1.0 };
                    let (cgs,cgd,cgb)=if op.conserved_charge {
                        let q=op.terminal_charges(vg,vd,vb)[0];
                        (q.d.iter().sum(),-q.d[1],-q.d[2])
                    } else {
                        let [gs,gd,gb]=op.gate_capacitances(vg,vd,&ev).map(|c| c.v);
                        (2.*gs+op.cgso,2.*gd+op.cgdo,2.*gb+op.cgbo)
                    };
                    out.push((
                        name.to_string(),
                        vec![("vgs", pol * vg), ("vds", pol * vd), ("vbs", pol * vb), ("id", pol * ev.ids), ("vth", pol * ev.von), ("vdsat", pol * ev.vdsat), ("gm", ev.gm.abs()), ("gds", ev.gds), ("gmbs", ev.gmbs.abs()), ("region", region), ("cgs", cgs), ("cgd", cgd), ("cgb", cgb)],
                    ));
                }
                _ => {}
            }
        }
        out
    }

    /// Index of an unknown by name (`v(out)`, `i(vdd)`).
    pub fn unknown(&self, name: &str) -> Option<usize> {
        let n = name.to_ascii_lowercase();
        self.names.iter().position(|x| *x == n)
    }
}

fn switch_on(m:&SwitchModel, vc:f64, previous:bool) -> bool {
    if vc>m.vt+m.vh {true} else if vc<m.vt-m.vh {false} else {previous}
}

/// Whether a control that goes from `at` to `vc` in one step passes the
/// threshold of the state `on` in the first half of it, on the straight line.
/// (Without a point to come from, `at` is not a number, it does.)
fn switches_early(m:&SwitchModel, at:f64, vc:f64, on:bool) -> bool {
    let threshold=if on {m.vt-m.vh} else {m.vt+m.vh};
    at.is_nan() || (threshold-at).abs()<0.5*(vc-at).abs()
}

/// Conductance and control derivative for a switch starting in its off state.
pub fn switch_g(m:&SwitchModel,vc:f64) -> (f64,f64) {switch_state_g(m,vc,false)}

/// The control voltage at which a smooth switch (`vh` not positive) is
/// evaluated when the iteration asks for `vc` and the last evaluation was at
/// `old`. Across its transition the conductance grows by `roff / ron`, and
/// a step up through it is limited by the rule of SPICE's junction limiting:
/// the device is evaluated where its characteristic takes the value its
/// linearisation at the last point predicts for the step asked for. For a
/// junction that is `v + vt ln(1 + step / vt)`; here it is the control
/// voltage at which the conductance equals `g + g' step`, and no limit
/// when that is the full conductance. From the off state, where the slope
/// is zero and predicts nothing, the step is compressed logarithmically
/// from the foot of the transition, as a junction's is from zero bias.
/// Falling control voltages, steps of less than two e-folds of the
/// conductance, and changes with the switch fully on pass.
fn switch_limit(m: &SwitchModel, w: f64, vc: f64, old: f64) -> f64 {
    let span = (m.roff / m.ron).ln();
    if span == 0.0 || !span.is_finite() {
        return vc;
    }
    // (a switch that conducts below its threshold, ron > roff, is the mirror image)
    let sign = span.signum();
    let (new, was) = (sign * (vc - m.vt), sign * (old - m.vt));
    // the control voltage of one e-fold where the conductance is steepest
    let fold = w / (0.75 * span.abs());
    if !was.is_finite() || was >= w || new <= was.max(-w) + 2.0 * fold {
        return vc;
    }
    let limited = if was <= -w {
        -w + fold * (1.0 + (new + w) / fold).ln()
    } else {
        let (g, dg) = switch_conductance(m, Some(w), old, false);
        let (least, most) = (1.0 / m.ron.max(m.roff), 1.0 / m.ron.min(m.roff));
        let predicted = g + sign * dg * (new - was);
        if predicted >= most {
            return vc;
        }
        // the conductance is exp(ln(least) + |span| (1/2 + 3x/4 - x^3/4)) at x = control / w, and
        // 1/2 + 3x/4 - x^3/4 = (1 + sin 3a) / 2 with x = 2 sin a
        let part = ((predicted / least).ln() / span.abs()).clamp(0.0, 1.0);
        2.0 * ((2.0 * part - 1.0).asin() / 3.0).sin() * w
    };
    m.vt + sign * limited.min(new)
}

fn switch_state_g(m:&SwitchModel,vc:f64,on:bool) -> (f64,f64) {
    if m.vh>0. {
        return (if switch_on(m,vc,on) {1./m.ron} else {1./m.roff},0.);
    }
    switch_conductance(m,Some(m.vh.abs().max(1e-3)),vc,on)
}

/// How often a switch with a state may change in the iterations of one DC
/// solution before it holds the state it came with.
const SWITCH_FLIPS: u32 = 10;
/// The same in the iterations of one time step (which are fewer).
const STEP_FLIPS: u32 = 3;

/// Conductance of a switch and its derivative in the control: in the state
/// `on` (a switch with a state: `width` is `None`), or a smooth step of the
/// logarithm of the conductance, of half-width `width`, about the threshold.
fn switch_conductance(m:&SwitchModel,width:Option<f64>,vc:f64,on:bool) -> (f64,f64) {
    let Some(w)=width else {
        return (if on {1./m.ron} else {1./m.roff},0.);
    };
    let x = ((vc - m.vt) / w).clamp(-1.0, 1.0);
    let s = 0.5 + 0.75 * x - 0.25 * x * x * x;
    let ds = if x.abs() < 1.0 { (0.75 - 0.75 * x * x) / w } else { 0.0 };
    let (lon, loff) = ((1.0 / m.ron).ln(), (1.0 / m.roff).ln());
    let g = (loff + (lon - loff) * s).exp();
    (g, g * (lon - loff) * ds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::NoiseResult;
    use crate::parse::parse;

    fn engine(netlist: &str) -> Engine {
        Engine::new(parse(netlist).unwrap()).unwrap()
    }

    /// Output noise of `v(out)` over one point per decade from `f0` to `f1`.
    fn noise(netlist: &str, input: &str, f0: f64, f1: f64) -> NoiseResult {
        let mut e = engine(netlist);
        let out = e.ckt.find_node("out").unwrap();
        e.noise(out, 0, input, SweepKind::Dec, 1, f0, f1).unwrap()
    }

    /// The contribution of one source of a device, at each frequency.
    fn part<'a>(r: &'a NoiseResult, device: &str, kind: &str) -> &'a [f64] {
        &r.contributions.iter().find(|(d, k, _)| d == device && k == kind).unwrap_or_else(|| panic!("no {device}:{kind} among {:?}", r.contributions.iter().map(|(d, k, _)| format!("{d}:{k}")).collect::<Vec<_>>())).2
    }

    fn close(got: f64, want: f64, tol: f64) -> bool {
        (got - want).abs() <= tol * want.abs()
    }

    /// A level-1 card that gives the process, with nominal temperatures of the circuit and of the
    /// card, a sheet resistance and its squares, against ngspice 45.2 (`op`, `print i(vd) i(vdq)`):
    ///
    /// ```text
    /// Vd d 0 3
    /// Vg g 0 2
    /// M2 d g 0 0 nproc w=10u l=1u
    /// Vdq dq 0 3
    /// Vgq gq 0 2
    /// M3 dq gq 0 0 nproc2 w=10u l=1u nrd=3 nrs=2
    /// .model nproc nmos (level=1 tox=20n nsub=5e16 u0=600 tpg=0 nss=1e10 lambda=0.04)
    /// .model nproc2 nmos (level=1 tox=20n nsub=5e16 u0=600 tpg=-1 lambda=0.04 tnom=75 rsh=50)
    /// .options tnom=50
    /// .temp 90
    /// ```
    ///
    /// (ngspice's vacuum permittivity is 3e-6 above the CODATA value: the currents agree to a few parts in a million.)
    #[test]
    fn mos_process_card_at_other_nominal_temperatures() {
        let net = "process\nVd d 0 3\nVg g 0 2\nM2 d g 0 0 nproc w=10u l=1u\nVdq dq 0 3\nVgq gq 0 2\nM3 dq gq 0 0 nproc2 w=10u l=1u nrd=3 nrs=2\n.model nproc nmos (level=1 tox=20n nsub=5e16 u0=600 tpg=0 nss=1e10 lambda=0.04)\n.model nproc2 nmos (level=1 tox=20n nsub=5e16 u0=600 tpg=-1 lambda=0.04 tnom=75 rsh=50)\n.options tnom=50\n.temp 90\n";
        let mut e = engine(net);
        assert!(e.ckt.warnings.is_empty(), "{:?}", e.ckt.warnings);
        let x = e.op().unwrap().x;
        let i = |name: &str| x[e.unknown(name).unwrap()];
        assert!(close(i("i(vd)"), -1.18014224280e-03, 2e-5) && close(i("i(vdq)"), -4.73055007009e-05, 2e-5), "{} {}", i("i(vd)"), i("i(vdq)"));
        // parameters of the other levels do nothing here, and the card is told so
        let c = parse("other levels\nVd d 0 3\nM1 d d 0 0 n w=10u l=1u\n.model n nmos (level=1 vto=0.7 kp=110u xj=0.2u nfs=1e11 theta=0.1)\n").unwrap();
        for name in ["xj", "nfs", "theta"] {
            assert!(c.warnings.iter().any(|w| w.contains(&format!("parameter {name} "))), "{name}: {:?}", c.warnings);
        }
        // a substrate lighter than intrinsic silicon has no surface potential
        assert!(parse("light\nVd d 0 3\nM1 d d 0 0 n w=10u l=1u\n.model n nmos (level=1 tox=20n nsub=1e9)\n").unwrap_err().to_string().contains("nsub"));
    }

    /// The drain-current noise of a level-1 MOSFET for each noise selector against ngspice 45.2
    /// (the 1 ohm sensor `H1` makes `v(out)` the drain current):
    ///
    /// ```text
    /// Vd d 0 <vds>
    /// Vg g 0 dc 1.2 ac 1
    /// M1 d g 0 0 nch w=10u l=1u m=2
    /// H1 out 0 Vd 1
    /// R9 out 0 1k
    /// .model nch nmos (level=1 vto=0.7 kp=110u lambda=0.04 tox=14n kf=1e-25 af=1.2 ld=0.1u <nlev>)
    /// .control
    /// noise v(out) vg dec 1 1 100 1
    /// setplot noise1
    /// print onoise_m1_id[0]^2 onoise_m1_1overf[0]^2 onoise_m1_1overf[2]^2
    /// .endc
    /// ```
    ///
    /// ngspice's Boltzmann constant and vacuum permittivity differ from the CODATA values in the
    /// seventh and sixth digit: the tolerance is 1e-5.
    #[test]
    fn mos_noise_selectors_follow_ngspice() {
        let deck = |vds: f64, extra: &str| format!("noise\nVd d 0 {vds}\nVg g 0 dc 1.2 ac 1\nM1 d g 0 0 nch w=10u l=1u m=2\nH1 out 0 Vd 1\nR9 out 0 1k\n.model nch nmos (level=1 vto=0.7 kp=110u lambda=0.04 tox=14n kf=1e-25 af=1.2 ld=0.1u {extra})\n");
        // selector, vds, thermal (A^2/Hz), flicker at 1 Hz and at 100 Hz
        let reference = [
            ("nlev=3", 2.0, 1.5194727287e-23, 5.5878700307e-18, 2.2245711273e-20),
            ("nlev=3", 0.2, 1.8613540926e-23, 7.7882490739e-19, 3.1005578024e-21),
            ("nlev=3", 0.0, 2.2792090930e-23, 0.0, 0.0),
            ("nlev=3 gdsnoi=2", 0.2, 3.7227081853e-23, 7.7882490739e-19, 3.1005578024e-21),
            ("nlev=2", 2.0, 1.6410305470e-23, 5.5878700307e-18, 2.2245711273e-20),
            ("nlev=2", 0.2, 6.1265140421e-24, 7.7882490739e-19, 3.1005578024e-21),
            ("nlev=0", 2.0, 1.6410305470e-23, 4.2181998906e-15, 4.2181998906e-17),
            ("nlev=0", 0.2, 6.1265140421e-24, 2.2729362471e-15, 2.2729362471e-17),
            ("nlev=1", 2.0, 1.6410305470e-23, 3.3745599124e-16, 3.3745599124e-18),
            // a card without a selector: ngspice's default equations in saturation (thermal `(2/3) gm`, flicker of selector 2)
            ("", 2.0, 1.6410305470e-23, 5.5878700307e-18, 2.2245711273e-20),
        ];
        for (selector, vds, thermal, flicker1, flicker100) in reference {
            let r = noise(&deck(vds, selector), "vg", 1.0, 100.0);
            let channel = part(&r, "m1", "channel");
            assert!(close(channel[0], thermal + flicker1, 1e-5) && close(channel[2], thermal + flicker100, 1e-5), "{selector} at vds = {vds}: {channel:?}");
        }
    }

    /// Without a selector the channel is right in both limits: Nyquist's `4kT gds` with no drain
    /// voltage (where SPICE's `(2/3) gm` is zero), `4kT (2/3) gm` in saturation, and between them
    /// `4kT (2/3) beta (1 + lambda vds) vov (1 + a + a^2) / (1 + a)` with `a = 1 - vds / vov`.
    #[test]
    fn mos_channel_noise_without_a_selector_is_nyquist_at_zero_drain_voltage() {
        let deck = |vds: f64| format!("noise\nVd d 0 {vds}\nVg g 0 dc 1.2 ac 1\nM1 d g 0 0 nch w=10u l=1u\nH1 out 0 Vd 1\nR9 out 0 1k\n.model nch nmos (level=1 vto=0.7 kp=110u lambda=0.04)\n");
        let kt4 = 4.0 * BOLTZMANN * 300.15;
        let (beta, vov, lambda) = (110e-6 * 10.0, 0.5_f64, 0.04);
        for vds in [0.0_f64, 0.2, 2.0] {
            let a = (1.0 - vds / vov).max(0.0);
            let want = kt4 * 2.0 / 3.0 * beta * (1.0 + lambda * vds) * vov * (1.0 + a + a * a) / (1.0 + a);
            let r = noise(&deck(vds), "vg", 1e3, 1e3);
            assert!(close(part(&r, "m1", "channel")[0], want, 1e-9), "vds = {vds}: {} against {want}", part(&r, "m1", "channel")[0]);
        }
        // the limits by their own names: the conductance of the channel, and two thirds of the transconductance
        let r = noise(&deck(0.0), "vg", 1e3, 1e3);
        assert!(close(part(&r, "m1", "channel")[0], kt4 * beta * vov, 1e-9));
        let r = noise(&deck(2.0), "vg", 1e3, 1e3);
        assert!(close(part(&r, "m1", "channel")[0], kt4 * 2.0 / 3.0 * beta * vov * 1.08, 1e-9));
    }

    /// The drain-current noise of the MOSFET levels 2 and 3 for each noise selector against ngspice
    /// 45.2 (`noise v(out) vg dec 1 1 100 1`; `print onoise_m1_id[0]^2 onoise_m1_1overf[0]^2 onoise_m1_1overf[2]^2`):
    ///
    /// ```text
    /// Vd d 0 dc <vds>
    /// Vg g 0 dc 2 ac 1
    /// Vb b 0 -0.5
    /// M1 d g 0 b nch w=10u l=1u m=2
    /// H1 out 0 Vd 1
    /// R9 out 0 1k
    /// .model nch nmos (level=2 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 ucrit=1e4 uexp=0.1 xj=0.3u delta=0.5 nfs=1e11 lambda=0.02 kf=1e-24 af=1.2 ld=0.1u <nlev>)
    /// .model nch nmos (level=3 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 xj=0.3u delta=0.5 nfs=1e11 theta=0.1 eta=0.05 kappa=0 kf=1e-24 af=1.2 ld=0.1u <nlev>)
    /// ```
    ///
    /// (No `vmax` and no `kappa`: with them SPICE's `gm`, which enters the noise, is not the slope of its own current.)
    /// Without a selector the channel is right in both limits: `4kT (2/3) gm` and the flicker noise of
    /// selector 2 in saturation, Nyquist's `4kT gds` with no drain voltage (where SPICE's `(2/3) gm` is zero).
    #[test]
    fn mos_noise_of_levels_2_and_3() {
        let card = |level: i32| match level {
            2 => "level=2 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 ucrit=1e4 uexp=0.1 xj=0.3u delta=0.5 nfs=1e11 lambda=0.02 kf=1e-24 af=1.2 ld=0.1u",
            _ => "level=3 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 xj=0.3u delta=0.5 nfs=1e11 theta=0.1 eta=0.05 kappa=0 kf=1e-24 af=1.2 ld=0.1u",
        };
        let deck = |level: i32, selector: &str, vds: f64| format!("noise\nVd d 0 dc {vds}\nVg g 0 dc 2 ac 1\nVb b 0 -0.5\nM1 d g 0 b nch w=10u l=1u m=2\nH1 out 0 Vd 1\nR9 out 0 1k\n.model nch nmos ({} {selector})\n", card(level));
        // level, selector, vds, thermal (A^2/Hz), flicker at 1 Hz and at 100 Hz
        let reference = [
            (2, "nlev=0", 3.0, 1.28405349e-23, 1.62834152e-13, 1.62834152e-15),
            (2, "nlev=0", 0.3, 2.78711620e-24, 5.16605888e-14, 5.16605888e-16),
            (2, "nlev=0", -0.3, 2.71930157e-24, 6.75912446e-14, 6.75912446e-16),
            (2, "nlev=1", 3.0, 1.28405349e-23, 1.30267322e-14, 1.30267322e-16),
            (2, "nlev=2", 3.0, 1.28405349e-23, 4.88743684e-17, 1.94572365e-19),
            (2, "nlev=2", 0.3, 2.78711620e-24, 2.30263487e-18, 9.16695455e-21),
            (2, "nlev=2", -0.3, 2.71930157e-24, 2.19194510e-18, 8.72629061e-21),
            (2, "nlev=3", 3.0, 1.88737024e-23, 4.88743684e-17, 1.94572365e-19),
            (2, "nlev=3", 0.3, 2.41003719e-23, 2.30263487e-18, 9.16695455e-21),
            (2, "nlev=3", -0.3, 3.09148785e-23, 2.19194510e-18, 8.72629061e-21),
            (2, "nlev=3", 0.0, 2.71908987e-23, 0.00000000e+00, 0.00000000e+00),
            (2, "", 3.0, 1.28405349e-23, 4.88743684e-17, 1.94572365e-19),
            (3, "nlev=0", 3.0, 1.52452254e-23, 2.17274335e-13, 2.17274335e-15),
            (3, "nlev=0", 0.3, 3.27356366e-24, 6.39347165e-14, 6.39347165e-16),
            (3, "nlev=0", -0.3, 3.08735236e-24, 8.33679934e-14, 8.33679934e-16),
            (3, "nlev=1", 3.0, 1.52452254e-23, 1.73819468e-14, 1.73819468e-16),
            (3, "nlev=2", 3.0, 1.52452254e-23, 6.88941943e-17, 2.74272728e-19),
            (3, "nlev=2", 0.3, 3.27356366e-24, 3.17655593e-18, 1.26460969e-20),
            (3, "nlev=2", -0.3, 3.08735236e-24, 2.82544803e-18, 1.12483112e-20),
            (3, "nlev=3", 3.0, 1.98140275e-23, 6.88941943e-17, 2.74272728e-19),
            (3, "nlev=3", 0.3, 2.40030261e-23, 3.17655593e-18, 1.26460969e-20),
            (3, "nlev=3", -0.3, 3.09022739e-23, 2.82544803e-18, 1.12483112e-20),
            (3, "nlev=3", 0.0, 2.68556382e-23, 0.00000000e+00, 0.00000000e+00),
            (3, "", 3.0, 1.52452254e-23, 6.88941943e-17, 2.74272728e-19),
        ];
        for (level, selector, vds, thermal, flicker1, flicker100) in reference {
            let r = noise(&deck(level, selector, vds), "vg", 1.0, 100.0);
            let channel = part(&r, "m1", "channel");
            assert!(close(channel[0], thermal + flicker1, 1e-5) && close(channel[2], thermal + flicker100, 1e-5), "level {level} {selector} at vds = {vds}: {channel:?}, {}", thermal + flicker1);
        }
        for level in [2, 3] {
            // (the conductance of the channel: the current of a millivolt)
            let mut e = engine(&deck(level, "", 1e-3).replace("kf=1e-24", "kf=0"));
            let x = e.op().unwrap().x;
            let gds = -x[e.unknown("i(vd)").unwrap()] / 1e-3;
            let r = noise(&deck(level, "", 0.0), "vg", 1e3, 1e3);
            assert!(close(part(&r, "m1", "channel")[0], 4.0 * BOLTZMANN * 300.15 * gds, 1e-3), "level {level}: {} against {}", part(&r, "m1", "channel")[0], 4.0 * BOLTZMANN * 300.15 * gds);
            // nothing jumps where the channel saturates, and the noise falls from the one limit to the other
            let thermal: Vec<f64> = (0..80).map(|k| part(&noise(&deck(level, "", 0.025 * k as f64).replace("kf=1e-24", "kf=0"), "vg", 1e3, 1e3), "m1", "channel")[0]).collect();
            assert!(thermal.windows(2).all(|w| w[1] < 1.02 * w[0] && w[1] > 0.85 * w[0]), "level {level}: {thermal:?}");
        }
    }

    /// The level of a card decides its parameters: those of another level are named as not modelled,
    /// and a level the simulator does not have is refused by its number whatever else the card has.
    #[test]
    fn mos_cards_of_other_levels() {
        let deck = |card: &str| format!("levels\nVd d 0 3\nVg g 0 2\nM1 d g 0 0 n w=10u l=1u\n.model n nmos ({card})\n");
        for (card, does_nothing) in [
            ("level=1 vto=0.7 kp=110u xj=0.2u vmax=1e5 theta=0.1", vec!["xj", "vmax", "theta"]),
            ("level=2 vto=0.7 kp=50u xj=0.2u vmax=1e5 theta=0.1 kappa=0.2 utra=0.1", vec!["theta", "kappa", "utra"]),
            ("level=3 vto=0.7 kp=50u xj=0.2u vmax=1e5 theta=0.1 kappa=0.2 lambda=0.02 ucrit=1e4", vec!["lambda", "ucrit"]),
        ] {
            let c = parse(&deck(card)).unwrap();
            assert_eq!(c.warnings.len(), does_nothing.len(), "{card}: {:?}", c.warnings);
            for name in does_nothing {
                assert!(c.warnings.iter().any(|w| w.contains(&format!("parameter {name} "))), "{card}: {name} in {:?}", c.warnings);
            }
        }
        for (card, words) in [
            ("level=8 version=3.3.0 tox=10n capmod=3", "MOSFET level 8 (BSIM3) is not implemented"),
            ("level=49 version=3.3.0 vth0=0.5", "MOSFET level 49 (BSIM3) is not implemented"),
            ("level=6 vto=0.7", "MOSFET level 6 is not implemented"),
            ("level=2 vto=0.7 tox=0", "tox must be positive"),
            ("level=3 vto=0.7 tox=20n capmod=1", "capmod=1"),
        ] {
            let e = parse(&deck(card)).unwrap_err().to_string();
            assert!(e.contains(words), "{card}: {e}");
        }
    }

    /// The series resistances of a level-1 MOSFET make thermal noise. Against ngspice 45.2
    /// (`noise v(out) vg dec 1 1e3 1e5 1`; `onoise_m1_id^2`, `onoise_m1_rs^2`, `onoise_m1_rd^2`, `onoise_spectrum^2`):
    ///
    /// ```text
    /// Vd d 0 2
    /// Vg g 0 dc 1.2 ac 1
    /// M1 d g 0 0 nch w=10u l=1u
    /// H1 out 0 Vd 1
    /// R9 out 0 1k
    /// .model nch nmos (level=1 vto=0.7 kp=110u rd=500 rs=200)
    /// ```
    #[test]
    fn mos_series_resistances_make_thermal_noise() {
        let r = noise("noise\nVd d 0 2\nVg g 0 dc 1.2 ac 1\nM1 d g 0 0 nch w=10u l=1u\nH1 out 0 Vd 1\nR9 out 0 1k\n.model nch nmos (level=1 vto=0.7 kp=110u rd=500 rs=200)\n", "vg", 1e3, 1e3);
        assert!(close(part(&r, "m1", "channel")[0], 4.7344189441e-24, 1e-5));
        assert!(close(part(&r, "m1", "thermal rs")[0], 7.4237655015e-25, 1e-5));
        // (the drain resistor works into the output resistance of the channel: next to nothing)
        assert!(part(&r, "m1", "thermal rd")[0] < 1e-35);
        assert!(close(r.output[0], 5.4767954942e-24, 1e-5));
    }

    /// Four numbers of a diode card at one temperature: the current at 0.9 V forward (into the
    /// series resistance), the current at 5.7 V reverse (around the breakdown), and the capacitances
    /// at 2 V reverse (with a side wall of 20 um) and at 0.65 V forward (the stored charge), from:
    ///
    /// ```text
    /// V1 a 0 dc 0.9
    /// D1 a 0 dz
    /// V2 0 b dc 5.7
    /// D2 b 0 dz
    /// V3 c 0 dc -2 ac 1
    /// D3 c 0 dz pj=20u
    /// V4 e 0 dc 0.65 ac 1
    /// D4 e 0 dz
    /// .model dz d (is=1e-14 rs=2 bv=5.6 ibv=5m nbv=1.5 cjo=3p vj=0.8 m=0.4 tt=5n cjp=2e-7 php=0.9 mjsw=0.3 jsw=1e-9 <card>)
    /// .temp <temp>
    /// .control
    /// op
    /// print i(v1) i(v2)
    /// ac lin 1 1e6 1e6
    /// print imag(i(v3))/(2*pi*1e6) imag(i(v4))/(2*pi*1e6)
    /// .endc
    /// ```
    fn diode_numbers(card: &str, temp: f64) -> [f64; 4] {
        let mut e = engine(&format!("diode\nV1 a 0 dc 0.9\nD1 a 0 dz\nV2 0 b dc 5.7\nD2 b 0 dz\nV3 c 0 dc -2 ac 1\nD3 c 0 dz pj=20u\nV4 e 0 dc 0.65 ac 1\nD4 e 0 dz\n.model dz d (is=1e-14 rs=2 bv=5.6 ibv=5m nbv=1.5 cjo=3p vj=0.8 m=0.4 tt=5n cjp=2e-7 php=0.9 mjsw=0.3 jsw=1e-9 {card})\n.temp {temp}\n"));
        assert!(e.ckt.warnings.is_empty(), "{card}: {:?}", e.ckt.warnings);
        let x = e.op().unwrap().x;
        let ac = e.ac(SweepKind::Lin, 1, 1e6, 1e6).unwrap();
        let (i, w) = (|name: &str| e.unknown(name).unwrap(), 2.0 * std::f64::consts::PI * 1e6);
        [x[i("i(v1)")], x[i("i(v2)")], ac.x[0][i("i(v3)")].im / w, ac.x[0][i("i(v4)")].im / w]
    }

    fn diode_agrees(card: &str, temp: f64, want: [f64; 4]) {
        let got = diode_numbers(card, temp);
        for (k, name) in ["forward current", "reverse current", "junction capacitance", "forward capacitance"].iter().enumerate() {
            assert!(close(got[k], want[k], 2e-5), "{card} at {temp} C, {name}: {} against {}", got[k], want[k]);
        }
    }

    /// Junctions at a few kelvin, where the saturation current is below the smallest double (1e-5617 A for the
    /// first diode at 1 K) and the voltage at a given current is not: `vt (ln I - ln Is)`, near the energy gap of
    /// the card. A diode, one with a side wall and recombination, the gate of a JFET, the base of a transistor
    /// and the bulk of a MOSFET carry 1 mA each.
    #[test]
    fn junctions_carry_their_current_at_a_few_kelvin() {
        const TN: f64 = 300.15;
        let ln_is = |is: f64, t: f64, eg: f64, xti: f64, n: f64| is.ln() + xti / n * (t / TN).ln() + (t / TN - 1.0) * eg / (n * K_OVER_Q * t);
        for t in [1.0, 4.2, 6.0, 8.0, 10.0, 15.0, 20.0] {
            let vt = K_OVER_Q * t;
            let mut e = engine(&format!(
                "cold\nI1 0 a 1m\nD1 a 0 dd\n.model dd d (is=1e-14 eg=1.11 xti=3)\n\
                 I2 0 b 1m\nD2 b 0 dw pj=1\n.model dw d (is=1e-14 eg=1.2 xti=3 m=0 jsw=1e-13 ns=1.5 isr=1e-12 nr=2)\n\
                 I3 0 g 1m\nJ1 0 g 0 jj\n.model jj njf (is=1e-14 vto=-2 eg=1.11)\n\
                 Vc c 0 2\nI4 0 d 1m\nQ1 c d 0 qq\n.model qq npn (is=1e-16 bf=1 eg=1.11 xti=3)\n\
                 I5 0 s 1m\nM1 0 0 0 s mm\n.model mm nmos (vto=1 is=1e-14)\n\
                 .options reltol=1e-9 vntol=1e-12 abstol=1e-16 gmin=1e-20\n.temp {}\n", t - 273.15));
            let x = e.op().unwrap().x;
            let off = |name: &str, want: f64| {
                let got = x[e.unknown(name).unwrap()];
                assert!((got - want).abs() < 1e-9, "{name} at {t} K: {got} against {want}");
            };
            off("v(a)", vt * (1e-3f64.ln() - ln_is(1e-14, t, 1.11, 3.0, 1.0)));
            // (the voltage at which the three exponentials of the second diode sum to the current, by bisection)
            let (mut lo, mut hi) = (0.0, 2.0);
            for _ in 0..60 {
                let v = 0.5 * (lo + hi);
                let i: f64 = [(1e-14, 1.0), (1e-13, 1.5), (1e-12, 2.0)].iter().map(|&(is, n)| (v / (n * vt) + ln_is(is, t, 1.2, 3.0, n)).exp()).sum();
                if i > 1e-3 { hi = v } else { lo = v }
            }
            off("v(b)", lo);
            // both junctions of the gate share the current, and both of the bulk (whose gap is silicon's, that of `silicon_gap`)
            off("v(g)", vt * (0.5e-3f64.ln() - ln_is(1e-14, t, 1.11, 0.0, 1.0)));
            let gap = crate::circuit::silicon_gap;
            off("v(s)", vt * (0.5e-3f64.ln() - 1e-14f64.ln() + gap(t) / vt - gap(TN) / (K_OVER_Q * TN)));
            // (with a gain of 1 the base current is that of the junction)
            off("v(d)", vt * (1e-3f64.ln() - ln_is(1e-16, t, 1.11, 3.0, 1.0)));
        }
    }

    /// The junction capacitance and potential of a diode follow the temperature as in SPICE (with the
    /// energy gap; no parameter of the card asks for it). ngspice 45.2 on the deck of
    /// [`diode_numbers`] with nothing added to the card.
    #[test]
    fn diode_junction_capacitance_follows_the_temperature() {
        diode_agrees("", -40.0, [-2.991868e-02, -2.546847e-02, -4.529752e-12, -4.944448e-12]);
        diode_agrees("", 27.0, [-6.789284e-02, -2.160778e-02, -4.633457e-12, -1.374310e-10]);
        diode_agrees("", 125.0, [-1.280055e-01, -1.760654e-02, -4.739056e-12, -5.861144e-10]);
        // the nominal temperature of the card (by either name) is where its values hold
        diode_agrees("tnom=50", 27.0, [-3.434109e-02, -2.160778e-02, -4.604042e-12, -1.067485e-11]);
        diode_agrees("tref=50", 27.0, [-3.434109e-02, -2.160778e-02, -4.604042e-12, -1.067485e-11]);
    }

    /// The temperature coefficients of a diode card against ngspice 45.2 (the deck of
    /// [`diode_numbers`], the card extended as in each row): of the breakdown voltage (`tcv`, absolute,
    /// or relative with `tlev=1`), the series resistance, the transit time and the grading
    /// coefficient; the linear capacitance laws of `tlevc=1`; the energy gap law of `tlev=2`.
    #[test]
    fn diode_temperature_coefficients_follow_ngspice() {
        let all = "tcv=2m trs1=3m trs2=1e-5 ttt1=2m ttt2=1e-5 tm1=1m tm2=1e-6";
        diode_agrees(all, -40.0, [-3.394894e-02, -1.488671e-03, -4.589517e-12, -4.795604e-12]);
        diode_agrees(all, 27.0, [-6.789284e-02, -2.160778e-02, -4.633457e-12, -1.374310e-10]);
        diode_agrees(all, 125.0, [-9.567976e-02, -6.035998e-02, -4.645191e-12, -5.269002e-10]);
        let relative = "tlev=1 tbv1=1e-3";
        diode_agrees(relative, -40.0, [-2.991868e-02, -5.409238e-07, -4.529752e-12, -4.944448e-12]);
        diode_agrees(relative, 125.0, [-1.280055e-01, -2.262969e-01, -4.739056e-12, -5.861144e-10]);
        let linear = "tlevc=1 cta=1e-3 ctp=2e-3 tpb=1.5m tphp=1m";
        diode_agrees(linear, -40.0, [-2.991868e-02, -2.546847e-02, -4.227734e-12, -4.923503e-12]);
        diode_agrees(linear, 27.0, [-6.789284e-02, -2.160778e-02, -4.633457e-12, -1.374310e-10]);
        diode_agrees(linear, 125.0, [-1.280055e-01, -1.760654e-02, -5.167182e-12, -5.861061e-10]);
        let gap = "tlev=2 tcv=1e-3";
        diode_agrees(gap, -40.0, [-2.353303e-02, -5.409238e-07, -4.529752e-12, -4.609187e-12]);
        diode_agrees(gap, 125.0, [-1.415924e-01, -2.262961e-01, -4.739056e-12, -5.317607e-10]);
        // the other names of the same coefficients, and a gap of the card's own
        diode_agrees("trs=3m", 125.0, [-1.019408e-01, -1.578192e-02, -4.739056e-12, -4.416048e-10]);
        diode_agrees("tlevc=1 ctc=1e-3", 125.0, [-1.280055e-01, -1.760654e-02, -4.811580e-12, -5.860250e-10]);
        diode_agrees("tlevc=1 tvj=1.5m", 125.0, [-1.280055e-01, -1.760654e-02, -4.528221e-12, -5.860341e-10]);
        diode_agrees("tlev=2 eg=1.2 gap1=5e-4 gap2=600 tref=50", 125.0, [-9.265567e-02, -1.760678e-02, -4.721166e-12, -5.573466e-10]);
        // selectors that are not implemented are refused, not read as another law
        for card in ["tlev=3", "tlevc=2", "tlevc=3"] {
            let error = parse(&format!("d\nV1 a 0 1\nD1 a 0 dz\n.model dz d (is=1e-14 {card})\n")).unwrap_err().to_string();
            assert!(error.contains(&card[..card.find('=').unwrap()]), "{card}: {error}");
        }
    }

    /// A diode card of another level is another model (a diode with geometry scaling, JUNCAP200,
    /// diode_cmc): it is refused by its level, not run as the junction diode of level 1.
    #[test]
    fn diode_cards_of_other_levels_are_refused() {
        let deck = |level: &str| format!("d\nV1 a 0 0.7\nD1 a 0 dm\n.model dm d ({level} is=1e-14)\n");
        for level in [2, 3, 9, 200, 2002] {
            let error = parse(&deck(&format!("level={level}"))).unwrap_err().to_string();
            assert!(error.contains(&format!("level {level}")) && error.contains("dm"), "{level}: {error}");
        }
        for level in ["", "level=1"] {
            assert!(parse(&deck(level)).unwrap().warnings.is_empty());
        }
    }

    /// A broad breakdown (a large `nbv`) leaks below the breakdown voltage as in SPICE: the card's
    /// leakage was fitted with it. ngspice 45.2, `op`, `print i(v1)`:
    ///
    /// ```text
    /// V1 k 0 <v>
    /// D1 0 k darea area=35
    /// .model darea D (tnom=27 is=2.315E-019 n=1.009 rs=2.193E+005 bv=11.64 ibv=3.458E-007 nbv=48.9 tcv=-1e-3)
    /// .options reltol=1e-6
    /// .temp <temp>
    /// ```
    ///
    /// ngspice's current jumps by 3.7e-11 A at `-3 n vt` (78 mV at 27 C), where it goes from the
    /// junction's exponential to the breakdown's; here the jump is spread over the next `3 n vt`,
    /// and the current is ngspice's from there on.
    #[test]
    fn a_broad_breakdown_leaks_as_in_spice_below_the_breakdown_voltage() {
        let current = |v: f64, temp: f64| {
            let mut e = engine(&format!("broad\nV1 k 0 {v}\nD1 0 k darea area=35\n.model darea D (tnom=27 is=2.315E-019 n=1.009 rs=2.193E+005 bv=11.64 ibv=3.458E-007 nbv=48.9 tcv=-1e-3)\n.options reltol=1e-6\n.temp {temp}\n"));
            let x = e.op().unwrap().x;
            x[e.unknown("i(v1)").unwrap()]
        };
        for (v, want) in [(0.07, -7.00075477651e-14), (0.2, -4.09994101867e-11), (1.0, -7.77982068341e-11), (3.3, -4.76565542082e-10), (8.0, -1.94575937228e-08), (11.64, -3.45220761260e-07), (13.0, -1.00843137775e-06)] {
            assert!(close(current(v, 27.0), want, 1e-5), "{v} V at 27 C: {} against {want}", current(v, 27.0));
        }
        for (v, want) in [(0.07, -6.43273892787e-13), (1.0, -5.75769741612e-10), (3.3, -2.26719810258e-09), (8.0, -3.72829434392e-08), (11.64, -3.25983203900e-07), (13.0, -7.32101137111e-07)] {
            assert!(close(current(v, 125.0), want, 1e-5), "{v} V at 125 C: {} against {want}", current(v, 125.0));
        }
        // between -3 n vt and -6 n vt the current rises steadily from the one to the other
        let steps: Vec<f64> = (0..=40).map(|k| current(0.078 + 0.002 * k as f64, 27.0)).collect();
        assert!(steps.windows(2).all(|w| w[1] < w[0]), "{steps:?}");
    }

    /// The junctions of a bipolar transistor (base-emitter, base-collector, substrate) follow the
    /// temperature as in SPICE: their potentials with the energy gap, their capacitances with the
    /// potentials. ngspice 45.2:
    ///
    /// ```text
    /// Ve e1 0 dc 1 ac 1
    /// Q1 0 0 e1 0 qm
    /// Vc c2 0 dc 2 ac 1
    /// Q2 c2 0 0 0 qm
    /// Vb b3 0 dc -2 ac 1
    /// Q3 0 b3 0 0 qm
    /// Vf b4 0 dc 0.68 ac 1
    /// Vcc c4 0 dc 3
    /// Q4 c4 b4 0 0 qm
    /// .model qm npn (is=1e-15 bf=120 br=2 cje=1.2p vje=0.8 mje=0.4 cjc=0.6p vjc=0.7 mjc=0.35 cjs=0.9p vjs=0.65 mjs=0.3 tf=0.3n tr=8n vaf=60 <tnom>)
    /// .temp <temp>
    /// .control
    /// ac lin 1 1e6 1e6
    /// print imag(i(ve))/(2*pi*1e6) imag(i(vc))/(2*pi*1e6) imag(i(vb))/(2*pi*1e6) imag(i(vf))/(2*pi*1e6)
    /// .endc
    /// ```
    ///
    /// (the emitter junction at 1 V reverse; the collector and substrate junctions at 2 V reverse;
    /// emitter and collector junctions at 2 V reverse; the input capacitance at 0.68 V forward)
    #[test]
    fn bjt_junction_capacitances_follow_the_temperature() {
        let numbers = |card: &str, temp: f64| {
            let mut e = engine(&format!("bjt\nVe e1 0 dc 1 ac 1\nQ1 0 0 e1 0 qm\nVc c2 0 dc 2 ac 1\nQ2 c2 0 0 0 qm\nVb b3 0 dc -2 ac 1\nQ3 0 b3 0 0 qm\nVf b4 0 dc 0.68 ac 1\nVcc c4 0 dc 3\nQ4 c4 b4 0 0 qm\n.model qm npn (is=1e-15 bf=120 br=2 cje=1.2p vje=0.8 mje=0.4 cjc=0.6p vjc=0.7 mjc=0.35 cjs=0.9p vjs=0.65 mjs=0.3 tf=0.3n tr=8n vaf=60 {card})\n.temp {temp}\n"));
            let ac = e.ac(SweepKind::Lin, 1, 1e6, 1e6).unwrap();
            ["i(ve)", "i(vc)", "i(vb)", "i(vf)"].map(|name| ac.x[0][e.unknown(name).unwrap()].im / (2.0 * std::f64::consts::PI * 1e6))
        };
        for (card, temp, want) in [
            ("", -40.0, [-8.354292e-13, -9.341883e-13, -1.067545e-12, -2.152068e-12]),
            ("", 27.0, [-8.675774e-13, -9.644697e-13, -1.101107e-12, -5.537820e-12]),
            ("", 125.0, [-9.024637e-13, -9.775632e-13, -1.126614e-12, -3.347735e-10]),
            ("tnom=60", -40.0, [-8.265953e-13, -9.291244e-13, -1.059641e-12, -2.066015e-12]),
            ("tnom=60", 125.0, [-8.884421e-13, -9.728980e-13, -1.116674e-12, -6.118511e-12]),
        ] {
            let got = numbers(card, temp);
            for k in 0..4 {
                assert!(close(got[k], want[k], if k == 3 { 3e-5 } else { 2e-6 }), "{card} at {temp} C, capacitance {k}: {} against {}", got[k], want[k]);
            }
        }
    }

    /// The part of the base-collector capacitance at the external base (`xcjc`) and the rise of the forward
    /// transit time with the current and the base-collector voltage (`xtf`, `vtf`, `itf`): base and
    /// collector currents of a common-emitter stage at 1 and 10 GHz against ngspice 45.2.
    ///
    /// ```text
    /// vb b 0 dc <0.8|0.85> ac 1
    /// vc c 0 dc 2
    /// q1 c b 0 qn
    /// .model qn npn (is=1e-16 bf=100 vaf=50 tf=10p cje=100f cjc=50f rb=100 re=2 rc=20 ikf=5m ise=1e-15 <card>)
    /// .control
    /// ac dec 1 1e9 1e10
    /// print i(vb) i(vc)
    /// .endc
    /// ```
    #[test]
    fn bjt_base_collector_split_and_transit_time_follow_ngspice() {
        type Row = (&'static str, f64, [(f64, f64); 4]);
        // (card, vbe, i(vb) at 1 and 10 GHz, i(vc) at 1 and 10 GHz)
        let rows: [Row; 8] = [
            ("", 0.8, [(-2.050976e-03, -3.212582e-03), (-9.319326e-03, -2.079463e-03), (-3.707766e-02, 1.5739544e-02), (-1.466683e-03, 1.0183725e-02)]),
            ("", 0.85, [(-4.305184e-03, -3.409390e-03), (-9.626809e-03, -1.201937e-03), (-5.546562e-02, 3.4827318e-02), (-1.104647e-03, 1.2278360e-02)]),
            ("xcjc=0.5", 0.8, [(-1.972270e-03, -3.294628e-03), (-9.532833e-03, -3.364664e-03), (-3.765733e-02, 1.5207613e-02), (-1.856615e-03, 1.1722022e-02)]),
            ("xcjc=0.5", 0.85, [(-4.248907e-03, -3.586387e-03), (-9.929517e-03, -2.456837e-03), (-5.686773e-02, 3.4172648e-02), (-1.334618e-03, 1.3919199e-02)]),
            ("xtf=10 vtf=2 itf=20m", 0.8, [(-2.380981e-03, -3.512315e-03), (-9.430541e-03, -1.844580e-03), (-3.548157e-02, 1.7164594e-02), (-1.030647e-03, 9.0149956e-03)]),
            ("xtf=10 vtf=2 itf=20m", 0.85, [(-7.743138e-03, -3.387233e-03), (-9.783847e-03, -4.638271e-04), (-2.066636e-02, 3.4407805e-02), (6.3089144e-05, 4.7333817e-03)]),
            ("xtf=10 vtf=2 itf=20m xcjc=0.4", 0.8, [(-2.283587e-03, -3.625437e-03), (-9.678434e-03, -3.352673e-03), (-3.621261e-02, 1.6619526e-02), (-1.392469e-03, 1.0764022e-02)]),
            ("xtf=10 vtf=2 itf=20m xcjc=0.4", 0.85, [(-7.777217e-03, -3.616925e-03), (-9.953248e-03, -1.879897e-03), (-2.133278e-02, 3.4826011e-02), (4.8769841e-05, 6.1860674e-03)]),
        ];
        for (card, vbe, want) in rows {
            let mut e = engine(&format!("bjt\nVb b 0 dc {vbe} ac 1\nVc c 0 dc 2\nQ1 c b 0 qn\n.model qn npn (is=1e-16 bf=100 vaf=50 tf=10p cje=100f cjc=50f rb=100 re=2 rc=20 ikf=5m ise=1e-15 {card})\n"));
            assert!(e.ckt.warnings.is_empty(), "{card}: {:?}", e.ckt.warnings);
            let ac = e.ac(SweepKind::Dec, 1, 1e9, 1e10).unwrap();
            for (k, (name, point)) in [("i(vb)", 0), ("i(vb)", 1), ("i(vc)", 0), ("i(vc)", 1)].into_iter().enumerate() {
                let got = ac.x[point][e.unknown(name).unwrap()];
                let size = want[k].0.hypot(want[k].1);
                assert!((got.re - want[k].0).hypot(got.im - want[k].1) < 3e-5 * size, "{card} at {vbe} V, {name} at point {point}: {got} against {:?}", want[k]);
            }
        }
    }

    /// The parameters `rbm`, `irb`, `nk`, `iss`, `ns` and `subs` against ngspice 45.2.
    #[test]
    fn bjt_base_resistance_knee_and_substrate_follow_ngspice() {
        type Row = (&'static str, &'static str, f64, f64, f64, f64, [f64; 3]);
        // (type, card, area, vb, vs, temperature, i(vb), i(vc) and i(vs))
        let rows: [Row; 9] = [
            ("npn", "rbm=20", 1.0, 0.9, 0.00, 27.0, [-0.00028920292, -0.00987234591, 1.802553082e-12]),
            ("npn", "rbm=20 irb=50u", 1.0, 0.9, 0.00, 27.0, [-0.000306675361, -0.0102265656, 1.795468688e-12]),
            ("npn", "rbm=20 irb=50u", 3.0, 1.1, 0.00, 125.0, [-0.0148574371, -0.141825728, 1.054495147e-12]),
            ("npn", "rbm=20 nk=0.8", 1.0, 0.9, 0.00, 27.0, [-0.000469914281, -0.00487959017, 1.902408197e-12]),
            ("npn", "nkf=0.35 ikr=1m br=5", 1.0, 0.9, 0.00, -40.0, [-3.54040438e-05, -0.00271027005, 1.945794599e-12]),
            ("npn", "cjs=200f mjs=0.4 iss=1e-15 ns=1.2", 1.0, 0.85, 2.55, 27.0, [-8.32545615e-05, -0.00444371587, -8.69722017e-07]),
            ("pnp", "rbm=20 irb=50u", 1.0, -0.9, 0.00, 27.0, [0.000306675362, 0.01022656558, -8.83455027e-13]),
            ("pnp", "cjs=200f mjs=0.4 iss=1e-15 ns=1.2", 1.0, -0.85, -0.20, 125.0, [0.0004676971168, 0.0110819188, -0.000118037169]),
            ("pnp", "cjs=200f mjs=0.4 iss=1e-15 ns=1.2 subs=1", 1.0, -0.85, -2.60, 27.0, [8.325453909e-05, 0.00444024542, 4.345388761e-06]),
        ];
        for (kind, card, area, vb, vs, temp, want) in rows {
            let mut e = engine(&format!("* bjt\nVb b 0 {vb}\nVc c 0 {}\nVs s 0 {vs}\nQ1 c b 0 s qn {area}\n.model qn {kind} (is=1e-16 bf=100 vaf=50 tf=10p cje=100f cjc=50f rb=150 re=2 rc=20 ikf=5m ise=1e-15 {card})\n.temp {temp}\n.options reltol=1e-8 abstol=1e-18 vntol=1e-12\n", vb.signum() * 2.0));
            assert!(e.ckt.warnings.is_empty(), "{card}: {:?}", e.ckt.warnings);
            let x = e.op().unwrap().x;
            for (name, want) in ["i(vb)", "i(vc)", "i(vs)"].into_iter().zip(want) {
                let got = x[e.unknown(name).unwrap()];
                // (ngspice also has gmin across a substrate junction without a current)
                assert!((got - want).abs() < 3e-5 * want.abs() + 4e-12, "{kind} {card} at {vb} V, {name}: {got} against {want}");
            }
        }
    }

    /// The small-signal currents are the derivatives of the operating point, also with a base resistance that
    /// depends on the current and with a substrate junction that conducts.
    #[test]
    fn bjt_small_signal_currents_are_the_slopes_of_the_operating_point() {
        for (card, vs) in [("rbm=20", 0.0), ("rbm=20 irb=50u", 0.0), ("rbm=20 nk=0.8 var=8", 0.0), ("iss=1e-15 ns=1.2", 2.6), ("iss=1e-15 subs=-1", 0.1)] {
            for vb in [0.6, 0.8, 0.95] {
                let net = |vb: f64| format!("* bjt\nVb b 0 {vb:e} ac 1\nRb b b1 50\nVc c 0 2\nRc c c1 30\nVs s 0 {vs}\nQ1 c1 b1 0 s qn\n.model qn npn (is=1e-16 bf=100 vaf=50 rb=150 re=2 rc=20 ikf=5m ise=1e-15 {card})\n.options reltol=1e-10 abstol=1e-18 vntol=1e-14\n");
                let h = 1e-4;
                let [up, down] = [vb + h, vb - h].map(|v| engine(&net(v)).op().unwrap().x);
                let mut e = engine(&net(vb));
                let ac = e.ac(SweepKind::Lin, 1, 1.0, 1.0).unwrap();
                let slope: Vec<f64> = up.iter().zip(&down).map(|(a, b)| (a - b) / (2.0 * h)).collect();
                for name in ["i(vb)", "i(vc)", "i(vs)"] {
                    let k = e.unknown(name).unwrap();
                    let size = slope[e.unknown("i(vc)").unwrap()].abs();
                    assert!((ac.x[0][k].re - slope[k]).abs() < 2e-5 * size, "{card} at {vb} V, {name}: {} against {}", ac.x[0][k].re, slope[k]);
                }
            }
        }
        // the part of the base resistance that crowding leaves: its two forms meet, and the derivative is its slope
        let part = crate::models::crowded;
        assert!((part(0.02 - 1e-12).0 - part(0.02).0).abs() < 1e-11 && (part(0.02 - 1e-12).1 - part(0.02).1).abs() < 1e-9);
        assert!((part(0.0).0 - 1.0).abs() < 1e-15 && part(std::f64::consts::FRAC_PI_2 + 5e-6).0.abs() < 1e-8);
        for z in [0.01, 0.1, 0.7, 1.3, 1.55] {
            let slope = (part(z + 2e-5).0 - part(z - 2e-5).0) / 4e-5;
            assert!((part(z).1 - slope).abs() < 1e-8, "{z}: {} against {slope}", part(z).1);
        }
    }

    /// The excess phase delays the transport current in the analyses over frequency, as in ngspice 45.2, and is
    /// left out, with a warning, of those in time.
    #[test]
    fn bjt_excess_phase_follows_ngspice() {
        type Row = (&'static str, [(f64, f64); 4]);
        // (card, i(vb) at 1 and 10 GHz, i(vc) at 1 and 10 GHz)
        let rows: [Row; 2] = [
            ("ptf=40", [(-2.04876264e-03, -3.21830921e-03), (-9.35535878e-03, -2.08644906e-03), (-3.64428030e-02, 1.723384324e-02), (2.785014681e-03, 1.020098368e-02)]),
            ("ptf=40 xtf=10 vtf=2 itf=20m xcjc=0.5", [(-2.29833516e-03, -3.61475239e-03), (-9.68605261e-03, -3.01670944e-03), (-3.54316694e-02, 1.818443194e-02), (2.685332324e-03, 1.036865090e-02)]),
        ];
        let net = |card: &str| format!("* bjt\nVb b 0 dc 0.8 ac 1\nVc c 0 dc 2\nQ1 c b 0 qn\n.model qn npn (is=1e-16 bf=100 vaf=50 tf=10p cje=100f cjc=50f rb=100 re=2 rc=20 ikf=5m ise=1e-15 {card})\n");
        for (card, want) in rows {
            let mut e = engine(&net(card));
            assert!(e.ckt.warnings.len() == 1 && e.ckt.warnings[0].contains("ptf"), "{:?}", e.ckt.warnings);
            let ac = e.ac(SweepKind::Dec, 1, 1e9, 1e10).unwrap();
            for (k, (name, point)) in [("i(vb)", 0), ("i(vb)", 1), ("i(vc)", 0), ("i(vc)", 1)].into_iter().enumerate() {
                let got = ac.x[point][e.unknown(name).unwrap()];
                let size = want[k].0.hypot(want[k].1);
                assert!((got.re - want[k].0).hypot(got.im - want[k].1) < 3e-5 * size, "{card}, {name} at point {point}: {got} against {:?}", want[k]);
            }
            // (a batch of frequencies solves `G + j w C`, which this is not)
            let x = e.op().unwrap().x;
            assert!(e.small_signal(&x).is_none());
        }
        // the poles are those of the equations in time
        let [a, b] = ["", "ptf=40"].map(|card| {
            let mut e = engine(&net(card).replace("Vc c 0 dc 2", "Vc d 0 dc 2\nRc d c 200\nC1 c 0 0.1p"));
            let out = e.ckt.find_node("c").unwrap();
            e.pz(out, 0, "vb").unwrap()
        });
        assert!(!a.poles.is_empty());
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }

    /// The capacitances of the transistor are the derivatives of its stored charges, also with the
    /// transit time that depends on both junction voltages.
    #[test]
    fn bjt_capacitances_are_the_derivatives_of_the_charges() {
        let c = parse("bjt\nVb b 0 0.8\nVc c 0 2\nQ1 c b 0 qn\n.model qn npn (is=1e-16 bf=100 vaf=50 var=8 tf=10p tr=1n cje=100f cjc=50f ikf=5m ikr=2m xtf=10 vtf=2 itf=20m)\n").unwrap();
        let Kind::Bjt { model, area, .. } = &c.devices[c.find_device("q1").unwrap()].kind else { panic!() };
        let op = BjtOp::new(model, *area, 27.0, 27.0);
        for (vbe, vbc) in [(0.7, -1.3), (0.8, -1.2), (0.85, 0.3), (0.9, -4.0), (-0.5, -2.0)] {
            let (h, at) = (1e-6, |a: f64, b: f64| op.eval(a, b, 0.0));
            let e = at(vbe, vbc);
            let dqbe_dvbe = (at(vbe + h, vbc).qbe - at(vbe - h, vbc).qbe) / (2.0 * h);
            let dqbe_dvbc = (at(vbe, vbc + h).qbe - at(vbe, vbc - h).qbe) / (2.0 * h);
            let dqbc_dvbc = (at(vbe, vbc + h).qbc - at(vbe, vbc - h).qbc) / (2.0 * h);
            let scale = e.cbe_dvbe.abs() + e.cbc.abs();
            assert!((e.cbe_dvbe - dqbe_dvbe).abs() < 1e-6 * scale, "({vbe}, {vbc}): {} against {dqbe_dvbe}", e.cbe_dvbe);
            assert!((e.cbe_dvbc - dqbe_dvbc).abs() < 1e-6 * scale, "({vbe}, {vbc}): {} against {dqbe_dvbc}", e.cbe_dvbc);
            assert!((e.cbc - dqbc_dvbc).abs() < 1e-6 * scale, "({vbe}, {vbc}): {} against {dqbc_dvbc}", e.cbc);
        }
    }

    /// What a resistor (fed with 1 mA), a capacitor (from its admittance at 1 MHz) or an inductor
    /// (from its impedance) is worth at a temperature.
    fn passive_value(lines: &str, kind: char, temp: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * 1e6;
        let source = match kind {
            'r' => "I1 0 a dc 1m",
            'c' => "V1 a 0 dc 0 ac 1",
            _ => "I1 0 a dc 0 ac 1",
        };
        let mut e = engine(&format!("passive\n{source}\n{lines}\n.temp {temp}\n"));
        assert!(e.ckt.warnings.is_empty(), "{lines}: {:?}", e.ckt.warnings);
        match kind {
            'r' => e.op().unwrap().x[e.unknown("v(a)").unwrap()] * 1e3,
            'c' => -e.ac(SweepKind::Lin, 1, 1e6, 1e6).unwrap().x[0][e.unknown("i(v1)").unwrap()].im / w,
            _ => e.ac(SweepKind::Lin, 1, 1e6, 1e6).unwrap().x[0][e.unknown("v(a)").unwrap()].im / w,
        }
    }

    /// The temperature laws, multipliers and models of resistor, capacitor and inductor lines against
    /// ngspice 45.2 at -40, 27 and 125 degrees C. Each line stands in
    ///
    /// ```text
    /// I1 0 a dc 1m          (resistor; `op`, `print v(a)`)
    /// V1 a 0 dc 0 ac 1      (capacitor; `ac lin 1 1e6 1e6`, `print imag(i(v1))/(-2*pi*1e6)`)
    /// I1 0 a dc 0 ac 1      (inductor; `ac lin 1 1e6 1e6`, `print imag(v(a))/(2*pi*1e6)`)
    /// <the line or lines>
    /// .temp <temp>
    /// ```
    ///
    /// and the numbers are ngspice's (they are those of its manual's equations: `r (1 + tc1 dT + tc2
    /// dT^2)`, `r 1.01^(tce dT)`, `r scale / m`, `rsh (l - 2 short) / (w - 2 narrow)`, `c scale m`,
    /// `l scale / m`).
    #[test]
    fn passive_lines_follow_ngspice_over_temperature() {
        let rp = ".model rp r (rsh=200 narrow=0.1u short=0.2u tc1=1e-3)\n";
        for (lines, kind, want) in [
            ("R1 a 0 1k tc1=2e-3 tc2=1e-5".into(), 'r', [9.1089000000e+02, 1.0000000000e+03, 1.2920400000e+03]),
            ("R1 a 0 1k tce=0.3".into(), 'r', [8.1872940205e+02, 1.0000000000e+03, 1.3398259629e+03]),
            ("R1 a 0 1k tc1=1e-3 tc2=1e-5 tce=0.2".into(), 'r', [8.7517235627e+02, 1.0000000000e+03, 1.2153431741e+03]),
            ("R1 a 0 1k m=4 scale=2".into(), 'r', [5.0000000000e+02, 5.0000000000e+02, 5.0000000000e+02]),
            ("R1 a 0 1k tc=1e-3, 1e-5".into(), 'r', [9.7789000000e+02, 1.0000000000e+03, 1.1940400000e+03]),
            ("R1 a 0 1k tc=1e-3".into(), 'r', [9.3300000000e+02, 1.0000000000e+03, 1.0980000000e+03]),
            ("R1 a 0 1k tc1=1e-2 dtemp=10".into(), 'r', [4.3000000000e+02, 1.1000000000e+03, 2.0800000000e+03]),
            ("R1 a 0 1k tc1=1e-2 temp=77".into(), 'r', [1.5000000000e+03, 1.5000000000e+03, 1.5000000000e+03]),
            (format!("{rp}R1 a 0 rp l=20u w=2u"), 'r', [2.0318666667e+03, 2.1777777778e+03, 2.3912000000e+03]),
            (format!("{rp}R1 a 0 rp l=20u w=2u tc1=2e-3"), 'r', [1.8859555556e+03, 2.1777777778e+03, 2.6046222222e+03]),
            (format!("{rp}R1 a 0 rp l=20u w=2u m=2 scale=3"), 'r', [3.0478000000e+03, 3.2666666667e+03, 3.5868000000e+03]),
            (format!("{rp}R1 a 0 3k rp l=20u w=2u"), 'r', [2.7990000000e+03, 3.0000000000e+03, 3.2940000000e+03]),
            (format!("{rp}R1 a 0 rp 3k"), 'r', [2.7990000000e+03, 3.0000000000e+03, 3.2940000000e+03]),
            (".model rp r (rsh=200 tc1=1e-3 tc2=1e-5 tnom=50)\nR1 a 0 rp l=20u w=2u".into(), 'r', [1.9820000000e+03, 1.9645800000e+03, 2.2625000000e+03]),
            (".model rp r (rsh=200 tce=0.1)\nR1 a 0 rp l=20u w=2u".into(), 'r', [1.8710129409e+03, 2.0000000000e+03, 2.2048520804e+03]),
            (".model rp r (res=5k tc1=1e-3)\nR1 a 0 rp".into(), 'r', [4.6650000000e+03, 5.0000000000e+03, 5.4900000000e+03]),
            (".model rp r (rsh=200 defw=4u)\nR1 a 0 rp l=20u".into(), 'r', [1.0000000000e+03, 1.0000000000e+03, 1.0000000000e+03]),
            ("R1 a 0 r='1k*(1+0.1*v(a))' tc1=1e-3 tc2=1e-5".into(), 'r', [1.0838816157e+03, 1.1111110000e+03, 1.3559452916e+03]),
            ("C1 a 0 1p tc1=1e-3 tc2=2e-6".into(), 'c', [9.4197800000e-13, 1.0000000000e-12, 1.1172080000e-12]),
            ("C1 a 0 1p m=3 scale=2".into(), 'c', [6.0000000000e-12, 6.0000000000e-12, 6.0000000000e-12]),
            ("C1 a 0 1p tc1=1e-3 dtemp=20".into(), 'c', [9.5300000000e-13, 1.0200000000e-12, 1.1180000000e-12]),
            ("C1 a 0 1p tc1=1e-3 temp=77".into(), 'c', [1.0500000000e-12, 1.0500000000e-12, 1.0500000000e-12]),
            (".model cm c (cj=1e-3 cjsw=1e-10 tc1=5e-4 tnom=50)\nC1 a 0 cm l=10u w=8u dtemp=10".into(), 'c', [8.0256000000e-14, 8.3056600000e-14, 8.7153000000e-14]),
            ("L1 a 0 1u tc1=1e-3 tc2=1e-5".into(), 'l', [9.7789000000e-07, 1.0000000000e-06, 1.1940400000e-06]),
            ("L1 a 0 1u m=4 scale=2".into(), 'l', [5.0000000000e-07, 5.0000000000e-07, 5.0000000000e-07]),
            ("L1 a 0 1u tc1=1e-3 dtemp=20".into(), 'l', [9.5300000000e-07, 1.0200000000e-06, 1.1180000000e-06]),
            ("L1 a 0 1u tc1=1e-3 temp=77".into(), 'l', [1.0500000000e-06, 1.0500000000e-06, 1.0500000000e-06]),
        ] {
            for (temp, want) in [-40.0, 27.0, 125.0].into_iter().zip(want) {
                let got = passive_value(&lines, kind, temp);
                assert!(close(got, want, 2e-6), "{lines} at {temp} C: {got} against {want}");
            }
        }
    }

    /// What a resistor, capacitor or inductor line says and the simulator does not use is reported
    /// by name, and so are parameters of a resistor model.
    #[test]
    fn unused_parameters_of_passive_lines_are_reported() {
        let c = parse("unused\nI1 0 a dc 1m\nR1 a 0 1k foo=3 1e-5\nC1 a 0 1p noisy=0\nL1 a b 1u tc=1e-3 nt=3\nR2 b 0 rp l=10u\n.model rp r (rsh=100 kf=1e-20 zz=2)\nR3 a 0 r='1k*(1+v(a))' ac=3\n").unwrap();
        for (element, word) in [("r1", "foo"), ("r1", "1e-5"), ("c1", "noisy"), ("l1", "tc"), ("l1", "nt"), ("rp", "kf"), ("rp", "zz"), ("r3", "ac")] {
            assert!(c.warnings.iter().any(|w| w.contains(element) && w.contains(word)), "{element} {word}: {:?}", c.warnings);
        }
        assert_eq!(c.warnings.len(), 8, "{:?}", c.warnings);
        // a model without a resistance for the line is refused, and the message names the model
        let error = parse("none\nI1 0 a dc 1m\nR1 a 0 rp\n.model rp r (tc1=1e-3)\n").unwrap_err().to_string();
        assert!(error.contains("model rp"), "{error}");
    }

    /// The thermal noise of a resistor is Nyquist's at the resistor's own temperature (`temp`,
    /// `dtemp`), and none with `noisy=0` (or `noise=0`). In the divider
    ///
    /// ```text
    /// V1 in 0 dc 1 ac 1
    /// R1 in out 1k <parameters>
    /// R2 out 0 1k
    /// ```
    ///
    /// each resistor adds `4 k T / R (R1 R2 / (R1 + R2))^2` to the output: 4.1440e-18 V^2/Hz at 27 C.
    /// (ngspice 45.2 gives 4.1440165328e-18, 5.5246650528e-18 with `dtemp=100` and no contribution
    /// with `noisy=0`; with `ac=3k` it too keeps the density of the 1 kohm of the operating point,
    /// 9.3240371988e-18 through the divider of the small-signal resistance.)
    #[test]
    fn resistor_noise_follows_its_own_temperature_and_switch() {
        let run = |parameters: &str| noise(&format!("divider\nV1 in 0 dc 1 ac 1\nR1 in out 1k {parameters}\nR2 out 0 1k\n"), "v1", 1e3, 1e3);
        let nyquist = |kelvin: f64, r: f64, z: f64| 4.0 * BOLTZMANN * kelvin / r * z * z;
        let r = run("");
        assert!(close(part(&r, "r1", "thermal")[0], nyquist(300.15, 1e3, 500.0), 1e-12) && close(part(&r, "r1", "thermal")[0], 4.1440165328e-18, 1e-5));
        for parameters in ["temp=127", "dtemp=100"] {
            let r = run(parameters);
            assert!(close(part(&r, "r1", "thermal")[0], nyquist(400.15, 1e3, 500.0), 1e-12), "{parameters}");
            assert!(close(part(&r, "r2", "thermal")[0], nyquist(300.15, 1e3, 500.0), 1e-12), "{parameters}");
        }
        // a temperature coefficient moves the resistance and the temperature of the noise together
        let r = run("tc1=1e-3 temp=127");
        let z = 1100.0 * 1000.0 / 2100.0;
        assert!(close(part(&r, "r1", "thermal")[0], nyquist(400.15, 1100.0, z), 1e-12));
        for parameters in ["noisy=0", "noise=0"] {
            let r = run(parameters);
            assert!(!r.contributions.iter().any(|(d, _, _)| d == "r1"), "{parameters}");
            assert!(close(r.output[0], nyquist(300.15, 1e3, 500.0), 1e-12), "{parameters}");
        }
        let r = run("noisy=1");
        assert!(close(part(&r, "r1", "thermal")[0], nyquist(300.15, 1e3, 500.0), 1e-12));
        let r = run("ac=3k");
        assert!(close(part(&r, "r1", "thermal")[0], nyquist(300.15, 1e3, 750.0), 1e-12) && close(part(&r, "r1", "thermal")[0], 9.3240371988e-18, 1e-5));
    }

    /// A resistor written as a formula of a voltage is a resistor: it makes Nyquist's noise of the
    /// conductance it has at the operating point, `4 k T / R(v)`. Without bias the 10 kohm below
    /// give `4 k T R` at the output and `k T / C` over all frequencies; with 1 V across the divider
    /// the resistor carries `v1 = 0.50625 V` (from `v1 = (1 - v1) (1 + 0.05 v1)`), is `R(v1)` for its
    /// noise and `R0 (1 + 0.05 v1)^2` for small signals.
    #[test]
    fn a_resistor_given_by_a_formula_makes_thermal_noise() {
        let kt4 = 4.0 * BOLTZMANN * 300.15;
        let r = noise("formula\nV1 in 0 dc 0 ac 1\nR1 in out r='10k*(1+0.05*v(in,out))'\nC1 out 0 1p\n", "v1", 1e3, 1e3);
        assert!(close(part(&r, "r1", "thermal")[0], kt4 * 1e4, 1e-6), "{}", part(&r, "r1", "thermal")[0]);
        let mut e = engine("formula\nV1 in 0 dc 0 ac 1\nR1 in out r='10k*(1+0.05*v(in,out))'\nC1 out 0 1p\n");
        let out = e.ckt.find_node("out").unwrap();
        let wide = e.noise(out, 0, "v1", SweepKind::Dec, 40, 1e3, 1e12).unwrap();
        let total: f64 = wide.freqs.windows(2).zip(wide.output.windows(2)).map(|(f, s)| 0.5 * (s[0] + s[1]) * (f[1] - f[0])).sum();
        assert!(close(total, BOLTZMANN * 300.15 / 1e-12, 2e-2), "{total}");
        // with bias, and written the other way round
        for formula in ["10k*(1+0.05*v(in,out))", "10k*(1-0.05*v(out,in))"] {
            let r = noise(&format!("formula\nV1 in 0 dc 1 ac 1\nR1 in out r='{formula}'\nR2 out 0 10k\n"), "v1", 1e3, 1e3);
            let v1 = (-1.95 + (1.95f64 * 1.95 + 0.2).sqrt()) / 0.1;
            let z = 1.0 / (1.0 / (1e4 * (1.0 + 0.05 * v1).powi(2)) + 1e-4);
            assert!(close(part(&r, "r1", "thermal")[0], kt4 / (1e4 * (1.0 + 0.05 * v1)) * z * z, 1e-6), "{formula}: {}", part(&r, "r1", "thermal")[0]);
        }
        // its own temperature and its switch, as for a plain resistor
        let r = noise("formula\nV1 in 0 dc 0 ac 1\nR1 in out r='10k*(1+0.05*v(in,out))' dtemp=100\nC1 out 0 1p\n", "v1", 1e3, 1e3);
        assert!(close(part(&r, "r1", "thermal")[0], 4.0 * BOLTZMANN * 400.15 * 1e4, 1e-6));
        let r = noise("formula\nV1 in 0 dc 0 ac 1\nR1 in out r='10k*(1+0.05*v(in,out))' noisy=0\nR2 out 0 10k\n", "v1", 1e3, 1e3);
        assert!(!r.contributions.iter().any(|(d, _, _)| d == "r1"));
    }

    /// Instants at which the unknown `name` of a transient passes `level` (linear interpolation).
    fn passes(e: &Engine, r: &crate::analysis::TranResult, name: &str, level: f64) -> Vec<f64> {
        let i = e.unknown(name).unwrap();
        let steps = r.time.windows(2).zip(r.x.windows(2)).filter(|(_, x)| (x[0][i] < level) != (x[1][i] < level));
        steps.map(|(t, x)| t[0] + (level - x[0][i]) * (t[1] - t[0]) / (x[1][i] - x[0][i])).collect()
    }

    /// The noise of a switch belongs to the state it had in a step, not to that after it: the held samples of
    /// a track-and-hold (`R` into `C`, tracking for half of the period `T`) have the one-sided spectrum
    /// `(2 T kT/C) (1 - r^2) / |1 - r exp(-j w T)|^2`, `r = exp(-T / 2 R C)`, however few steps the orbit has.
    /// (The clock falls within one step; counting that step as on for the charge and as off for the noise
    /// took `2 h / RC` off the spectrum, 0.5 % here.)
    #[test]
    fn a_sampling_switch_has_the_noise_of_its_state_in_each_step() {
        use crate::conversion::{Conversion, NoiseMethod, Probe, Sample};
        let (r, c, period) = (2e5, 1e-12, 1e-6);
        let mut e = engine("sampler\nVin in 0 0\nVck ck 0 pulse(0 1 0 0.1n 0.1n 499.9n 1u)\nS1 in out ck 0 sw\nC1 out 0 1p\n.model sw sw (ron=200k roff=1e12 vt=0.5 vh=0.1)\n");
        let out = e.ckt.find_node("out").unwrap();
        let orbit = crate::periodic::PssOptions { period: Some(period), steps: 2000, ..Default::default() };
        let t = e.conversion(&orbit, &Conversion { probe: Probe::Noise { out, reference: 0, input: "vin".into(), method: NoiseMethod::Time, sample: Some(Sample::Phase(0.75)), flicker_band: None }, sidebands: 0, output_band: 0, kind: SweepKind::Lin, points: 3, fstart: 1e3, fstop: 4.9e5 }).unwrap();
        let rho = (-0.5 * period / (r * c)).exp();
        for (f, s) in t.sweep.iter().zip(t.signal("onoise").unwrap()) {
            let w = 2.0 * std::f64::consts::PI * f * period;
            let want = 2.0 * period * BOLTZMANN * 300.15 / c * (1.0 - rho * rho) / (1.0 - 2.0 * rho * w.cos() + rho * rho);
            assert!(close(*s, want, 2e-4), "{f} Hz: {s} against {want}");
        }
    }

    /// The switch example of the ngspice manual ("Switch test": `vt=1 vh=0.2 ron=1 roff=10k`, and its
    /// current-controlled switch with `it=1m ih=0.2m`). By the definition of the model a switch closes
    /// when its control passes vt + vh = 1.2 V and opens when it falls below vt - vh = 0.8 V. `v1` (0 to
    /// 2 V in 2 ms and back in 2 ms) is there at 1.2 and 3.2 ms; `v2` (0.9 V to 2 V in 2 ms, then to
    /// 0.4 V in 2 ms) at 2 ms x 0.3 / 1.1 = 0.54545 ms and at 2 ms + 1.2 V / (0.8 V/ms) = 3.5 ms. `s2`
    /// and `s3` start with their control inside the window, `s2` open and `s3` (`on`) closed, so `s3`
    /// only opens, at 3.5 ms. The current of `vm3` is that of `i3` (0 to 2 mA and back): 1.2 mA at
    /// 1.2 ms, 0.8 mA at 3.2 ms. A closed switch leaves 2 V x 1 / 10001 across it, an open one 1 V.
    #[test]
    fn switches_with_hysteresis_turn_at_their_thresholds() {
        let mut e = engine(
            "manual\nv1 1 0 dc 0 pwl(0 0 2e-3 2 4e-3 0)\nv2 2 0 dc 0 pwl(0 0.9 2e-3 2 4e-3 0.4)\nv4 4 0 dc 2\n\
             r10 4 10 10k\nr20 4 20 10k\nr30 4 30 10k\ns1 10 0 1 0 switch1 OFF\ns2 20 0 2 0 switch1 OFF\ns3 30 0 2 0 switch1 ON\n\
             i3 3 0 dc 0 pwl(0 0 2e-3 2m 4e-3 0)\nr3 3 33 10k\nvm3 0 33 dc 0\nr40 4 40 10k\nw1 40 0 vm3 wswitch1 off\n\
             .model switch1 sw vt=1 vh=0.2 ron=1 roff=10k\n.model wswitch1 csw it=1m ih=0.2m ron=1 roff=10k\n",
        );
        assert!(e.ckt.warnings.is_empty(), "{:?}", e.ckt.warnings);
        let r = e.tran(2e-6, 5e-3, 0.0, None, false).unwrap();
        let (open, closed) = (1.0, 2.0 / 10001.0);
        let cases: [(&str, f64, &[f64]); 4] = [("v(10)", open, &[1.2e-3, 3.2e-3]), ("v(20)", open, &[2e-3 * 0.3 / 1.1, 3.5e-3]), ("v(30)", closed, &[3.5e-3]), ("v(40)", open, &[1.2e-3, 3.2e-3])];
        for (node, first, turns) in cases {
            assert!(close(r.x[0][e.unknown(node).unwrap()], first, 1e-9), "{node} at the start");
            let got = passes(&e, &r, node, 0.5);
            // (within one of the 2 us steps)
            assert!(got.len() == turns.len() && got.iter().zip(turns).all(|(g, w)| (g - w).abs() < 2e-6), "{node}: {got:?}, expected {turns:?}");
        }
    }

    /// The state of a switch with hysteresis in an operating point, as ngspice 45.2 gives it: outside
    /// the window it follows its control whatever its line says, inside it is in the state of its line.
    ///
    ///   vc c 0 <0.5|1.0|1.5>
    ///   v4 4 0 2
    ///   r10 4 10 10k
    ///   s1 10 0 c 0 sw1 <OFF|ON|>
    ///   .model sw1 sw vt=1 vh=0.2 ron=1 roff=10k
    ///   .op                      -> v(10) = 1.000000e+00 (open) or 1.999800e-04 (closed)
    #[test]
    fn a_switch_follows_its_control_in_the_operating_point() {
        let (open, closed) = (1.0, 1.9998e-4);
        for (control, states) in [(0.5, [open, open, open]), (1.0, [open, closed, open]), (1.5, [closed, closed, closed])] {
            for (word, want) in ["OFF", "ON", ""].into_iter().zip(states) {
                let mut e = engine(&format!("state\nvc c 0 {control}\nv4 4 0 2\nr10 4 10 10k\ns1 10 0 c 0 sw1 {word}\n.model sw1 sw vt=1 vh=0.2 ron=1 roff=10k\n"));
                let x = e.op().unwrap().x;
                assert!(close(x[e.unknown("v(10)").unwrap()], want, 1e-6), "control {control} V, {word:?}");
            }
        }
    }

    /// A relaxation oscillator: a capacitor charged through R1 and discharged by a switch that senses
    /// the capacitor's own voltage. The switch has no state that agrees with itself (open, the node
    /// rises above vt + vh; closed, it falls below vt - vh): the transient starts it open, runs to the
    /// end and oscillates between 1.5 V and 3.5 V with the period of the two exponentials,
    ///   charge:    Roff' C ln((Voff - 1.5) / (Voff - 3.5)),  Voff = 5 (Roff + R2) / (R1 + Roff + R2),  Roff' = R1 || (Roff + R2)
    ///   discharge: Ron' C ln((3.5 - Von) / (1.5 - Von)),     Von = 5 (Ron + R2) / (R1 + Ron + R2),    Ron' = R1 || (Ron + R2)
    /// (855.976 us). An operating-point analysis of it has no answer and says which switch is the reason.
    #[test]
    fn a_relaxation_oscillator_on_a_switch_runs_at_its_period() {
        let net = "oscillator\nVdd vdd 0 5\nR1 vdd x 10k\nC1 x 0 100n\nS1 x y x 0 swo\nR2 y 0 100\n.model swo sw (vt=2.5 vh=1 ron=1 roff=1e9)\n";
        let (r1, r2, c, ron, roff) = (1e4, 100.0, 100e-9, 1.0, 1e9);
        let state = |r: f64| (5.0 * (r + r2) / (r1 + r + r2), r1 * (r + r2) / (r1 + r + r2));
        let ((voff, rc), (von, rd)) = (state(roff), state(ron));
        let period = rc * c * ((voff - 1.5) / (voff - 3.5)).ln() + rd * c * ((3.5 - von) / (1.5 - von)).ln();
        assert!(close(period, 855.976e-6, 1e-6));
        let mut e = engine(net);
        let r = e.tran(1e-6, 5e-3, 0.0, None, false).unwrap();
        let x = e.unknown("v(x)").unwrap();
        let up: Vec<f64> = r.time.windows(2).zip(r.x.windows(2)).filter(|(_, v)| v[0][x] < 2.5 && v[1][x] >= 2.5).map(|(t, v)| t[0] + (2.5 - v[0][x]) * (t[1] - t[0]) / (v[1][x] - v[0][x])).collect();
        assert!(up.len() >= 5, "{up:?}");
        let mean = (up[up.len() - 1] - up[1]) / (up.len() - 2) as f64;
        assert!(close(mean, period, 1e-3), "period {mean} s, expected {period} s");
        let late = r.time.iter().zip(&r.x).filter(|(t, _)| **t > 1e-3).map(|(_, v)| v[x]);
        let (low, high) = late.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        assert!((high - 3.5).abs() < 2e-3 && (low - 1.5).abs() < 2e-3, "between {low} V and {high} V");
        let refusal = engine(net).op().unwrap_err().to_string();
        assert!(refusal.contains("the switch s1 has no state"), "{refusal}");
    }

    /// A capacitor that is switched between a source and a second capacitor, and floats in the dead time of the
    /// two clocks, hands over its charge: `C1` at `V` and an equal `C2` at `v` end at `(V + v) / 2`, so the
    /// output is V/2, 3V/4 and 7V/8 after one, two and three transfers, whatever the switches and the clocks
    /// do in between (`exp(-t/RC)` is below 1e-9 in a half period). The clocks are sines, whose curved
    /// approach to a threshold a straight line does not meet, and the islands jump when a switch lets go: steps
    /// cut ever shorter in front of a threshold, or judged by a prediction across such a jump, ended the
    /// analysis with a singular matrix.
    #[test]
    fn a_flying_capacitor_shares_its_charge() {
        for (period, step) in [(4e-6, 0.4e-6), (4e-6, 0.12e-6), (1e-6, 0.1e-6), (1e-6, 0.03e-6)] {
            for (roff, reltol) in [("1g", 1e-3), ("1g", 1e-5), ("1t", 1e-3), ("1t", 1e-4)] {
                let mut e = engine(&format!(
                    "doubler\nV1 in 0 1\nVc c 0 sin(0 1 {})\nS1 in a c 0 sw\nS2 b 0 c 0 sw\nS3 b 0 0 c sw\nS4 a out 0 c sw\n\
                     C1 a b 100p ic=0\nC2 out 0 100p ic=0\n.model sw sw (ron=100 roff={roff} vt=0.2 vh=0.1)\n.options reltol={reltol}\n",
                    1.0 / period
                ));
                let r = e.tran(step, 3.0 * period, 0.0, None, true).unwrap_or_else(|err| panic!("{period} s, roff {roff}, reltol {reltol}: {err}"));
                let out = e.unknown("v(out)").unwrap();
                for (k, want) in [0.5, 0.75, 0.875].into_iter().enumerate() {
                    // (at the end of the period the switches of the transfer are open again)
                    let at = r.time.iter().position(|t| *t >= (k as f64 + 0.999) * period).unwrap();
                    assert!((r.x[at][out] - want).abs() < 1e-3, "{period} s, roff {roff}, transfer {}: {} V", k + 1, r.x[at][out]);
                }
            }
        }
    }

    /// A start from initial conditions (`uic`) has no solution at time zero. As in ngspice 45.2 a switch takes
    /// the state of its line and then, in the first step, that of its control: closed at 1.5 V over a
    /// threshold of 1.2 V, open at -5 V under one of -0.8 V (which the 0 V of an unsolved node would pass).
    ///
    ///   vc c 0 1.5
    ///   vd d 0 -5
    ///   v4 4 0 2
    ///   r10 4 10 10k
    ///   s1 10 0 c 0 sw1
    ///   r20 4 20 10k
    ///   s2 20 0 d 0 sw2
    ///   .model sw1 sw vt=1 vh=0.2 ron=1 roff=10k
    ///   .model sw2 sw vt=-1 vh=0.2 ron=1 roff=10k
    ///   .tran 1u 10u uic         -> v(10) = 1.999800e-04, v(20) = 1.000000e+00 from the first step on
    #[test]
    fn a_switch_follows_its_control_from_the_first_step_of_uic() {
        let mut e = engine("start\nvc c 0 1.5\nvd d 0 -5\nv4 4 0 2\nr10 4 10 10k\ns1 10 0 c 0 sw1\nr20 4 20 10k\ns2 20 0 d 0 sw2\n.model sw1 sw vt=1 vh=0.2 ron=1 roff=10k\n.model sw2 sw vt=-1 vh=0.2 ron=1 roff=10k\n");
        let r = e.tran(1e-6, 1e-5, 0.0, None, true).unwrap();
        let (closed, open) = (e.unknown("v(10)").unwrap(), e.unknown("v(20)").unwrap());
        for (t, x) in r.time.iter().zip(&r.x).skip(1) {
            assert!(close(x[closed], 1.9998e-4, 1e-6) && close(x[open], 1.0, 1e-6), "{t} s: {} V and {} V", x[closed], x[open]);
        }
    }

    /// A switch that opens under an inductor's current, and a second one, controlled by its own voltage, that
    /// has to take the current over at the same instant (the freewheeling path of a converter). The inductor
    /// (100 uH) carries 12 V / (10 ohm + 1 mohm) through the first switch, which opens when its control
    /// falls below vt - vh = 0.4 V, at 5.003 us. The node then goes negative, the second switch (on below
    /// -10 mV) closes, and the current decays through it and the load: `I exp(-(t - 5.003 us) (R + ron) / L)`.
    /// A second switch that closed one time step late would leave the current to its off resistance for
    /// that step: megavolts on the node and part of the current lost.
    #[test]
    fn a_freewheeling_switch_takes_over_the_inductor_current() {
        let mut e = engine(
            "freewheel\nV1 in 0 12\nVc c 0 pwl(0 1 5u 1 5.005u 0)\nS1 in sw c 0 main\nS2 0 sw 0 sw free\nL1 sw out 100u\nR1 out 0 10\n\
             .model main sw (ron=1m roff=1e9 vt=0.5 vh=0.1)\n.model free sw (ron=1m roff=1e6 vh=10m)\n",
        );
        let r = e.tran(0.1e-6, 15e-6, 0.0, None, false).unwrap();
        let (il, sw) = (e.unknown("i(l1)").unwrap(), e.unknown("v(sw)").unwrap());
        let start = 12.0 / 10.001;
        assert!(close(r.x[0][il], start, 1e-9));
        let lowest = r.x.iter().map(|x| x[sw]).fold(f64::INFINITY, f64::min);
        assert!(lowest > -0.1, "v(sw) falls to {lowest} V");
        for (t, x) in r.time.iter().zip(&r.x).filter(|(t, _)| **t > 5.1e-6) {
            let want = start * (-(t - 5.003e-6) * 10.001 / 100e-6).exp();
            assert!(close(x[il], want, 1e-3), "i(l1) = {} A at {t} s, expected {want} A", x[il]);
        }
    }

    /// A switch without hysteresis is a smooth step of the logarithm of its conductance, of half-width
    /// 1 mV (`vh=0`) or |vh| (negative `vh`; a current-controlled one: |ih|) about the threshold:
    /// `ln g = ln goff + (ln gon - ln goff) (1/2 + 3x/4 - x^3/4)`, `x = (control - vt) / width` within
    /// -1 and 1. With ron = 1 ohm and roff = 1 Mohm the resistance at x = -1, -1/2, 0, 1/2, 1 is
    /// 1e6, 1e6^(1 - 0.15625), 1e3, 1e6^0.15625 and 1 ohm; under 1 kohm from 2 V it leaves 2 R / (1k + R).
    #[test]
    fn a_switch_without_hysteresis_is_a_smooth_step() {
        let steps = [(-1.0, 1e6), (-0.5, 1e6f64.powf(0.84375)), (0.0, 1e3), (0.5, 1e6f64.powf(0.15625)), (1.0, 1.0), (40.0, 1.0), (-40.0, 1e6)];
        for (card, width) in [("sw vt=0.5 vh=0", 1e-3), ("sw vt=0.5", 1e-3), ("sw vt=0.5 vh=-0.1", 0.1)] {
            for (x, r) in steps {
                let mut e = engine(&format!("smooth\nvc c 0 {}\nv4 4 0 2\nr10 4 10 1k\ns1 10 0 c 0 sw1\n.model sw1 {card} ron=1 roff=1e6\n", 0.5 + x * width));
                let got = e.op().unwrap().x[e.unknown("v(10)").unwrap()];
                assert!(close(got, 2.0 * r / (1e3 + r), 1e-9), "{card}, x = {x}: {got}");
            }
        }
        for (x, r) in steps {
            let mut e = engine(&format!("smooth\nic 0 c {}\nvm c 0 0\nv4 4 0 2\nr10 4 10 1k\nw1 10 0 vm sw1\n.model sw1 csw it=1m ih=-0.2m ron=1 roff=1e6\n", 1e-3 + x * 0.2e-3));
            let got = e.op().unwrap().x[e.unknown("v(10)").unwrap()];
            assert!(close(got, 2.0 * r / (1e3 + r), 1e-9), "current-controlled, x = {x}: {got}");
        }
    }

    /// A switch without hysteresis that closes onto a capacitor, its transition of 2 ns fifty times shorter
    /// than the steps before it. The conductance of the test above is integrated by Simpson's rule:
    /// `v = 1 - exp(-(integral of g) / C)`. The transition was crossed in one step whatever `reltol` was,
    /// 7.7 mV off: the step was judged by its difference to the long ones before it.
    #[test]
    fn the_transition_of_a_smooth_switch_is_resolved() {
        let (ron, roff, c, width, slope) = (100.0f64, 1e12f64, 1e-9, 1e-3, 1e6);
        let g = |x: f64| ((1.0 / roff).ln() + (roff / ron).ln() * (0.5 + 0.75 * x - 0.25 * x.powi(3))).exp();
        let n = 2000;
        let sum: f64 = (0..=n).map(|k| g(2.0 * k as f64 / n as f64 - 1.0) * if k == 0 || k == n { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 }).sum();
        let (closed, passed) = (0.501e-6, sum * 2.0 / (3.0 * n as f64) * width / slope / c);
        for (step, reltol, bound) in [(1e-7, 1e-3, 4e-3), (1e-7, 1e-4, 1.2e-3), (1e-7, 1e-6, 1.5e-4), (1e-8, 1e-6, 1.5e-4)] {
            let mut e = engine(&format!(
                "switch into rc\nV1 in 0 1\nVc c 0 pwl(0 0 1u 1 3u 1)\nS1 in out c 0 sw\nC1 out 0 1n ic=0\n\
                 .model sw sw (ron=100 roff=1e12 vt=0.5 vh=-1m)\n.options reltol={reltol}\n"
            ));
            let r = e.tran(step, 2e-6, 0.0, None, true).unwrap();
            let out = e.unknown("v(out)").unwrap();
            let worst = r.time.iter().zip(&r.x).filter(|(t, _)| **t >= closed).map(|(t, x)| (x[out] - 1.0 + (-passed - (t - closed) / (ron * c)).exp()).abs()).fold(0.0, f64::max);
            assert!(worst < bound, "steps of {step} s, reltol {reltol}: {worst} V off");
        }
    }

    /// What the reader refuses of a current-controlled switch: a model of the wrong kind, an element
    /// that is not a voltage source as its control.
    #[test]
    fn a_current_controlled_switch_needs_its_model_and_a_voltage_source() {
        let net = |model: &str, control: &str| format!("w\nv1 a 0 1\nr1 a b 1k\nvm b 0 0\nr2 a c 1k\nw1 c 0 {control} m1\n.model m1 {model}\n");
        assert!(parse(&net("csw it=1m", "vm")).is_ok());
        let e = parse(&net("sw vt=1", "vm")).unwrap_err().to_string();
        assert!(e.contains("current-controlled switch"), "{e}");
        let e = parse(&net("csw it=1m", "r1")).unwrap_err().to_string();
        assert!(e.contains("must be a voltage source"), "{e}");
        // (the same letter is a lossy line in HSPICE)
        let e = parse("line\nv1 b 0 1\nw1 b 0 c 0 n=1 rlgcmodel=w1 l=1\nr1 c 0 50\n.model w1 w modeltype=rlgc lo=250n co=100p ro=1\n").unwrap_err().to_string();
        assert!(e.contains("lossy transmission line (element type 'w'"), "{e}");
    }

    /// `temper` in a parameter expression is the circuit temperature in degrees C (ngspice manual, the
    /// `.param` line; HSPICE the same), wherever the file sets it. A resistor of
    /// `1k (1 + 0.001 (temper - 27))` across 1 V, against the closed form and ngspice 45.2:
    ///
    /// ```text
    /// v1 a 0 1
    /// r1 a 0 r='1k*(1+0.001*(temper-27))'
    /// .param rr='2k*(1+0.001*(temper-27))'
    /// v2 b 0 1
    /// r2 b 0 {rr}
    /// .temp 127                 i(v1) = -9.09091e-04, i(v2) = -4.54545e-04
    /// (.options temp=-40        i(v1) = -1.07181e-03)
    /// (.param tc=85, .temp {tc} i(v1) = -9.45180e-04)
    /// (.param temper=50 beside .temp 127: i(v1) = -9.09091e-04, the circuit temperature stands)
    /// ```
    #[test]
    fn temper_is_the_circuit_temperature_in_parameter_expressions() {
        let current = |lines: &str, name: &str| {
            let mut e = engine(&format!("temper\nV1 a 0 1\nR1 a 0 r='1k*(1+0.001*(temper-27))'\n.param rr='2k*(1+0.001*(temper-27))'\nV2 b 0 1\nR2 b 0 {{rr}}\n{lines}\n"));
            assert!(e.ckt.warnings.is_empty(), "{lines}: {:?}", e.ckt.warnings);
            e.op().unwrap().x[e.unknown(name).unwrap()]
        };
        for (temp, ngspice) in [(-40.0, Some(-1.07181e-3)), (27.0, None), (125.0, None), (127.0, Some(-9.09091e-4))] {
            let exact = -1.0 / (1e3 * (1.0 + 1e-3 * (temp - 27.0)));
            for lines in [format!(".temp {temp}"), format!(".options temp={temp}")] {
                assert!(close(current(&lines, "i(v1)"), exact, 1e-9), "{lines}: {} against {exact}", current(&lines, "i(v1)"));
                assert!(close(current(&lines, "i(v2)"), exact / 2.0, 1e-9), "{lines}: {} against {}", current(&lines, "i(v2)"), exact / 2.0);
            }
            if let Some(n) = ngspice {
                assert!(close(exact, n, 2e-6), "{temp}: {exact} against ngspice's {n}");
            }
        }
        assert!(close(current("", "i(v1)"), -1e-3, 1e-9), "without .temp the circuit is at 27 degrees C");
        assert!(close(current("", "i(v2)"), -0.5e-3, 1e-9));
        // the temperature may itself be a parameter (ngspice: -9.45180e-04 and -4.72590e-04)
        assert!(close(current(".param tc=85\n.temp {tc}", "i(v1)"), -9.45180e-4, 2e-6));
        assert!(close(current(".param tc=85\n.temp {tc}", "i(v2)"), -4.72590e-4, 2e-6));
        // inside a subcircuit, and in a model card (the transit time of a kit's transistor)
        let mut e = engine("temper\nV1 a 0 1\nX1 a 0 rt\n.subckt rt p n\nR1 p n r='1k*(1+0.001*(temper-27))'\n.ends\nVb b 0 0.7\nQ1 b b 0 qn\n.model qn npn (tf='2p*((temper+273)/300)**0.7')\n.temp 125\n");
        assert!(close(e.op().unwrap().x[e.unknown("i(v1)").unwrap()], -1.0 / 1098.0, 1e-9));
        let Kind::Bjt { model, .. } = &e.ckt.devices[e.ckt.find_device("q1").unwrap()].kind else { panic!() };
        assert!(close(model.tf, 2e-12 * (398.0f64 / 300.0).powf(0.7), 1e-12), "{}", model.tf);
        // a parameter of the netlist does not replace it (ngspice: -9.09091e-04), and the netlist is told
        let c = parse("temper\n.param temper=50\nV1 a 0 1\nR1 a 0 r='1k*(1+0.001*(temper-27))'\n.temp 127\n").unwrap();
        assert!(c.warnings.iter().any(|w| w.contains("temper")), "{:?}", c.warnings);
        let mut e = Engine::new(c).unwrap();
        assert!(close(e.op().unwrap().x[e.unknown("i(v1)").unwrap()], -9.09091e-4, 2e-6));
        // a temperature written in terms of itself has no value
        let stop = parse("temper\nV1 a 0 1\nR1 a 0 1k\n.temp {temper+1}\n").unwrap_err();
        assert!(format!("{stop:#}").contains("temper"), "{stop:#}");
    }

    /// Base and gate currents (DC, and at 100 MHz with the gate driven) of a FET line with the model `card`
    /// at `temp`, gate at `vg` and drain at `vd`: `[i(vd), i(vg)]` twice.
    fn fet_numbers(line: &str, card: &str, temp: f64, vg: f64, vd: f64) -> ([f64; 2], [Complex64; 2]) {
        let mut e = engine(&format!("fet\nVd d 0 dc {vd}\nVg g 0 dc {vg} ac 1\nVs s 0 dc 0\n{line}\n{card}\n.temp {temp}\n.options reltol=1e-7 abstol=1e-15 vntol=1e-9\n"));
        assert!(e.ckt.warnings.is_empty(), "{:?}", e.ckt.warnings);
        let (id, ig) = (e.unknown("i(vd)").unwrap(), e.unknown("i(vg)").unwrap());
        let x = e.op().unwrap().x;
        let ac = e.ac(SweepKind::Lin, 1, 1e8, 1e8).unwrap();
        ([x[id], x[ig]], [ac.x[0][id], ac.x[0][ig]])
    }

    type FetRow = (f64, f64, f64, [f64; 2], [(f64, f64); 2]);

    fn fet_agrees(line: &str, card: &str, rows: &[FetRow]) {
        for &(temp, vg, vd, dc, ac) in rows {
            let (got_dc, got_ac) = fet_numbers(line, card, temp, vg, vd);
            for k in 0..2 {
                // (a forward-biased gate carries exp(v / vt): the last digits of k/q show; picoamperes are gmin)
                assert!((got_dc[k] - dc[k]).abs() < 1e-4 * dc[k].abs() + 1e-13, "{line} at {temp} C, vg {vg}, vd {vd}: dc current {k} {} against {}", got_dc[k], dc[k]);
                assert!((got_ac[k].re - ac[k].0).hypot(got_ac[k].im - ac[k].1) < 1e-4 * ac[k].0.hypot(ac[k].1), "{line} at {temp} C, vg {vg}, vd {vd}: ac current {k} {} against {:?}", got_ac[k], ac[k]);
            }
        }
    }

    /// The JFET (level 1: Shichman and Hodges with the doping tail `b`) against ngspice 45.2 at -40, 27 and
    /// 125 degrees C: drain and gate currents in saturation, in the linear region, with a forward gate and with
    /// the drain below the source, and the same currents at 100 MHz (the junction capacitances).
    ///
    /// ```text
    /// vd d 0 dc <vd>
    /// vg g 0 dc <vg> ac 1
    /// vs s 0 dc 0
    /// j1 d g s jn area=2
    /// .model jn njf (vto=-1.5 beta=0.8m lambda=0.03 b=0.6 rd=20 rs=15 cgs=5p cgd=2p pb=0.8 is=2e-14 n=1.2
    /// + fc=0.6 tcv=2m bex=-1.5 xti=3 eg=1.2 tnom=25)
    /// .temp <temp>
    /// .control
    /// op
    /// print i(vd) i(vg)
    /// ac lin 1 1e8 1e8
    /// print i(vd) i(vg)
    /// .endc
    /// ```
    #[test]
    fn jfet_follows_ngspice_over_temperature() {
        let card = ".model jn njf (vto=-1.5 beta=0.8m lambda=0.03 b=0.6 rd=20 rs=15 cgs=5p cgd=2p pb=0.8 is=2e-14 n=1.2 fc=0.6 tcv=2m bex=-1.5 xti=3 eg=1.2 tnom=25)";
        let rows: [FetRow; 12] = [
            (-40.0, -1.0, 3.0, [-2.271406768e-04, 4.999432890e-12], [(-1.268848028e-03, 1.046378913e-03), (-1.277196863e-04, -4.961383099e-03)]),
            (-40.0, -0.5, 0.2, [-5.477857286e-04, 1.198631277e-12], [(-8.110821480e-04, 1.828415459e-03), (-1.904093162e-04, -6.373806215e-03)]),
            (-40.0, 0.45, -0.3, [2.603261188e-03, -4.075938130e-06], [(2.003976092e-03, 4.584899384e-03), (-9.062120166e-04, -1.298222889e-02)]),
            (-40.0, -1.0, -2.0, [1.327330865e-02, -1.554258019e-03], [(4.264508297e-02, 1.761333230e-03), (-3.720474108e-02, -6.189661563e-03)]),
            (27.0, -1.0, 3.0, [-2.987053177e-04, 5.105038579e-12], [(-1.241823235e-03, 1.079057040e-03), (-1.402552787e-04, -5.187999635e-03)]),
            (27.0, -0.5, 0.2, [-4.628734126e-04, 1.304607323e-12], [(-5.911559695e-04, 1.911801417e-03), (-2.141920079e-04, -6.752446243e-03)]),
            (27.0, 0.45, -0.3, [2.681857119e-03, -6.959022493e-04], [(1.838977633e-02, 3.824001371e-03), (-1.920629291e-02, -1.334163609e-02)]),
            (27.0, -1.0, -2.0, [1.921095171e-02, -1.065920865e-02], [(7.755865498e-02, 3.111728277e-04), (-7.722453487e-02, -4.569551889e-03)]),
            (125.0, -1.0, 3.0, [-3.959320260e-04, 3.357869941e-09], [(-1.207219843e-03, 1.098561935e-03), (-1.536663834e-04, -5.410255305e-03)]),
            (125.0, -0.5, 0.2, [-3.935208197e-04, 3.352525659e-09], [(-4.148096442e-04, 2.011679402e-03), (-2.448179836e-04, -7.207857508e-03)]),
            (125.0, 0.45, -0.3, [1.084311180e-02, -9.925498141e-03], [(6.952336503e-02, 7.303110379e-04), (-7.636096405e-02, -1.226384003e-02)]),
            (125.0, -1.0, -2.0, [3.183040756e-02, -2.601112503e-02], [(8.626053855e-02, 1.388269708e-04), (-8.695870859e-02, -4.537182519e-03)]),
        ];
        fet_agrees("J1 d g s jn area=2", card, &rows);
        // the area may follow the model name, and a p-channel mirrors the n-channel
        let (n, _) = fet_numbers("J1 d g s jn 2", card, 27.0, -1.0, 3.0);
        assert!(close(n[0], -2.987053177e-04, 1e-6), "{}", n[0]);
        let mut e = engine(&format!("fet\nVd d 0 dc -3\nVg g 0 dc 1\nJ1 d g 0 jp area=2\n{}\n", card.replace("jn njf", "jp pjf")));
        assert!(close(e.op().unwrap().x[e.unknown("i(vd)").unwrap()], 2.987053177e-04, 1e-6));
        // the square law of the manual (b = 1): beta (1 + lambda vds) vds (2 vgst - vds) and beta (1 + lambda vds) vgst^2
        for (vg, vd) in [(-1.0, 0.4), (-1.0, 3.0), (-0.5, 1.5), (-2.5, 3.0)] {
            let (got, _) = fet_numbers("J1 d g s jn", ".model jn njf (vto=-2 beta=1m lambda=0.02)", 27.0, vg, vd);
            let vgst: f64 = vg + 2.0;
            let want = if vgst <= 0.0 { 0.0 } else if vgst >= vd { 1e-3 * (1.0 + 0.02 * vd) * vd * (2.0 * vgst - vd) } else { 1e-3 * (1.0 + 0.02 * vd) * vgst * vgst };
            assert!((-got[0] - want).abs() < 1e-9 * want + 1e-11, "vg {vg}, vd {vd}: {} against {want}", -got[0]);
        }
        // one level of the JFET is built in, and a model of another device is no JFET model
        let stop = |card: &str| format!("{:#}", parse(&format!("fet\nVd d 0 3\nVg g 0 -1\nJ1 d g 0 jn\n{card}\n")).unwrap_err());
        assert!(stop(".model jn njf (level=2 vto=-2)").contains("JFET model of level 2"), "{}", stop(".model jn njf (level=2 vto=-2)"));
        assert!(stop(".model jn nmos (vto=1)").contains("not a JFET model"), "{}", stop(".model jn nmos (vto=1)"));
    }

    /// The MESFET (level 1: Statz et al.) against ngspice 45.2, which does not let it follow the temperature:
    /// currents and, at 100 MHz, the gate capacitances.
    ///
    /// ```text
    /// (as for the JFET)
    /// z1 d g s mn area=2
    /// .model mn nmf (vto=-1.8 beta=2m b=0.4 alpha=1.5 lambda=0.03 rd=10 rs=8 cgs=1p cgd=0.2p pb=0.8 is=3e-14)
    /// ```
    #[test]
    fn mesfet_follows_ngspice() {
        let card = ".model mn nmf (vto=-1.8 beta=2m b=0.4 alpha=1.5 lambda=0.03 rd=10 rs=8 cgs=1p cgd=0.2p pb=0.8 is=3e-14)";
        let at_27: [FetRow; 4] = [
            (27.0, -1.0, 3.0, [-2.074466273e-03, 5.117924150e-12], [(-4.524137978e-03, 2.790418724e-04), (-3.006973639e-06, -1.077665012e-03)]),
            (27.0, -0.5, 0.2, [-1.148817999e-03, 1.318836149e-12], [(-1.392208037e-03, 5.674111455e-04), (-4.032860113e-06, -1.345025686e-03)]),
            (27.0, 0.45, -0.3, [1.541998071e-02, -1.193615581e-02], [(1.367854662e-01, 1.465953122e-04), (-1.459578411e-01, -9.590518394e-04)]),
            (27.0, -1.0, -2.0, [5.850800792e-02, -4.539626280e-02], [(1.795346731e-01, 2.079729905e-05), (-1.795970375e-01, -3.368434434e-04)]),
        ];
        fet_agrees("Z1 d g s mn area=2", card, &at_27);
        // (ngspice prints the same numbers at 125 degrees C)
        fet_agrees("Z1 d g s mn area=2", card, &at_27.map(|r| (125.0, r.1, r.2, r.3, r.4)));
        // the manual's equation: beta vgst^2 / (1 + b vgst) (1 + lambda vds), times 1 - (1 - alpha vds / 3)^3 below 3 / alpha
        for (vg, vd) in [(-1.0, 0.5), (-1.0, 3.0), (0.0, 1.0), (-2.5, 3.0)] {
            let (got, _) = fet_numbers("Z1 d g s mn", ".model mn nmf (level=1 vto=-2 beta=1m b=0.3 alpha=2 lambda=0.02)", 27.0, vg, vd);
            let vgst: f64 = vg + 2.0;
            let knee = if vd < 1.5 { 1.0 - (1.0 - 2.0 * vd / 3.0f64).powi(3) } else { 1.0 };
            let want = if vgst <= 0.0 { 0.0 } else { 1e-3 * vgst * vgst / (1.0 + 0.3 * vgst) * (1.0 + 0.02 * vd) * knee };
            assert!((-got[0] - want).abs() < 1e-9 * want + 1e-11, "vg {vg}, vd {vd}: {} against {want}", -got[0]);
        }
        let stop = format!("{:#}", parse("fet\nVd d 0 3\nVg g 0 -1\nZ1 d g 0 mn\n.model mn nmf (level=2 vto=-2)\n").unwrap_err());
        assert!(stop.contains("MESFET model of level 2"), "{stop}");
    }

    /// Channel noise of the FETs in both limits. A JFET with a 1 kohm drain resistor, gate at -1 V, output at
    /// the drain, at 1 kHz; ngspice 45.2 (`noise v(out) vg dec 1 1e3 1e3`, `print onoise_spectrum`, V/sqrt(Hz)):
    ///
    /// ```text
    /// vdd dd 0 dc <10|0>
    /// rd dd out 1k
    /// vg g 0 dc -1 ac 1
    /// j1 out g 0 jn
    /// .model jn njf (vto=-2 beta=1m lambda=0.02 <nlev>)
    ///                         vdd = 10            vdd = 0
    /// (no nlev), nlev=2       6.3972175929e-09    1.3571238427e-09  (the resistor alone: no channel noise)
    /// nlev=3                  5.1530569002e-09    1.9192629438e-09
    /// nlev=3 gdsnoi=2         6.0971791496e-09    2.3506074473e-09
    /// ```
    ///
    /// Without `nlev` the channel is as noisy as its conductance at zero drain voltage (Nyquist: the output is
    /// the resistor in parallel with the channel of `2 beta vgst` = 2 mS) and gives `(2/3) gm` in saturation.
    #[test]
    fn fet_channel_noise_is_right_at_zero_drain_voltage_and_in_saturation() {
        let onoise = |device: &str, vdd: f64| {
            noise(&format!("fet\nVdd dd 0 dc {vdd}\nRd dd out 1k\nVg g 0 dc -1 ac 1\n{device}\n"), "vg", 1e3, 1e3).output[0]
        };
        let jfet = |more: &str| format!("J1 out g 0 jn\n.model jn njf (vto=-2 beta=1m lambda=0.02 {more})");
        let kt4 = 4.0 * BOLTZMANN * 300.15;
        let nyquist = kt4 / (1e-3 + 2e-3);
        for (more, sat, zero) in [("nlev=2", 6.3972175929e-09f64, 1.3571238427e-09f64), ("nlev=3", 5.1530569002e-09, 1.9192629438e-09), ("nlev=3 gdsnoi=2", 6.0971791496e-09, 2.3506074473e-09)] {
            assert!(close(onoise(&jfet(more), 10.0), sat * sat, 1e-5), "{more}: {} against {}", onoise(&jfet(more), 10.0), sat * sat);
            assert!(close(onoise(&jfet(more), 0.0), zero * zero, 1e-5), "{more}: {} against {}", onoise(&jfet(more), 0.0), zero * zero);
        }
        assert!(close(onoise(&jfet(""), 10.0), 6.3972175929e-09f64.powi(2), 1e-5), "{}", onoise(&jfet(""), 10.0));
        assert!(close(onoise(&jfet(""), 0.0), nyquist, 1e-6), "{} against {nyquist}", onoise(&jfet(""), 0.0));
        // the MESFET: (2/3) gm in saturation (ngspice: 5.7720806472e-09 V/sqrt(Hz) on the card below at vdd = 10 V)
        // and Nyquist at zero drain voltage, where its channel is beta vgst^2 alpha / (1 + b vgst) = 1/650 S
        let mesfet = "Z1 out g 0 mn\n.model mn nmf (vto=-2 beta=1m b=0.3 alpha=2 lambda=0.02)";
        assert!(close(onoise(mesfet, 10.0), 5.7720806472e-09f64.powi(2), 1e-5), "{}", onoise(mesfet, 10.0));
        assert!(close(onoise(mesfet, 0.0), kt4 / (1e-3 + 2.0 / 1.3 * 1e-3), 1e-6), "{}", onoise(mesfet, 0.0));
        // series resistances are noisy: 4 k T / rs at the source of a FET that is off
        let r = noise("fet\nVdd dd 0 dc 5\nRd dd out 1k\nVg g 0 dc -5 ac 1\nJ1 out g 0 jn\n.model jn njf (vto=-2 beta=1m rd=50 rs=100)\n", "vg", 1e3, 1e3);
        assert!(r.contributions.iter().any(|(d, k, _)| d == "j1" && k == "thermal rs") && r.contributions.iter().any(|(d, k, _)| d == "j1" && k == "thermal rd"));
    }
}

#[cfg(test)]
mod sizes {
    /// The elements lie one after the other, each as large as the largest kind, and a large circuit of transistors goes
    /// through them at the speed of the memory: what the load does not read, and what few circuits have many of, is
    /// behind a pointer.
    #[test]
    fn an_element_is_no_larger_than_a_mosfet_needs() {
        let size = std::mem::size_of::<super::Elem>();
        assert!(size <= 192, "{size} bytes");
    }
}
