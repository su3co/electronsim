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
use crate::circuit::*;
use crate::models::*;
use crate::osdi;
use crate::rational::Rational;
use crate::sparse::{Pattern, Solver};
use crate::touchstone::Network;
use anyhow::{Result, bail};
use num_complex::Complex64;
use rayon::prelude::*;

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
    p: i32,
    n: i32,
    s: [usize; 4],
    st: usize,
    /// Half capacitance at the previous accepted time point, and now.
    half1: f64,
    half0: f64,
    /// Voltage at the previous accepted time point.
    v1: f64,
    overlap: f64,
}

#[derive(Debug)]
#[allow(dead_code)]
enum Elem {
    Res { a: i32, b: i32, s: [usize; 4], g: f64 },
    Cap { a: i32, b: i32, s: [usize; 4], c: f64, st: usize, ic: Option<f64> },
    Ind { a: i32, b: i32, br: usize, s: [usize; 4], sbb: usize, l: f64, st: usize, coupled: Vec<(usize, f64, usize)>, ic: Option<f64> },
    Vsrc { p: i32, n: i32, br: usize, s: [usize; 4], src: Source },
    Isrc { p: i32, n: i32, src: Source },
    Vcvs { p: i32, n: i32, br: usize, s: [usize; 6], gain: f64 },
    Vccs { s: [usize; 4], gm: f64 },
    Cccs { s: [usize; 2], gain: f64 },
    Ccvs { br: usize, s: [usize; 5], r: f64 },
    Diode { photo: Option<Photocurrent>, op: DiodeOp, cur: Branch, chg: Branch, rs: Option<[usize; 4]>, vold: f64 },
    Bjt { op: BjtOp, br: Vec<Branch>, res: Vec<([usize; 4], f64)>, vbe: f64, vbc: f64, cs: Option<Branch> },
    Cryo(Box<CryoElem>),
    Mos { op: MosOp, br: Vec<Branch>, meyer: Vec<Meyer>, res: Vec<([usize; 4], f64)>, vgs: f64, vds: f64, vbs: f64, ev: MosEval },
    /// `on` is the state at the last accepted point; `now` the state of the
    /// last load (the two differ while an iteration is under way) and `vc`
    /// the control voltage the last load evaluated the switch at. Of a
    /// smooth switch, `rise` is the last long step up of its control in the
    /// solve under way (from, to), and `answers` whether the control has
    /// been seen to fall back after one.
    Switch { br: Branch, model: SwitchModel, on: bool, now: bool, vc: f64, rise: Option<(f64, f64)>, answers: bool },
    /// A formula source. `br` holds the terminals and, as its controls, the
    /// variables of the formula. `vs` is set for a voltage: the branch
    /// unknown, the slots of the source and those of the formula's
    /// derivatives in the branch equation. `grad` keeps the derivatives of
    /// the last load (the small-signal analyses use them).
    Behav { br: Branch, vs: Option<(usize, [usize; 4], Vec<[usize; 2]>)>, prog: Program, work: Vec<f64>, grad: Vec<f64>, xv: Vec<f64> },
    /// An ideal transmission line: the currents into its two ports are
    /// unknowns. `hist` holds, at the accepted time points, the time and the
    /// waves `v + z0 i` that left each port; `w` the waves of the last load.
    Tline { ports: [i32; 4], b1: usize, b2: usize, s: [usize; 16], z0: f64, td: f64, hist: Vec<[f64; 3]>, w: [f64; 2] },
    /// A linear N-port given by S-parameters. The currents into its ports
    /// are unknowns; the equation of port `i` is
    /// `v_i - z0 i_i = sum_j S_ij (v_j + z0 i_j)`. In the small-signal
    /// analyses `S` is the table; elsewhere it is the fitted rational
    /// function, whose poles are states (`NState`) driven by the incident
    /// wave of each port.
    Nport(Box<NportElem>),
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
    /// the operating-point variables in `inst` were evaluated.
    small_at: Option<Vec<f64>>,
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
/// it (1: no threads).
fn model_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let asked = std::env::var("ELECTRONSIM_THREADS").ok().and_then(|v| v.parse::<usize>().ok());
        let n = asked.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(MODEL_THREADS));
        if n < 2 {
            return None;
        }
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("electronsim-models-{i}")).build().ok()
    })
    .as_ref()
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
        if ld.init {
            flags |= INIT_LIM;
        }
        if ld.dc {
            // the operating point a transient starts from also gives the charges
            flags |= if ld.tran_op { ANALYSIS_TRAN | ANALYSIS_IC | ANALYSIS_STATIC | CALC_REACT_RESIDUAL } else { ANALYSIS_DC | ANALYSIS_STATIC };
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
            if ld.tran_op {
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
    fn small_signal(&self, st: &mut OsdiState, x: &[f64], gmin: f64) {
        let local: Vec<f64> = self.glob.iter().map(|g| if *g < 0 { 0.0 } else { x[*g as usize] }).collect();
        if st.small_at.as_ref() == Some(&local) {
            return;
        }
        st.inst.x.copy_from_slice(&local);
        use osdi::abi::*;
        st.inst.eval(CALC_RESIST_JACOBIAN | CALC_REACT_JACOBIAN | CALC_NOISE | CALC_OP | ANALYSIS_AC, 0.0, gmin, 1.0);
        st.inst.load_small_signal();
        st.small_at = Some(local);
    }
}

#[derive(Clone, Debug)]
struct NportElem {
    z0: f64,
    ports: Vec<(i32, i32)>,
    /// slots `(p_i, b_i)`, `(n_i, b_i)`
    kcl: Vec<[usize; 2]>,
    /// row of port `i`, columns of port `j`: `(b_i, p_j)`, `(b_i, n_j)`, `(b_i, b_j)`
    row: Vec<[usize; 3]>,
    states: Vec<NState>,
    /// slots `(b_i, state)` and the coefficient of the state in the row of port `i`
    out: Vec<(usize, f64)>,
    /// constant term of the model
    d: Vec<f64>,
    net: Network,
}

/// One state of an N-port's rational model, scaled to volts: a node with a
/// capacitor `1 / |p|` and a conductance `-Re p / |p|` to ground, coupled to
/// the other state of a complex pair, and driven by `k (v_j + z0 i_j)`.
#[derive(Clone, Debug)]
struct NState {
    node: usize,
    cap: Branch,
    c: f64,
    g: f64,
    sd: usize,
    pair: Option<(usize, f64)>,
    inj: Option<([usize; 3], f64)>,
}

#[allow(clippy::too_many_arguments)]
fn nstate(pat: &mut Pattern, st: usize, node: i32, wp: f64, re: f64, pair: Option<(i32, f64)>, port: (i32, i32), br: i32, k: f64) -> NState {
    NState {
        node: node as usize,
        cap: Branch { p: node, n: -1, ctrl: vec![Ctrl { cp: node, cn: -1, s: quad(pat, node, -1, node, -1) }], charge: Some(st) },
        c: 1.0 / wp,
        g: -re / wp,
        sd: slot(pat, node, node),
        pair: pair.map(|(o, v)| (slot(pat, node, o), v)),
        inj: if k != 0.0 { Some(([slot(pat, node, port.0), slot(pat, node, port.1), slot(pat, node, br)], k)) } else { None },
    }
}

fn nport(pat: &mut Pattern, state: &mut dyn FnMut() -> usize, ports: &[(Node, Node)], extra: &[i32], net: &Network, model: &Rational) -> NportElem {
    let n = ports.len();
    let pn: Vec<(i32, i32)> = ports.iter().map(|(a, b)| (idx(*a), idx(*b))).collect();
    let br = &extra[..n];
    let order = model.order();
    let kcl = (0..n).map(|i| [slot(pat, pn[i].0, br[i]), slot(pat, pn[i].1, br[i])]).collect();
    let mut row = vec![];
    for i in 0..n {
        for j in 0..n {
            row.push([slot(pat, br[i], pn[j].0), slot(pat, br[i], pn[j].1), slot(pat, br[i], br[j])]);
        }
    }
    let mut states = vec![];
    for j in 0..n {
        let nodes = &extra[n + j * order..n + (j + 1) * order];
        let mut k = 0;
        for p in &model.poles {
            let wp = p.re.hypot(p.im);
            if p.im == 0.0 {
                states.push(nstate(pat, state(), nodes[k], wp, p.re, None, pn[j], br[j], 1.0));
                k += 1;
            } else {
                states.push(nstate(pat, state(), nodes[k], wp, p.re, Some((nodes[k + 1], -p.im / wp)), pn[j], br[j], 2.0));
                states.push(nstate(pat, state(), nodes[k + 1], wp, p.re, Some((nodes[k], p.im / wp)), pn[j], br[j], 0.0));
                k += 2;
            }
        }
    }
    let mut out = vec![];
    for i in 0..n {
        let mut k = 0;
        for j in 0..n {
            for (m, p) in model.poles.iter().enumerate() {
                let wp = p.re.hypot(p.im);
                let r = model.residues[m][i * n + j];
                out.push((slot(pat, br[i], states[k].node as i32), r.re / wp));
                k += 1;
                if p.im != 0.0 {
                    out.push((slot(pat, br[i], states[k].node as i32), r.im / wp));
                    k += 1;
                }
            }
        }
    }
    NportElem { z0: net.z0, ports: pn, kcl, row, states, out, d: model.d.clone(), net: net.clone() }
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
    elems: Vec<Elem>,
    hysteretic: Vec<usize>,
    /// The switches without hysteresis.
    smooth: Vec<usize>,
    /// Every element is linear: one solution of the equations is the
    /// solution, and the matrix changes with the time step only.
    pub linear: bool,
    pub solver: Solver<f64>,
    pub rhs: Vec<f64>,
    /// Charge (or flux) of each storage branch: this iteration, previous step.
    q0: Vec<f64>,
    q1: Vec<f64>,
    q2: Vec<f64>,
    /// Current (or inductor voltage) of each storage branch.
    i0: Vec<f64>,
    i1: Vec<f64>,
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
    /// Times at which an element asked for a time point (a corner of a wave
    /// arriving at the end of a transmission line); the transient analysis
    /// takes them with [`Engine::take_breakpoints`].
    bp_req: Vec<f64>,
    /// A model stopped the evaluation (`$fatal`, `$finish`): the message.
    pub fault: Option<String>,
    /// What solves the systems of a frequency sweep as a batch (a GPU),
    /// when the caller named one; the sweep runs frequency by frequency
    /// here otherwise.
    pub batch: Option<std::sync::Arc<dyn crate::batch::Device>>,
}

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
                Kind::Inductor { .. } | Kind::Vsource { .. } | Kind::Vcvs { .. } | Kind::Ccvs { .. } | Kind::Behav { mode: BMode::Voltage, .. } => extra[di].push(add(format!("i({})", d.name), false)),
                Kind::Tline { .. } => {
                    extra[di].push(add(format!("i({}#1)", d.name), false));
                    extra[di].push(add(format!("i({}#2)", d.name), false));
                }
                Kind::Nport { ports, model, .. } => {
                    for k in 0..ports.len() {
                        extra[di].push(add(format!("i({}#{})", d.name, k + 1), false));
                    }
                    for j in 0..ports.len() {
                        for st in 0..model.order() {
                            extra[di].push(add(format!("v({}#x{}_{})", d.name, j + 1, st + 1), true));
                        }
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
        let branch_of = |di: usize| -> Result<usize> {
            let carries = matches!(ckt.devices[di].kind, Kind::Inductor { .. } | Kind::Vsource { .. } | Kind::Vcvs { .. } | Kind::Ccvs { .. } | Kind::Behav { mode: BMode::Voltage, .. } | Kind::Tline { .. });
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
                    let dt = temp - tnom;
                    let rt = r * (1.0 + tc1 * dt + tc2 * dt * dt);
                    let (a, b) = (idx(*a), idx(*b));
                    Elem::Res { a, b, s: quad(&mut pat, a, b, a, b), g: 1.0 / rt }
                }
                Kind::Capacitor { a, b, c, ic, tc1, tc2 } => {
                    let dt = temp - tnom;
                    let (a, b) = (idx(*a), idx(*b));
                    Elem::Cap { a, b, s: quad(&mut pat, a, b, a, b), c: *c * (1.0 + tc1 * dt + tc2 * dt * dt), st: state(), ic: *ic }
                }
                Kind::Inductor { a, b, l, ic } => {
                    let (a, b) = (idx(*a), idx(*b));
                    let br = extra[di][0];
                    let s = [slot(&mut pat, a, br), slot(&mut pat, b, br), slot(&mut pat, br, a), slot(&mut pat, br, b)];
                    Elem::Ind { a, b, br: br as usize, s, sbb: slot(&mut pat, br, br), l: *l, st: state(), coupled: vec![], ic: *ic }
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
                    let op = DiodeOp::new(model, *area, temp, tnom);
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
                        Photocurrent {branch,response:model.responsivity.clone()}
                    });
                    Elem::Diode { vold: op.v0, op, cur, chg, rs, photo }
                }
                Kind::Bjt { c, b, e, s, model, area } => {
                    let op = BjtOp::new(model, *area, temp, tnom);
                    let (c, b, e, s) = (idx(*c), idx(*b), idx(*e), idx(*s));
                    let pick = |k: usize, ext: i32| if extra[di][k] >= 0 { extra[di][k] } else { ext };
                    let (ci, bi, ei) = (pick(0, c), pick(1, b), pick(2, e));
                    let mut res = vec![];
                    for (ext, int, g) in [(c, ci, op.gc), (b, bi, op.gb), (e, ei, op.ge)] {
                        if g > 0.0 {
                            res.push((quad(&mut pat, ext, int, ext, int), g));
                        }
                    }
                    let mut mk = |p: i32, n: i32, ctrls: &[(i32, i32)], charge: Option<usize>| Branch { p, n, ctrl: ctrls.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                    // transport current c' -> e', the two junction currents, the two charges
                    let br = vec![mk(ci, ei, &[(bi, ei), (bi, ci)], None), mk(bi, ei, &[(bi, ei)], None), mk(bi, ci, &[(bi, ci)], None), mk(bi, ei, &[(bi, ei), (bi, ci)], Some(state())), mk(bi, ci, &[(bi, ci)], Some(state()))];
                    // collector-substrate junction capacitance
                    let cs = if op.cjs > 0.0 { Some(mk(s, ci, &[(s, ci)], Some(state()))) } else { None };
                    Elem::Bjt { vbe: op.vcrit, vbc: 0.0, op, br, res, cs }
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
                    let op = MosOp::new(model, *w, *l, *ad, *as_, *pd, *ps, *m, temp, tnom);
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
                    br.push(mk(b, dint, &[(b, dint)], Some(state())));
                    br.push(mk(b, sint, &[(b, sint)], Some(state())));
                    let mut meyer = vec![];
                    if op.conserved_charge {
                        for p in [g,dint,b] {
                            br.push(mk(p,sint,&[(g,sint),(dint,sint),(b,sint)],Some(state())));
                        }
                    } else {
                        for (p, n, overlap) in [(g, sint, op.cgso), (g, dint, op.cgdo), (g, b, op.cgbo)] {
                            meyer.push(Meyer { p, n, s: quad(&mut pat, p, n, p, n), st: state(), half1: 0.0, half0: 0.0, v1: 0.0, overlap });
                        }
                    }
                    Elem::Mos { vgs: op.vto * op.polarity, vds: 0.0, vbs: -1.0, ev: MosEval::default(), op, br, meyer, res }
                }
                Kind::Switch { p, n, cp, cn, model, initially_on } => {
                    let (p, n, cp, cn) = (idx(*p), idx(*n), idx(*cp), idx(*cn));
                    let br = Branch { p, n, ctrl: vec![Ctrl { cp: p, cn: n, s: quad(&mut pat, p, n, p, n) }, Ctrl { cp, cn, s: quad(&mut pat, p, n, cp, cn) }], charge: None };
                    Elem::Switch { br, model: model.clone(), on:*initially_on, now:*initially_on, vc: f64::NEG_INFINITY, rise: None, answers: false }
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
                        Elem::Behav { br, vs: Some((b as usize, s, cs)), prog: prog.clone(), work: vec![], grad: vec![0.0; nv], xv: vec![0.0; nv] }
                    } else {
                        let charge = if *mode == BMode::Charge { Some(state()) } else { None };
                        let br = Branch { p, n, ctrl: cols.iter().map(|(cp, cn)| Ctrl { cp: *cp, cn: *cn, s: quad(&mut pat, p, n, *cp, *cn) }).collect(), charge };
                        Elem::Behav { br, vs: None, prog: prog.clone(), work: vec![], grad: vec![0.0; nv], xv: vec![0.0; nv] }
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
                    Elem::Tline { ports: [p1, n1, p2, n2], b1: b1 as usize, b2: b2 as usize, s, z0: *z0, td: *td, hist: vec![], w: [0.0; 2] }
                }
                Kind::Nport { ports, net, model } => Elem::Nport(Box::new(nport(&mut pat, &mut state, ports, &extra[di], net, model))),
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
        let solver = Solver::new(pat, names.clone());
        // the matrix of linear elements changes with the time step only: the solver may keep a factorisation
        let linear = elems.iter().all(|e| matches!(e, Elem::Res { .. } | Elem::Cap { .. } | Elem::Ind { .. } | Elem::Vsrc { .. } | Elem::Isrc { .. } | Elem::Vcvs { .. } | Elem::Vccs { .. } | Elem::Cccs { .. } | Elem::Ccvs { .. } | Elem::Tline { .. } | Elem::Nport(_)));
        let mut solver = solver;
        solver.reuse = linear;
        solver.method = ckt.options.solver;
        let hysteretic=elems.iter().enumerate().filter_map(|(i,e)| matches!(e,Elem::Switch {model,..} if model.vh>0.).then_some(i)).collect();
        let smooth=elems.iter().enumerate().filter_map(|(i,e)| matches!(e,Elem::Switch {model,..} if model.vh<=0.).then_some(i)).collect();
        Ok(Engine { ckt, names, n, is_voltage, elems, hysteretic, smooth, linear, solver, rhs: vec![0.0; n], q0: vec![0.0; nstate], q1: vec![0.0; nstate], q2: vec![0.0; nstate], i0: vec![0.0; nstate], i1: vec![0.0; nstate], diag, noncon: false, flow: vec![0.0; n], residual: vec![0.0; n], terms: vec![0.0; n], held: vec![], anchor: None, blame: None, warnings: vec![], solves: 0, factored: false, rested: None, temp, time: 0.0, bp_req: vec![], fault: None, batch: None })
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

    fn stamp(&mut self, b: &Branch, value: f64, der: &[f64], vc: &[f64], ld: &Load) {
        let (i, scale) = match b.charge {
            None => (value, 1.0),
            Some(st) => {
                self.q0[st] = value;
                if ld.dc {
                    self.i0[st] = 0.0;
                    return;
                }
                let i = self.derivative(ld, st, value);
                self.i0[st] = i;
                (i, ld.a0)
            }
        };
        self.carry(b.p, b.n, i);
        let mut ieq = i;
        for (k, c) in b.ctrl.iter().enumerate() {
            let g = der[k] * scale;
            ieq -= g * vc[k];
            self.quad_add(&c.s, g);
        }
        self.radd(b.p, -ieq);
        self.radd(b.n, ieq);
    }

    /// Fill the matrix and the right-hand side for the iterate `x`.
    pub fn load(&mut self, x: &[f64], ld: &Load) {
        self.solver.clear();
        self.factored = false;
        self.rhs.iter_mut().for_each(|v| *v = 0.0);
        self.flow.iter_mut().for_each(|v| *v = 0.0);
        self.noncon = false;
        self.blame = None;
        self.time = ld.time;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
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
                Elem::Res { a, b, s, g } => {
                    let s = *s;
                    self.quad_add(&s, *g);
                    self.carry(*a, *b, *g * (v(*a) - v(*b)));
                }
                Elem::Cap { a, b, s, c, st, ic } => {
                    let vab = if ld.uic && ld.init { ic.unwrap_or(v(*a) - v(*b)) } else { v(*a) - v(*b) };
                    let br = Branch { p: *a, n: *b, ctrl: vec![Ctrl { cp: *a, cn: *b, s: *s }], charge: Some(*st) };
                    self.stamp(&br, *c * vab, &[*c], &[vab], ld);
                }
                Elem::Ind { a, b, br, s, sbb, l, st, coupled, .. } => {
                    // current a -> b through the branch
                    self.add(s[0], 1.0);
                    self.add(s[1], -1.0);
                    self.add(s[2], 1.0);
                    self.add(s[3], -1.0);
                    let mut flux = *l * x[*br];
                    for (ob, m, _) in coupled.iter() {
                        flux += m * x[*ob];
                    }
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
                            pnjlim(vd, *vold, op.vlim, op.vcrit)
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
                Elem::Bjt { op, br, res, vbe, vbc, cs } => {
                    for (s, g) in res.iter() {
                        let s = *s;
                        self.quad_add(&s, *g);
                    }
                    let pol = op.polarity;
                    let (bi, ei, ci) = (br[1].p, br[1].n, br[2].n);
                    let (mut ve, mut vc) = (pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)));
                    if ld.init {
                        ve = op.vcrit;
                        vc = 0.0;
                    } else {
                        let (l1, f1) = pnjlim(ve, *vbe, op.m.nf * op.vt, op.vcrit);
                        let (l2, f2) = pnjlim(vc, *vbc, op.m.nr * op.vt, op.vcrit);
                        ve = l1;
                        vc = l2;
                        self.noncon |= f1 || f2;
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
                    if let Some(b) = cs {
                        let vs = pol * (v(b.p) - v(b.n));
                        let (q, c) = depletion(vs, op.cjs, op.m.vjs, op.m.mjs, op.m.fc);
                        self.stamp(b, pol * q, &[c], &[pol * vs], ld);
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
                Elem::Mos { op, br, meyer, res, vgs, vds, vbs, ev } => {
                    for (s, g) in res.iter() {
                        let s = *s;
                        self.quad_add(&s, *g);
                    }
                    let pol = op.polarity;
                    let (d, s, b) = (br[0].p, br[0].n, br[1].p);
                    let g = br[0].ctrl[0].cp;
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
                        let von = ev.von;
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
                        let (lb, f) = if vd >= 0.0 { pnjlim(vb, *vbs, op.vt, vcrit(op.iss.max(1e-30), op.vt)) } else { (pnjlim(vb - vd, *vbs - *vds, op.vt, vcrit(op.isd.max(1e-30), op.vt)).0 + vd, false) };
                        vb = lb;
                        self.noncon |= f || (ld.dc && limited);
                    }
                    *vgs = vg;
                    *vds = vd;
                    *vbs = vb;
                    let e = op.eval(vg, vd, vb);
                    *ev = e;
                    self.stamp(&br[0], pol * e.ids, &[e.gm, e.gds, e.gmbs], &[pol * vg, pol * vd, pol * vb], ld);
                    let vbd = vb - vd;
                    let (ibd, gbd) = op.bulk_diode(vbd, op.isd, ld.gmin);
                    let (ibs, gbs) = op.bulk_diode(vb, op.iss, ld.gmin);
                    self.stamp(&br[1], pol * ibd, &[gbd], &[pol * vbd], ld);
                    self.stamp(&br[2], pol * ibs, &[gbs], &[pol * vb], ld);
                    let (qbd, cbd) = op.bulk_charge(vbd, op.cbd, op.cbdsw);
                    let (qbs, cbs) = op.bulk_charge(vb, op.cbs, op.cbssw);
                    self.stamp(&br[3], pol * qbd, &[cbd], &[pol * vbd], ld);
                    self.stamp(&br[4], pol * qbs, &[cbs], &[pol * vb], ld);
                    if op.conserved_charge {
                        for (branch,q) in br[5..].iter().zip(op.terminal_charges(vg,vd,vb)) {
                            self.stamp(branch,pol*q.v,&q.d,&[pol*vg,pol*vd,pol*vb],ld);
                        }
                        continue;
                    }
                    // Meyer capacitances, in the frame of the conducting direction
                    let (hgs, hgd, hgb) = if !e.reversed {
                        op.meyer(vg - e.von, vd, e.vdsat)
                    } else {
                        let (a, b2, c) = op.meyer(vg - vd - e.von, -vd, e.vdsat);
                        (b2, a, c)
                    };
                    let volts = [pol * vg, pol * (vg - vd), pol * (vg - vb)];
                    for (k, (m, half)) in meyer.iter_mut().zip([hgs, hgd, hgb]).enumerate() {
                        m.half0 = half;
                        if ld.dc {
                            self.q0[m.st] = (2.0 * half + m.overlap) * volts[k];
                            self.i0[m.st] = 0.0;
                            continue;
                        }
                        let c = half + m.half1 + m.overlap;
                        let q = self.q1[m.st] + c * (volts[k] - m.v1);
                        let br = Branch { p: m.p, n: m.n, ctrl: vec![Ctrl { cp: m.p, cn: m.n, s: m.s }], charge: Some(m.st) };
                        self.stamp(&br, q, &[c], &[volts[k]], ld);
                    }
                }
                Elem::Switch { br, model, now, vc, rise, answers, .. } => {
                    let vsw = v(br.p) - v(br.n);
                    let mut vctl = v(br.ctrl[1].cp) - v(br.ctrl[1].cn);
                    let (g, dg) = if model.vh > 0.0 {
                        // Between its thresholds a switch with hysteresis keeps the state it had at the iterate
                        // before (at the last accepted point, on the first iteration), and a change of state asks
                        // for another iteration, as in SPICE: a switch that its own voltage controls then settles
                        // in the state that agrees with the circuit. The first iteration of a cold start has no
                        // voltages to judge by (every node is at zero): the switch is in the state of the last
                        // accepted point, at first the `on` or `off` of its line, as SPICE has it there.
                        let state = if ld.init { *now } else { switch_on(model, vctl, *now) };
                        self.noncon |= state != *now;
                        *now = state;
                        (if state { 1.0 / model.ron } else { 1.0 / model.roff }, 0.0)
                    } else {
                        // The conductance of the smooth switch grows across its transition like the current of a
                        // junction with voltage. Where the switch is controlled by a voltage it changes itself
                        // (its own, for an ideal diode), the control is limited on its way up through the
                        // transition as SPICE limits a junction voltage: without that the iteration turns the
                        // switch on and off for ever. A control that takes back more than half of a long step up
                        // within one solve shows that it is such a switch. One that does not answer to the switch
                        // (a clock) needs no limit, and gets none.
                        let limited = if ld.init { vctl } else { switch_limit(model, vctl, *vc) };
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
                        switch_state_g(model, vctl, false)
                    };
                    let was = std::mem::replace(vc, vctl);
                    // A switch that its own voltage controls (an ideal diode) carries less current the larger that
                    // voltage while it turns off: past the largest reverse current of its transition the solution
                    // jumps to the open switch, and the slope there leads Newton's iteration back. It is replaced
                    // by a chord, which has the same solutions and is never negative: the conductance of the open
                    // switch on the way there, the conductance as it is on the way back.
                    let own = if (br.ctrl[1].cp, br.ctrl[1].cn) == (br.p, br.n) { 1.0 } else if (br.ctrl[1].cp, br.ctrl[1].cn) == (br.n, br.p) { -1.0 } else { 0.0 };
                    let partials = if g + own * dg * vsw >= 0.0 {
                        [g, dg * vsw]
                    } else if g < switch_state_g(model, was, false).0 {
                        [1.0 / model.ron.max(model.roff), 0.0]
                    } else {
                        [g, 0.0]
                    };
                    self.stamp(br, g * vsw, &partials, &[vsw, vctl], ld);
                }
                Elem::Behav { br, vs, prog, work, grad, xv } => {
                    for (k, c) in br.ctrl.iter().enumerate() {
                        xv[k] = v(c.cp) - v(c.cn);
                    }
                    let mut val = prog.eval(xv, ld.time, self.temp, work, grad);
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
                    match vs {
                        // a current or a charge from p to n
                        None => self.stamp(br, val, grad, xv, ld),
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
                Elem::Nport(np) => {
                    let n = np.ports.len();
                    for i in 0..n {
                        self.add(np.kcl[i][0], 1.0);
                        self.add(np.kcl[i][1], -1.0);
                        for j in 0..n {
                            // v_i - z0 i_i - sum_j d_ij (v_j + z0 i_j) - (states) = 0
                            let (s, dij) = (np.row[i * n + j], np.d[i * n + j]);
                            let own = if i == j { 1.0 } else { 0.0 };
                            self.add(s[0], own - dij);
                            self.add(s[1], dij - own);
                            self.add(s[2], -(own + dij) * np.z0);
                        }
                    }
                    for (s, c) in &np.out {
                        self.add(*s, -*c);
                    }
                    for st in &np.states {
                        let y = x[st.node];
                        self.stamp(&st.cap, st.c * y, &[st.c], &[y], ld);
                        self.add(st.sd, st.g);
                        if let Some((s, v)) = st.pair {
                            self.add(s, v);
                        }
                        if let Some((s, k)) = st.inj {
                            self.add(s[0], -k);
                            self.add(s[1], k);
                            self.add(s[2], -k * np.z0);
                        }
                    }
                }
            }
        }
        self.elems = elems;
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
    fn residuals(&mut self, x: &[f64], current: &[f64]) {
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
    /// which takes one solution with the transposed matrix.
    pub(crate) fn rounding_of(&self, i: usize) -> f64 {
        let mut y = vec![0.0; self.n];
        y[i] = 1.0;
        self.solver.solve_transposed(&mut y);
        y.iter().zip(self.rounding_of_terms()).map(|(y, w)| y.abs() * w).sum()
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
            if let Elem::Switch { on, now, .. } = &mut self.elems[i] {
                *now = *on;
            }
        }
        for &i in &self.smooth {
            if let Elem::Switch { rise, .. } = &mut self.elems[i] {
                *rise = None;
            }
        }
    }

    // Trial Newton iterates and rejected steps cannot change switch memory.
    pub(crate) fn accept_switches(&mut self,x:&[f64]) {
        let v=|i:i32| if i<0 {0.} else {x[i as usize]};
        for &i in &self.hysteretic {
            if let Elem::Switch {br,model,on,now,..}=&mut self.elems[i] {
                // (between the thresholds: the state the iteration ended in)
                *on=switch_on(model,v(br.ctrl[1].cp)-v(br.ctrl[1].cn),*now);
                *now = *on;
            }
        }
    }

    /// Accept the last load as a time point: its charges and currents
    /// become the history of the next step.
    pub fn accept(&mut self, x: &[f64]) {
        self.accept_switches(x);
        std::mem::swap(&mut self.q2, &mut self.q1);
        self.q1.copy_from_slice(&self.q0);
        self.i1.copy_from_slice(&self.i0);
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let time = self.time;
        for e in self.elems.iter_mut() {
            match e {
                Elem::Mos { meyer, .. } => {
                    for m in meyer.iter_mut() {
                        m.half1 = m.half0;
                        m.v1 = v(m.p) - v(m.n);
                    }
                }
                Elem::Tline { hist, w, td, .. } => {
                    // a new analysis starts a new history
                    if hist.last().is_some_and(|l| time <= l[0]) {
                        hist.clear();
                    }
                    hist.push([time, w[0], w[1]]);
                    // A corner in a wave that left a port (its slope changes
                    // at one time point, by much more than at the point
                    // before) arrives at the other port a delay later: ask
                    // for a time point there, so that the edge is not
                    // smeared over a step.
                    let n = hist.len();
                    if n >= 4 {
                        let (p0, p1, p2, p3) = (hist[n - 4], hist[n - 3], hist[n - 2], hist[n - 1]);
                        for k in [1, 2] {
                            let s0 = (p1[k] - p0[k]) / (p1[0] - p0[0]);
                            let s1 = (p2[k] - p1[k]) / (p2[0] - p1[0]);
                            let s2 = (p3[k] - p2[k]) / (p3[0] - p2[0]);
                            let (bend, before) = ((s2 - s1).abs(), (s1 - s0).abs());
                            let step = (p3[0] - p2[0]).min(p2[0] - p1[0]);
                            if bend > 4.0 * before && bend * step > 1e-6 * (p2[k].abs() + p3[k].abs()) + 1e-9 {
                                self.bp_req.push(p2[0] + *td);
                            }
                        }
                    }
                    // drop what no later step can ask for (one point older than a delay is kept)
                    let old = hist.partition_point(|p| p[0] < time - *td);
                    if old > 256 {
                        hist.drain(0..old - 1);
                    }
                }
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
        self.accept(x);
        self.i1.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Start a transient from initial conditions (`uic`): node voltages
    /// from `.ic`, element `ic=` values where given, zero elsewhere.
    pub fn start_uic(&mut self) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for (node, val) in self.ckt.ics.clone() {
            if node > 0 {
                x[node - 1] = val;
            }
        }
        // inductor currents, and the voltage of a node held by a grounded
        // capacitor with an initial condition (unless `.ic` already set it)
        let set: Vec<bool> = (0..self.n).map(|i| self.ckt.ics.iter().any(|(node, _)| *node == i + 1)).collect();
        for e in self.elems.iter() {
            match e {
                Elem::Ind { br, ic: Some(i), .. } => x[*br] = *i,
                Elem::Cap { a, b, ic: Some(v), .. } => {
                    if *b < 0 && *a >= 0 && !set[*a as usize] {
                        x[*a as usize] = *v;
                    } else if *a < 0 && *b >= 0 && !set[*b as usize] {
                        x[*b as usize] = -*v;
                    }
                }
                _ => {}
            }
        }
        let ld = Load { init: true, uic: true, ..Load::dc(self.ckt.options.gmin) };
        self.load(&x, &ld);
        self.accept(&x);
        self.i1.iter_mut().for_each(|v| *v = 0.0);
        x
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

    /// The time points elements asked for since the last call.
    pub fn take_breakpoints(&mut self) -> Vec<f64> {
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
                Elem::Mos {op,br,vgs,vds,vbs,..} => {
                    let s=v(br[0].n);
                    [(*vgs,v(br[0].ctrl[0].cp)),(*vds,v(br[0].p)),(*vbs,v(br[1].p))].iter()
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
            if let Elem::Behav { prog,xv,grad,.. } = e && prog.uses_time() {
                let mut work = vec![];
                let mut other = vec![0.;xv.len()];
                let next = prog.eval(xv,self.time+period,self.temp,&mut work,&mut other);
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
                Elem::Switch {model,..} if analysis=="HB" && model.vh>0. => "its switching thresholds depend on the previous state",
                Elem::Tline { .. } if charge_history => "the propagating wave has a delay history outside the lumped state",
                Elem::Nport(_) if charge_history => "the Touchstone small-signal table and transient rational fit have different states",
                Elem::Mos { op, .. } if op.cox != 0.0 && !op.conserved_charge => "Meyer gate charge is path dependent and has no terminal charge Jacobian",
                _ => continue,
            };
            anyhow::bail!("{analysis} does not support {}: {why}", device.name);
        }
        Ok(())
    }

    /// Keep delay lines and measured multiports in the frequency domain
    /// throughout HB. Their exact AC stamps include phase delay and, outside
    /// a measured band, the same fitted states as ordinary AC analysis.
    pub(crate) fn with_harmonic_networks<T>(&mut self,omega:&[f64],
        solve:impl FnOnce(&mut Self,Vec<Vec<(usize,Complex64)>>)->Result<T>) -> Result<T> {
        let distributed:Vec<_>=self.elems.iter().map(|e|matches!(e,Elem::Tline {..}|Elem::Nport(_))).collect();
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
                Elem::Bjt { br,cs,.. } => br.iter().chain(cs).for_each(branch),
                Elem::Cryo(m) => m.charges.iter().for_each(branch),
                Elem::Mos { br,meyer,.. } => {
                    br.iter().for_each(branch);
                    for m in meyer { add(m.p,m.n,m.st); }
                }
                Elem::Behav { br,.. } => branch(br),
                Elem::Osdi(o) => { for &(l,st) in &o.charge { add(o.glob[l],-1,st); } }
                _ => {}
            }
        }
        q
    }

    /// Whether an element reads its past between stored time points.
    pub(crate) fn has_delays(&self) -> bool {
        self.elems.iter().any(|e| matches!(e, Elem::Tline { .. }))
    }

    /// Times at which a source has a corner, sorted, up to `tstop`.
    pub fn breakpoints(&self, tstop: f64) -> Vec<f64> {
        let mut b = vec![];
        for e in &self.elems {
            if let Elem::Vsrc { src, .. } | Elem::Isrc { src, .. } = e {
                if let Some(w) = &src.wave {
                    b.extend(w.breakpoints(tstop));
                }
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
                Elem::Res { s, g, .. } => quadc(solver, s, one * *g),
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
                Elem::Bjt { op, br, res, cs, .. } => {
                    for (s, g) in res {
                        quadc(solver, s, one * *g);
                    }
                    let pol = op.polarity;
                    let (bi, ei, ci) = (br[1].p, br[1].n, br[2].n);
                    let ev = op.eval(pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)), gmin);
                    branch(solver, &br[0], &[ev.dit_dvbe, ev.dit_dvbc]);
                    branch(solver, &br[1], &[ev.gpi]);
                    branch(solver, &br[2], &[ev.gmu]);
                    branch(solver, &br[3], &[ev.cbe_dvbe, ev.cbe_dvbc]);
                    branch(solver, &br[4], &[ev.cbc]);
                    if let Some(b) = cs {
                        let (_, c) = depletion(pol * (v(b.p) - v(b.n)), op.cjs, op.m.vjs, op.m.mjs, op.m.fc);
                        branch(solver, b, &[c]);
                    }
                }
                Elem::Cryo(m) => {
                    let op=m.at(x);
                    branch(solver,&m.current,&op.did_dv);
                    for (k,b) in m.charges.iter().enumerate() { branch(solver,b,&op.dq_dv[k]); }
                }
                Elem::Mos { op, br, meyer, res, .. } => {
                    for (s, g) in res {
                        quadc(solver, s, one * *g);
                    }
                    let pol = op.polarity;
                    let (d, s, b) = (br[0].p, br[0].n, br[1].p);
                    let g = br[0].ctrl[0].cp;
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
                    let (hgs, hgd, hgb) = if !ev.reversed {
                        op.meyer(vg - ev.von, vd, ev.vdsat)
                    } else {
                        let (a, b2, c) = op.meyer(vg - vd - ev.von, -vd, ev.vdsat);
                        (b2, a, c)
                    };
                    for (m, half) in meyer.iter().zip([hgs, hgd, hgb]) {
                        quadc(solver, &m.s, j * (2.0 * half + m.overlap));
                    }
                }
                Elem::Switch { br, model, on, .. } => {
                    let vsw = v(br.p) - v(br.n);
                    let (g, dg) = switch_state_g(model, v(br.ctrl[1].cp) - v(br.ctrl[1].cn),*on);
                    branch(solver, br, &[g, dg * vsw]);
                }
                Elem::Behav { br, vs, grad, .. } => match vs {
                    None => branch(solver, br, grad),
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
                    o.small_signal(&mut st, x, gmin);
                    for (k, sl) in o.slots.iter().enumerate() {
                        add(solver, *sl, Complex64::new(st.inst.jac[k], omega * st.inst.jac_react[k]));
                    }
                }
                Elem::Nport(np) => {
                    let n = np.ports.len();
                    let f = omega / (2.0 * std::f64::consts::PI);
                    let (lo, hi) = (np.net.freqs[0], np.net.freqs[np.net.freqs.len() - 1]);
                    // inside the band of the table: the table itself; outside: the fitted model
                    let table = if f >= lo * (1.0 - 1e-9) && f <= hi * (1.0 + 1e-9) { Some(np.net.at(f)) } else { None };
                    for i in 0..n {
                        add(solver, np.kcl[i][0], one);
                        add(solver, np.kcl[i][1], -one);
                        for j in 0..n {
                            let s = np.row[i * n + j];
                            let sij = match &table {
                                Some(t) => t[i * n + j],
                                None => one * np.d[i * n + j],
                            };
                            let own = if i == j { one } else { Complex64::new(0.0, 0.0) };
                            add(solver, s[0], own - sij);
                            add(solver, s[1], sij - own);
                            add(solver, s[2], -(own + sij) * np.z0);
                        }
                    }
                    for st in &np.states {
                        if table.is_some() {
                            // the states are not used: each is its own equation
                            add(solver, st.sd, one);
                            continue;
                        }
                        add(solver, st.sd, one * st.g + j * st.c);
                        if let Some((s, v)) = st.pair {
                            add(solver, s, one * v);
                        }
                        if let Some((s, k)) = st.inj {
                            add(solver, s[0], -one * k);
                            add(solver, s[1], one * k);
                            add(solver, s[2], -one * (k * np.z0));
                        }
                    }
                    if table.is_none() {
                        for (s, c) in &np.out {
                            add(solver, *s, -one * *c);
                        }
                    }
                }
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
                    o.small_signal(&mut st, x, gmin);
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
                Elem::Switch { br, model, on, .. } => thermal(&mut out,name,"thermal",br.p,br.n,switch_state_g(model,v(br.ctrl[1].cp)-v(br.ctrl[1].cn),*on).0),
                Elem::Res { a, b, g, .. } => thermal(&mut out, name, "thermal", *a, *b, *g),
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
                Elem::Bjt { op, br, .. } => {
                    let pol = op.polarity;
                    let (ci, bi, ei) = (br[0].p, br[1].p, br[1].n);
                    let ev = op.eval(pol * (v(bi) - v(ei)), pol * (v(bi) - v(ci)), gmin);
                    out.push(NoiseSource { device: name.into(), kind: "shot ic".into(), p: ci, n: ei, white: shot(ev.it), flicker: 0.0, exponent:1., model: None });
                    out.push(NoiseSource { device: name.into(), kind: "shot ib".into(), p: bi, n: ei, white: shot(ev.ibe), flicker: op.m.kf * ev.ibe.abs().powf(op.m.af), exponent:1., model: None });
                    if let Some(d) = self.ckt.find_device(name) {
                        if let Kind::Bjt { c, b, e, .. } = &self.ckt.devices[d].kind {
                            for (ext, int, g, kind) in [(idx(*c), ci, op.gc, "thermal rc"), (idx(*b), bi, op.gb, "thermal rb"), (idx(*e), ei, op.ge, "thermal re")] {
                                if g > 0.0 {
                                    thermal(&mut out, name, kind, ext, int, g);
                                }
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
                Elem::Mos { op, br, .. } => {
                    let pol = op.polarity;
                    let (d, s, b) = (br[0].p, br[0].n, br[1].p);
                    let g = br[0].ctrl[0].cp;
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
                o.small_signal(&mut st, x, gmin);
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
                Elem::Cryo(m) => {
                    let op=m.at(x);
                    let mut vars=vec![("id",op.id),("gm",op.did_dv[1]),("gds",op.did_dv[0]),("gmbs",op.did_dv[3]),
                        ("qd",op.charge[0]),("qg",op.charge[1]),("qs",op.charge[2]),("qb",op.charge[3])];
                    if let Some(log)=op.ln_abs_id { vars.push(("ln_abs_id",log)); }
                    out.push((name.to_string(),vars));
                }
                Elem::Mos { op, br, .. } => {
                    let pol = op.polarity;
                    let (d, s, b) = (br[0].p, br[0].n, br[1].p);
                    let g = br[0].ctrl[0].cp;
                    let (vg, vd, vb) = (pol * (v(g) - v(s)), pol * (v(d) - v(s)), pol * (v(b) - v(s)));
                    let ev = op.eval(vg, vd, vb);
                    let region = if ev.ids == 0.0 { 0.0 } else if vd.abs() >= ev.vdsat { 2.0 } else { 1.0 };
                    let (cgs,cgd,cgb)=if op.conserved_charge {
                        let q=op.terminal_charges(vg,vd,vb)[0];
                        (q.d.iter().sum(),-q.d[1],-q.d[2])
                    } else {
                        let (gs,gd,gb)=if !ev.reversed { op.meyer(vg-ev.von,vd,ev.vdsat) } else {
                            let (gs,gd,gb)=op.meyer(vg-vd-ev.von,-vd,ev.vdsat);
                            (gd,gs,gb)
                        };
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
fn switch_limit(m: &SwitchModel, vc: f64, old: f64) -> f64 {
    let w = m.vh.abs().max(1e-3);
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
        let (g, dg) = switch_state_g(m, old, false);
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
    let w = m.vh.abs().max(1e-3);
    let x = ((vc - m.vt) / w).clamp(-1.0, 1.0);
    let s = 0.5 + 0.75 * x - 0.25 * x * x * x;
    let ds = if x.abs() < 1.0 { (0.75 - 0.75 * x * x) / w } else { 0.0 };
    let (lon, loff) = ((1.0 / m.ron).ln(), (1.0 / m.roff).ln());
    let g = (loff + (lon - loff) * s).exp();
    (g, g * (lon - loff) * ds)
}
