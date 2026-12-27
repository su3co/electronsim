//! The analyses: operating point, DC sweep, AC, transient, noise and
//! transfer function.

use crate::circuit::{Analysis, Circuit, DcSweep, Kind, Node, SweepKind};
use crate::engine::{Engine, Load};
use crate::sparse::Solver;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;

/// A converged DC solution.
#[derive(Clone, Debug)]
pub struct OpPoint {
    pub x: Vec<f64>,
    pub iterations: usize,
    /// How it was reached: `newton`, `gmin stepping`, `device gmin stepping`,
    /// `source stepping` or `pseudo-transient`.
    pub method: &'static str,
}

#[derive(Clone, Debug)]
pub struct DcResult {
    /// Name and values of the (inner) swept source.
    pub sweep: String,
    pub values: Vec<f64>,
    /// Second sweep, when there is one: its value at each point.
    pub outer: Option<(String, Vec<f64>)>,
    /// One solution vector per point.
    pub x: Vec<Vec<f64>>,
}

#[derive(Clone, Debug)]
pub struct AcResult {
    pub freqs: Vec<f64>,
    /// One complex solution vector per frequency.
    pub x: Vec<Vec<Complex64>>,
}

#[derive(Clone, Debug)]
pub struct TranResult {
    pub time: Vec<f64>,
    /// One solution vector per time point.
    pub x: Vec<Vec<f64>>,
    pub accepted: usize,
    pub rejected: usize,
    /// Newton iterations in total.
    pub iterations: usize,
}

#[derive(Clone, Debug)]
pub struct NoiseResult {
    pub freqs: Vec<f64>,
    /// Output noise density (V^2/Hz).
    pub output: Vec<f64>,
    /// Input-referred density (V^2/Hz or A^2/Hz, by the kind of the input).
    pub input: Vec<f64>,
    /// |gain|^2 from the input source to the output.
    pub gain2: Vec<f64>,
    /// Output density of each source: (device, kind, values).
    pub contributions: Vec<(String, String, Vec<f64>)>,
    /// Integrated output noise over the band (V^2).
    pub total_output: f64,
    /// Integrated input-referred noise over the band.
    pub total_input: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TfResult {
    pub gain: f64,
    pub input_resistance: f64,
    pub output_resistance: f64,
}

/// Poles and zeros (rad/s) of a transfer function, with its gain at zero
/// frequency (infinite with a pole there, zero with a zero there).
#[derive(Clone, Debug)]
pub struct PzResult {
    pub poles: Vec<Complex64>,
    pub zeros: Vec<Complex64>,
    pub gain: f64,
}

/// The S-parameters of a circuit over frequency.
#[derive(Clone, Debug)]
pub struct SpResult {
    pub freqs: Vec<f64>,
    /// One row-major `n x n` matrix per frequency.
    pub s: Vec<Vec<Complex64>>,
    pub n: usize,
    /// Reference resistance of the first port.
    pub z0: f64,
    /// Reference resistance of every port (they may differ: the waves are
    /// then power waves, `a = (v + z0 i) / (2 sqrt(z0))`).
    pub z0s: Vec<f64>,
}

/// S-parameters of `ckt` seen from `ports` (pairs of nodes), every port
/// with the reference resistance `z0`: the small-signal response at the
/// operating point with each port terminated in `z0` and driven in turn.
/// The AC values of the circuit's own sources play no part.
#[allow(clippy::too_many_arguments)]
pub fn sparams(ckt: &Circuit, ports: &[(Node, Node)], z0: f64, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
    if ports.is_empty() || !(z0 > 0.0) {
        bail!("an S-parameter analysis needs at least one port and a positive reference resistance");
    }
    let mut c = ckt.clone();
    for (k, (p, n)) in ports.iter().enumerate() {
        if p == n {
            bail!("port {} is between a node and itself", k + 1);
        }
        c.add(&format!("r#port{}", k + 1), Kind::Resistor { a: *p, b: *n, r: z0, tc1: 0.0, tc2: 0.0 });
    }
    let mut e = Engine::new(c)?;
    let ports: Vec<(Node, Node, f64)> = ports.iter().map(|(p, n)| (*p, *n, z0)).collect();
    e.sp_terminated(&ports, &sweep_points(kind, points, fstart, fstop)?)
}

impl Engine {
    /// S-parameters between ports `(p, n, z0)` that the circuit already
    /// terminates in their reference resistances: one ampere is driven into
    /// each port in turn at the operating point, and
    /// `S_ij = 2 v_i / sqrt(z0_i z0_j) - delta_ij`. The circuit's own
    /// sources are off.
    pub fn sp_terminated(&mut self, ports: &[(Node, Node, f64)], freqs: &[f64]) -> Result<SpResult> {
        let op = self.op()?;
        let mut solver = self.complex_solver();
        let np = ports.len();
        let zero = Complex64::new(0.0, 0.0);
        let mut out = SpResult { freqs: freqs.to_vec(), s: Vec::with_capacity(freqs.len()), n: np, z0: ports[0].2, z0s: ports.iter().map(|p| p.2).collect() };
        for f in freqs {
            self.load_ac(&op.x, 2.0 * std::f64::consts::PI * f, &mut solver);
            solver.factor()?;
            let mut m = vec![zero; np * np];
            for j in 0..np {
                // one ampere into port j, every port loaded with its reference resistance
                let mut x = vec![zero; self.n];
                if ports[j].0 > 0 {
                    x[ports[j].0 - 1] += 1.0;
                }
                if ports[j].1 > 0 {
                    x[ports[j].1 - 1] -= 1.0;
                }
                solver.solve(&mut x);
                let v = |node: Node| if node > 0 { x[node - 1] } else { zero };
                for i in 0..np {
                    m[i * np + j] = (v(ports[i].0) - v(ports[i].1)) * (2.0 / (ports[i].2 * ports[j].2).sqrt()) - if i == j { 1.0 } else { 0.0 };
                }
            }
            out.s.push(m);
        }
        Ok(out)
    }

    /// The `.sp` analysis: S-parameters between the RF ports of the circuit
    /// (voltage sources with `portnum`), each referred to its own `z0`.
    pub fn sp(&mut self, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
        let mut ports = self.ckt.ports.clone();
        if ports.is_empty() {
            bail!(".sp needs RF ports: give a voltage source `portnum 1`, another `portnum 2`, ... (and `z0` when the reference is not 50 ohm)");
        }
        ports.sort_by_key(|p| p.num);
        for (k, p) in ports.iter().enumerate() {
            if p.num != k + 1 {
                bail!("the ports are numbered {:?}: number them 1, 2, ... without a gap", ports.iter().map(|p| p.num).collect::<Vec<_>>());
            }
        }
        let pn: Vec<(Node, Node, f64)> = ports.iter().map(|p| (p.p, p.n, p.z0)).collect();
        self.sp_terminated(&pn, &sweep_points(kind, points, fstart, fstop)?)
    }
}

/// Frequencies of a sweep.
pub fn sweep_points(kind: SweepKind, points: usize, start: f64, stop: f64) -> Result<Vec<f64>> {
    if !(start > 0.0 || kind == SweepKind::Lin) || stop < start || points == 0 {
        bail!("a frequency sweep needs 0 < fstart <= fstop and at least one point");
    }
    Ok(match kind {
        SweepKind::Lin => (0..points).map(|i| if points == 1 { start } else { start + (stop - start) * i as f64 / (points - 1) as f64 }).collect(),
        SweepKind::Dec | SweepKind::Oct => {
            let base: f64 = if kind == SweepKind::Dec { 10.0 } else { 2.0 };
            let n = ((stop / start).ln() / base.ln() * points as f64 - 1e-9).ceil() as usize;
            (0..=n).map(|i| (start * base.powf(i as f64 / points as f64)).min(stop)).collect()
        }
    })
}

/// What kept Newton's iteration from converging, for its message.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Stall {
    Start,
    /// A device limited the step of its voltages.
    Limiting,
    /// An unknown changed by more than its tolerance (unknown, change, tolerance).
    Change(usize, f64, f64),
    /// An equation did not hold (unknown, residual, tolerance).
    Balance((usize, f64, f64)),
}

/// The conductance gmin stepping starts from (S), and the largest factor
/// between two of its steps: ngspice's.
const GMIN_START: f64 = 1e-2;
const GMIN_FACTOR: f64 = 10.0;
/// The factor below which a failed step of gmin stepping is not divided
/// again (ngspice's).
const LEAST_FACTOR: f64 = 1.00005;
/// The first step of the pseudo-transient, as a part of the ramp of the
/// sources, and the part of it below which a step is not divided again
/// (SPICE gives up a transient when its step is 1e-9 of the largest).
const RAMP_STEP: f64 = 1e-3;
const LEAST_STEP: f64 = 1e-9;
/// The iterations one method of the operating point may take, in units of
/// `itl1`: a search whose steps keep succeeding without getting anywhere
/// ends.
const BUDGET: usize = 100;
/// Of the unknowns that never stand still in a solve, how many are asked
/// whether rounding explains it (the ones furthest above their tolerances).
const RESTLESS: usize = 100;

impl Engine {
    /// Newton iteration from `x`. Returns the iteration count.
    pub(crate) fn newton(&mut self, x: &mut Vec<f64>, ld: Load, maxit: usize) -> Result<usize> {
        self.newton_with_current(x,ld,maxit,&[])
    }

    /// Newton's iteration from `x`, with `current` added to the right-hand
    /// side. Returns the number of solutions of the linearised equations.
    ///
    /// The iteration has converged when two things hold, as in SPICE and in
    /// Spectre. The last solution changed every unknown by less than
    /// `reltol` of its value plus `vntol` (a voltage) or `abstol` (a
    /// current), with no device limiting its voltages. And, in a DC
    /// solution, the equations themselves hold at the result: Kirchhoff's
    /// current law at every node, within `reltol` of the largest current
    /// into it plus `abstol` (see [`Engine::unbalanced`]). The first alone
    /// is met far from a solution where a large value makes its own
    /// tolerance large, or where a high gain makes every step short.
    ///
    /// Where the second cannot be met (the current of a model has a step at
    /// the solution, or `abstol` is below what its arithmetic resolves) the
    /// iteration comes to rest: a second solution in a row passes the first
    /// test with the equations no nearer to holding. It is accepted then,
    /// and [`Engine::rested`] says with what left. The same goes for the
    /// first test where the unknowns that fail it go on changing, twice in a
    /// row no less than before, by what the rounding of the equations moves
    /// them ([`Engine::rounding_of`]): a current that is the difference of two
    /// large ones, the node between two transistors that are off.
    ///
    /// Each solution of the linearised equations of a DC solve is refined
    /// (see [`Engine::refine`]).
    pub(crate) fn newton_with_current(&mut self, x:&mut Vec<f64>, ld:Load, maxit:usize, current:&[f64]) -> Result<usize> {
        let o = self.ckt.options.clone();
        let mut ld = ld;
        // linear equations are solved by their first solution: no second one to confirm it
        let exact = self.linear && !ld.uic;
        // (a time step is judged by its changes and by its truncation error)
        let balance = ld.dc && !exact;
        // the last solution changed nothing by more than its tolerance: the next load says whether the equations hold there
        let mut candidate = false;
        // (how far the equations were from holding there, for the next solution to be compared with)
        let mut rest: Option<f64> = None;
        // (the largest change of the solution before, relative to its tolerance, and how many times in a row it has not become less)
        let mut flicker: Option<(f64, usize)> = None;
        let mut stall = Stall::Start;
        self.rested = None;
        self.solver.strict = ld.dc;
        self.begin_solve();
        let mut it = 0;
        loop {
            self.load(x, &ld);
            if let Some(f) = self.fault.take() {
                bail!(f);
            }
            ld.init = false;
            let before = rest.take();
            if candidate {
                if self.noncon {
                    self.rested = None;
                    stall = Stall::Limiting;
                } else {
                    match self.unbalanced(x, current) {
                        None => return Ok(it),
                        Some(off) => {
                            // The iteration has come to rest above the tolerance: two solutions in a row
                            // within the tolerances of the one before, and the equations no nearer to
                            // holding at the second. The current of a device has a step there (a compiled
                            // model that takes another branch across zero volts), or `abstol` is below
                            // what the arithmetic of a model resolves: no iterate does better. (An
                            // iteration that is only slow, each step short against a high gain, brings
                            // the equations nearer at every step and goes on.)
                            let over = (off.1 / off.2).abs();
                            if before.is_some_and(|before| over >= before) {
                                self.rested = Some(Stall::Balance(off));
                                return Ok(it);
                            }
                            self.rested = None;
                            rest = Some(over);
                            stall = Stall::Balance(off);
                        }
                    }
                }
            }
            if it == maxit {
                break;
            }
            self.solver.factor()?;
            self.factored = true;
            let mut xn = self.rhs.clone();
            for (v,b) in xn.iter_mut().zip(current) { *v+=b; }
            self.solver.solve(&mut xn);
            if xn.iter().any(|v| !v.is_finite()) {
                bail!("the iteration diverged (non-finite solution)");
            }
            if ld.dc {
                self.refine(&mut xn, current);
            }
            it += 1;
            self.solves += 1;
            let mut conv = !self.noncon && (it > 1 || exact);
            if self.noncon {
                stall = Stall::Limiting;
            }
            // (`settled`: the last change is a tenth of what convergence asks, or less)
            let mut settled = !exact;
            let before = flicker.take();
            if conv && !exact {
                // (the unknowns that changed by more than their tolerance)
                let mut moved: Vec<(usize, f64, f64)> = Vec::new();
                for i in 0..self.n {
                    let tol = o.reltol * xn[i].abs().max(x[i].abs()) + if self.is_voltage[i] { o.vntol } else { o.abstol };
                    let d = (xn[i] - x[i]).abs();
                    if d > tol {
                        conv = false;
                        moved.push((i, d, tol));
                        if !balance {
                            break;
                        }
                    }
                    settled &= d <= 0.1 * tol;
                }
                if !moved.is_empty() {
                    moved.sort_by(|a, b| (b.1 / b.2).total_cmp(&(a.1 / a.2)));
                    let (i, d, tol) = moved[0];
                    stall = Stall::Change(i, d, tol);
                    let times = before.map_or(0, |(before, times)| if d / tol >= before { times + 1 } else { 0 });
                    // (each takes a solution with the matrix: in a large circuit the ones that moved the most stand for all)
                    if balance && times >= 2 && moved.iter().take(RESTLESS).all(|(i, d, tol)| *d <= tol + 2.0 * self.rounding_of(*i)) {
                        self.rested = Some(Stall::Change(i, if self.is_voltage[i] { d.max(self.rounding_of(i)) } else { d }, tol));
                        conv = true;
                    }
                    flicker = Some((d / tol, times));
                }
            }
            if conv && !balance {
                *x = xn;
                // Make the stored charges those of the solution. Where the last iteration moved the
                // solution by a tenth of the tolerance or less, the charges of the iterate before it are
                // that close too, and the devices are not evaluated once more for them.
                if !settled {
                    self.load(x, &ld);
                }
                return Ok(it);
            }
            // (the same saving in a DC solution: the equations held at the iterate before, a tenth of the tolerance away)
            if conv && settled && self.unbalanced(x, current).is_none() {
                *x = xn;
                return Ok(it);
            }
            candidate = conv;
            *x = xn;
        }
        let why = match stall {
            Stall::Limiting => self.blame.clone().unwrap_or_else(|| "a device still limits the step of its voltages".into()),
            Stall::Change(i, d, tol) => format!("{} still changes by {d:.3e} (tolerance {tol:.3e})", self.names[i]),
            Stall::Balance((i, r, tol)) if self.is_voltage[i] => format!("the currents into {} do not sum to zero: {r:.3e} A is left (tolerance {tol:.3e} A)", self.names[i].trim_start_matches("v(").trim_end_matches(')')),
            Stall::Balance((i, r, tol)) => format!("the equation of {} is off by {r:.3e} (tolerance {tol:.3e})", self.names[i]),
            Stall::Start => "no iteration was allowed".into(),
        };
        bail!("no convergence in {maxit} iterations: {why}")
    }

    /// A solver of the small-signal equations: the pattern of the circuit
    /// with complex numbers, and the factorisation the circuit's solver uses
    /// (a pattern found long at the operating point stays with the general one).
    fn complex_solver(&self) -> Solver<Complex64> {
        let mut solver: Solver<Complex64> = Solver::new(self.solver.pattern.clone(), self.names.clone());
        solver.method = self.solver.method;
        solver
    }

    /// The same solver for the batch module (it only fills its values).
    pub(crate) fn complex_solver_for_batch(&self) -> Solver<Complex64> {
        self.complex_solver()
    }

    /// The DC operating point.
    pub fn op(&mut self) -> Result<OpPoint> {
        self.op_for(false)
    }

    /// The operating point of a DC analysis, or (with `tran`) the one a
    /// transient starts from: sources at the value of their waveform at
    /// time zero, and the nodes of `.ic` held at their voltages, as SPICE
    /// holds them, through a large conductance that the transient removes.
    ///
    /// The search is the one of SPICE, in its order (ngspice's `CKTop`):
    /// Newton's iteration from the starting point (`itl1` iterations); gmin
    /// stepping, a conductance from every node to ground that is removed in
    /// steps whose size follows the iterations each step takes, a failed
    /// step being repeated from the last solution with a smaller one; the
    /// same on the conductance across the junctions of the devices; source
    /// stepping, the independent sources raised from zero by the same rule;
    /// and a pseudo-transient (see [`Engine::pseudo_transient`]). Every one
    /// starts from the same state and ends with Newton's iteration on the
    /// circuit as it is, so the answer of any of them passes the test of
    /// the first.
    pub fn op_for(&mut self, tran: bool) -> Result<OpPoint> {
        self.held = if tran { self.ckt.ics.iter().filter(|(node, _)| *node > 0).map(|(node, v)| (*node - 1, *v)).collect() } else { vec![] };
        let found = self.find_op(tran);
        self.held.clear();
        self.anchor = None;
        let op = found?;
        self.accept_switches(&op.x);
        let uncertain = self.note_rounding(&op.x);
        self.note_rest(uncertain);
        Ok(op)
    }

    fn find_op(&mut self, tran: bool) -> Result<OpPoint> {
        let o = self.ckt.options.clone();
        let dc = Load { tran_op: tran, ..Load::dc(o.gmin) };
        let nodesets: Vec<(usize, f64)> = self.ckt.nodesets.iter().filter(|(node, _)| *node > 0).map(|(node, v)| (*node - 1, *v)).collect();
        let mut failed: Vec<(&'static str, String)> = vec![];
        // (the iterations reported are those of the whole search)
        let begun = self.solves;
        // A solution in which a device sits far outside the sources is kept aside while the other methods
        // are asked: the equations of a compact model can hold at voltages that no circuit reaches, and
        // what tells the two apart is that the continuation from a quiet circuit ends at the other. (Only
        // a method that starts there can confirm it. Gmin stepping starts where Newton's iteration does,
        // from the voltages of `.nodeset`, and its first conductance is nothing beside the amperes such a
        // state draws: it can end in the same place for the same reason.)
        let mut aside: Option<(OpPoint, String)> = None;
        let mut x = self.cold_start(&nodesets);
        match self.first_solve(&mut x, dc, o.itl1, &nodesets) {
            Ok(iterations) => {
                let op = OpPoint { x, iterations, method: "newton" };
                match self.outside(&op.x) {
                    None => return Ok(op),
                    Some(what) => aside = Some((op, what)),
                }
            }
            // (linear equations have one solution or none: no other starting point finds another)
            Err(e) if self.linear => bail!("the operating point did not converge: {e}"),
            Err(e) => failed.push(("Newton's iteration", e.to_string())),
        }
        type Method = fn(&mut Engine, Load, &[(usize, f64)]) -> Result<Vec<f64>>;
        // (the last says whether the method starts from the circuit at rest, with its sources at zero)
        let mut methods: Vec<(&'static str, Method, bool)> = vec![];
        if o.gminsteps >= 1 {
            methods.push(("gmin stepping", |e, dc, sets| e.gmin_stepping(dc, sets, false), false));
        }
        // (the fixed schedule of SPICE3 has no second kind)
        if o.gminsteps == 1 {
            methods.push(("device gmin stepping", |e, dc, sets| e.gmin_stepping(dc, sets, true), false));
        }
        if o.srcsteps >= 1 {
            methods.push(("source stepping", Engine::source_stepping, true));
        }
        methods.push(("pseudo-transient", Engine::pseudo_transient, true));
        let mut agreed = false;
        for (method, run, quiet) in methods {
            let found = run(self, dc, &nodesets);
            self.anchor = None;
            match found {
                Ok(x) => {
                    let op = OpPoint { x, iterations: self.solves - begun, method };
                    match (self.outside(&op.x), &aside) {
                        (None, None) => return Ok(op),
                        (None, Some((other, what))) => {
                            self.warn(format!("the circuit equations have a second solution, with {what}: {} ended there, and the solution of {method} is returned", if other.method == "newton" { "Newton's iteration from the starting point" } else { other.method }));
                            return Ok(op);
                        }
                        (Some(what), None) => aside = Some((op, what)),
                        // the continuation from the quiet circuit ends there too: it is the circuit's own
                        (Some(_), Some((other, _))) if quiet && self.same(&other.x, &op.x) => {
                            agreed = true;
                            break;
                        }
                        (Some(_), Some(_)) => {}
                    }
                }
                Err(e) => failed.push((method, e.to_string())),
            }
        }
        if let Some((op, what)) = aside {
            // the devices as they are at that solution
            self.restart_at(&op.x, &dc);
            self.rested = None;
            if !agreed {
                self.warn(format!("the operating point has {what}, and no other solution was found: check that it is the state the circuit is meant to be in"));
            }
            return Ok(OpPoint { iterations: self.solves - begun, ..op });
        }
        // one reason for all of them (a matrix that is singular whatever the voltages) is said once
        let cause = |why: &str| why.find("singular matrix").map(|at| why[at..].to_string()).unwrap_or_else(|| why.to_string());
        let first = cause(&failed[0].1);
        if failed.iter().all(|(_, why)| cause(why) == first) {
            bail!("the operating point did not converge (Newton's iteration, gmin stepping, source stepping and the pseudo-transient all failed): {first}");
        }
        bail!("the operating point did not converge. {}", failed.iter().map(|(method, why)| format!("{method}: {why}")).collect::<Vec<_>>().join("; "))
    }

    /// The vector an operating point starts from: zero, with the voltages
    /// of `.nodeset` and of the held `.ic` nodes.
    fn cold_start(&self, nodesets: &[(usize, f64)]) -> Vec<f64> {
        let mut x = vec![0.0; self.n];
        for (i, v) in nodesets.iter().chain(&self.held) {
            x[*i] = *v;
        }
        x
    }

    /// Newton's iteration from a cold start: the junctions at their initial
    /// voltages in the first iteration and, as in SPICE, a first pass with
    /// the nodes of `.nodeset` held at their voltages through a large
    /// conductance. They are then released and the iteration goes on to a
    /// solution of the circuit's own equations: of several, the one next to
    /// the voltages asked for.
    fn first_solve(&mut self, x: &mut Vec<f64>, ld: Load, maxit: usize, nodesets: &[(usize, f64)]) -> Result<usize> {
        let cold = Load { init: true, ..ld };
        if nodesets.is_empty() {
            return self.newton(x, cold, maxit);
        }
        let ics = self.held.clone();
        // (a node with both keeps its `.ic`)
        self.held.extend(nodesets.iter().filter(|(i, _)| !ics.iter().any(|(j, _)| j == i)));
        let pass = self.newton(x, cold, maxit);
        self.held = ics;
        let first = pass.map_err(|e| anyhow!("with the nodes of .nodeset held: {e}"))?;
        Ok(first + self.newton(x, ld, maxit.saturating_sub(first).max(1))?)
    }

    /// One solve of a continuation from `x`: the first of a method starts cold.
    fn step(&mut self, x: &mut Vec<f64>, ld: Load, first: bool, nodesets: &[(usize, f64)]) -> Result<usize> {
        let maxit = self.ckt.options.itl2;
        if first { self.first_solve(x, ld, maxit, nodesets) } else { self.newton(x, ld, maxit) }
    }

    /// Gmin stepping: a conductance from every node to ground (or, with
    /// `devices`, the conductance across the junctions of the devices) that
    /// starts large and is removed in steps. As in ngspice the first is
    /// 1e-3 S and each next one a factor of at most ten smaller; the factor
    /// grows after a step that took a quarter of `itl2` iterations or
    /// fewer, shrinks after one that took more than three quarters, and
    /// after a step that failed the fourth root of it is tried from the
    /// last solution, until it is no factor at all. The first attempt
    /// starts as an operating point does, with the junctions at their
    /// initial voltages; when it fails, the next ones start from the
    /// circuit at rest (every voltage and every junction at zero), where a
    /// long line of stages has no gain to multiply an error with.
    /// `gminsteps` above one asks for SPICE3's schedule instead: that many
    /// decades, none repeated.
    fn gmin_stepping(&mut self, dc: Load, nodesets: &[(usize, f64)], devices: bool) -> Result<Vec<f64>> {
        let o = self.ckt.options.clone();
        let with = |g: f64| if devices { Load { gmin: g, ..dc } } else { Load { gshunt: g, ..dc } };
        let begun = self.solves;
        let mut x = self.cold_start(nodesets);
        let mut first = true;
        if o.gminsteps > 1 {
            let mut g = o.gmin * GMIN_FACTOR.powi(o.gminsteps as i32);
            for _ in 0..=o.gminsteps {
                self.step(&mut x, with(g), first, nodesets).map_err(|e| anyhow!("at {g:.3e} S: {e}"))?;
                first = false;
                g /= GMIN_FACTOR;
            }
        } else {
            let mut factor = GMIN_FACTOR;
            let mut last = GMIN_START;
            let mut g = last / factor;
            loop {
                if self.solves - begun > BUDGET * o.itl1 {
                    bail!("the conductance is still {g:.3e} S after {} iterations", self.solves - begun);
                }
                let mut trial = x.clone();
                match self.step(&mut trial, with(g), first, nodesets) {
                    Ok(it) => {
                        first = false;
                        x = trial;
                        if g <= o.gmin {
                            break;
                        }
                        if it <= o.itl2 / 4 {
                            factor = (factor * factor.sqrt()).min(GMIN_FACTOR);
                        }
                        if it > 3 * o.itl2 / 4 {
                            factor = factor.sqrt().max(LEAST_FACTOR);
                        }
                        last = g;
                        if g < factor * o.gmin {
                            factor = g / o.gmin;
                            g = o.gmin;
                        } else {
                            g /= factor;
                        }
                    }
                    Err(e) => {
                        if factor < LEAST_FACTOR {
                            bail!("no solution at {g:.3e} S, next to the one at {last:.3e} S: {e}");
                        }
                        factor = factor.sqrt().sqrt();
                        g = last / factor;
                        // (as ngspice restores its state: the last solution or, before there is one, the
                        // circuit at rest, with no junction at its initial voltage any more)
                        self.restart_at(&x, &with(last));
                        first = false;
                    }
                }
            }
        }
        // the circuit as it is
        self.newton(&mut x, dc, o.itl1)?;
        Ok(x)
    }

    /// Source stepping: the independent sources raised from zero. As in
    /// ngspice (the method of Gillespie) the first step is a thousandth of
    /// their values; a step that took a quarter of `itl2` iterations or
    /// fewer makes the next half as long again, one that took more than
    /// three quarters half as long, and a step that failed is repeated a
    /// tenth as long from the last solution. It starts from the circuit at
    /// rest; where the circuit with every source at zero does not converge
    /// by itself (a formula that is a source of its own), a conductance
    /// from every node to ground is added for it and removed in decades.
    /// `srcsteps` above one asks for SPICE3's schedule instead: that many
    /// equal steps. (`.nodeset` has no part in it: its voltages belong to
    /// the circuit with its sources on.)
    fn source_stepping(&mut self, dc: Load, _nodesets: &[(usize, f64)]) -> Result<Vec<f64>> {
        let o = self.ckt.options.clone();
        let at = |s: f64| Load { src_scale: s, ..dc };
        let begun = self.solves;
        // the circuit at rest: every voltage and every junction at zero, which is the solution without sources
        let mut x = vec![0.0; self.n];
        self.restart_at(&x, &at(0.0));
        if o.srcsteps > 1 {
            for i in 0..=o.srcsteps {
                let s = i as f64 / o.srcsteps as f64;
                self.newton(&mut x, at(s), o.itl2).map_err(|e| anyhow!("with the sources at {:.4} % of their values: {e}", 100.0 * s))?;
            }
            return Ok(x);
        }
        if self.newton(&mut x, at(0.0), o.itl2).is_err() {
            x = vec![0.0; self.n];
            self.restart_at(&x, &at(0.0));
            let mut g = o.gmin * 1e10;
            for _ in 0..=10 {
                self.newton(&mut x, Load { gshunt: g, ..at(0.0) }, o.itl2).map_err(|e| anyhow!("with the sources at zero and {g:.1e} S from every node to ground: {e}"))?;
                g /= 10.0;
            }
        }
        let (mut done, mut raise) = (0.0f64, 0.001f64);
        while done < 1.0 {
            if self.solves - begun > BUDGET * o.itl1 {
                bail!("the sources are still at {:.4} % of their values after {} iterations", 100.0 * done, self.solves - begun);
            }
            let s = (done + raise).min(1.0);
            let mut trial = x.clone();
            match self.newton(&mut trial, at(s), o.itl2) {
                Ok(it) => {
                    done = s;
                    x = trial;
                    if it <= o.itl2 / 4 {
                        raise *= 1.5;
                    }
                    if it > 3 * o.itl2 / 4 {
                        raise *= 0.5;
                    }
                }
                Err(e) => {
                    raise = (raise / 10.0).min(0.01);
                    if raise < 1e-7 {
                        bail!("the sources could not be raised beyond {:.4} % of their values: {e}", 100.0 * done);
                    }
                    self.restart_at(&x, &at(done));
                }
            }
        }
        Ok(x)
    }

    /// The pseudo-transient search of the operating point: the circuit is
    /// given a capacitor from every node to ground and its sources are
    /// ramped from zero, and the transient of that circuit is followed with
    /// backward Euler steps until the capacitors carry no current. Where
    /// gmin and source stepping change the circuit along a path that can
    /// end at a fold (a latch at its trip point, a circuit with positive
    /// feedback), the transient goes where the circuit itself would go.
    ///
    /// A step of length `h` is a DC solution with a conductance `C / h`
    /// from every node to its voltage of the step before. The ramp takes
    /// one unit of time and the first step is a thousandth of it (the first
    /// step of source stepping), with `C / h` of 1e-2 S (where gmin
    /// stepping starts). A step that took a quarter of `itl2` iterations or
    /// fewer doubles the next, one that took more than three quarters
    /// halves it, and a step that failed is repeated an eighth as long, the
    /// rule of the transient analysis. Once the sources are at their values
    /// and `C / h` is below `gmin`, Newton's iteration on the circuit as it
    /// is ends the search.
    fn pseudo_transient(&mut self, dc: Load, _nodesets: &[(usize, f64)]) -> Result<Vec<f64>> {
        let o = self.ckt.options.clone();
        let begun = self.solves;
        // (the transient starts from the circuit at rest)
        let mut x = vec![0.0; self.n];
        self.restart_at(&x, &Load { src_scale: 0.0, ..dc });
        let (mut t, mut h) = (0.0f64, RAMP_STEP);
        loop {
            let g = GMIN_START * RAMP_STEP / h;
            if t >= 1.0 && g <= o.gmin {
                break;
            }
            if self.solves - begun > BUDGET * o.itl1 {
                bail!("still at {:.4} % of the ramp of the sources, with {g:.3e} S for the capacitors, after {} iterations", 100.0 * t.min(1.0), self.solves - begun);
            }
            let ld = Load { gshunt: g, src_scale: (t + h).min(1.0), ..dc };
            self.anchor = Some(x.clone());
            let mut trial = x.clone();
            match self.newton(&mut trial, ld, o.itl2) {
                Ok(it) => {
                    x = trial;
                    t += h;
                    if it <= o.itl2 / 4 {
                        h *= 2.0;
                    }
                    if it > 3 * o.itl2 / 4 {
                        h *= 0.5;
                    }
                }
                Err(e) => {
                    h /= 8.0;
                    if h < RAMP_STEP * LEAST_STEP {
                        bail!("no step from {:.4} % of the ramp of the sources: {e}", 100.0 * t.min(1.0));
                    }
                    self.restart_at(&x, &ld);
                }
            }
        }
        self.anchor = None;
        self.newton(&mut x, dc, o.itl1)?;
        Ok(x)
    }

    /// DC sweep of one or two independent sources. Each point starts from
    /// the solution of the one before (`itl2` iterations); a point that
    /// does not converge from there, or lands far outside the sources when
    /// the one before was not, gets the whole search of an operating point
    /// before the sweep stops, as in SPICE. The swept sources have their own
    /// values again afterwards.
    pub fn dc_sweep(&mut self, sweeps: &[DcSweep]) -> Result<DcResult> {
        let mut own = vec![];
        for s in sweeps {
            own.push((s.source.clone(), self.source(&s.source)?));
        }
        let result = self.sweep_points(sweeps);
        for (name, src) in &own {
            self.put_source(name, src)?;
        }
        result
    }

    fn sweep_points(&mut self, sweeps: &[DcSweep]) -> Result<DcResult> {
        let o = self.ckt.options.clone();
        let points = |s: &DcSweep| -> Result<Vec<f64>> {
            if s.step == 0.0 || (s.stop - s.start) * s.step < 0.0 {
                bail!("sweep of {}: the step must be non-zero and point from start to stop", s.source);
            }
            let n = ((s.stop - s.start) / s.step + 1e-9).floor() as usize;
            Ok((0..=n).map(|i| s.start + s.step * i as f64).collect())
        };
        let inner = &sweeps[0];
        let iv = points(inner)?;
        let outer_vals = match sweeps.get(1) {
            Some(s) => points(s)?,
            None => vec![f64::NAN],
        };
        let mut out = DcResult { sweep: inner.source.clone(), values: vec![], outer: sweeps.get(1).map(|s| (s.source.clone(), vec![])), x: vec![] };
        for ov in &outer_vals {
            if let Some(s) = sweeps.get(1) {
                self.set_source(&s.source, *ov)?;
            }
            let mut prev: Option<Vec<f64>> = None;
            for v in &iv {
                self.set_source(&inner.source, *v)?;
                // continuation from the previous point (a step that takes a device from between the sources
                // to far outside them is not one: the search of an operating point then judges, see `find_op`)
                let near = prev.take().and_then(|before| {
                    let mut x = before.clone();
                    self.newton(&mut x, Load::dc(o.gmin), o.itl2).ok()?;
                    (self.outside(&x).is_none() || self.outside(&before).is_some()).then_some(x)
                });
                if near.is_some() {
                    self.note_rest(false);
                }
                let x = match near {
                    Some(x) => x,
                    None => match self.op() {
                        Ok(op) => op.x,
                        Err(e) => {
                            let at = match sweeps.get(1) {
                                Some(s) => format!("{} = {v} ({} = {ov})", inner.source, s.source),
                                None => format!("{} = {v}", inner.source),
                            };
                            bail!("the DC sweep stopped at {at}, after {} of {} points: {e}", out.x.len(), iv.len() * outer_vals.len());
                        }
                    },
                };
                self.accept_switches(&x);
                prev = Some(x.clone());
                out.values.push(*v);
                if let Some((_, vals)) = &mut out.outer {
                    vals.push(*ov);
                }
                out.x.push(x);
            }
        }
        Ok(out)
    }

    /// Small-signal frequency response around the operating point.
    pub fn ac(&mut self, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<AcResult> {
        let op = self.op()?;
        let freqs = sweep_points(kind, points, fstart, fstop)?;
        // On a batch device: every frequency as one system of a batch, when
        // the equations have the form for it and the recorded program serves
        // the matrix (not a mesh).
        if let Some(dev) = self.batch.clone()
            && self.solver.pattern.long != Some(true)
            && let Some(ss) = self.small_signal(&op.x)
        {
            let omegas: Vec<f64> = freqs.iter().map(|f| 2.0 * std::f64::consts::PI * f).collect();
            let pattern = self.solver.pattern.clone();
            let names = &self.names;
            let (lu, _) = crate::sparse::Lu::analyze(&pattern, &ss.values(omegas[omegas.len() / 2]), &|i| names.get(i).cloned().unwrap_or_else(|| format!("unknown {i}")))?;
            let all: Vec<usize> = (0..self.n).collect();
            let x = crate::batch::solve(dev.as_ref(), &lu, &pattern, std::slice::from_ref(&ss), &omegas, &all)?;
            return Ok(AcResult { freqs, x: x.into_iter().next().unwrap_or_default() });
        }
        let mut solver = self.complex_solver();
        let mut out = AcResult { freqs: freqs.clone(), x: Vec::with_capacity(freqs.len()) };
        for f in &freqs {
            let mut rhs = self.load_ac(&op.x, 2.0 * std::f64::consts::PI * f, &mut solver);
            solver.factor()?;
            solver.solve(&mut rhs);
            out.x.push(rhs);
        }
        Ok(out)
    }

    /// Transient analysis from the operating point (or, with `uic`, from
    /// the initial conditions), with adaptive time steps.
    pub fn tran(&mut self, tstep: f64, tstop: f64, tstart: f64, tmax: Option<f64>, uic: bool) -> Result<TranResult> {
        if !(tstop > 0.0) || !(tstep > 0.0) {
            bail!("a transient analysis needs positive tstep and tstop");
        }
        let o = self.ckt.options.clone();
        let x = if uic {
            self.start_uic()
        } else {
            let op = self.op_for(true)?;
            self.start_transient(&op.x, o.gmin);
            op.x
        };
        self.integrate(tstep,tstop,tstart,tmax,x)
    }

    /// Same topology, DC sources, and temperature as the cached solution.
    /// The caller may change capacitors and the waveform after time zero.
    pub(crate) fn tran_from_bias(&mut self, step:f64, stop:f64, bias:&[f64]) -> Result<TranResult> {
        let ld = Load { tran_op:true, ..Load::dc(self.ckt.options.gmin) };
        // A new instance's junction limiters start at zero. Bring them to
        // the saved bias before sampling its charge history.
        for _ in 0..self.ckt.options.itl1 {
            self.load(bias,&ld);
            if !self.noncon {
                self.start_transient(bias,ld.gmin);
                return self.integrate(step,stop,0.,Some(step),bias.to_vec());
            }
        }
        bail!("device voltage limiting did not settle at the cached operating point")
    }

    fn integrate(&mut self, tstep:f64, tstop:f64, tstart:f64, tmax:Option<f64>, mut x:Vec<f64>) -> Result<TranResult> {
        let o = self.ckt.options.clone();
        let hmax = tmax.unwrap_or_else(|| tstep.min((tstop - tstart) / 50.0)).min(tstop);
        let hmin = 1e-13 * tstop;
        let mut bps = self.breakpoints(tstop);
        bps.push(tstop);
        let mut next_bp = 0usize;
        let mut res = TranResult { time: vec![], x: vec![], accepted: 0, rejected: 0, iterations: 0 };
        if tstart <= 0.0 {
            res.time.push(0.0);
            res.x.push(x.clone());
        }
        let mut t = 0.0;
        let mut h = (hmax / 10.0).min(tstep / 10.0).max(hmin * 10.0);
        let mut trap = false;
        let use_trap = o.method != "gear" && o.method != "euler";
        let delayed = self.has_delays();
        // the two points before the current one, each with the step that led away from it
        let mut xprev: Option<(Vec<f64>, f64)> = None;
        let mut older: Option<(Vec<f64>, f64)> = None;
        // the largest magnitude each voltage has had, and the largest of all
        let mut vmax: Vec<f64> = (0..self.n).map(|i| if self.is_voltage[i] { x[i].abs() } else { 0.0 }).collect();
        let mut vglob = vmax.iter().copied().fold(0.0f64, f64::max);
        while t < tstop * (1.0 - 1e-12) {
            while next_bp < bps.len() && bps[next_bp] <= t * (1.0 + 1e-12) + 1e-300 {
                next_bp += 1;
            }
            let bp = bps.get(next_bp).copied().unwrap_or(tstop);
            h = h.min(hmax);
            let mut at_bp = false;
            if t + h >= bp * (1.0 - 1e-12) || bp - (t + h) < 0.1 * h {
                h = bp - t;
                at_bp = true;
            }
            // predictor: linear extrapolation of the last two points
            let xp: Option<Vec<f64>> = xprev.as_ref().map(|(xo, ho)| (0..self.n).map(|i| x[i] + (x[i] - xo[i]) * h / ho).collect());
            let mut xn = xp.clone().unwrap_or_else(|| x.clone());
            let gear = o.method == "gear" && xprev.is_some();
            let ld = if gear {
                Load::gear(h, xprev.as_ref().unwrap().1, t + h, o.gmin)
            } else { Load { dc: false, a2: 0.0, a0: if trap { 2.0 / h } else { 1.0 / h }, trap, time: t + h, src_scale: 1.0, gmin: o.gmin, gshunt: 0.0, init: false, uic: false, tran_op: false, noise_corrector: false } };
            match self.newton(&mut xn, ld, o.itl4.max(10)) {
                Err(e) => {
                    res.rejected += 1;
                    h /= 8.0;
                    trap = false;
                    if h < hmin {
                        bail!("transient analysis: the time step fell below {hmin:.3e} s at t = {t:.6e} s ({e})");
                    }
                    continue;
                }
                Ok(it) => {
                    res.iterations += it;
                    // The local error of the step, relative to the size of each signal: the largest it has
                    // had so far, and at least a hundredth of the largest voltage of the circuit. (Relative
                    // to its value at this instant, a node that rests near 0 V between its swings, or an
                    // internal node of a transistor model with microvolts on it, would ask for steps that
                    // resolve microvolts: seven times the steps on a logic circuit.)
                    //
                    // The trapezoidal rule leaves h^3 x''' / 12 per step. With three points behind this one
                    // the third derivative is taken from the divided differences of the four; until then
                    // (the first steps after a corner of a source, and backward-Euler steps, whose error is
                    // h^2 x'' / 2) the distance to the linear predictor stands for it. A circuit with a
                    // transmission line keeps the predictor's measure throughout: the line reads its past
                    // on straight lines between time points, an error of h^2 x'' / 8 that the third
                    // derivative does not see.
                    let mut err = 0.0f64;
                    let floor = 0.01 * vglob;
                    let third = (trap || gear) && !delayed && older.is_some() && xprev.is_some();
                    if third {
                        let ((x1, h1), (x2, h2)) = (xprev.as_ref().unwrap(), older.as_ref().unwrap());
                        // The derivative of the quadratic interpolant at the new point
                        // misses h(h+h1) times the third divided difference.
                        let scale = if gear { h * (h + h1) / ld.a0 } else { h * h * h / 2.0 } / (h + h1 + h2);
                        for i in 0..self.n {
                            if self.is_voltage[i] {
                                let (d1a, d1b, d1c) = ((xn[i] - x[i]) / h, (x[i] - x1[i]) / h1, (x1[i] - x2[i]) / h2);
                                let (d2a, d2b) = ((d1a - d1b) / (h + h1), (d1b - d1c) / (h1 + h2));
                                let tol = o.reltol * xn[i].abs().max(vmax[i]).max(floor) + o.vntol;
                                err = err.max(scale * (d2a - d2b).abs() / tol);
                            }
                        }
                    } else if let Some(xp) = &xp {
                        for i in 0..self.n {
                            if self.is_voltage[i] {
                                let tol = o.reltol * xn[i].abs().max(xp[i].abs()).max(vmax[i]).max(floor) + o.vntol;
                                err = err.max((xn[i] - xp[i]).abs() / tol);
                            }
                        }
                    }
                    // the step that would have met the tolerance, as a factor of this one
                    let ratio = err / o.trtol;
                    let fit = if ratio > 0.0 { 0.9 / if third { ratio.cbrt() } else { ratio.sqrt() } } else { 2.0 };
                    // A linear circuit whose factorisation takes much longer than a solve (a mesh, with one
                    // of faer's factorisations) keeps its matrix: the step only halves or doubles, with room
                    // between the two, and steps of equal length share one factorisation.
                    let keep = self.linear && self.solver.in_use().is_general();
                    // (a step is taken again when it should have been markedly shorter: with the third
                    // derivative known, 0.6 of it, which is three times the error asked for)
                    if fit < if third { 0.6 } else { 0.45 } && h > 16.0 * hmin && !at_bp_forced(h, hmin) {
                        res.rejected += 1;
                        h *= if keep { if fit < 0.1125 { 0.25 } else { 0.5 } } else { fit.clamp(0.2, 0.7) };
                        continue;
                    }
                    self.accept(&xn);
                    res.accepted += 1;
                    t += h;
                    for i in 0..self.n {
                        if self.is_voltage[i] && xn[i].abs() > vmax[i] {
                            vmax[i] = xn[i].abs();
                            vglob = vglob.max(vmax[i]);
                        }
                    }
                    // time points asked for by elements (wave corners arriving at the end of a line)
                    for tb in self.take_breakpoints() {
                        if tb > t + 10.0 * hmin && tb < tstop {
                            let pos = bps.partition_point(|b| *b < tb);
                            let near = |b: Option<&f64>| b.is_some_and(|b| (*b - tb).abs() <= 1e-9 * tstop.max(tb));
                            if !near(bps.get(pos)) && !(pos > 0 && near(bps.get(pos - 1))) {
                                bps.insert(pos, tb);
                            }
                        }
                    }
                    if t >= tstart {
                        res.time.push(t);
                        res.x.push(xn.clone());
                    }
                    older = xprev.take();
                    xprev = Some((std::mem::replace(&mut x, xn), h));
                    let grow = fit;
                    h *= if !keep {
                        grow.clamp(0.3, 2.0)
                    } else if grow >= 3.0 {
                        2.0
                    } else if grow >= 1.0 {
                        1.0
                    } else {
                        0.5
                    };
                    if at_bp {
                        // a corner of a source: restart with a short backward-Euler step (no smooth history
                        // crosses the corner: the following steps are judged by the predictor until three
                        // points lie behind them again)
                        trap = false;
                        let gap = bps.get(next_bp + 1).copied().unwrap_or(tstop) - t;
                        h = h.min(0.05 * gap.max(hmin * 100.0)).min(hmax / 10.0).max(hmin * 10.0);
                        xprev = None;
                        older = None;
                    } else {
                        trap = use_trap;
                    }
                }
            }
        }
        Ok(res)
    }

    /// Noise analysis: output density at the node pair, referred to the
    /// input source, with the contribution of every device.
    #[allow(clippy::too_many_arguments)]
    pub fn noise(&mut self, out: usize, reference: usize, input: &str, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<NoiseResult> {
        let op = self.op()?;
        let freqs = sweep_points(kind, points, fstart, fstop)?;
        let sources = self.noise_sources(&op.x);
        let di = self.ckt.find_device(input).ok_or_else(|| anyhow!("noise: no source named {input:?}"))?;
        // where a unit input enters the right-hand side
        let input_rhs: Vec<(usize, f64)> = match &self.ckt.devices[di].kind {
            Kind::Vsource { .. } => vec![(self.unknown(&format!("i({})", self.ckt.devices[di].name)).unwrap(), 1.0)],
            Kind::Isource { p, n, .. } => [(*p, -1.0), (*n, 1.0)].into_iter().filter(|(node, _)| *node > 0).map(|(node, s)| (node - 1, s)).collect(),
            _ => bail!("noise: {input} is not an independent source"),
        };
        let mut solver = self.complex_solver();
        let mut r = NoiseResult { freqs: freqs.clone(), output: vec![], input: vec![], gain2: vec![], contributions: sources.iter().map(|s| (s.device.clone(), s.kind.clone(), vec![])).collect(), total_output: 0.0, total_input: 0.0 };
        let zero = Complex64::new(0.0, 0.0);
        for f in &freqs {
            let _ = self.load_ac(&op.x, 2.0 * std::f64::consts::PI * f, &mut solver);
            solver.factor()?;
            // adjoint: transfer impedance from every unknown's equation to the output
            let mut y = vec![zero; self.n];
            if out > 0 {
                y[out - 1] += 1.0;
            }
            if reference > 0 {
                y[reference - 1] -= 1.0;
            }
            solver.solve_transposed(&mut y);
            let at = |i: i32| if i < 0 { zero } else { y[i as usize] };
            let mut total = 0.0;
            // sources whose spectrum a compiled model gives
            let by_model = self.model_noise(*f);
            for (k, s) in sources.iter().enumerate() {
                let z = at(s.n) - at(s.p);
                let density = match s.model {
                    Some((e, src)) => by_model.iter().find(|(ei, _)| *ei == e).map(|(_, d)| d[src]).unwrap_or(0.0),
                    None => s.white + s.flicker / f.powf(s.exponent),
                };
                let d = z.norm_sqr() * density;
                r.contributions[k].2.push(d);
                total += d;
            }
            let gain: Complex64 = input_rhs.iter().map(|(i, s)| y[*i] * *s).sum();
            let g2 = gain.norm_sqr();
            r.output.push(total);
            r.gain2.push(g2);
            r.input.push(if g2 > 0.0 { total / g2 } else { f64::INFINITY });
        }
        for i in 1..freqs.len() {
            let df = freqs[i] - freqs[i - 1];
            r.total_output += 0.5 * (r.output[i] + r.output[i - 1]) * df;
            r.total_input += 0.5 * (r.input[i] + r.input[i - 1]) * df;
        }
        Ok(r)
    }

    /// Poles and zeros of the small-signal transfer function from an
    /// independent source to the voltage between `out` and `reference`, at
    /// the operating point.
    ///
    /// The linearised circuit is `(G + s C) x = b u`, `y = c^T x`. Its poles
    /// are the finite eigenvalues of the pencil `(G, -C)`; its zeros those
    /// of the pencil of the system matrix `[[G, -b], [c^T, 0]]` (the values
    /// of `s` at which an input gives no output). Both come from faer's
    /// dense LU and eigenvalue solvers on the shift-inverted matrices: the
    /// analysis is for circuits of up to a few thousand unknowns. Entries
    /// that are common to the two lists (modes the output does not see)
    /// cancel and are removed from both.
    pub fn pz(&mut self, out: usize, reference: usize, input: &str) -> Result<PzResult> {
        if self.ckt.devices.iter().any(|d| matches!(d.kind, Kind::Tline { .. } | Kind::Nport { .. })) {
            bail!("a pole-zero analysis needs a circuit of lumped elements: a transmission line or an S-parameter block has no finite set of poles");
        }
        let op = self.op()?;
        let di = self.ckt.find_device(input).ok_or_else(|| anyhow!("pz: no source named {input:?}"))?;
        let n = self.n;
        let mut solver = self.complex_solver();
        // G is the matrix at zero frequency, C the imaginary part at one radian per second
        let _ = self.load_ac(&op.x, 0.0, &mut solver);
        let g: Vec<f64> = solver.values.iter().map(|v| v.re).collect();
        let _ = self.load_ac(&op.x, 1.0, &mut solver);
        let c: Vec<f64> = solver.values.iter().map(|v| v.im).collect();
        let entries = solver.pattern.entries.clone();
        let mut b = vec![0.0; n];
        match &self.ckt.devices[di].kind {
            Kind::Vsource { .. } => b[self.unknown(&format!("i({})", self.ckt.devices[di].name)).unwrap()] = 1.0,
            Kind::Isource { p, n: nn, .. } => {
                if *p > 0 {
                    b[*p - 1] -= 1.0;
                }
                if *nn > 0 {
                    b[*nn - 1] += 1.0;
                }
            }
            _ => bail!("pz: {input} is not an independent source"),
        }
        let mut cv = vec![0.0; n];
        if out > 0 {
            cv[out - 1] += 1.0;
        }
        if reference > 0 {
            cv[reference - 1] -= 1.0;
        }
        // frequencies in units of w0, so that the two matrices have entries of one size
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (gn, cn) = (norm(&g), norm(&c));
        if cn == 0.0 {
            // no capacitor, no inductor: no dynamics
            return Ok(PzResult { poles: vec![], zeros: vec![], gain: self.tf(out, reference, input)?.gain });
        }
        let w0 = gn / cn;
        // The finite eigenvalues `s` of `A + s B` (`A = G`, `B = C`, or the system matrix with
        // the input and output lines added): with a shift `w0` on the positive real axis, where
        // a stable circuit has no pole, `(A + w0 B)^-1 B` has the eigenvalues `1 / (w0 - s)`,
        // and zero for every equation without dynamics. faer's dense LU and eigenvalue solver.
        let finite = |m: usize, with_io: bool| -> Result<Vec<Complex64>> {
            use faer::linalg::solvers::Solve;
            let mut a = faer::Mat::<f64>::zeros(m, m);
            let mut bm = faer::Mat::<f64>::zeros(m, m);
            for (k, (r, col)) in entries.iter().enumerate() {
                a[(*r as usize, *col as usize)] += g[k] + w0 * c[k];
                bm[(*r as usize, *col as usize)] += w0 * c[k];
            }
            if with_io {
                // the two added lines get the size of the other entries
                let scale = gn / (n as f64).sqrt();
                for i in 0..n {
                    a[(i, n)] = -b[i] * scale;
                    a[(n, i)] = cv[i] * scale;
                }
            }
            let mu = a.partial_piv_lu().solve(&bm).eigenvalues().map_err(|e| anyhow!("the eigenvalue solver failed: {e:?}"))?;
            if mu.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
                bail!("the circuit has a pole at the shift of the analysis ({w0:.3e} rad/s): it is unstable there");
            }
            let mut out = vec![];
            for x in mu {
                // in units of w0: mu = 1 / (1 - s / w0); nearly zero for an eigenvalue at infinity
                if x.norm() > 1e-10 {
                    let s = (Complex64::new(1.0, 0.0) - Complex64::new(1.0, 0.0) / x) * w0;
                    // tidy the imaginary part of a real eigenvalue
                    out.push(if s.im.abs() < 1e-9 * s.norm() { Complex64::new(s.re, 0.0) } else { s });
                }
            }
            Ok(out)
        };
        // An eigenvalue at infinity that roundoff has made finite (they come in blocks, and a
        // block of k is perturbed by the k-th root of the rounding error) is told from a root
        // by what the circuit does there: `u^T (G + s C)^-1 v` is evaluated with the sparse
        // solver, the candidate is polished by the secant rule, and it is kept if a root lies
        // where it was. The same step gives each root the full accuracy of the solver.
        let mut transfer = |s: Complex64, u: &[f64], v: &[f64]| -> Option<Complex64> {
            for k in 0..g.len() {
                solver.values[k] = Complex64::new(g[k], 0.0) + s * c[k];
            }
            solver.factor().ok()?;
            let mut x: Vec<Complex64> = v.iter().map(|q| Complex64::new(*q, 0.0)).collect();
            solver.solve(&mut x);
            let y: Complex64 = u.iter().zip(&x).map(|(a, q)| q * *a).sum();
            y.re.is_finite().then_some(y)
        };
        let floor = 1e-9 * w0;
        let polish = |z0: Complex64, f: &mut dyn FnMut(Complex64) -> Option<Complex64>| -> Option<Complex64> {
            let (mut a, mut b) = (z0, z0 + 1e-4 * z0.norm().max(1e3 * floor));
            let (mut fa, mut fb) = (f(a)?, f(b)?);
            for _ in 0..12 {
                if fb == fa || fb.norm() == 0.0 {
                    break;
                }
                let next = b - fb * (b - a) / (fb - fa);
                (a, fa) = (b, fb);
                b = next;
                fb = match f(b) {
                    Some(v) => v,
                    // the matrix is singular to rounding: this is the root
                    None => break,
                };
                if (b - a).norm() <= 1e-13 * b.norm().max(floor) {
                    break;
                }
            }
            ((b - z0).norm() <= 1e-2 * z0.norm().max(1e3 * floor)).then_some(if b.norm() < floor {
                Complex64::new(0.0, 0.0)
            } else if b.im.abs() < 1e-9 * b.norm() {
                Complex64::new(b.re, 0.0)
            } else {
                b
            })
        };
        // two fixed vectors without a pattern: a natural frequency of the circuit shows between them
        let probe = |seed: f64| -> Vec<f64> { (0..n).map(|i| ((i as f64 + 1.0) * seed).sin() + 0.1).collect() };
        let (u1, u2) = (probe(1.7), probe(2.9));
        let mut poles: Vec<Complex64> = finite(n, false)?.into_iter().filter_map(|z| polish(z, &mut |s| transfer(s, &u1, &u2).map(|y| if y.norm() > 0.0 { 1.0 / y } else { Complex64::new(f64::INFINITY, 0.0) }).or(Some(Complex64::new(0.0, 0.0))))).collect();
        let mut zeros: Vec<Complex64> = finite(n + 1, true)?.into_iter().filter_map(|z| polish(z, &mut |s| transfer(s, &cv, &b))).collect();
        // a root found twice (two candidates polished onto it) counts once per multiplicity seen
        let dedup = |v: &mut Vec<Complex64>| {
            let mut out: Vec<Complex64> = vec![];
            for z in v.drain(..) {
                if !out.iter().any(|o| (*o - z).norm() <= 1e-9 * z.norm().max(floor)) {
                    out.push(z);
                }
            }
            *v = out;
        };
        dedup(&mut poles);
        dedup(&mut zeros);
        // a mode that the output does not see, or the input does not move, is in both lists
        let mut k = 0;
        while k < poles.len() {
            let p = poles[k];
            match zeros.iter().position(|z| (*z - p).norm() <= 1e-6 * p.norm().max(1e-6 * w0)) {
                Some(j) => {
                    zeros.swap_remove(j);
                    poles.swap_remove(k);
                }
                None => k += 1,
            }
        }
        let order = |v: &mut Vec<Complex64>| v.sort_by(|x, y| x.norm().total_cmp(&y.norm()).then(x.im.total_cmp(&y.im)));
        order(&mut poles);
        order(&mut zeros);
        let at_zero = |v: &[Complex64]| v.iter().any(|s| s.norm() <= 1e-9 * w0);
        let gain = if at_zero(&poles) {
            f64::INFINITY
        } else if at_zero(&zeros) {
            0.0
        } else {
            self.tf(out, reference, input)?.gain
        };
        Ok(PzResult { poles, zeros, gain })
    }

    /// DC small-signal transfer function from a source to an output, with
    /// the input and output resistances.
    pub fn tf(&mut self, out: usize, reference: usize, input: &str) -> Result<TfResult> {
        let op = self.op()?;
        let di = self.ckt.find_device(input).ok_or_else(|| anyhow!("tf: no source named {input:?}"))?;
        let mut solver = self.complex_solver();
        let _ = self.load_ac(&op.x, 0.0, &mut solver);
        solver.factor()?;
        let zero = Complex64::new(0.0, 0.0);
        let vout = |x: &[Complex64]| (if out > 0 { x[out - 1] } else { zero } - if reference > 0 { x[reference - 1] } else { zero }).re;
        let mut rhs = vec![zero; self.n];
        let (gain, rin) = match &self.ckt.devices[di].kind {
            Kind::Vsource { .. } => {
                let br = self.unknown(&format!("i({})", self.ckt.devices[di].name)).unwrap();
                rhs[br] += 1.0;
                solver.solve(&mut rhs);
                (vout(&rhs), if rhs[br].re != 0.0 { -1.0 / rhs[br].re } else { f64::INFINITY })
            }
            Kind::Isource { p, n, .. } => {
                if *p > 0 {
                    rhs[*p - 1] -= 1.0;
                }
                if *n > 0 {
                    rhs[*n - 1] += 1.0;
                }
                solver.solve(&mut rhs);
                let vin = (if *n > 0 { rhs[*n - 1] } else { zero } - if *p > 0 { rhs[*p - 1] } else { zero }).re;
                (vout(&rhs), vin)
            }
            _ => bail!("tf: {input} is not an independent source"),
        };
        // output resistance: a unit current into the output with the input source at zero
        let mut rhs = vec![zero; self.n];
        if out > 0 {
            rhs[out - 1] += 1.0;
        }
        if reference > 0 {
            rhs[reference - 1] -= 1.0;
        }
        solver.solve(&mut rhs);
        Ok(TfResult { gain, input_resistance: rin, output_resistance: vout(&rhs) })
    }

    /// Run the analyses the netlist asks for.
    pub fn run_all(&mut self) -> Result<Vec<Outcome>> {
        let mut out = vec![];
        let mut orbit = None;
        for a in self.ckt.analyses.clone() {
            if !matches!(a,Analysis::Conversion(..) | Analysis::PhaseNoise(..) | Analysis::Pss(_)) { orbit = None; }
            out.push(match a {
                Analysis::Hb(opts) => Outcome::Harmonic(self.hb(&opts)?),
                Analysis::Pss(opts) => {
                    let r = self.pss(&opts)?;
                    orbit = Some((opts,out.len()));
                    Outcome::Pss(r)
                }
                Analysis::PhaseNoise(opts,offsets,method) => Outcome::Conversion(
                    if let Some((cached,i)) = &orbit && cached == &opts && let Outcome::Pss(r) = &out[*i] {
                        if !opts.oscillator { bail!("phase noise requires an oscillator"); }
                        self.phase_noise_at(r,&offsets,method)?
                    } else {
                        anyhow::ensure!(opts.oscillator,"phase noise requires an oscillator");
                        let r=self.pss(&opts)?;
                        self.phase_noise_at(&r,&offsets,method)?
                    }
                ),
                Analysis::Conversion(opts,spec) => Outcome::Conversion(
                    if let Some((cached,i)) = &orbit && cached == &opts && let Outcome::Pss(r) = &out[*i] {
                        self.conversion_at(r,&spec)?
                    } else { self.conversion(&opts,&spec)? }
                ),
                Analysis::Op => Outcome::Op(self.op()?),
                Analysis::Dc { sweeps } => Outcome::Dc(self.dc_sweep(&sweeps)?),
                Analysis::Ac { kind, points, fstart, fstop } => Outcome::Ac(self.ac(kind, points, fstart, fstop)?),
                Analysis::TranNoiseMoment { step,stop,low,high,out,reference,seeds,source,common_draws } => Outcome::Conversion(self.transient_noise_moment(step,stop,low,high,out,reference,&seeds,source.as_deref(),common_draws)?),
                Analysis::TranNoise(options) => Outcome::Tran(self.transient_noise(&options)?),
                Analysis::Tran { tstep, tstop, tstart, tmax, uic } => Outcome::Tran(self.tran(tstep, tstop, tstart, tmax, uic)?),
                Analysis::Noise { out: o, reference, input, kind, points, fstart, fstop } => Outcome::Noise(self.noise(o, reference, &input, kind, points, fstart, fstop)?),
                Analysis::Tf { out: o, reference, input } => Outcome::Tf(self.tf(o, reference, &input)?),
                Analysis::Sp { kind, points, fstart, fstop } => Outcome::Sp(self.sp(kind, points, fstart, fstop)?),
                Analysis::Pz { out: o, reference, input } => Outcome::Pz(self.pz(o, reference, &input)?),
            });
        }
        Ok(out)
    }
}

/// A step that cannot shrink further is taken as it is.
fn at_bp_forced(h: f64, hmin: f64) -> bool {
    h <= 32.0 * hmin
}

/// The result of one analysis.
#[derive(Clone, Debug)]
pub enum Outcome {
    Pss(crate::periodic::PssResult),
    Harmonic(crate::run::Table),
    Conversion(crate::run::Table),
    Op(OpPoint),
    Dc(DcResult),
    Ac(AcResult),
    Tran(TranResult),
    Noise(NoiseResult),
    Tf(TfResult),
    Sp(SpResult),
    Pz(PzResult),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::K_OVER_Q;
    use crate::parse::parse;
    use crate::sparse::Method;

    fn engine(netlist: &str) -> Engine {
        Engine::new(parse(netlist).unwrap()).unwrap()
    }
    fn v(e: &Engine, x: &[f64], name: &str) -> f64 {
        x[e.unknown(name).unwrap_or_else(|| panic!("{name} missing in {:?}", e.names))]
    }

    #[test]
    fn a_linear_circuit_keeps_its_factorisation() {
        // a ladder of resistors, capacitors and inductors: every element is linear
        let mut net = String::from("ladder\nV1 n0 0 pulse(0 1 1n 0.1n 0.1n 5n 20n)\n");
        for k in 0..40 {
            net += &format!("R{k} n{k} m{k} 2\nL{k} m{k} n{} 1n\nC{k} n{} 0 1p\n", k + 1, k + 1);
        }
        net += "Rl n40 0 50\n";
        let run = |reuse: bool, method: Method| {
            let mut e = engine(&net);
            assert!(e.linear && e.solver.reuse);
            e.solver.reuse = reuse;
            e.solver.method = method;
            let r = e.tran(10e-12, 6e-9, 0.0, Some(10e-12), false).unwrap();
            let out = e.unknown("v(n40)").unwrap();
            let v: Vec<f64> = r.x.iter().map(|x| x[out]).collect();
            (r, v, e.solver.factorisations)
        };
        let (kept, v_kept, few) = run(true, Method::Program);
        let (always, _, many) = run(false, Method::Program);
        // one solution per step (the equations are linear), and the same numbers to the last bit from fewer factorisations
        assert_eq!(kept.iterations, kept.accepted + kept.rejected);
        assert_eq!((&kept.time, &kept.x), (&always.time, &always.x));
        assert!(kept.time.len() > 500 && many > kept.time.len() && few < many, "{} steps, {few} against {many} factorisations", kept.time.len());
        // with the general factorisation the step only halves or doubles: a few matrices serve the whole run
        let (general, v_general, fewer) = run(true, Method::General);
        assert!(general.time.len() > 500 && fewer < 60, "{} steps, {fewer} factorisations", general.time.len());
        let at = |t: f64, r: &TranResult, v: &[f64]| {
            let i = r.time.partition_point(|x| *x < t).clamp(1, r.time.len() - 1);
            v[i - 1] + (v[i] - v[i - 1]) * (t - r.time[i - 1]) / (r.time[i] - r.time[i - 1])
        };
        // (the two runs take different steps, each within the tolerance of a step: 7e-3 of the signal)
        for k in 1..60 {
            let t = k as f64 * 0.1e-9;
            assert!((at(t, &kept, &v_kept) - at(t, &general, &v_general)).abs() < 5e-3, "t = {t}: {} {}", at(t, &kept, &v_kept), at(t, &general, &v_general));
        }
        // one nonlinear element and the matrix is new at every iteration
        let e = engine(&format!("{net}D1 n40 0 dm\n.model dm D (is=1e-14)\n"));
        assert!(!e.linear && !e.solver.reuse);
        // the netlist may ask for a factorisation
        let mut e = engine(&format!("{net}.options solver=general\n"));
        e.op().unwrap();
        assert_eq!(e.solver.in_use(), Method::General);
        assert!(parse(&format!("{net}.options solver=fast\n")).unwrap_err().to_string().contains("solver is auto, program, general or supernodal"));
    }

    #[test]
    fn both_factorisations_give_the_same_analyses() {
        // a mesh of resistors and capacitors fed through a source resistance, with a diode and a transistor on it
        let m = 9;
        let mut net = String::from("mesh\nV1 in 0 dc 1.2 ac 1 pulse(1.2 0.2 1n 0.2n 0.2n 3n 8n)\nRs in n0_0 5\n.model dm D (is=1e-14 cjo=1p rs=2)\n.model nch nmos (vto=0.5 kp=200u lambda=0.05 cgso=0.3n cgdo=0.3n)\n");
        for i in 0..m {
            for j in 0..m {
                if i + 1 < m {
                    net += &format!("Rx{i}_{j} n{i}_{j} n{}_{j} {}\n", i + 1, 10.0 + ((i * 7 + j * 3) % 11) as f64);
                }
                if j + 1 < m {
                    net += &format!("Ry{i}_{j} n{i}_{j} n{i}_{} {}\n", j + 1, 10.0 + ((i * 5 + j * 13) % 7) as f64);
                }
                net += &format!("C{i}_{j} n{i}_{j} 0 {}p\n", 1 + (i + j) % 3);
            }
        }
        net += &format!("D1 n{0}_{0} 0 dm\nM1 n4_4 n2_6 0 0 nch w=4u l=0.5u\nRl n{0}_0 0 200\n", m - 1);
        let run = |method: Method| {
            let mut e = engine(&net);
            e.solver.method = method;
            let op = e.op().unwrap();
            assert_eq!(e.solver.in_use(), method);
            let ac = e.ac(SweepKind::Dec, 3, 1e6, 1e10).unwrap();
            let out = e.unknown(&format!("v(n{0}_{0})", m - 1)).unwrap();
            let noise = e.noise(out, 0, "v1", SweepKind::Dec, 2, 1e6, 1e9).unwrap();
            let tran = e.tran(50e-12, 8e-9, 0.0, None, false).unwrap();
            (op.x, ac.x, noise.output, tran.time, tran.x, out)
        };
        let (op_p, ac_p, noise_p, time_p, tran_p, out) = run(Method::Program);
        let (op_g, ac_g, noise_g, time_g, tran_g, _) = run(Method::General);
        let close = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * (1e-9 + a.abs().max(b.abs()));
        assert!(op_p.iter().zip(&op_g).all(|(a, b)| close(*a, *b, 1e-9)), "operating point");
        for (xp, xg) in ac_p.iter().zip(&ac_g) {
            assert!(xp.iter().zip(xg).all(|(a, b)| (a - b).norm() <= 1e-9 * (1e-9 + a.norm())), "frequency response");
        }
        assert!(noise_p.iter().zip(&noise_g).all(|(a, b)| close(*a, *b, 1e-9)), "noise: {noise_p:?} {noise_g:?}");
        // the same time steps (the step control sees the same numbers), the same waveform
        assert_eq!(time_p.len(), time_g.len());
        assert!(time_p.iter().zip(&time_g).all(|(a, b)| close(*a, *b, 1e-12)));
        assert!(tran_p.iter().zip(&tran_g).all(|(a, b)| close(a[out], b[out], 1e-6)), "transient");
        // the pulse arrives at the far corner: the waveform is not flat
        let (lo, hi) = tran_p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x[out]), hi.max(x[out])));
        assert!(hi - lo > 0.1, "{lo} {hi}");
    }

    #[test]
    fn divider_and_bridge() {
        let mut e = engine("divider\nV1 in 0 10\nR1 in out 3k\nR2 out 0 1k\nI1 0 x 1m\nR3 x 0 2k\n");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(out)") - 2.5).abs() < 1e-12);
        assert!((v(&e, &op.x, "v(x)") - 2.0).abs() < 1e-12);
        // current through the source: 10 V / 4k, flowing out of its + terminal
        assert!((v(&e, &op.x, "i(v1)") + 2.5e-3).abs() < 1e-15);
        let tf = e.tf(e.ckt.find_node("out").unwrap(), 0, "v1").unwrap();
        assert!((tf.gain - 0.25).abs() < 1e-12 && (tf.input_resistance - 4e3).abs() < 1e-9 && (tf.output_resistance - 750.0).abs() < 1e-9);
    }

    #[test]
    fn controlled_sources() {
        let mut e = engine("controlled\nV1 a 0 1\nR1 a 0 1k\nE1 e 0 a 0 5\nRe e 0 1k\nG1 0 g a 0 2m\nRg g 0 1k\nVs a s 0\nRs s 0 500\nF1 0 f Vs 3\nRf f 0 1k\nH1 h 0 Vs 2k\nRh h 0 1k\n");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(e)") - 5.0).abs() < 1e-12);
        assert!((v(&e, &op.x, "v(g)") - 2.0).abs() < 1e-12);
        // 2 mA through Vs: F gives 6 mA into 1k, H gives 4 V
        assert!((v(&e, &op.x, "v(f)") - 6.0).abs() < 1e-12);
        assert!((v(&e, &op.x, "v(h)") - 4.0).abs() < 1e-12);
    }

    #[test]
    fn diode_operating_point_solves_the_diode_equation() {
        let mut e = engine("diode\nV1 in 0 5\nR1 in d 1k\nD1 d 0 dm\n.model dm D (is=1e-14 n=1)\n");
        let op = e.op().unwrap();
        let vd = v(&e, &op.x, "v(d)");
        let vt = K_OVER_Q * 300.15;
        let id = 1e-14 * ((vd / vt).exp() - 1.0);
        // Kirchhoff's law holds to the Newton tolerance (reltol = 1e-3 on the last update)
        assert!(((5.0 - vd) / 1e3 - id).abs() < 1e-3 * id, "vd {vd}");
        assert!(vd > 0.6 && vd < 0.75);
        // a hard case: a string of diodes from a current source
        let mut e = engine("string\nI1 0 a 1\nD1 a b dm\nD2 b c dm\nD3 c 0 dm\n.model dm D (is=1e-15 rs=0.1)\n");
        let op = e.op().unwrap();
        assert!(v(&e, &op.x, "v(a)") > 2.4 && v(&e, &op.x, "v(a)") < 3.5);
    }

    #[test]
    fn mos_inverter_transfer_curve() {
        let mut e = engine(
            "cmos inverter
Vdd vdd 0 3.3
Vin in 0 0
M1 out in 0 0 nch w=2u l=0.5u
M2 out in vdd vdd pch w=4u l=0.5u
.model nch nmos (vto=0.7 kp=120u lambda=0.05)
.model pch pmos (vto=-0.8 kp=50u lambda=0.05)
",
        );
        let r = e.dc_sweep(&[DcSweep { source: "vin".into(), start: 0.0, stop: 3.3, step: 0.05 }]).unwrap();
        let out: Vec<f64> = r.x.iter().map(|x| v(&e, x, "v(out)")).collect();
        assert!((out[0] - 3.3).abs() < 1e-6 && out[out.len() - 1].abs() < 1e-6);
        assert!(out.windows(2).all(|w| w[1] <= w[0] + 1e-9), "the transfer curve must fall");
        // switching threshold where both devices are saturated:
        // sqrt(bn/bp) (vm - vtn) = vdd - vm - |vtp| (lambda neglected)
        let k = (120e-6f64 * 4.0 / (50e-6 * 8.0)).sqrt();
        let vm = (3.3 - 0.8 + k * 0.7) / (1.0 + k);
        let i = out.iter().position(|o| *o < 1.65).unwrap();
        let cross = r.values[i - 1] + (r.values[i] - r.values[i - 1]) * (out[i - 1] - 1.65) / (out[i - 1] - out[i]);
        assert!((cross - vm).abs() < 0.02, "threshold {cross} vs {vm}");
    }

    #[test]
    fn bjt_amplifier_bias_and_gain() {
        let mut e = engine(
            "common emitter
Vcc vcc 0 12
Vin in 0 dc 0 ac 1
Cin in b 10u
R1 vcc b 100k
R2 b 0 22k
Rc vcc c 4.7k
Re e 0 1k
Ce e 0 100u
Q1 c b e qn
.model qn npn (is=1e-14 bf=200 vaf=100)
",
        );
        let op = e.op().unwrap();
        let (vb, ve, vc) = (v(&e, &op.x, "v(b)"), v(&e, &op.x, "v(e)"), v(&e, &op.x, "v(c)"));
        assert!(vb - ve > 0.55 && vb - ve < 0.75 && vc > ve + 1.0, "{vb} {ve} {vc}");
        let ic = (12.0 - vc) / 4.7e3;
        // mid-band gain: -gm (rc || ro), gm = ic / vt
        let vt = K_OVER_Q * 300.15;
        let ro = (100.0 + (vc - ve)) / ic;
        let gain = ic / vt * (4.7e3 * ro / (4.7e3 + ro));
        let ac = e.ac(SweepKind::Lin, 1, 10e3, 10e3).unwrap();
        let g = ac.x[0][e.unknown("v(c)").unwrap()].norm();
        assert!((g - gain).abs() < 0.03 * gain, "gain {g} vs {gain}");
    }

    #[test]
    fn rc_step_and_rlc_ringing() {
        let mut e = engine("rc\nV1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n");
        let r = e.tran(10e-6, 5e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for (t, x) in r.time.iter().zip(&r.x) {
            if *t > 1e-8 {
                let exact = 1.0 - (-(t - 0.5e-9) / 1e-3).exp();
                assert!((x[k] - exact).abs() < 2e-3, "t {t}: {} vs {exact}", x[k]);
            }
        }
        // series RLC released from a charged capacitor: decaying oscillation
        let mut e = engine("rlc\nC1 a 0 1u ic=1\nL1 a b 1m\nR1 b 0 2\n");
        let r = e.tran(1e-6, 2e-3, 0.0, Some(2e-6), true).unwrap();
        let k = e.unknown("v(a)").unwrap();
        let (alpha, w0) = (2.0 / (2.0 * 1e-3), 1.0 / (1e-3f64 * 1e-6).sqrt());
        let wd = (w0 * w0 - alpha * alpha).sqrt();
        for (t, x) in r.time.iter().zip(&r.x) {
            let exact = (-alpha * t).exp() * ((wd * t).cos() + alpha / wd * (wd * t).sin());
            assert!((x[k] - exact).abs() < 5e-3, "t {t}: {} vs {exact}", x[k]);
        }
    }

    #[test]
    fn gear_converges_quadratically_on_a_discharging_capacitor() {
        let mut last = 0.0;
        for steps in [32, 64, 128, 256] {
            let mut e = engine("RC decay
R1 x 0 1
C1 x 0 1 ic=1
.options method=gear
");
            let h = 1.0 / steps as f64;
            let r = e.tran(h, 1.0, 0.0, Some(h), true).unwrap();
            let error = (r.x.last().unwrap()[0] - (-1.0_f64).exp()).abs();
            println!("Gear steps {steps}, endpoint error {error:.9e}");
            if last > 0.0 { assert!((3.7..4.3).contains(&(last / error))); }
            last = error;
        }
    }

    #[test]
    fn ac_low_pass_and_transformer() {
        let mut e = engine("rc\nV1 in 0 ac 1\nR1 in out 1k\nC1 out 0 159.154943n\n");
        let r = e.ac(SweepKind::Dec, 5, 10.0, 100e3).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for (f, x) in r.freqs.iter().zip(&r.x) {
            let exact = Complex64::new(1.0, 0.0) / Complex64::new(1.0, f / 1e3);
            assert!((x[k] - exact).norm() < 1e-9, "{f}");
        }
        // ideal-ish transformer: 1:2 turns ratio
        let mut e = engine("xfmr\nV1 p 0 ac 1\nRs p p1 1m\nL1 p1 0 1\nL2 s 0 4\nK1 L1 L2 0.999999\nRl s 0 1meg\n");
        let r = e.ac(SweepKind::Lin, 1, 1e3, 1e3).unwrap();
        assert!((r.x[0][e.unknown("v(s)").unwrap()].norm() - 2.0).abs() < 1e-3);
    }

    #[test]
    fn noise_of_a_resistor_divider() {
        // two resistors: output noise 4 k T (r1 || r2), gain r2 / (r1 + r2)
        let mut e = engine("noise\nV1 in 0 dc 0 ac 1\nR1 in out 10k\nR2 out 0 10k\n");
        let out = e.ckt.find_node("out").unwrap();
        let r = e.noise(out, 0, "v1", SweepKind::Dec, 2, 10.0, 1e3).unwrap();
        let kt4 = 4.0 * 1.380649e-23 * 300.15;
        for i in 0..r.freqs.len() {
            assert!((r.output[i] - kt4 * 5e3).abs() < 1e-9 * kt4 * 5e3);
            assert!((r.gain2[i] - 0.25).abs() < 1e-12);
            assert!((r.input[i] - kt4 * 20e3).abs() < 1e-9 * kt4 * 20e3);
        }
        assert_eq!(r.contributions.len(), 2);
        assert!((r.total_output - kt4 * 5e3 * 990.0).abs() < 1e-6 * kt4 * 5e3 * 990.0);
    }

    #[test]
    fn ring_oscillator_runs() {
        let mut net = String::from("ring\nVdd vdd 0 3.3\n.model nch nmos (vto=0.7 kp=120u lambda=0.02 cgso=0.3n cgdo=0.3n tox=10n)\n.model pch pmos (vto=-0.8 kp=50u lambda=0.02 cgso=0.3n cgdo=0.3n tox=10n)\n");
        for i in 0..5 {
            let (a, b) = (format!("n{i}"), format!("n{}", (i + 1) % 5));
            net.push_str(&format!("Mn{i} {b} {a} 0 0 nch w=2u l=0.5u\nMp{i} {b} {a} vdd vdd pch w=4u l=0.5u\nC{i} {b} 0 20f\n"));
        }
        net.push_str(".ic v(n0)=0 v(n1)=3.3 v(n2)=0 v(n3)=3.3 v(n4)=0\n");
        let mut e = engine(&net);
        let r = e.tran(20e-12, 6e-9, 0.0, None, true).unwrap();
        let k = e.unknown("v(n0)").unwrap();
        let s: Vec<f64> = r.x.iter().map(|x| x[k]).collect();
        let crossings = s.windows(2).filter(|w| (w[0] - 1.65) * (w[1] - 1.65) < 0.0).count();
        assert!(crossings >= 4, "the ring should oscillate: {crossings} crossings");
        assert!(s.iter().cloned().fold(f64::MIN, f64::max) > 3.0 && s.iter().cloned().fold(f64::MAX, f64::min) < 0.3);
    }

    /// Value of unknown `k` at time `t` (linear interpolation of the time points).
    fn at(r: &TranResult, k: usize, t: f64) -> f64 {
        let i = r.time.partition_point(|x| *x < t).clamp(1, r.time.len() - 1);
        let f = (t - r.time[i - 1]) / (r.time[i] - r.time[i - 1]);
        r.x[i - 1][k] + f * (r.x[i][k] - r.x[i - 1][k])
    }

    #[test]
    fn formula_sources() {
        let net = "formulas
.param k=1
.func sq(x) = x*x
V1 in 0 1
Vsense in x 0
R1 x 0 1k
Va a 0 2
Vb b 0 3
* a voltage, a product, a current into a load, the two POLY forms
B1 o1 0 V = 2*v(a) + 1
E1 o2 0 value = {v(a)*v(b)}
G1 0 o3 cur = 'v(a)/1k'
R3 o3 0 2k
E2 o4 0 poly(2) a 0 b 0 0 1 1 0 0.5
F1 0 o5 poly(1) vsense 0 2
R5 o5 0 1k
H1 o6 0 poly(1) vsense 0 3k
B2 o7 0 V = 1k*i(vsense) + sq(v(a)) + k
E3 o8 0 table {v(a)} = (0,0) (1,10) (5,50)
* a nonlinear conductance: (5 - v)/1k = 1m v^2
V5 s 0 5
R6 s q 1k
B3 q 0 I = 1m*v(q)*v(q)
";
        let mut e = engine(net);
        let op = e.op().unwrap();
        let get = |n: &str| v(&e, &op.x, n);
        assert!((get("v(o1)") - 5.0).abs() < 1e-9);
        assert!((get("v(o2)") - 6.0).abs() < 1e-9);
        assert!((get("v(o3)") - 4.0).abs() < 1e-9);
        // 0 + a + b + 0 a^2 + 0.5 a b
        assert!((get("v(o4)") - (2.0 + 3.0 + 0.5 * 6.0)).abs() < 1e-9);
        assert!((get("v(o5)") - 2.0).abs() < 1e-9);
        assert!((get("v(o6)") - 3.0).abs() < 1e-9);
        assert!((get("v(o7)") - (1.0 + 4.0 + 1.0)).abs() < 1e-9);
        assert!((get("v(o8)") - 20.0).abs() < 1e-9);
        assert!((get("v(q)") - (21f64.sqrt() - 1.0) / 2.0).abs() < 1e-6, "{}", get("v(q)"));

        // small signal: d(v^2)/dv = 2 v at the operating point
        let mut e = engine("square\nV1 in 0 dc 3 ac 1\nB1 out 0 V = v(in)*v(in)\nR1 out 0 1k\n");
        let ac = e.ac(SweepKind::Lin, 1, 1e3, 1e3).unwrap();
        let k = e.unknown("v(out)").unwrap();
        assert!((ac.x[0][k].re - 6.0).abs() < 1e-9 && ac.x[0][k].im.abs() < 1e-12);

        // a charge Q = C v is a capacitor: the RC step response
        let mut e = engine("charge\nV1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in out 1k\nB1 out 0 Q = 1u*v(out)\n");
        let r = e.tran(10e-6, 5e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for t in [0.5e-3, 1e-3, 3e-3] {
            assert!((at(&r, k, t) - (1.0 - (-t / 1e-3f64).exp())).abs() < 2e-3, "t {t}: {}", at(&r, k, t));
        }
    }

    #[test]
    fn formula_inside_a_subcircuit_uses_its_nodes() {
        let net = "sub
.subckt doubler in out
Vs in mid 0
R1 mid 0 1k
B1 out 0 V = 2*v(mid) + 1k*i(vs)
.ends
V1 a 0 1.5
X1 a b doubler
R2 b 0 1k
";
        let mut e = engine(net);
        let op = e.op().unwrap();
        // 2 * 1.5 + 1k * 1.5 mA
        assert!((v(&e, &op.x, "v(b)") - 4.5).abs() < 1e-9);
    }

    #[test]
    fn poles_and_zeros() {
        let pz = |net: &str, out: &str, src: &str| {
            let mut e = engine(net);
            let o = e.ckt.find_node(out).unwrap();
            e.pz(o, 0, src).unwrap()
        };
        let near = |a: Complex64, re: f64, im: f64| (a - Complex64::new(re, im)).norm() < 1e-8 * (re.abs() + im.abs()).max(1.0);
        // RC low-pass: one pole at -1/RC
        let r = pz("lp\nV1 in 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n", "out", "v1");
        assert!(r.poles.len() == 1 && r.zeros.is_empty() && near(r.poles[0], -1000.0, 0.0) && (r.gain - 1.0).abs() < 1e-12, "{r:?}");
        // RC high-pass: the same pole and a zero at the origin
        let r = pz("hp\nV1 in 0 ac 1\nC1 in out 1u\nR1 out 0 1k\n", "out", "v1");
        assert!(r.poles.len() == 1 && near(r.poles[0], -1000.0, 0.0) && r.zeros.len() == 1 && r.zeros[0].norm() < 1e-6 && r.gain == 0.0, "{r:?}");
        // series RLC: a complex pair, -R/2L +- j sqrt(1/LC - (R/2L)^2)
        let r = pz("rlc\nV1 in 0 ac 1\nR1 in a 10\nL1 a out 1m\nC1 out 0 1u\n", "out", "v1");
        let wd = (1e9f64 - 25e6).sqrt();
        assert!(r.poles.len() == 2 && r.zeros.is_empty(), "{r:?}");
        assert!(near(r.poles[0], -5000.0, -wd) && near(r.poles[1], -5000.0, wd), "{r:?}");
        // lead network: zero at -1/(R1 C1), pole at -(R1 + R2)/(R1 R2 C1)
        let r = pz("lead\nV1 in 0 ac 1\nR1 in out 9k\nC1 in out 1n\nR2 out 0 1k\n", "out", "v1");
        assert!(r.zeros.len() == 1 && near(r.zeros[0], -1.0 / 9e-6, 0.0) && r.poles.len() == 1 && near(r.poles[0], -1.0 / 0.9e-6, 0.0) && (r.gain - 0.1).abs() < 1e-12, "{r:?}");
        // a current source as the input: the impedance of R parallel C
        let r = pz("z\nI1 0 a ac 1\nR1 a 0 2k\nC1 a 0 1n\n", "a", "i1");
        assert!(r.poles.len() == 1 && near(r.poles[0], -5e5, 0.0) && (r.gain - 2000.0).abs() < 1e-9, "{r:?}");
        // an amplifier: the product over the poles and zeros reproduces the frequency response
        let net = "amp\nVdd vdd 0 3.3\nVin in 0 dc 1.0 ac 1\nRs in g 2k\nRd vdd d 20k\nM1 d g 0 0 nch w=20u l=1u ad=20p as=20p pd=24u ps=24u\nCl d 0 50f\n\
                   .model nch nmos (level=1 vto=0.7 kp=110u lambda=0.04 tox=14n cgso=0.25n cgdo=0.25n cj=0.5m mj=0.5 cjsw=0.3n mjsw=0.33 pb=0.8)\n";
        let mut e = engine(net);
        let d = e.ckt.find_node("d").unwrap();
        let r = e.pz(d, 0, "vin").unwrap();
        // the gate-drain capacitance feeds forward: a zero in the right half-plane at gm / Cgd
        assert!(r.poles.len() == 2 && r.zeros.len() == 1 && r.zeros[0].re > 0.0 && r.gain < -1.0, "{r:?}");
        assert!(r.poles.iter().all(|p| p.re < 0.0));
        let ac = e.ac(SweepKind::Dec, 5, 1e3, 1e11).unwrap();
        let col = e.unknown("v(d)").unwrap();
        for (f, x) in ac.freqs.iter().zip(&ac.x) {
            let jw = Complex64::new(0.0, 2.0 * std::f64::consts::PI * f);
            let mut h = Complex64::new(r.gain, 0.0);
            for z in &r.zeros {
                h *= (jw - z) / (-z);
            }
            for p in &r.poles {
                h *= (-p) / (jw - p);
            }
            assert!((h - x[col]).norm() < 1e-6 * x[col].norm().max(1e-9), "at {f} Hz: {h} against {}", x[col]);
        }
        // a line has no finite set of poles
        let mut e = engine("t\nV1 in 0 ac 1\nT1 in 0 out 0 z0=50 td=1n\nR1 out 0 50\n");
        let o = e.ckt.find_node("out").unwrap();
        assert!(e.pz(o, 0, "v1").unwrap_err().to_string().contains("lumped"));
        // the directive
        let ckt = parse("d\nV1 in 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n.pz v(out) v1\n").unwrap();
        assert!(matches!(ckt.analyses[0], Analysis::Pz { .. }));
    }

    #[test]
    fn s_parameters_between_rf_ports() {
        // a series resistor between ports of 50 and 75 ohm: closed forms with power waves
        let (r, z1, z2) = (30.0, 50.0, 75.0);
        let ckt = parse(&format!("ports\nV1 a 0 dc 2 ac 1 portnum 1\nR1 a b {r}\nV2 b 0 dc 0 portnum 2 z0 {z2}\n.sp lin 2 1k 2k\n")).unwrap();
        assert_eq!(ckt.ports.len(), 2);
        assert_eq!((ckt.ports[0].z0, ckt.ports[1].z0), (z1, z2));
        let mut e = Engine::new(ckt).unwrap();
        // a port is a source behind its reference resistance in every analysis
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(a)") - 2.0 * (r + z2) / (z1 + r + z2)).abs() < 1e-9);
        let Outcome::Sp(sp) = &e.run_all().unwrap()[0] else { panic!("not an S-parameter result") };
        let s = &sp.s[0];
        let sum = z1 + r + z2;
        assert!((s[0].re - (r + z2 - z1) / sum).abs() < 1e-9 && s[0].im.abs() < 1e-12, "{:?}", s[0]);
        assert!((s[3].re - (r + z1 - z2) / sum).abs() < 1e-9, "{:?}", s[3]);
        assert!((s[1].re - 2.0 * (z1 * z2).sqrt() / sum).abs() < 1e-9 && (s[1] - s[2]).norm() < 1e-12, "{:?}", s[1]);
        assert_eq!(sp.z0s, vec![z1, z2]);
        // what the netlist cannot mean is refused
        assert!(parse("p\nI1 a 0 dc 1 portnum 1\nR1 a 0 1\n").unwrap_err().to_string().contains("voltage source"));
        assert!(parse("p\nV1 a 0 portnum 1\nV2 a 0 portnum 1\n").unwrap_err().to_string().contains("twice"));
        let mut gap = Engine::new(parse("p\nV1 a 0 portnum 1\nV2 a 0 portnum 3\nR1 a 0 1\n.sp lin 1 1 1\n").unwrap()).unwrap();
        assert!(gap.run_all().unwrap_err().to_string().contains("without a gap"));
        let mut none = Engine::new(parse("p\nV1 a 0 1\nR1 a 0 1\n.sp lin 1 1 1\n").unwrap()).unwrap();
        assert!(none.run_all().unwrap_err().to_string().contains("portnum"));
    }

    #[test]
    fn transmission_line() {
        // DC: a line is a pair of wires
        let mut e = engine("dc\nV1 in 0 1\nRs in a 50\nT1 a 0 b 0 z0=50 td=1n\nRl b 0 150\n");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(a)") - 0.75).abs() < 1e-12 && (v(&e, &op.x, "v(b)") - 0.75).abs() < 1e-12);

        // a step into a mismatched line: the bounce diagram.
        // Source 25 ohm, line 50 ohm, load 100 ohm: reflections -1/3 and +1/3.
        let mut e = engine("bounce\nV1 in 0 pulse(0 1 0 10p 10p 1 2)\nRs in a 25\nT1 a 0 b 0 z0=50 td=1n\nRl b 0 100\n");
        let r = e.tran(20e-12, 8e-9, 0.0, Some(20e-12), false).unwrap();
        let (ka, kb) = (e.unknown("v(a)").unwrap(), e.unknown("v(b)").unwrap());
        let first = 2.0 / 3.0;
        for (t, va, vb) in [(0.5e-9, first, 0.0), (1.5e-9, first, first * 4.0 / 3.0), (2.5e-9, first + first / 3.0 * (2.0 / 3.0), first * 4.0 / 3.0)] {
            assert!((at(&r, ka, t) - va).abs() < 2e-3, "v(a) at {t}: {} vs {va}", at(&r, ka, t));
            assert!((at(&r, kb, t) - vb).abs() < 2e-3, "v(b) at {t}: {} vs {vb}", at(&r, kb, t));
        }
        // ... and it settles at the divider 100 / 125
        assert!((at(&r, kb, 7.9e-9) - 0.8).abs() < 5e-3, "{}", at(&r, kb, 7.9e-9));

        // AC: a quarter-wave line of 70.71 ohm turns 100 ohm into 50 ohm
        let mut e = engine("quarter wave\nV1 in 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=70.710678 f=1g nl=0.25\nRl b 0 100\n");
        let ac = e.ac(SweepKind::Lin, 1, 1e9, 1e9).unwrap();
        let (ka, kb) = (e.unknown("v(a)").unwrap(), e.unknown("v(b)").unwrap());
        assert!((ac.x[0][ka].norm() - 0.5).abs() < 1e-6, "{}", ac.x[0][ka]);
        assert!((ac.x[0][kb].norm() - 0.5f64.sqrt()).abs() < 1e-6, "{}", ac.x[0][kb]);

        // time steps much longer than the delay: the line is a wire, and the run is stable
        let mut e = engine("long steps\nV1 in 0 pulse(0 1 1u 1u 1u 1 2)\nRs in a 50\nT1 a 0 b 0 z0=50 td=100p\nRl b 0 50\nC1 b 0 10n\n");
        let r = e.tran(1e-6, 50e-6, 0.0, None, false).unwrap();
        let kb = e.unknown("v(b)").unwrap();
        assert!(r.time.len() < 2000, "{} time points", r.time.len());
        assert!((at(&r, kb, 49e-6) - 0.5).abs() < 1e-3, "{}", at(&r, kb, 49e-6));
        assert!(r.x.iter().all(|x| x[kb] > -0.01 && x[kb] < 0.51));
    }
    #[test]
    fn an_operating_point_satisfies_the_equations_of_the_circuit() {
        // An amplifier that saturates at 5 V in a loop that asks it for 5.02 V. The output is 5 V: the
        // argument of the tanh is 34 there, and no voltage above 5 V satisfies the formula. The loop gain
        // makes every step of Newton's iteration short near saturation, so a test of the last step alone
        // stops at 5.018 V, where the source is 0.36 V from its own formula.
        let mut e = engine("saturating amplifier\nVin in 0 1.825\nB1 lo 0 v = 5*tanh(2e4*(v(in)/4 - v(ln)))\nR1 lo ln 10k\nR2 ln 0 1k\n");
        let op = e.op().unwrap();
        let (lo, ln) = (v(&e, &op.x, "v(lo)"), v(&e, &op.x, "v(ln)"));
        let tol = 1e-3 * 5.0 + 1e-6;
        assert!((lo - 5.0).abs() < tol, "v(lo) = {lo}");
        assert!((lo - 5.0 * (2e4 * (1.825 / 4.0 - ln)).tanh()).abs() < tol, "v(lo) = {lo} is not the value of its formula");
        // Kirchhoff's current law at the node of a diode fed by a current source: the diode carries the
        // current of the source to reltol
        let mut e = engine("fed diode\nI1 0 a 1m\nD1 a 0 dm\n.model dm D (is=1e-14)\n");
        let op = e.op().unwrap();
        let id = 1e-14 * ((v(&e, &op.x, "v(a)") / (K_OVER_Q * 300.15)).exp() - 1.0);
        assert!((id - 1e-3).abs() < 1e-3 * 1e-3, "{id}");
        // equations without a solution (v + 1 + v^2 = 0 at the node): every method is named with what
        // stopped it, and the first with the equation that does not hold or the unknown that still moves
        let mut e = engine("no solution\nB1 0 a i = 1 + v(a)*v(a)\nR1 a 0 1\n");
        let why = e.op().unwrap_err().to_string();
        for part in ["the operating point did not converge", "Newton's iteration: no convergence in 100 iterations: ", "gmin stepping: ", "source stepping: ", "pseudo-transient: "] {
            assert!(why.contains(part), "{part:?} is not in {why:?}");
        }
        assert!(why.contains("the currents into a do not sum to zero") || why.contains("v(a) still changes by"), "{why}");
    }

    #[test]
    fn a_formula_without_a_value_at_the_starting_point() {
        // 1 / v(3) with every node at zero in the first iteration: the source at v(3) is 1 V, and the
        // solution is regular (v(5) = 1 / 1)
        for formula in ["1/V(3)", "V(3)/V(3)"] {
            let mut e = engine(&format!("ratio\nV1 3 0 1\nR3 3 0 1\nB5 5 0 V={{{formula}}}\nR5 5 0 1\n"));
            let op = e.op().unwrap();
            assert!((v(&e, &op.x, "v(5)") - 1.0).abs() < 1e-9, "{formula}: {}", v(&e, &op.x, "v(5)"));
        }
        // where the formula has no value at the solution either, the message says which source
        let mut e = engine("pole\nV1 in 0 1\nR1 in 0 1\nB1 out 0 V = 1/(v(in)-1)\nR2 out 0 1\n");
        let why = e.op().unwrap_err().to_string();
        assert!(why.contains("has no finite value"), "{why}");
    }

    const LATCH: &str = "latch
.model n nmos (vto=0.7 kp=100u lambda=0.02)
.model p pmos (vto=-0.7 kp=50u lambda=0.02)
Vdd vdd 0 3
M1 a b 0 0 n w=2u l=1u
M2 a b vdd vdd p w=4u l=1u
M3 b a 0 0 n w=2u l=1u
M4 b a vdd vdd p w=4u l=1u
";

    #[test]
    fn nodeset_chooses_among_several_operating_points() {
        // Two cross-coupled inverters have three operating points. From a symmetric start Newton's
        // iteration stays on the symmetric one; a `.nodeset` holds its nodes at their voltages for a first
        // pass and releases them, which ends at the state next to them (SPICE; ngspice 45.2, `op` on
        // these lines: 1.5 V and 1.5 V without, 3.000000 V and 6.543478e-09 V with `.nodeset v(a)=3 v(b)=0`).
        let state = |nodeset: &str| {
            let mut e = engine(&format!("{LATCH}{nodeset}\n"));
            let op = e.op().unwrap();
            (v(&e, &op.x, "v(a)"), v(&e, &op.x, "v(b)"))
        };
        let (a, b) = state("");
        assert!((a - 1.5).abs() < 1e-6 && (b - 1.5).abs() < 1e-6, "{a} {b}");
        let (a, b) = state(".nodeset v(a)=3 v(b)=0");
        assert!((a - 3.0).abs() < 1e-6 && (b - 6.543478e-9).abs() < 1e-12, "{a} {b}");
        let (a, b) = state(".nodeset v(a)=0 v(b)=3");
        assert!((b - 3.0).abs() < 1e-6 && (a - 6.543478e-9).abs() < 1e-12, "{a} {b}");
        // A bipolar flip-flop. ngspice 45.2 with `.nodeset v(c1)=5 v(c2)=0`: v(c1) = 4.614471 V,
        // v(c2) = 7.321366e-02 V; without it both collectors are at the same voltage.
        let flip_flop = "flip-flop\nVcc vcc 0 5\nRc1 vcc c1 1k\nRc2 vcc c2 1k\nRb1 c2 b1 10k\nRb2 c1 b2 10k\nQ1 c1 b1 0 qn\nQ2 c2 b2 0 qn\n.model qn npn (is=1e-15 bf=100)\n";
        for (nodeset, high, low) in [(".nodeset v(c1)=5 v(c2)=0", "v(c1)", "v(c2)"), (".nodeset v(c1)=0 v(c2)=5", "v(c2)", "v(c1)")] {
            let mut e = engine(&format!("{flip_flop}{nodeset}\n"));
            let op = e.op().unwrap();
            let (high, low) = (v(&e, &op.x, high), v(&e, &op.x, low));
            assert!((high - 4.614471).abs() < 1e-3 * 4.6 && (low - 7.321366e-2).abs() < 1e-3 * 0.0732 + 1e-6, "{nodeset}: {high} {low}");
        }
        let mut e = engine(flip_flop);
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(c1)") - v(&e, &op.x, "v(c2)")).abs() < 1e-6);
        // without semiconductors: x = tanh(5 x) has the roots 0 and +-0.9999091 (found here by iteration)
        let mut root = 1.0f64;
        for _ in 0..50 {
            root = (5.0 * root).tanh();
        }
        for sign in [1.0, -1.0] {
            let mut e = engine(&format!("bistable\nB1 y 0 v=2*tanh(5*v(x))\nR1 y x 1k\nR2 x 0 1k\n.nodeset v(x)={sign}\n"));
            let op = e.op().unwrap();
            assert!((v(&e, &op.x, "v(x)") - sign * root).abs() < 1e-6, "{}", v(&e, &op.x, "v(x)"));
        }
    }

    #[test]
    fn ic_without_uic_holds_its_nodes_in_the_operating_point_of_a_transient() {
        // SPICE: without `uic` the nodes of `.ic` are forced to their voltages while the operating point
        // the transient starts from is solved, and released for the transient.
        // A capacitor discharging from 1 V through 1 kohm, 1 uF: exp(-t / RC).
        let mut e = engine("discharge\nR1 out 0 1k\nC1 out 0 1u\n.ic v(out)=1\n");
        let r = e.tran(10e-6, 3e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for t in [0.0, 0.25e-3, 1e-3, 3e-3] {
            assert!((at(&r, k, t) - (-t / 1e-3f64).exp()).abs() < 1e-3, "t = {t}: {}", at(&r, k, t));
        }
        // the same capacitor charging to a 1 V source from 0.2 V: 1 - 0.8 exp(-t / RC)
        let mut e = engine("charge\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.ic v(out)=0.2\n");
        let r = e.tran(10e-6, 3e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for t in [0.0, 0.25e-3, 1e-3, 3e-3] {
            assert!((at(&r, k, t) - (1.0 - 0.8 * (-t / 1e-3f64).exp())).abs() < 1e-3, "t = {t}: {}", at(&r, k, t));
        }
        // ... while the operating point of `.op` is the circuit's own
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(out)") - 1.0).abs() < 1e-9);
        // the state of a latch: it starts in the state asked for and stays there
        for (ic, start) in [(".ic v(a)=3 v(b)=0", 3.0), (".ic v(a)=0 v(b)=3", 0.0)] {
            let mut e = engine(&format!("{LATCH}Ca a 0 10f\nCb b 0 10f\n{ic}\n"));
            let r = e.tran(10e-12, 2e-9, 0.0, None, false).unwrap();
            let k = e.unknown("v(a)").unwrap();
            assert!((r.x[0][k] - start).abs() < 1e-3 && (r.x[r.x.len() - 1][k] - start).abs() < 1e-3, "{ic}: {} then {}", r.x[0][k], r.x[r.x.len() - 1][k]);
        }
        // a node that only its `.ic` defines at DC (an integrator): 0.5 V + (1 uA / 1 nF) t
        let mut e = engine("integrator\nVin in 0 1\nG1 0 x in 0 1u\nC1 x 0 1n\n.ic v(x)=0.5\n");
        let r = e.tran(10e-6, 1e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(x)").unwrap();
        for t in [0.0, 0.5e-3, 1e-3] {
            assert!((at(&r, k, t) - (0.5 + 1e3 * t)).abs() < 1e-3, "t = {t}: {}", at(&r, k, t));
        }
    }

    /// A line of `n` CMOS inverters from the node `n0`.
    fn inverters(n: usize) -> String {
        let mut net = String::from(".model nch nmos (level=1 vto=0.7 kp=110u lambda=0.04)\n.model pch pmos (level=1 vto=-0.8 kp=50u lambda=0.05)\nVdd vdd 0 3.3\n");
        for k in 0..n {
            net += &format!("Mn{k} n{} n{k} 0 0 nch w=2u l=1u\nMp{k} n{} n{k} vdd vdd pch w=4u l=1u\n", k + 1, k + 1);
        }
        net
    }

    #[test]
    fn long_lines_of_gates_have_an_operating_point() {
        // 1000 inverters with the input at 0 V: every node is at a rail, alternately (by inspection)
        let mut e = engine(&format!("line\nVin n0 0 0\n{}", inverters(1000)));
        let op = e.op().unwrap();
        for k in 1..=1000 {
            let rail = if k % 2 == 1 { 3.3 } else { 0.0 };
            assert!((v(&e, &op.x, &format!("v(n{k})")) - rail).abs() < 1e-6, "n{k}: {}", v(&e, &op.x, &format!("v(n{k})")));
        }
        // 20 TTL inverters (the four-transistor totem pole), input high. ngspice 45.2 (`op` on the same
        // lines, found by its dynamic gmin stepping): v(n19) = 2.193172e-02 V, v(n20) = 3.740301 V.
        let mut net = String::from("ttl\nVcc vcc 0 5\nVin n0 0 3.5\n.model qn npn (is=1e-15 bf=100)\n.model dm d (is=1e-15)\n");
        net += ".subckt ttl in out vcc\nR1 vcc b1 4k\nQ1 c1 b1 in qn\nQ2 c2 c1 e2 qn\nR2 vcc c2 1.6k\nR3 e2 0 1k\nR4 vcc c3 130\nQ3 c3 c2 e3 qn\nD1 e3 out dm\nQ4 out e2 0 qn\n.ends\n";
        for k in 0..20 {
            net += &format!("X{k} n{k} n{} vcc ttl\nRl{k} n{} 0 100k\n", k + 1, k + 1);
        }
        let mut e = engine(&net);
        let op = e.op().unwrap();
        let (low, high) = (v(&e, &op.x, "v(n19)"), v(&e, &op.x, "v(n20)"));
        assert!((low - 2.193172e-2).abs() < 1e-3 * 0.0219 + 1e-6 && (high - 3.740301).abs() < 1e-3 * 3.74, "{low} {high}");
        assert_ne!(op.method, "newton");
        // the same point by source stepping
        let mut e = engine(&format!("{net}.options gminsteps=0\n"));
        let op = e.op().unwrap();
        let (low, high) = (v(&e, &op.x, "v(n19)"), v(&e, &op.x, "v(n20)"));
        assert!((low - 2.193172e-2).abs() < 1e-3 * 0.0219 + 1e-6 && (high - 3.740301).abs() < 1e-3 * 3.74, "{low} {high}");
        assert_eq!(op.method, "source stepping");
    }

    #[test]
    fn the_search_of_an_operating_point_follows_its_options() {
        // Lines of inverters are beyond Newton's iteration from a cold start. Each method that the options
        // leave in the search finds the same point, and the result says which one did.
        let run = |n: usize, options: &str| {
            let mut e = engine(&format!("line\nVin n0 0 0\n{}{options}\n", inverters(n)));
            let op = e.op().unwrap();
            let (last, before) = (v(&e, &op.x, &format!("v(n{n})")), v(&e, &op.x, &format!("v(n{})", n - 1)));
            assert!(last.abs() < 1e-6 && (before - 3.3).abs() < 1e-6, "{n} {options}: {before} {last}");
            op.method
        };
        // (ngspice 45.2 finds these decks by its dynamic gmin stepping too)
        assert_eq!(run(300, ""), "gmin stepping");
        assert_eq!(run(600, ""), "gmin stepping");
        // SPICE3's schedule, ten decades and no step repeated, reaches 300 inverters and not 600
        assert_eq!(run(300, ".options gminsteps=10"), "gmin stepping");
        assert_ne!(run(600, ".options gminsteps=10"), "gmin stepping");
        // without gmin stepping, and without source stepping
        assert!(!run(300, ".options gminsteps=0").contains("gmin stepping"));
        assert_eq!(run(300, ".options gminsteps=0 srcsteps=0"), "pseudo-transient");
        let o = parse("options\nR1 a 0 1\n.options itl2=20 gminsteps=3 srcsteps=7\n").unwrap().options;
        assert_eq!((o.itl2, o.gminsteps, o.srcsteps), (20, 3, 7));
        let o = parse("defaults\nR1 a 0 1\n").unwrap().options;
        assert_eq!((o.itl1, o.itl2, o.gminsteps, o.srcsteps), (100, 50, 1, 1));
    }

    #[test]
    fn a_node_that_only_a_gated_table_feeds() {
        // The pull-up of a table buffer: its current is a gate signal times a table of the voltage across
        // it, flat beyond the ends of the table. Nothing else carries DC current at the output, so the
        // output is at the supply, 1.8 V, where the table gives no current. With the gate at zero in the
        // first iteration the output has no conductance at all, and gmin and source stepping swing
        // between the flat ends of the table (ngspice 45.2 finds 1.799620 V by its transient
        // operating point after the same three have failed).
        let table = "-1.8,-0.0299552, -1.5,-0.0298516, -1.2,-0.0295102, -0.9,-0.0284042, -0.6,-0.0250096, -0.3,-0.0161115, 0,0, 0.3,0.0161115, 0.6,0.0250096, 0.9,0.0284042, 1.2,0.0295102, 1.5,0.0298516, 1.8,0.0299552, 2.1,0.0299865, 2.4,0.0299959, 2.7,0.0299988, 3,0.0299996, 3.3,0.0299999, 3.6,0.03";
        let mut e = engine(&format!("table buffer\nVk k 0 1\nVdd vdd 0 1.8\nB1 vdd die I = v(k)*pwl(v(vdd)-v(die), {table})\nC1 die 0 1p\n"));
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(die)") - 1.8).abs() < 1e-6, "{}", v(&e, &op.x, "v(die)"));
        assert_eq!(op.method, "pseudo-transient");
    }

    #[test]
    fn a_dc_sweep_continues_and_leaves_the_circuit_as_it_was() {
        // the sources have their own values and waveforms again after a sweep: the transient that
        // follows sees the pulse (0 V at t = 0, then 1 V) and the RC charging curve
        let mut e = engine("rc\nV1 in 0 dc 1 pulse(0 1 0 1u 1u 5m 10m)\nR1 in out 1k\nC1 out 0 1u\n");
        e.dc_sweep(&[DcSweep { source: "v1".into(), start: 0.0, stop: 2.0, step: 0.5 }]).unwrap();
        let r = e.tran(0.1e-3, 3e-3, 0.0, None, false).unwrap();
        let (kin, kout) = (e.unknown("v(in)").unwrap(), e.unknown("v(out)").unwrap());
        assert!(r.x[0][kin].abs() < 1e-12 && (at(&r, kin, 1e-3) - 1.0).abs() < 1e-12, "{} {}", r.x[0][kin], at(&r, kin, 1e-3));
        for t in [1e-3, 3e-3] {
            assert!((at(&r, kout, t) - (1.0 - (-t / 1e-3f64).exp())).abs() < 2e-3, "t = {t}: {}", at(&r, kout, t));
        }
        // the analyses of a netlist in sequence: the `.op` after a `.dc` is the one of the circuit as written
        let diode = "diode\nV1 in 0 dc 0.7\nR1 in out 1k\nD1 out 0 dd\n.model dd d (is=1e-14)\n";
        let alone = engine(&format!("{diode}.op\n")).run_all().unwrap();
        let after = engine(&format!("{diode}.dc V1 0 2 0.5\n.op\n")).run_all().unwrap();
        let (Outcome::Op(alone), Outcome::Op(after)) = (&alone[0], &after[1]) else { panic!("two operating points") };
        assert_eq!(alone.x, after.x);
        // a sweep that cannot go on says where it stopped, and the source is its own again
        let mut e = engine("pole\nV1 in 0 0.25\nR1 in 0 1\nB1 out 0 V = 1/(v(in)-1)\nR2 out 0 1\n");
        let why = e.dc_sweep(&[DcSweep { source: "v1".into(), start: 0.0, stop: 2.0, step: 0.5 }]).unwrap_err().to_string();
        assert!(why.starts_with("the DC sweep stopped at v1 = 1, after 2 of 5 points: "), "{why}");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(out)") + 1.0 / 0.75).abs() < 1e-9);
        // A point that the solution of the one before does not lead to gets the whole search of an
        // operating point: the input of 400 inverters swept through their threshold, where every node
        // changes rail between two points. The last node is at the rail of the input.
        let mut e = engine(&format!("line\nVin n0 0 0\n{}", inverters(400)));
        let r = e.dc_sweep(&[DcSweep { source: "vin".into(), start: 0.0, stop: 3.3, step: 0.3 }]).unwrap();
        assert_eq!(r.values.len(), 12);
        let k = e.unknown("v(n400)").unwrap();
        for (vin, x) in r.values.iter().zip(&r.x) {
            let rail = if *vin < 1.65 { 0.0 } else { 3.3 };
            assert!((x[k] - rail).abs() < 1e-6, "vin = {vin}: {}", x[k]);
        }
    }

    #[test]
    fn a_switch_controlled_by_its_own_voltage_is_an_ideal_diode() {
        // A buck converter whose freewheeling diode is a switch between ground and the switched node,
        // controlled by the voltage across itself. Both switches have 1 mohm, so the inductor always
        // sees it in series: the mean output is D Vin R / (R + ron) with D = 1/2 (the main switch closes
        // at 0.6 V and opens at 0.4 V of a pulse with equal edges): 5.99880 V.
        let mut e = engine(
            "buck
Vg vin 0 12
Vp g 0 pulse(0 1 0 5n 5n 4.995u 10u)
S1 vin sw g 0 smod
.model smod sw (ron=1m roff=1e9 vt=0.5 vh=0.1)
S2 0 sw 0 sw ideal
.model ideal sw (ron=1m)
L1 sw out 100u
C1 out 0 47u
Rload out 0 5
",
        );
        let r = e.tran(1e-7, 8e-3, 0.0, None, false).unwrap();
        let k = e.unknown("v(out)").unwrap();
        // the mean over the last hundred periods
        let from = r.time.partition_point(|t| *t < 7e-3);
        let (mut area, mut span) = (0.0, 0.0);
        for i in from + 1..r.time.len() {
            area += 0.5 * (r.x[i][k] + r.x[i - 1][k]) * (r.time[i] - r.time[i - 1]);
            span += r.time[i] - r.time[i - 1];
        }
        let expected = 0.5 * 12.0 * 5.0 / (5.0 + 1e-3);
        assert!((area / span - expected).abs() < 1e-3 * expected, "{} against {expected}", area / span);
        // at DC the same switch rectifies: 1 kohm behind it sees the source when it conducts
        // (ron in series) and the leak of roff when it does not
        let mut e = engine("rectifier\nV1 in 0 1\nS1 in out in out ideal\n.model ideal sw (ron=1m roff=1meg)\nR1 out 0 1k\n");
        let r = e.dc_sweep(&[DcSweep { source: "v1".into(), start: -1.0, stop: 1.0, step: 0.25 }]).unwrap();
        let k = e.unknown("v(out)").unwrap();
        for (vin, x) in r.values.iter().zip(&r.x) {
            if *vin < 0.0 {
                assert!((x[k] - vin * 1e3 / (1e6 + 1e3)).abs() < 1e-6, "{vin}: {}", x[k]);
            }
            if *vin >= 0.5 {
                assert!((x[k] - vin * 1e3 / (1e3 + 1e-3)).abs() < 1e-3 * vin, "{vin}: {}", x[k]);
            }
        }
        // A switch controlled by a source needs no limit: the first solution gives the control, the second
        // the rest of a circuit that is linear with the switch closed, and the third confirms it.
        let mut e = engine("gate\nVc c 0 1\nV1 a 0 2\nR1 a b 1k\nS1 b 0 c 0 sw\n.model sw sw (vt=0.5 ron=1 roff=1e12)\n");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(b)") - 2.0 / 1001.0).abs() < 1e-9 && op.iterations <= 3, "{} in {}", v(&e, &op.x, "v(b)"), op.iterations);
    }

    #[test]
    fn an_ideal_diode_jumps_open_when_its_reverse_current_grows() {
        // A current that grows slowly in the reverse direction of a switch controlled by its own voltage.
        // The switch still conducts just below its threshold and carries the current with a small voltage,
        // up to the largest current of its transition; no solution is near that one beyond it, and the
        // voltage jumps to the current times roff, with no capacitor at the node to slow it down.
        for (model, roff, amps) in [
            ("ron=1m roff=1meg", 1e6, 1e-6),
            ("ron=1m roff=1meg", 1e6, 0.1),
            ("ron=1m", 1e12, 1e-6),
            ("ron=1m roff=1e9 vh=-10m", 1e9, 1e-6),
            ("ron=1m roff=1e9 vh=-10m", 1e9, 1e-3),
            ("ron=10m roff=1e7 vh=-20m", 1e7, 1e-3),
            ("ron=1m roff=1e6 vh=-100m", 1e6, 1e-3),
        ] {
            let mut e = engine(&format!("ramp\nI1 0 sw pwl(0 0 1m {amps:e})\nS1 0 sw 0 sw ideal\n.model ideal sw ({model})\n"));
            let r = e.tran(1e-5, 1e-3, 0.0, None, false).unwrap_or_else(|why| panic!("{model}, {amps} A: {why}"));
            let k = e.unknown("v(sw)").unwrap();
            let last = r.x.last().unwrap()[k];
            assert!((last / (amps * roff) - 1.0).abs() < 1e-6, "{model}, {amps} A: {last} V");
            assert!(r.x.windows(2).all(|w| w[1][k] >= w[0][k]), "{model}, {amps} A: the voltage falls");
        }
    }

    #[test]
    fn a_switch_inside_its_window_starts_in_the_state_of_its_line() {
        // The control sits at 1 V, between the thresholds 0.8 V and 1.2 V, where both states are
        // solutions: the `on` of the line chooses (ngspice manual, switches: the initial state is
        // needed when the control starts inside the hysteresis loop; off without it). On, the
        // divider gives 2 V x 1 / 10001; off, 2 V x 10k / 20k. The state holds into the transient
        // until the control leaves the window: here it rises through 1.2 V at 0.5 ms, where an off
        // switch closes, and an on switch stays as it is.
        for (given, first, last) in [(" on", 2.0 / 10001.0, 2.0 / 10001.0), ("", 1.0, 2.0 / 10001.0), (" off", 1.0, 2.0 / 10001.0)] {
            let net = format!("window\nVc c 0 pwl(0 1 1m 1.4)\nV2 s 0 2\nR1 s x 10k\nS1 x 0 c 0 sw{given}\n.model sw sw vt=1 vh=0.2 ron=1 roff=10k\n");
            let mut e = engine(&net);
            let op = e.op().unwrap();
            assert!((v(&e, &op.x, "v(x)") - first).abs() < 1e-9, "'{given}': {}", v(&e, &op.x, "v(x)"));
            let mut e = engine(&net);
            let r = e.tran(1e-5, 1e-3, 0.0, None, false).unwrap();
            let x = e.names.iter().position(|n| n == "v(x)").unwrap();
            assert!((r.x[0][x] - first).abs() < 1e-9, "'{given}' at time zero: {}", r.x[0][x]);
            assert!((at(&r, x, 0.4e-3) - first).abs() < 1e-9, "'{given}' at 0.4 ms: {}", at(&r, x, 0.4e-3));
            assert!((at(&r, x, 0.6e-3) - last).abs() < 1e-9, "'{given}' at 0.6 ms: {}", at(&r, x, 0.6e-3));
        }
    }

    #[test]
    fn a_solution_far_outside_the_sources_is_checked_from_the_quiet_circuit() {
        // A source that feeds its own node once the node is above 8 V gives a circuit with a 1 V supply
        // a second solution near 15 V, as the equations of a compact model evaluated far outside its
        // range can: (1 - v) / 1k + 7 mA (1 + tanh(v - 8)) - gmin v = 0 (the diode is off and leaves gmin).
        let feed = |v1: f64, v: f64| (v1 - v) / 1e3 + 7e-3 * (1.0 + (v - 8.0).tanh()) - 1e-12 * v;
        let root = |v1: f64, mut lo: f64, mut hi: f64| {
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if feed(v1, mid) > 0.0 { lo = mid } else { hi = mid }
            }
            lo
        };
        let net = "feed\nV1 s 0 1\nR1 s x 1k\nB1 0 x I = 7m*(1 + tanh(v(x) - 8))\nD1 0 x d\n.model d d (is=1e-20)\n";
        let mut e = engine(net);
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(x)") - root(1.0, 0.0, 2.0)).abs() < 1e-6 && e.warnings.is_empty(), "{} {:?}", v(&e, &op.x, "v(x)"), e.warnings);
        // Newton's iteration ends at the far solution when it starts next to it; the continuation from the
        // quiet circuit does not, and its solution is returned with a word about the other
        let mut e = engine(&format!("{net}.nodeset v(x)=15\n"));
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(x)") - root(1.0, 0.0, 2.0)).abs() < 1e-6 && op.method != "newton", "{} by {}", v(&e, &op.x, "v(x)"), op.method);
        assert!(e.warnings.len() == 1 && e.warnings[0].contains("have a second solution, with v(x) = 14.9999") && e.warnings[0].contains("at d1"), "{:?}", e.warnings);
        // With the supply at 9 V the far solution is the only one: it is found from the quiet circuit too,
        // and returned without a warning, also by a sweep that gets there past the fold of the near branch.
        let mut e = engine(net);
        let r = e.dc_sweep(&[DcSweep { source: "v1".into(), start: 1.0, stop: 9.0, step: 0.5 }]).unwrap();
        let k = e.unknown("v(x)").unwrap();
        for (v1, x) in r.values.iter().zip(&r.x) {
            assert!(feed(*v1, x[k]).abs() < 1e-5, "{v1} V: v(x) = {}", x[k]);
        }
        assert!((r.x[0][k] - 1.0).abs() < 1e-3 && (r.x[16][k] - root(9.0, 15.0, 40.0)).abs() < 1e-4, "{} {}", r.x[0][k], r.x[16][k]);
        assert!(e.warnings.is_empty(), "{:?}", e.warnings);
        // So is a node that a current source holds outside: 1 mA into 5 kohm beside a 1 V supply.
        let mut e = engine("held\nV1 s 0 1\nR0 s 0 1k\nI1 0 x 1m\nR1 x 0 5k\nD1 0 x d\n.model d d (is=1e-20)\n");
        let op = e.op().unwrap();
        assert!((v(&e, &op.x, "v(x)") - 5.0).abs() < 1e-6 && e.warnings.is_empty(), "{} {:?}", v(&e, &op.x, "v(x)"), e.warnings);
    }

    #[test]
    fn a_long_step_of_a_compiled_model_is_shortened_on_its_line() {
        // A base that nothing holds yet lands at 1 MV while the other nodes of the device stay where they are,
        // one of them a node of the model that only refers to ground. The device is evaluated between the two
        // points: 1 V across it (twice half a volt), and the nodes that did not move have not moved.
        use crate::engine::shorten;
        let last = [0.0, 0.7, 0.1, 0.0, 0.0];
        let asked = [0.0, 1e6 + 0.7, 0.1, 0.0, 0.0];
        let mut x = asked;
        assert!(shorten(&last, &mut x, &[1, 2, 3, 4]));
        for (got, expected) in x.iter().zip([0.0, 1.7, 0.1, 0.0, 0.0]) {
            assert!((got - expected).abs() < 1e-12, "{x:?}");
        }
        // half of what is across the device already is no long step, and a stack that rises together is none
        let (last, asked) = ([0.0, 10.0, 0.0], [0.0, 19.9, 0.0]);
        let mut x = asked;
        assert!(!shorten(&last, &mut x, &[1, 2]) && x == asked);
        let (last, asked) = ([0.0, 0.7, 0.1], [0.0, 1000.7, 1000.1]);
        let mut x = asked;
        assert!(!shorten(&last, &mut x, &[1, 2]) && x == asked);
    }

    #[test]
    fn a_current_that_rounding_moves_by_more_than_its_tolerance_ends_the_iteration() {
        // A source feeds a diode and a resistor in series through a conductance of 1 to 1000 kS that the
        // netlist writes as a behavioural source, evaluated anew in every iteration as the series resistances
        // inside a compact model are. The current is a difference of two terms of up to 1e6 A, whose last
        // digit is 1e-10 A: in some of the circuits it goes on changing by more than `abstol` for ever, with
        // every voltage at rest (about 1 in 60, and which ones depends on the last bit of the exponential).
        // The exact current solves v1 = i/g + vd + i r with i = is (exp(vd/vt) - 1) + gmin vd.
        let vt = 1.380649e-23 * 300.15 / 1.602176634e-19;
        let mut seed = 1u64;
        let mut uniform = |lo: f64, hi: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        let mut uncertain = 0;
        for k in 0..2000 {
            let (v1, g, r) = (uniform(0.3, 1.2), 10f64.powf(uniform(3.0, 6.0)), 10f64.powf(uniform(8.0, 10.0)));
            let current = |vd: f64| 1e-14 * ((vd / vt).exp() - 1.0) + 1e-12 * vd;
            let (mut lo, mut hi) = (0.0, v1);
            for _ in 0..200 {
                let vd = 0.5 * (lo + hi);
                if vd + current(vd) * (r + 1.0 / g) < v1 { lo = vd } else { hi = vd }
            }
            let i = current(lo);
            let mut e = engine(&format!("series\nV1 a 0 {v1:e}\nB1 a b I = {g:e}*(v(a) - v(b))\nD1 b m d\nR1 m 0 {r:e}\n.model d d (is=1e-14)\n"));
            let op = e.op().unwrap_or_else(|why| panic!("circuit {k}: {why}"));
            assert!(op.method == "newton" && op.iterations < 60, "circuit {k}: {} iterations, {}", op.iterations, op.method);
            assert!((v(&e, &op.x, "v(m)") - i * r).abs() < 1e-3 * i * r + 1e-6, "circuit {k}: {} V, exact {}", v(&e, &op.x, "v(m)"), i * r);
            // (the rounding of the two terms, and of the voltages the source refers to)
            let rounding = 4.0 * f64::EPSILON * g * v1;
            assert!((v(&e, &op.x, "i(v1)") + i).abs() < 1e-3 * i + 1e-12 + rounding, "circuit {k}: {} A, exact {i}", -v(&e, &op.x, "i(v1)"));
            for w in &e.warnings {
                assert!(w.starts_with("i(v1) is uncertain by about"), "circuit {k}: {w}");
                uncertain += 1;
            }
        }
        assert!((1..200).contains(&uncertain), "{uncertain}");
    }

    #[test]
    fn a_node_that_rounding_never_lets_rest_ends_the_iteration() {
        // Four transistors in series, all off, each a subthreshold current is (exp(-vs/u) - exp(-vd/u))
        // between inner nodes behind the conductances of its two ends (10 to 1000 S), as inside a compact
        // model. The nodes between them hold on to 1e-11 S or less, and the currents into them are known to
        // the last digit of 1000 S times their voltage: they move by more than their tolerance from one
        // iteration to the next and never stop. The exact voltages follow from the one current through all
        // four, I = (1 - exp(-v1/u)) / sum(1/is) and exp(-v_j/u) = 1 - I sum(1/is, the transistors below j).
        const U: f64 = 0.035;
        let mut seed = 7u64;
        let mut uniform = |lo: f64, hi: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            lo + (hi - lo) * ((seed >> 11) as f64 / (1u64 << 53) as f64)
        };
        let (mut found, mut beyond) = (0, 0);
        for _ in 0..1000 {
            let v1 = uniform(0.3, 3.0);
            let mut net = format!("stack\nV1 n0 0 {v1:e}\nV2 n4 0 0\n");
            let mut each = vec![];
            for k in 0..4 {
                let (is, gd, gs) = (10f64.powf(uniform(-13.0, -10.0)), 10f64.powf(uniform(1.0, 3.0)), 10f64.powf(uniform(1.0, 3.0)));
                let (d, s) = (format!("n{k}"), format!("n{}", k + 1));
                net += &format!("Bd{k} {d} d{k} I = {gd:e}*(v({d}) - v(d{k}))\nBs{k} s{k} {s} I = {gs:e}*(v(s{k}) - v({s}))\n");
                net += &format!("Bc{k} d{k} s{k} I = {is:e}*(exp(-v(s{k})/{U}) - exp(-v(d{k})/{U}))\n");
                each.push(1.0 / is);
            }
            let through = (1.0 - (-v1 / U).exp()) / each.iter().sum::<f64>();
            let mut e = engine(&net);
            // (the matrix can also be singular to rounding, and the message says so)
            let op = match e.op() {
                Ok(op) => op,
                Err(why) => {
                    assert!(why.to_string().contains("singular matrix"), "{net}{why}");
                    continue;
                }
            };
            found += 1;
            let says = |w: &String| w.split("is uncertain by about ").nth(1).and_then(|t| t.split_once(" V")).and_then(|(d, _)| d.parse::<f64>().ok()).unwrap_or(0.0);
            let uncertain = e.warnings.iter().map(says).fold(0.0, f64::max);
            let far = (1..4).any(|j| {
                let exact = -U * (1.0 - through * each[j..].iter().sum::<f64>()).ln();
                (v(&e, &op.x, &format!("v(n{j})")) - exact).abs() > 1e-3 * exact + 1e-6 + uncertain
            });
            assert!(!far || uncertain > 0.0, "a wrong voltage without a warning\n{net}");
            beyond += far as usize;
        }
        // (the size of the uncertainty is an estimate, and close to a bound)
        assert!(found >= 990 && beyond <= 10, "{found} found, {beyond} further off than said");
    }

    #[test]
    fn a_solution_that_rounding_leaves_uncertain_is_said_to_be() {
        // 1 pA into three nodes tied by resistors of r, with 1 Tohm to ground at one of them: v(c) = 1 V
        // for any r. The conductance to ground is 1e-15 of the others at r = 1 mohm, and is rounded away
        // when the matrix is filled: no solver of the nodal equations in double precision has the answer
        // (ngspice 45.2 gives 1.099512 V). The answer comes with a warning then, or not at all.
        for (r, sure) in [("1k", true), ("1", false), ("10m", false), ("1m", false), ("10u", false)] {
            let mut e = engine(&format!("leak\nI1 0 a 1p\nR1 a b {r}\nR2 b c {r}\nR3 c a {r}\nR4 c 0 1T\n"));
            match e.op() {
                Ok(op) => {
                    let vc = v(&e, &op.x, "v(c)");
                    let right = (vc - 1.0).abs() < 1e-3 * 1.0 + 1e-6;
                    assert_eq!(e.warnings.is_empty(), sure, "r = {r}: {:?}", e.warnings);
                    assert!(right || e.warnings.iter().any(|w| w.contains("is uncertain by about")), "r = {r}: {vc} without a warning");
                }
                Err(why) => assert!(!sure && why.to_string().contains("singular matrix"), "r = {r}: {why}"),
            }
        }
        // an ordinary circuit with milliohm wires has no such warning
        let mut e = engine("wires\nV1 in 0 12\nR1 in a 1m\nR2 a b 1m\nC1 b 0 1u\nR3 b 0 1meg\n");
        e.op().unwrap();
        assert!(e.warnings.is_empty(), "{:?}", e.warnings);
    }
}
