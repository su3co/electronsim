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
    /// How it was reached: `newton`, `gmin stepping` or `source stepping`.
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

/// Frequencies of the AC analysis: the grid of ngspice, so that the two can be compared point by point.
/// Per decade, as many steps as whole `points` per decade fit between the two ends, spread evenly so that
/// the last point is the stop frequency; per octave, steps of 2^(1/points) from the start up to the last
/// one that is not above the stop frequency. A linear sweep is that of `sweep_points`.
pub fn ac_points(kind: SweepKind, points: usize, start: f64, stop: f64) -> Result<Vec<f64>> {
    let lin = sweep_points(kind, points, start, stop)?;
    let steps = |per_unit: f64| (per_unit * points as f64 + 1e-9).floor() as usize;
    Ok(match kind {
        SweepKind::Lin => lin,
        SweepKind::Dec => {
            let n = steps((stop / start).log10());
            (0..=n).map(|i| if i == n && n > 0 { stop } else { start * (stop / start).powf(i as f64 / n.max(1) as f64) }).collect()
        }
        SweepKind::Oct => (0..=steps((stop / start).log2())).map(|i| start * 2f64.powf(i as f64 / points as f64)).collect(),
    })
}

impl Engine {
    /// Newton iteration from `x`. Returns the iteration count.
    pub(crate) fn newton(&mut self, x: &mut Vec<f64>, ld: Load, maxit: usize) -> Result<usize> {
        self.newton_with_current(x,ld,maxit,&[])
    }

    pub(crate) fn newton_with_current(&mut self, x:&mut Vec<f64>, ld:Load, maxit:usize, current:&[f64]) -> Result<usize> {
        let o = self.ckt.options.clone();
        let mut ld = ld;
        // linear equations are solved by their first solution: no second one to confirm it
        let exact = self.linear && !ld.uic;
        for it in 0..maxit {
            self.load(x, &ld);
            if let Some(f) = self.fault.take() {
                bail!(f);
            }
            ld.init = false;
            self.solver.factor()?;
            let mut xn = self.rhs.clone();
            for (v,b) in xn.iter_mut().zip(current) { *v+=b; }
            self.solver.solve(&mut xn);
            if xn.iter().any(|v| !v.is_finite()) {
                bail!("the iteration diverged (non-finite solution)");
            }
            let mut conv = !self.noncon && (it > 0 || exact);
            // (`settled`: the last change is a tenth of what convergence asks, or less)
            let mut settled = !exact;
            if conv && !exact {
                for i in 0..self.n {
                    let tol = o.reltol * xn[i].abs().max(x[i].abs()) + if self.is_voltage[i] { o.vntol } else { o.abstol };
                    let d = (xn[i] - x[i]).abs();
                    if d > tol {
                        conv = false;
                        break;
                    }
                    settled &= d <= 0.1 * tol;
                }
            }
            *x = xn;
            if conv {
                // Make the stored charges those of the solution. Where the last iteration moved the
                // solution by a tenth of the tolerance or less, the charges of the iterate before it are
                // that close too, and the devices are not evaluated once more for them.
                if !settled {
                    self.load(x, &ld);
                }
                return Ok(it + 1);
            }
        }
        bail!("no convergence in {maxit} iterations")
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
    /// time zero.
    pub fn op_for(&mut self, tran: bool) -> Result<OpPoint> {
        let o = self.ckt.options.clone();
        let dc = |gmin: f64| Load { tran_op: tran, ..Load::dc(gmin) };
        let start = |e: &Engine| {
            let mut x = vec![0.0; e.n];
            for (node, v) in &e.ckt.nodesets {
                if *node > 0 {
                    x[*node - 1] = *v;
                }
            }
            x
        };
        let mut x = start(self);
        let base = Load { init: true, ..dc(o.gmin) };
        if let Ok(it) = self.newton(&mut x, base, o.itl1) {
            self.accept_switches(&x);
            return Ok(OpPoint { x, iterations: it, method: "newton" });
        }
        // gmin stepping: a conductance from every node to ground, removed in decades
        let mut x = start(self);
        let mut total = 0;
        let mut ok = true;
        let mut g = 1e-2;
        let mut first = true;
        while g >= o.gmin * 0.999 {
            match self.newton(&mut x, Load { gshunt: g, init: first, ..dc(o.gmin) }, o.itl1) {
                Ok(it) => total += it,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
            first = false;
            g /= 10.0;
        }
        if ok {
            if let Ok(it) = self.newton(&mut x, dc(o.gmin), o.itl1) {
                self.accept_switches(&x);
                return Ok(OpPoint { x, iterations: total + it, method: "gmin stepping" });
            }
        }
        // source stepping: ramp the sources from zero
        let mut x = vec![0.0; self.n];
        let mut total = 0;
        let (mut s, mut ds) = (0.0f64, 0.1f64);
        let mut first = true;
        let mut last_err = None;
        while s < 1.0 {
            let target = (s + ds).min(1.0);
            let mut trial = x.clone();
            match self.newton(&mut trial, Load { src_scale: target, init: first, ..dc(o.gmin) }, o.itl1) {
                Ok(it) => {
                    total += it;
                    x = trial;
                    s = target;
                    first = false;
                    ds = (ds * 1.5).min(0.25);
                }
                Err(e) => {
                    last_err = Some(e);
                    ds /= 4.0;
                    if ds < 1e-6 {
                        break;
                    }
                }
            }
        }
        if s >= 1.0 {
            self.accept_switches(&x);
            return Ok(OpPoint { x, iterations: total, method: "source stepping" });
        }
        Err(anyhow!("the operating point did not converge (plain Newton, gmin stepping and source stepping all failed): {}", last_err.map(|e| e.to_string()).unwrap_or_default()))
    }

    /// DC sweep of one or two independent sources.
    pub fn dc_sweep(&mut self, sweeps: &[DcSweep]) -> Result<DcResult> {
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
                let x = match prev.clone() {
                    // continuation from the previous point
                    Some(mut x) => match self.newton(&mut x, Load::dc(o.gmin), o.itl1) {
                        Ok(_) => x,
                        Err(_) => self.op()?.x,
                    },
                    None => self.op()?.x,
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
        let freqs = ac_points(kind, points, fstart, fstop)?;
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
        // (the waveform parameters that the netlist leaves out take their defaults from tstep and tstop)
        self.source_defaults(Some((tstep, tstop)));
        let x = if uic {
            self.start_uic()
        } else {
            let op = self.op_for(true)?;
            self.start_transient(&op.x, o.gmin);
            op.x
        };
        let r = self.integrate(tstep,tstop,tstart,tmax,x);
        self.source_defaults(None);
        r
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
        // a switch changed at the last point: the voltages jump within the step that follows it
        let mut jump = false;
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
                    // the sources have a corner here, or a switch changes; not where a step was only cut to meet the
                    // threshold of a switch and has not quite: nothing happens to the circuit there
                    let corner = self.jumps.1 || at_bp && !self.at_crossing();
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
                    if corner {
                        // restart with a short backward-Euler step (no smooth history crosses the corner: the
                        // following steps are judged by the predictor until three points lie behind them again)
                        trap = false;
                        let gap = bps.get(next_bp + at_bp as usize).copied().unwrap_or(tstop) - t;
                        h = h.min(0.05 * gap.max(hmin * 100.0)).min(hmax / 10.0).max(hmin * 10.0);
                        xprev = None;
                        older = None;
                    } else if jump || self.jumps.0 {
                        // the voltages before a jump say nothing about those after it
                        trap = false;
                        h = h.min(xprev.as_ref().unwrap().1);
                        xprev = None;
                        older = None;
                    } else {
                        trap = use_trap;
                    }
                    jump = self.jumps.1;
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
    fn the_frequencies_of_an_ac_sweep_are_those_of_ngspice() {
        // ngspice 45.2, `ac dec 10 10k 5g`: 57 points, the second 12640.59 Hz, the last two 3.955512e9 and 5e9;
        // `ac oct 100 250k 10meg`: 533 points, the last 9.986644e6; `ac oct 3 1k 10k`: 10 points, the last two
        // 6349.604 and 8000; `ac dec 10 1 1meg`: 61 points; `ac dec 3 1k 1.5k`: 1 point; `ac lin 5 1 2`: 5 points
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-6;
        let f = ac_points(SweepKind::Dec, 10, 1e4, 5e9).unwrap();
        assert!(f.len() == 57 && f[0] == 1e4 && close(f[1], 12640.59) && close(f[55], 3.955512e9) && f[56] == 5e9, "{f:?}");
        let f = ac_points(SweepKind::Oct, 100, 250e3, 10e6).unwrap();
        assert!(f.len() == 533 && close(f[532], 9.986644e6), "{}", f.len());
        let f = ac_points(SweepKind::Oct, 3, 1e3, 10e3).unwrap();
        assert!(f.len() == 10 && close(f[8], 6349.604) && close(f[9], 8000.0), "{f:?}");
        let f = ac_points(SweepKind::Dec, 10, 1.0, 1e6).unwrap();
        assert!(f.len() == 61 && close(f[10], 10.0) && f[60] == 1e6, "{f:?}");
        let f = ac_points(SweepKind::Lin, 5, 1.0, 2.0).unwrap();
        assert!(f.len() == 5 && f[1] == 1.25);
        assert_eq!(ac_points(SweepKind::Dec, 3, 1e3, 1.5e3).unwrap(), [1e3]);
        // the analysis itself runs on that grid
        let mut e = engine("a low-pass\nV1 a 0 ac 1\nR1 a b 1k\nC1 b 0 1n");
        let ac = e.ac(SweepKind::Dec, 10, 1e4, 5e9).unwrap();
        assert!(ac.freqs.len() == 57 && close(ac.freqs[1], 12640.59), "{:?}", ac.freqs);
        // the sweeps of the noise and the S-parameter analyses keep steps of exactly 10^(1/points) and end
        // on the stop frequency, so that a band is covered whole
        let f = sweep_points(SweepKind::Dec, 10, 1e4, 5e9).unwrap();
        assert!(f.len() == 58 && close(f[1], 12589.25) && f[57] == 5e9, "{f:?}");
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
}
