//! The analyses: operating point, DC sweep, AC, transient, noise, transfer
//! function and sensitivities.

use crate::circuit::{Analysis, BOLTZMANN, Circuit, DcSweep, Device, Kind, Node, SweepKind};
use crate::engine::{Engine, Load, NoiseSource};
use crate::sparse::Solver;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;
use rayon::prelude::*;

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

/// Poles and zeros (rad/s) of a transfer function, each as many times as
/// it is repeated, with its gain at zero frequency (zero with a zero
/// there).
#[derive(Clone, Debug)]
pub struct PzResult {
    pub poles: Vec<Complex64>,
    pub zeros: Vec<Complex64>,
    pub gain: f64,
    /// What stands before the lowest power of `s` at low frequency: the
    /// transfer function tends to `leading * s^m` for `s -> 0`, `m` the
    /// number of zeros at the origin. Without such a zero it is the gain.
    /// The transfer function is `leading * s^m * prod(1 - s/z) / prod(1 -
    /// s/p)`, over the zeros `z` away from the origin and the poles `p`.
    pub leading: f64,
}

/// The derivatives of an output with respect to the parameters of the
/// elements (`.sens`), in units of the output per unit of the parameter.
#[derive(Clone, Debug)]
pub struct SensResult {
    /// The frequencies; empty for the sensitivities of the operating point.
    pub freqs: Vec<f64>,
    /// The output itself: one value, or one per frequency.
    pub output: Vec<Complex64>,
    /// Name, value and derivatives of each parameter.
    pub parameters: Vec<(String, f64, Vec<Complex64>)>,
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
    /// With a noise analysis of a two-port: its noise parameters at every
    /// frequency, for a source at the temperature `kelvin`.
    pub noise: Option<Vec<NoiseParameters>>,
    /// Temperature of the circuit (K).
    pub kelvin: f64,
}

/// The noise parameters of a two-port, port 1 its input, for a source at the
/// temperature of the circuit: `F = Fmin + 4 Rn/z0 |S - Sopt|^2 / ((1 -
/// |S|^2) |1 + Sopt|^2)` is its noise factor from a source of the
/// reflection coefficient `S`.
#[derive(Clone, Copy, Debug)]
pub struct NoiseParameters {
    /// Noise figure from a source of the reference resistance (dB).
    pub nf: f64,
    /// Noise figure from the best source (dB).
    pub nfmin: f64,
    /// Equivalent noise resistance (ohm).
    pub rn: f64,
    /// Reflection coefficient of the best source, by the reference
    /// resistance of port 1.
    pub sopt: Complex64,
}

impl NoiseParameters {
    /// From the scattering matrix `s` (row-major) and the correlation matrix
    /// `c` of the noise waves that leave the two ports, both referred to
    /// matched ports, `z0` the reference resistance of port 1 and `kelvin`
    /// the temperature of the source.
    ///
    /// The noise of the network is that of a voltage `e` in series with its
    /// input and a current `i` beside it (Hillbrand and Russer, IEEE Trans.
    /// Circuits Syst. 23, 235, 1976): `b1 = ((1 - s11) e - z0 (1 + s11) i) /
    /// (2 sqrt(z0))`, `b2 = -s21 (e + z0 i) / (2 sqrt(z0))`.
    fn of(s: &[Complex64], c: &[Complex64], z0: f64, kelvin: f64) -> NoiseParameters {
        let kt4 = 4.0 * BOLTZMANN * kelvin;
        let db = |f: f64| 10.0 * f.log10();
        // e = sqrt(z0) (b1 - p b2), i = -(b1 + q b2) / sqrt(z0)
        let (p, q) = ((1.0 + s[0]) / s[2], (1.0 - s[0]) / s[2]);
        let (c11, c12, c22) = (c[0].re, c[1], c[3].re);
        let ee = z0 * (c11 + p.norm_sqr() * c22 - 2.0 * (p.conj() * c12).re);
        let ii = (c11 + q.norm_sqr() * c22 + 2.0 * (q.conj() * c12).re) / z0;
        let ei = -(c11 + q.conj() * c12 - p * c12.conj() - p * q.conj() * c22);
        // F(Y) = 1 + <|i + Y e|^2> / (4 k T Re Y), smallest at Y = (root + j Im ei) / ee
        let root = (ee * ii - ei.im * ei.im).max(0.0).sqrt();
        let y = Complex64::new(root, ei.im) * z0;
        // (not below that of a noiseless network by the last digits)
        let excess = (2.0 * (ei.re + root) / kt4).max(0.0);
        let sopt = if ee + y.norm() > 0.0 { (ee - y) / (ee + y) } else { Complex64::new(0.0, 0.0) };
        NoiseParameters { nf: db(1.0 + 4.0 * c22 / (s[2].norm_sqr() * kt4)), nfmin: db(1.0 + excess), rn: ee / kt4, sopt }
    }
}

/// S-parameters of `ckt` seen from `ports` (pairs of nodes), every port
/// with the reference resistance `z0`: the small-signal response at the
/// operating point with each port terminated in `z0` and driven in turn.
/// The AC values of the circuit's own sources play no part.
#[allow(clippy::too_many_arguments)]
pub fn sparams(ckt: &Circuit, ports: &[(Node, Node)], z0: f64, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
    sparams_of(ckt, ports, z0, false, kind, points, fstart, fstop)
}

/// [`sparams`] with the noise parameters of a two-port.
#[allow(clippy::too_many_arguments)]
pub fn sparams_with_noise(ckt: &Circuit, ports: &[(Node, Node)], z0: f64, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
    sparams_of(ckt, ports, z0, true, kind, points, fstart, fstop)
}

#[allow(clippy::too_many_arguments)]
fn sparams_of(ckt: &Circuit, ports: &[(Node, Node)], z0: f64, noise: bool, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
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
    let terminations: Vec<String> = (1..=ports.len()).map(|k| format!("r#port{k}")).collect();
    let ports: Vec<(Node, Node, f64)> = ports.iter().map(|(p, n)| (*p, *n, z0)).collect();
    e.sp_between(&ports, &sweep_points(kind, points, fstart, fstop)?, noise.then_some(&terminations[..]))
}

impl Engine {
    /// S-parameters between ports `(p, n, z0)` that the circuit already
    /// terminates in their reference resistances: one ampere is driven into
    /// each port in turn at the operating point, and
    /// `S_ij = 2 v_i / sqrt(z0_i z0_j) - delta_ij`. The circuit's own
    /// sources are off.
    pub fn sp_terminated(&mut self, ports: &[(Node, Node, f64)], freqs: &[f64]) -> Result<SpResult> {
        self.sp_between(ports, freqs, None)
    }

    /// [`Engine::sp_terminated`], with the noise parameters of a two-port
    /// when `noise` names the resistors that terminate the ports: their
    /// noise is not that of the network.
    fn sp_between(&mut self, ports: &[(Node, Node, f64)], freqs: &[f64], noise: Option<&[String]>) -> Result<SpResult> {
        let op = self.op()?;
        let mut solver = self.complex_solver();
        let np = ports.len();
        if noise.is_some() && np != 2 {
            bail!("noise parameters are those of a two-port, port 1 its input: this circuit has {np} port{}", if np == 1 { "" } else { "s" });
        }
        let zero = Complex64::new(0.0, 0.0);
        let mut out = SpResult { freqs: freqs.to_vec(), s: Vec::with_capacity(freqs.len()), n: np, z0: ports[0].2, z0s: ports.iter().map(|p| p.2).collect(), noise: noise.map(|_| vec![]), kelvin: self.temp + 273.15 };
        let sources = if noise.is_some() { self.noise_sources(&op.x) } else { vec![] };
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
            if let (Some(terminations), Some(noise)) = (noise, &mut out.noise) {
                // the wave that leaves a port into its reference resistance is v / sqrt(z0): from every
                // equation to the wave of each port
                let to_wave: Vec<Vec<Complex64>> = ports.iter().map(|(p, n, z0)| {
                    let mut y = vec![zero; self.n];
                    for (node, sign) in [(*p, 1.0), (*n, -1.0)] {
                        if node > 0 {
                            y[node - 1] += sign / z0.sqrt();
                        }
                    }
                    solver.solve_transposed(&mut y);
                    y
                }).collect();
                let mut c = [zero; 4];
                for (source, density) in sources.iter().zip(self.densities(&sources, *f)) {
                    if terminations.contains(&source.device) {
                        continue;
                    }
                    let at = |y: &[Complex64], i: i32| if i < 0 { zero } else { y[i as usize] };
                    let t: Vec<Complex64> = to_wave.iter().map(|y| at(y, source.n) - at(y, source.p)).collect();
                    for k in 0..4 {
                        c[k] += t[k / 2] * t[k % 2].conj() * density;
                    }
                }
                for (_, rows, w) in self.block_noise(*f) {
                    for k in 0..4 {
                        c[k] += block_density(&rows, &w, &to_wave[k / 2], &to_wave[k % 2]);
                    }
                }
                noise.push(NoiseParameters::of(&m, &c, ports[0].2, out.kelvin));
            }
            out.s.push(m);
        }
        Ok(out)
    }

    /// The `.sp` analysis: S-parameters between the RF ports of the circuit
    /// (voltage sources with `portnum`), each referred to its own `z0`.
    pub fn sp(&mut self, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
        self.sp_of(false, kind, points, fstart, fstop)
    }

    /// [`Engine::sp`] with the noise parameters of a two-port (`.sp ... 1`).
    pub fn sp_with_noise(&mut self, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
        self.sp_of(true, kind, points, fstart, fstop)
    }

    fn sp_of(&mut self, noise: bool, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<SpResult> {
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
        let terminations: Vec<String> = ports.iter().map(|p| format!("{}#z0", p.source)).collect();
        self.sp_between(&pn, &sweep_points(kind, points, fstart, fstop)?, noise.then_some(&terminations[..]))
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
        self.landing = 1.0;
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

    /// The densities (A^2/Hz) of noise sources at the frequency `f`; for
    /// those of compiled models the model gives the spectrum.
    fn densities(&self, sources: &[NoiseSource], f: f64) -> Vec<f64> {
        let by_model = self.model_noise(f);
        sources.iter().map(|s| match s.model {
            Some((e, src)) => by_model.iter().find(|(ei, _)| *ei == e).map(|(_, d)| d[src]).unwrap_or(0.0),
            None => s.white + s.flicker / f.powf(s.exponent),
        }).collect()
    }

    /// The noise of the S-parameter blocks whose files give noise
    /// parameters, at the frequency `f`: the block, the rows of its two
    /// equations and the correlation of what the noise adds to them.
    fn block_noise(&self, f: f64) -> Vec<(&str, [usize; 2], [Complex64; 4])> {
        self.ckt.devices.iter().filter_map(|d| {
            let Kind::Nport { net, model, .. } = &d.kind else { return None };
            // the matrix that the small-signal equations use
            let inside = f >= net.freqs[0] * (1.0 - 1e-9) && f <= net.freqs[net.freqs.len() - 1] * (1.0 + 1e-9);
            let s = if inside { net.at(f) } else { model.at(Complex64::new(0.0, 2.0 * std::f64::consts::PI * f)) };
            let w = net.noise_waves(f, &s)?;
            Some((d.name.as_str(), [1, 2].map(|k| self.unknown(&format!("i({}#{k})", d.name)).expect("the current of a port")), w))
        }).collect()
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
        r.contributions.extend(self.block_noise(0.0).into_iter().map(|(name, ..)| (name.to_string(), "noise".to_string(), vec![])));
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
            for (k, (s, density)) in sources.iter().zip(self.densities(&sources, *f)).enumerate() {
                let z = at(s.n) - at(s.p);
                let d = z.norm_sqr() * density;
                r.contributions[k].2.push(d);
                total += d;
            }
            for (k, (_, rows, w)) in self.block_noise(*f).iter().enumerate() {
                // (noise parameters that no two-port can have may come out below zero)
                let d = block_density(rows, w, &y, &y).re.max(0.0);
                r.contributions[sources.len() + k].2.push(d);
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
    /// The linearised circuit is `(G + s C) x = b u`, `y = c^T x`. Its
    /// natural frequencies are the finite eigenvalues of the pencil `(G,
    /// -C)`; the zeros of the system matrix `[[G + s C, -b], [c^T, 0]]` are
    /// the values of `s` at which an input gives no output, and the natural
    /// frequencies that this output does not see or this input does not
    /// move. Candidates for both come from two dense eigenvalue steps (so
    /// the analysis is for circuits of up to a few thousand unknowns): the
    /// QZ algorithm (faer) on the pencil balanced as Lemonnier and Van
    /// Dooren (SIAM J. Matrix Anal. Appl. 28, 2006), and the eigenvalues of
    /// the shifted and inverted matrix at shifts spread over the range
    /// found, which gives the small roots the accuracy the large ones take
    /// from QZ. Each candidate is polished on the circuit's sparse matrix
    /// by inverse iteration with a moving shift, and dropped when a start
    /// beside it does not come back to it: that is what an eigenvalue at
    /// infinity made finite by rounding does.
    ///
    /// What a root is in this transfer function is read from the transfer
    /// function itself. The turns of its phase around a small circle about
    /// the root count the zeros less the poles inside (the argument
    /// principle): a repeated root gets its multiplicity, a natural
    /// frequency outside the transfer function counts as nothing. Zeros at
    /// the origin are counted the same way on a circle inside the smallest
    /// pole, and `leading` is the first term of the expansion of the
    /// transfer function at zero frequency that is not zero. No size in
    /// the analysis is absolute: a root is judged against its own
    /// magnitude. Before the result is returned, the product over its
    /// poles and zeros is compared with the response of the circuit at
    /// points between the roots; the analysis is an error when they differ.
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
        if c.iter().all(|v| *v == 0.0) {
            // no capacitor, no inductor: no dynamics
            let gain = self.tf(out, reference, input)?.gain;
            return Ok(PzResult { poles: vec![], zeros: vec![], gain, leading: gain });
        }
        let zero = Complex64::new(0.0, 0.0);

        // The finite eigenvalues `s` of a pencil `A + s B`, by the QZ algorithm (faer) on the balanced
        // pencil. Balancing as Lemonnier and Van Dooren (SIAM J. Matrix Anal. Appl. 28, 2006): rows and
        // columns are scaled, by powers of two, until each row and each column of `|A|^2 + |B|^2` has
        // about the same sum (`B` in the unit that gives the two matrices one size). The eigenvalues
        // come as pairs `(alpha, beta)`, `s = -alpha / beta`, one per unknown: a pair without `beta`
        // is an eigenvalue at infinity (an equation without dynamics).
        fn finite_eigenvalues(mut a: faer::Mat<f64>, mut b: faer::Mat<f64>) -> Result<Vec<Complex64>> {
            use faer::dyn_stack::{MemBuffer, MemStack};
            use faer::linalg::evd::ComputeEigenvectors;
            let m = a.nrows();
            for _ in 0..3 {
                let (na, nb) = (a.norm_l2(), b.norm_l2());
                if !(na > 0.0 && nb > 0.0) {
                    return Ok(vec![]);
                }
                let w = (na / nb) * (na / nb);
                let mut moved = false;
                for _ in 0..50 {
                    let mut again = false;
                    for columns in [true, false] {
                        for k in 0..m {
                            let at = |l: usize| if columns { (l, k) } else { (k, l) };
                            let sum: f64 = (0..m).map(|l| a[at(l)] * a[at(l)] + w * b[at(l)] * b[at(l)]).sum();
                            if !(sum > 0.0 && sum.is_finite()) {
                                continue;
                            }
                            let power = (-0.5 * sum.log2()).round() as i32;
                            if power != 0 {
                                let factor = 2f64.powi(power);
                                for l in 0..m {
                                    a[at(l)] *= factor;
                                    b[at(l)] *= factor;
                                }
                                again = true;
                            }
                        }
                    }
                    if !again {
                        break;
                    }
                    moved = true;
                }
                if !moved {
                    break;
                }
            }
            let (na, nb) = (a.norm_l2(), b.norm_l2());
            let par = faer::get_global_parallelism();
            let (mut re, mut im, mut beta) = (faer::diag::Diag::<f64>::zeros(m), faer::diag::Diag::<f64>::zeros(m), faer::diag::Diag::<f64>::zeros(m));
            let mut work = MemBuffer::new(faer::linalg::gevd::gevd_scratch::<f64>(m, ComputeEigenvectors::No, ComputeEigenvectors::No, par, Default::default()));
            faer::linalg::gevd::gevd_real(a.as_mut(), b.as_mut(), re.as_mut(), im.as_mut(), beta.as_mut(), None, None, par, MemStack::new(&mut work), Default::default())
                .map_err(|e| anyhow!("pz: the eigenvalue solver did not converge ({e:?})"))?;
            let (re, im, beta) = (re.column_vector(), im.column_vector(), beta.column_vector());
            let mut out = vec![];
            let mut i = 0;
            while i < m {
                let alpha = Complex64::new(re[i], im[i]);
                // a complex pair takes two places, and the first holds it: the other root is its conjugate
                let pair = im[i] != 0.0 && i + 1 < m;
                // at infinity to rounding: nothing of B is left in the pair
                if beta[i].abs() / nb > m as f64 * f64::EPSILON * alpha.norm() / na {
                    let s = -alpha / beta[i];
                    if s.re.is_finite() && s.im.is_finite() && s.norm() > 0.0 {
                        out.push(s);
                        if pair {
                            out.push(s.conj());
                        }
                    }
                }
                i += 1 + pair as usize;
            }
            Ok(out)
        }

        /// The circuit's matrix at a complex frequency, by the sparse solver: `G + s C`, and the
        /// system matrix `[[G + s C, -b], [c^T, 0]]` by elimination of that block.
        struct At<'a> {
            solver: &'a mut Solver<Complex64>,
            entries: &'a [(u32, u32)],
            g: &'a [f64],
            c: &'a [f64],
            b: &'a [f64],
            cv: &'a [f64],
            n: usize,
        }
        fn dot(u: &[f64], x: &[Complex64]) -> Complex64 {
            u.iter().zip(x).map(|(a, q)| q * *a).sum()
        }
        fn finite(x: &[Complex64]) -> bool {
            x.iter().all(|v| v.re.is_finite() && v.im.is_finite())
        }
        impl At<'_> {
            /// Factorise `G + s C`; false when it is singular to rounding.
            fn factor(&mut self, s: Complex64) -> bool {
                for k in 0..self.g.len() {
                    self.solver.values[k] = Complex64::new(self.g[k], 0.0) + s * self.c[k];
                }
                self.solver.factor().is_ok()
            }
            /// Solve in place with the matrix last factorised: `G + s C`, or with `system` the system
            /// matrix, whose last unknown is the input.
            fn solve(&self, system: bool, x: &mut [Complex64]) -> bool {
                if !system {
                    self.solver.solve(x);
                    return finite(x);
                }
                // [[A, -b], [c^T, 0]] [x; v] = [r; q]:  x = A^-1 r + A^-1 b v,  v = (q - c^T A^-1 r) / (c^T A^-1 b)
                let mut column: Vec<Complex64> = self.b.iter().map(|q| Complex64::new(*q, 0.0)).collect();
                self.solver.solve(&mut column);
                let (head, last) = x.split_at_mut(self.n);
                self.solver.solve(head);
                let h = dot(self.cv, &column);
                if h.norm() == 0.0 {
                    return false;
                }
                let v = (last[0] - dot(self.cv, head)) / h;
                head.iter_mut().zip(&column).for_each(|(x, q)| *x += q * v);
                last[0] = v;
                finite(x)
            }
            /// `C x`; with `system`, the last unknown (the input) has no part in it.
            fn dynamic(&self, x: &[Complex64]) -> Vec<Complex64> {
                let mut out = vec![Complex64::new(0.0, 0.0); x.len()];
                for (k, (r, col)) in self.entries.iter().enumerate() {
                    out[*r as usize] += x[*col as usize] * self.c[k];
                }
                out
            }
            /// The transfer function at `s`.
            fn transfer(&mut self, s: Complex64) -> Option<Complex64> {
                if !self.factor(s) {
                    return None;
                }
                let mut x: Vec<Complex64> = self.b.iter().map(|q| Complex64::new(*q, 0.0)).collect();
                self.solver.solve(&mut x);
                let h = dot(self.cv, &x);
                (h.re.is_finite() && h.im.is_finite()).then_some(h)
            }
            /// Candidates by a second way: with a shift `sigma` on the positive real axis, where a
            /// stable circuit has no root, `(A + sigma B)^-1 B` has the eigenvalues `1 / (sigma - s)`,
            /// and zero for every equation without dynamics. The inverse is applied by the sparse
            /// solver, which keeps what a small element between two large ones contributes; the
            /// eigenvalues are faer's, of the matrix balanced as Parlett and Reinsch (1969).
            fn shifted(&mut self, system: bool, sigma: f64) -> Option<Vec<Complex64>> {
                let len = self.n + system as usize;
                // the unknowns with dynamics: the columns of C with an entry
                let mut columns: Vec<Vec<(usize, f64)>> = vec![vec![]; len];
                for (k, (r, col)) in self.entries.iter().enumerate() {
                    if self.c[k] != 0.0 {
                        columns[*col as usize].push((*r as usize, self.c[k]));
                    }
                }
                let dynamic: Vec<usize> = (0..len).filter(|j| !columns[*j].is_empty()).collect();
                let d = dynamic.len();
                if !self.factor(Complex64::new(sigma, 0.0)) {
                    return None;
                }
                let mut k = faer::Mat::<f64>::zeros(d, d);
                for (jj, j) in dynamic.iter().enumerate() {
                    let mut x = vec![Complex64::new(0.0, 0.0); len];
                    for (i, v) in &columns[*j] {
                        x[*i] += *v;
                    }
                    if !self.solve(system, &mut x) {
                        return None;
                    }
                    for (ii, i) in dynamic.iter().enumerate() {
                        k[(ii, jj)] = x[*i].re;
                    }
                }
                loop {
                    let mut done = true;
                    for i in 0..d {
                        let (mut column, row): (f64, f64) = ((0..d).filter(|j| *j != i).map(|j| k[(j, i)].abs()).sum(), (0..d).filter(|j| *j != i).map(|j| k[(i, j)].abs()).sum());
                        if !(column > 0.0 && row > 0.0 && column.is_finite() && row.is_finite()) {
                            continue;
                        }
                        let (mut factor, sum) = (1.0, column + row);
                        while column < row / 2.0 {
                            factor *= 2.0;
                            column *= 4.0;
                        }
                        while column >= row * 2.0 {
                            factor /= 2.0;
                            column /= 4.0;
                        }
                        if (column + row) / factor < 0.95 * sum {
                            done = false;
                            for j in 0..d {
                                k[(i, j)] /= factor;
                                k[(j, i)] *= factor;
                            }
                        }
                    }
                    if done {
                        break;
                    }
                }
                let mu = k.eigenvalues().ok()?;
                let largest = mu.iter().fold(0.0f64, |a, x| a.max(x.norm()));
                Some(mu.into_iter().filter(|x| x.norm() > 1e-15 * largest).map(|x| sigma - 1.0 / x).filter(|s| s.re.is_finite() && s.im.is_finite() && s.norm() > 0.0).collect())
            }
            /// The root of the pencil at a candidate, by inverse iteration with the shift moved to the
            /// root as it shows (Wielandt): `(A + s B) z' = B z` makes `z'` the vector of the root
            /// nearest to `s`, longer than `z` by `1 / (s - root)`, so that the root is `s - z'^H z /
            /// z'^H z'`. Nothing but the sparse solve enters, whose result is as good as the matrix.
            /// The shift stays at the candidate until the root has settled, then follows it, which
            /// converges quadratically to a simple root. Given up when it leaves the candidate: an
            /// eigenvalue at infinity that roundoff has made finite has no root where it is.
            fn refine(&mut self, system: bool, s0: Complex64) -> Option<Complex64> {
                let len = self.n + system as usize;
                let mut z: Vec<Complex64> = (0..len).map(|i| Complex64::new(((i as f64 + 1.0) * 1.7).sin() + 0.1, 0.0)).collect();
                let near = |s: Complex64| s.re.is_finite() && s.im.is_finite() && (s - s0).norm() <= 0.1 * s0.norm();
                let root = 'found: {
                    // singular to rounding at a shift: the shift is the root
                    if !self.factor(s0) {
                        break 'found s0;
                    }
                    let (mut s, mut root, mut moving) = (s0, s0, false);
                    // how far the last step moved the root, relative to it
                    let mut moved = f64::INFINITY;
                    for _ in 0..24 {
                        if moving {
                            if !self.factor(root) {
                                break 'found root;
                            }
                            s = root;
                        }
                        let mut next = self.dynamic(&z);
                        if !self.solve(system, &mut next) {
                            break 'found s;
                        }
                        let (zz, nn): (Complex64, f64) = (next.iter().zip(&z).map(|(p, q)| p.conj() * q).sum(), next.iter().map(|p| p.norm_sqr()).sum());
                        // nothing comes back: no root that this vector has a part in
                        if !(nn > 0.0 && nn.is_finite()) {
                            return None;
                        }
                        let size = nn.sqrt();
                        z = next.iter().map(|x| x / size).collect();
                        let found = s - zz / nn;
                        if !near(found) {
                            return None;
                        }
                        moved = (found - root).norm() / found.norm();
                        root = found;
                        if moved <= 1e-14 {
                            break 'found root;
                        }
                        // the vector is that of the root: from here the shift goes with it
                        moving |= moved <= 1e-4;
                    }
                    // a repeated root with one vector is approached slowly: it is kept where it has got
                    // to, and counted with its neighbours
                    if moved > 1e-3 {
                        return None;
                    }
                    root
                };
                if (root - s0).norm() > 1e-2 * s0.norm() {
                    return None;
                }
                // Far outside the roots (and beside a repeated root at the origin) the inverse is large
                // at every shift, and the iteration reports each shift as a root. A root stays where it
                // is when the shift moves: from a shift beside it, the iteration comes back to it.
                let beside = root * (1.0 + 1e-3);
                if !self.factor(beside) {
                    return None;
                }
                let mut back = beside;
                for _ in 0..12 {
                    let mut next = self.dynamic(&z);
                    if !self.solve(system, &mut next) {
                        return None;
                    }
                    let (zz, nn): (Complex64, f64) = (next.iter().zip(&z).map(|(p, q)| p.conj() * q).sum(), next.iter().map(|p| p.norm_sqr()).sum());
                    if !(nn > 0.0 && nn.is_finite()) {
                        return None;
                    }
                    let size = nn.sqrt();
                    z = next.iter().map(|x| x / size).collect();
                    back = beside - zz / nn;
                    if (back - root).norm() <= 1e-6 * root.norm() {
                        break;
                    }
                }
                ((back - root).norm() <= 0.5 * (beside - root).norm()).then_some(root)
            }
            /// Zeros less poles of the transfer function inside a circle, by the argument principle:
            /// the turns of its phase along the circle.
            fn turns(&mut self, centre: Complex64, radius: f64) -> Option<i64> {
                use std::f64::consts::PI;
                let mut count = 16;
                while count <= 256 {
                    let values: Vec<Complex64> = (0..count).map_while(|k| self.transfer(centre + Complex64::from_polar(radius, 2.0 * PI * k as f64 / count as f64)).filter(|v| v.norm() > 0.0)).collect();
                    // a point of the circle is on a root
                    if values.len() < count {
                        return None;
                    }
                    let steps: Vec<f64> = (0..count).map(|k| (values[(k + 1) % count] / values[k]).arg()).collect();
                    if steps.iter().all(|a| a.abs() < 0.5 * PI) {
                        return Some((steps.iter().sum::<f64>() / (2.0 * PI)).round() as i64);
                    }
                    count *= 2;
                }
                None
            }
        }

        // Candidates for the natural frequencies (the finite eigenvalues of `G + s C`) and for the
        // zeros of the system matrix `[[G + s C, -b], [c^T, 0]]` (the zeros of the transfer function,
        // and the natural frequencies that this output does not see or this input does not move), by
        // the two eigenvalue steps; each is then polished on the circuit's own sparse matrix and
        // dropped when no root is where it was. Every size here is relative to the candidate itself:
        // a root is as good at 1 rad/s as at 1e12.
        let mut at = At { solver: &mut solver, entries: &entries, g: &g, c: &c, b: &b, cv: &cv, n };
        let tidy = |s: Complex64| if s.im.abs() < 1e-9 * s.norm() { Complex64::new(s.re, 0.0) } else { s };
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let scale = norm(&g) / norm(&c);
        // an output that does not follow the input at any frequency
        if [0.0, 1.0, 1e3].iter().all(|k| at.transfer(Complex64::from_polar(k * scale, std::f64::consts::FRAC_PI_3)).is_some_and(|h| h.norm() == 0.0)) {
            return Ok(PzResult { poles: vec![], zeros: vec![], gain: 0.0, leading: 0.0 });
        }
        let mut points: Vec<Complex64> = vec![];
        for system in [false, true] {
            let m = n + system as usize;
            let (mut a, mut bm) = (faer::Mat::<f64>::zeros(m, m), faer::Mat::<f64>::zeros(m, m));
            for (k, (r, col)) in entries.iter().enumerate() {
                a[(*r as usize, *col as usize)] += g[k];
                bm[(*r as usize, *col as usize)] += c[k];
            }
            if system {
                for i in 0..n {
                    a[(i, n)] = -b[i];
                    a[(n, i)] = cv[i];
                }
            }
            let mut candidates = finite_eigenvalues(a, bm)?;
            // the shifts: over what the first step found, three decades apart (a shift shows best
            // the roots of its own size and somewhat larger), six at most
            let (low, high) = candidates.iter().fold((scale, scale), |(l, h), s| (l.min(s.norm()), h.max(s.norm())));
            let shifts = (((high / low).log10() / 3.0).ceil() as usize + 1).min(6);
            for k in 0..shifts {
                let sigma = 0.1 * low * (10.0 * high / low).powf(k as f64 / shifts as f64);
                if let Some(more) = (0..3).find_map(|k| at.shifted(system, sigma * 2f64.powi(k))) {
                    candidates.extend(more);
                }
            }
            for z in candidates {
                // a candidate at a root already found (the steps return the same roots) adds nothing
                if points.iter().any(|p| (*p - z).norm() <= 1e-9 * z.norm()) {
                    continue;
                }
                if let Some(s) = at.refine(system, z) {
                    points.push(tidy(s));
                }
            }
        }
        // one point for the candidates that were polished onto one root
        let mut distinct: Vec<(Complex64, f64)> = vec![];
        for z in points {
            match distinct.iter_mut().find(|(sum, k)| (*sum / *k - z).norm() <= 1e-9 * z.norm()) {
                Some((sum, k)) => {
                    *sum += z;
                    *k += 1.0;
                }
                None => distinct.push((z, 1.0)),
            }
        }
        let distinct: Vec<Complex64> = distinct.into_iter().map(|(sum, k)| tidy(sum / k)).collect();

        // What each point is in this transfer function is read from the transfer function itself:
        // the turns of its phase around a small circle about the point are the zeros less the poles
        // inside (the argument principle). A natural frequency that the output does not see takes
        // no turn and drops out; a repeated root takes as many turns as it is repeated.
        // (A point around which the phase cannot be followed is left out: the matrix at a frequency far
        // above every root holds nothing of G any more. The check at the end tells whether it mattered.)
        let mut orders: Vec<(Complex64, i64)> = vec![];
        for (i, z) in distinct.iter().enumerate() {
            let gap = distinct.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, o)| (o - z).norm()).fold(f64::INFINITY, f64::min);
            let radius = (1e-3 * z.norm()).min(0.3 * gap);
            orders.push((*z, at.turns(*z, radius).or_else(|| at.turns(*z, 0.7 * radius)).unwrap_or(0)));
        }
        // Points that lie close to each other are also counted together: a root repeated k times with one
        // vector comes from the eigenvalue step as k points on a circle about it, of the size of the k-th
        // root of the rounding error, and a root known to few digits as several points around it; none of
        // their own circles need hold it. From the closest groups to those within a few percent, what the
        // common circle holds beyond the counts already made inside is at the centre of the group. The
        // circle lies between the farthest point of the group and the nearest point outside.
        let mut group: Vec<usize> = (0..distinct.len()).collect();
        let mut counted: Vec<Vec<usize>> = (0..distinct.len()).map(|i| vec![i]).collect();
        for near in [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 3e-2] {
            for i in 0..distinct.len() {
                for j in 0..i {
                    if (distinct[i] - distinct[j]).norm() <= near * distinct[i].norm() && group[i] != group[j] {
                        let (from, to) = (group[i], group[j]);
                        group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
                    }
                }
            }
            for id in 0..distinct.len() {
                let members: Vec<usize> = (0..distinct.len()).filter(|i| group[*i] == id).collect();
                if members.len() < 2 || counted.contains(&members) {
                    continue;
                }
                let centre = members.iter().map(|i| distinct[*i]).sum::<Complex64>() / members.len() as f64;
                let spread = members.iter().map(|i| (distinct[*i] - centre).norm()).fold(0.0, f64::max);
                let others = (0..distinct.len()).filter(|i| group[*i] != id).map(|i| (distinct[i] - centre).norm()).fold(centre.norm(), f64::min);
                if spread > 0.25 * others {
                    continue;
                }
                let radius = (spread * others).sqrt();
                let within: Vec<usize> = (0..counted.len()).filter(|k| counted[*k].iter().all(|i| members.contains(i))).collect();
                if let Some(all) = at.turns(centre, radius).or_else(|| at.turns(centre, 1.2 * radius)) {
                    let mut rest = all - within.iter().map(|k| orders[*k].1).sum::<i64>();
                    // points that agree to six digits, with a pole on one and a zero on the other that the
                    // common circle does not confirm: their own circles were below the rounding error
                    if near <= 1e-6 && within.iter().any(|k| orders[*k].1 * rest < 0) {
                        within.iter().for_each(|k| orders[*k].1 = 0);
                        rest = all;
                    }
                    orders.push((tidy(centre), rest));
                    counted.push(members);
                }
            }
        }
        // The zeros at the origin, the same way: the turns around a circle inside the smallest pole,
        // less the zeros inside it that were counted on their own. A zero so close to the origin that
        // the transfer function around it is below the rounding of the solver could not be counted
        // there: it is one of those at the origin. (The matrix at zero frequency is that of the
        // operating point, not singular: no pole there.)
        let smallest = |sign: i64| orders.iter().filter(|(_, k)| k * sign > 0).map(|(z, _)| z.norm()).fold(f64::INFINITY, f64::min);
        let inside = [smallest(-1), smallest(1), 1e-2 * scale / 0.3].into_iter().find(|r| r.is_finite()).unwrap_or(1.0) * 0.3;
        let (inside, around) = [inside, 0.5 * inside].into_iter().find_map(|r| at.turns(zero, r).map(|k| (r, k))).ok_or_else(|| anyhow!("pz: the zeros at zero frequency could not be counted (the transfer function could not be followed around a circle of {inside:.3e} rad/s)"))?;
        let at_origin = around - orders.iter().filter(|(z, _)| z.norm() < inside).map(|(_, k)| *k).sum::<i64>();
        if at_origin < 0 {
            bail!("pz: the transfer function has more poles than zeros within {inside:.3e} rad/s of zero frequency, and no pole was found there");
        }
        let mut at_origin = at_origin as usize;
        // What stands before `s^m` there, from the expansion at zero frequency: `H(s) = sum of (c^T r_k)
        // s^k`, `G r_0 = b`, `G r_k = -C r_(k-1)`. The terms are kept at the size of one, with what
        // was taken out in `leading`. A term below its own rounding error, `eps |u|^T (|G| |r_k| +
        // |rhs|)` with `G^T u = c` (the componentwise backward error, Oettli and Prager 1964, which the
        // solve has after iterative refinement, Skeel 1980), is zero: the smallest zero found is then
        // where rounding has put one of the origin.
        if !at.factor(zero) {
            bail!("pz: the circuit has no solution at zero frequency, as with a pole there");
        }
        let mut u: Vec<Complex64> = cv.iter().map(|v| Complex64::new(*v, 0.0)).collect();
        at.solver.solve_transposed(&mut u);
        let (mut r, mut size, mut k) = (at.b.to_vec(), 1.0, 0);
        let leading = loop {
            let rhs = r.clone();
            r = vec![0.0; n];
            for _ in 0..3 {
                let mut x: Vec<Complex64> = rhs.iter().map(|v| Complex64::new(*v, 0.0)).collect();
                entries.iter().zip(&g).for_each(|((row, col), v)| x[*row as usize] -= v * r[*col as usize]);
                at.solver.solve(&mut x);
                r.iter_mut().zip(&x).for_each(|(r, x)| *r += x.re);
            }
            let term = cv.iter().zip(&r).map(|(a, q)| a * q).sum::<f64>();
            if k >= at_origin {
                let rounding = f64::EPSILON * (entries.iter().zip(&g).map(|((row, col), v)| u[*row as usize].norm() * (v * r[*col as usize]).abs()).sum::<f64>() + u.iter().zip(&rhs).map(|(u, q)| u.norm() * q.abs()).sum::<f64>());
                let nearest = orders.iter_mut().filter(|(z, count)| *count > 0 && z.norm() < inside).min_by(|a, b| a.0.norm().total_cmp(&b.0.norm()));
                match nearest {
                    Some((_, count)) if term.abs() <= rounding => {
                        *count -= 1;
                        at_origin += 1;
                    }
                    _ => break size * term,
                }
            }
            r = at.dynamic(&r.iter().map(|v| Complex64::new(-*v, 0.0)).collect::<Vec<_>>()).iter().map(|v| v.re).collect();
            let largest = r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            if largest > 0.0 && largest.is_finite() {
                r.iter_mut().for_each(|v| *v /= largest);
                size *= largest;
            }
            k += 1;
        };
        let list = |sign: i64| -> Vec<Complex64> {
            let mut out: Vec<Complex64> = orders.iter().filter(|(_, k)| k * sign > 0).flat_map(|(z, k)| std::iter::repeat_n(*z, k.unsigned_abs() as usize)).collect();
            out.sort_by(|x, y| x.norm().total_cmp(&y.norm()).then(x.im.total_cmp(&y.im)));
            out
        };
        let poles = list(-1);
        let mut zeros = list(1);
        zeros.splice(0..0, std::iter::repeat_n(zero, at_origin));

        // The result is checked against the circuit: the product over the poles and zeros and the
        // response of the circuit itself, at points of the complex plane between the roots (off the
        // imaginary axis, where the roots of a filter are).
        let mut sizes: Vec<f64> = poles.iter().chain(&zeros).map(|z| z.norm()).filter(|z| *z > 0.0).collect();
        sizes.sort_by(f64::total_cmp);
        sizes.dedup_by(|x, y| *x <= 1.001 * *y);
        if let (Some(lowest), Some(highest)) = (sizes.first().copied(), sizes.last().copied()) {
            let mut radii = vec![0.3 * lowest, 3.0 * highest];
            radii.extend(sizes.windows(2).step_by(sizes.len().div_ceil(10)).map(|w| (w[0] * w[1]).sqrt()));
            for radius in radii {
                let s = Complex64::from_polar(radius, std::f64::consts::FRAC_PI_3);
                let Some(h) = at.transfer(s) else { continue };
                let mut product = Complex64::new(leading, 0.0) * s.powu(at_origin as u32);
                for z in zeros.iter().filter(|z| z.norm() > 0.0) {
                    product *= 1.0 - s / z;
                }
                for pole in &poles {
                    product /= 1.0 - s / pole;
                }
                let off = (product - h).norm();
                if off.is_nan() || off > 1e-4 * h.norm() {
                    bail!("pz: the {} poles and {} zeros found do not give the response of the circuit (at s = {s:.3e} rad/s the product over them is {product:.6e}, the circuit gives {h:.6e}): roots too close to each other, or too sensitive to rounding, for this analysis", poles.len(), zeros.len());
                }
            }
        }
        Ok(PzResult { poles, zeros, gain: if at_origin == 0 { leading } else { 0.0 }, leading })
    }

    /// DC small-signal transfer function from a source to an output, with
    /// the input and output resistances.
    pub fn tf(&mut self, out: usize, reference: usize, input: &str) -> Result<TfResult> {
        let output: Vec<(usize, f64)> = [(out, 1.0), (reference, -1.0)].into_iter().filter(|(n, _)| *n > 0).map(|(n, sign)| (n - 1, sign)).collect();
        let (gain, input_resistance, output_resistance) = self.dc_transfer(&output, input)?;
        Ok(TfResult { gain, input_resistance, output_resistance })
    }

    /// The same with the current through an element for the output (`.tf
    /// i(name) source`): a voltage source or another element whose current
    /// is an unknown of the circuit (an inductor, a controlled voltage
    /// source). The output resistance is the one in series with that
    /// element, seen from it.
    pub fn tf_current(&mut self, branch: &str, input: &str) -> Result<TfResult> {
        let row = self.unknown(&format!("i({branch})")).ok_or_else(|| match self.ckt.find_device(branch) {
            Some(_) => anyhow!("tf: the current through {branch} is not an unknown of the circuit; the output i(name) is the current of a voltage source (one of 0 V in series measures a current), an inductor or a controlled voltage source"),
            None => anyhow!("tf: no element named {branch:?} for the output i({branch})"),
        })?;
        let (gain, input_resistance, conductance) = self.dc_transfer(&[(row, 1.0)], input)?;
        // the current counts from the first node through the element to the second: a voltage in series drives it backwards
        let output_resistance = if conductance != 0.0 { -1.0 / conductance } else { f64::INFINITY };
        Ok(TfResult { gain, input_resistance, output_resistance })
    }

    /// At the operating point: what a unit of the source `input` gives in
    /// the combination `output` of the unknowns, the resistance the source
    /// sees, and what a unit in the equations of `output` gives there with
    /// the source at zero.
    fn dc_transfer(&mut self, output: &[(usize, f64)], input: &str) -> Result<(f64, f64, f64)> {
        let op = self.op()?;
        let di = self.ckt.find_device(input).ok_or_else(|| anyhow!("tf: no source named {input:?}"))?;
        let mut solver = self.complex_solver();
        let _ = self.load_ac(&op.x, 0.0, &mut solver);
        solver.factor()?;
        let zero = Complex64::new(0.0, 0.0);
        let read = |x: &[Complex64]| output.iter().map(|(i, sign)| sign * x[*i].re).sum::<f64>();
        let mut rhs = vec![zero; self.n];
        let (gain, rin) = match &self.ckt.devices[di].kind {
            Kind::Vsource { .. } => {
                let br = self.unknown(&format!("i({})", self.ckt.devices[di].name)).unwrap();
                rhs[br] += 1.0;
                solver.solve(&mut rhs);
                (read(&rhs), if rhs[br].re != 0.0 { -1.0 / rhs[br].re } else { f64::INFINITY })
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
                (read(&rhs), vin)
            }
            _ => bail!("tf: {input} is not an independent source"),
        };
        // the output resistance: a unit current into the output (a unit voltage in the branch) with the source at zero
        let mut rhs = vec![zero; self.n];
        for (i, sign) in output {
            rhs[*i] += *sign;
        }
        solver.solve(&mut rhs);
        Ok((gain, rin, read(&rhs)))
    }

    /// The sensitivities of an output to the parameters of the elements: of
    /// its value at the operating point, or with a sweep `ac` of its
    /// small-signal response at every frequency. `output` is a sum of
    /// unknowns by name, each with its factor.
    ///
    /// The circuit is `F(x, p) = 0` at DC and `A(x, p) X = b(p)` at a
    /// frequency. One solution of the transposed equations gives the
    /// derivatives with respect to all parameters: `dy/dp = -u^T dF/dp` with
    /// `J^T u = c`, and `dY/dp = z^T (db/dp - dA/dp X)` with `A^T z = c`. The
    /// small-signal response also changes because the operating point moves
    /// with the parameter; that part is `-w^T dF/dp`, where `w` solves `J^T w
    /// = d/dx [z^T (b - A X)]`. What a parameter changes in the equations is
    /// the central difference of the element alone, a relative step of 1e-5
    /// to each side; the solution of the circuit is never differenced.
    ///
    /// The parameters are those of ngspice's `.sens`: the ones that are not
    /// zero, of every element except formula sources, S-parameter blocks and
    /// cryogenic cards. A model parameter is that of the one device.
    pub fn sens(&mut self, output: &[(String, f64)], ac: Option<(SweepKind, usize, f64, f64)>) -> Result<SensResult> {
        let c: Vec<(usize, f64)> = output.iter().map(|(name, k)| self.unknown(name).map(|i| (i, *k)).ok_or_else(|| anyhow!("sens: {name} is not an unknown of the circuit; the output is a node voltage, or the current of a voltage source, an inductor or a controlled voltage source"))).collect::<Result<_>>()?;
        let op = self.op()?;
        let ld = Load::dc(self.ckt.options.gmin);
        self.load_at_bias(&op.x, &ld)?;
        self.solver.factor()?;
        let zero = Complex64::new(0.0, 0.0);
        let mut r = SensResult { freqs: vec![], output: vec![], parameters: vec![] };
        // `at_bias`: the factors on dF/dp, one vector per value of the output; `response`: frequency, X and z
        let (mut at_bias, mut response) = (vec![], vec![]);
        match ac {
            None => {
                let mut u = vec![0.0; self.n];
                c.iter().for_each(|(i, k)| u[*i] += k);
                self.solver.solve_transposed(&mut u);
                at_bias.push(u.iter().map(|v| Complex64::new(-v, 0.0)).collect::<Vec<_>>());
                r.output.push(Complex64::new(c.iter().map(|(i, k)| k * op.x[*i]).sum(), 0.0));
            }
            Some((kind, points, fstart, fstop)) => {
                r.freqs = sweep_points(kind, points, fstart, fstop)?;
                let mut solver = self.complex_solver();
                for f in &r.freqs {
                    let omega = 2.0 * std::f64::consts::PI * f;
                    let mut x = self.load_ac(&op.x, omega, &mut solver);
                    solver.factor()?;
                    solver.solve(&mut x);
                    let mut z = vec![zero; self.n];
                    c.iter().for_each(|(i, k)| z[*i] += k);
                    solver.solve_transposed(&mut z);
                    r.output.push(c.iter().map(|(i, k)| x[*i] * *k).sum());
                    response.push((omega, x, z));
                }
                at_bias = self.response_to_bias(&op.x, &ld, &response)?.into_iter().map(|w| {
                    let part = |of: fn(&Complex64) -> f64| {
                        let mut v: Vec<f64> = w.iter().map(of).collect();
                        self.solver.solve_transposed(&mut v);
                        v
                    };
                    part(|v| v.re).into_iter().zip(part(|v| v.im)).map(|(re, im)| -Complex64::new(re, im)).collect()
                }).collect();
            }
        }
        let rows: std::collections::HashMap<&str, usize> = self.names.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect();
        // (each element is evaluated in a circuit of its own: a switch there starts in the state it has here)
        let ckt = self.circuit_as_it_stands();
        let ckt = &ckt;
        r.parameters = (0..ckt.devices.len()).into_par_iter().map(|di| -> Result<Vec<_>> {
            let (alone, me) = element_alone(ckt, di);
            let count = parameters(&mut alone.devices[me].clone(), ac.is_some()).len();
            let mut found = vec![];
            for k in 0..count {
                // the output, to first order, with parameter `k` at another value: the element's part of the
                // residuals against the solutions of the transposed equations
                let value = |factor: f64| -> Result<Vec<Complex64>> {
                    let mut changed = alone.clone();
                    *parameters(&mut changed.devices[me], ac.is_some())[k].1 *= factor;
                    let mut e = Engine::new(changed)?;
                    let at: Vec<Option<usize>> = e.names.iter().map(|n| rows.get(n.as_str()).copied()).collect();
                    let x: Vec<f64> = at.iter().map(|i| i.map_or(0.0, |i| op.x[i])).collect();
                    e.load_at_bias(&x, &ld)?;
                    let mut residual: Vec<f64> = e.rhs.iter().map(|b| -b).collect();
                    for (&(row, col), a) in e.solver.pattern.entries.iter().zip(&e.solver.values) {
                        residual[row as usize] += a * x[col as usize];
                    }
                    let mut out: Vec<Complex64> = at_bias.iter().map(|u| at.iter().zip(&residual).filter_map(|(i, f)| i.map(|i| u[i] * *f)).sum()).collect();
                    let mut solver = e.complex_solver();
                    for ((omega, xf, z), o) in response.iter().zip(&mut out) {
                        let b = e.load_ac(&x, *omega, &mut solver);
                        *o += at.iter().zip(&b).filter_map(|(i, b)| i.map(|i| z[i] * *b)).sum::<Complex64>();
                        for (&(row, col), a) in solver.pattern.entries.iter().zip(&solver.values) {
                            if let (Some(row), Some(col)) = (at[row as usize], at[col as usize]) {
                                *o -= z[row] * *a * xf[col];
                            }
                        }
                    }
                    Ok(out)
                };
                let mut element = alone.devices[me].clone();
                let (name, p) = parameters(&mut element, ac.is_some()).into_iter().map(|(n, p)| (n, *p)).nth(k).expect("one of them");
                let h = 1e-5;
                let combine = |terms: &[(f64, &Vec<Complex64>)]| (0..terms[0].1.len()).map(|j| terms.iter().map(|(w, v)| v[j] * *w).sum::<Complex64>() / (h * p)).collect::<Vec<_>>();
                let d = match (value(1.0 + h), value(1.0 - h)) {
                    (Ok(a), Ok(b)) => combine(&[(0.5, &a), (-0.5, &b)]),
                    // the parameter stands at an end of the range its model allows: a difference to the other side
                    (Ok(a), Err(_)) => combine(&[(-1.5, &value(1.0)?), (2.0, &a), (-0.5, &value(1.0 + 2.0 * h)?)]),
                    (Err(_), Ok(b)) => combine(&[(1.5, &value(1.0)?), (-2.0, &b), (0.5, &value(1.0 - 2.0 * h)?)]),
                    (Err(e), Err(_)) => return Err(e.context(format!("sens: {}{name}", ckt.devices[di].name))),
                };
                found.push((format!("{}{name}", ckt.devices[di].name), p, d));
            }
            Ok(found)
        }).collect::<Result<Vec<_>>>()?.into_iter().flatten().collect();
        Ok(r)
    }

    /// For each frequency of `response` (`omega`, the solution `X`, the
    /// solution `z` of the transposed equations): the derivative of `z^T (b -
    /// A(x) X)` with respect to every unknown of the operating point `x`.
    fn response_to_bias(&mut self, x: &[f64], ld: &Load, response: &[(f64, Vec<Complex64>, Vec<Complex64>)]) -> Result<Vec<Vec<Complex64>>> {
        let mut w = vec![vec![Complex64::new(0.0, 0.0); self.n]; response.len()];
        if self.linear {
            return Ok(w);
        }
        let mut solver = self.complex_solver();
        for i in 0..self.n {
            // a small part of the thermal voltage, or of a current
            let h = 1e-5 * if self.is_voltage[i] { x[i].abs().max(1.0) } else { x[i].abs() + 1e-3 };
            for side in [1.0, -1.0] {
                let mut moved = x.to_vec();
                moved[i] += side * h;
                self.load_at_bias(&moved, ld)?;
                for ((omega, xf, z), w) in response.iter().zip(&mut w) {
                    let _ = self.load_ac(&moved, *omega, &mut solver);
                    let product: Complex64 = solver.pattern.entries.iter().zip(&solver.values).map(|(&(row, col), a)| z[row as usize] * *a * xf[col as usize]).sum();
                    w[i] -= product * (0.5 * side / h);
                }
            }
        }
        // the matrix of the operating point again, for the solutions that follow
        self.load_at_bias(x, ld)?;
        self.solver.factor()?;
        Ok(w)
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
                Analysis::TfCurrent { branch, input } => Outcome::Tf(self.tf_current(&branch, &input)?),
                Analysis::Sens { output, ac } => Outcome::Sens(self.sens(&output, ac)?),
                Analysis::Sp { kind, points, fstart, fstop, noise } => Outcome::Sp(self.sp_of(noise, kind, points, fstart, fstop)?),
                Analysis::Pz { out: o, reference, input } => Outcome::Pz(self.pz(o, reference, &input)?),
            });
        }
        Ok(out)
    }
}

/// The cross density of two outputs from the noise that a block adds to its
/// equations `rows` with the correlation `w`; `a` and `b` lead from every
/// equation to the outputs.
fn block_density(rows: &[usize; 2], w: &[Complex64; 4], a: &[Complex64], b: &[Complex64]) -> Complex64 {
    (0..4).map(|k| a[rows[k / 2]] * w[k] * b[rows[k % 2]].conj()).sum()
}

/// The parameters of an element that are not zero, each with what its name
/// adds to that of the element, as in ngspice's `.sens`: nothing for the
/// value of an element that has one, `_w` for a parameter of the device line,
/// `:is` for one of its model. With `ac` also the amplitude and the phase of
/// a source.
fn parameters(element: &mut Device, ac: bool) -> Vec<(String, &mut f64)> {
    macro_rules! named {
        ($sign:literal, $of:expr, $($field:ident)*) => { vec![$((concat!($sign, stringify!($field)).to_string(), &mut $of.$field)),*] };
    }
    let mut all: Vec<(String, &mut f64)> = match &mut element.kind {
        Kind::Resistor { r, tc1, tc2, .. } => vec![(String::new(), r), ("_tc1".into(), tc1), ("_tc2".into(), tc2)],
        Kind::Capacitor { c, tc1, tc2, .. } => vec![(String::new(), c), ("_tc1".into(), tc1), ("_tc2".into(), tc2)],
        Kind::Inductor { l, .. } => vec![(String::new(), l)],
        Kind::Mutual { k, .. } => vec![(String::new(), k)],
        Kind::Vsource { src, .. } | Kind::Isource { src, .. } => {
            let mut v = vec![(String::new(), &mut src.dc)];
            if ac {
                v.extend([("_acmag".to_string(), &mut src.ac_mag), ("_acphase".to_string(), &mut src.ac_phase)]);
            }
            v
        }
        Kind::Vcvs { gain, .. } | Kind::Cccs { gain, .. } => vec![(String::new(), gain)],
        Kind::Vccs { gm, .. } => vec![(String::new(), gm)],
        Kind::Ccvs { r, .. } => vec![(String::new(), r)],
        Kind::Tline { z0, td, .. } => vec![("_z0".into(), z0), ("_td".into(), td)],
        Kind::Switch { model, .. } => named!(":", model, ron roff vt vh),
        Kind::CSwitch { model, .. } => {
            let mut v = named!(":", model, ron roff);
            v.extend([(":it".to_string(), &mut model.vt), (":ih".to_string(), &mut model.vh)]);
            v
        }
        Kind::Diode { model, area, .. } => {
            let mut v = vec![("_area".to_string(), area), ("_pj".to_string(), &mut model.pj)];
            let law = model.tlev == 2.0;
            v.extend(named!(":", model, is rs n tt cjo vj m eg xti kf af fc bv ibv tnom jsw ns cjsw php mjsw fcs isr nr ik ikr nbv tcv trs1 trs2 ttt1 ttt2 tm1 tm2 cta ctp tpb tphp));
            if law {
                v.extend(named!(":", model, gap1 gap2));
            }
            v
        }
        Kind::Bjt { model, area, .. } => {
            let mut v = vec![("_area".to_string(), area)];
            v.extend(named!(":", model, is bf nf vaf ikf ise ne br nr var ikr isc nc rb re rc cje vje mje tf xtf vtf itf cjc vjc mjc xcjc tr cjs vjs mjs xtb eg xti fc kf af tnom));
            v
        }
        Kind::Mosfet { model, w, l, ad, as_, pd, ps, m, .. } => {
            let mut v = vec![("_w".to_string(), w), ("_l".to_string(), l), ("_ad".to_string(), ad), ("_as".to_string(), as_), ("_pd".to_string(), pd), ("_ps".to_string(), ps), ("_m".to_string(), m)];
            // (those that the device derives from the process are not parameters of its card)
            let derived: Vec<&str> = [":vto", ":kp", ":gamma", ":phi"].into_iter().zip(model.given).filter(|(_, given)| !given).map(|(name, _)| name).collect();
            v.extend(named!(":", model, vto kp gamma phi lambda rd rs cbd cbs is pb cgso cgdo cgbo cj mj cjsw mjsw js tox ld fc kf af tnom nsub nss));
            if model.level > 1.0 || !model.given[1] {
                v.extend(named!(":", model, u0));
            }
            v.extend(named!(":", model.short, xj delta nfs vmax neff ucrit uexp theta eta kappa wd xw xl delvto));
            v.retain(|(name, _)| !derived.contains(&name.as_str()));
            v
        }
        Kind::Fet { model, area, .. } => {
            let mut v = vec![("_area".to_string(), area)];
            v.extend(named!(":", model, vto beta lambda b alpha rd rs cgs cgd pb is n fc kf af tcv bex eg));
            for (name, p) in [(":tnom", &mut model.tnom), (":vtotc", &mut model.vtotc), (":betatce", &mut model.betatce), (":xti", &mut model.xti)] {
                v.extend(p.as_mut().map(|p| (name.to_string(), p)));
            }
            v
        }
        Kind::Osdi(dev) => {
            let known = dev.module.params();
            let mut v = vec![];
            for (sign, given) in [("_", &mut dev.inst_params), (":", &mut dev.model_params)] {
                for (id, value) in given {
                    if let (crate::osdi::Value::Real(x), Some(p)) = (value, known.iter().find(|p| p.id == *id && p.ty == crate::osdi::Type::Real)) {
                        v.push((format!("{sign}{}", p.names[0].to_ascii_lowercase()), x));
                    }
                }
            }
            v
        }
        Kind::CryoEkv { .. } | Kind::Behav { .. } | Kind::Nport { .. } => vec![],
    };
    // what the line of a resistor, capacitor or inductor says beyond its value
    if let Some(own) = &mut element.passive {
        all.extend([("_tc1".to_string(), &mut own.tc1), ("_tc2".to_string(), &mut own.tc2), ("_dtemp".to_string(), &mut own.dtemp)]);
        for (name, p) in [("_tce", &mut own.tce), ("_temp", &mut own.temp), (":tnom", &mut own.tnom), ("_ac", &mut own.ac)] {
            all.extend(p.as_mut().map(|p| (name.to_string(), p)));
        }
    }
    // (a parameter that was not given may be written as not a number)
    all.retain(|(_, p)| **p != 0.0 && p.is_finite());
    all
}

/// One element in a circuit of its own, with what its equations refer to:
/// its nodes, the current that controls it, the inductors it is coupled to.
/// Nodes and elements keep their names, by which the unknowns of the two
/// circuits are matched. Also the position of the element.
fn element_alone(ckt: &Circuit, di: usize) -> (Circuit, usize) {
    let mut c = Circuit::new("");
    c.options = ckt.options.clone();
    // (a circuit has at least one node)
    c.node("#");
    let mut with = vec![di];
    match &ckt.devices[di].kind {
        Kind::Mutual { l1, l2, .. } => with.extend([*l1, *l2]),
        Kind::Inductor { .. } => {
            for (m, d) in ckt.devices.iter().enumerate() {
                if let Kind::Mutual { l1, l2, .. } = &d.kind && (*l1 == di || *l2 == di) {
                    with.extend([m, *l1, *l2]);
                }
            }
        }
        _ => {}
    }
    with.sort_unstable();
    with.dedup();
    let place = |i: usize| with.iter().position(|w| *w == i).expect("one of the group");
    for i in &with {
        let mut kind = ckt.devices[*i].kind.clone();
        let mut node = |n: &mut Node| *n = c.node(&ckt.nodes[*n]);
        match &mut kind {
            Kind::Resistor { a, b, .. } | Kind::Capacitor { a, b, .. } | Kind::Inductor { a, b, .. } => [a, b].into_iter().for_each(&mut node),
            Kind::Mutual { l1, l2, .. } => (*l1, *l2) = (place(*l1), place(*l2)),
            Kind::Vsource { p, n, .. } | Kind::Isource { p, n, .. } => [p, n].into_iter().for_each(&mut node),
            Kind::Vcvs { p, n, cp, cn, .. } | Kind::Vccs { p, n, cp, cn, .. } | Kind::Switch { p, n, cp, cn, .. } => [p, n, cp, cn].into_iter().for_each(&mut node),
            Kind::Cccs { p, n, ctrl, .. } | Kind::Ccvs { p, n, ctrl, .. } | Kind::CSwitch { p, n, ctrl, .. } => {
                [p, n].into_iter().for_each(&mut node);
                *ctrl = 1;
            }
            Kind::Diode { a, k, optical, .. } => [a, k].into_iter().chain(optical).for_each(&mut node),
            Kind::Bjt { c, b, e, s, .. } => [c, b, e, s].into_iter().for_each(&mut node),
            Kind::Fet { d, g, s, .. } => [d, g, s].into_iter().for_each(&mut node),
            Kind::Mosfet { d, g, s, b, .. } => [d, g, s, b].into_iter().for_each(&mut node),
            Kind::Tline { p1, n1, p2, n2, .. } => [p1, n1, p2, n2].into_iter().for_each(&mut node),
            Kind::Osdi(dev) => dev.nodes.iter_mut().for_each(&mut node),
            // without parameters
            Kind::CryoEkv { .. } | Kind::Behav { .. } | Kind::Nport { .. } => kind = Kind::Resistor { a: 0, b: 0, r: 1.0, tc1: 0.0, tc2: 0.0 },
        }
        let bare = matches!(ckt.devices[*i].kind, Kind::Behav { .. });
        let at = c.add(&ckt.devices[*i].name, kind);
        // (a formula stands here as a plain resistor, which has no parameters)
        c.devices[at].passive = ckt.devices[*i].passive.clone().filter(|_| !bare);
    }
    if let Kind::Cccs { ctrl, .. } | Kind::Ccvs { ctrl, .. } | Kind::CSwitch { ctrl, .. } = &ckt.devices[di].kind {
        // the element whose current controls this one: a voltage source of its name carries the same unknown
        let d = &ckt.devices[*ctrl];
        let name = if matches!(d.kind, Kind::Tline { .. }) { format!("{}#1", d.name) } else { d.name.clone() };
        c.add(&name, Kind::Vsource { p: 0, n: 0, src: Default::default() });
    }
    (c, place(di))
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
    Sens(SensResult),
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
    fn transfer_function_to_a_current() {
        // R1 = 1k from the source to b, R2 = 3k to ground, R3 = 2k into the 0 V source that measures the current
        let net = "sense\nV1 a 0 5\nR1 a b 1k\nR2 b 0 3k\nR3 b c 2k\nVout c 0 0\nI1 0 c 0\nL1 a l 1u\nRl l 0 1k\n";
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-9 * y.abs();
        let mut e = engine(net);
        // gain: 1 / (R1 + R2 || R3) * R2 / (R2 + R3); at the output, in series with the source: R3 + R1 || R2
        let parallel = |a: f64, b: f64| a * b / (a + b);
        let r = e.tf_current("vout", "v1").unwrap();
        assert!(near(r.gain, 0.6 / (1e3 + parallel(3e3, 2e3))) && near(r.input_resistance, parallel(1e3, 1e3 + parallel(3e3, 2e3))), "{r:?}");
        assert!(near(r.output_resistance, 2e3 + parallel(1e3, 3e3)), "{r:?}");
        // the source itself for the output: its current is -1/R of its voltage, and both resistances are the one it sees
        let r = e.tf_current("vout", "vout").unwrap();
        assert!(near(r.gain, -1.0 / 2750.0) && near(r.input_resistance, 2750.0) && near(r.output_resistance, 2750.0), "{r:?}");
        // a current gain; an inductor also has its current among the unknowns
        assert!(near(e.tf_current("vout", "i1").unwrap().gain, 1.0) && near(e.tf_current("l1", "v1").unwrap().gain, 1e-3));
        assert!(e.tf_current("r1", "v1").unwrap_err().to_string().contains("the current through r1 is not an unknown of the circuit"));
        // from the netlist, on a bipolar stage. ngspice 45.2 (`tf i(vs) vb` in a .control block, reltol 1e-9, abstol 1e-15):
        // transfer_function = 3.445365e-04, vb#input_impedance = 3.152424e+05. (Its k/q is that of CODATA 2014, 3.4e-7 below
        // this one, which at 0.65 V / (kT/q) = 25 is 9e-6 of a junction current.)
        let stage = "stage\n.model qn npn is=1e-16 bf=100 vaf=50\nVB vb 0 0.65\nQ1 col vb 0 qn\nVC vcc 0 5\nRC vcc x 1k\nVS x col 0\n.options reltol=1e-9 abstol=1e-15\n.tf I(VS) VB\n";
        let Outcome::Tf(r) = engine(stage).run_all().unwrap().remove(0) else { panic!() };
        assert!((r.gain - 3.445365e-4).abs() < 2e-5 * 3.445e-4 && (r.input_resistance - 3.152424e5).abs() < 2e-5 * 3.15e5, "{r:?}");
        for (line, what) in [(".tf i(vx) vb", "element \"vx\" does not exist"), (".tf i(vs)", "the input source is missing"), (".tf col vb", ".tf takes v(out[,ref]) or i(element), and a source")] {
            let text = stage.replace(".tf I(VS) VB", line);
            assert!(format!("{:#}", parse(&text).err().unwrap()).contains(what), "{line}");
        }
    }

    /// The derivative of the output with respect to one parameter (the last value of a sweep).
    fn sens_of(r: &SensResult, name: &str) -> Complex64 {
        *r.parameters.iter().find(|p| p.0 == name).unwrap_or_else(|| panic!("no {name} in {:?}", r.parameters.iter().map(|p| &p.0).collect::<Vec<_>>())).2.last().unwrap()
    }

    fn sens_run(netlist: &str) -> Vec<SensResult> {
        engine(netlist).run_all().unwrap().into_iter().map(|o| if let Outcome::Sens(r) = o { r } else { panic!("{o:?}") }).collect()
    }

    #[test]
    fn sensitivities_of_a_divider() {
        let net = "divider\nV1 in 0 5\nR1 in out 1k\nR2 out 0 2k\nRL out 0 10k\nC1 out 0 1n\nV0 z 0 0\nR0 z 0 1\n";
        let r = &sens_run(&format!("{net}.sens v(out)\n"))[0];
        // v = 5 g1 / g with g = 1/1k + 1/2k + 1/10k
        let g = 1.6e-3;
        let v = 5e-3 / g;
        assert!((r.output[0].re - v).abs() < 1e-9 && r.freqs.is_empty());
        for (name, exact) in [("r1", -(5.0 - v) / (g * 1e6)), ("r2", v / (g * 4e6)), ("rl", v / (g * 1e8)), ("v1", 1e-3 / g), ("c1", 0.0)] {
            assert!((sens_of(r, name).re - exact).abs() <= 1e-9 * exact.abs(), "{name}: {} {exact}", sens_of(r, name));
        }
        // ngspice 45.2, `sens v(out)` on the same circuit
        for (name, theirs) in [("r1", -1.17187e-3), ("r2", 4.882808e-4), ("rl", 1.953123e-5), ("v1", 0.625)] {
            assert!((sens_of(r, name).re / theirs - 1.0).abs() < 1e-5, "{name}");
        }
        // a parameter that is zero is left out, as there
        assert_eq!(r.parameters.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(), ["v1", "r1", "r2", "rl", "c1", "r0"]);
        // a voltage between two nodes, and a current: i(v1) = -(5 - v) / 1k
        let two = sens_run(&format!("{net}.sens v(in,out) dc\n.sens i(v1)\n"));
        let exact = (5.0 - v) / (g * 1e6);
        assert!((sens_of(&two[0], "r1").re - exact).abs() < 1e-9 * exact, "{}", sens_of(&two[0], "r1"));
        let exact = (5.0 - v) / 1e6 - (5.0 - v) / (g * 1e6) / 1e3;
        assert!((sens_of(&two[1], "r1").re - exact).abs() < 1e-9 * exact, "{}", sens_of(&two[1], "r1"));
        // what the line gets wrong is said
        for (line, says) in [(".sens v(no)", "does not exist"), (".sens i(no)", "does not exist"), (".sens i(r1)", "not an unknown"), (".sens", "takes v(out"), (".sens v(out) ac dec 10", "takes v(out"), (".sens v(out) r1", "takes v(out")] {
            let e = parse(&format!("{net}{line}\n")).and_then(Engine::new).and_then(|mut e| e.run_all()).err().unwrap_or_else(|| panic!("{line}"));
            assert!(format!("{e:#}").contains(says), "{line}: {e:#}");
        }
        // the form of Xyce is skipped with a warning, and the analyses beside it run
        let ckt = parse(&format!("{net}.op\n.sens objfunc={{v(out)}} param=r2:r\n")).unwrap();
        assert!(ckt.analyses.len() == 1 && ckt.warnings.iter().any(|w| w.contains("objfunc") && w.contains("skipped")), "{:?}", ckt.warnings);
    }

    #[test]
    fn sensitivities_of_a_diode_and_its_bias() {
        // R from V1 to a diode: i(v) = is (exp(v / nvt) - 1) + gmin v = (V1 - v) / R
        let (r0, is, nvt) = (1e3, 1e-14, 1.5 * K_OVER_Q * 300.15);
        let net = "diode\nV1 in 0 2 ac 1\nR1 in out 1k\nD1 out 0 dm\nC1 out 0 1n\n.model dm d is=1e-14 n=1.5\n.options reltol=1e-10 vntol=1e-14 abstol=1e-18\n.sens v(out)\n.sens v(out) ac lin 2 1 1meg\n";
        let res = sens_run(net);
        let v = res[0].output[0].re;
        let (e, gmin) = ((v / nvt).exp(), 1e-12);
        let (i, gd, dgd) = (is * (e - 1.0) + gmin * v, is * e / nvt + gmin, is * e / (nvt * nvt));
        assert!((i - (2.0 - v) / r0).abs() < 1e-9 * i, "{i} {v}");
        let g = 1.0 / r0 + gd;
        // the junction voltage of `n` is v / n: di/dn = -v is e / (n nvt)
        let (di_dis, di_dn) = (e - 1.0, -v * is * e / (1.5 * nvt));
        let moves = [("v1", 1.0 / (r0 * g)), ("r1", -i / (r0 * g)), ("d1:is", -di_dis / g), ("d1_area", -di_dis * is / g), ("d1:n", -di_dn / g)];
        for (name, exact) in moves {
            let found = sens_of(&res[0], name).re;
            assert!((found / exact - 1.0).abs() < 1e-6, "{name}: {found} {exact}");
        }
        // the response 1 / (1 + R (gd + j w C)) changes with the element and with the operating point it moves
        let w = 2.0 * std::f64::consts::PI * 1e6;
        let y = Complex64::new(gd, w * 1e-9);
        let h = 1.0 / (1.0 + r0 * y);
        assert!((res[1].output[1] - h).norm() < 1e-8 * h.norm(), "{} {h}", res[1].output[1]);
        let of_gd = -h * h * r0;
        // (gd at a fixed voltage: gd / is; for n the exponential and the factor 1 / nvt)
        let fixed = [("v1", 0.0), ("d1:is", (gd - gmin) / is), ("d1_area", gd - gmin), ("d1:n", -(gd - gmin) / 1.5 * (1.0 + v / nvt))];
        for (name, at_v) in fixed {
            let dv = moves.iter().find(|m| m.0 == name).unwrap().1;
            let exact = of_gd * (at_v + dgd * dv);
            let found = sens_of(&res[1], name);
            assert!((found - exact).norm() < 1e-6 * exact.norm(), "{name}: {found} {exact}");
        }
        let exact = -h * h * y + of_gd * dgd * moves[1].1;
        assert!((sens_of(&res[1], "r1") - exact).norm() < 1e-6 * exact.norm());
        let exact = -h * h * r0 * Complex64::new(0.0, w);
        assert!((sens_of(&res[1], "c1") - exact).norm() < 1e-9 * exact.norm());
        assert!((sens_of(&res[1], "v1_acmag") - h).norm() < 1e-8 * h.norm(), "{} {h}", sens_of(&res[1], "v1_acmag"));
    }

    #[test]
    fn sensitivities_of_an_amplifier_with_every_kind_of_element() {
        let net = "
VDD vdd 0 5
Vin in 0 1.1 ac 1 30
Rs in g 1k
M1 d g s 0 nm w=20u l=2u ad=40p as=40p pd=24u ps=24u
Rd vdd d 5k
Rss s 0 200
Cs s 0 1n
Cc d b 1n
Rb1 vdd b 100k
Rb2 b 0 20k
Q1 c b e 0 qn area=2
Rc vdd c 3k
Re e 0 1k
Ce e 0 2n
Vm c c1 0
L1 c1 x 1u
L2 y 0 2u
K1 L1 L2 0.8
Rx x 0 100k
Ry y 0 50
F1 0 out Vm 2
H1 h 0 Vm 100
Rh h out 1k
G1 out 0 y 0 1m
E1 e2 0 y 0 3
Re2 e2 out 2k
T1 out 0 tl 0 z0=75 td=20n
Rl tl 0 150
D1 out dd dm area=3
Vd dd 0 -1
.model nm nmos vto=0.7 kp=50u gamma=0.4 phi=0.65 lambda=0.02 tox=20n cgso=0.3n cgdo=0.3n cj=0.3m mj=0.5 cjsw=0.3n
.model qn npn is=1e-15 bf=120 vaf=60 ikf=20m ise=1e-14 ne=1.6 rb=100 re=1 rc=20 cje=1p cjc=0.6p tf=0.3n tr=10n
.model dm d is=1e-14 rs=3 n=1.1 cjo=2p tt=5n vj=0.7
.options reltol=1e-12 abstol=1e-18 vntol=1e-13 gmin=1e-15
.sens v(out,c)
.sens v(out,c) ac lin 1 3meg 3meg
";
        let r = sens_run(net);
        // ngspice 45.2: `op` and `ac lin 1 3meg 3meg` of the same netlist, v(out)-v(c) with 16 digits, the
        // parameter 0.2 and 0.4 % up and down, the difference quotient of fourth order (its Boltzmann constant
        // over the charge is 3.4e-7 below the exact one)
        let close = |found: Complex64, theirs: (f64, f64), name: &str| {
            let t = Complex64::new(theirs.0, theirs.1);
            assert!((found - t).norm() < 1e-5 * t.norm(), "{name}: {found} {t}");
        };
        for (name, theirs) in [("q1:is", 6.0437494e13), ("q1_area", 0.028114963), ("rb1", -1.5468172e-5), ("d1:is", -2.5753341e12), ("f1", 5.09393e-4), ("h1", 5.09393e-7), ("vdd", -0.59977012)] {
            close(sens_of(&r[0], name), (theirs, 0.0), name);
        }
        for (name, re, im) in [
            ("m1:vto", 20.154196, -4.379975),
            ("m1:cgdo", 12648313.0, 22070957.0),
            ("m1_l", 4051371.9, -882739.33),
            ("q1:is", -5.3890833e14, 4.5938657e14),
            ("q1_area", 2.2719135, 1.8409632),
            ("q1:cjc", 6.9671228e12, 4.4461049e12),
            ("rb1", 1.2497745e-4, -1.1215522e-4),
            ("l1", -22.97409, -8.9588642),
            ("k1", 4.2539266e-6, 3.880841e-5),
            ("t1_z0", 1.1080889e-6, 1.7733376e-6),
            ("t1_td", -3760.7833, -3203.5256),
            ("d1:is", -1.3708889e10, 5.7369265e9),
            ("f1", 8.9301253e-4, -3.288904e-4),
            ("h1", 8.9301254e-7, -3.288904e-7),
            ("e1", 7.0194173e-6, 4.5057081e-6),
            ("g1", -0.014038834, -0.0090114162),
            ("vdd", -3.4852494, 2.5798263),
            ("vin_acphase", -0.034200002, -0.14578765),
            ("cs", -34122608.0, 1.0764244e8),
        ] {
            close(sens_of(&r[1], name), (re, im), name);
        }
    }

    /// The elements with other parameters than those of the amplifier: a resistor at its own temperature, an
    /// inductor with coefficients, a JFET, a MESFET, a MOSFET of level 3, one given by its process, a switch
    /// between its thresholds that a current holds on, a formula. Every parameter against the central
    /// difference of the operating point and of the response of the whole circuit with that value on its line.
    #[test]
    fn sensitivities_of_elements_with_laws_and_states_of_their_own() {
        let net = |change: Option<(&str, f64)>| {
            let mut text = String::from(
                "laws\n.param rt=1k dt=20 ta=60 te=0.3 ra=700 lc=2m vj=-1.8 bj=1.1m tj=2m az=1.5 bz=0.9m az2=2 v3=0.6 th=0.09 et=0.04 ns=3e16 so=40n rw=300 iw=1m
Vdd vdd 0 6
Vin in 0 0.9 ac 1
R1 in a {rt} dtemp={dt} tc1=2m tc2=4u
R2 a 0 5k tce={te} temp={ta} ac={ra}
R3 a 0 r='9k*(1+v(a)*v(a))'
L1 a b 3u tc1={lc} dtemp=30
J1 vdd b sj jm
.model jm njf vto={vj} beta={bj} lambda=0.01 rs=15 cgs=2p cgd=1p vtotc={-tj} betatce=-0.4
Rj sj 0 900
Z1 dz sj c zm {az}
.model zm nmf vto=-1.2 beta={bz} alpha={az2} b=0.3 cgs=1p cgd=0.4p
Rz vdd dz 800
M1 dz c e 0 m3 w=12u l=1.2u
.model m3 nmos level=3 vto={v3} tox=20n nsub=4e16 uo=500 theta={th} vmax=1.5e5 eta={et} kappa=0.3 nfs=2e11 xj=0.2u cgso=0.2n
M2 dz c 0 0 mp w=6u l=2u
.model mp nmos tox={so} nsub={ns} uo=600 lambda=0.03
Rc c 0 4k
Ih 0 w 1.2m
Vw w 0 0
W1 e out Vw wm on
.model wm csw it={iw} ih=0.5m ron={rw} roff=1g
Ro out 0 2k
Co out 0 20p
.temp 40
.options reltol=1e-12 abstol=1e-18 vntol=1e-13 gmin=1e-15
");
            if let Some((name, value)) = change {
                text = text.replacen(".param", &format!(".param {name}={value:e}\n.param"), 1);
                // (no other parameter of the text has one of these names)
                let at = text.rfind(&format!(" {name}=")).expect("a parameter of the second line");
                let end = at + 1 + text[at + 1..].find([' ', '\n']).unwrap();
                text.replace_range(at..end, "");
            }
            text
        };
        let run = |change: Option<(&str, f64)>, lines: &str| engine(&format!("{}{lines}", net(change))).run_all().unwrap();
        let sens: Vec<SensResult> = run(None, ".sens v(out)\n.sens v(out) ac lin 1 30meg 30meg\n").into_iter().map(|o| if let Outcome::Sens(r) = o { r } else { panic!("{o:?}") }).collect();
        // (the current that controls the switch lies between its thresholds: it is on because it came on)
        let out = |change: Option<(&str, f64)>| -> [Complex64; 2] {
            let mut e = engine(&format!("{}.op\n.ac lin 1 30meg 30meg\n", net(change)));
            let at = e.unknown("v(out)").unwrap();
            let r = e.run_all().unwrap();
            match (&r[0], &r[1]) {
                (Outcome::Op(o), Outcome::Ac(a)) => [Complex64::new(o.x[at], 0.0), a.x[0][at]],
                other => panic!("{other:?}"),
            }
        };
        assert!(out(None)[0].re > 0.1, "{:?}", out(None));
        for (param, name, value) in [
            ("rt", "r1", 1e3), ("dt", "r1_dtemp", 20.0), ("ta", "r2_temp", 60.0), ("te", "r2_tce", 0.3), ("ra", "r2_ac", 700.0), ("lc", "l1_tc1", 2e-3), ("vj", "j1:vto", -1.8), ("bj", "j1:beta", 1.1e-3),
            ("az", "z1_area", 1.5), ("bz", "z1:beta", 0.9e-3), ("az2", "z1:alpha", 2.0), ("v3", "m1:vto", 0.6), ("th", "m1:theta", 0.09), ("et", "m1:eta", 0.04), ("ns", "m2:nsub", 3e16), ("so", "m2:tox", 40e-9), ("rw", "w1:ron", 300.0),
        ] {
            let h = 1e-4 * value;
            let (up, down) = (out(Some((param, value + h))), out(Some((param, value - h))));
            for k in 0..2 {
                let (exact, found) = ((up[k] - down[k]) / (2.0 * h), sens_of(&sens[k], name));
                assert!((found - exact).norm() < 1e-5 * exact.norm() + 1e-10 / value.abs(), "{name}, {}: {found} {exact}", ["dc", "ac"][k]);
            }
            assert!(sens_of(&sens[1], name).norm() * value.abs() > 1e-7, "{name} moves the output: {}", sens_of(&sens[1], name));
        }
        // the threshold that a card leaves to its process is no parameter of it, and the current that switches W1
        // moves nothing while it stays on
        assert!(!sens[0].parameters.iter().any(|p| p.0 == "m2:vto") && sens[0].parameters.iter().any(|p| p.0 == "m1:vto"));
        assert_eq!(sens_of(&sens[0], "w1:it").norm(), 0.0);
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

    /// Poles and zeros of the transfer function from a source to `v(out) - v(reference)`.
    fn pz_of(net: &str, out: &str, reference: &str, src: &str) -> PzResult {
        let mut e = engine(net);
        let node = |name: &str| if name.is_empty() { 0 } else { e.ckt.find_node(name).unwrap() };
        let (o, r) = (node(out), node(reference));
        e.pz(o, r, src).unwrap()
    }

    /// The largest relative distance between the roots found and the roots expected, each expected
    /// root taken once; infinite when their numbers differ.
    fn apart(found: &[Complex64], expected: &[Complex64]) -> f64 {
        if found.len() != expected.len() {
            return f64::INFINITY;
        }
        let mut left = found.to_vec();
        let mut worst = 0.0f64;
        for e in expected {
            let (k, d) = left.iter().enumerate().map(|(k, f)| (k, (f - e).norm())).min_by(|x, y| x.1.total_cmp(&y.1)).unwrap();
            left.swap_remove(k);
            worst = worst.max(if e.norm() > 0.0 { d / e.norm() } else { d });
        }
        worst
    }

    /// The two roots of `a s^2 + b s + c`.
    fn quadratic(a: f64, b: f64, c: f64) -> [Complex64; 2] {
        let d = b * b - 4.0 * a * c;
        if d < 0.0 {
            [Complex64::new(-b / (2.0 * a), d.abs().sqrt() / (2.0 * a)), Complex64::new(-b / (2.0 * a), -d.abs().sqrt() / (2.0 * a))]
        } else {
            let q = -0.5 * (b + b.signum() * d.sqrt());
            [Complex64::new(q / a, 0.0), Complex64::new(c / q, 0.0)]
        }
    }

    #[test]
    fn poles_do_not_depend_on_the_largest_entry_of_the_matrix() {
        let real = |x: f64| Complex64::new(x, 0.0);
        // 1 Gohm and 1 pF: -1/RC = -1000 rad/s, beside the unit entries of the voltage source
        let r = pz_of("rc\nV1 in 0 ac 1\nR1 in out 1g\nC1 out 0 1p\n", "out", "", "v1");
        assert!(apart(&r.poles, &[real(-1e3)]) < 1e-9 && r.zeros.is_empty() && (r.gain - 1.0).abs() < 1e-9, "{r:?}");
        // an RC section and an amplifier of gain 1e6 after it: the pole stays at -1/RC = -100 rad/s
        let r = pz_of("amp\nV1 in 0 ac 1\nR1 in a 10k\nC1 a 0 1u\nE1 out 0 a 0 1e6\nR2 out 0 1k\n", "out", "", "v1");
        assert!(apart(&r.poles, &[real(-100.0)]) < 1e-9 && r.zeros.is_empty() && (r.gain / 1e6 - 1.0).abs() < 1e-9, "{r:?}");
        // an integrator with a resistor across its capacitor, amplifier of gain A: from the current
        // balance at the amplifier's input, vin / R1 = -vo ((1 + 1/A) (1/Rf + s C) + 1 / (A R1))
        for gain in [1e4, 1e6] {
            let r = pz_of(&format!("int\nV1 in 0 ac 1\nR1 in x 1k\nRf x out 1meg\nC1 x out 1n\nE1 out 0 0 x {gain}\n"), "out", "", "v1");
            let pole = -(1e-6 + 1.0 / (1e3 * (gain + 1.0))) / 1e-9;
            let dc = -1.0 / (1e3 * ((1.0 + 1.0 / gain) * 1e-6 + 1.0 / (gain * 1e3)));
            assert!(apart(&r.poles, &[real(pole)]) < 1e-9 && r.zeros.is_empty() && (r.gain / dc - 1.0).abs() < 1e-9, "gain {gain}: {r:?}, expected {pole} and {dc}");
        }
        // a two-integrator loop (Tow-Thomas) at 10 kHz with Q = 5, amplifiers of gain 1e6: with ideal
        // amplifiers s^2 + s w0/Q + w0^2 and a gain of R/Rg = 1 at the low-pass output; the finite gain
        // moves the poles by a few parts in 1e6
        let w0 = 2e4 * std::f64::consts::PI;
        let res = 1.0 / (w0 * 10e-9);
        let net = format!(
            "tt\nV1 in 0 ac 1\nRg in x1 {res}\nRfb v3 x1 {res}\nRq x1 v1 {}\nC1 x1 v1 10n\nE1 v1 0 0 x1 1e6\nR2 v1 x2 {res}\nC2 x2 v2 10n\nE2 v2 0 0 x2 1e6\nR3 v2 x3 10k\nR4 x3 v3 10k\nE3 v3 0 0 x3 1e6\n",
            5.0 * res
        );
        let r = pz_of(&net, "v2", "", "v1");
        let ideal = quadratic(1.0, w0 / 5.0, w0 * w0);
        assert!(apart(&r.poles, &ideal) < 1e-4 && r.zeros.is_empty() && (r.gain - 1.0).abs() < 1e-4, "{r:?}, expected {ideal:?}");
    }

    #[test]
    fn poles_of_rc_networks_over_many_decades() {
        // Thirteen sections of R parallel C in series, time constants 1 s to 1 ps (1 Mohm and 1 uF down
        // to 1 ohm and 1 pF): the impedance is the sum of R / (1 + s R C), with its poles at -1/RC, its
        // value at zero frequency the sum of the resistances, and one zero between each two poles.
        let mut net = String::from("foster\nI1 0 n0 ac 1\n");
        let (mut total, mut expected) = (0.0, vec![]);
        for k in 0..13 {
            let (res, cap) = (10f64.powf(6.0 - 0.5 * k as f64), 10f64.powf(-6.0 - 0.5 * k as f64));
            let to = if k == 12 { "0".to_string() } else { format!("n{}", k + 1) };
            net += &format!("R{k} n{k} {to} {res:e}\nC{k} n{k} {to} {cap:e}\n");
            total += res;
            expected.push(Complex64::new(-1.0 / (res * cap), 0.0));
        }
        let r = pz_of(&net, "n0", "", "i1");
        assert!(apart(&r.poles, &expected) < 1e-9, "{r:?}");
        assert!((r.gain / total - 1.0).abs() < 1e-12 && r.zeros.len() == 12, "{r:?}");
        for (k, z) in r.zeros.iter().enumerate() {
            assert!(z.im == 0.0 && -z.re > 0.999 * 10f64.powi(k as i32) && -z.re < 1.001 * 10f64.powi(k as i32 + 1), "zero {k}: {z}");
        }
        // A uniform ladder of twelve sections, 1 Mohm in series and 1 pF to ground, open at its end:
        // the poles are -(4/RC) sin^2((2k - 1) pi / (2 (2N + 1))), k = 1..N (the eigenvalues of the
        // second difference with one fixed and one free end), and there is no zero.
        let n = 12;
        let mut net = String::from("ladder\nV1 n0 0 ac 1\n");
        for k in 0..n {
            net += &format!("R{k} n{k} n{} 1meg\nC{k} n{} 0 1p\n", k + 1, k + 1);
        }
        let r = pz_of(&net, &format!("n{n}"), "", "v1");
        let expected: Vec<Complex64> = (1..=n).map(|k| Complex64::new(-4e6 * ((2 * k - 1) as f64 * std::f64::consts::PI / (2.0 * (2 * n + 1) as f64)).sin().powi(2), 0.0)).collect();
        assert!(apart(&r.poles, &expected) < 1e-9 && r.zeros.is_empty() && (r.gain - 1.0).abs() < 1e-12, "{r:?}");
        // Sections of very different sizes, the output on an open branch: H = 1 / (1 + s R C) with
        // R = 100 Mohm + 4.4 kohm and C = 2.5 fF. The branch (540 Mohm, 66 nF) and the other section on
        // the source have natural frequencies that are not in it. (Beside 66 nF at the same node the
        // 2.5 fF are known to 6e-9.)
        let r = pz_of("open\nV1 n1 0 0 ac 1\nR0 n2 n1 100meg\nR1 n3 n2 4.4k\nR2 n4 0 2k\nR3 n5 0 1.1\nR4 n6 n3 540meg\nC5 n5 0 98f\nC6 n6 n3 66n\nC7 n3 0 2.5f\nC8 n1 n5 160n\n", "n6", "", "v1");
        assert!(apart(&r.poles, &[Complex64::new(-1.0 / (100.0044e6 * 2.5e-15), 0.0)]) < 1e-7 && r.zeros.is_empty() && (r.gain - 1.0).abs() < 1e-9, "{r:?}");
    }

    #[test]
    fn zeros_at_the_origin_are_counted() {
        let origin = Complex64::new(0.0, 0.0);
        // two RC high-pass sections: s^2 a / (s^2 a + s b + 1), a = R1 R2 C1 C2, b = R1 C1 + R2 C2 + R1 C2
        let r = pz_of("hp2\nVs s 0 ac 1\nC1 s a 1n\nR1 a 0 1k\nC2 a o 1n\nR2 o 0 2k\n", "o", "", "vs");
        assert!(r.zeros == [origin, origin] && apart(&r.poles, &quadratic(2e-12, 4e-6, 1.0)) < 1e-9, "{r:?}");
        assert!(r.gain == 0.0 && (r.leading / 2e-12 - 1.0).abs() < 1e-9, "{r:?}");
        // a series RLC circuit, output across the resistor: s R C / (s^2 L C + s R C + 1)
        let r = pz_of("bp\nV1 in 0 ac 1\nL1 in a 1m\nC1 a out 1u\nR1 out 0 10\n", "out", "", "v1");
        assert!(r.zeros == [origin] && apart(&r.poles, &quadratic(1e-9, 1e-5, 1.0)) < 1e-9 && r.gain == 0.0 && (r.leading / 1e-5 - 1.0).abs() < 1e-9, "{r:?}");
        // a Butterworth high-pass ladder of order 3 between equal terminations (series capacitors
        // 1/(wc R0), inductor R0/(2 wc) to ground): (1/2) s^3 / ((s + 1) (s^2 + s + 1)), s in units of wc
        let wc = 2e6 * std::f64::consts::PI;
        let (cap, ind) = (1.0 / (wc * 50.0), 50.0 / (2.0 * wc));
        let r = pz_of(&format!("hp3\nVs s 0 ac 1\nRs s a 50\nC1 a b {cap:e}\nL2 b 0 {ind:e}\nC3 b o {cap:e}\nRL o 0 50\n"), "o", "", "vs");
        let [p1, p2] = quadratic(1.0, wc, wc * wc);
        assert!(r.zeros == [origin, origin, origin] && apart(&r.poles, &[Complex64::new(-wc, 0.0), p1, p2]) < 1e-9, "{r:?}");
        assert!(r.gain == 0.0 && (r.leading * wc.powi(3) / 0.5 - 1.0).abs() < 1e-9, "{r:?}");
    }

    #[test]
    fn roots_that_rounding_moves_are_counted_once() {
        // The output hangs by R2 on a node that the inductor holds at 0 V at zero frequency, and by C on
        // the input; a current gm v(in) flows into that node. With g = 1/R1 + 1/R2:
        // H = s (C - gm L / R2 + s C L g) / (1/R2 + s (C + L / (R1 R2)) + s^2 C L g), a zero at the origin
        // exactly, which the solver sees at 1e-10 rad/s.
        let (c, l, r1, r2, gm) = (24e-12, 5.3e-6, 400.0, 3.9e3, 7.5e-6);
        let g = 1.0 / r1 + 1.0 / r2;
        let r = pz_of("hold\nV1 n1 0 0 ac 1\nR0 n2 0 100\nR1 n3 0 400\nR2 n4 n3 3.9k\nC3 n4 n1 24p\nG4 0 n3 n1 n2 -7.5u\nC5 n2 0 12p\nL6 0 n3 5.3u\n", "n4", "", "v1");
        assert!(apart(&r.poles, &quadratic(c * l * g, c + l / (r1 * r2), 1.0 / r2)) < 1e-9, "{r:?}");
        assert!(r.zeros.len() == 2 && r.zeros[0] == Complex64::new(0.0, 0.0) && apart(&r.zeros[1..], &[Complex64::new(-(c - gm * l / r2) / (c * l * g), 0.0)]) < 1e-9, "{r:?}");
        assert!(r.gain == 0.0 && (r.leading / (r2 * (c - gm * l / r2)) - 1.0).abs() < 1e-9, "{r:?}");
        // A capacitor of 1.4 fF beside one of 0.4 uF: the pole and the zero near 1.5e10 rad/s, 0.1 % from
        // each other, come out of the matrix with eight digits. (The roots of the two determinants,
        // from arithmetic with 80 digits.)
        let r = pz_of("few\nV1 n1 0 0 ac 1\nR0 n2 n1 34k\nC1 n3 n2 1.4f\nR2 n5 n2 42\nG3 n3 0 n2 n3 21u\nC4 n4 n3 400n\nL5 0 n4 2m\n", "n5", "", "v1");
        let real = |x: f64| Complex64::new(x, 0.0);
        assert!(apart(&r.poles, &[real(52.5001154480602), real(23874528.8771375), real(14959125418.6227)]) < 1e-6, "{r:?}");
        assert!(apart(&r.zeros, &[real(52.5001155792589), real(23847384.6598822), real(14976152562.84)]) < 1e-6, "{r:?}");
    }

    #[test]
    fn natural_frequencies_outside_the_transfer_function_cancel() {
        // A lattice of two inductors and two capacitors between equal resistances R0, L/C = R0^2: its
        // transfer function is (R0 - s L) / (2 (R0 + s L)), one pole and one zero, though the network
        // has four natural frequencies (-R0/L twice, and +-j R0/L).
        let w1 = 1e7 * std::f64::consts::PI;
        let (ind, cap) = (50.0 / w1, 1.0 / (50.0 * w1));
        let r = pz_of(&format!("lattice\nVs s 0 dc 0 ac 1\nRs s a 50\nL1 a c {ind:e}\nL2 0 d {ind:e}\nC1 a d {cap:e}\nC2 0 c {cap:e}\nRL c d 50\n"), "c", "d", "vs");
        assert!(apart(&r.poles, &[Complex64::new(-w1, 0.0)]) < 1e-9 && apart(&r.zeros, &[Complex64::new(w1, 0.0)]) < 1e-9 && (r.gain - 0.5).abs() < 1e-12, "{r:?}");
        // Four equal branches of R, L and C in series from a node to ground, a resistor Rp beside
        // them: the impedance of the node is q / (q / Rp + 4 s C), q = s^2 L C + s R C + 1. Two zeros
        // and two poles; the three other pairs of natural frequencies of the branches are not in it.
        let mut net = String::from("branches\nI1 0 a ac 1\nRp a 0 100\n");
        for k in 0..4 {
            net += &format!("R{k} a m{k} 0.05\nL{k} m{k} n{k} 1n\nC{k} n{k} 0 100n\n");
        }
        let r = pz_of(&net, "a", "", "i1");
        assert!(apart(&r.zeros, &quadratic(1e-16, 5e-9, 1.0)) < 1e-9 && apart(&r.poles, &quadratic(1e-16, 5e-9 + 4.0 * 100.0 * 1e-7, 1.0)) < 1e-9, "{r:?}");
        assert!((r.gain - 100.0).abs() < 1e-9, "{r:?}");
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

    /// The noise parameters of a circuit between two RF ports, one per frequency.
    fn two_port(netlist: &str) -> Vec<NoiseParameters> {
        engine(netlist).run_all().unwrap().into_iter().flat_map(|o| if let Outcome::Sp(r) = o { r.noise.unwrap() } else { panic!("{o:?}") }).collect()
    }

    #[test]
    fn noise_parameters_of_resistors() {
        let ports = "resistors\nV1 a 0 portnum 1 z0 50\nV2 b 0 portnum 2 z0 75\n.sp lin 1 1g 1g 1\n";
        let db = |f: f64| 10.0 * f.log10();
        // a resistor in series: its noise voltage alone, F = 1 + R / Rs
        let r = &two_port(&format!("{ports}R1 a b 30\n"))[0];
        assert!((r.nf - db(1.0 + 30.0 / 50.0)).abs() < 1e-9 && (r.rn - 30.0).abs() < 1e-9, "{r:?}");
        assert!(r.nfmin.abs() < 1e-6 && (r.sopt - 1.0).norm() < 1e-6, "{r:?}");
        // one across the line (a coil in series is noiseless): its noise current alone, F = 1 + Rs / R
        let r = &two_port(&format!("{ports}L1 a b 1n\nR2 a 0 200\n"))[0];
        assert!((r.nf - db(1.0 + 50.0 / 200.0)).abs() < 1e-9 && r.rn.abs() < 1e-9, "{r:?}");
        assert!(r.nfmin.abs() < 1e-6 && (r.sopt + 1.0).norm() < 1e-6, "{r:?}");
        // a matched attenuator at the temperature of the source: its noise figure is its loss
        let k = 10f64.powf(0.5);
        let net = format!("attenuator\nV1 a 0 portnum 1\nV2 b 0 portnum 2\nR1 a m {}\nR2 m b {}\nR3 m 0 {}\n.temp 85\n.sp lin 1 1g 1g 1\n", 50.0 * (k - 1.0) / (k + 1.0), 50.0 * (k - 1.0) / (k + 1.0), 100.0 * k / (k * k - 1.0));
        let r = &two_port(&net)[0];
        assert!((r.nf - 10.0).abs() < 1e-9 && r.sopt.norm() < 1e-9 && (r.nfmin - 10.0).abs() < 1e-9, "{r:?}");
        // the noise of the terminations is not that of the network
        let r = &two_port("nothing\nV1 a 0 portnum 1\nV2 b 0 portnum 2\nL1 a b 1n\n.sp lin 1 1g 1g 1\n")[0];
        assert!(r.nf.abs() < 1e-12 && r.nfmin.abs() < 1e-12 && r.rn.abs() < 1e-12, "{r:?}");
        // what the line gets wrong is said, and without the flag there is no noise
        let says = |net: &str| format!("{:#}", parse(net).and_then(Engine::new).and_then(|mut e| e.run_all()).unwrap_err());
        // a circuit that is not a two-port has its S-parameters alone, with a warning (ngspice 45.2 gives a
        // star of three resistors S-parameters and no NF: s_1_1 = 4.999750e-05, s_2_1 = 4.999750e-01)
        let star = parse("three\nV1 a 0 ac 1 portnum 1 z0 50\nV2 b 0 portnum 2 z0 50\nV3 c 0 portnum 3 z0 50\nR1 a m 16.67\nR2 b m 16.67\nR3 c m 16.67\n.sp lin 1 1meg 1meg 1\n").unwrap();
        assert!(star.warnings.iter().any(|w| w.contains("two-port") && w.contains("has 3 ports")), "{:?}", star.warnings);
        let Outcome::Sp(r) = &Engine::new(star).unwrap().run_all().unwrap()[0] else { panic!("not an S-parameter result") };
        assert!(r.noise.is_none() && (r.s[0][0].re - 4.999750e-5).abs() < 1e-10 && (r.s[0][3].re - 0.4999750).abs() < 1e-7, "{:?}", r.s[0]);
        assert!(says(&format!("{ports}R1 a b 30\n.sp lin 1 1g 1g noise\n")).contains("and 1 after them"));
        assert!(matches!(&engine("plain\nV1 a 0 portnum 1\nR1 a 0 5\n.sp lin 1 1g 1g 0\n").run_all().unwrap()[0], Outcome::Sp(r) if r.noise.is_none()));
    }

    #[test]
    fn noise_parameters_of_a_transistor_stage() {
        let net = |kf: &str| format!("stage
Vb b0 0 0.78
Rb b0 b 2k
C1 p1 b 100p
V1 p1 0 dc 0 ac 1 portnum 1 z0 50
Q1 c b e 0 qn
Le e 0 0.5n
Vc c0 0 3
Lc c0 c 5n
Rc c0 c 400
C2 c p2 2p
V2 p2 0 dc 0 ac 0 portnum 2 z0 75
D1 p2 0 dm
.model qn npn is=1e-16 bf=120 vaf=60 rb=20 re=1 rc=10 cje=0.3p cjc=0.1p tf=5p kf={kf} af=1
.model dm d is=1e-14 cjo=0.05p
.options reltol=1e-10 abstol=1e-16 vntol=1e-12 gmin=1e-15
.sp lin 2 1meg 2g 1
");
        // ngspice 45.2, `sp lin 1 F F 1` on the same netlist at 1 MHz and at 2 GHz (kf = 0: it leaves flicker
        // noise out of this analysis; its Boltzmann constant over the charge is 3.4e-7 below the exact one)
        let theirs = [(15.349872, 1.3953903, 1659.418, 0.98845276, 0.060627023), (3.104348, 2.1214849, 40.013026, 0.48552756, 0.23873747)];
        for (r, (nf, nfmin, rn, re, im)) in two_port(&net("0")).iter().zip(theirs) {
            assert!((r.nf - nf).abs() < 5e-5 && (r.nfmin - nfmin).abs() < 5e-5, "{r:?}");
            assert!((r.rn / rn - 1.0).abs() < 1e-5 && (r.sopt - Complex64::new(re, im)).norm() < 1e-5, "{r:?}");
        }
        // with flicker noise the noise figure is that of ngspice's `.noise`: the input-referred density over 4 k T
        // 50, port 1 a source behind 50 ohm and port 2 a noiseless conductance (a G element of 1/75 S)
        for (r, nf) in two_port(&net("1e-10")).iter().zip([32.963908, 3.108388]) {
            assert!((r.nf - nf).abs() < 5e-5, "{r:?}");
        }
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
