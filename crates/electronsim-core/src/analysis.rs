//! The analyses: operating point, DC sweep, AC, transient, noise, transfer
//! function and sensitivities.

use crate::circuit::{Analysis, BOLTZMANN, Circuit, DcSweep, Device, Kind, Node, SweepKind};
use crate::engine::{Engine, Held, ITERATIONS, Load, NoiseSource};
use crate::kept::on_own_threads;
use crate::sparse::Solver;
use anyhow::{Result, anyhow, bail};
use num_complex::Complex64;
use rayon::prelude::*;

/// A converged DC solution.
#[derive(Clone, Debug)]
pub struct OpPoint {
    pub x: Vec<f64>,
    pub iterations: usize,
    /// How it was reached: `newton`, `gmin stepping`, `device gmin stepping`,
    /// `source stepping` or `pseudo-transient`.
    pub method: &'static str,
}

/// What a DC sweep changes from point to point.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Swept {
    Source,
    Resistor,
    Temperature,
}

#[derive(Clone, Debug)]
pub struct DcResult {
    /// Name and values of the (inner) swept source (or resistor, or `temp`).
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
    /// The unknowns in its entries, where it does not hold all of them: those
    /// of the `.save` lines, and what `.measure` and `.four` look at.
    pub kept: Option<Vec<usize>>,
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

impl NoiseResult {
    /// The totals from the densities, by the trapezoidal rule.
    pub(crate) fn integrate(&mut self) {
        for i in 1..self.freqs.len() {
            let df = self.freqs[i] - self.freqs[i - 1];
            self.total_output += 0.5 * (self.output[i] + self.output[i - 1]) * df;
            self.total_input += 0.5 * (self.input[i] + self.input[i - 1]) * df;
        }
    }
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
        // (mean squares: the last digits of a sum that cancels do not make them negative)
        let ee = (z0 * (c11 + p.norm_sqr() * c22 - 2.0 * (p.conj() * c12).re)).max(0.0);
        let ii = ((c11 + q.norm_sqr() * c22 + 2.0 * (q.conj() * c12).re) / z0).max(0.0);
        let ei = -(c11 + q.conj() * c12 - p * c12.conj() - p * q.conj() * c22);
        // F(Y) = 1 + <|i + Y e|^2> / (4 k T Re Y), smallest at Y = (root + j Im ei) / ee
        let root = (ee * ii - ei.im * ei.im).max(0.0).sqrt();
        let y = Complex64::new(root, ei.im) * z0;
        // (not below that of a noiseless network by the last digits)
        let excess = (2.0 * (ei.re + root) / kt4).max(0.0);
        let sopt = if ee > 0.0 {
            (ee - y) / (ee + y)
        } else {
            // a noise current alone is quietest from a short; a noiseless network has no best source
            Complex64::new(if ii > 0.0 { -1.0 } else { 0.0 }, 0.0)
        };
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
        if self.one_by_one() {
            return self.sp_one_by_one(freqs, |e, f| e.sp_between(ports, f, noise));
        }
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
                        c[k] += block_density(rows, &w, &to_wave[k / 2], &to_wave[k % 2]);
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

/// How far the two estimates of a local error are believed to differ. (Where
/// the charge has just jumped, a ringing current makes the first estimate 4
/// times the second.)
const APART: f64 = 3.0;

/// How many of the least steps a transient takes, with none much longer
/// between them, before it stops where the local error asks for shorter ones.
const SHORTEST: usize = 1000;

/// How many of them pass before the least step becomes ten times longer, and
/// how much longer than the shortest it may become. In a step short enough
/// the rounding of a stored charge, divided by the step, is a current that
/// moves the voltages: where a few such steps do not lead across a jump, the
/// error they are judged by is that rounding.
const SHORT: usize = 100;
const LEAST: f64 = 1e4;

/// The time step that finds the solution at the start of a transient, in
/// parts of `tstep`: so short that no current changes a charge by more than
/// about this part of itself, so long that the rounding of the charges,
/// divided by it, hides no current.
const INSTANT: f64 = 1e-8;

/// The local error of a time step, on everything the step integrates: the
/// charge at every node and the flux of every inductor branch, as SPICE
/// tests them. The voltage of a node that stores no charge is not a state,
/// it follows from the others at each time point. But it is a signal, and
/// where it moves faster than they do (the node between the switches of a
/// converter, behind its inductor) the charges alone would let a step pass
/// over the instant it changes. So such a voltage has to follow the
/// polynomial through the points before it, to the tolerance of its size:
/// the same third difference, taken of the voltage.
///
/// Backward Euler leaves `h^2 q'' / 2` in a step, the trapezoidal rule
/// `h^3 q''' / 12`. The derivatives come from differences, taken twice:
/// from the currents (the derivative of a charge, which every time point
/// has) and from the charges themselves. For a smooth charge the two agree,
/// and where a current jumps within the step the larger one is nearer to
/// the error. But neither can be trusted alone: where a charge settles
/// within a step the trapezoidal rule lets its current ring about the right
/// value from step to step, and where the step before had a larger error
/// than this one, as after a corner, the charges show that one. So the
/// larger counts up to [`APART`] times the smaller.
///
/// At a corner of a source a current can jump, or settle within a small part
/// of the first step: the voltage of an inductor in series with a current
/// source that starts to rise. Backward Euler goes on with the new current
/// and makes no error to speak of, but its estimate, half the change of the
/// current times the step, never gets small beside the charge the step
/// brings. A step taken again tells: a change that is the same in a shorter
/// step is a jump, and does not count. (A charge can jump too, where the
/// voltage of a coil sets the current of another.)
///
/// The transition of a switch without hysteresis starts on a time point, and
/// the points before it, often far apart, know nothing of what it does to the
/// currents. The step behind that point can cross all of it, and is then
/// judged as after a corner: by the change of the current times half the step,
/// the most by which a current that rises in between can miss the charge.
///
/// An error is judged relative to the largest charge that the capacitances
/// of the node have held before the step (a logic node that rests near 0 V
/// between its swings would otherwise ask for steps that resolve
/// microvolts), plus the charge of `vntol` there, or the flux of `abstol`.
/// At the start these two judge alone: the error of a step of backward Euler
/// stays in the circuit, it takes energy from a resonance. But the error of
/// the first step of a charge that no current changes at first is half its
/// change, however short the step is: it is judged by what it was at the end
/// of a longer step.
#[derive(Debug)]
pub(crate) struct LocalError {
    /// The largest amount of each charge or flux so far, and the largest
    /// value of each unknown.
    peak: Vec<[f64; 2]>,
    /// The end of the step in hand and the last two accepted points.
    now: Point,
    past: [Point; 2],
    /// How many of the two describe what the next step continues: the
    /// currents at a corner of a source do (Kirchhoff's law makes them a
    /// function of voltages that do not jump), except where the current of a
    /// source closes the equation; after a switch has changed none do.
    known: usize,
    known_closed: usize,
    /// How many of the two have a slope behind them that a voltage without a
    /// charge continues: none at a corner.
    known_free: usize,
    /// The step behind a corner that was last tried, with the current of each
    /// equation at its end, and the largest amount at the end of any tried.
    tried: Option<(f64, Vec<[f64; 2]>)>,
    /// The equations whose current has jumped at the corner behind the step
    /// last judged, and the voltages without a charge that jumped in the
    /// step before.
    jumped: [Vec<usize>; 2],
    /// The currents count beside the charges.
    currents: bool,
    /// In the last accepted step, and in the one last judged, some current
    /// rang about the right value.
    pub(crate) rings: bool,
    rang: bool,
    /// In the step last judged some charge jumped: its current there is an
    /// impulse, which nothing continues.
    pub(crate) impulse: bool,
    /// The last accepted point is one where a switch without hysteresis
    /// enters its transition.
    pub(crate) entered: bool,
}

/// A time point as the estimate of the local error sees it.
#[derive(Debug)]
struct Point {
    /// What each equation holds, with the current that charges it, and the
    /// mean of that current over the step that ends at the point.
    held: Vec<Held>,
    mean: Vec<f64>,
    /// The length of that step (0 at a corner: the mean is the current).
    step: f64,
    /// The solution, and its slope over the step.
    x: Vec<f64>,
    slope: Vec<f64>,
}

/// The integration rule of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Rule {
    Euler,
    Trap,
    Gear,
}

impl LocalError {
    /// With no point yet. `peak`: the largest amounts so far. The charges
    /// alone are the measure, for the sweeps of shooting: those choose the
    /// steps anew where the ones of the orbit before no longer do, and with
    /// the currents, whose differences change more from one orbit to the
    /// next, the orbit of a relaxation oscillator is found less often.
    pub(crate) fn new(peak: Vec<[f64; 2]>) -> LocalError {
        let n = peak.len();
        let point = || Point { held: vec![Held::default(); n], mean: vec![0.0; n], step: 0.0, x: vec![0.0; n], slope: vec![0.0; n] };
        LocalError { peak, now: point(), past: [point(), point()], known: 0, known_closed: 0, known_free: 0, tried: None, jumped: Default::default(), currents: false, rings: false, rang: false, impulse: false, entered: false }
    }

    /// From the point `x` that the engine has accepted last. `known`: its
    /// currents are those of the circuit there.
    pub(crate) fn from(e: &Engine, x: &[f64], known: bool) -> LocalError {
        let mut error = LocalError { currents: true, ..LocalError::new(vec![[0.0; 2]; e.n]) };
        e.held(false, &mut error.past[0].held);
        error.past[0].x.copy_from_slice(x);
        if known {
            error.corner();
        }
        error
    }

    /// The factor by which the step `h` to `x` just solved could have been
    /// longer for its error to be `trtol` times the tolerance (0.9 of it, for a
    /// margin), and whether it was judged by the error of its own rule: with
    /// a single point behind it, a step of either rule is judged as one of
    /// backward Euler. `None`: nothing is known to judge it by.
    pub(crate) fn fit(&mut self, e: &Engine, x: &[f64], ld: &Load, h: f64, rule: Rule) -> Option<(f64, bool)> {
        let o = &e.ckt.options;
        let LocalError { peak, now, past: [a, b], tried, jumped, .. } = self;
        e.held(true, &mut now.held);
        now.x.copy_from_slice(x);
        now.step = h;
        // (what the rule leaves in a charge, per third derivative)
        let left = match rule {
            Rule::Gear => h * (h + a.step) / (6.0 * ld.a0),
            _ => h * h * h / 12.0,
        };
        let (per_step, per_two, per_three) = (1.0 / h, 1.0 / (h + a.step), 1.0 / (h + a.step + b.step));
        let (per_step_before, per_two_before) = (1.0 / a.step, 1.0 / (a.step + b.step));
        let (mut first, mut second) = (0.0f64, 0.0f64);
        (self.rang, self.impulse) = (false, false);
        jumped.iter_mut().for_each(Vec::clear);
        for &i in e.holding() {
            let (new, old, older) = (&now.held[i], &a.held[i], &b.held[i]);
            now.mean[i] = (new.charge - old.charge) * per_step;
            let known = if e.closed[i] { self.known_closed } else { self.known };
            if known == 0 {
                continue;
            }
            // the second derivative of the charge by its current, and half of it by the charge itself
            let slope = (new.current - old.current) * per_step;
            let bend = (now.mean[i] - a.mean[i]) * per_two;
            let tolerance = o.trtol * (o.reltol * peak[i][0] + new.least);
            if rule == Rule::Euler || known == 1 {
                // A current that settles with the time constant tau changes by J h / (h + tau) in a step of backward
                // Euler. From the changes in two such steps: it has jumped if tau is a tenth of the shorter or less.
                let [tried_current, soon] = tried.as_ref().map_or([0.0; 2], |(_, tried)| tried[i]);
                if let (true, Some((before, _))) = (a.step == 0.0, &*tried) {
                    let shorter = h / before;
                    let settled = |part: f64| 10.0 * (1.0 - part).abs() < part - shorter;
                    if settled((new.current - old.current) / (tried_current - old.current)) {
                        jumped[0].push(i);
                        continue;
                    }
                    // (or its charge has, which is the current times the step)
                    if settled(shorter * new.current / tried_current) {
                        self.impulse = true;
                        continue;
                    }
                }
                let error = 0.5 * h * h * slope.abs().min(2.0 * bend.abs());
                let from_nothing = error > 0.4 * (new.charge - old.charge).abs();
                let tolerance = if from_nothing { tolerance.max(o.trtol * o.reltol * soon) } else { tolerance };
                first = first.max(if error > 0.0 { error / tolerance } else { 0.0 });
                continue;
            }
            let slope_before = (old.current - older.current) * per_step_before;
            let bend_before = (a.mean[i] - b.mean[i]) * per_two_before;
            let by_current = left * 2.0 * ((slope - slope_before) * per_two).abs();
            let by_charge = left * 6.0 * ((bend - bend_before) * per_three).abs();
            let error = if self.currents { by_current.max(by_charge).min(APART * by_current.min(by_charge)) } else { by_charge };
            second = second.max(if error > 0.0 { error / tolerance } else { 0.0 });
            if self.entered {
                first = first.max(0.5 * h * (new.current - old.current).abs() / tolerance);
            }
            // The current went to and fro by more than its tolerance, and the charge knows nothing of it.
            let least = o.reltol * new.current.abs().max(old.current.abs()) + if e.is_voltage[i] { o.abstol } else { o.vntol };
            self.rang |= rule == Rule::Trap && slope * slope_before < 0.0 && slope.abs() * h > least && by_current > APART * by_charge;
        }
        for i in 0..x.len() {
            now.slope[i] = (x[i] - a.x[i]) * per_step;
            // (a node that has held no charge so far)
            if self.known_free == 0 || !e.judged[i] || peak[i][0] > 0.0 || now.held[i].least > 0.0 {
                continue;
            }
            // (after a step in which currents rang, a voltage that went to and fro with them goes back to the right value)
            let [last, before] = [a.slope[i] * a.step, b.slope[i] * b.step];
            if self.rings && last * before < 0.0 && last.abs() <= 2.0 * before.abs() && now.slope[i] * last <= 0.0 && now.slope[i].abs() * h <= last.abs() {
                continue;
            }
            let tolerance = o.trtol * (o.reltol * peak[i][1].max(x[i].abs()) + o.vntol);
            let bend = now.slope[i] - a.slope[i];
            if self.known_free == 1 || rule == Rule::Euler {
                // The distance to the straight line through the two points before. In the step before, behind a corner,
                // the voltage may have jumped (with the slope of a source, or in no time): then it moves by less now.
                let jump = self.known_free == 1 && now.slope[i].abs() < bend.abs();
                if jump {
                    jumped[1].push(i);
                }
                first = first.max(h * if jump { now.slope[i] } else { bend }.abs() / tolerance);
            } else {
                let bend_before = (a.slope[i] - b.slope[i]) * per_two_before;
                second = second.max(left * 6.0 * ((bend * per_two - bend_before) * per_three).abs() / tolerance);
            }
        }
        if a.step == 0.0 {
            let (step, tried) = tried.get_or_insert_with(|| (h, vec![[0.0; 2]; x.len()]));
            *step = h;
            tried.iter_mut().zip(&now.held).for_each(|(p, held)| *p = [held.current, p[1].max(held.amount)]);
        }
        let (one, two) = (0.9 / first.sqrt(), 0.9 / second.cbrt());
        (self.known > 0).then_some(if one < two { (one, rule == Rule::Euler) } else { (two, true) })
    }

    /// The point `x` that lies `step` behind the one before it, or is the
    /// first, joins the past. The engine has loaded it with the charges held
    /// (`a0` of zero): what the rest of the circuit then leaves in an
    /// equation is the current of its charges.
    pub(crate) fn join(&mut self, e: &Engine, x: &[f64], step: Option<f64>) {
        let left = e.remainder(x);
        e.held(true, &mut self.now.held);
        self.now.x.copy_from_slice(x);
        for &i in e.holding() {
            let now = &mut self.now.held[i];
            now.current = left[i];
            self.now.mean[i] = step.map_or(0.0, |h| (now.charge - self.past[0].held[i].charge) / h);
        }
        for (slope, (x, before)) in self.now.slope.iter_mut().zip(x.iter().zip(&self.past[0].x)) {
            *slope = step.map_or(0.0, |h| (x - before) / h);
        }
        self.now.step = step.unwrap_or(0.0);
        self.accept();
        if step.is_none() {
            self.corner();
        }
    }

    /// The largest amount of each charge and flux so far, and the largest
    /// value of each unknown.
    pub(crate) fn peak(&self) -> &[[f64; 2]] {
        &self.peak
    }

    /// The step just judged is accepted.
    pub(crate) fn accept(&mut self) {
        for (p, (held, x)) in self.peak.iter_mut().zip(self.now.held.iter().zip(&self.now.x)) {
            *p = [p[0].max(held.amount), p[1].max(x.abs())];
        }
        let [a, b] = &mut self.past;
        // (what follows continues the current and the slope behind the jump)
        for i in self.jumped[0].drain(..) {
            (a.held[i].current, a.mean[i]) = (self.now.held[i].current, self.now.held[i].current);
        }
        for i in self.jumped[1].drain(..) {
            a.slope[i] = self.now.slope[i];
        }
        self.tried = None;
        self.entered = false;
        self.rings = self.rang;
        std::mem::swap(a, b);
        std::mem::swap(&mut self.now, a);
        self.known = (self.known + 1).min(2);
        self.known_closed = (self.known_closed + 1).min(2);
        self.known_free = (self.known_free + 1).min(2);
    }

    /// The last accepted point is a corner of a source.
    pub(crate) fn corner(&mut self) {
        let Point { held, mean, step, .. } = &mut self.past[0];
        mean.iter_mut().zip(held).for_each(|(mean, held)| *mean = held.current);
        *step = 0.0;
        (self.known, self.known_closed, self.known_free) = (1, 0, 0);
    }

    /// Nothing before the last point describes what follows it.
    pub(crate) fn forget(&mut self) {
        (self.known, self.known_closed, self.known_free) = (0, 0, 0);
    }
}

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
    /// row not a tenth less than they once did (at a double root of the
    /// equations each change is half of the one before), by no more than the
    /// rounding of the equations moves them ([`Engine::rounding_of`]): a
    /// current that is the difference of two large ones, the node between two
    /// transistors that are off. A time step ends with this test or the first
    /// one alone.
    ///
    /// Each solution of the linearised equations of a DC solve is refined
    /// (see [`Engine::refine`]), and in a time step each one from where the
    /// iteration does not settle.
    pub(crate) fn newton_with_current(&mut self, x:&mut Vec<f64>, ld:Load, maxit:usize, current:&[f64]) -> Result<usize> {
        let o = self.ckt.options.clone();
        let mut ld = ld;
        // linear equations are solved by their first solution: no second one to confirm it
        let exact = self.linear && !ld.uic;
        // (a time step is judged by its changes alone, and its stored charges satisfy the equations: `settle`)
        let balance = ld.dc && !exact;
        // the last solution changed nothing by more than its tolerance: the next load says whether the equations hold there
        let mut candidate = false;
        // (how far the equations were from holding there, for the next solution to be compared with)
        let mut rest: Option<f64> = None;
        // (the largest change of a solution relative to its tolerance, the least there has been, and how many times in a
        // row it has not become a tenth less; in a time step the solutions are refined from the first of those on)
        let mut flicker: Option<(f64, usize)> = None;
        let mut restless = false;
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
            // (beside the conductance C/h of a very short step the factorisation loses the digits that the current of a
            // source is made of)
            restless |= matches!(flicker, Some((_, times)) if times > 0);
            if ld.dc || restless {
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
                for i in (0..self.n).filter(|i| !self.is_rate[*i]) {
                    let tol = o.reltol * xn[i].abs().max(x[i].abs()) + if self.is_voltage[i] { o.vntol } else { o.abstol };
                    let d = (xn[i] - x[i]).abs();
                    if d > tol {
                        conv = false;
                        moved.push((i, d, tol));
                    }
                    settled &= d <= 0.1 * tol;
                }
                if !moved.is_empty() {
                    moved.sort_by(|a, b| (b.1 / b.2).total_cmp(&(a.1 / a.2)));
                    let (i, d, tol) = moved[0];
                    stall = Stall::Change(i, d, tol);
                    let times = before.map_or(0, |(least, times)| if d / tol > 0.9 * least { times + 1 } else { 0 });
                    // (each takes a solution with the matrix: in a large circuit the ones that moved the most stand for all)
                    if times >= 2 && !balance {
                        self.residuals(&xn, current);
                    }
                    if times >= 2 && moved.iter().take(RESTLESS).all(|(i, d, tol)| *d <= tol + 2.0 * self.rounding_of(*i)) {
                        self.rested = Some(Stall::Change(i, if self.is_voltage[i] { d.max(self.rounding_of(i)) } else { d }, tol));
                        conv = true;
                    }
                    flicker = Some((before.map_or(d / tol, |(least, _)| least.min(d / tol)), times));
                }
            }
            if conv && !balance {
                // the stored charges are those of the solution
                self.settle(x, &xn, &ld);
                *x = xn;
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
        // a small-signal system is solved once: its solution is refined (see `sparse::Lu::refine`)
        solver.refine = true;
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

    /// DC sweep of one or two quantities, each an independent source, a
    /// resistor or the temperature of the circuit (`temp`, degrees C), as in
    /// ngspice. Each point starts from the solution of the one before
    /// (`itl2` iterations); a point that does not converge from there, or
    /// lands far outside the sources when the one before was not, gets the
    /// whole search of an operating point before the sweep stops, as in
    /// SPICE. The circuit has its own values again afterwards.
    pub fn dc_sweep(&mut self, sweeps: &[DcSweep]) -> Result<DcResult> {
        let kinds = sweeps.iter().map(|s| self.swept(&s.source)).collect::<Result<Vec<_>>>()?;
        let own: Vec<_> = sweeps.iter().map(|s| (&s.source, self.source(&s.source).ok(), self.resistance(&s.source))).collect();
        let result = self.sweep_points(sweeps, &kinds);
        for (name, source, resistance) in own {
            if let Some(src) = source {
                self.put_source(name, &src)?;
            }
            if let Some(r) = resistance {
                self.put_resistance(name, r);
            }
        }
        result
    }

    /// What the name in a DC sweep is: an element of the circuit, else the temperature.
    fn swept(&self, name: &str) -> Result<Swept> {
        match self.ckt.find_device(name).map(|d| &self.ckt.devices[d].kind) {
            Some(Kind::Vsource { .. } | Kind::Isource { .. }) => Ok(Swept::Source),
            Some(Kind::Resistor { .. }) => Ok(Swept::Resistor),
            Some(_) => bail!("{name} is neither an independent source nor a resistor with a value, which a DC sweep takes (a .step line steps other elements)"),
            None if name.eq_ignore_ascii_case("temp") => Ok(Swept::Temperature),
            None => bail!("no source named {name:?}: a DC sweep is over an independent source, a resistor or temp (a .step line steps a parameter)"),
        }
    }

    /// Bring one of the quantities of a DC sweep to its next value.
    fn sweep_to(&mut self, sweep: &DcSweep, kind: Swept, value: f64) -> Result<()> {
        match kind {
            Swept::Source => self.set_source(&sweep.source, value),
            Swept::Resistor => self.set_resistance(&sweep.source, value),
            Swept::Temperature => Ok(()),
        }
    }

    fn sweep_points(&mut self, sweeps: &[DcSweep], kinds: &[Swept]) -> Result<DcResult> {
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
        let mut out = DcResult { sweep: inner.source.to_ascii_lowercase(), values: vec![], outer: sweeps.get(1).map(|s| (s.source.clone(), vec![])), x: vec![] };
        // the circuit at the temperature of the point, when the temperature is swept
        let mut there: Option<Box<Engine>> = None;
        for ov in &outer_vals {
            let mut prev: Option<Vec<f64>> = None;
            for (k, v) in iv.iter().enumerate() {
                let temp = if kinds[0] == Swept::Temperature {
                    Some(*v)
                } else {
                    (kinds.get(1) == Some(&Swept::Temperature) && k == 0).then_some(*ov)
                };
                if let Some(temp) = temp {
                    let next = self.at_temperature(temp, there.as_deref().unwrap_or(self))?;
                    self.keep_warnings(there.take());
                    there = Some(Box::new(next));
                }
                let e = match &mut there {
                    Some(e) => &mut **e,
                    None => &mut *self,
                };
                if let Some(s) = sweeps.get(1).filter(|_| k == 0 || temp.is_some()) {
                    e.sweep_to(s, kinds[1], *ov)?;
                }
                e.sweep_to(inner, kinds[0], *v)?;
                let x = match e.next_point(prev.take(), temp.is_some()) {
                    Ok(x) => x,
                    Err(e) => {
                        let at = match sweeps.get(1) {
                            Some(s) => format!("{} = {v} ({} = {ov})", inner.source, s.source),
                            None => format!("{} = {v}", inner.source),
                        };
                        bail!("the DC sweep stopped at {at}, after {} of {} points: {e}", out.x.len(), iv.len() * outer_vals.len());
                    }
                };
                e.accept_switches(&x);
                prev = Some(x.clone());
                out.values.push(*v);
                if let Some((_, vals)) = &mut out.outer {
                    vals.push(*ov);
                }
                out.x.push(x);
            }
        }
        self.keep_warnings(there);
        Ok(out)
    }

    /// The solution of the next point of a DC sweep, from the one `before`.
    /// `other`: this engine has not solved that point, the devices limit
    /// their steps from it all the same.
    fn next_point(&mut self, before: Option<Vec<f64>>, other: bool) -> Result<Vec<f64>> {
        let o = self.ckt.options.clone();
        // continuation from the previous point (a step that takes a device from between the sources
        // to far outside them is not one: the search of an operating point then judges, see `find_op`)
        let near = before.and_then(|before| {
            if other {
                self.restart_at(&before, &Load::dc(o.gmin));
            }
            let mut x = before.clone();
            self.newton(&mut x, Load::dc(o.gmin), o.itl2).ok()?;
            (self.outside(&x).is_none() || self.outside(&before).is_some()).then_some(x)
        });
        match near {
            Some(x) => {
                self.note_rest(false);
                Ok(x)
            }
            None => Ok(self.op()?.x),
        }
    }

    /// Take over what the analysis of the same circuit at another temperature found worth telling.
    fn keep_warnings(&mut self, other: Option<Box<Engine>>) {
        for w in other.into_iter().flat_map(|e| e.warnings) {
            if !self.warnings.contains(&w) {
                self.warnings.push(w);
            }
        }
    }

    /// Small-signal frequency response around the operating point.
    pub fn ac(&mut self, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<AcResult> {
        if self.one_by_one() {
            return self.ac_one_by_one(ac_points(kind, points, fstart, fstop)?);
        }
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
        self.tran_keeping(tstep, tstop, tstart, tmax, uic, None)
    }

    /// The unknowns that the `.save` lines of the netlist name, for the
    /// result of a transient: `v(node)`, or the node alone, and `v(a,b)` for
    /// both nodes, `i(name)` or `name#branch` for the current of an element
    /// that has one of its own. `None`, for all of them, without a `.save`
    /// line, with `.save all`, and where no line names one. With a warning
    /// about the names that are no unknown.
    pub(crate) fn saved(&self) -> (Option<Vec<usize>>, Option<String>) {
        let saves = &self.ckt.saves;
        if saves.is_empty() || saves.iter().any(|s| s == "all") {
            return (None, None);
        }
        let (mut kept, mut missing) = (vec![], vec![]);
        for item in saves {
            let within = |start: &str| item.strip_prefix(start).and_then(|s| s.strip_suffix(')'));
            let names: Vec<String> = match (within("v("), item.strip_suffix("#branch")) {
                (Some(nodes), _) => nodes.split(',').filter(|n| self.ckt.find_node(n) != Some(0)).map(|n| format!("v({n})")).collect(),
                (_, Some(name)) => vec![format!("i({name})")],
                _ if within("i(").is_some() => vec![item.clone()],
                _ => vec![format!("v({item})")],
            };
            for name in names {
                match self.unknown(&name) {
                    Some(i) => kept.push(i),
                    None => missing.push(item.clone()),
                }
            }
        }
        kept.sort_unstable();
        kept.dedup();
        let all = if kept.is_empty() { "; every signal is kept" } else { "" };
        let warning = (!missing.is_empty()).then(|| format!(".save: a transient has the voltages of the nodes and the currents of voltage sources and inductors; {} is not among them{all}", missing.join(", ")));
        ((!kept.is_empty()).then_some(kept), warning)
    }

    /// [`Engine::tran`] that keeps the unknowns `kept` only.
    fn tran_keeping(&mut self, tstep: f64, tstop: f64, tstart: f64, tmax: Option<f64>, uic: bool, kept: Option<Vec<usize>>) -> Result<TranResult> {
        if !(tstop > 0.0) || !(tstep > 0.0) {
            bail!("a transient analysis needs positive tstep and tstop");
        }
        self.landing = 1.0;
        let o = self.ckt.options.clone();
        // (the waveform parameters that the netlist leaves out take their defaults from tstep and tstop)
        self.source_defaults(Some((tstep, tstop)));
        let instant = INSTANT * tstep;
        let x = if uic {
            self.start_uic(instant)
        } else {
            let op = self.op_for(true)?;
            self.start_transient(&op.x, o.gmin);
            if !self.ckt.ics.is_empty() {
                // (the nodes of `.ic` are let go: the currents that held them now come from their charges)
                self.currents_at(&mut op.x.clone(), instant);
            }
            op.x
        };
        let r = self.integrate(tstep,tstop,tstart,tmax,x,kept);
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
                return self.integrate(step,stop,0.,Some(step),bias.to_vec(),None);
            }
        }
        bail!("device voltage limiting did not settle at the cached operating point")
    }

    fn integrate(&mut self, tstep:f64, tstop:f64, tstart:f64, tmax:Option<f64>, mut x:Vec<f64>, kept:Option<Vec<usize>>) -> Result<TranResult> {
        let o = self.ckt.options.clone();
        let hmax = tmax.unwrap_or_else(|| tstep.min((tstop - tstart) / 50.0)).min(tstop);
        let hmin = 1e-13 * tstop;
        self.coarse = hmax / (o.trtol * o.reltol);
        self.least = 0.1 * o.reltol;
        let mut bps = self.breakpoints(tstop);
        bps.push(tstop);
        let mut next_bp = 0usize;
        let row = |x: &[f64]| kept.as_ref().map_or_else(|| x.to_vec(), |kept| kept.iter().map(|i| x[*i]).collect());
        let mut res = TranResult { time: vec![], x: vec![], kept: kept.clone(), accepted: 0, rejected: 0, iterations: 0 };
        if tstart <= 0.0 {
            res.time.push(0.0);
            res.x.push(row(&x));
        }
        let mut t = 0.0;
        // (the first step follows a corner like any other: the sources begin to move)
        let first = bps.iter().copied().find(|b| *b > 0.0).unwrap_or(tstop);
        let mut h = (hmax / 10.0).min(tstep / 10.0).min(0.05 * first).max(hmin * 10.0);
        let mut trap = false;
        // the iterations a step may take, and the end of the last one that took them all: until the time has passed it the
        // steps get more (what is hard there need not become easier in a shorter step, which only stops before it)
        let mut iterations = o.itl4.max(10);
        let mut hard = 0.0;
        // the points at which the least step was too long, since the last step well above it
        let mut shortest = 0;
        // the length a step need not go below for its error
        let mut floor = 10.0 * hmin;
        let use_trap = o.method != "gear" && o.method != "euler";
        let delayed = self.has_delays();
        // a switch changed at the last point: the voltages jump within the step that follows it
        let mut jump = self.jumps.0 || self.jumps.1;
        // the step is taken again to end where a switch without hysteresis enters its transition: how far the
        // control went beyond that, and the step before it was cut
        let mut entry: Option<(f64, f64)> = None;
        // the point before the current one, with the step that led away from it
        let mut xprev: Option<(Vec<f64>, f64)> = None;
        let mut error = LocalError::from(self, &x, !jump);
        // the largest magnitude each voltage has had, and the largest of all (of a circuit with lines)
        let mut vmax: Vec<f64> = (0..self.n).map(|i| if self.judged[i] { x[i].abs() } else { 0.0 }).collect();
        let mut vglob = vmax.iter().copied().fold(0.0f64, f64::max);
        while t < tstop * (1.0 - 1e-12) {
            while next_bp < bps.len() && bps[next_bp] <= t * (1.0 + 1e-12) + 1e-300 {
                next_bp += 1;
            }
            let bp = bps.get(next_bp).copied().unwrap_or(tstop);
            h = h.min(hmax);
            // A step ends where the control of a switch without hysteresis enters its transition, and one where it
            // leaves it: the instant of the change is not left to where the steps happen to fall.
            let whole = entry.map_or(h, |(_, whole)| whole);
            let landing = self.transition.filter(|(at, _)| t + h > *at);
            if let Some((at, _)) = landing {
                h = (at - t).max(hmin * 10.0);
            }
            let mut at_bp = false;
            if t + h >= bp * (1.0 - 1e-12) || bp - (t + h) < 0.1 * h {
                h = bp - t;
                at_bp = true;
            }
            // predictor: linear extrapolation of the last two points
            let xp: Option<Vec<f64>> = xprev.as_ref().map(|(xo, ho)| (0..self.n).map(|i| x[i] + (x[i] - xo[i]) * h / ho).collect());
            let mut xn = xp.clone().unwrap_or_else(|| x.clone());
            let (rule, ld) = match &xprev {
                Some((_, before)) if o.method == "gear" || error.rings => (Rule::Gear, Load::gear(h, *before, t + h, o.gmin)),
                _ if trap => (Rule::Trap, Load::trap(h, t + h, o.gmin)),
                _ => (Rule::Euler, Load::euler(h, t + h, o.gmin)),
            };
            match self.newton(&mut xn, ld, iterations) {
                Err(e) => {
                    // (a step that is short already has not had the longer search yet: it gets it at the least step)
                    let searched = iterations >= ITERATIONS;
                    iterations = iterations.max(ITERATIONS);
                    hard = t + h;
                    entry = None;
                    res.rejected += 1;
                    h /= 8.0;
                    trap = false;
                    if h < hmin {
                        if searched {
                            bail!("transient analysis: the time step fell below {hmin:.3e} s at t = {t:.6e} s ({e})");
                        }
                        h = hmin;
                    }
                    continue;
                }
                Ok(it) => {
                    res.iterations += it;
                    if let Some((beyond, part)) = self.overshoot(&xn) {
                        if entry.is_none_or(|(before, _)| beyond < 0.5 * before) && h > 16.0 * hmin {
                            entry = Some((beyond, whole));
                            res.rejected += 1;
                            h *= part;
                            continue;
                        }
                        // (it jumps, in a step of any length)
                        entry = None;
                    }
                    // the step that would have met the tolerance of the local error, as a factor of this one
                    let (mut fit, mut own) = error.fit(self, &xn, &ld, h, rule).unwrap_or((2.0, true));
                    // A transmission line reads its past on straight lines between time points, an error of
                    // h^2 x'' / 8: in a circuit with one, the distance to the linear predictor also counts.
                    if let (true, Some(xp)) = (delayed, &xp) {
                        let floor = 0.01 * vglob;
                        let mut err = 0.0f64;
                        for i in 0..self.n {
                            if self.judged[i] {
                                let tol = o.reltol * xn[i].abs().max(xp[i].abs()).max(vmax[i]).max(floor) + o.vntol;
                                err = err.max((xn[i] - xp[i]).abs() / tol);
                            }
                        }
                        let line = 0.9 / (err / o.trtol).sqrt();
                        if line < fit {
                            (fit, own) = (line, false);
                        }
                    }
                    // A linear circuit whose factorisation takes much longer than a solve (a mesh, with one
                    // of faer's factorisations) keeps its matrix: the step only halves or doubles, with room
                    // between the two, and steps of equal length share one factorisation.
                    let keep = self.linear && self.solver.in_use().is_general();
                    // (a step is taken again when it should have been markedly shorter: with the third
                    // derivative known, 0.6 of it, which is three times the error asked for)
                    if fit < if own && rule != Rule::Euler { 0.6 } else { 0.45 } && h > 1.6 * floor && !at_bp_forced(h, hmin) {
                        entry = None;
                        res.rejected += 1;
                        h *= if keep { if fit < 0.1125 { 0.25 } else { 0.5 } } else { fit.clamp(0.2, 0.7) };
                        continue;
                    }
                    self.accept(&xn);
                    error.accept();
                    res.accepted += 1;
                    t += h;
                    if t >= hard && it <= o.itl4.max(10) {
                        iterations = o.itl4.max(10);
                    }
                    for i in 0..self.n {
                        if self.judged[i] && xn[i].abs() > vmax[i] {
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
                        res.x.push(row(&xn));
                    }
                    xprev = Some((std::mem::replace(&mut x, xn), h));
                    let grow = fit;
                    // A step accepted for being the least there is does not lead to a shorter one: across a jump of
                    // the circuit a few pass, but where they do not end the errors are not those of the steps.
                    let least = if floor > 10.0 * hmin { floor.min(2.0 * h) } else { h.min(floor) };
                    if h > 100.0 * floor {
                        (shortest, floor) = (0, 10.0 * hmin);
                    } else if h <= floor && fit < 1.0 {
                        shortest += 1;
                        if shortest > SHORT && floor < 10.0 * LEAST * hmin {
                            (shortest, floor) = (0, 10.0 * floor);
                        }
                    }
                    if shortest > SHORTEST {
                        bail!("transient analysis: the time step fell below {least:.3e} s at t = {t:.6e} s (its error stays above the tolerance)");
                    }
                    h *= if !keep {
                        grow.clamp(0.3, 2.0)
                    } else if grow >= 3.0 {
                        2.0
                    } else if grow >= 1.0 {
                        1.0
                    } else {
                        0.5
                    };
                    h = h.max(least);
                    // (before the transition nothing has happened that asks for shorter steps)
                    let enters = !at_bp && matches!(landing, Some((_, false)));
                    if entry.take().is_some() || enters {
                        h = whole;
                    }
                    error.entered = enters;
                    if corner {
                        // restart with a short backward-Euler step (no smooth history crosses the corner)
                        trap = false;
                        let gap = bps.get(next_bp + at_bp as usize).copied().unwrap_or(tstop) - t;
                        h = h.min(0.05 * gap.max(hmin * 100.0)).min(hmax / 10.0).max(hmin * 10.0);
                        xprev = None;
                        if self.jumps.1 || error.impulse { error.forget() } else { error.corner() }
                    } else if jump || self.jumps.0 || error.impulse {
                        // the voltages before a jump say nothing about those after it
                        trap = false;
                        h = h.min(xprev.as_ref().unwrap().1);
                        xprev = None;
                        error.forget();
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

    /// Noise analysis: output density at the node pair, referred to the
    /// input source, with the contribution of every device.
    #[allow(clippy::too_many_arguments)]
    pub fn noise(&mut self, out: usize, reference: usize, input: &str, kind: SweepKind, points: usize, fstart: f64, fstop: f64) -> Result<NoiseResult> {
        if self.one_by_one() {
            return self.noise_one_by_one(out, reference, input, sweep_points(kind, points, fstart, fstop)?);
        }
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
        r.contributions.extend(self.block_noise(0.0).into_iter().map(|([name, kind], ..)| (name.to_string(), kind.to_string(), vec![])));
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
        r.integrate();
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
        if self.ckt.devices.iter().any(|d| matches!(d.kind, Kind::Tline { .. } | Kind::Line { .. } | Kind::Nport { .. })) {
            bail!("a pole-zero analysis needs a circuit of lumped elements: a transmission line or an S-parameter block has no finite set of poles");
        }
        self.refuse_hertz("a pole-zero analysis")?;
        let op = self.op()?;
        let di = self.ckt.find_device(input).ok_or_else(|| anyhow!("pz: no source named {input:?}"))?;
        let n = self.n;
        let mut solver = self.complex_solver();
        // G is the matrix at zero frequency, C the imaginary part at one radian per second
        let _ = self.load_in_time(&op.x, 0.0, &mut solver);
        let g: Vec<f64> = solver.values.iter().map(|v| v.re).collect();
        let _ = self.load_in_time(&op.x, 1.0, &mut solver);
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
        if let Some((kind, points, fstart, fstop)) = ac.filter(|_| self.one_by_one()) {
            return self.sens_one_by_one(output, sweep_points(kind, points, fstart, fstop)?);
        }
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
        let of_element = |di: usize| -> Result<Vec<_>> {
            // (formulas, blocks and cryogenic cards have none; the element that stands for them has a value)
            if matches!(ckt.devices[di].kind, Kind::CryoEkv { .. } | Kind::Behav { .. } | Kind::Nport { .. }) {
                return Ok(vec![]);
            }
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
        };
        r.parameters = on_own_threads(|| (0..ckt.devices.len()).into_par_iter().map(of_element).collect::<Result<Vec<_>>>())?.into_iter().flatten().collect();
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
                Analysis::Tran { tstep, tstop, tstart, tmax, uic } => {
                    let (mut kept, warning) = self.saved();
                    self.warnings.extend(warning);
                    // the statements evaluated on the result see what they name, saved or not
                    if let Some(kept) = &mut kept {
                        kept.extend(self.ckt.statements.signals("tran").iter().filter_map(|name| self.unknown(name)));
                        kept.sort_unstable();
                        kept.dedup();
                    }
                    Outcome::Tran(self.tran_keeping(tstep, tstop, tstart, tmax, uic, kept)?)
                }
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
fn block_density(rows: &[usize], w: &[Complex64], a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let n = rows.len();
    (0..n * n).map(|k| a[rows[k / n]] * w[k] * b[rows[k % n]].conj()).sum()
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
        // (of one conductor; zero stays zero)
        Kind::Line { r, l, g, c, len, .. } if r.len() == 1 => {
            let own = [("_r", &mut r[0]), ("_l", &mut l[0]), ("_g", &mut g[0]), ("_c", &mut c[0]), ("_len", len)];
            own.into_iter().filter(|(_, x)| **x != 0.0).map(|(n, x)| (n.to_string(), x)).collect()
        }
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
            v.extend(named!(":", model, is bf nf vaf ikf ise ne br nr var ikr isc nc nk rb rbm irb re rc cje vje mje tf xtf vtf itf ptf cjc vjc mjc xcjc tr cjs vjs mjs iss ns xtb eg xti fc kf af tnom));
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
        Kind::CryoEkv { .. } | Kind::Behav { .. } | Kind::Line { .. } | Kind::Nport { .. } => vec![],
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
            Kind::Line { ports, .. } => ports.iter_mut().flat_map(|(p, n)| [p, n]).for_each(&mut node),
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
    fn a_string_of_diodes_without_junction_capacitance_turns_off_at_any_tolerance() {
        // the charge of a transit time runs out in no time, and the voltages between the diodes jump
        let net = |reltol: f64, rs: f64, diode: &str| format!("string\nV1 in 0 pulse(0 4 1n 1n 1n 20n 40n)\nVc 5 0 5\nR1 in a 50\nC1 a 0 5p\nR5 1 5 7.5k\nD1 1 a dm\nD2 1 3 dm\nD3 3 2 dm\nD4 2 0 dm\n.model dm d tt=0.75n rs={rs} {diode}\n.options reltol={reltol}\n");
        let run = |reltol: f64, diode: &str| {
            let mut e = engine(&net(reltol, 909.0, diode));
            let r = e.tran(1e-10, 60e-9, 0.0, None, false).unwrap();
            let k = e.unknown("v(1)").unwrap();
            [10e-9, 21.5e-9, 30e-9, 45e-9, 59e-9].map(|t| {
                let p = r.time.partition_point(|u| *u < t);
                r.x[p - 1][k] + (r.x[p][k] - r.x[p - 1][k]) * (t - r.time[p - 1]) / (r.time[p] - r.time[p - 1])
            })
        };
        let small = run(1e-6, "cjo=0.1f");
        for reltol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
            let v = run(reltol, "");
            assert!(v.iter().zip(&small).all(|(a, b)| (a - b).abs() < 2e-3), "{reltol:e}: {v:?} {small:?}");
        }
        // a step that is close to the shortest one when it first does not converge gets the longer search too: one
        // resistance in ten stopped without it, another one on every machine
        for reltol in [1e-5, 1e-6, 1e-7] {
            for rs in (0..24).map(|k| 890.0 + 2.0 * k as f64) {
                let r = engine(&net(reltol, rs, "")).tran(1e-10, 60e-9, 0.0, None, false);
                assert!(r.is_ok(), "{reltol:e}, {rs} ohm: {}", r.err().unwrap());
            }
        }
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

    /// A gate that is driven within 100 ps through a source follower. The current of its capacitances follows
    /// all voltages of the transistor also through the capacitances themselves, `dC/dv dv/dt`, and at such an
    /// edge that part is larger than the rest: left out of the matrix it keeps the iterations from converging
    /// with any time step (ngspice 45.2 stops at 1.016 ns, "Timestep too small", as this program did).
    ///
    /// The expected voltages are those of the equation of the output,
    /// `v / R = i_ds + 2 C_gs d(vg - v)/dt`, integrated on its own with backward Euler in 20 000 and 40 000
    /// steps over the edge and extrapolated to none, and after the edge `v / R = beta/2 (5 - v - von(v))^2`.
    #[test]
    fn a_fast_edge_at_the_gate_of_a_follower() {
        for (options, tol) in [("", 5e-3), (".options reltol=1e-5 vntol=1e-9 abstol=1e-14\n", 3e-4)] {
            let mut e = engine(&format!(
                "edge\nVDD vdd 0 5\nVG g 0 pwl(0 0 1n 0 1.05n 2.5 1.1n 5)\nM1 vdd g s 0 mn w=100u l=2u\nRS s 0 1k\n\
                 .model mn nmos (level=1 vto=1.2 tox=31.5n gamma=1.7 phi=0.8)\n{options}"
            ));
            let r = e.tran(0.1e-9, 3e-9, 0.0, None, false).unwrap();
            let out = e.unknown("v(s)").unwrap();
            for (t, want) in [(1.05e-9, 0.895715), (1.1e-9, 2.364394), (3e-9, 1.654274)] {
                let k = r.time.iter().position(|x| (x - t).abs() < 1e-15).unwrap();
                assert!((r.x[k][out] / want - 1.0).abs() < tol, "{options}v(s) = {} V at {t} s, expected {want} V", r.x[k][out]);
            }
        }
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

    /// The largest deviation of the unknown `name` from `exact` over the time points of a transient.
    fn deviation(e: &Engine, r: &TranResult, name: &str, exact: impl Fn(f64) -> f64) -> f64 {
        let k = e.unknown(name).unwrap();
        r.time.iter().zip(&r.x).map(|(t, x)| (x[k] - exact(*t)).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn a_tank_keeps_its_energy_and_its_phase() {
        // 1 mH and 1 uF released from 1 V: v = cos(w t) - Z i(0) sin(w t), Z^2 = L/C, and the energy v^2 + Z^2 i^2
        // stays. The steps are free up to half a period: a first step nobody checks would take 6 % of the energy.
        let w = 1.0 / (1e-3f64 * 1e-6).sqrt();
        let period = std::f64::consts::TAU / w;
        let run = |reltol: f64, start: f64| {
            let mut e = engine(&format!("tank\nL1 a 0 1m ic={start}\nC1 a 0 1u ic=1\n.options reltol={reltol:e}\n"));
            let r = e.tran(period / 2.0, 20.0 * period, 0.0, None, true).unwrap();
            let (a, i) = (e.unknown("v(a)").unwrap(), e.unknown("i(l1)").unwrap());
            let energy = 1.0 + 1e3 * start * start;
            let lost = r.x.iter().map(|x| ((x[a] * x[a] + 1e3 * x[i] * x[i]) / energy - 1.0).abs()).fold(0.0, f64::max);
            (lost, deviation(&e, &r, "v(a)", |t| (w * t).cos() - 1e3f64.sqrt() * start * (w * t).sin()), r.time.len())
        };
        for start in [0.0, 10e-3, -0.3] {
            let (lost, tight) = (run(1e-3, start).0, run(1e-6, start).0);
            assert!(lost < 1e-5 && tight < 1e-5, "{start} A: energy lost: {lost:e} at the default tolerance, {tight:e} at 1e-6");
        }
        let (_, late, points) = run(1e-6, 0.0);
        // A step of the angle x is late by x^3 / 12 and leaves an error of that size: an error of trtol reltol
        // allows x = 0.044, and 126 rad with such steps end x^2 / 12 of them late, 0.020 (and take 2900 steps).
        assert!(late < 0.025 && points < 3500, "{late} off after 20 periods, {points} points");
    }

    #[test]
    fn a_pulse_on_a_ladder_of_coils_and_capacitors() {
        // N capacitors in a chain of coils, shorted at both ends: the voltages are the sum of the modes
        // sin(pi k j / (N+1)) cos(w_k t) with w_k = 2 / sqrt(LC) sin(pi k / (2 (N+1))).
        const N: usize = 50;
        let (l, c, pi) = (1e-9f64, 0.4e-12f64, std::f64::consts::PI);
        let start = |j: usize| (-((j as f64 - 15.0) / 4.0).powi(2)).exp();
        let mode = |k: usize, j: usize| (pi * (k * j) as f64 / (N + 1) as f64).sin();
        let mut net = String::from("ladder\n.options reltol=1e-6\n");
        for j in 1..=N {
            net += &format!("C{j} n{j} 0 {c:e} ic={:e}\nL{j} {} n{j} {l:e}\n", start(j), if j == 1 { "0".into() } else { format!("n{}", j - 1) });
        }
        let mut e = engine(&format!("{net}Lend n{N} 0 {l:e}\n"));
        let r = e.tran(10e-12, 4e-9, 0.0, None, true).unwrap();
        for j in [10, 25, 40] {
            let modes: Vec<(f64, f64)> = (1..=N)
                .map(|k| {
                    let size = 2.0 / (N + 1) as f64 * (1..=N).map(|i| start(i) * mode(k, i)).sum::<f64>();
                    (size * mode(k, j), 2.0 / (l * c).sqrt() * (pi * k as f64 / (2 * (N + 1)) as f64).sin())
                })
                .collect();
            let off = deviation(&e, &r, &format!("v(n{j})"), |t| modes.iter().map(|(a, w)| a * (w * t).cos()).sum());
            assert!(off < 6e-3, "v(n{j}) is {off} V from the exact response");
        }
    }

    #[test]
    fn a_ring_down_does_not_depend_on_its_size_or_its_neighbours() {
        // 1 nF discharges through 10 uH and 20 ohm (Q = 5). The error of a second-order method with steps from
        // its local error falls with the tolerance to the power 2/3, whatever the size of the signal (well
        // above `vntol` and `abstol`), and whatever else the netlist holds.
        let (l, c, r) = (10e-6, 1e-9, 20.0f64);
        let (alpha, w0) = (r / (2.0 * l), 1.0 / (l * c).sqrt());
        let wd = (w0 * w0 - alpha * alpha).sqrt();
        let stop = 10.0 * std::f64::consts::TAU / w0;
        let run = |start: f64, reltol: f64, more: &str| {
            let mut e = engine(&format!("rlc\nC1 a 0 1n ic={start}\nL1 a b 10u\nR1 b 0 20\n{more}.options reltol={reltol:e} vntol=1n abstol=1p\n"));
            let r = e.tran(stop / 1e5, stop, 0.0, Some(stop / 50.0), true).unwrap();
            deviation(&e, &r, "v(a)", |t| start * (-alpha * t).exp() * ((wd * t).cos() + alpha / wd * (wd * t).sin())) / start
        };
        let (coarse, fine) = (run(1.0, 1e-4, ""), run(1.0, 1e-6, ""));
        assert!(coarse < 0.025 && fine < 1.2e-3 && coarse / fine < 30.0, "{coarse:e} and {fine:e} of the initial voltage");
        for reltol in [1e-3, 1e-5] {
            let (large, small) = (run(1.0, reltol, ""), run(1e-3, reltol, ""));
            assert!((small / large - 1.0).abs() < 0.25, "{small:e} at 1 mV, {large:e} at 1 V");
            assert!((run(1e-3, reltol, "V5 supply 0 5\nR5 supply 0 1k\n") / small - 1.0).abs() < 1e-6, "a supply changes the error");
        }
    }

    #[test]
    fn the_steps_after_the_corners_of_a_source_are_checked() {
        // A waveform of straight lines into an RC of 1 ns: with the slope m the output is
        // a + m (d - tau) + (v - a + m tau) exp(-d / tau) at d after a corner where the input is a and the output v.
        let corners = [(0.0, 0.0), (1e-9, 0.0), (2e-9, 1.0), (4e-9, 1.0), (4.5e-9, -0.4), (9e-9, 0.6), (15e-9, 0.6), (15.1e-9, 0.0), (30e-9, 0.0)];
        let tau = 1e-9;
        let exact = |t: f64| {
            let mut v = 0.0;
            for s in corners.windows(2) {
                let ((t0, a), (t1, b)) = (s[0], s[1]);
                if t > t0 {
                    let (d, m) = (t.min(t1) - t0, (b - a) / (t1 - t0));
                    v = a + m * (d - tau) + (v - a + m * tau) * (-d / tau).exp();
                }
            }
            v
        };
        let wave: String = corners.iter().map(|(t, v)| format!(" {t:e} {v}")).collect();
        for (reltol, bound) in [(1e-3, 0.01), (1e-6, 2e-4)] {
            let mut e = engine(&format!("corners\nV1 in 0 pwl({wave})\nR1 in out 1k\nC1 out 0 1p\n.options reltol={reltol:e}\n"));
            let r = e.tran(1e-9, 30e-9, 0.0, None, false).unwrap();
            let off = deviation(&e, &r, "v(out)", exact);
            assert!(off < bound, "{off} V at reltol = {reltol:e}");
        }
        // a ramp that ends within the first step: 1 V in 1 us into an RC of 1 us, 1/e at its end
        let mut e = engine("ramp\nV1 in 0 pwl(0 0 1u 1)\nR1 in a 1k\nC1 a 0 1n\n");
        let r = e.tran(1e-3, 20e-3, 0.0, None, false).unwrap();
        let end = at(&r, e.unknown("v(a)").unwrap(), 1e-6);
        assert!((end - (-1f64).exp()).abs() < 2e-3, "{end} V at the end of the ramp");
    }

    #[test]
    fn the_voltage_of_a_coil_jumps_with_the_slope_of_a_current_source() {
        // Coils that carry the current of a source, 0 to 5 A and back in 1 ms each: the voltage across them is L dI/dt,
        // 50 V, 0 and -50 V, from one instant to the next, and no time step makes that jump small. With coupled coils
        // one after the other it is (L1 + L2 + 2 M) dI/dt. (ngspice 45.2: 160 points with `.tran 0.1m 12m` for the first.)
        for (body, l) in [("L1 a 0 10m\n", 10e-3), ("R0 a b 1m\nL1 b 0 10m\n", 10e-3), ("L1 a c 4m\nR0 c b 1\nL2 b 0 1m\nK1 L1 L2 0.5\n", 7e-3)] {
            for options in ["", ".options method=gear\n", ".options reltol=1e-6\n"] {
                let mut e = engine(&format!("coil\nI1 0 a pulse(0 5 1m 1m 1m 5m 20m)\n{body}{options}"));
                let r = e.tran(0.1e-3, 12e-3, 0.0, None, false).unwrap_or_else(|why| panic!("{body}{options}: {why}"));
                assert!(r.time.len() < 200, "{body}{options}: {} points", r.time.len());
                let a = e.unknown("v(a)").unwrap();
                let series = if body.contains("R0 c b 1\n") { 1.0 } else if body.contains("R0") { 1e-3 } else { 0.0 };
                for (t, x) in r.time.iter().zip(&r.x) {
                    let (current, slope) = match *t {
                        t if t <= 1e-3 * (1.0 + 1e-9) => (0.0, 0.0),
                        t if t <= 2e-3 * (1.0 + 1e-9) => (5e3 * (t - 1e-3), 5e3),
                        t if t <= 7e-3 * (1.0 + 1e-9) => (5.0, 0.0),
                        t if t <= 8e-3 * (1.0 + 1e-9) => (5.0 - 5e3 * (t - 7e-3), -5e3),
                        _ => (0.0, 0.0),
                    };
                    let exact = l * slope + series * current;
                    assert!((x[a] - exact).abs() < 1e-6 * 50.0, "{body}{options}: {} V at {t} s, exact {exact} V", x[a]);
                }
            }
        }
    }

    #[test]
    fn a_coil_beside_a_large_capacitor_starts_from_rest() {
        // The flux of L2 grows as t^2 at first: half of it is the error of the first step, in a step of any length.
        // Judged by the flux at the point before, none, the steps went down to where a conductance of 1 mS vanishes
        // beside that of 150 uF. The ramp is 14 A in 25 us: v(b) = 200 uH * 0.56 A/us = 112 V.
        // (ngspice 45.2 stops: "Timestep too small".)
        for (options, points) in [("", 250), (".options reltol=1e-5\n", 400)] {
            let mut e = engine(&format!("rest\nI1 0 a pulse(0 14 0 25u 25u 500u 1.1m)\nR1 a b 1k\nC1 a c 150u\nL2 c b 20u\nL1 b 0 200u\n{options}"));
            let r = e.tran(25e-6, 2.5e-3, 0.0, None, false).unwrap();
            assert!(r.time.len() < points, "{options}: {} points", r.time.len());
            let (b, l2) = (e.unknown("v(b)").unwrap(), e.unknown("i(l2)").unwrap());
            assert!((at(&r, b, 20e-6) - 112.0).abs() < 1e-3, "{options}: {} V on the ramp", at(&r, b, 20e-6));
            // (all of the current, but for the 1 kOhm: L2 di/dt over it, 11.2 mA)
            assert!((at(&r, l2, 20e-6) - (0.56 * 20.0 - 11.2e-3)).abs() < 1e-3, "{options}: {} A on the ramp", at(&r, l2, 20e-6));
        }
    }

    #[test]
    fn a_step_across_an_impulse_does_not_shrink_to_nothing() {
        // The voltage of L1 sets the current of L2: it jumps with every corner of the source, and the voltage of L2
        // is an impulse, larger the shorter the step. The steps went down to 1e-100 s, points at the same time.
        // On the ramp the current of L2 is 0.4 mS * 5 nH * 0.4 A/ns = 0.8 mA. (ngspice 45.2: 138 points for the first.)
        for options in ["", ".options reltol=1e-5\n", ".options method=gear\n"] {
            let mut e = engine(&format!("impulse\nI1 0 a pulse(4 8 10n 10n 10n 50n 200n)\nL1 a 0 5n\nG1 0 b a 0 0.4m\nL2 b 0 160n\n{options}"));
            let r = e.tran(2e-9, 200e-9, 0.0, None, false).unwrap_or_else(|why| panic!("{options}: {why}"));
            assert!(r.time.len() < 600 && r.time.windows(2).all(|t| t[1] > t[0]), "{options}: {} points", r.time.len());
            let i = e.unknown("i(l2)").unwrap();
            for (t, exact) in [(5e-9, 0.0), (15e-9, 0.8e-3), (50e-9, 0.0), (75e-9, -0.8e-3), (150e-9, 0.0)] {
                assert!((at(&r, i, t) - exact).abs() < 1e-3 * 0.8e-3, "{options}: {} A at {t} s, exact {exact} A", at(&r, i, t));
            }
        }
    }

    #[test]
    fn voltages_that_ring_go_back_to_their_value() {
        // A source drives its current through three coils, one of them beside a diode without a junction capacitance:
        // no charge holds the voltages between them, and the trapezoidal rule lets them ring from step to step. The
        // step that ends it takes them back to where they belong, and is no worse for that. v(a) = -L1 dI/dt.
        // (ngspice 45.2, which does not judge voltages: 114 points.)
        for l3 in ["0.5u", "0.7u", "0.8u"] {
            let mut e = engine(&format!(
                "coils\nI1 c d sin(0.2 0.4 190k)\nR0 d 0 600\nL1 0 a 0.24u\nL2 a b 0.12u\nL3 c b {l3}\nD1 b c dm\n.model dm d(is=1e-9 n=1.5)\n.options reltol=1e-5\n"
            ));
            let r = e.tran(0.1e-6, 10e-6, 0.0, None, false).unwrap_or_else(|why| panic!("{l3}: {why}"));
            assert!(r.time.len() < 700, "{l3}: {} points", r.time.len());
            let (a, w) = (e.unknown("v(a)").unwrap(), std::f64::consts::TAU * 190e3);
            let off = r.time.iter().zip(&r.x).skip(2).map(|(t, x)| (x[a] + 0.24e-6 * 0.4 * w * (w * t).cos()).abs()).fold(0.0, f64::max);
            assert!(off < 1e-3, "{l3}: v(a) is {off} V off");
        }
    }

    #[test]
    fn a_floating_gate_keeps_its_charge() {
        // A gate driven through a capacitor only, by a sine: after every whole cycle its charge is what it was,
        // and so is its voltage, whatever the law of the charge on it. 1000 cycles; the leak of 1e15 ohm
        // moves it by 3 uV.
        let models = ".model n nmos (level=1 vto=0.7 kp=110u tox=20n capmod=1 cgso=2e-10 cgdo=2e-10)\n";
        for device in ["Vd d 0 sin(0 1 1meg)\nB1 g 0 Q = 10f*v(g) + 4f*v(g)**3 + 3f*v(g)*v(d)\n", "Vd d 0 0.1\nM1 d g 0 0 n w=10u l=1u\n", "Vd d 0 -0.5\nM1 d g 0 0 n w=10u l=1u\n"] {
            let mut e = engine(&format!("gate\nVs s 0 sin(0 2 1meg)\nCs s g 20f\nRl g 0 1e15\n{device}{models}"));
            let r = e.tran(20e-9, 1e-3, 0.0, None, false).unwrap();
            let left = r.x.last().unwrap()[e.unknown("v(g)").unwrap()];
            assert!(left.abs() < 1e-5, "{left:e} V after 1000 cycles\n{device}");
        }
    }

    #[test]
    fn capacitors_between_open_switches() {
        // The plates of C1 hang on the off conductances of the switches: their common voltage is known to
        // `eps (C/h) / g` only, and at 1e-12 S it moves by volts from step to step. No charge depends on it.
        // C1 charges to vin - vout and discharges into the output in turn. With all transfers complete
        // (20 ns against 478 ns), nothing but the output current moves the 1 uF in between; ngspice 45.2
        // (`ngspice -b` with `.options reltol=1e-6` and `.tran 10n 4u`) ends at 0.3453078 V with roff=1e9.
        let net = "converter\nVin in 0 5\nVp1 p1 0 pulse(0 1 9n 2n 2n 478n 1u)\nVp2 p2 0 pulse(0 1 509n 2n 2n 478n 1u)\n\
                   S1 in a p1 0 sw\nS2 b out p1 0 sw\nS3 a out p2 0 sw\nS4 b 0 p2 0 sw\nC1 a b 10n\nCo out 0 1u\nRl out 0 250\n";
        for (roff, tight) in [("1e9", false), ("1e9", true), ("1e12", false), ("1e12", true)] {
            let options = if tight { ".options reltol=1e-6\n" } else { "" };
            let mut e = engine(&format!("{net}.model sw sw (ron=1 roff={roff} vt=0.5 vh=0.1)\n{options}"));
            let r = e.tran(1e-8, 4e-6, 0.0, None, false).unwrap_or_else(|why| panic!("roff={roff} {options}: {why}"));
            let out = r.x.last().unwrap()[e.unknown("v(out)").unwrap()];
            assert!((out / 0.3453078 - 1.0).abs() < 1e-5, "roff={roff} {options}: {out} V");
            assert!(r.accepted < 1500, "roff={roff} {options}: {} points", r.accepted);
        }
    }

    #[test]
    fn a_switch_without_hysteresis_changes_on_time() {
        // A sine of 100 kHz holds the switch closed while it is above 0.3 V: C1 charges for
        // (pi - 2 asin 0.3) / (2 pi 100 kHz) = 4.03008 us through 1001 ohm. The steps are up to 0.1 us long;
        // the transition of 2 mV takes 3.4 ns.
        let mut e = engine("switch\nVc c 0 sin(0 1 100k)\nV1 1 0 10\nS1 1 2 c 0 sw\nR1 2 3 1k\nC1 3 0 1u\n.ic v(3)=0\n.model sw sw (ron=1 roff=1e12 vt=0.3 vh=0)\n");
        let r = e.tran(1e-7, 1e-5, 0.0, None, false).unwrap();
        let on = (std::f64::consts::PI - 2.0 * 0.3f64.asin()) / (2.0 * std::f64::consts::PI * 1e5);
        let exact = 10.0 * (1.0 - (-on / (1001.0 * 1e-6)).exp());
        let got = r.x.last().unwrap()[e.unknown("v(3)").unwrap()];
        assert!((got / exact - 1.0).abs() < 1e-3, "{got} V, {exact} V expected");
        assert!(r.accepted < 130, "{} points", r.accepted);
    }

    #[test]
    fn a_circuit_at_rest_takes_long_steps() {
        // 10 A in a diode at a node of 48 V: the rounding of 48 V moves the current by far more than `abstol`.
        let mut e = engine("rest\nVdd vdd 0 48\nI1 vdd d 10\nD1 d vdd dfw\n.model dfw d (is=1e-12 n=1)\nCds d 0 3n\n");
        let r = e.tran(10e-12, 10e-9, 0.0, Some(50e-12), false).unwrap();
        assert!(r.accepted < 250, "{} points for 200 of the longest steps", r.accepted);
        // vt ln(1 + 10 A / is) above the supply
        let vd = K_OVER_Q * 300.15 * (1.0 + 10.0 / 1e-12f64).ln();
        assert!((r.x.last().unwrap()[e.unknown("v(d)").unwrap()] - 48.0 - vd).abs() < 1e-6);
    }

    #[test]
    fn a_coil_that_has_given_its_current_away() {
        // 100 uH with 1 A drives a near-ideal diode into 15 V from 5 V: the current falls by 0.1 A/us and
        // ends after 10 us; then the node between them is at the 5 V of the source, held through the off
        // resistance alone (a mode of 0.1 ps, about which the trapezoidal rule rings).
        for reltol in [1e-3, 1e-6] {
            let mut e = engine(&format!("idle\nVin in 0 5\nL1 in sw 100u ic=1\nD1 sw out d\nVo out 0 15\nRo sw 0 1e9\n.model d d (is=1e-14 n=0.01)\n.options reltol={reltol:e}\n"));
            let r = e.tran(50e-9, 30e-6, 0.0, None, true).unwrap();
            let (sw, i) = (e.unknown("v(sw)").unwrap(), e.unknown("i(l1)").unwrap());
            // (the diode drops n vt ln(i/is), 8 mV)
            assert!((at(&r, i, 5e-6) - 0.5).abs() < 1e-3);
            for (t, x) in r.time.iter().zip(&r.x).filter(|(t, _)| **t > 10.5e-6) {
                assert!((x[sw] - 5.0).abs() < 1e-3 && x[i].abs() < 1e-7, "v(sw) = {} V, {} A at {t} s, reltol = {reltol:e}", x[sw], x[i]);
            }
            // (some of them where the voltage of the node falls, more of them the tighter the tolerance)
            assert!(r.accepted < 800, "{} points for 600 steps of the print interval", r.accepted);
        }
    }

    #[test]
    fn a_node_without_a_charge_changes_on_time() {
        // Two conductances of the gate voltage take the coil to 12 V where the gate is above 0.3 V, and to
        // ground below, within a tenth of its edges of 20 ns: for 3.313 us + 2 * 0.7 * 20 ns. No charge hangs
        // on the node between them, and the flux of one step across an edge is within the tolerance of the
        // coil's. The current after the pulse is 12 V times that time over 22 mH (the conductances of 100 S
        // take 1e-6 of it).
        let mut e = engine(
            "legs\nVin in 0 12\nVg g 0 pulse(0 1 1u 20n 20n 3.313u 1)\nB1 in sw i=v(in,sw)*(1n+100/(1+exp((0.3-v(g))/5m)))\n\
             B2 sw 0 i=v(sw)*(1n+100/(1+exp((v(g)-0.3)/5m)))\nL1 sw 0 22m\n",
        );
        let i = e.unknown("i(l1)").unwrap();
        for (method, least) in [("trap", 1e-5), ("gear", 1e-4)] {
            e.ckt.options.method = method.into();
            let r = e.tran(0.2e-6, 6e-6, 0.0, None, false).unwrap();
            let (got, exact) = (r.x.last().unwrap()[i], 12.0 * (3.313e-6 + 1.4 * 20e-9) / 22e-3);
            assert!((got / exact - 1.0).abs() < least, "{method}: {got} A, {exact} A expected");
        }
    }

    #[test]
    fn transients_that_tight_tolerances_stopped() {
        // An inverter without a load: with lambda = 0 only gmin holds the output where both transistors are
        // saturated, at 0.9 V, and the ramp puts a time point there. Below it the currents
        // 100u (vx - 0.5)^2 = 200u ((1.3 - vx) d - d^2 / 2) are equal with d = 1.8 - v(out), and the two
        // transistors have the same strength: v(out) at 1.8 - vx is 1.8 less v(out) at vx.
        let mut e = engine(
            "inverter\nVdd vdd 0 1.8\nVi x 0 pwl(0 0 1n 0 1.1n 1.8)\nMp out x vdd vdd pm w=2u l=1u\nMn out x 0 0 nm w=1u l=1u\n\
             .model nm nmos level=1 vto=0.5 kp=200u gamma=0.4 phi=0.7\n.model pm pmos level=1 vto=-0.5 kp=100u gamma=0.4 phi=0.7\n.options reltol=1e-6\n",
        );
        let r = e.tran(0.01e-9, 10e-9, 0.0, None, false).unwrap();
        let (x, out) = (e.unknown("v(x)").unwrap(), e.unknown("v(out)").unwrap());
        let drop = |vx: f64| 1.3 - vx - ((1.3 - vx).powi(2) - (vx - 0.5).max(0.0).powi(2)).sqrt();
        for p in r.x.iter().filter(|p| (p[x] - 0.9).abs() > 1e-6) {
            let exact = if p[x] < 0.9 { 1.8 - drop(p[x]) } else { drop(1.8 - p[x]) };
            assert!((p[out] - exact).abs() < 1e-5, "{} V at {} V, exact {exact} V", p[out], p[x]);
        }

        // The same inverter behind a node that a transistor charges in 0.1 ns: its output jumps where the node passes
        // 0.9 V, and Newton's method takes some 20 iterations there, in a step of any length (the current at the edge
        // of saturation has a double root). Some of these stopped just before that instant, which ones is chance.
        for c in 10..=40 {
            for reltol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
                let mut e = engine(&format!(
                    "precharge\nVdd vdd 0 1.8\nVclk clk 0 pwl(0 1.8 1n 1.8 1.1n 0)\nMp x clk vdd vdd pm w=2u l=1u\nMf x clk 0 0 nm w=2u l=1u\nCx x 0 {c}f\n\
                     Mip out x vdd vdd pm w=2u l=1u\nMin out x 0 0 nm w=1u l=1u\n\
                     .model nm nmos level=1 vto=0.5 kp=200u gamma=0.4 phi=0.7\n.model pm pmos level=1 vto=-0.5 kp=100u gamma=0.4 phi=0.7\n.options reltol={reltol:e}\n"
                ));
                let r = e.tran(0.01e-9, 4e-9, 0.0, None, false).unwrap_or_else(|why| panic!("{c} fF, reltol={reltol:e}: {why}"));
                let (x, out) = (e.unknown("v(x)").unwrap(), e.unknown("v(out)").unwrap());
                assert!(r.time.len() < 900, "{c} fF, reltol={reltol:e}: {} points", r.time.len());
                for p in r.x.iter().filter(|p| (p[x] - 0.9).abs() > 1e-3) {
                    let exact = if p[x] < 0.9 { 1.8 - drop(p[x]) } else { drop(1.8 - p[x]) };
                    assert!((p[out] - exact).abs() < 1.8 * reltol + 1e-5, "{c} fF, reltol={reltol:e}: {} V at {} V, exact {exact} V", p[out], p[x]);
                }
            }
        }

        // A diode of diffusion charge alone, switched from 4.65 mA to -10 V behind 2 kohm. When the charge is
        // gone, 1e-19 F are left at the junction, and it swings to -10 V at once. The equation of the charge
        // q = tt is (exp(v/vt) - 1), q' = (v1 - v)/R - q/tt, has q = 0 63.249 ns after the edge of 1 ns began
        // (Runge-Kutta with steps of 1 and 0.25 ps). The trapezoidal rule then rings between 0 and -20 V, about
        // the right value: that has to end.
        let mut e = engine("storage\nV1 in 0 pwl(0 10 1u 10 1.001u -10 1.4u -10)\nR1 in a 2k\nD1 a 0 dm\n.model dm d (is=1e-14 n=1 tt=100n)\n");
        let r = e.tran(0.1e-9, 1.4e-6, 0.0, None, false).unwrap();
        let a = e.unknown("v(a)").unwrap();
        let off = r.time.iter().zip(&r.x).position(|(t, x)| *t > 1e-6 && x[a] < 0.0).unwrap();
        assert!((r.time[off] - 1.063249e-6).abs() < 0.11e-9, "the charge is gone at {} s", r.time[off]);
        for (t, x) in r.time.iter().zip(&r.x).skip(off + 3) {
            assert!((x[a] + 10.0).abs() < 0.01, "{} V at {t} s", x[a]);
        }

        // Eight inverters that switch together behind the inductances of their supply. When the outputs are
        // above the drooping supply the transistors reverse, and the supply node has their gate capacitances
        // alone. ngspice 45.2 (`.options reltol=1e-6`, `.tran 1p 2n`) has the peak of the ground at 0.63864 V.
        let mut bank = String::from(
            "bank\nVdd vdd 0 1.8\nLvdd vdd vp 0.5n\nRvdd vp vddc 0.2\nLgnd gp 0 0.5n\nRgnd gndc gp 0.2\nVin in 0 pwl(0 0 100p 0 300p 1.8)\n\
             .model nch nmos (level=1 vto=0.45 kp=200u lambda=0.05 tox=4n)\n.model pch pmos (level=1 vto=-0.45 kp=80u lambda=0.05 tox=4n)\n",
        );
        for k in 0..8 {
            bank += &format!("Mn{k} o{k} in gndc gndc nch w=40u l=0.18u\nMp{k} o{k} in vddc vddc pch w=100u l=0.18u\nC{k} o{k} 0 2p\n");
        }
        for (reltol, least) in [(1e-5, 1.13), (1e-6, 1.139)] {
            let mut e = engine(&format!("{bank}.options reltol={reltol:e}\n"));
            let r = e.tran(1e-12, 2e-9, 0.0, None, false).unwrap_or_else(|why| panic!("reltol={reltol:e}: {why}"));
            let (g, d) = (e.unknown("v(gndc)").unwrap(), e.unknown("v(vddc)").unwrap());
            let (peak, low) = r.x.iter().fold((0.0f64, 9.0f64), |(p, l), x| (p.max(x[g]), l.min(x[d])));
            assert!((peak - 0.63864).abs() < 1e-4 && (low - least).abs() < 0.015, "ground {peak} V, supply {low} V");
        }

        // Steps of up to 0.2 ps, and first of femtoseconds, with 0.1 uF at 1.8 V through 7 mohm: the charge there is
        // known to 3e-23 C or so, and the current of Vd to that charge over the step. Nothing happens: the source
        // puts 3e-19 C on the junction.
        let mut e = engine(
            "short\nV1 s 0 1.8\nR0 s n0 7m\nVd g 0 0\nCg g n0 124n\nD1 n3 g d\nI1 n3 0 sin(0 1m 1meg)\n\
             .model d d(is=1e-14 rs=0.19 cjo=0.3n)\n.options reltol=1e-5\n",
        );
        let r = e.tran(1e-13, 1e-11, 0.0, None, false).unwrap();
        assert!(r.time.len() < 120, "{} points", r.time.len());
        assert!(deviation(&e, &r, "v(n0)", |_| 1.8) < 1e-9);
    }

    #[test]
    fn a_transient_from_initial_conditions_starts_with_a_solution() {
        // Without an operating point the capacitors hold their charges and the sources have their values:
        // charge sharing gives v(a) = 2.5/2, the divider of 3 pF and 1 pF v(m) = 3/4, and at n 1 pF at 1 V
        // (its own `ic`) with 1 pF at the 0.6 V of `.ic` give 0.8 V. The coil sends its 10 mA through 1 kohm.
        // (ngspice 45.2 prints the same after its first step of 2 fs, `print v(a)[0] v(m)[0] v(n)[0] v(x)[0]`.)
        let mut e = engine(
            "start\nV1 1 0 1\nR1 1 2 1k\nC1 2 0 1u\nC2 a 0 20f ic=2.5\nC3 a 0 20f\nR3 a 0 1g\nC4 1 m 3p\nC5 m 0 1p\nR5 m 0 1meg\n\
             C6 n 0 1p ic=1\nC7 n 0 1p\nR7 n 0 1meg\nL1 x 0 1m ic=10m\nR8 x 0 1k\n.ic v(n)=0.6\n",
        );
        let r = e.tran(1e-9, 20e-9, 0.0, None, true).unwrap();
        // (the source: 1 mA into R1, and 3/4 pF times the slope of v(m), 0.75 V / 1 Mohm / 4 pF)
        for (name, exact) in [("v(1)", 1.0), ("v(2)", 0.0), ("v(a)", 1.25), ("v(m)", 0.75), ("v(n)", 0.8), ("v(x)", -10.0), ("i(l1)", 10e-3), ("i(v1)", -1e-3 - 0.75 * 0.75e-6)] {
            let start = r.x[0][e.unknown(name).unwrap()];
            assert!((start - exact).abs() < 1e-6 * f64::abs(exact) + 1e-9, "{name} = {start} at t = 0, exact {exact}");
        }
        // and they go on from there: v(n) falls with 1 Mohm and 2 pF
        let exact = |t: f64| 0.8 * (-t / 2e-6).exp();
        assert!(deviation(&e, &r, "v(n)", exact) < 1e-5);

        // A source follower with resistances at its drain and source, 10 fF and 1 kohm: its gate capacitances jump
        // with the voltages of the first instant, and the first step is as long as the others all the same. (ngspice
        // 45.2, `.options reltol=1e-6`, `tran 1p 300p 0 0.02p uic`: 0.4410647 V at 20 ps. At rest the square law
        // 1m/2 (1.4 - 1.001 v)^2 = v / 1k holds.)
        let mut e = engine(
            "follower\nV1 dd 0 1.8\nM1 dd dd o 0 m w=1u l=0.1u\nR1 o 0 1k\nC1 o 0 10f\n\
             .model m nmos(level=1 vto=0.4 kp=100u tox=2n rd=1 rs=1)\n.options reltol=1e-5\n",
        );
        let r = e.tran(1e-12, 300e-12, 0.0, Some(0.02e-12), true).unwrap();
        let o = e.unknown("v(o)").unwrap();
        let at = r.time.iter().position(|t| *t > 20e-12).unwrap();
        let (t, v) = ([r.time[at - 1], r.time[at]], [r.x[at - 1][o], r.x[at][o]]);
        let got = v[0] + (v[1] - v[0]) * (20e-12 - t[0]) / (t[1] - t[0]);
        assert!((got - 0.4410647).abs() < 2e-6, "{got} V at 20 ps");
        let b: f64 = 1.4 * 1.001 + 1.0;
        let rest = (b - (b * b - 1.4f64.powi(2) * 1.001f64.powi(2)).sqrt()) / 1.001f64.powi(2);
        assert!((r.x.last().unwrap()[o] - rest).abs() < 1e-7, "{} V at rest, exact {rest} V", r.x.last().unwrap()[o]);
    }

    #[test]
    fn a_wave_that_starts_with_the_transient_arrives_a_delay_later() {
        // The source is on when a transient without an operating point begins: half of it enters a matched
        // line at once and is at the other end 1 ns later.
        let mut e = engine("line\nV1 in 0 1\nR1 in a 50\nT1 a 0 b 0 z0=50 td=1n\nR2 b 0 50\n");
        let r = e.tran(10e-12, 3e-9, 0.0, None, true).unwrap();
        let (a, b) = (e.unknown("v(a)").unwrap(), e.unknown("v(b)").unwrap());
        for (t, x) in r.time.iter().zip(&r.x) {
            assert!((x[a] - 0.5).abs() < 1e-6, "v(a) = {} V at {t} s", x[a]);
            let want = if *t < 1.0005e-9 { 0.0 } else { 0.5 };
            assert!((x[b] - want).abs() < 1e-5, "v(b) = {} V at {t} s", x[b]);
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

        // an edge that begins with the transient: the far end of a matched line has half of the source a
        // delay later, and a time point where each of the two corners arrives
        let mut e = engine("edge at the start\nV1 in 0 pwl(0 0 10p 1)\nRs in a 50\nT1 a 0 b 0 z0=50 td=100p\nRl b 0 50\n");
        let r = e.tran(10e-12, 0.3e-9, 0.0, None, false).unwrap();
        let kb = e.unknown("v(b)").unwrap();
        for corner in [100e-12, 110e-12] {
            assert!(r.time.iter().any(|t| (t - corner).abs() < 1e-18), "no time point at {corner:e}");
        }
        for (t, x) in r.time.iter().zip(&r.x) {
            let exact = 0.5 * ((t - 100e-12) / 10e-12).clamp(0.0, 1.0);
            assert!((x[kb] - exact).abs() < 1e-9, "v(b) = {} at {t:e}, not {exact}", x[kb]);
        }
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

    /// `.dc` over the temperature and over a resistor, alone and nested, with
    /// values that are expressions of the temperature, against ngspice 45.2
    /// (`option reltol=1e-7 abstol=1e-16 vntol=1e-9`, `run`,
    /// `print v(d) v(e) i(v1)`).
    #[test]
    fn a_dc_sweep_takes_the_temperature_and_resistors() {
        let deck = |dc: &str| format!("sweeps\n.param rx={{1k*(1+0.002*(temper-27))}}\nV1 a 0 5\nR1 a d {{rx}} tc1=1m\nD1 d 0 dm\nR2 a e 2k m=2 tc1=2m\nR3 e 0 1k\n.model dm d (is=1e-14 n=1.1 eg=1.11 xti=3 rs=2)\n.options reltol=1e-7 abstol=1e-16 vntol=1e-9\n{dc}\n");
        let run = |dc: &str| crate::run::simulate(&deck(dc), &[], &Default::default()).unwrap_or_else(|e| panic!("{dc}: {e:#}")).0.remove(0);
        // (d, e, i(v1)) at 2 V and at 5 V, at -40, 15, 70 and 125 C
        let cold = [(8.3376841787e-01, 1.0718113612, -2.515206580e-03), (7.4894218477e-01, 1.0121457490, -2.309535964e-03), (6.6078314051e-01, 9.5877277085e-01, -2.141097503e-03), (5.6981514610e-01, 9.1074681239e-01, -1.999823984e-03)];
        let hot = [(8.6905804530e-01, 2.6795284030, -7.792219534e-03), (7.8823902179e-01, 2.5303643725, -6.898106145e-03), (7.0391860298e-01, 2.3969319271, -6.189718175e-03), (6.1658360525e-01, 2.2768670310, -5.614812273e-03)];
        let same = |t: &crate::run::Table, want: &[(f64, f64, f64)], what: &str| {
            assert_eq!(t.sweep.len(), want.len(), "{what}");
            for (k, (d, e, i)) in want.iter().enumerate() {
                for (name, w) in [("v(d)", d), ("v(e)", e), ("i(v1)", i)] {
                    let got = t.signal(name).unwrap()[k];
                    assert!((got / w - 1.0).abs() < 2e-6, "{what}, point {k}: {name} = {got} against {w}");
                }
            }
        };
        let t = run(".dc temp -40 125 55");
        assert_eq!((t.sweep_name.as_str(), t.sweep.as_slice()), ("temp", &[-40.0, 15.0, 70.0, 125.0][..]));
        same(&t, &hot, "temperature");
        // (the capitals of a name do not matter)
        same(&run(".DC TEMP -40 125 55 V1 2 5 3"), &[cold, hot].concat(), "temperature at two voltages");
        let nested: Vec<_> = cold.iter().zip(&hot).flat_map(|(a, b)| [*a, *b]).collect();
        let t = run(".dc v1 2 5 3 temp -40 125 55");
        assert_eq!(t.meta["outer"]["name"], "temp");
        same(&t, &nested, "two voltages at each temperature");
        // the resistance of one of two in parallel, at 27 and at 127 C
        let r = |t: f64| [(1e3, 0.0), (4e3, 0.0), (7e3, 0.0), (1e4, 0.0)].map(|(r, _): (f64, f64)| 5e3 / (1e3 + 0.5 * r * (1.0 + 2e-3 * (t - 27.0))));
        let t = run(".dc r2 1k 10k 3k temp 27 127 100");
        assert_eq!((t.sweep_name.as_str(), t.sweep.as_slice()), ("r2", &[1e3, 4e3, 7e3, 1e4, 1e3, 4e3, 7e3, 1e4][..]));
        let d = [7.7012130503e-01, 6.1335597532e-01];
        for (k, e) in r(27.0).iter().chain(&r(127.0)).enumerate() {
            assert!((t.signal("v(e)").unwrap()[k] / e - 1.0).abs() < 1e-12 && (t.signal("v(d)").unwrap()[k] / d[k / 4] - 1.0).abs() < 2e-6, "point {k}");
        }
        // the circuit has its own values again: an operating point after the sweeps is the one before them
        let all = crate::run::simulate(&deck(".op\n.dc r2 1k 10k 3k temp 27 127 100\n.dc temp -40 125 55 r2 1k 2k 1k\n.op"), &[], &Default::default()).unwrap().0;
        assert_eq!(all[0].data, all[3].data);
        // the same sweep as a request, and what cannot be swept
        let ask = |net: &str, what: &str, a: f64, b: f64| crate::run::simulate(net, &[crate::run::Request::Dc { source: what.into(), start: a, stop: b, step: (b - a) / 3.0, source2: None }], &Default::default());
        same(&ask(&deck(""), "TEMP", -40.0, 125.0).unwrap().0[0], &hot, "a request");
        for (what, says) in [("d1", "neither an independent source nor a resistor"), ("rx", "a .step line steps a parameter"), ("r2", "0 ohm")] {
            let e = format!("{:#}", ask(&deck(""), what, 0.0, 1.0).unwrap_err());
            assert!(e.contains(says), "{what}: {e}");
        }
        let e = ask(&deck(""), "temp", -280.0, 0.0).unwrap_err().to_string();
        assert!(e.contains("absolute zero"), "{e}");
        // an engine without the netlist cannot evaluate the expressions of the temperature again, and says so
        let sweep = [DcSweep { source: "temp".into(), start: 27.0, stop: 127.0, step: 100.0 }];
        let e = Engine::new(parse(&deck("")).unwrap()).unwrap().dc_sweep(&sweep).unwrap_err().to_string();
        assert!(e.contains("expressions of its temperature"), "{e}");
        let plain = Engine::new(parse("t\nI1 0 a 1m\nR1 a 0 1k tc1=0.01\n").unwrap()).unwrap().dc_sweep(&sweep).unwrap();
        assert!((plain.x[0][0] - 1.0).abs() < 1e-9 && (plain.x[1][0] - 2.0).abs() < 1e-9);
    }

    /// A switch with hysteresis keeps its state from one temperature to the
    /// next: its control rises through the upper threshold and falls again,
    /// above the lower one.
    #[test]
    fn a_sweep_of_the_temperature_carries_the_state_of_a_switch() {
        let net = "t\nI1 0 c 1m\nR1 c 0 1k tc1=0.01\nV1 a 0 1\nS1 a b c 0 sw\nR2 b 0 1k\n.model sw sw (vt=1.5 vh=0.3 ron=1 roff=1e9)\n";
        let mut e = Engine::new(parse(net).unwrap()).unwrap();
        let up = e.dc_sweep(&[DcSweep { source: "temp".into(), start: 27.0, stop: 127.0, step: 25.0 }]).unwrap();
        let b = e.unknown("v(b)").unwrap();
        // control 1, 1.25, 1.5, 1.75, 2 V: on above 1.8 V
        assert_eq!(up.x.iter().map(|x| x[b] > 0.5).collect::<Vec<_>>(), [false, false, false, false, true]);
        // down again from 2 V to 1.25 V: off below 1.2 V
        let down = e.dc_sweep(&[DcSweep { source: "temp".into(), start: 127.0, stop: 27.0, step: -25.0 }]).unwrap();
        assert_eq!(down.x.iter().map(|x| x[b] > 0.5).collect::<Vec<_>>(), [true, true, true, true, false]);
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
