//! Small-signal equations in batches: many systems of one pattern.
//!
//! The matrix of a small-signal analysis of lumped elements depends on the
//! frequency as `G + j w C` with real `G` and `C`: conductances and
//! transconductances in `G`, capacitances and inductances in `C`. A sweep,
//! and a Monte Carlo batch of sweeps, is then a set of systems
//! `(G_s + j w_k C_s) x = b_s` with one sparsity pattern, which one recorded
//! factorisation ([`crate::sparse::Lu`]) solves by replaying its program on
//! each: on the cores of the CPU ([`Cpu`]) or one GPU thread per system (the
//! `electronsim-wgpu` crate implements [`Device`] for Vulkan GPUs).
//!
//! A circuit with an element whose small-signal equations are not of that
//! form (a transmission line, an S-parameter block) has no [`SmallSignal`]:
//! its sweep runs frequency by frequency in [`crate::engine::Engine::ac`].

use crate::engine::Engine;
use crate::kept::on_own_threads;
use crate::sparse::{Lu, Pattern};
use anyhow::{Result, bail};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

/// The small-signal equations of one circuit at its operating point:
/// `(G + j w C) x = b`, the two matrices by pattern slot.
#[derive(Clone, Debug)]
pub struct SmallSignal {
    pub g: Vec<f64>,
    pub c: Vec<f64>,
    pub b: Vec<Complex64>,
}

impl SmallSignal {
    /// The matrix values at angular frequency `w`.
    pub fn values(&self, w: f64) -> Vec<Complex64> {
        self.g.iter().zip(&self.c).map(|(g, c)| Complex64::new(*g, w * c)).collect()
    }
}

impl Engine {
    /// The small-signal equations at the solution `x` of the operating
    /// point, when they have the form `G + j w C` (`None` otherwise: the
    /// circuit holds an element with another dependence on frequency).
    pub fn small_signal(&mut self, x: &[f64]) -> Option<SmallSignal> {
        // (a short line is hard to tell from a capacitor at the frequencies tried below; a formula with `hertz` has
        // another operating point at every frequency)
        if self.is_distributed() || self.uses_hertz {
            return None;
        }
        let mut solver = self.complex_solver_for_batch();
        let b0 = self.load_ac(x, 0.0, &mut solver);
        let v0 = solver.values.clone();
        let b1 = self.load_ac(x, 1.0, &mut solver);
        let v1 = solver.values.clone();
        // a third frequency, far from the two, tells a line from a capacitor
        let w = 2.7e7;
        let b2 = self.load_ac(x, w, &mut solver);
        let v2 = &solver.values;
        let g: Vec<f64> = v0.iter().map(|v| v.re).collect();
        let c: Vec<f64> = v1.iter().zip(&v0).map(|(a, b)| a.im - b.im).collect();
        let close = |a: Complex64, b: Complex64| (a - b).norm() <= 1e-12 * (a.norm() + b.norm()) + f64::MIN_POSITIVE;
        let affine = (0..g.len()).all(|s| v0[s].im == 0.0 && v1[s].re == v0[s].re && close(v2[s], Complex64::new(g[s], w * c[s])));
        let fixed = (0..b0.len()).all(|i| close(b0[i], b1[i]) && close(b0[i], b2[i]));
        (affine && fixed).then_some(SmallSignal { g, c, b: b0 })
    }
}

/// What solves a batch.
pub trait Device: Send + Sync {
    fn name(&self) -> String;
    /// Whether the device takes a batch of this program (a GPU declines a
    /// long one: one of its threads would run it for seconds). The CPU
    /// solves what is declined.
    fn accepts(&self, _lu: &Lu) -> bool {
        true
    }
    /// Why the device leaves a system of a batch to the CPU, for the note to
    /// the user ([`Watched`]).
    fn leaves(&self) -> &'static str {
        "their recorded pivots do not hold"
    }
    /// Solve every system `(G_s + j w_k C_s) x = b_s` of the batch with the
    /// recorded program `lu` (of `pattern`) and return, per sample and
    /// frequency, the unknowns `select` of the solution; `None` for a
    /// system whose recorded pivots do not hold (the caller solves it with
    /// a pivot search of its own). Every solution is refined at least once
    /// with the residual of its matrix ([`Lu::refine`]).
    fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>>;
}

/// The device a call names, and what becomes of the work: a device someone
/// has asked for is never replaced silently, so the call ends with
/// [`Watched::note`], which says what the CPU did in its place.
pub struct Watched {
    dev: Arc<dyn Device>,
    seen: Mutex<Seen>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Seen {
    /// Updates of a factorisation the device declined.
    declined: Option<usize>,
    /// Systems given to the device, and those it left to the CPU.
    systems: usize,
    left: usize,
}

impl Watched {
    pub fn new(dev: Arc<dyn Device>) -> Arc<Watched> {
        Arc::new(Watched { dev, seen: Mutex::new(Seen::default()) })
    }

    fn see(&self, f: impl FnOnce(&mut Seen)) {
        f(&mut self.seen.lock().unwrap_or_else(|e| e.into_inner()));
    }

    /// What ran on the CPU although the device was asked for, in words.
    pub fn note(&self) -> Option<String> {
        let mut seen = Seen::default();
        self.see(|s| seen = *s);
        let name = self.dev.name();
        match seen {
            Seen { left, systems, .. } if left > 0 => Some(format!("{left} of the {systems} systems of the frequency sweep were solved on the CPU instead of {name}: {}", self.dev.leaves())),
            Seen { systems, .. } if systems > 0 => None,
            Seen { declined: Some(updates), .. } => Some(format!("{name} was not used and the CPU did the work: the factorisation of this circuit ({updates} updates) is longer than one thread of a GPU should run")),
            _ => Some(format!("{name} was not used and the CPU did the work: a GPU takes the frequency sweep (.ac) of a circuit of lumped elements, and of a Monte Carlo batch whose samples have one structure")),
        }
    }
}

impl Device for Watched {
    fn name(&self) -> String {
        self.dev.name()
    }
    fn accepts(&self, lu: &Lu) -> bool {
        let taken = self.dev.accepts(lu);
        if !taken {
            self.see(|s| s.declined = Some(lu.tslot.len()));
        }
        taken
    }
    fn leaves(&self) -> &'static str {
        self.dev.leaves()
    }
    fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>> {
        let got = self.dev.solve(lu, pattern, samples, omegas, select)?;
        self.see(|s| {
            s.systems += samples.len() * omegas.len();
            s.left += got.iter().flatten().filter(|x| x.is_none()).count();
        });
        Ok(got)
    }
}

/// The CPU: one system per task.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cpu;

impl Device for Cpu {
    fn name(&self) -> String {
        format!("cpu ({} threads)", rayon::current_num_threads())
    }
    fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>> {
        check(lu, pattern, samples)?;
        Ok(on_own_threads(|| samples
            .par_iter()
            .map(|s| {
                let mut v = vec![Complex64::new(0.0, 0.0); lu.nslots];
                let mut a = Vec::with_capacity(s.g.len());
                omegas
                    .iter()
                    .map(|w| {
                        for (slot, (g, c)) in s.g.iter().zip(&s.c).enumerate() {
                            v[slot] = Complex64::new(*g, w * c);
                        }
                        v[s.g.len()..].fill(Complex64::new(0.0, 0.0));
                        lu.factor(&mut v).ok()?;
                        let mut x = s.b.clone();
                        lu.solve(&v, &mut x);
                        // refined once with the residual of the matrix itself, as every device does
                        a.clear();
                        a.extend(s.g.iter().zip(&s.c).map(|(g, c)| Complex64::new(*g, w * c)));
                        lu.refine(pattern, &a, &v, &s.b, &mut x, false);
                        Some(select.iter().map(|i| x[*i]).collect())
                    })
                    .collect()
            })
            .collect()))
    }
}

/// The systems of a batch must be those of the program.
pub fn check(lu: &Lu, pattern: &Pattern, samples: &[SmallSignal]) -> Result<()> {
    for s in samples {
        if s.g.len() != pattern.len() || s.c.len() != pattern.len() || s.b.len() != lu.n {
            bail!("a system of the batch has another pattern than the recorded factorisation");
        }
    }
    Ok(())
}

/// Solve a batch on a device and finish what it leaves: a system whose
/// recorded pivots did not hold is solved here with its own pivot search,
/// on the cores of the CPU.
pub fn solve(dev: &dyn Device, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Vec<Complex64>>>> {
    let dev: &dyn Device = if dev.accepts(lu) { dev } else { &Cpu };
    let got = dev.solve(lu, pattern, samples, omegas, select)?;
    let own = |s: &SmallSignal, w: f64| -> Result<Vec<Complex64>> {
        let a = s.values(w);
        let (own, v) = Lu::analyze(pattern, &a, &|i| format!("unknown {i}"))?;
        let mut x = s.b.clone();
        own.solve(&v, &mut x);
        own.refine(pattern, &a, &v, &s.b, &mut x, false);
        Ok(select.iter().map(|i| x[*i]).collect())
    };
    let finish = |(s, row): (&SmallSignal, Vec<Option<_>>)| omegas.par_iter().zip(row).map(|(w, x)| x.map_or_else(|| own(s, *w), Ok)).collect();
    on_own_threads(|| samples.par_iter().zip(got).map(finish).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::SweepKind;
    use crate::parse::parse;

    const AMPLIFIER: &str = "amplifier\nVcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b 100k\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\nL1 c out 10u\nCl out 0 1n\nRl out 0 10k\n.model qn npn (is=2e-15 bf=150 vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)\n";

    #[test]
    fn a_sweep_as_a_batch_equals_the_sweep() {
        let mut e = Engine::new(parse(AMPLIFIER).unwrap()).unwrap();
        let ac = e.ac(SweepKind::Dec, 10, 10.0, 1e9).unwrap();
        let op = e.op().unwrap();
        let ss = e.small_signal(&op.x).expect("lumped elements only");
        let omegas: Vec<f64> = ac.freqs.iter().map(|f| 2.0 * std::f64::consts::PI * f).collect();
        let pattern = e.solver.pattern.clone();
        let (lu, _) = Lu::analyze(&pattern, &ss.values(omegas[omegas.len() / 2]), &|i| format!("x{i}")).unwrap();
        let select: Vec<usize> = (0..e.n).collect();
        let got = solve(&Cpu, &lu, &pattern, std::slice::from_ref(&ss), &omegas, &select).unwrap();
        for (k, x) in ac.x.iter().enumerate() {
            let scale = x.iter().fold(0.0f64, |m, v| m.max(v.norm()));
            assert!(x.iter().zip(&got[0][k]).all(|(a, b)| (a - b).norm() <= 1e-9 * scale), "frequency {}", ac.freqs[k]);
        }
        // a system the program cannot serve (its pivot vanishes) is solved with a search of its own
        let mut odd = ss.clone();
        let p = lu.pslot[0] as usize;
        if p < odd.g.len() {
            (odd.g[p], odd.c[p]) = (0.0, 0.0);
            let direct = Cpu.solve(&lu, &pattern, std::slice::from_ref(&odd), &omegas[..1], &select).unwrap();
            let finished = solve(&Cpu, &lu, &pattern, std::slice::from_ref(&odd), &omegas[..1], &select);
            // either the changed matrix is singular (an error) or the search finds other pivots
            assert!(direct[0][0].is_none() && finished.map(|f| f[0][0].iter().all(|v| v.re.is_finite())).unwrap_or(true));
        }
    }

    /// An LC ladder of `n` equal sections (1 uH in series, 1 pF to ground, a
    /// resistor across every inductor for a quality factor `q` at the first
    /// resonance), driven by 1 V and open at the far end: the netlist, the
    /// frequency of the first resonance and the resistor.
    fn ladder(n: usize, q: f64) -> (String, f64, f64) {
        let (l, c) = (1e-6f64, 1e-12f64);
        let f1 = (std::f64::consts::PI / (2.0 * (2 * n + 1) as f64)).sin() / (std::f64::consts::PI * (l * c).sqrt());
        let rp = q * 2.0 * std::f64::consts::PI * f1 * l;
        let mut net = String::from("ladder\nV1 n0 0 dc 0 ac 1\n");
        for k in 1..=n {
            net += &format!("R{k} n{} n{k} {rp:e}\nL{k} n{} n{k} 1e-6\nC{k} n{k} 0 1e-12\n", k - 1, k - 1);
        }
        (net, f1, rp)
    }

    /// The node voltages of that ladder in closed form. With the series
    /// impedance `Z` and the shunt admittance `Y` of a section, Kirchhoff's
    /// law at node k is `V(k-1) - (2 + Z Y) V(k) + V(k+1) = 0`, and at the
    /// open end `V(n-1) = (1 + Z Y) V(n)`: with `2 cosh g = 2 + Z Y`,
    /// `V(k) = cosh(g (n - k + 1/2)) / cosh(g (n + 1/2))`. `g` is small, so
    /// it is taken as `ln(1 + u)`, `u = e^g - 1 = Z Y / 2 + sqrt(Z Y (1 + Z Y / 4))`.
    /// (Evaluated in double precision this is within 3e-12 of the exact
    /// rational solution of the equations at these sizes.)
    fn ladder_voltages(n: usize, rp: f64, w: f64) -> Vec<Complex64> {
        let z = 1.0 / (Complex64::new(1.0 / rp, 0.0) + 1.0 / Complex64::new(0.0, w * 1e-6));
        let zy = z * Complex64::new(0.0, w * 1e-12);
        let u = zy / 2.0 + (zy * (1.0 + zy / 4.0)).sqrt();
        let g = Complex64::new(0.5 * (u.norm_sqr() + 2.0 * u.re).ln_1p(), u.im.atan2(1.0 + u.re));
        let end = (g * (n as f64 + 0.5)).cosh();
        (0..=n).map(|k| (g * ((n - k) as f64 + 0.5)).cosh() / end).collect()
    }

    /// At a sharp resonance the response depends on the capacitances to
    /// within the rounding of each (a quality factor of 1e4 leaves twelve
    /// digits), and the elimination order of the program adds each to the
    /// admittance of the inductors at its node, ten thousand to a million
    /// times larger: without the refinement of the solutions a thousand
    /// sections come out with seven digits. With it the sweep, the batch
    /// and the adjoint solution hold the closed form to 1e-10 (LAPACK's
    /// dense LU of these equations, voltages ordered first, gives 1e-11).
    #[test]
    fn a_sweep_over_a_sharp_resonance_keeps_its_digits() {
        for (n, q) in [(100, 1e4), (1000, 1e4), (300, 1e5)] {
            let (net, f1, rp) = ladder(n, q);
            let mut e = Engine::new(parse(&net).unwrap()).unwrap();
            let nodes: Vec<usize> = (0..=n).map(|k| e.unknown(&format!("v(n{k})")).unwrap()).collect();
            let worst = |x: &[Complex64], exact: &[Complex64]| nodes.iter().zip(exact).fold(0.0f64, |m, (i, v)| m.max((x[*i] - v).norm() / v.norm()));
            // the sweep on the CPU, frequency by frequency
            let ac = e.ac(SweepKind::Lin, 11, f1 * (1.0 - 5.0 / q), f1 * (1.0 + 5.0 / q)).unwrap();
            let omegas: Vec<f64> = ac.freqs.iter().map(|f| 2.0 * std::f64::consts::PI * f).collect();
            let exact: Vec<Vec<Complex64>> = omegas.iter().map(|w| ladder_voltages(n, rp, *w)).collect();
            let sweep = ac.x.iter().zip(&exact).fold(0.0f64, |m, (x, v)| m.max(worst(x, v)));
            // the same as a batch, replaying the program recorded at the middle frequency
            let op = e.op().unwrap();
            let ss = e.small_signal(&op.x).unwrap();
            let pattern = e.solver.pattern.clone();
            let (lu, _) = Lu::analyze(&pattern, &ss.values(omegas[5]), &|i| format!("x{i}")).unwrap();
            let all: Vec<usize> = (0..e.n).collect();
            let got = solve(&Cpu, &lu, &pattern, std::slice::from_ref(&ss), &omegas, &all).unwrap();
            let batch = got[0].iter().zip(&exact).fold(0.0f64, |m, (x, v)| m.max(worst(x, v)));
            // the adjoint (what a noise analysis solves): with a unit at the far end on the right of
            // the transposed equations, the solution's entry at the row of the source is the transfer
            // from the source to the far end
            let mut solver = e.complex_solver_for_batch();
            let b = e.load_ac(&op.x, omegas[5], &mut solver);
            solver.factor().unwrap();
            let mut y = vec![Complex64::new(0.0, 0.0); e.n];
            y[nodes[n]] = Complex64::new(1.0, 0.0);
            solver.solve_transposed(&mut y);
            let transfer: Complex64 = y.iter().zip(&b).map(|(y, b)| y * b).sum();
            let adjoint = (transfer - exact[5][n]).norm() / exact[5][n].norm();
            assert!(sweep < 1e-10 && batch < 1e-10 && adjoint < 1e-10, "{n} sections, Q = {q:e}: sweep {sweep:.1e}, batch {batch:.1e}, adjoint {adjoint:.1e}");
        }
    }

    /// A device that leaves some systems, or declines all.
    struct Half(bool);
    impl Device for Half {
        fn name(&self) -> String {
            "gpu:0 (half)".into()
        }
        fn accepts(&self, _: &Lu) -> bool {
            self.0
        }
        fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>> {
            let mut x = Cpu.solve(lu, pattern, samples, omegas, select)?;
            x.iter_mut().for_each(|row| row.iter_mut().step_by(2).for_each(|x| *x = None));
            Ok(x)
        }
    }

    /// What the CPU does in place of the device asked for is said in a
    /// warning, and the numbers are those of the CPU.
    #[test]
    fn what_a_device_leaves_to_the_cpu_is_said() {
        use crate::parse::ParseOptions;
        use crate::run::{Request, monte_carlo_on, simulate, simulate_on};
        let (o, line) = (ParseOptions::default(), "line\nV1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\n");
        let request = Request::Ac { sweep: "dec".into(), points: 5, fstart: 1e3, fstop: 1e6 };
        let said = |net: &str, dev: Arc<dyn Device>| {
            let (tables, warnings) = simulate_on(net, std::slice::from_ref(&request), &o, Some(dev)).unwrap();
            let (cpu, before) = simulate(net, std::slice::from_ref(&request), &o).unwrap();
            for (a, b) in tables[0].data.iter().flatten().zip(cpu[0].data.iter().flatten()) {
                assert!((a - b).abs() <= 1e-12 * cpu[0].data.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs())));
            }
            assert!(before.is_empty() && warnings.len() <= 1);
            warnings.concat()
        };
        assert_eq!(said(AMPLIFIER, Arc::new(Cpu)), "");
        let left = said(AMPLIFIER, Arc::new(Half(true)));
        assert!(left.starts_with("8 of the 16 systems of the frequency sweep were solved on the CPU instead of gpu:0 (half): "), "{left}");
        let declined = said(AMPLIFIER, Arc::new(Half(false)));
        assert!(declined.starts_with("gpu:0 (half) was not used and the CPU did the work: the factorisation"), "{declined}");
        let passed_by = said(line, Arc::new(Half(true)));
        assert!(passed_by.starts_with("gpu:0 (half) was not used and the CPU did the work: a GPU takes"), "{passed_by}");
        let batch = |dev: Option<Arc<dyn Device>>| monte_carlo_on(AMPLIFIER, &request, 3, 1, &["v(out)".into()], &o, dev).unwrap();
        assert!(batch(None).warnings.is_empty());
        assert!(batch(Some(Arc::new(Half(true)))).warnings.concat().starts_with("24 of the 48 systems"));
    }

    #[test]
    fn a_line_has_no_such_form() {
        let mut e = Engine::new(parse("line\nV1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\n").unwrap()).unwrap();
        let op = e.op().unwrap();
        assert!(e.small_signal(&op.x).is_none());
    }
}
