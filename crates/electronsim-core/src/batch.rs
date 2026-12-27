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
use crate::sparse::{Lu, Pattern};
use anyhow::{Result, bail};
use num_complex::Complex64;
use rayon::prelude::*;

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
        // (a short line is hard to tell from a capacitor at the frequencies tried below)
        if self.is_distributed() {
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
    /// Solve every system `(G_s + j w_k C_s) x = b_s` of the batch with the
    /// recorded program `lu` (of `pattern`) and return, per sample and
    /// frequency, the unknowns `select` of the solution; `None` for a
    /// system whose recorded pivots do not hold (the caller solves it with
    /// a pivot search of its own).
    fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>>;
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
        Ok(samples
            .par_iter()
            .map(|s| {
                let mut v = vec![Complex64::new(0.0, 0.0); lu.nslots];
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
                        Some(select.iter().map(|i| x[*i]).collect())
                    })
                    .collect()
            })
            .collect())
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
/// recorded pivots did not hold is solved here with its own pivot search.
pub fn solve(dev: &dyn Device, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Vec<Complex64>>>> {
    let dev: &dyn Device = if dev.accepts(lu) { dev } else { &Cpu };
    let got = dev.solve(lu, pattern, samples, omegas, select)?;
    let mut out = Vec::with_capacity(samples.len());
    for (s, row) in samples.iter().zip(got) {
        let mut done = Vec::with_capacity(omegas.len());
        for (w, x) in omegas.iter().zip(row) {
            done.push(match x {
                Some(x) => x,
                None => {
                    let (own, v) = Lu::analyze(pattern, &s.values(*w), &|i| format!("unknown {i}"))?;
                    let mut x = s.b.clone();
                    own.solve(&v, &mut x);
                    select.iter().map(|i| x[*i]).collect()
                }
            });
        }
        out.push(done);
    }
    Ok(out)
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

    #[test]
    fn a_line_has_no_such_form() {
        let mut e = Engine::new(parse("line\nV1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\n").unwrap()).unwrap();
        let op = e.op().unwrap();
        assert!(e.small_signal(&op.x).is_none());
    }
}
