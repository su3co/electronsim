//! Uniform lines with losses: one conductor or several that are coupled.
//!
//! ```text
//! -dv/dx = R i + L di/dt      -di/dx = G v + C dv/dt
//! ```
//!
//! with constant matrices per length. The equations of a line are those of
//! its waves at both ends ([`crate::block`]). The waves are taken in the
//! modes that travel without mixing when there are no losses: with
//! `C = K K^T` and `K^T L K = Q diag(tau^2) Q^T` the series impedance and the
//! shunt admittance of the whole line become `s D + P` and `s D + H`, `D` the
//! diagonal matrix of the delays (Djordjevic, Sarkar and Harrington, Proc.
//! IEEE 75(6), 743-764, 1987). Without losses a wave leaves the other end
//! after the delay of its mode, unchanged, and that is the whole model.
//!
//! With losses the scattering matrix is an exact function of the frequency,
//! which the small-signal analyses use. The transient analysis needs its
//! convolution. The impulse response of a line with losses is an impulse
//! after each delay and a smooth tail behind it (for one conductor in closed
//! form with Bessel functions: Roychowdhury, Newton and Pederson, IEEE
//! Trans. Computer-Aided Design 13(1), 96-104, 1994). With the delays taken
//! out, tails are sums of a few decaying exponentials, and the convolution
//! with those is recursive: its cost per time step does not grow with time
//! (Lin and Kuh, IEEE Trans. Circuits Syst. I 39(11), 879-892, 1992). The
//! exponentials have fixed time constants, spread over those the line has;
//! only their weights are fitted, a linear problem without a start to guess.
//! The value at zero frequency carries a weight of 1000, so that the
//! resistance of the line at DC is met to about 1e-9.

use crate::block::exponentials;
use crate::delayed::{Delayed, Output, Part, norm};
use crate::kept::on_own_threads;
use crate::rational::Pole;
use anyhow::{Result, bail};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{Mat, Par, Side};
use num_complex::Complex64;
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);

/// A line in the units of its modes. The series impedance is `s dz + p`, the shunt admittance `s dy + h`, with
/// `s` in units of `1 / unit`; the reference of the waves is one.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    pub(crate) n: usize,
    /// Seconds.
    unit: f64,
    dz: Vec<f64>,
    dy: Vec<f64>,
    /// Row-major.
    p: Vec<f64>,
    h: Vec<f64>,
    /// The waves into one end, `u v + w i` (row-major).
    u: Vec<f64>,
    w: Vec<f64>,
}

/// The model of one conductor is fitted to within this, that of several to ten times as much.
const CLOSE: f64 = 1e-6;

/// The ridge of the least-squares problem, relative to the columns.
const RIDGE: f64 = 1e-10;

impl Line {
    /// From the matrices of the whole line (per length times the length, row-major).
    pub(crate) fn new(n: usize, r: &[f64], l: &[f64], g: &[f64], c: &[f64]) -> Result<Line> {
        let zero = |m: &[f64]| m.iter().all(|x| *x == 0.0);
        let mut line = if !zero(l) && !zero(c) {
            let of = |m: &[f64]| Mat::<f64>::from_fn(n, n, |i, j| m[i * n + j]);
            let Ok(k) = of(c).llt(Side::Lower) else { bail!("the capacitance matrix is not positive definite") };
            let k = k.L().to_owned();
            let mixed = k.transpose() * of(l) * &k;
            let Ok(eigen) = mixed.self_adjoint_eigen(Side::Lower) else { bail!("the modes of the line could not be found") };
            let square: Vec<f64> = eigen.S().column_vector().iter().copied().collect();
            if square.iter().any(|x| x.is_nan() || *x <= 0.0) {
                bail!("the inductance matrix is not positive definite");
            }
            let tau: Vec<f64> = square.iter().map(|x| x.sqrt()).collect();
            let unit = tau.iter().copied().fold(0.0, f64::max);
            // v = mv v_mode and i = mi i_mode, with mv^T mi = 1
            let back = k.partial_piv_lu().inverse();
            let q = eigen.U();
            let mi = Mat::<f64>::from_fn(n, n, |i, j| (0..n).map(|m| k[(i, m)] * q[(m, j)]).sum::<f64>() / tau[j].sqrt());
            let mv = Mat::<f64>::from_fn(n, n, |i, j| (0..n).map(|m| back[(m, i)] * q[(m, j)]).sum::<f64>() * tau[j].sqrt());
            let (p, h) = (mi.transpose() * of(r) * &mi, mv.transpose() * of(g) * &mv);
            for (m, what) in [(&p, "resistance"), (&h, "conductance")] {
                let least = m.self_adjoint_eigenvalues(Side::Lower).map_or(f64::NAN, |v| v[0]);
                if least.is_nan() || least < -1e-9 * m.norm_max() {
                    bail!("the {what} matrix has a negative eigenvalue: the line would give power");
                }
            }
            let flat = |m: &Mat<f64>| (0..n * n).map(|e| 0.5 * (m[(e / n, e % n)] + m[(e % n, e / n)])).collect::<Vec<f64>>();
            let d: Vec<f64> = tau.iter().map(|t| t / unit).collect();
            let turned = |m: &Mat<f64>| (0..n * n).map(|e| m[(e % n, e / n)]).collect::<Vec<f64>>();
            Line { n, unit, dz: d.clone(), dy: d, p: flat(&p), h: flat(&h), u: turned(&mi), w: turned(&mv) }
        } else if n == 1 && l[0] == 0.0 && r[0] > 0.0 && (c[0] > 0.0 || g[0] > 0.0) {
            // no inductance: the wave diffuses along the line, or the line is a ladder of resistors
            let unit = if c[0] > 0.0 { r[0] * c[0] } else { 1.0 };
            let root = r[0].sqrt();
            Line { n, unit, dz: vec![0.0], dy: vec![if c[0] > 0.0 { 1.0 } else { 0.0 }], p: vec![1.0], h: vec![r[0] * g[0]], u: vec![1.0 / root], w: vec![root] }
        } else {
            bail!("a line needs l and c, r and c, or r and g");
        };
        // The reference of the waves in a mode with large losses: between the characteristic impedance at high
        // frequencies and that at low ones, sqrt(R / (s C)).
        if line.heavy() && line.has_delay() {
            for k in 0..n {
                let z = ((1.0 + 0.25 * line.p[k * n + k] / line.dz[k]) / (1.0 + 0.25 * line.h[k * n + k] / line.dy[k])).sqrt();
                let root = z.sqrt();
                line.dz[k] /= z;
                line.dy[k] *= z;
                for j in 0..n {
                    line.p[k * n + j] /= root;
                    line.p[j * n + k] /= root;
                    line.h[k * n + j] *= root;
                    line.h[j * n + k] *= root;
                    line.u[k * n + j] /= root;
                    line.w[k * n + j] *= root;
                }
            }
        }
        Ok(line)
    }

    /// The largest damping of a mode over its delay.
    fn damping(&self) -> f64 {
        (0..self.n).map(|k| (self.p[k * (self.n + 1)] / self.dz[k]).max(self.h[k * (self.n + 1)] / self.dy[k])).fold(0.0, f64::max)
    }

    fn heavy(&self) -> bool {
        self.damping() >= 16.0
    }

    /// Whether waves travel (they do not without inductance).
    pub(crate) fn has_delay(&self) -> bool {
        self.dz[0] > 0.0
    }

    /// The matrices `u` and `w` for the ports of both ends, the near ones first.
    pub(crate) fn waves(&self) -> (Vec<f64>, Vec<f64>) {
        let (n, m) = (self.n, 2 * self.n);
        let both = |x: &[f64]| (0..m * m).map(|e| (e / m, e % m)).map(|(i, j)| if i / n == j / n { x[i % n * n + j % n] } else { 0.0 }).collect();
        (both(&self.u), both(&self.w))
    }

    /// What leaves the near end and the far end for the waves into the near one (row-major).
    fn ends(&self, s: C) -> (Vec<C>, Vec<C>) {
        if self.n == 1 {
            // with e = exp(-g) and sinh(g) / (g cosh(g)) written without growing exponentials
            let (z, y) = (s * self.dz[0] + self.p[0], s * self.dy[0] + self.h[0]);
            let g = z.sqrt() * y.sqrt();
            let [square, sinh, _] = exponentials(-2.0 * g);
            let all = 1.0 + square + (z + y) * sinh;
            return (vec![(z - y) * sinh / all], vec![2.0 * (-g).exp() / all]);
        }
        // A piece so short that the series of its exponential ends after a few terms; then pieces of twice the
        // length, again and again. (Waves that leave: no difference of growing and falling exponentials.)
        let n = self.n;
        let entry = |i: usize, j: usize| match (i < n, j < n) {
            (true, false) => self.p[i * n + j - n] + if i == j - n { s * self.dz[i] } else { ZERO },
            (false, true) => self.h[(i - n) * n + j] + if i - n == j { s * self.dy[j] } else { ZERO },
            _ => ZERO,
        };
        let m = Mat::<C>::from_fn(2 * n, 2 * n, entry);
        let halvings = (m.norm_l2() / 0.25).log2().ceil().max(0.0) as i32;
        let m = m * faer::Scale(C::new(0.5f64.powi(halvings), 0.0));
        let one = |i: usize, j: usize| if i == j { C::new(1.0, 0.0) } else { ZERO };
        let mut chain = Mat::<C>::from_fn(2 * n, 2 * n, one);
        for k in (1..12).rev() {
            chain = Mat::<C>::from_fn(2 * n, 2 * n, one) + &m * &chain * faer::Scale(C::new(1.0 / k as f64, 0.0));
        }
        let half = |sign: f64| Mat::<C>::from_fn(n, n, |i, j| 0.5 * (chain[(i, j)] + chain[(i, j + n)] + sign * (chain[(i + n, j)] + chain[(i + n, j + n)])));
        let mut through = half(1.0).partial_piv_lu().inverse();
        let mut back = half(-1.0) * &through;
        for _ in 0..halvings {
            let between = Mat::<C>::from_fn(n, n, one) - &back * &back;
            let solved = between.partial_piv_lu().solve(&through);
            back = &back + &through * (&back * &solved);
            through = &through * &solved;
        }
        let flat = |m: &Mat<C>| (0..n * n).map(|e| m[(e / n, e % n)]).collect();
        (flat(&back), flat(&through))
    }

    /// The scattering matrix of the `2 n` ports at the angular frequency `omega`.
    pub(crate) fn at(&self, omega: f64) -> Vec<C> {
        let (n, m) = (self.n, 2 * self.n);
        let (back, through) = self.ends(C::new(0.0, omega * self.unit));
        (0..m * m).map(|e| (e / m, e % m)).map(|(i, j)| if i / n == j / n { &back } else { &through }[i % n * n + j % n]).collect()
    }

    /// The model of the transient analysis. The last few are remembered: a sweep or a bus asks for the same line
    /// again and again.
    pub(crate) fn model(&self) -> Arc<Delayed> {
        static KNOWN: Mutex<Vec<(Line, Arc<Delayed>)>> = Mutex::new(vec![]);
        let lock = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = lock().iter().find(|k| k.0 == *self) {
            return k.1.clone();
        }
        let model = Arc::new(on_own_threads(|| self.fit()));
        let mut known = lock();
        if known.len() >= 32 {
            known.remove(0);
        }
        known.push((self.clone(), model.clone()));
        model
    }

    fn fit(&self) -> Delayed {
        let n = self.n;
        // the delays of the modes
        let delay: Vec<f64> = (0..n).map(|k| (self.dz[k] * self.dy[k]).sqrt()).collect();
        let lossless = self.p.iter().chain(&self.h).all(|x| *x == 0.0);
        let still = self.dz.iter().chain(&self.dy).all(|x| *x == 0.0);
        let mut model = Delayed { n: 2 * n, parts: vec![], max_error: 0.0, rms_error: 0.0 };
        if lossless || still {
            let (back, through) = self.ends(ZERO);
            for from in 0..2 * n {
                for (values, end) in [(&back, from / n), (&through, 1 - from / n)] {
                    let outputs: Vec<Output> = (0..n).map(|i| Output { to: end * n + i, d: values[i * n + from % n].re, residues: vec![] }).filter(|o| if lossless { o.d.abs() > 0.5 } else { o.d != 0.0 }).collect();
                    let delay = if lossless { delay[from % n] * self.unit } else { 0.0 };
                    if !outputs.is_empty() {
                        model.parts.push(Part { from, delay, poles: vec![], outputs });
                    }
                }
            }
            return model;
        }
        let mut best: Option<(f64, f64, Fit, Fit)> = None;
        for (turns, poles, apart) in self.poles() {
            let w = self.frequencies(&delay, &poles);
            let s: Vec<C> = w.iter().map(|w| C::new(0.0, *w)).collect();
            let weight: Vec<f64> = w.iter().map(|w| if *w == 0.0 { 1e3 } else { 1.0 }).collect();
            // (both matrices are symmetric; the entries of the upper triangle)
            let values: Vec<(Vec<C>, Vec<C>)> = s.iter().map(|s| self.ends(*s)).collect();
            let upper: Vec<usize> = (0..n * n).filter(|e| e % n >= e / n).collect();
            let near = Fit::new(&poles, delays(&delay, &[0, 2, 4][..=turns], apart), &s, &upper.iter().map(|e| values.iter().map(|v| v.0[*e]).collect()).collect::<Vec<Vec<C>>>(), &weight);
            let far = Fit::new(&poles, delays(&delay, &[1, 3, 5][..=turns], apart), &s, &upper.iter().map(|e| values.iter().map(|v| v.1[*e]).collect()).collect::<Vec<Vec<C>>>(), &weight);
            let (max, rms) = (near.max.max(far.max), near.rms.max(far.rms));
            if best.as_ref().is_none_or(|b| max < 0.5 * b.0) {
                best = Some((max, rms, near, far));
            }
            if max <= if n == 1 { CLOSE } else { 10.0 * CLOSE } {
                break;
            }
        }
        let (max, rms, near, far) = best.expect("one set of poles at least");
        (model.max_error, model.rms_error) = (max, rms);
        for from in 0..2 * n {
            for (fit, end) in [(&near, from / n), (&far, 1 - from / n)] {
                fit.parts(n, from, end, self.unit, &mut model.parts);
            }
        }
        // The fit is so close that its largest singular value stays below one wherever the losses count. Between
        // points of nearly no loss it could be above by what the fit misses there: then all is scaled by that.
        let w = self.frequencies(&delay, &near.poles);
        let largest = w.par_windows(2).map(|w| norm(&model.at(C::new(0.0, 0.5 * (w[0] + w[1]) / self.unit)), 2 * n)).reduce(|| 1.0, f64::max);
        if largest > 1.0 + 1e-13 {
            for o in model.parts.iter_mut().flat_map(|p| &mut p.outputs) {
                o.d /= largest;
                o.residues.iter_mut().for_each(|r| *r /= largest);
            }
        }
        model
    }

    /// Sets of poles to try, each with how often the waves turn back that it counts.
    fn poles(&self) -> Vec<(usize, Vec<Pole>, f64)> {
        let spread = |lo: f64, hi: f64, per_decade: f64| -> Vec<Pole> {
            let count = (per_decade * (hi / lo).log10()).ceil().max(1.0) as usize;
            (0..=count).map(|k| Pole { re: -lo * (hi / lo).powf(k as f64 / count as f64), im: 0.0 }).collect()
        };
        if !self.has_delay() {
            // the time constants of a line that only diffuses go from r c down without end; those below 1e-9 of it
            // are left out
            return vec![(0, spread(0.5, 1e9, 6.0), APART)];
        }
        let m = self.damping();
        if self.heavy() {
            return [(0, 1.0, 4.0), (1, 1.0, 4.0), (1, 1.0, 7.0), (1, 8.0, 7.0)].map(|(turns, more, per)| (turns, spread(0.5 / m, more * m, per), APART)).to_vec();
        }
        let m = m.max(4.0);
        if self.n == 1 {
            return vec![(1, spread(0.02 * m, m, 6.0), APART), (2, spread(0.02 * m, m, 6.0), APART)];
        }
        // Modes of nearly one delay exchange what the losses couple in the time between their arrivals: each has a
        // tail of its own, with faster poles. (The sums of five delays of three modes are too many.)
        let fast = |more: f64| (1, spread(0.02 * m, more * m, 4.0), 0.1 * APART);
        let twice = (self.n == 2).then(|| (2, spread(0.02 * m, m, 6.0), 0.1 * APART));
        [fast(4.0)].into_iter().chain(twice).chain([fast(16.0), fast(64.0)]).collect()
    }

    /// The frequencies of the fit: zero, three decades below the lowest pole to two above the highest, and those
    /// at which the delays turn against each other.
    fn frequencies(&self, delay: &[f64], poles: &[Pole]) -> Vec<f64> {
        let (lo, hi) = poles.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), p| (lo.min(-p.re), hi.max(-p.re)));
        let (lo, hi) = (1e-3 * lo, 100.0 * hi);
        let decades = (hi / lo).log10();
        let mut w: Vec<f64> = (0..=(40.0 * decades) as usize).map(|k| lo * 10f64.powf(k as f64 / 40.0)).collect();
        if self.has_delay() {
            // Evenly over the first turns of all delays; then scattered (by the golden ratio, so that no two delays
            // look alike) to where those that are nearly equal have turned against each other too.
            let longest = delay.iter().copied().fold(0.0, f64::max);
            let even = 120.0 / longest;
            let apart = delay.iter().enumerate().flat_map(|(i, a)| delay[..i].iter().map(move |b| (a - b).abs())).filter(|d| *d > SAME).fold(longest, f64::min);
            let end = hi.max(20.0 / apart).max(10.0 * even);
            w.extend((1..=1200).map(|k| k as f64 / 1200.0 * even));
            w.extend((1..=800).map(|k| even * (end / even).powf((k as f64 * 0.618_033_988_75).fract())));
        }
        w.push(0.0);
        w.sort_by(f64::total_cmp);
        w
    }
}

/// Two delays that differ by less, relative to the longest, are one.
const SAME: f64 = 1e-9;

/// How far apart two delays are, relative to the longest, for each to have a tail of its own.
const APART: f64 = 0.02;

/// The delays after which a wave leaves that has crossed the line so many times, each time in any of the modes;
/// and whether a tail follows. A wave that crosses once arrives as an impulse, which keeps its delay in any case.
/// One that has been turned back by the losses on its way arrives as a step at most, and the more often it turned
/// the smaller. Of several with nearly the same delay the first stands for all, and so does the tail behind the
/// first of several impulses.
fn delays(delay: &[f64], crossings: &[usize], apart: f64) -> Vec<(f64, bool)> {
    let mut all: Vec<(f64, bool)> = vec![];
    for count in crossings {
        let mut sums = vec![0.0];
        for _ in 0..*count {
            sums = sums.iter().flat_map(|s| delay.iter().map(move |d| s + d)).collect();
        }
        sums.sort_by(f64::total_cmp);
        sums.dedup_by(|a, b| *a - *b <= SAME);
        let apart = if *count > 2 { 5.0 * apart } else { apart };
        let mut last = f64::NEG_INFINITY;
        for sum in sums {
            let tail = sum - last >= apart;
            if tail {
                last = sum;
            }
            if tail || *count == 1 {
                all.push((sum, tail));
            }
        }
    }
    all
}

/// Functions of the frequency as sums over delays, with the same poles for all.
struct Fit {
    /// Each with whether the poles follow it, or a constant alone.
    delays: Vec<(f64, bool)>,
    poles: Vec<Pole>,
    /// For each delay the residues (relative to the poles) and the constant, one column per function.
    x: Mat<f64>,
    max: f64,
    rms: f64,
}

impl Fit {
    /// From the values `f` of the functions at the points `s`. Every fourth point is left out of the fit and
    /// only judges it.
    fn new(poles: &[Pole], delays: Vec<(f64, bool)>, s: &[C], f: &[Vec<C>], weight: &[f64]) -> Fit {
        let row = |s: C, row: &mut Vec<C>| {
            row.clear();
            for (d, tail) in &delays {
                let turn = (-s * *d).exp();
                if *tail {
                    row.extend(poles.iter().map(|p| turn * -p.re / (s - p.re)));
                }
                row.push(turn);
            }
        };
        let rows: Vec<Vec<C>> = s.iter().map(|s| {
            let mut out = vec![];
            row(*s, &mut out);
            out
        }).collect();
        let used: Vec<usize> = (0..s.len()).filter(|k| k % 4 != 3).collect();
        let (k, m) = (used.len(), rows[0].len());
        let part = |v: C, i: usize| if i < k { v.re } else { v.im };
        let entry = |i: usize, j: usize| weight[used[i % k]] * part(rows[used[i % k]][j], i);
        let size: Vec<f64> = (0..m).map(|j| (0..2 * k).map(|i| entry(i, j).powi(2)).sum::<f64>().sqrt()).collect();
        // Tails that nearly cancel each other could take any size: of the solutions as good as the best, the one
        // with small coefficients (a ridge).
        let a = Mat::<f64>::from_fn(2 * k + m, m, |i, j| if i < 2 * k { entry(i, j) / size[j] } else if i - 2 * k == j { RIDGE } else { 0.0 });
        let b = Mat::<f64>::from_fn(2 * k + m, f.len(), |i, e| if i < 2 * k { weight[used[i % k]] * part(f[e][used[i % k]], i) } else { 0.0 });
        let mut x = tall_solution(a, b);
        (0..m).for_each(|j| (0..f.len()).for_each(|e| x[(j, e)] /= size[j]));
        let (mut max, mut sum) = (0.0f64, 0.0);
        for (e, f) in f.iter().enumerate() {
            for (row, f) in rows.iter().zip(f) {
                let off = (row.iter().enumerate().map(|(j, v)| v * x[(j, e)]).sum::<C>() - f).norm_sqr();
                max = if off.is_finite() { max.max(off.sqrt()) } else { f64::INFINITY };
                sum += off;
            }
        }
        Fit { delays, poles: poles.to_vec(), x, max, rms: (sum / (s.len() * f.len()) as f64).sqrt() }
    }

    /// The parts for the wave into the port `from` that leave at the end `end` (0 or 1), in seconds.
    fn parts(&self, n: usize, from: usize, end: usize, unit: f64, parts: &mut Vec<Part>) {
        let mut at = 0;
        for (delay, tail) in &self.delays {
            let poles = if *tail { &self.poles[..] } else { &[] };
            let outputs: Vec<Output> = (0..n).map(|i| {
                // the place of (i, j) in the upper triangle
                let (a, b) = (i.min(from % n), i.max(from % n));
                let e = a * n + b - a * (a + 1) / 2;
                let x = |q: usize| self.x[(at + q, e)];
                Output { to: end * n + i, d: x(poles.len()), residues: poles.iter().enumerate().map(|(q, p)| C::new(-p.re * x(q) / unit, 0.0)).collect() }
            }).collect();
            at += poles.len() + 1;
            parts.push(Part { from, delay: delay * unit, poles: poles.iter().map(|p| Pole { re: p.re / unit, im: 0.0 }).collect(), outputs });
        }
    }
}

/// The least-squares solution of a tall system, on one thread. (The solver that faer has ready asks every thread of
/// the machine at each of the thousands of small systems of a fit: 3 s instead of 3 ms for one line on a busy
/// computer with 128.)
fn tall_solution(mut a: Mat<f64>, mut b: Mat<f64>) -> Mat<f64> {
    use faer::linalg::qr::no_pivoting::{factor, solve};
    let (m, n) = (a.nrows(), a.ncols());
    let block = factor::recommended_block_size::<f64>(m, n);
    let mut coefficients = Mat::<f64>::zeros(block, n);
    let work = factor::qr_in_place_scratch::<f64>(m, n, block, Par::Seq, Default::default()).or(solve::solve_lstsq_in_place_scratch::<f64>(m, n, block, b.ncols(), Par::Seq));
    let mut work = MemBuffer::new(work);
    factor::qr_in_place(a.as_mut(), coefficients.as_mut(), Par::Seq, MemStack::new(&mut work), Default::default());
    solve::solve_lstsq_in_place(a.as_ref(), coefficients.as_ref(), a.as_ref().subrows(0, n), b.as_mut(), Par::Seq, MemStack::new(&mut work));
    b.resize_with(n, b.ncols(), |_, _| 0.0);
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delayed::exact::inverse;
    use crate::engine::Engine;
    use crate::parse::ParseOptions;
    use crate::run::{Table, simulate};
    use std::f64::consts::PI;

    fn run(netlist: &str) -> Vec<Table> {
        let (t, warnings) = simulate(&format!("a line\n{netlist}"), &[], &ParseOptions::default()).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        t
    }

    /// The voltage at the far end (and at the near one) of a line `[r, l, g, c]` of the length `len` for one volt
    /// behind `rs`, with `rl` at the far end, from the chain matrix of the telegraph equations.
    fn ends([r, l, g, c]: [f64; 4], len: f64, rs: f64, rl: f64, s: C) -> (C, C) {
        let (z, y) = ((r + s * l) * len, (g + s * c) * len);
        let gamma = (z * y).sqrt();
        let sinch = if gamma.norm() < 1e-4 { 1.0 + gamma * gamma / 6.0 } else { gamma.sinh() / gamma };
        // (far out in the left or right half plane the hyperbolic functions overflow; the voltage is then zero)
        let (a, b, d) = (gamma.cosh(), z * sinch, y * sinch);
        let far = 1.0 / (a + b / rl + rs * (d + a / rl));
        if far.is_finite() { (far, far * (a + b / rl)) } else { (ZERO, 1.0 / (1.0 + rs * (y / z).sqrt())) }
    }

    /// Low losses, losses about equal to the characteristic impedance, a leaky one, a long line of nothing but
    /// losses at its far end, no inductance, neither of the two.
    const LINES: [(&str, [f64; 4], f64); 6] = [
        ("low", [5.0, 300e-9, 0.0, 120e-12], 0.5),
        ("middle", [60.0, 300e-9, 0.0, 120e-12], 1.0),
        ("leaky", [20.0, 300e-9, 5e-3, 120e-12], 1.0),
        ("long", [60.0, 300e-9, 0.0, 120e-12], 40.0),
        ("rc", [1e5, 0.0, 0.0, 200e-12], 1e-3),
        ("rg", [100.0, 0.0, 0.01, 0.0], 2.0),
    ];

    #[test]
    fn the_small_signal_analyses_solve_the_telegraph_equations() {
        for (name, par, len) in LINES {
            let [r, l, g, c] = par;
            let t = run(&format!("V1 s 0 dc 1 ac 1\nRs s a 30\nO1 a 0 b 0 m\nRl b 0 200\n.model m ltra r={r:e} l={l:e} g={g:e} c={c:e} len={len}\n.op\n.ac dec 20 1k 100g\n"));
            let dc = ends(par, len, 30.0, 200.0, ZERO);
            assert!((t[0].signal("v(b)").unwrap()[0] - dc.0.re).abs() < 1e-9 && (t[0].signal("v(a)").unwrap()[0] - dc.1.re).abs() < 1e-9, "{name}: {:?} {dc:?}", t[0].signal("v(b)"));
            for (node, far) in [("v(b)", true), ("v(a)", false)] {
                let i = t[1].names.iter().position(|n| n == node).unwrap();
                for (k, f) in t[1].sweep.iter().enumerate() {
                    let truth = ends(par, len, 30.0, 200.0, C::new(0.0, 2.0 * PI * f));
                    let got = C::new(t[1].data[i][k], t[1].imag.as_ref().unwrap()[i][k]);
                    assert!((got - if far { truth.0 } else { truth.1 }).norm() < 1e-9, "{name} {node} at {f:e}: {got} {truth:?}");
                }
            }
        }
    }

    /// The largest distance of the far and the near end from the exact answer to a ramp.
    fn off(par: [f64; 4], len: f64, [rs, rl]: [f64; 2], rise: f64, step: f64, times: &[f64], options: &str) -> ([f64; 2], usize) {
        let [r, l, g, c] = par;
        let stop = times[times.len() - 1] * 1.001;
        let t = run(&format!("V1 s 0 pulse(0 1 0 {rise:e} 1 1 2)\nRs s a {rs}\nO1 a 0 b 0 m\nRl b 0 {rl:e}\n.model m ltra r={r:e} l={l:e} g={g:e} c={c:e} len={len}\n.options {options}\n.tran {step:e} {stop:e}\n"));
        let time = &t[0].sweep;
        (["v(b)", "v(a)"].map(|node| {
            let truth = inverse(|s| {
                let v = ends(par, len, rs, rl, s);
                (if node == "v(b)" { v.0 } else { v.1 }) * (1.0 - (-s * rise).exp()) / (s * s * rise)
            }, times, 2.0 * stop, 400.0 / rise);
            let v = t[0].signal(node).unwrap();
            times.iter().zip(&truth).map(|(x, truth)| {
                let k = time.partition_point(|t| t < x).min(v.len() - 1);
                (v[k - 1] + (v[k] - v[k - 1]) * (x - time[k - 1]) / (time[k] - time[k - 1]) - truth).abs()
            }).fold(0.0, f64::max)
        }), time.len())
    }

    #[test]
    fn a_ramp_through_a_line_is_the_inverse_laplace_transform() {
        for (name, par, len) in LINES {
            let [r, l, _, c] = par;
            // the time scale of the line: its delay, or what diffusion takes
            let td = if l > 0.0 { len * (l * c).sqrt() } else { (r * c * len * len).max(1e-9) };
            let stop = if name == "long" { 60.0 } else { 20.0 } * td;
            let times: Vec<f64> = (1..=400).map(|k| (k as f64 - 0.363) / 400.0 * stop).collect();
            for ends in [[30.0, 200.0], [1.0, 1e6]] {
                let (off, points) = off(par, len, ends, 0.1 * td, td / 50.0, &times, "reltol=1e-4");
                // (ngspice 45.2, `.model m ltra ... rel=1 abs=1`, with the same netlists: 8e-5 to 2e-3 at the far end,
                // but 1.4e-2 for "low" and 0.22 for "long" with the open end)
                assert!(off[0] < 1e-3 && off[1] < 2e-4, "{name} {ends:?}: {off:?}");
                assert!(points < 4000, "{name} {ends:?}: {points} points");
            }
        }
    }

    #[test]
    fn a_wave_between_reflections_keeps_what_the_line_leaves_it() {
        // 1 ohm at one end and nothing at the other: 91 % of a wave stays after a round trip without losses, and the
        // line of 0.5 ohm takes another 1 %. After 200 of them the end rests at the voltage of the source.
        let (par, len) = ([1.0, 300e-9, 0.0, 120e-12], 0.5);
        let td = len * (300e-9f64 * 120e-12).sqrt();
        let times: Vec<f64> = (0..200).map(|k| (k as f64 * 2.0 + 0.7) * td).collect();
        let (first, _) = off(par, len, [1.0, 1e9], 0.2 * td, td / 10.0, &times, "reltol=1e-3");
        assert!(first[0] < 5e-3 && first[1] < 1e-3, "{first:?}");
        // without losses the element is the ideal line: the same waveform, also over hundreds of reflections
        let net = |line: &str| format!("V1 s 0 pulse(0 1 0 0.3n 0.3n 4n 100n)\nRs s a 1\n{line}\nRl b 0 1k\n.tran 0.1n 600n\n");
        let (own, ideal) = (run(&net("O1 a 0 b 0 m\n.model m ltra r=0 l=250n g=0 c=100p len=0.4")), run(&net("T1 a 0 b 0 z0=50 td=2n")));
        assert_eq!(own[0].sweep, ideal[0].sweep);
        let (own, ideal) = (own[0].signal("v(b)").unwrap(), ideal[0].signal("v(b)").unwrap());
        let worst = own.iter().zip(ideal).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-9 && ideal.iter().any(|v| *v > 1.5), "{worst:e}");
    }

    #[test]
    fn nothing_arrives_before_the_delay_and_the_end_rests_at_its_resistance() {
        // 60 ohm of resistance, delay 6 ns; and 2400 ohm, 240 ns
        for (len, td) in [(1.0, 6e-9), (40.0, 240e-9)] {
            let t = run(&format!("V1 s 0 pulse(0 1 0 {:e} 1 1 2)\nRs s a 30\nO1 a 0 b 0 m\nRl b 0 200\n.model m ltra r=60 l=300n g=0 c=120p len={len}\n.tran {:e} {:e}\n", 0.05 * td, td / 20.0, 400.0 * td));
            let v = t[0].signal("v(b)").unwrap();
            assert!(t[0].sweep.iter().zip(v).filter(|(t, _)| **t < td * (1.0 - 1e-9)).all(|(_, v)| v.abs() < 1e-12), "{len}");
            // (there is a time point where each end of the ramp arrives, the one that begins at t = 0 too; of the
            // corner that has crossed 2400 ohm nothing is left)
            for corner in [td, 1.05 * td] {
                assert!(len > 1.0 || t[0].sweep.iter().any(|t| (t - corner).abs() < 1e-6 * td), "{len}: {corner:e}");
            }
            assert!((v[v.len() - 1] - 200.0 / (230.0 + 60.0 * len)).abs() < 1e-5, "{len}: {}", v[v.len() - 1]);
        }
    }

    #[test]
    fn the_noise_of_a_line_is_that_of_its_losses() {
        // everything at one temperature: the noise at a node is 4 k T times the real part of the impedance there
        // (Nyquist), whatever the line
        for (name, par, len) in LINES {
            let [r, l, g, c] = par;
            let t = run(&format!("V1 s 0 dc 0 ac 1\nI1 0 b dc 0 ac 0\nRs s a 30\nO1 a 0 b 0 m\nRl b 0 200\n.model m ltra r={r:e} l={l:e} g={g:e} c={c:e} len={len}\n.temp 50\n.noise v(b) v1 dec 3 1k 10g\n"));
            for (k, f) in t[0].sweep.iter().enumerate() {
                // the impedance at b: the line with 30 ohm at the other end, beside 200 ohm
                let s = C::new(0.0, 2.0 * PI * f);
                let (z, y) = ((r + s * l) * len, (g + s * c) * len);
                let gamma = (z * y).sqrt();
                let tanhc = if gamma.norm() < 1e-4 { 1.0 - gamma * gamma / 3.0 } else if gamma.re > 300.0 { 1.0 / gamma } else { gamma.tanh() / gamma };
                let back = (30.0 + z * tanhc) / (1.0 + 30.0 * y * tanhc);
                let nyquist = 4.0 * 1.380649e-23 * 323.15 * (1.0 / (1.0 / back + 1.0 / 200.0)).re;
                let got = t[0].signal("onoise").unwrap()[k];
                assert!((got / nyquist - 1.0).abs() < 1e-9, "{name} at {f:e}: {got:e} {nyquist:e}");
                assert!(t[0].signal("onoise(o1:thermal)").unwrap()[k] >= 0.0);
            }
        }
    }

    #[test]
    fn a_line_in_the_other_analyses() {
        let line = "V1 s 0 dc 1 ac 1 sin(0 1 100meg)\nRs s a 30\nO1 a 0 b 0 m\nRl b 0 200\n.model m ltra r=20 l=300n g=1m c=120p len=1\n";
        let mut e = Engine::new(crate::parse::parse(&format!("a line\n{line}")).unwrap()).unwrap();
        // what needs a finite state refuses the line by name
        assert!(format!("{:#}", e.pz(1, 0, "v1").unwrap_err()).contains("lumped elements"));
        assert!(format!("{:#}", e.pss(&crate::periodic::PssOptions { period: Some(1e-8), ..Default::default() }).unwrap_err()).contains("does not support o1"));
        assert!(format!("{:#}", e.transient_noise(&serde_json::from_value(serde_json::json!({ "tstep": 1e-10, "tstop": 1e-8, "tstart": 0.0, "uic": false, "seed": 1 })).unwrap()).unwrap_err()).contains("transmission lines"));
        let op = e.op().unwrap();
        assert!(e.small_signal(&op.x).is_none());
        // harmonic balance has it at every harmonic
        let t = e.hb(&crate::harmonic::HbOptions { frequencies: vec![100e6], harmonics: vec![2], guard: 0, tstab: 0.0 }).unwrap();
        let i = t.names.iter().position(|n| n == "v(b)").unwrap();
        // (half the amplitude at either sign of the frequency; a sine is -j)
        let got = C::new(t.data[i][1], t.imag.as_ref().unwrap()[i][1]);
        let want = ends([20.0, 300e-9, 1e-3, 120e-12], 1.0, 30.0, 200.0, C::new(0.0, 2e8 * PI)).0 * C::new(0.0, -0.5);
        assert!((got - want).norm() < 1e-9, "{got} {want}");
        // the sensitivity to r, l, g, c and the length, against differences of the closed form
        let t = run(&format!("{line}.sens v(b)\n.sens v(b) ac lin 1 100meg 100meg\n"));
        let (par, len) = ([20.0, 300e-9, 1e-3, 120e-12], 1.0);
        for (k, name) in ["r", "l", "g", "c", "len"].into_iter().enumerate() {
            for (t, f) in t.iter().zip([0.0, 1e8]) {
                let at = |factor: f64| {
                    let (mut par, mut len) = (par, len);
                    *par.iter_mut().chain([&mut len]).nth(k).unwrap() *= factor;
                    ends(par, len, 30.0, 200.0, C::new(0.0, 2.0 * PI * f)).0
                };
                let size = if k < 4 { par[k] } else { len };
                let want = (at(1.0 + 1e-6) - at(1.0 - 1e-6)) / (2e-6 * size);
                let i = t.names.iter().position(|n| n.contains(&format!("o1_{name}"))).unwrap_or_else(|| panic!("{:?}", t.names));
                let got = C::new(t.data[i][0], t.imag.as_ref().map_or(0.0, |v| v[i][0]));
                assert!((got - want).norm() < 1e-6 * at(1.0).norm() / size + 1e-6 * want.norm(), "{name} at {f:e}: {got} {want}");
            }
        }
    }

    #[test]
    fn a_coupled_pair_in_the_other_analyses() {
        let pair = "V1 s 0 dc 1 ac 1 sin(0 1 100meg)\nR1 s a1 30\nR2 a2 0 30\nP1 a1 a2 0 b1 b2 0 m\nR3 b1 0 200\nR4 b2 0 200\n.model m cpl r=20 2 20 l=300n 60n 300n g=1m -0.2m 1m c=120p -15p 120p length=1\n";
        let mut e = Engine::new(crate::parse::parse(&format!("a pair\n{pair}")).unwrap()).unwrap();
        assert!(format!("{:#}", e.pz(1, 0, "v1").unwrap_err()).contains("lumped elements"));
        assert!(format!("{:#}", e.pss(&crate::periodic::PssOptions { period: Some(1e-8), ..Default::default() }).unwrap_err()).contains("does not support p1"));
        assert!(format!("{:#}", e.transient_noise(&serde_json::from_value(serde_json::json!({ "tstep": 1e-10, "tstop": 1e-8, "tstart": 0.0, "uic": false, "seed": 1 })).unwrap()).unwrap_err()).contains("transmission lines"));
        let op = e.op().unwrap();
        assert!(e.small_signal(&op.x).is_none());
        // harmonic balance: the even mode has the sum of the terms of a row, the odd mode their difference
        let t = e.hb(&crate::harmonic::HbOptions { frequencies: vec![100e6], harmonics: vec![2], guard: 0, tstab: 0.0 }).unwrap();
        let mode = |k: f64| ends([20.0 + k * 2.0, 300e-9 + k * 60e-9, 1e-3 - k * 0.2e-3, 120e-12 - k * 15e-12], 1.0, 30.0, 200.0, C::new(0.0, 2e8 * PI)).0;
        for (node, sign) in [("v(b1)", 1.0), ("v(b2)", -1.0)] {
            let i = t.names.iter().position(|n| n == node).unwrap();
            let got = C::new(t.data[i][1], t.imag.as_ref().unwrap()[i][1]);
            let want = 0.5 * (mode(1.0) + sign * mode(-1.0)) * C::new(0.0, -0.5);
            assert!((got - want).norm() < 1e-9, "{node}: {got} {want}");
        }
        // the sensitivities to the other elements, against differences: the pair has none of its own
        let t = run(&format!("{pair}.sens v(b2) ac lin 1 100meg 100meg\n"));
        assert!(!t[0].names.iter().any(|n| n.contains("p1")), "{:?}", t[0].names);
        let i = t[0].names.iter().position(|n| n.contains("r4")).unwrap();
        let at = |r4: f64| {
            let t = run(&format!("{}.ac lin 1 100meg 100meg\n", pair.replace("R4 b2 0 200", &format!("R4 b2 0 {r4}"))));
            let i = t[0].names.iter().position(|n| n == "v(b2)").unwrap();
            C::new(t[0].data[i][0], t[0].imag.as_ref().unwrap()[i][0])
        };
        let (got, want) = (C::new(t[0].data[i][0], t[0].imag.as_ref().unwrap()[i][0]), (at(200.01) - at(199.99)) / 0.02);
        assert!((got - want).norm() < 1e-6 * want.norm(), "{got} {want}");
    }

    #[test]
    fn what_no_line_is_made_of_is_refused() {
        let read = |lines: &str| crate::parse::parse(&format!("a line\nV1 a 0 1\nR1 b 0 50\n{lines}\n.op\n.end\n"));
        for (lines, why) in [
            ("O1 a 0 b 0 m\n.model m ltra r=1 l=1n len=1", "r and c"),
            ("O1 a 0 b 0 m\n.model m ltra l=1n c=1p", "no length"),
            ("O1 a 0 b 0 m\n.model m ltra l=1n c=-1p len=1", "not negative"),
            ("O1 a 0 b 0 m\n.model m txl l=1n c=1p r=0 g=0 length=1", "takes ltra"),
            ("O1 a 0 b 0 m", "is not defined"),
            ("O1 a 0 b", "too few"),
        ] {
            let e = format!("{:#}", read(lines).unwrap_err());
            assert!(e.contains(why), "{lines}: {e}");
        }
        // the words of SPICE's convolution are read; what the line does not know is said
        let c = read("O1 a 0 b 0 m ic=0,0,0,0\n.model m ltra rel=1.2 r=1 nocontrol l=1n c=1p steplimit len=2 compactrel=1e-3 mixedinterp color=3").unwrap();
        assert!(c.warnings.len() == 2 && c.warnings.iter().any(|w| w.contains("ic") && w.contains("lossy line")) && c.warnings.iter().any(|w| w.contains("color")), "{:?}", c.warnings);
        // a Y element with a txl model is the same line; m of them stand side by side
        let c = read(".subckt x p q\nY1 p 0 q 0 m len=3\n.ends\nX1 a b x m=2\n.model m txl r=1 l=4n g=1m c=8p length=2").unwrap();
        let Some(crate::circuit::Kind::Line { r, l, g, c, len, .. }) = c.devices.iter().map(|d| &d.kind).find(|k| matches!(k, crate::circuit::Kind::Line { .. })) else { panic!() };
        assert_eq!((r[0], l[0], g[0], c[0], *len), (0.5, 2e-9, 2e-3, 16e-12, 3.0));
    }

    /// A symmetric pair: l, c and r with their coupling, 0.3 m. In its even mode the conductors do the same, in its
    /// odd mode the opposite; each mode is a line of its own.
    const PAIR: &str = "p1 a1 a2 0 b1 b2 0 pair length=0.3\n.model pair cpl r=8 1 8 l=300n 60n 300n g=1m -0.2m 1m c=120p -15p 120p length=1\n";
    const EVEN: [f64; 4] = [9.0, 360e-9, 0.8e-3, 105e-12];
    const ODD: [f64; 4] = [7.0, 240e-9, 1.2e-3, 135e-12];

    #[test]
    fn a_symmetric_pair_is_its_even_and_its_odd_mode() {
        // one conductor driven through 40 ohm, all other ends at 40 ohm and 70 ohm
        let net = format!("V1 s 0 dc 1 ac 1 pulse(0 1 0 0.1n 1 1 2)\nR1 s a1 40\nR2 a2 0 40\n{PAIR}R3 b1 0 70\nR4 b2 0 70\n");
        let t = run(&format!("{net}.op\n.ac dec 20 1k 100g\n.noise v(b2) v1 dec 5 1k 10g\n.tran 20p 40n\n"));
        let modes = |s: C| {
            let (even, odd) = (ends(EVEN, 0.3, 40.0, 70.0, s), ends(ODD, 0.3, 40.0, 70.0, s));
            [("v(b1)", 0.5 * (even.0 + odd.0)), ("v(b2)", 0.5 * (even.0 - odd.0)), ("v(a1)", 0.5 * (even.1 + odd.1)), ("v(a2)", 0.5 * (even.1 - odd.1))]
        };
        for (k, (node, want)) in modes(ZERO).into_iter().enumerate() {
            assert!((t[0].signal(node).unwrap()[0] - want.re).abs() < 1e-9, "{node}");
            let i = t[1].names.iter().position(|n| n == node).unwrap();
            for (j, f) in t[1].sweep.iter().enumerate() {
                let (got, want) = (C::new(t[1].data[i][j], t[1].imag.as_ref().unwrap()[i][j]), modes(C::new(0.0, 2.0 * PI * f))[k].1);
                assert!((got - want).norm() < 1e-9, "{node} at {f:e}: {got} {want}");
            }
            // a ramp of 0.1 ns, delays of 1.8 and 1.7 ns, through 40 ns of reflections (0.09 V of crosstalk)
            let times: Vec<f64> = (1..=300).map(|k| (k as f64 - 0.363) / 300.0 * 40e-9).collect();
            let truth = inverse(|s| modes(s)[k].1 * (1.0 - (-s * 0.1e-9).exp()) / (s * s * 0.1e-9), &times, 80e-9, 4e12);
            let (time, v) = (&t[3].sweep, t[3].signal(node).unwrap());
            for (x, truth) in times.iter().zip(&truth) {
                let k = time.partition_point(|t| t < x).min(v.len() - 1);
                let got = v[k - 1] + (v[k] - v[k - 1]) * (x - time[k - 1]) / (time[k] - time[k - 1]);
                assert!((got - truth).abs() < 5e-4, "{node} at {x:e}: {got} {truth}");
            }
        }
        // the thermal noise at b2 is that of the real part of the impedance there: the mean of the two modes'
        for (k, f) in t[2].sweep.iter().enumerate() {
            let s = C::new(0.0, 2.0 * PI * f);
            let z = |[r, l, g, c]: [f64; 4]| {
                let (z, y) = ((r + s * l) * 0.3, (g + s * c) * 0.3);
                let gamma = (z * y).sqrt();
                let tanhc = gamma.tanh() / gamma;
                1.0 / ((1.0 + 40.0 * y * tanhc) / (40.0 + z * tanhc) + 1.0 / 70.0)
            };
            let nyquist = 4.0 * 1.380649e-23 * 300.15 * 0.5 * (z(EVEN) + z(ODD)).re;
            assert!((t[2].signal("onoise").unwrap()[k] / nyquist - 1.0).abs() < 1e-9, "{f:e}");
        }
    }

    #[test]
    fn a_pair_without_losses_is_two_ideal_lines() {
        // the modes of 300n / 60n and 120p / -15p over 0.5 m as T lines: even 58.55 ohm and 3.074 ns, odd 42.16 ohm and
        // 2.846 ns; the voltages of the pair are half the sum and half the difference
        let line = |name: &str, l: f64, c: f64| format!("R{name}s s a{name} 20\nT{name} a{name} 0 b{name} 0 z0={:e} td={:e}\nR{name}l b{name} 0 300\n", (l / c).sqrt(), 0.5 * (l * c).sqrt());
        let source = "V1 s 0 pulse(0 1 0 0.2n 0.2n 3n 60n)\n";
        let ideal = run(&format!("{source}{}{}.options reltol=1e-5\n.tran 10p 100n 0 10p\n", line("e", 360e-9, 105e-12), line("o", 240e-9, 135e-12)));
        let pair = run(&format!("{source}R1 s a1 20\nR2 a2 0 20\nP1 a1 a2 0 b1 b2 0 m\nR3 b1 0 300\nR4 b2 0 300\n.model m cpl r=0 0 0 l=300n 60n 300n g=0 0 0 c=120p -15p 120p length=0.5\n.options reltol=1e-5\n.tran 10p 100n 0 10p\n"));
        let at = |t: &Table, node: &str, x: f64| {
            let (time, v) = (&t.sweep, t.signal(node).unwrap());
            let k = time.partition_point(|t| *t < x);
            v[k - 1] + (v[k] - v[k - 1]) * (x - time[k - 1]) / (time[k] - time[k - 1])
        };
        let mut largest = 0.0f64;
        for k in 1..2000 {
            let x = (k as f64 + 0.31) * 0.05e-9 - 0.01e-9;
            let (even, odd) = (at(&ideal[0], "v(be)", x), at(&ideal[0], "v(bo)", x));
            let got = [at(&pair[0], "v(b1)", x), at(&pair[0], "v(b2)", x)];
            // (to the relative tolerance of both runs: a corner that bends less has no time point of its own)
            assert!((got[0] - 0.5 * (even + odd)).abs() < 1e-5 && (got[1] - 0.5 * (even - odd)).abs() < 1e-5, "{x:e}: {got:?} {even} {odd}");
            largest = largest.max(got[1].abs());
        }
        assert!(largest > 0.1, "{largest}");
    }

    #[test]
    fn the_time_points_of_a_reflecting_bus_stay_few() {
        // four open conductors without losses: each reflection splits every corner between modes of different delays,
        // and a time point for each of them would make hundreds of thousands
        let (mut net, mut ends) = (String::new(), [String::new(), String::new()]);
        for k in 0..4 {
            net += &format!("V{k} s{k} 0 pulse(0 {} 0.1n 0.1n 0.1n 2n 5n)\nR{k} s{k} a{k} 10\nC{k} b{k} 0 0.2p\n", 1 - k % 2);
            ends[0] += &format!("a{k} ");
            ends[1] += &format!("b{k} ");
        }
        net += &format!("P1 {}0 {}0 m\n.model m cpl r=0 0 0 0 0 0 0 0 0 0 l=300n 50n 10n 2n 300n 50n 10n 300n 50n 300n\n+ g=0 0 0 0 0 0 0 0 0 0 c=120p -12p -2.4p -0.48p 120p -12p -2.4p 120p -12p 120p length=0.2\n", ends[0], ends[1]);
        let t = run(&format!("{net}.tran 20p 50n\n"));
        // (2500 steps of 20 ps, and a few more behind each corner)
        assert!(t[0].sweep.len() < 15_000, "{}", t[0].sweep.len());
    }

    #[test]
    fn a_line_with_reflections_takes_few_time_points_and_keeps_its_accuracy() {
        // two lines in a row between ends that do not match, with diodes: every corner comes back many times, and only
        // those that the tolerance would notice get a time point
        let net = |set: &str| format!("V1 s 0 pulse(0 4 1n 1n 1n 20n 40n)\nR1 s a 10\nO1 a 0 b 0 m\nO2 b 0 c 0 m\nC1 c 0 1p\nD1 0 c dm\nD2 c d dm\nV2 d 0 5\n.model dm d cjo=1p\n.model m ltra r=0.2 l=9.13n c=3.65p len=12\n{set}\n.tran 0.1n 60n\n");
        let (default, strict) = (run(&net("")), run(&net(".options reltol=1e-5")));
        let (t, v) = (&default[0].sweep, default[0].signal("v(c)").unwrap());
        let (exact, w) = (&strict[0].sweep, strict[0].signal("v(c)").unwrap());
        let square = t.iter().zip(v).map(|(t, v)| {
            let k = exact.partition_point(|u| u < t).clamp(1, exact.len() - 1);
            (v - w[k - 1] - (w[k] - w[k - 1]) * (t - exact[k - 1]) / (exact[k] - exact[k - 1])).powi(2)
        }).sum::<f64>() / t.len() as f64;
        assert!(t.len() < 4000 && square.sqrt() < 0.02, "{} points, {:e} V", t.len(), square.sqrt());
    }

    /// `exp(m)` by its series and squaring.
    fn exponential(m: &Mat<C>) -> Mat<C> {
        let n = m.nrows();
        let halvings = (m.norm_l2() / 0.1).log2().ceil().max(0.0) as i32;
        let m = m * faer::Scale(C::new(0.5f64.powi(halvings), 0.0));
        let one = Mat::<C>::from_fn(n, n, |i, j| if i == j { C::new(1.0, 0.0) } else { ZERO });
        let mut e = one.clone();
        for k in (1..16).rev() {
            e = &one + &m * &e * faer::Scale(C::new(1.0 / k as f64, 0.0));
        }
        for _ in 0..halvings {
            e = &e * &e;
        }
        e
    }

    #[test]
    fn three_unequal_lines_solve_the_matrix_equations() {
        // three conductors that nothing is symmetric in, against the exponential of [0 z; y 0]
        let r = [[4.0, 0.5, 0.2], [0.5, 9.0, 0.5], [0.2, 0.5, 20.0]];
        let l = [[320e-9, 70e-9, 25e-9], [70e-9, 280e-9, 60e-9], [25e-9, 60e-9, 410e-9]];
        let g = [[1e-3, -1e-4, 0.0], [-1e-4, 5e-4, 0.0], [0.0, 0.0, 2e-3]];
        let c = [[110e-12, -14e-12, -2e-12], [-14e-12, 140e-12, -11e-12], [-2e-12, -11e-12, 90e-12]];
        let list = |m: &[[f64; 3]; 3]| (0..3).flat_map(|i| (i..3).map(move |j| m[i][j])).map(|x| format!("{x:e} ")).collect::<String>();
        let (rs, rl) = ([25.0, 50.0, 100.0], [80.0, 1e4, 60.0]);
        let mut net = "V1 s1 0 ac 1 dc 1 pulse(0 1 0 0.2n 1 1 2)\nV2 s2 0 0\nV3 s3 0 0\n".to_string();
        for k in 0..3 {
            net += &format!("Ra{0} s{0} a{0} {1}\nRb{0} b{0} 0 {2}\n", k + 1, rs[k], rl[k]);
        }
        net += &format!("P1 a1 a2 a3 0 b1 b2 b3 0 m\n.model m cpl r={} l={} g={} c={} length=0.4\n", list(&r), list(&l), list(&g), list(&c));
        let far = |s: C| -> [C; 3] {
            let m = Mat::<C>::from_fn(6, 6, |i, j| 0.4 * if i < 3 && j >= 3 { r[i][j - 3] + s * l[i][j - 3] } else if i >= 3 && j < 3 { g[i - 3][j] + s * c[i - 3][j] } else { ZERO });
            let e = exponential(&m);
            // v1 = E11 v2 + E12 i2, i1 = E21 v2 + E22 i2, i2 = v2 / rl, v1 + rs i1 = (1, 0, 0)
            let a = Mat::<C>::from_fn(3, 3, |i, j| e[(i, j)] + e[(i, j + 3)] / rl[j] + rs[i] * (e[(i + 3, j)] + e[(i + 3, j + 3)] / rl[j]));
            let v = a.partial_piv_lu().solve(Mat::<C>::from_fn(3, 1, |i, _| C::new(if i == 0 { 1.0 } else { 0.0 }, 0.0)));
            [v[(0, 0)], v[(1, 0)], v[(2, 0)]]
        };
        let t = run(&format!("{net}.op\n.ac dec 10 1k 20g\n.tran 40p 40n\n"));
        let times: Vec<f64> = (1..=200).map(|k| (k as f64 - 0.363) / 200.0 * 40e-9).collect();
        for (k, node) in ["v(b1)", "v(b2)", "v(b3)"].into_iter().enumerate() {
            assert!((t[0].signal(node).unwrap()[0] - far(ZERO)[k].re).abs() < 1e-9);
            let i = t[1].names.iter().position(|n| n == node).unwrap();
            for (j, f) in t[1].sweep.iter().enumerate() {
                let (got, want) = (C::new(t[1].data[i][j], t[1].imag.as_ref().unwrap()[i][j]), far(C::new(0.0, 2.0 * PI * f))[k]);
                assert!((got - want).norm() < 1e-8, "{node} at {f:e}: {got} {want}");
            }
            let truth = inverse(|s| far(s)[k] * (1.0 - (-s * 0.2e-9).exp()) / (s * s * 0.2e-9), &times, 80e-9, 1e12);
            let (time, v) = (&t[2].sweep, t[2].signal(node).unwrap());
            for (x, truth) in times.iter().zip(&truth) {
                let k = time.partition_point(|t| t < x).min(v.len() - 1);
                let got = v[k - 1] + (v[k] - v[k - 1]) * (x - time[k - 1]) / (time[k] - time[k - 1]);
                assert!((got - truth).abs() < 1e-3, "{node} at {x:e}: {got} {truth}");
            }
        }
    }

    #[test]
    fn the_model_of_any_line_is_close_passive_and_exact_at_zero() {
        let mut state = 7u64;
        let mut random = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as f64 / 2f64.powi(31)
        };
        for round in 0..24 {
            let n = 1 + round % 3;
            // neighbours couple by up to 30 %; the losses go from none to 1000 times the characteristic impedance
            let size = 10f64.powf(-3.0 + 8.0 * random());
            let leak = if random() < 0.5 { 0.0 } else { 1e-3 * 10f64.powf(-2.0 + 4.0 * random()) };
            let mut matrix = |own: f64, vary: f64, near: f64| {
                let mut m = vec![0.0; n * n];
                (0..n).for_each(|i| m[i * n + i] = own * (1.0 + vary * random()));
                for i in 1..n {
                    let x = near * random() * own;
                    (m[(i - 1) * n + i], m[i * n + i - 1]) = (x, x);
                }
                m
            };
            let line = Line::new(n, &matrix(size, 2.0, 0.0), &matrix(300e-9, 0.5, 0.3), &matrix(leak, 2.0, 0.0), &matrix(120e-12, 0.5, -0.3)).unwrap();
            let m = line.model();
            let mut worst = 0.0f64;
            for k in 0..2000 {
                let w = 1e-3 * 1e6f64.powf((k as f64 + 0.41) / 2000.0) / line.unit;
                let (model, exact) = (m.at(C::new(0.0, w)), line.at(w));
                worst = worst.max(model.iter().zip(&exact).map(|(a, b)| (a - b).norm()).fold(0.0, f64::max));
                assert!(norm(&model, 2 * n) <= 1.0 + 1e-12, "{round}: {:e}", norm(&model, 2 * n) - 1.0);
            }
            let dc = m.dc().iter().zip(line.at(0.0)).map(|(a, b)| (a - b.re).abs()).fold(0.0, f64::max);
            assert!(dc < 1e-9 && worst < if n == 1 { 2e-6 } else { 1e-4 } && worst < 2.0 * m.max_error + 1e-9, "{round}: {worst:e} {:e} {dc:e}", m.max_error);
        }
    }

    #[test]
    fn what_no_coupled_lines_are_made_of_is_refused() {
        let read = |card: &str, nodes: &str| crate::parse::parse(&format!("a pair\nV1 a 0 1\nR1 d 0 50\nP1 {nodes} m\n.model m cpl {card}\n.op\n.end\n"));
        let good = "r=0 0 0 l=300n 60n 300n g=0 0 0 c=120p -15p 120p length=0.5";
        for (card, nodes, why) in [
            (good, "a b 0 c d", "reference"),
            (good, "a 0 c 0", "has 3 values"),
            ("r=0 0 0 l=300n 60n 300n g=0 0 0 c=120p -15p 120p", "a b 0 c d 0", "no length"),
            ("r=0 0 0 l=300n 60n 300n c=120p -15p 120p length=1", "a b 0 c d 0", "no g"),
            ("r=0 0 0 l=300n 400n 300n g=0 0 0 c=120p -15p 120p length=1", "a b 0 c d 0", "inductance matrix is not positive definite"),
            ("r=0 0 0 l=300n 60n 300n g=0 0 0 c=120p -150p 120p length=1", "a b 0 c d 0", "capacitance matrix is not positive definite"),
            ("r=1 2 1 l=300n 60n 300n g=0 0 0 c=120p -15p 120p length=1", "a b 0 c d 0", "resistance matrix has a negative eigenvalue"),
            ("r=0 0 0 l= g=0 0 0 c=120p -15p 120p length=1", "a b 0 c d 0", "no value"),
        ] {
            let e = format!("{:#}", read(card, nodes).unwrap_err());
            assert!(e.contains(why), "{card} {nodes}: {e}");
        }
        assert!(read(good, "a b 0 c d 0").unwrap().warnings.is_empty());
        let c = read(&good.replace("-15p", "15p"), "a b 0 c d 0").unwrap();
        assert!(c.warnings.len() == 1 && c.warnings[0].contains("Maxwell"), "{:?}", c.warnings);
        // expressions, in the card of an outer block too; the length on the line; two pairs side by side
        let c = crate::parse::parse("a pair\n.param k=4 l0=300n\n.subckt two a b c d k=1\nP1 a b 0 c d 0 m length={k}\n.ends\nX1 a b c d two k=2 m=2\n.model m cpl r=1 0 1 l={l0} {l0 / 5} {l0} g=0 0 0\n+ c=120p {-k * 1p} 120p length=1\nV1 a 0 1\nR1 c 0 1\nR2 d 0 1\nR3 b 0 1\n.op\n").unwrap();
        let Some(crate::circuit::Kind::Line { r, l, c, len, .. }) = c.devices.iter().map(|d| &d.kind).find(|k| matches!(k, crate::circuit::Kind::Line { .. })) else { panic!() };
        assert!(r[0] == 0.5 && (l[1] / 30e-9 - 1.0).abs() < 1e-12 && (c[2] / -8e-12 - 1.0).abs() < 1e-12 && *len == 2.0, "{r:?} {l:?} {c:?} {len}");
    }
}
