//! Causal models of networks with delays: every scattering parameter as an
//! ideal delay and a rational function,
//!
//! ```text
//! S_ij(s) = sum_k exp(-s T_k) [ d_k + sum_m r_km / (s - p_km) ]
//! ```
//!
//! A channel that is many wavelengths long turns the phase of its
//! transmission by hundreds of radians over the band. A rational function
//! alone needs a pair of poles for every turn; with the delay of the term
//! taken out first, what is left is a smooth curve that a few poles follow
//! (delay-rational macromodels: Grivet-Talocia et al., IEEE Trans. Advanced
//! Packaging 27(1), 45-56, 2004; Triverio, Grivet-Talocia and Chinea, IEEE
//! Trans. Microwave Theory Tech. 58(3), 566-577, 2010).
//!
//! [`fit`] makes such a model of a [`Network`]. For each term it looks for
//! the longest delay that a low-order rational function still tolerates:
//! beyond it, what is left would have to answer before it is asked. The
//! order then grows until the deviation from the table is within the
//! tolerance asked for or stops falling, which is where the noise of a
//! measured table begins. The rational functions come from
//! [`crate::rational`].
//!
//! A model of a passive network has to be passive at every frequency, not
//! only at those of the table: with a largest singular value of `S(j
//! omega)` above one anywhere, a circuit of passive elements around it can
//! oscillate. The singular values are bounded over the whole axis: between
//! two frequencies `S` differs from the straight line by at most `h^2 / 8`
//! times a bound of its second derivative that follows from the poles and
//! the delays, and the norm of the straight line is below that of its ends.
//! Where the bound exceeds one, the residues are moved by the smallest
//! change (in the least-squares sense over the band of the table) that
//! brings the peaks down (Grivet-Talocia, IEEE Trans. Circuits Syst. I
//! 51(9), 1755-1769, 2004; Gustavsen, IEEE Trans. Power Delivery 23(4),
//! 2278-2286, 2008).

use crate::kept::on_own_threads;
use crate::rational::{self, Pole};
use crate::touchstone::Network;
use anyhow::{Result, bail};
use faer::Mat;
use faer::linalg::solvers::Solve;
use num_complex::Complex64;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);

/// One output of a [`Part`]: the wave that it adds to the one leaving port
/// `to`, `d u + sum_m r_m x_m` (twice the real part for a pair).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Output {
    pub to: usize,
    pub d: f64,
    pub residues: Vec<C>,
}

/// The wave that enters port `from`, delayed, drives one state per pole;
/// the outputs share the states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Part {
    pub from: usize,
    /// Seconds.
    pub delay: f64,
    pub poles: Vec<Pole>,
    pub outputs: Vec<Output>,
}

impl Part {
    /// The largest share of a wave that leaves soon after the delay: the gain at frequencies above its inverse.
    pub(crate) fn front(&self) -> f64 {
        let gain = |o: &Output, w: f64| {
            let s = C::new(0.0, w);
            let tail = |(p, r): (&Pole, &C)| if p.im == 0.0 { r / (s - p.re) } else { r / (s - C::new(p.re, p.im)) + r.conj() / (s - C::new(p.re, -p.im)) };
            if w.is_infinite() { o.d.abs() } else { (self.poles.iter().zip(&o.residues).map(tail).sum::<C>() + o.d).norm() }
        };
        self.outputs.iter().flat_map(|o| [1.0, 3.0, 10.0, 30.0, 100.0, f64::INFINITY].map(|k| gain(o, k / self.delay.max(1e-300)))).fold(0.0, f64::max)
    }
}

/// A linear network of `n` ports in the time domain.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Delayed {
    pub n: usize,
    pub parts: Vec<Part>,
    /// Largest and root-mean-square deviation from the data it was fitted to.
    pub max_error: f64,
    pub rms_error: f64,
}

impl Delayed {
    /// The scattering matrix at `s` (row-major, `[to * n + from]`).
    pub fn at(&self, s: C) -> Vec<C> {
        let mut out = vec![ZERO; self.n * self.n];
        let mut g: Vec<(C, C)> = vec![];
        for p in &self.parts {
            let e = (-s * p.delay).exp();
            g.clear();
            g.extend(p.poles.iter().map(|p| if p.im == 0.0 { (1.0 / (s - p.re), ZERO) } else { (1.0 / (s - C::new(p.re, p.im)), 1.0 / (s - C::new(p.re, -p.im))) }));
            for o in &p.outputs {
                let sum: C = g.iter().zip(&o.residues).map(|((a, b), r)| r * a + r.conj() * b).sum();
                out[o.to * self.n + p.from] += e * (sum + o.d);
            }
        }
        out
    }

    /// The matrix for a constant wave.
    pub fn dc(&self) -> Vec<f64> {
        self.at(ZERO).iter().map(|v| v.re).collect()
    }

    /// Whether a wave takes longer than no time through any part.
    pub fn has_delay(&self) -> bool {
        self.parts.iter().any(|p| p.delay > 0.0)
    }

    /// The largest number of real states behind one part.
    pub fn order(&self) -> usize {
        self.parts.iter().map(|p| rational::states(&p.poles)).max().unwrap_or(0)
    }

    /// The largest deviation from a table: its size, the entry `(to, from)` and the frequency.
    pub fn deviation(&self, net: &Network) -> (f64, (usize, usize), f64) {
        let mut worst = (0.0, (0, 0), net.freqs[0]);
        for (f, m) in net.freqs.iter().zip(&net.s) {
            for (e, (a, b)) in self.at(C::new(0.0, 2.0 * std::f64::consts::PI * f)).iter().zip(m).enumerate() {
                if (a - b).norm() > worst.0 {
                    worst = ((a - b).norm(), (e / net.n, e % net.n), *f);
                }
            }
        }
        worst
    }
}

/// One rational function with a delay, in frequencies relative to the top of
/// the table (`s = j w`, `w <= 1` inside the band), and the entries `(i, j)`
/// it is a part of (two for a reciprocal pair).
#[derive(Clone, Debug)]
struct Term {
    places: Vec<(usize, usize)>,
    delay: f64,
    poles: Vec<Pole>,
    /// Real coefficients of [`rational::basis`], and the constant.
    x: Vec<f64>,
}

impl Term {
    /// The value at the frequency `w` without the delay.
    fn rational(&self, w: f64) -> C {
        let m = self.x.len() - 1;
        let (mut v, mut k) = (C::new(self.x[m], 0.0), 0);
        if w.is_infinite() {
            return v;
        }
        let s = C::new(0.0, w);
        for p in &self.poles {
            if p.im == 0.0 {
                v += self.x[k] / (s - p.re);
                k += 1;
            } else {
                let r = C::new(self.x[k], self.x[k + 1]);
                v += r / (s - C::new(p.re, p.im)) + r.conj() / (s - C::new(p.re, -p.im));
                k += 2;
            }
        }
        v
    }

    /// A bound of the second derivative over the frequency between `lo` and `hi`.
    fn curvature(&self, lo: f64, hi: f64) -> f64 {
        let (mut h0, mut h1, mut h2) = (self.x[self.x.len() - 1].abs(), 0.0, 0.0);
        let mut k = 0;
        for p in &self.poles {
            let (r, both) = if p.im == 0.0 { (self.x[k].abs(), false) } else { (self.x[k].hypot(self.x[k + 1]), true) };
            k += 1 + both as usize;
            for im in [p.im, -p.im].into_iter().take(1 + both as usize) {
                // the distance of the pole from this stretch of the axis
                let gap = (lo - im).max(im - hi).max(0.0);
                let i = 1.0 / p.re.hypot(gap);
                h0 += r * i;
                h1 += r * i * i;
                h2 += 2.0 * r * i * i * i;
            }
        }
        h2 + self.delay * (2.0 * h1 + self.delay * h0)
    }
}

/// The matrix of all terms.
fn matrix(terms: &[Term], n: usize, value: impl Fn(&Term) -> C) -> Vec<C> {
    let mut m = vec![ZERO; n * n];
    for t in terms {
        let v = value(t);
        for (i, j) in &t.places {
            m[i * n + j] += v;
        }
    }
    m
}

/// The largest singular value.
pub(crate) fn norm(m: &[C], n: usize) -> f64 {
    match n {
        1 => m[0].norm(),
        2 => {
            let (tr, det) = (m.iter().map(|v| v.norm_sqr()).sum::<f64>(), (m[0] * m[3] - m[1] * m[2]).norm());
            (0.5 * (tr + ((tr - 2.0 * det) * (tr + 2.0 * det)).max(0.0).sqrt())).sqrt()
        }
        _ => Mat::<C>::from_fn(n, n, |i, j| m[i * n + j]).singular_values().map_or(f64::INFINITY, |s| s[0]),
    }
}

/// Where the largest singular value peaks: the rational functions at the
/// frequency `w`, the delays at the frequency `turn`. Inside the band and
/// around the poles the two are the same. Far beyond, the rational functions
/// are constant over any number of turns of the delays.
#[derive(Clone, Copy, Debug)]
struct Peak {
    w: f64,
    turn: f64,
    sigma: f64,
}

/// Climb to the top of a peak that three points `(x, value)` hold between them.
fn climb(mut p: [(f64, f64); 3], value: impl Fn(f64) -> f64) -> (f64, f64) {
    for _ in 0..5 {
        let [(a, fa), (b, fb), (c, fc)] = p;
        let (l, r) = ((b - a) * (fb - fc), (b - c) * (fb - fa));
        let x = b - 0.5 * ((b - a) * l - (b - c) * r) / (l - r);
        if !(x > a && x < c) || (x - b).abs() <= 1e-9 * (c - a) {
            break;
        }
        let v = value(x);
        p = match (x > b, v >= fb) {
            (true, true) => [p[1], (x, v), p[2]],
            (true, false) => [p[0], p[1], (x, v)],
            (false, true) => [p[0], (x, v), p[1]],
            (false, false) => [(x, v), p[1], p[2]],
        };
    }
    p[1]
}

/// What a singular value may rise between two points of a thorough look.
const FINE: f64 = 1e-5;

/// The largest singular value on the whole frequency axis, and its peaks above one. A quick look takes points
/// around every pole, along the turns of the delays and along the logarithm of the frequency. With `proof`
/// further points are put between them until the largest singular value cannot exceed that of the points
/// beside by more than [`FINE`] where it would come above one, from zero to well beyond the last pole.
fn singular_values(terms: &[Term], n: usize, proof: bool) -> (f64, Vec<Peak>) {
    let longest = terms.iter().map(|t| t.delay).fold(0.0, f64::max);
    let far = 4.0 * terms.iter().flat_map(|t| &t.poles).map(|p| p.re.hypot(p.im)).fold(1.0, f64::max);
    let at = |w: f64| norm(&matrix(terms, n, |t| t.rational(w) * C::from_polar(1.0, -w * t.delay)), n);
    let mut points = vec![0.0, far];
    points.extend((0..240).map(|k| far * 10f64.powf(-(k as f64) / 30.0)));
    points.extend((1..=(4.0 * longest / 0.3).min(20_000.0) as usize).map(|k| k as f64 * 0.3 / longest));
    for (k, t) in terms.iter().enumerate() {
        // (the entries of a pair and the parts of a term share their poles)
        if k == 0 || t.poles != terms[k - 1].poles {
            points.extend(t.poles.iter().flat_map(|p| [-4.0, -1.5, -0.7, -0.3, 0.0, 0.3, 0.7, 1.5, 4.0].map(|q| p.im + q * p.re)));
        }
    }
    points.retain(|w| (0.0..=far).contains(w));
    points.sort_by(f64::total_cmp);
    points.dedup_by(|a, b| *a - *b <= 1e-9 * *a);
    let mut seen: Vec<(f64, f64)> = points.into_iter().map(|w| (w, at(w))).collect();
    if proof {
        // (the work is bounded: a table of nonsense must not keep the parser for minutes)
        let mut left = 20_000_000 / (20 + terms.iter().map(|t| 1 + t.poles.len()).sum::<usize>());
        let mut stack: Vec<(f64, f64)> = seen.drain(1..).rev().collect();
        while let Some(&(hi, sh)) = stack.last() {
            let (lo, sl) = seen[seen.len() - 1];
            let error = 0.125 * (hi - lo).powi(2) * terms.iter().map(|t| t.places.len() as f64 * t.curvature(lo, hi).powi(2)).sum::<f64>().sqrt();
            if left > 0 && error > (1.0 - sl.max(sh)).max(FINE) && hi - lo > 1e-12 * far {
                let mid = 0.5 * (lo + hi);
                stack.push((mid, at(mid)));
                left -= 1;
            } else {
                seen.push((hi, sh));
                stack.pop();
            }
        }
    }
    let mut largest = 0.0f64;
    let mut peaks = vec![];
    let mut collect = |seen: &[(f64, f64)], value: &dyn Fn(f64) -> f64, w: Option<f64>| {
        for (k, p) in seen.iter().enumerate() {
            let below = |i: Option<usize>| i.and_then(|i| seen.get(i)).is_none_or(|q| q.1 < p.1 || q.1 == p.1 && q.0 > p.0);
            if p.1 > 1.0 - 1e-2 && below(k.checked_sub(1)) && below(Some(k + 1)) {
                let (x, sigma) = if k > 0 && k + 1 < seen.len() { climb([seen[k - 1], *p, seen[k + 1]], value) } else { *p };
                largest = largest.max(sigma);
                if sigma > 1.0 {
                    peaks.push(Peak { w: w.unwrap_or(x), turn: x, sigma });
                }
            }
            largest = largest.max(p.1);
        }
    };
    collect(&seen, &at, None);
    // beyond: a few frequencies up to infinity, at each a long stretch of turns
    for k in 0..12 {
        let w = if k == 0 { f64::INFINITY } else { far * 3f64.powi(k - 1) };
        let still: Vec<C> = terms.iter().map(|t| t.rational(w)).collect();
        let value = |turn: f64| {
            let mut m = vec![ZERO; n * n];
            for (t, v) in terms.iter().zip(&still) {
                let v = v * C::from_polar(1.0, -turn * t.delay);
                t.places.iter().for_each(|(i, j)| m[i * n + j] += v);
            }
            norm(&m, n)
        };
        let turns = if longest > 0.0 { 2000 } else { 0 };
        let from = if w.is_finite() { w } else { 0.0 };
        let seen: Vec<(f64, f64)> = (0..=turns).map(|k| from + k as f64 * 0.2 / longest.max(1e-300)).map(|x| (x, value(x))).collect();
        collect(&seen, &value, Some(w));
    }
    (largest, peaks)
}

/// The matrix `Q` with which a change of the network moves a peak: `sum Re(Q_ij dS_ij)`.
fn sensitivity(terms: &[Term], n: usize, p: &Peak) -> Vec<C> {
    let m = matrix(terms, n, |t| t.rational(p.w) * C::from_polar(1.0, -p.turn * t.delay));
    let Ok(svd) = Mat::<C>::from_fn(n, n, |i, j| m[i * n + j]).svd() else { return vec![ZERO; n * n] };
    let (u, v) = (svd.U(), svd.V());
    (0..n * n).map(|k| u[(k / n, 0)].conj() * v[(k % n, 0)]).collect()
}

/// Divide by the largest singular value where it exceeds one.
fn scale(terms: &mut [Term], largest: f64) {
    // (one, to the accuracy of the singular value of a network without losses)
    if largest > 1.0 + 1e-7 {
        for t in terms.iter_mut() {
            t.x.iter_mut().for_each(|x| *x /= largest);
        }
    }
}

/// `min |l^T A l / 2 - g^T l|` over `l >= 0` (active set, Lawson and Hanson).
fn nonnegative(a: &Mat<f64>, g: &[f64]) -> Vec<f64> {
    let q = g.len();
    let mut l = vec![0.0; q];
    let mut active: Vec<usize> = vec![];
    let size: Vec<f64> = (0..q).map(|i| a[(i, i)].max(1e-300).sqrt()).collect();
    let tol = 1e-12 * (0..q).map(|i| g[i].abs() / size[i]).fold(0.0, f64::max);
    for _ in 0..6 * q + 10 {
        let gradient = |i: usize| (g[i] - active.iter().map(|j| a[(i, *j)] * l[*j]).sum::<f64>()) / size[i];
        let Some((next, value)) = (0..q).filter(|i| !active.contains(i)).map(|i| (i, gradient(i))).max_by(|a, b| a.1.total_cmp(&b.1)) else { break };
        if value <= tol {
            break;
        }
        active.push(next);
        loop {
            let m = active.len();
            let sub = Mat::<f64>::from_fn(m, m, |i, j| a[(active[i], active[j])] / (size[active[i]] * size[active[j]]) + if i == j { 1e-12 } else { 0.0 });
            let rhs = Mat::<f64>::from_fn(m, 1, |i, _| g[active[i]] / size[active[i]]);
            let s = sub.col_piv_qr().solve(&rhs);
            let new: Vec<f64> = (0..m).map(|i| s[(i, 0)] / size[active[i]]).collect();
            if new.iter().all(|v| *v > 0.0) {
                active.iter().zip(&new).for_each(|(i, v)| l[*i] = *v);
                break;
            }
            // as far as the first that reaches zero, which leaves
            let step = active.iter().zip(&new).filter(|(_, v)| **v <= 0.0).map(|(i, v)| l[*i] / (l[*i] - v)).fold(1.0, f64::min).max(0.0);
            active.iter().zip(&new).for_each(|(i, v)| l[*i] += step * (v - l[*i]));
            let before = active.len();
            active.retain(|i| l[*i] > 1e-14 * g[*i].abs() / (size[*i] * size[*i]));
            (0..q).filter(|i| !active.contains(i)).for_each(|i| l[i] = 0.0);
            if active.len() == before || active.is_empty() {
                break;
            }
        }
    }
    l
}

/// Make the terms passive: the nearest coefficients, in the least-squares
/// sense over the band, with which no singular value exceeds one. (`w` and
/// `weight`: the frequencies of the table and the weights of the fit.) An
/// excess below `enough` is scaled away.
///
/// With fixed poles the passive networks are a convex set, and every peak
/// above one gives a half-space that holds all of it: with the singular
/// vectors `u` and `v` there, `Re(u^H S v) <= 1` for whatever is passive.
/// The nearest point of the half-spaces found so far, new peaks, and so on.
fn enforce(terms: &mut [Term], n: usize, w: &[f64], weight: &[f64], enough: f64) {
    let mut proof = false;
    let mut look = |terms: &[Term]| {
        let found = singular_values(terms, n, proof);
        // nothing on the points of a quick look: from now on a thorough one
        if found.0 <= 1.0 + enough && !proof {
            proof = true;
            return singular_values(terms, n, proof);
        }
        found
    };
    let (mut largest, mut peaks) = look(terms);
    if largest <= 1.0 + enough {
        scale(terms, largest);
        return;
    }
    // the metric: how much a change of the coefficients moves the model inside the band
    let start: Vec<Vec<f64>> = terms.iter().map(|t| t.x.clone()).collect();
    let metric: Vec<(Vec<f64>, faer::linalg::solvers::Llt<f64>)> = terms.iter().map(|t| {
        let mut row = vec![];
        let phi: Vec<Vec<C>> = w.iter().zip(weight).map(|(w, q)| {
            rational::basis(&t.poles, C::new(0.0, *w), &mut row);
            row.iter().copied().chain([C::new(1.0, 0.0)]).map(|v| v * *q).collect()
        }).collect();
        let m = t.x.len();
        let size: Vec<f64> = (0..m).map(|j| phi.iter().map(|p| p[j].norm_sqr()).sum::<f64>().sqrt().max(1e-300)).collect();
        let a = Mat::<f64>::from_fn(2 * phi.len(), m, |i, j| if i % 2 == 0 { phi[i / 2][j].re } else { phi[i / 2][j].im } / size[j]);
        let mut g = a.transpose() * &a;
        (0..m).for_each(|i| g[(i, i)] += 1e-10);
        // (the copies of a reciprocal pair weigh twice)
        let copies = (t.places.len() as f64).sqrt();
        (size.iter().map(|s| s * copies).collect(), g.llt(faer::Side::Lower).expect("a Gram matrix with a ridge"))
    }).collect();
    let dot = |a: &[Vec<f64>], b: &[Vec<f64>]| -> f64 { a.iter().flatten().zip(b.iter().flatten()).map(|(a, b)| a * b).sum() };
    // the half-spaces: normal, normal times the inverse metric, how far the start is outside
    type Coefficients = Vec<Vec<f64>>;
    let mut cuts: Vec<(Coefficients, Coefficients, f64)> = vec![];
    for round in 0..60 {
        peaks.sort_by(|a, b| b.sigma.total_cmp(&a.sigma));
        for p in peaks.iter().take(40) {
            let q = sensitivity(terms, n, p);
            let mut phi = vec![];
            let normal: Vec<Vec<f64>> = terms.iter().map(|t| {
                let e = t.places.iter().map(|(i, j)| q[i * n + j]).sum::<C>() * C::from_polar(1.0, -p.turn * t.delay);
                if p.w.is_finite() {
                    rational::basis(&t.poles, C::new(0.0, p.w), &mut phi);
                } else {
                    phi = vec![ZERO; t.x.len() - 1];
                }
                phi.iter().copied().chain([C::new(1.0, 0.0)]).map(|f| (e * f).re).collect()
            }).collect();
            let solved: Vec<Vec<f64>> = normal.iter().zip(&metric).map(|(c, (size, g))| {
                let s = g.solve(Mat::<f64>::from_fn(c.len(), 1, |k, _| c[k] / size[k]));
                (0..c.len()).map(|k| s[(k, 0)] / size[k]).collect()
            }).collect();
            let outside = dot(&normal, &start) - 1.0;
            cuts.push((normal, solved, outside));
        }
        let a = Mat::<f64>::from_fn(cuts.len(), cuts.len(), |i, j| dot(&cuts[i].0, &cuts[j].1));
        let g: Vec<f64> = cuts.iter().map(|c| c.2).collect();
        let l = nonnegative(&a, &g);
        for (e, t) in terms.iter_mut().enumerate() {
            for (k, x) in t.x.iter_mut().enumerate() {
                *x = start[e][k] - cuts.iter().zip(&l).map(|(c, l)| l * c.1[e][k]).sum::<f64>();
            }
        }
        let mut used = l.iter();
        cuts.retain(|_| *used.next().unwrap() > 0.0);
        (largest, peaks) = look(terms);
        if largest <= 1.0 + enough || round > 20 && largest > 3.0 {
            break;
        }
    }
    scale(terms, largest);
}

/// A term of the table being fitted: the points, the values, the weights.
struct Data<'a> {
    w: &'a [f64],
    s: Vec<C>,
    h: [Vec<C>; 1],
    weight: &'a [f64],
}

/// A model of [`Data`]: a sum over the delays, all with the same poles.
#[derive(Clone, Debug)]
struct Model {
    delays: Vec<f64>,
    poles: Vec<Pole>,
    /// For each delay the coefficients of [`rational::basis`] and the constant.
    x: Vec<Vec<f64>>,
    max: f64,
    rms: f64,
    /// What it leaves of the data.
    rest: Vec<C>,
}

impl Data<'_> {
    fn model(&self, delays: &[f64], poles: Vec<Pole>, iterations: usize) -> Option<Model> {
        let poles = if poles.is_empty() { poles } else { rational::settle(poles, &self.s, &self.h, self.weight, delays, iterations).ok()? };
        let x = rational::coefficients(&poles, &self.s, &self.h, self.weight, delays);
        let m = rational::states(&poles) + 1;
        let x: Vec<Vec<f64>> = (0..delays.len()).map(|d| (0..m).map(|k| x[(d * m + k, 0)]).collect()).collect();
        let terms: Vec<Term> = delays.iter().zip(&x).map(|(delay, x)| Term { places: vec![], delay: *delay, poles: poles.clone(), x: x.clone() }).collect();
        let rest: Vec<C> = self.w.iter().zip(&self.h[0]).map(|(w, h)| h - terms.iter().map(|t| t.rational(*w) * C::from_polar(1.0, -w * t.delay)).sum::<C>()).collect();
        let max = rest.iter().map(|v| v.norm()).fold(0.0, f64::max);
        let rms = (rest.iter().map(|v| v.norm_sqr()).sum::<f64>() / rest.len() as f64).sqrt();
        rms.is_finite().then(|| Model { delays: delays.to_vec(), poles, x, max, rms, rest })
    }

    /// The first delay (0: none): the longest that a low-order rational function still tolerates.
    fn first_delay(&self, tol: f64) -> f64 {
        let (w, h) = (self.w, &self.h[0]);
        let top = w[w.len() - 1];
        // the mean delay of the energy in the band: the turn of the phase between the points
        let (mut turn, mut total) = (0.0, 0.0);
        for k in 1..w.len() {
            let c = h[k] * h[k - 1].conj();
            turn -= c.norm() * c.arg();
            total += c.norm() * (w[k] - w[k - 1]);
        }
        let mean = if total > 0.0 { turn / total } else { 0.0 };
        if mean * top < 0.5 * std::f64::consts::PI {
            return 0.0;
        }
        // (on a part of the points of a long table: without its delay a term is smooth)
        let stride = w.len().div_ceil(300);
        let some: Vec<usize> = (0..w.len()).filter(|k| k % stride == 0 || *k == w.len() - 1).collect();
        let ws: Vec<f64> = some.iter().map(|k| w[*k]).collect();
        let even = vec![1.0; ws.len()];
        let error = |delay: f64| -> f64 {
            let h = some.iter().map(|k| h[*k] * C::from_polar(1.0, w[*k] * delay)).collect();
            let part = Data { w: &ws, s: ws.iter().map(|w| C::new(0.0, *w)).collect(), h: [h], weight: &even };
            part.model(&[0.0], rational::start_poles(LOW.min(ws.len() / 3).max(2), &ws), 6).map_or(f64::INFINITY, |m| m.rms)
        };
        let none = error(0.0);
        if none <= 0.3 * tol {
            return 0.0;
        }
        // quarters of the shortest period of the table around the mean, and coarser below: a line with losses
        // answers well before its mean delay
        let quarter = 0.5 * std::f64::consts::PI / top;
        let tries = (-3..=16).map(|k| mean - k as f64 * quarter).chain((1..=8).map(|k| mean * (1.0 - 0.1 * k as f64))).filter(|t| *t > 0.0).collect();
        let (delay, best) = longest(tries, error);
        if best < 0.5 * none { delay } else { 0.0 }
    }

    /// A low-order model with the delays of the term: the first one, and those of the echoes that follow it.
    fn delays(&self, tol: f64) -> Option<Model> {
        let (w, k) = (self.w, self.w.len());
        let order = LOW.min(k / 3).max(2);
        let mut model = self.model(&[self.first_delay(tol)], rational::start_poles(order, w), 8)?;
        let quarter = 0.5 * std::f64::consts::PI / w[k - 1];
        // the time after which the table repeats itself
        let period = 2.0 * std::f64::consts::PI / (1..k).map(|i| w[i] - w[i - 1]).fold(0.0, f64::max);
        while model.max > tol && model.delays.len() < 8 && 2 * k > 4 * (model.delays.len() + 2) * (order + 1) {
            // where the rest of the data has its largest peak in time, clear of what poles do well: the first
            // few periods after a delay
            let step = 0.5 * quarter;
            let peak = (0..(0.9 * period / step) as usize).map(|i| i as f64 * step).filter(|t| model.delays.iter().all(|d| (t - d).abs() > 16.0 * quarter)).map(|t| {
                let v: f64 = (0..k).map(|i| {
                    let dw = 0.5 * (w[(i + 1).min(k - 1)] - w[i.saturating_sub(1)]);
                    let taper = (0.5 * std::f64::consts::PI * w[i] / w[k - 1]).cos().powi(2);
                    (model.rest[i] * C::from_polar(dw * taper, w[i] * t)).re
                }).sum();
                (t, v.abs())
            }).max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((peak, _)) = peak else { break };
            let with = |t: f64| self.model(&[&model.delays[..], &[t]].concat(), model.poles.clone(), 3);
            let tries = (-1..=8).map(|q| peak - q as f64 * quarter).filter(|t| *t > 0.0).collect();
            let (delay, best) = longest(tries, |t| with(t).map_or(f64::INFINITY, |m| m.rms));
            // an echo that takes away most of the rest; many small ones are cheaper as poles
            match with(delay).filter(|_| best < 0.4 * model.rms) {
                Some(next) => model = next,
                None => break,
            }
        }
        Some(model)
    }

    /// Constants with delays, if they are all there is to the term: lines without losses, resistors. The delays
    /// come from those of a low-order model and the turn of the phase of the function behind each.
    fn constants(&self, m: &Model) -> Option<Model> {
        let delays: Vec<f64> = m.delays.iter().zip(&m.x).map(|(delay, x)| {
            let t = Term { places: vec![], delay: *delay, poles: m.poles.clone(), x: x.clone() };
            let v: Vec<C> = self.w.iter().map(|w| t.rational(*w)).collect();
            let turns = (1..v.len()).map(|k| v[k] * v[k - 1].conj());
            let (turn, total) = turns.enumerate().fold((0.0, 0.0), |(turn, total), (k, c)| (turn - c.norm() * c.arg(), total + c.norm() * (self.w[k + 1] - self.w[k])));
            if total > 0.0 { (delay + turn / total).max(0.0) } else { *delay }
        }).collect();
        let mut m = self.model(&delays, vec![], 0)?;
        // the delays to the last digits: the least-squares problem with their first-order changes (Gauss-Newton)
        for _ in 0..4 {
            let q = m.delays.len();
            let a = Mat::<f64>::from_fn(2 * self.w.len(), 2 * q, |i, j| {
                let (w, e) = (self.w[i / 2], C::from_polar(self.weight[i / 2], -self.w[i / 2] * m.delays[j % q]));
                let v = if j < q { e } else { e * C::new(0.0, -w * m.x[j - q][0]) };
                if i % 2 == 0 { v.re } else { v.im }
            });
            let b = Mat::<f64>::from_fn(2 * self.w.len(), 1, |i, _| self.weight[i / 2] * if i % 2 == 0 { m.rest[i / 2].re } else { m.rest[i / 2].im });
            let change = rational::least_squares(&a, &b);
            let delays: Vec<f64> = m.delays.iter().enumerate().map(|(k, d)| (d + change[(q + k, 0)]).max(0.0)).collect();
            match self.model(&delays, vec![], 0).filter(|next| next.rms < m.rms) {
                Some(next) => m = next,
                None => break,
            }
        }
        Some(m)
    }

    /// Least squares hardly see a few points that miss the tolerance among many that are well within, such as the
    /// lowest ones of a line with skin effect, which starts with the root of the frequency. More weight to the
    /// points in proportion to what they miss brings the largest deviation down (Lawson's iteration). Where that
    /// does not reach the tolerance the least squares stand: the points may be off by the noise of the table.
    fn level(&self, m: Model, tol: f64) -> Model {
        let mut weight = self.weight.to_vec();
        let mut last = m.clone();
        for _ in 0..6 {
            if last.max <= tol {
                return last;
            }
            if last.rms > 0.5 * tol {
                break;
            }
            weight.iter_mut().zip(&last.rest).for_each(|(w, e)| *w *= (e.norm() / (0.5 * tol)).clamp(1.0, 10.0));
            let data = Data { w: self.w, s: self.s.clone(), h: self.h.clone(), weight: &weight };
            let Some(next) = data.model(&m.delays, last.poles.clone(), 3) else { break };
            last = next;
        }
        if last.max <= tol { last } else { m }
    }

    /// The model with the order the data asks for: at least `least` states per delay, and more until the
    /// tolerance is met, at most `cap`.
    fn fit(&self, tol: f64, least: usize, cap: usize) -> Result<Model> {
        let low = self.delays(tol);
        if let Some(m) = low.as_ref().and_then(|m| self.constants(m)).filter(|m| m.max <= tol) {
            return Ok(m);
        }
        let delays = low.map_or(vec![0.0], |m| m.delays);
        // (two numbers per frequency, for the coefficients of every delay and the poles)
        let cap = cap.min((2 * self.w.len() - 1) / (delays.len() + 1) - 1).max(1);
        let (mut found, mut met): (Vec<Model>, Option<Model>) = (vec![], None);
        let mut order = least.clamp(1, cap);
        loop {
            // a small model starts afresh, a large one from the poles of the one before
            let model = match met.as_ref().or(found.last()).filter(|_| order > 24) {
                None => self.model(&delays, rational::start_poles(order, self.w), 12),
                Some(m) => self.model(&delays, more_poles(&m.poles, self.w, &m.rest, order), 4),
            };
            if let Some(m) = model {
                let m = self.level(m, tol);
                // Within the tolerance; but the response of lumped elements is a rational function, which the
                // right order meets to the last digits. Go on for as long as an order more is worth it.
                if met.as_ref().is_some_and(|o| m.max > 0.1 * o.max) {
                    return Ok(met.unwrap());
                }
                if m.max <= tol {
                    met = Some(m);
                } else {
                    found.push(m);
                }
            }
            if order >= cap {
                break;
            }
            order = (order + (order / 2).max(1 + order % 2)).min(cap);
        }
        if let Some(m) = met {
            return Ok(m);
        }
        // of those that miss the tolerance, the smallest one about as good as the best
        let best = |e: fn(&Model) -> f64| found.iter().map(e).fold(f64::INFINITY, f64::min);
        let (rms, max) = (best(|m| m.rms), best(|m| m.max));
        let k = found.iter().position(|m| m.rms <= 1.25 * rms && m.max <= 1.25 * max).or_else(|| found.iter().position(|m| m.rms <= rms));
        match k {
            Some(k) => Ok(found.swap_remove(k)),
            None => bail!("no rational model could be fitted to the data"),
        }
    }
}

/// The echoes on a line without losses come after whole multiples of one time. Delays that are such multiples to
/// the accuracy of the table are made exact ones: otherwise the echoes, in step inside the band, would fall out
/// of it at some frequency far beyond, and their sum could exceed one there.
fn multiples(fitted: &mut [(Data, Model)]) {
    let all: Vec<f64> = fitted.iter().flat_map(|(_, m)| m.delays.iter().copied()).filter(|d| *d > 0.0).collect();
    let unit = all.iter().copied().fold(f64::INFINITY, f64::min);
    // (relative to the top of the band, so that the difference is a phase there)
    if all.len() < 2 || fitted.iter().any(|(_, m)| !m.poles.is_empty()) || all.iter().any(|d| ((d / unit).round() * unit - d).abs() > 1e-2) {
        return;
    }
    let unit = all.iter().map(|d| (d / unit).round() * d).sum::<f64>() / all.iter().map(|d| (d / unit).round().powi(2)).sum::<f64>();
    for (data, m) in fitted {
        let delays: Vec<f64> = m.delays.iter().map(|d| (d / unit).round() * unit).collect();
        if let Some(next) = data.model(&delays, vec![], 0) {
            *m = next;
        }
    }
}

/// The order of the models that look for the delays.
const LOW: usize = 8;

/// Of the delays tried, the longest whose error is about that of the best; and that of the best.
fn longest(mut tries: Vec<f64>, error: impl Fn(f64) -> f64 + Sync) -> (f64, f64) {
    tries.sort_by(|a, b| b.total_cmp(a));
    let errors: Vec<f64> = tries.par_iter().map(|t| error(*t)).collect();
    let best = errors.iter().copied().fold(f64::INFINITY, f64::min);
    (tries.iter().zip(&errors).find(|(_, e)| **e <= 1.1 * best).map_or(0.0, |(t, _)| *t), best)
}

/// More starting poles beside those of a smaller model: pairs where its errors peak.
fn more_poles(poles: &[Pole], w: &[f64], rest: &[C], order: usize) -> Vec<Pole> {
    let mut poles = poles.to_vec();
    let mut left: Vec<f64> = rest.iter().map(|v| v.norm()).collect();
    let apart = (w.len() / (2 * order)).max(1);
    for _ in 0..(order.saturating_sub(rational::states(&poles))) / 2 {
        let k = (0..w.len()).max_by(|a, b| left[*a].total_cmp(&left[*b])).unwrap();
        left[k.saturating_sub(apart)..(k + apart + 1).min(w.len())].fill(-1.0);
        let x = w[k].max(w[1] - w[0]);
        poles.push(Pole { re: -x / 100.0, im: x });
    }
    poles
}

/// The most states of a term that nobody limits: as many as the points of the table determine with some to
/// spare, fewer for a long table (the work grows with the points times the square of the states).
fn default_order(points: usize) -> usize {
    (points / 2).min((1.1e8 / points as f64).sqrt() as usize).max(1)
}

/// The time-domain model of a table: within `tol` of every entry at every
/// frequency of the table when `max_error` says so; passive when the table
/// is. `max_order` limits the states of each term.
pub fn fit(net: &Network, tol: f64, max_order: Option<usize>) -> Result<Delayed> {
    let (n, k) = (net.n, net.freqs.len());
    if k < 2 {
        bail!("a rational fit needs at least two frequencies");
    }
    let cap = max_order.unwrap_or_else(|| default_order(k)).min(k.saturating_sub(2)).max(1);
    let top = 2.0 * std::f64::consts::PI * net.freqs[k - 1];
    let w: Vec<f64> = net.freqs.iter().map(|f| f / net.freqs[k - 1]).collect();
    // a point at zero frequency is the operating point: it is met, not approximated
    let weight: Vec<f64> = w.iter().map(|w| if *w == 0.0 { 1e3 } else { 1.0 }).collect();
    // one fit per entry, one for both of a reciprocal pair
    let mut places: Vec<Vec<(usize, usize)>> = vec![];
    for i in 0..n {
        for j in 0..=i {
            let differ = net.s.iter().map(|m| (m[i * n + j] - m[j * n + i]).norm()).fold(0.0, f64::max);
            if i == j {
                places.push(vec![(i, i)]);
            } else if differ <= 0.1 * tol {
                places.push(vec![(i, j), (j, i)]);
            } else {
                places.extend([vec![(i, j)], vec![(j, i)]]);
            }
        }
    }
    let passive = net.passivity_excess() <= ACTIVE;
    let mut best: Option<Delayed> = None;
    // What makes the model passive takes it away from the table, by about what the fit misses; and a model
    // with few poles may follow the band and yet be far from passive beyond it, where a larger one can be bent
    // without touching the band. So once more, closer and with more poles, when the tolerance is lost to it.
    for (least, close) in [(2, 1.0), (4, 0.5), (8, 0.2), (24, 0.05)] {
        let mut fitted: Vec<(Data, Model)> = places.par_iter().map(|p| {
            let h: Vec<C> = net.s.iter().map(|m| p.iter().map(|(i, j)| m[i * n + j]).sum::<C>() / p.len() as f64).collect();
            let data = Data { w: &w, s: w.iter().map(|w| C::new(0.0, *w)).collect(), h: [h], weight: &weight };
            // (what a reciprocal pair differs by is part of the deviation)
            let m = data.fit(close * if p.len() > 1 { 0.9 * tol } else { tol }, least, cap)?;
            Ok((data, m))
        }).collect::<Result<_>>()?;
        multiples(&mut fitted);
        let mut terms: Vec<Term> = places.iter().zip(fitted).flat_map(|(p, (_, m))| {
            m.delays.into_iter().zip(m.x).filter(|(_, x)| x.iter().any(|v| *v != 0.0)).map(move |(delay, x)| Term { places: p.clone(), delay, poles: m.poles.clone(), x })
        }).collect();
        let before = model_of(&terms, net, top).max_error;
        if passive {
            // (what the last scaling may take off is small against what the fit misses)
            enforce(&mut terms, n, &w, &weight, 0.01 * tol);
        }
        let model = model_of(&terms, net, top);
        let done = model.max_error <= tol || before > tol && model.max_error <= 1.5 * before;
        if best.as_ref().is_none_or(|b| model.max_error < b.max_error) {
            best = Some(model);
        }
        if done || least >= cap {
            break;
        }
    }
    Ok(best.expect("one round at least"))
}

/// The terms in seconds and hertz, and their deviation from the table.
fn model_of(terms: &[Term], net: &Network, top: f64) -> Delayed {
    let n = net.n;
    let mut model = Delayed { n, parts: vec![], max_error: 0.0, rms_error: 0.0 };
    for t in terms {
        let mut residues = vec![];
        let mut x = t.x.iter();
        for p in &t.poles {
            residues.push(C::new(*x.next().unwrap(), if p.im == 0.0 { 0.0 } else { *x.next().unwrap() }) * top);
        }
        let d = *x.next().unwrap();
        let poles: Vec<Pole> = t.poles.iter().map(|p| Pole { re: p.re * top, im: p.im * top }).collect();
        for (i, j) in &t.places {
            model.parts.push(Part { from: *j, delay: t.delay / top, poles: poles.clone(), outputs: vec![Output { to: *i, d, residues: residues.clone() }] });
        }
    }
    let mut sum = 0.0;
    for (f, m) in net.freqs.iter().zip(&net.s) {
        for (a, b) in model.at(C::new(0.0, 2.0 * std::f64::consts::PI * f)).iter().zip(m) {
            model.max_error = model.max_error.max((a - b).norm());
            sum += (a - b).norm_sqr();
        }
    }
    model.rms_error = (sum / (net.freqs.len() * n * n) as f64).sqrt();
    model
}

/// A table whose largest singular value exceeds one by more than this is that of an active network: its model is
/// not made passive.
pub const ACTIVE: f64 = 1e-3;

/// [`fit`], remembering the last few models: the runs of a sweep read the same file again and again, and
/// the blocks of a bus may share one.
pub fn fit_cached(net: &Network, tol: f64, max_order: Option<usize>) -> Result<Delayed> {
    type Known = (Network, f64, Option<usize>, Delayed);
    static KNOWN: std::sync::Mutex<Vec<Known>> = std::sync::Mutex::new(vec![]);
    let lock = || KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(k) = lock().iter().find(|k| k.1 == tol && k.2 == max_order && k.0.freqs == net.freqs && k.0.s == net.s) {
        return Ok(k.3.clone());
    }
    let model = on_own_threads(|| fit(net, tol, max_order))?;
    let mut known = lock();
    if known.len() >= 8 {
        known.remove(0);
    }
    known.push((net.clone(), tol, max_order, model.clone()));
    Ok(model)
}

/// Lines with losses, for the tests of this and other modules.
#[cfg(test)]
pub(crate) mod exact {
    use super::*;

    /// The reflection and the transmission of a line of the length `len` in the reference `z`, from the telegraph
    /// equations: series resistance `r` and, at 1 GHz, the skin effect `rs` (growing with the root of the
    /// frequency, with the reactance that belongs to it), inductance `l` and capacitance `c` (per metre).
    pub(crate) fn line(par: [f64; 4], len: f64, z: f64, f: f64) -> (C, C) {
        line_at(par, len, z, C::new(0.0, 2.0 * std::f64::consts::PI * f))
    }

    /// The same at any `s`.
    pub(crate) fn line_at([r, rs, l, c]: [f64; 4], len: f64, z: f64, s: C) -> (C, C) {
        let (series, shunt) = ((r + s * l + rs * (s / (1e9 * std::f64::consts::PI)).sqrt()) * len, s * c * len);
        let g = (series * shunt).sqrt();
        let sinch = if g.norm() < 1e-4 { 1.0 + g * g / 6.0 } else { g.sinh() / g };
        let (a, b, c) = (g.cosh(), series * sinch / z, shunt * sinch * z);
        ((b - c) / (2.0 * a + b + c), 2.0 / (2.0 * a + b + c))
    }

    /// The function of time whose Laplace transform is `f`, at the times `t`, all below `period`: the Fourier
    /// series of the function damped so far that its next period adds 1e-9 (Durbin, Computer J. 17(4), 371-376,
    /// 1974), with the frequencies up to `top`.
    pub(crate) fn inverse(f: impl Fn(C) -> C + Sync, t: &[f64], period: f64, top: f64) -> Vec<f64> {
        let a = 9.0 * std::f64::consts::LN_10 / period;
        let dw = 2.0 * std::f64::consts::PI / period;
        let v: Vec<C> = (0..=(top * period) as usize).into_par_iter().map(|k| f(C::new(a, k as f64 * dw))).collect();
        t.par_iter().map(|t| {
            let sum: f64 = v.iter().enumerate().skip(1).map(|(k, v)| (v * C::from_polar(1.0, k as f64 * dw * t)).re).sum();
            (a * t).exp() / period * (v[0].re + 2.0 * sum)
        }).collect()
    }

    pub(crate) fn table(line: impl Fn(f64) -> (C, C), freqs: impl Iterator<Item = f64>) -> Network {
        let freqs: Vec<f64> = freqs.collect();
        let s = freqs.iter().map(|f| line(*f)).map(|(r, t)| vec![r, t, t, r]).collect();
        Network { n: 2, z0: 50.0, freqs, s, noise: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn j(f: f64) -> C {
        C::new(0.0, 2.0 * std::f64::consts::PI * f)
    }

    /// The largest singular value at many frequencies up to `top`, none of them chosen by the fit.
    fn largest(m: &Delayed, top: f64) -> f64 {
        (0..40_000).map(|k| norm(&m.at(j(top * (k as f64 / 39_999.0).powi(3))), m.n)).fold(0.0, f64::max)
    }

    #[test]
    fn the_delay_of_a_channel_does_not_cost_poles() {
        // 2 m, 10.5 ns, 100 wavelengths at the top of the table; 16 dB there, a mismatch to 50 ohm
        let line = |f: f64| exact::line([2.0, 30.0, 275e-9, 100e-12], 2.0, 50.0, f);
        let net = exact::table(line, (0..=1000).map(|k| k as f64 * 10e6));
        let m = fit(&net, 1e-3, None).unwrap();
        assert!(m.max_error <= 1e-3, "{:.2e}", m.max_error);
        assert!(m.order() <= 28, "order {}", m.order());
        // the delay is that of the line without its losses, or a little more: the skin effect slows the wave
        let first = m.parts.iter().filter(|p| p.outputs[0].to != p.from).map(|p| p.delay).fold(f64::INFINITY, f64::min);
        let td = 2.0 * (275e-9f64 * 100e-12).sqrt();
        assert!(first > td - 0.05e-9 && first < td + 0.2e-9, "{first:e} against {td:e}");
        // between the points of the table too, and at zero frequency: 4 ohm in 100
        for k in 1..1000 {
            let f = (k as f64 + 0.5) * 10e6;
            let (r, t) = line(f);
            let s = m.at(j(f));
            assert!((s[0] - r).norm() < 2e-3 && (s[2] - t).norm() < 2e-3, "{f:e}: {} {r} {} {t}", s[0], s[2]);
        }
        assert!((m.dc()[2] - 100.0 / 104.0).abs() < 1e-5, "{:?}", m.dc());
        assert!(m.parts.iter().all(|p| p.poles.iter().all(|q| q.re < 0.0)));
        assert!(largest(&m, 200e9) <= 1.0 + 1e-6, "{}", largest(&m, 200e9));
    }

    #[test]
    fn a_line_without_losses_is_its_delays() {
        // 75 ohm, 2 ns, in 50 ohm: the reflection at one end is the series of the echoes, 0.2 (1 - 0.96 e2 - ...)
        let line = |f: f64| exact::line([0.0, 0.0, 375e-9, 100e-12 / 1.5], 0.4, 50.0, f);
        let m = fit(&exact::table(line, (0..=500).map(|k| k as f64 * 20e6)), 1e-3, None).unwrap();
        assert!(m.max_error <= 1e-3 && m.order() == 0, "{:.2e}, order {}", m.max_error, m.order());
        for p in &m.parts {
            let half = p.delay / 2e-9;
            let odd = p.outputs[0].to != p.from;
            assert!((half - half.round()).abs() < 1e-3 && (half.round() as i64 % 2 == 1) == odd, "{p:?}");
        }
        assert!(largest(&m, 100e9) <= 1.0 + 1e-6, "{}", largest(&m, 100e9) - 1.0);
    }

    #[test]
    fn lumped_elements_are_met_exactly_and_an_active_network_keeps_its_gain() {
        // a low-pass of one pole behind a gain of 10, and a resistive input
        let pole = 2.0 * std::f64::consts::PI * 1e9;
        let truth = |f: f64| vec![C::new(0.2, 0.0), ZERO, 10.0 / (1.0 + j(f) / pole), C::new(-0.1, 0.0)];
        let freqs: Vec<f64> = (1..=60).map(|k| k as f64 * 1e8).collect();
        let net = Network { n: 2, z0: 50.0, s: freqs.iter().map(|f| truth(*f)).collect(), freqs, noise: vec![] };
        let m = fit(&net, 1e-3, None).unwrap();
        assert!(m.max_error < 1e-9, "{:.2e}", m.max_error);
        for f in [0.0, 1.234e9, 50e9] {
            assert!(m.at(j(f)).iter().zip(truth(f)).all(|(a, b)| (a - b).norm() < 1e-8), "{f:e}");
        }
    }

    #[test]
    fn what_a_model_misses_is_said_and_it_is_passive_beyond_the_band() {
        // a filter without losses (its largest singular value is one at every frequency) with 1 % of noise on the
        // table: more than the tolerance, and a fit above one at many frequencies
        let mut state = 1u64;
        let mut noise = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / 2f64.powi(31) - 0.5) * 0.01
        };
        let truth = |f: f64| {
            let s = j(f) / (2.0 * std::f64::consts::PI * 1e9);
            let d = s * s * s + 2.0 * s * s + 2.0 * s + 1.0;
            (-s * s * s / d, 1.0 / d)
        };
        let mut net = exact::table(truth, (1..=300).map(|k| k as f64 * 1e7));
        net.s.iter_mut().for_each(|m| m.iter_mut().for_each(|v| *v = *v * 0.99 + C::new(noise(), noise())));
        assert!(net.passivity_excess() < ACTIVE, "{}", net.passivity_excess());
        let m = fit(&net, 1e-3, Some(12)).unwrap();
        let (worst, (to, from), f) = m.deviation(&net);
        assert!(m.max_error > 1e-3 && m.max_error < 0.02 && (worst - m.max_error).abs() < 1e-12, "{:.2e}", m.max_error);
        let k = net.freqs.iter().position(|x| *x == f).unwrap();
        assert!(((m.at(j(f))[to * 2 + from] - net.s[k][to * 2 + from]).norm() - worst).abs() < 1e-12);
        assert!(largest(&m, 3e9) <= 1.0 + 1e-6 && largest(&m, 300e9) <= 1.0 + 1e-6, "{} {}", largest(&m, 3e9), largest(&m, 300e9));
    }

    #[test]
    fn the_nearest_point_of_a_set_of_half_spaces() {
        // the point (2, 3) and x <= 1, y <= 2.5, x + y <= 5: two of them hold it
        let c = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let a = Mat::from_fn(3, 3, |i, k| c[i][0] * c[k][0] + c[i][1] * c[k][1]);
        let l = nonnegative(&a, &[1.0, 0.5, 0.0]);
        assert!((l[0] - 1.0).abs() < 1e-9 && (l[1] - 0.5).abs() < 1e-9 && l[2] == 0.0, "{l:?}");
        // and with x + y <= 2 alone the point moves along the diagonal
        assert!((nonnegative(&Mat::from_fn(1, 1, |_, _| 2.0), &[3.0])[0] - 1.5).abs() < 1e-9);
    }
}
