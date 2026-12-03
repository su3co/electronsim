//! Rational models of tabulated frequency responses (vector fitting).
//!
//! A table of S-parameters describes a network at the frequencies of the
//! table only. The operating point and the time-domain analysis need it at
//! every frequency, causally: a rational function of `s = j omega` with
//! stable poles,
//!
//! ```text
//! f(s) = d + sum_m r_m / (s - p_m)
//! ```
//!
//! with the same poles for every entry of the matrix. It is found by vector
//! fitting (Gustavsen and Semlyen, 1999): starting from poles spread over
//! the band, each iteration solves a linear least-squares problem whose
//! solution moves the poles to better places; complex poles come in
//! conjugate pairs, so that the model is real in time; unstable poles are
//! mirrored into the left half plane. The entries share the poles through
//! the QR reduction of Deschrijver et al. (2008): one small problem per
//! entry instead of one large problem.
//!
//! The dense least squares and the eigenvalues are faer's.

use anyhow::{Result, bail};
use faer::Mat;
use faer::linalg::solvers::SolveLstsq;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

type C = Complex64;

/// A pole of a real rational function: real, or the upper one of a
/// conjugate pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pole {
    pub re: f64,
    /// Zero for a real pole, positive for a pair.
    pub im: f64,
}

/// `f_e(s) = d_e + sum_m [ r_em / (s - p_m) (+ conj(r_em) / (s - conj(p_m)) for a pair) ]`
/// for every entry `e` of a matrix.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Rational {
    pub poles: Vec<Pole>,
    /// `residues[m][e]`: the residue of entry `e` at pole `m` (real for a
    /// real pole).
    pub residues: Vec<Vec<C>>,
    /// The constant term of every entry.
    pub d: Vec<f64>,
    /// Largest and root-mean-square deviation from the data it was fitted to.
    pub max_error: f64,
    pub rms_error: f64,
}

impl Rational {
    /// Number of entries.
    pub fn entries(&self) -> usize {
        self.d.len()
    }

    /// Number of real states of a realisation (one per real pole, two per pair).
    pub fn order(&self) -> usize {
        self.poles.iter().map(|p| if p.im == 0.0 { 1 } else { 2 }).sum()
    }

    /// The values at `s`.
    pub fn at(&self, s: C) -> Vec<C> {
        let mut out: Vec<C> = self.d.iter().map(|d| C::new(*d, 0.0)).collect();
        for (p, r) in self.poles.iter().zip(&self.residues) {
            if p.im == 0.0 {
                let g = 1.0 / (s - p.re);
                for (o, r) in out.iter_mut().zip(r) {
                    *o += r.re * g;
                }
            } else {
                let (g1, g2) = (1.0 / (s - C::new(p.re, p.im)), 1.0 / (s - C::new(p.re, -p.im)));
                for (o, r) in out.iter_mut().zip(r) {
                    *o += r * g1 + r.conj() * g2;
                }
            }
        }
        out
    }
}

/// The basis functions of a pole set at `s`: `1 / (s - p)` for a real pole;
/// for a pair, `1/(s - p) + 1/(s - p*)` and `j/(s - p) - j/(s - p*)`, whose
/// real coefficients are the real and imaginary parts of the residue.
fn basis(poles: &[Pole], s: C, out: &mut Vec<C>) {
    out.clear();
    for p in poles {
        if p.im == 0.0 {
            out.push(1.0 / (s - p.re));
        } else {
            let (g1, g2) = (1.0 / (s - C::new(p.re, p.im)), 1.0 / (s - C::new(p.re, -p.im)));
            out.push(g1 + g2);
            out.push(C::new(0.0, 1.0) * (g1 - g2));
        }
    }
}

fn start_poles(count: usize, wmin: f64, wmax: f64) -> Vec<Pole> {
    // pairs spread linearly over the band, weakly damped
    let pairs = count / 2;
    let lo = if wmin > 0.0 { wmin } else { wmax / (pairs.max(1) as f64 * 2.0) };
    let mut p = vec![];
    for k in 0..pairs {
        let w = if pairs == 1 { 0.5 * (lo + wmax) } else { lo + (wmax - lo) * k as f64 / (pairs - 1) as f64 };
        p.push(Pole { re: -w / 100.0, im: w });
    }
    if count % 2 == 1 {
        p.push(Pole { re: -0.5 * (lo + wmax), im: 0.0 });
    }
    p
}

/// One relocation of the poles. `f[e][k]` is entry `e` at `s[k]`.
fn relocate(poles: &[Pole], s: &[C], f: &[Vec<C>]) -> Result<Vec<Pole>> {
    let m: usize = poles.iter().map(|p| if p.im == 0.0 { 1 } else { 2 }).sum();
    let k = s.len();
    let mut phi: Vec<Vec<C>> = Vec::with_capacity(k);
    let mut row = vec![];
    for sk in s {
        basis(poles, *sk, &mut row);
        phi.push(row.clone());
    }
    // per entry: [phi | 1 | -f phi | f] (real and imaginary parts stacked), reduced by QR to
    // the rows that involve the weights of sigma(s) = 1 + sum c phi only
    let cols = 2 * m + 2;
    let mut big = Mat::<f64>::zeros(f.len() * m, m);
    let mut rhs = Mat::<f64>::zeros(f.len() * m, 1);
    for (e, fe) in f.iter().enumerate() {
        let a = Mat::<f64>::from_fn(2 * k, cols, |i, j| {
            let (kk, im) = (i % k, i >= k);
            let v = if j < m {
                phi[kk][j]
            } else if j == m {
                C::new(1.0, 0.0)
            } else if j < 2 * m + 1 {
                -fe[kk] * phi[kk][j - m - 1]
            } else {
                fe[kk]
            };
            if im { v.im } else { v.re }
        });
        let qr = a.qr();
        let r = qr.thin_R();
        for i in 0..m {
            for j in 0..m {
                big[(e * m + i, j)] = r[(m + 1 + i, m + 1 + j)];
            }
            rhs[(e * m + i, 0)] = r[(m + 1 + i, 2 * m + 1)];
        }
    }
    let c = big.col_piv_qr().solve_lstsq(&rhs);
    // the zeros of sigma are the eigenvalues of A - b c^T
    let mut h = Mat::<f64>::zeros(m, m);
    let mut i = 0;
    for p in poles {
        if p.im == 0.0 {
            h[(i, i)] = p.re;
            for j in 0..m {
                h[(i, j)] -= c[(j, 0)];
            }
            i += 1;
        } else {
            h[(i, i)] = p.re;
            h[(i, i + 1)] = p.im;
            h[(i + 1, i)] = -p.im;
            h[(i + 1, i + 1)] = p.re;
            for j in 0..m {
                h[(i, j)] -= 2.0 * c[(j, 0)];
            }
            i += 2;
        }
    }
    let ev = match h.eigenvalues() {
        Ok(ev) => ev,
        Err(e) => bail!("the pole relocation failed: {e:?}"),
    };
    let scale = ev.iter().map(|z| z.norm()).fold(0.0, f64::max).max(1e-300);
    let mut out = vec![];
    for z in ev {
        if !z.re.is_finite() || !z.im.is_finite() {
            bail!("the pole relocation gave a non-finite pole");
        }
        // unstable poles are mirrored into the left half plane
        let re = -z.re.abs();
        if z.im.abs() <= 1e-10 * scale {
            out.push(Pole { re: if re == 0.0 { -1e-12 * scale } else { re }, im: 0.0 });
        } else if z.im > 0.0 {
            out.push(Pole { re: if re == 0.0 { -1e-12 * scale } else { re }, im: z.im });
        }
    }
    out.sort_by(|a, b| a.im.partial_cmp(&b.im).unwrap().then(a.re.partial_cmp(&b.re).unwrap()));
    Ok(out)
}

/// Residues and constants for fixed poles, and the errors of the fit.
fn residues(poles: &[Pole], s: &[C], f: &[Vec<C>]) -> Rational {
    let m: usize = poles.iter().map(|p| if p.im == 0.0 { 1 } else { 2 }).sum();
    let k = s.len();
    let mut phi: Vec<Vec<C>> = Vec::with_capacity(k);
    let mut row = vec![];
    for sk in s {
        basis(poles, *sk, &mut row);
        phi.push(row.clone());
    }
    let a = Mat::<f64>::from_fn(2 * k, m + 1, |i, j| {
        let (kk, im) = (i % k, i >= k);
        let v = if j < m { phi[kk][j] } else { C::new(1.0, 0.0) };
        if im { v.im } else { v.re }
    });
    let b = Mat::<f64>::from_fn(2 * k, f.len(), |i, e| if i >= k { f[e][i % k].im } else { f[e][i].re });
    let x = a.col_piv_qr().solve_lstsq(&b);
    let mut res = vec![];
    let mut i = 0;
    for p in poles {
        if p.im == 0.0 {
            res.push((0..f.len()).map(|e| C::new(x[(i, e)], 0.0)).collect());
            i += 1;
        } else {
            res.push((0..f.len()).map(|e| C::new(x[(i, e)], x[(i + 1, e)])).collect());
            i += 2;
        }
    }
    let mut r = Rational { poles: poles.to_vec(), residues: res, d: (0..f.len()).map(|e| x[(m, e)]).collect(), max_error: 0.0, rms_error: 0.0 };
    let (mut worst, mut sum) = (0.0f64, 0.0);
    for (kk, sk) in s.iter().enumerate() {
        let v = r.at(*sk);
        for (e, fe) in f.iter().enumerate() {
            let d = (v[e] - fe[kk]).norm();
            worst = worst.max(d);
            sum += d * d;
        }
    }
    r.max_error = worst;
    r.rms_error = (sum / (k * f.len()) as f64).sqrt();
    r
}

/// Fit with `order` real states (pairs of complex poles, and one real pole
/// when `order` is odd) and `iterations` relocations. `freqs` in hertz,
/// `f[e][k]` entry `e` at frequency `k`.
pub fn fit_order(freqs: &[f64], f: &[Vec<C>], order: usize, iterations: usize) -> Result<Rational> {
    if freqs.len() < 2 || f.is_empty() || f.iter().any(|fe| fe.len() != freqs.len()) {
        bail!("a rational fit needs at least two frequencies and one value per frequency");
    }
    if order == 0 || 2 * freqs.len() < 2 * order + 2 {
        bail!("{} frequencies cannot determine a model of order {order}", freqs.len());
    }
    // frequencies are scaled to the top of the band: the least-squares problems stay well conditioned
    let w0 = 2.0 * std::f64::consts::PI * freqs[freqs.len() - 1];
    let s: Vec<C> = freqs.iter().map(|x| C::new(0.0, 2.0 * std::f64::consts::PI * x / w0)).collect();
    let mut poles = start_poles(order, s[0].im, 1.0);
    for _ in 0..iterations {
        poles = relocate(&poles, &s, f)?;
    }
    let mut r = residues(&poles, &s, f);
    for (p, res) in r.poles.iter_mut().zip(r.residues.iter_mut()) {
        p.re *= w0;
        p.im *= w0;
        res.iter_mut().for_each(|x| *x *= w0);
    }
    Ok(r)
}

/// Fit with the smallest order (up to `max_order`) whose largest deviation
/// from the data is below `tol`; if none reaches it, the best one found.
pub fn fit(freqs: &[f64], f: &[Vec<C>], tol: f64, max_order: usize) -> Result<Rational> {
    let cap = max_order.min(freqs.len().saturating_sub(2)).max(1);
    let mut best: Option<Rational> = None;
    let mut order = 2.min(cap);
    loop {
        if let Ok(r) = fit_order(freqs, f, order, 12) {
            let better = best.as_ref().is_none_or(|b| r.max_error < b.max_error);
            if better {
                best = Some(r);
            }
            if best.as_ref().is_some_and(|b| b.max_error <= tol) {
                break;
            }
        }
        if order >= cap {
            break;
        }
        // small steps while the model is small, then by half
        order = (order + (order / 2).max(2)).min(cap);
    }
    best.ok_or_else(|| anyhow::anyhow!("no rational model could be fitted to the data"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: usize, fmin: f64, fmax: f64) -> Vec<f64> {
        (0..n).map(|k| fmin + (fmax - fmin) * k as f64 / (n - 1) as f64).collect()
    }

    #[test]
    fn recovers_a_known_rational_function() {
        // one real pole and one pair, two entries with different residues
        let truth = Rational {
            poles: vec![Pole { re: -2e9, im: 0.0 }, Pole { re: -1e9, im: 2.0e10 }],
            residues: vec![vec![C::new(3e9, 0.0), C::new(-1e9, 0.0)], vec![C::new(2e9, 5e9), C::new(1e9, -3e9)]],
            d: vec![0.2, -0.1],
            max_error: 0.0,
            rms_error: 0.0,
        };
        let freqs = grid(120, 1e7, 8e9);
        let f: Vec<Vec<C>> = (0..2).map(|e| freqs.iter().map(|x| truth.at(C::new(0.0, 2.0 * std::f64::consts::PI * x))[e]).collect()).collect();
        let r = fit_order(&freqs, &f, 3, 10).unwrap();
        assert!(r.max_error < 1e-9, "{}", r.max_error);
        assert_eq!(r.order(), 3);
        let pair = r.poles.iter().find(|p| p.im > 0.0).unwrap();
        assert!((pair.re + 1e9).abs() < 1e-3 * 1e9 && (pair.im - 2e10).abs() < 1e-6 * 2e10, "{pair:?}");
        let real = r.poles.iter().find(|p| p.im == 0.0).unwrap();
        assert!((real.re + 2e9).abs() < 1e-5 * 2e9, "{real:?}");
        // the model continues the data: at DC and above the band
        for w in [0.0, 1e11] {
            let (a, b) = (r.at(C::new(0.0, w)), truth.at(C::new(0.0, w)));
            assert!((a[0] - b[0]).norm() < 1e-8 && (a[1] - b[1]).norm() < 1e-8);
        }
        // and the order is found when it is not given
        let auto = fit(&freqs, &f, 1e-6, 20).unwrap();
        assert!(auto.max_error < 1e-6 && auto.order() <= 6, "order {} error {}", auto.order(), auto.max_error);
    }

    #[test]
    fn a_delay_needs_many_poles_and_stays_stable() {
        // a matched line: exp(-s td) with a little loss
        let td = 0.2e-9;
        let freqs = grid(200, 0.0, 10e9);
        let f = vec![freqs.iter().map(|x| 0.9 * C::from_polar(1.0, -2.0 * std::f64::consts::PI * x * td)).collect::<Vec<C>>()];
        let r = fit(&freqs, &f, 2e-3, 40).unwrap();
        assert!(r.max_error < 2e-3, "{} with order {}", r.max_error, r.order());
        assert!(r.poles.iter().all(|p| p.re < 0.0));
    }
}
