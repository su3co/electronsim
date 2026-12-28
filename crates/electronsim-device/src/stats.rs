//! Carrier statistics in logarithms.
//!
//! The density of a band is `N * exp(L(eta))`, where `eta` is the distance
//! of the quasi-Fermi level from the band edge in units of `kT` (positive
//! inside the band) and `N` the effective density of states. At 4 K one
//! volt is 2 760 `kT`: densities such as `exp(-3000)` have no double, their
//! logarithms do. Everything here therefore returns `L`, its slope and its
//! curvature, for any `eta` from minus to plus infinity:
//!
//! - a parabolic band with Fermi-Dirac occupation (`L = ln F_1/2(eta)`):
//!   Boltzmann far below the edge, a degenerate gas far above;
//! - optionally an exponential tail of states below the edge (`width` in
//!   `kT`, `ratio` of its states to `N`). Colder than the tail is wide, the
//!   density below the edge falls as `exp(eta / width)` instead of
//!   `exp(eta)`: the cause of the subthreshold swing that stops improving
//!   below some tens of kelvin.
//!
//! Between `eta = -40` and `60` the function is a table of exact values and
//! slopes (quadrature, cubic Hermite between knots 0.02 apart); outside it
//! is the closed form of each limit, exact to `exp(-40)`.

use crate::dual::Dual;
use electronsim_core::kept::on_own_threads;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::OnceLock;

const LO: f64 = -40.0;
const HI: f64 = 60.0;
const STEP: f64 = 0.02;
const KNOTS: usize = 5001;

/// `1 / (1 + exp(z))` and its product with its complement.
pub(crate) fn occupation(z: f64) -> (f64, f64) {
    if z > 0.0 {
        let e = (-z).exp();
        (e / (1.0 + e), e / ((1.0 + e) * (1.0 + e)))
    } else {
        let e = z.exp();
        (1.0 / (1.0 + e), e / ((1.0 + e) * (1.0 + e)))
    }
}

/// The Fermi-Dirac integral of order one half (normalised: `exp(eta)` far
/// below zero) and its derivative, the integral of order minus one half.
///
/// For `eta` up to 60 by the trapezoidal rule in `t = sqrt(x)`, in which
/// the integrand is smooth and even: the rule converges exponentially. Above,
/// by the Sommerfeld expansion to the term in `eta^-6`.
pub fn fermi_half(eta: f64) -> (f64, f64) {
    if eta > HI {
        let (f, f1, _) = sommerfeld(eta);
        return (f, f1);
    }
    let h = 0.01;
    let tmax = (eta.max(0.0) + 46.0).sqrt();
    let n = (tmax / h).ceil() as usize;
    let (mut s0, mut s1) = (0.0, 0.0);
    for k in 1..=n {
        let t = k as f64 * h;
        let (f, g) = occupation(t * t - eta);
        s0 += t * t * f;
        s1 += t * t * g;
    }
    let c = 4.0 / PI.sqrt() * h;
    (c * s0, c * s1)
}

/// The degenerate limit of [`fermi_half`]: value, slope and curvature.
fn sommerfeld(eta: f64) -> (f64, f64, f64) {
    let a = 4.0 / (3.0 * PI.sqrt());
    let (a2, a4, a6) = (PI.powi(2) / 8.0, 7.0 * PI.powi(4) / 640.0, 31.0 * PI.powi(6) / 3072.0);
    let s = eta.sqrt();
    let f = a * (eta * s + a2 / s + a4 / (eta * eta * s) + a6 / (eta.powi(4) * s));
    let f1 = a * (1.5 * s - 0.5 * a2 / (eta * s) - 2.5 * a4 / (eta.powi(3) * s) - 4.5 * a6 / (eta.powi(5) * s));
    let f2 = a * (0.75 / s + 0.75 * a2 / (eta * eta * s) + 8.75 * a4 / (eta.powi(4) * s) + 24.75 * a6 / (eta.powi(6) * s));
    (f, f1, f2)
}

/// The nodes and weights of the Gauss-Legendre rule with `n` points on
/// (-1, 1).
pub(crate) fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 1.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() < 1e-15 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

/// The occupied part of an exponential tail of states below the band edge,
/// per state of the tail, and its derivative with respect to `eta`; `w` is
/// the width of the tail in `kT`. For `eta` of the table (-40 and above).
fn tail_occupied(eta: f64, w: f64, rule: &[(f64, f64)]) -> (f64, f64, f64) {
    // below eta - 40 every state is full; above the edge there are none
    let full_below = eta - 40.0;
    if full_below >= 0.0 {
        return (1.0, 0.0, 0.0);
    }
    let width = (4.0 * w).clamp(0.1, 2.0);
    let (mut s, mut ds, mut d2s) = (0.0, 0.0, 0.0);
    let mut top = 0.0;
    loop {
        if top <= full_below {
            s += (full_below / w).exp();
            break;
        }
        let bottom = (top - width).max(full_below);
        let (mid, half) = (0.5 * (top + bottom), 0.5 * (top - bottom));
        for (x, weight) in rule {
            let e = mid + half * x;
            let states = (e / w).exp() / w;
            let (f, g) = occupation(e - eta);
            s += half * weight * states * f;
            ds += half * weight * states * g;
            d2s += half * weight * states * g * (1.0-2.0*f);
        }
        top = bottom;
        // all the states below `top` together
        if (top / w).exp() < 1e-18 * s {
            break;
        }
    }
    (s, ds, d2s)
}

/// The Fermi-Dirac integral and its derivative at the knots of the table.
fn fermi_knots() -> &'static (Vec<f64>, Vec<f64>) {
    static TABLE: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    // A Rayon worker may already be waiting here from another device.
    // Scheduling pool work inside OnceLock can re-enter the same initializer.
    TABLE.get_or_init(|| (0..KNOTS).map(|k| fermi_half(LO + k as f64 * STEP)).unzip())
}

/// The statistics of one band at one temperature.
#[derive(Clone, Debug)]
pub struct Statistics {
    l: Vec<f64>,
    l1: Vec<f64>,
    /// The tail: its states per state of the band, and one over its width
    /// in `kT`.
    tail: Option<(f64, f64)>,
    /// Boltzmann statistics (`L = eta` everywhere): what textbook formulas
    /// assume, kept for comparisons with them.
    boltzmann: bool,
}

impl Statistics {
    /// A parabolic band with Fermi-Dirac occupation.
    pub fn fermi() -> &'static Statistics {
        static BAND: OnceLock<Statistics> = OnceLock::new();
        BAND.get_or_init(|| {
            let (f, f1) = fermi_knots();
            Statistics { l: f.iter().map(|x| x.ln()).collect(), l1: f.iter().zip(f1).map(|(x, d)| d / x).collect(), tail: None, boltzmann: false }
        })
    }

    /// The band and an exponential tail of states below its edge: `ratio`
    /// states of the tail per effective state of the band, `width` of the
    /// tail in `kT`.
    pub fn with_tail(ratio: f64, width: f64) -> Statistics {
        Self::tail(ratio,width,true)
    }

    pub(crate) fn tail(ratio:f64, width:f64, tabulate:bool) -> Statistics {
        if ratio <= 0.0 || width <= 0.0 {
            return Statistics::fermi().clone();
        }
        // The closed forms below divide by the distance of 1/width from an
        // integer: a width within a thousandth of such a value is moved by
        // that much (a tenth of a percent of the tail's energy).
        let mut a = 1.0 / width;
        let nearest = a.round();
        if nearest >= 1.0 && (a - nearest).abs() < 1e-3 {
            a = nearest + if a >= nearest { 1e-3 } else { -1e-3 };
        }
        if !tabulate {
            return Statistics { l:vec![], l1:vec![], tail:Some((ratio,a)), boltzmann:false };
        }
        let w = 1.0 / a;
        let rule = gauss_legendre(16);
        let (f, f1) = fermi_knots();
        let knot = |k: usize| {
            let (t, dt, _) = tail_occupied(LO + k as f64 * STEP, w, &rule);
            let n = f[k] + ratio * t;
            (n.ln(), (f1[k] + ratio * dt) / n)
        };
        let (l, l1) = on_own_threads(|| (0..KNOTS).into_par_iter().map(knot).unzip());
        Statistics { l, l1, tail: Some((ratio, a)), boltzmann: false }
    }

    /// Boltzmann statistics: the density is `N exp(eta)` at every `eta`.
    pub fn boltzmann() -> Statistics {
        Statistics { l: vec![], l1: vec![], tail: None, boltzmann: true }
    }

    /// `L(eta)`, the logarithm of the density per effective state, with its
    /// first and second derivatives.
    pub fn eval(&self, eta: f64) -> (f64, f64, f64) {
        if self.boltzmann {
            return (eta, 1.0, 0.0);
        }
        if eta < LO {
            return self.below(eta);
        }
        if eta > HI {
            let (f, f1, f2) = sommerfeld(eta);
            let n = f + self.tail.map_or(0.0, |(r, _)| r);
            let s = f1 / n;
            return (n.ln(), s, f2 / n - s * s);
        }
        if self.l.is_empty() {
            // For a spatially varying lattice temperature evaluate just the
            // occupied states needed at this node, without a table per node.
            let (ratio,a) = self.tail.unwrap();
            static RULE: OnceLock<Vec<(f64,f64)>> = OnceLock::new();
            let (t,d,dd) = tail_occupied(eta,1.0/a,RULE.get_or_init(|| gauss_legendre(16)));
            let (l,s,c) = Statistics::fermi().eval(eta);
            let band = l.exp();
            let n = band+ratio*t;
            let slope = (band*s+ratio*d)/n;
            return (n.ln(),slope,(band*(c+s*s)+ratio*dd)/n-slope*slope);
        }
        let u = (eta - LO) / STEP;
        let k = (u as usize).min(KNOTS - 2);
        let t = u - k as f64;
        let (a, b, da, db) = (self.l[k], self.l[k + 1], self.l1[k] * STEP, self.l1[k + 1] * STEP);
        let (t2, t3) = (t * t, t * t * t);
        let v = (2.0 * t3 - 3.0 * t2 + 1.0) * a + (t3 - 2.0 * t2 + t) * da + (3.0 * t2 - 2.0 * t3) * b + (t3 - t2) * db;
        let d = (6.0 * t2 - 6.0 * t) * (a - b) + (3.0 * t2 - 4.0 * t + 1.0) * da + (3.0 * t2 - 2.0 * t) * db;
        let c = (12.0 * t - 6.0) * (a - b) + (6.0 * t - 4.0) * da + (6.0 * t - 2.0) * db;
        (v, d / STEP, c / (STEP * STEP))
    }

    /// Far below the edge (the terms left out are `exp(eta)` times those
    /// kept).
    fn below(&self, eta: f64) -> (f64, f64, f64) {
        let Some((r, a)) = self.tail else { return (eta, 1.0, 0.0) };
        if a < 1.0 {
            // colder than the tail is wide: the tail holds the carriers,
            // n = exp(a eta) (r C + b exp((1 - a) eta))
            let c = r * PI * a / (PI * a).sin();
            let b = 1.0 - r * a / (1.0 - a);
            let t = ((1.0 - a) * eta).exp();
            let n = c + b * t;
            (a * eta + n.ln(), a + b * t * (1.0 - a) / n, b * c * t * (1.0 - a) * (1.0 - a) / (n * n))
        } else if a < 2.0 {
            // n = exp(eta) (b - g exp((a - 1) eta))
            let b = 1.0 + r * a / (a - 1.0);
            let g = r * a * PI / (PI * (a - 1.0)).sin();
            let t = ((a - 1.0) * eta).exp();
            let n = b - g * t;
            (eta + n.ln(), 1.0 - g * t * (a - 1.0) / n, -g * b * t * (a - 1.0) * (a - 1.0) / (n * n))
        } else {
            (eta + (1.0 + r * a / (a - 1.0)).ln(), 1.0, 0.0)
        }
    }

    /// The `eta` at which `L` has the value `l`, from a guess: Newton's
    /// method, with the middle of the closest values found on either side
    /// wherever a step leaves them or does not halve the distance to `l`
    /// (`L` rises everywhere, and with a tail it is not concave).
    pub fn inverse(&self, l: f64, guess: f64) -> f64 {
        let mut eta = guess;
        let (mut lo, mut hi) = (f64::NEG_INFINITY, f64::INFINITY);
        let mut last = f64::INFINITY;
        for _ in 0..200 {
            let (v, d, _) = self.eval(eta);
            if v > l { hi = eta } else { lo = eta }
            let mut next = eta - (v - l) / d;
            if !(next >= lo && next <= hi) || ((v - l).abs() > 0.5 * last && lo.is_finite() && hi.is_finite()) {
                next = 0.5 * (lo + hi);
            }
            last = (v - l).abs();
            if (next - eta).abs() <= 1e-14 * eta.abs().max(1.0) {
                return next;
            }
            eta = next;
        }
        eta
    }

    /// The change of `eta` that changes `L` by `dl`, from `eta`. A small
    /// change is taken to first order: exactly proportional to `dl`, with
    /// none of the rounding of `eta` itself.
    pub fn shift(&self, eta: f64, dl: f64) -> f64 {
        let (l, l1, _) = self.eval(eta);
        if dl.abs() < 1e-4 { dl / l1 } else { self.inverse(l + dl, eta) - eta }
    }

    /// `L` of a number that carries derivatives.
    pub fn ln<const N: usize>(&self, eta: Dual<N>) -> Dual<N> {
        let (v, d, _) = self.eval(eta.v);
        eta.chain(v, d)
    }

    /// The slope of `L` of a number that carries derivatives.
    pub fn slope<const N: usize>(&self, eta: Dual<N>) -> Dual<N> {
        let (_, d, c) = self.eval(eta.v);
        eta.chain(d, c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fermi_integrals_have_their_known_values() {
        let (f, f1) = fermi_half(0.0);
        // (1 - 2^-1/2) zeta(3/2) and (1 - 2^1/2) zeta(1/2)
        assert!((f - 0.765_147_024_625_408).abs() < 1e-13, "{f}");
        assert!((f1 - 0.604_898_643_421_630).abs() < 1e-13, "{f1}");
        // Boltzmann below, a degenerate gas above
        let (f, _) = fermi_half(-30.0);
        assert!((f / (-30.0f64).exp() - 1.0).abs() < 1e-12);
        let (f, f1) = fermi_half(59.9);
        let (g, g1, _) = sommerfeld(59.9);
        assert!((f / g - 1.0).abs() < 1e-11 && (f1 / g1 - 1.0).abs() < 1e-10, "{} {}", f / g - 1.0, f1 / g1 - 1.0);
    }

    #[test]
    fn gauss_legendre_integrates_polynomials() {
        let rule = gauss_legendre(16);
        let s: f64 = rule.iter().map(|(x, w)| w * x.powi(30)).sum();
        assert!((s - 2.0 / 31.0).abs() < 1e-14);
    }

    fn joins(st: &Statistics, tol: f64) {
        for seam in [LO, HI] {
            let (a, b) = (st.eval(seam - 1e-9), st.eval(seam + 1e-9));
            assert!((b.0 - a.0 - 2e-9 * a.1).abs() < tol && (a.1 - b.1).abs() < tol, "seam {seam}: {a:?} {b:?}");
        }
        // the slope is the derivative of the value
        for eta in [-900.0, -75.0, -41.0, -39.99, -12.3, -0.01, 0.0, 3.3, 59.99, 60.5, 400.0] {
            let h = 1e-4;
            let d = (st.eval(eta + h).0 - st.eval(eta - h).0) / (2.0 * h);
            let c = (st.eval(eta + h).1 - st.eval(eta - h).1) / (2.0 * h);
            let (_, s, k) = st.eval(eta);
            assert!((d - s).abs() < 1e-7, "slope at {eta}: {d} {s}");
            assert!((c - k).abs() < 2e-4, "curvature at {eta}: {c} {k}");
        }
    }

    #[test]
    fn the_band_joins_its_limits() {
        let st = Statistics::fermi();
        joins(st, 1e-10);
        assert_eq!(st.eval(-3000.0).0, -3000.0);
        let (l, s, _) = st.eval(0.0);
        assert!((l - 0.765_147_024_625_408f64.ln()).abs() < 1e-12 && (s - 0.604_898_643_421_630 / 0.765_147_024_625_408).abs() < 1e-12);
    }

    #[test]
    fn a_tail_joins_its_limits_at_every_width() {
        for width in [0.116, 0.4, 0.7, 1.0, 1.5, 8.0, 100.0] {
            joins(&Statistics::with_tail(0.03, width), 1e-10);
        }
    }

    #[test]
    fn a_cold_tail_sets_the_slope() {
        // 3 meV at 4.2 K is 8.3 kT
        let (r, w) = (0.05, 8.3);
        let st = Statistics::with_tail(r, w);
        let (l, s, _) = st.eval(-500.0);
        assert!((s - 1.0 / w).abs() < 1e-12);
        let c = (PI / w) / (PI / w).sin();
        assert!((l - (-500.0 / w + (r * c).ln())).abs() < 1e-10);
        // warm, the tail only adds states at the edge
        let st = Statistics::with_tail(0.05, 0.116);
        let (l, s, _) = st.eval(-200.0);
        assert!((s - 1.0).abs() < 1e-12 && (l + 200.0 - (1.0 + 0.05 / (1.0 - 0.116f64)).ln()).abs() < 1e-10);
        // and every state of it is full far above the edge
        let (l, _, _) = st.eval(30.0);
        assert!((l.exp() - fermi_half(30.0).0 - 0.05).abs() < 1e-9);
    }

    #[test]
    fn the_inverse_undoes_the_logarithm() {
        for st in [Statistics::fermi().clone(), Statistics::with_tail(0.02, 9.6), Statistics::with_tail(1.0, 0.3)] {
            for eta in [-3000.0, -45.0, -39.99, -7.3, 0.0, 4.2, 59.9, 61.0, 900.0] {
                let l = st.eval(eta).0;
                for guess in [eta + 0.3, -2000.0, 0.0, 500.0] {
                    let back = st.inverse(l, guess);
                    assert!((back - eta).abs() < 1e-9 * eta.abs().max(1.0), "{eta} from {guess}: {back}");
                }
            }
        }
    }
}
