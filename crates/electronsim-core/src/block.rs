//! Linear blocks given by their scattering matrix, in the circuit equations.
//!
//! The unknowns of a block are the currents into its ports. With the waves
//! `a = U v + W i` that enter and `b = U v - W i` that leave, its equations
//! are `b = S a`. In the small-signal analyses `S` is taken at the frequency
//! of the sweep, in the operating point at zero frequency; in the transient
//! analysis every part of the time-domain model ([`Delayed`]) is a delay
//! and a set of first-order filters.
//!
//! The filters are integrated exactly for a wave that runs in a straight
//! line from time point to time point (recursive convolution: Semlyen and
//! Dabuleanu, IEEE Trans. Power App. Syst. 94(2), 561-571, 1975; Lin and
//! Kuh, IEEE Trans. Circuits Syst. I 39(11), 879-892, 1992), so the step is
//! limited by the waves and not by the poles, and the response of a filter
//! has no error of its own at the time points. With equal steps the result
//! is a weighted mean of `S` over the frequency axis: what is passive there
//! stays passive in time.

use crate::delayed::Delayed;
use crate::line::Line;
use crate::circuit::BOLTZMANN;
use crate::sparse::Pattern;
use crate::touchstone::Network;
use num_complex::Complex64;
use std::sync::{Arc, OnceLock};

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);

/// What relates the waves of a block.
#[derive(Debug)]
pub(crate) enum Law {
    /// A table over frequency and the model fitted to it. `rest`: what the table differs by from a model
    /// with delays.
    Table { net: Network, model: Arc<Delayed>, rest: OnceLock<Vec<Vec<C>>> },
    /// A uniform line at a temperature (kelvin). Its time-domain model is made when a transient analysis asks.
    Line { line: Line, kelvin: f64, model: OnceLock<Arc<Delayed>> },
}

impl Law {
    pub(crate) fn table(net: &Network, model: &Delayed) -> Law {
        Law::Table { net: net.clone(), model: Arc::new(model.clone()), rest: OnceLock::new() }
    }

    /// The scattering matrix at the angular frequency `omega`. For a table: its own values at its points
    /// and straight lines between them; the model outside the band. In a network with delays a straight
    /// line between two values would cut across the turn of their phases: there it is the deviation from
    /// the model that runs in a straight line from point to point.
    pub(crate) fn at(&self, omega: f64) -> Vec<C> {
        match self {
            Law::Line { line, .. } => line.at(omega),
            Law::Table { net, model, rest } => {
                let f = omega / (2.0 * std::f64::consts::PI);
                let k = net.freqs.len();
                let inside = f >= net.freqs[0] * (1.0 - 1e-9) && f <= net.freqs[k - 1] * (1.0 + 1e-9);
                if inside && !model.has_delay() {
                    return net.at(f);
                }
                let mut s = model.at(C::new(0.0, omega));
                if !inside {
                    return s;
                }
                let rest = rest.get_or_init(|| {
                    net.freqs.iter().zip(&net.s).map(|(f, m)| {
                        let own = model.at(C::new(0.0, 2.0 * std::f64::consts::PI * f));
                        m.iter().zip(&own).map(|(a, b)| a - b).collect()
                    }).collect()
                });
                let hi = net.freqs.partition_point(|x| *x <= f).clamp(1, k - 1);
                let t = ((f - net.freqs[hi - 1]) / (net.freqs[hi] - net.freqs[hi - 1])).clamp(0.0, 1.0);
                for (e, v) in s.iter_mut().enumerate() {
                    *v += rest[hi - 1][e] * (1.0 - t) + rest[hi][e] * t;
                }
                s
            }
        }
    }

    /// The matrix at zero frequency.
    fn dc(&self) -> Vec<f64> {
        match self {
            Law::Table { model, .. } => model.dc(),
            Law::Line { line, .. } => line.at(0.0).iter().map(|v| v.re).collect(),
        }
    }

    /// The model of the transient analysis.
    fn model(&self) -> Arc<Delayed> {
        match self {
            Law::Table { model, .. } => model.clone(),
            Law::Line { line, model, .. } => model.get_or_init(|| line.model()).clone(),
        }
    }

    fn has_delay(&self) -> bool {
        match self {
            Law::Table { model, .. } => model.has_delay(),
            Law::Line { line, .. } => line.has_delay(),
        }
    }

    /// The correlation of what the noise of the block adds to its equations at `f` hertz (row-major, in the units
    /// of the waves squared per hertz), and what the noise is.
    pub(crate) fn noise(&self, f: f64) -> Option<(&'static str, Vec<C>)> {
        let s = self.at(2.0 * std::f64::consts::PI * f);
        match self {
            Law::Table { net, .. } => net.noise_waves(f, &s).map(|w| ("noise", w.to_vec())),
            // the thermal noise of a passive network at one temperature: 4 k T (1 - S S^H) for waves whose squares
            // are powers (Bosma, Philips Res. Rep. Suppl. 10, 1967)
            Law::Line { kelvin, .. } => {
                let n = s.len().isqrt();
                Some(("thermal", (0..n * n).map(|e| (e / n, e % n)).map(|(i, j)| {
                    let through: C = (0..n).map(|k| s[i * n + k] * s[j * n + k].conj()).sum();
                    4.0 * BOLTZMANN * kelvin * (if i == j { 1.0 } else { 0.0 } - through)
                }).collect()))
            }
        }
    }
}

/// `exp(z)`, `(exp(z) - 1) / z` and `(exp(z) - 1 - z) / z^2`.
pub(crate) fn exponentials(z: C) -> [C; 3] {
    if z.im == 0.0 {
        // (all poles of a line are real, and there are many)
        let z = z.re;
        let (e, p1, p2) = if z.abs() < 1.0 {
            let p2 = 0.5 * (2..20).rev().fold(0.0, |p2, k| p2 * z / (k + 1) as f64 + 1.0);
            let p1 = 1.0 + z * p2;
            (1.0 + z * p1, p1, p2)
        } else {
            let e = z.exp();
            let p1 = (e - 1.0) / z;
            (e, p1, (p1 - 1.0) / z)
        };
        return [e.into(), p1.into(), p2.into()];
    }
    if z.norm_sqr() < 1.0 {
        let mut p2 = ZERO;
        for k in (2..20).rev() {
            p2 = p2 * z / (k + 1) as f64 + 1.0;
        }
        let p2 = 0.5 * p2;
        let p1 = 1.0 + z * p2;
        [1.0 + z * p1, p1, p2]
    } else {
        let e = z.exp();
        let p1 = (e - 1.0) / z;
        [e, p1, (p1 - 1.0) / z]
    }
}

/// The states of one part of the model.
#[derive(Debug, Default)]
struct Filter {
    /// At the last accepted time point.
    x: Vec<C>,
    /// At the time point in hand: the part that is known, and what a unit of the wave in hand adds.
    known: Vec<C>,
    gain: Vec<C>,
    /// The exponentials of the last few intervals (with equal steps they come back).
    memo: Vec<(f64, Vec<[C; 3]>)>,
}

/// The transient analysis of a block.
#[derive(Debug)]
struct Run {
    model: Arc<Delayed>,
    longest: f64,
    /// The ports and the delays after which a corner of the wave that enters there can be seen elsewhere.
    fronts: Vec<(usize, f64)>,
    /// The largest wave there has been.
    largest: f64,
    filters: Vec<Filter>,
    /// The accepted time points, and the waves that entered there (`n` per time point).
    times: Vec<f64>,
    waves: Vec<f64>,
    /// The two times that `s` and `c` are for: `b = s a + c` at the second one.
    span: (f64, f64),
    s: Vec<f64>,
    c: Vec<f64>,
}

#[derive(Debug)]
pub(crate) struct Block {
    pub(crate) n: usize,
    ports: Vec<(i32, i32)>,
    /// The unknowns of the port currents, which are also the rows of the equations.
    pub(crate) currents: Vec<usize>,
    /// Slots `(p_i, i_i)`, `(n_i, i_i)`.
    kcl: Vec<[usize; 2]>,
    /// Slots of equation `i`, port `j`: `(p_j)`, `(n_j)`, `(i_j)`.
    row: Vec<[usize; 3]>,
    /// `a = u v + w i` (row-major).
    u: Vec<f64>,
    w: Vec<f64>,
    pub(crate) law: Law,
    run: Option<Run>,
}

/// The last four of the `m` points of a wave, at least two, in their order:
/// `at(k)` is the point `k`. Before the first one the wave stood still.
pub(crate) fn last_four(m: usize, at: impl Fn(usize) -> (f64, f64)) -> [(f64, f64); 4] {
    let ((first, value), now) = (at(0), at(m - 1).0);
    [4, 3, 2, 1].map(|k| if k <= m { at(m - k) } else { (first - (k - m) as f64 * (now - first), value) })
}

/// Whether a curve through four points `(time, value)` has a corner at the
/// third: its slope changes there, by much more than at the point before, and
/// by enough to matter. Over the shorter of the two steps at the corner the
/// bend must stand out from the rounding of the values, over the longer one it
/// must exceed `least()`.
pub(crate) fn corner(p: [(f64, f64); 4], least: impl FnOnce() -> f64) -> bool {
    let slope = |k: usize| (p[k + 1].1 - p[k].1) / (p[k + 1].0 - p[k].0);
    let (bend, before) = ((slope(2) - slope(1)).abs(), (slope(1) - slope(0)).abs());
    let (first, second) = (p[2].0 - p[1].0, p[3].0 - p[2].0);
    bend > 4.0 * before && bend * first.min(second) > 1e-6 * (p[2].1.abs() + p[3].1.abs()) + 1e-9 && bend * first.max(second) > least()
}

impl Block {
    /// `slot` gives the place of a matrix entry (row, column; -1: ground).
    pub(crate) fn new(pattern: &mut Pattern, slot: fn(&mut Pattern, i32, i32) -> usize, ports: Vec<(i32, i32)>, currents: &[i32], u: Vec<f64>, w: Vec<f64>, law: Law) -> Block {
        let n = ports.len();
        let kcl = (0..n).map(|i| [slot(pattern, ports[i].0, currents[i]), slot(pattern, ports[i].1, currents[i])]).collect();
        let row = (0..n * n).map(|k| (currents[k / n], k % n)).map(|(r, j)| [slot(pattern, r, ports[j].0), slot(pattern, r, ports[j].1), slot(pattern, r, currents[j])]).collect();
        Block { n, ports, currents: currents.iter().map(|b| *b as usize).collect(), kcl, row, u, w, law, run: None }
    }

    /// Whether a wave takes longer than no time from one port to another.
    pub(crate) fn has_delay(&self) -> bool {
        self.law.has_delay()
    }

    /// The equations for the scattering matrix `s`: the entries go to `add`.
    fn stamp<T>(&self, s: &[T], mut add: impl FnMut(usize, T))
    where
        T: Copy + From<f64> + std::ops::Mul<f64, Output = T> + std::ops::Add<Output = T> + std::ops::Sub<Output = T> + std::ops::Neg<Output = T>,
    {
        let n = self.n;
        for i in 0..n {
            add(self.kcl[i][0], T::from(1.0));
            add(self.kcl[i][1], T::from(-1.0));
            for j in 0..n {
                // (u - s u) v - (w + s w) i = 0
                let (mut su, mut sw) = (T::from(0.0), T::from(0.0));
                for k in 0..n {
                    su = su + s[i * n + k] * self.u[k * n + j];
                    sw = sw + s[i * n + k] * self.w[k * n + j];
                }
                let slots = self.row[i * n + j];
                let v = T::from(self.u[i * n + j]) - su;
                add(slots[0], v);
                add(slots[1], -v);
                add(slots[2], -(T::from(self.w[i * n + j]) + sw));
            }
        }
    }

    pub(crate) fn load_ac(&self, omega: f64, add: impl FnMut(usize, C)) {
        self.stamp(&self.law.at(omega), add);
    }

    /// The equations of the operating point (`time`: none) or of a time
    /// point. Returns the right-hand side of each equation.
    pub(crate) fn load(&mut self, time: Option<f64>, add: impl FnMut(usize, f64)) -> Vec<f64> {
        match (time, self.run.take()) {
            (Some(time), Some(mut run)) => {
                run.prepare(time, self.n);
                self.stamp(&run.s, add);
                let c = run.c.clone();
                self.run = Some(run);
                c
            }
            (_, run) => {
                self.run = run;
                self.stamp(&self.law.dc(), add);
                vec![0.0; self.n]
            }
        }
    }

    /// Accept the solution `x` at `time`. The times at which corners of the
    /// waves arrive at a port go to `ask`, if a wave bends there by more than the
    /// part `least` of the largest one over a step.
    ///
    /// Between two ports a corner arrives once. With more ports every
    /// reflection makes several of it, one for each way on, each with its own
    /// delay: soon more than there are time steps. There only a corner counts
    /// that the step control would notice, one whose bend times `coarse` (the
    /// longest step over the relative error allowed) exceeds the largest wave.
    pub(crate) fn accept(&mut self, time: f64, x: &[f64], coarse: f64, least: f64, mut ask: impl FnMut(f64)) {
        let n = self.n;
        let v = |i: i32| if i < 0 { 0.0 } else { x[i as usize] };
        let a: Vec<f64> = (0..n).map(|i| (0..n).map(|j| self.u[i * n + j] * (v(self.ports[j].0) - v(self.ports[j].1)) + self.w[i * n + j] * x[self.currents[j]]).sum()).collect();
        // a new analysis starts a new history, at rest
        if self.run.as_ref().is_none_or(|r| r.times.last().is_none_or(|t| time <= *t)) {
            self.run = Some(Run::rest(self.law.model(), time, a));
            return;
        }
        let run = self.run.as_mut().unwrap();
        run.prepare(time, n);
        for (p, f) in run.model.parts.iter().zip(&mut run.filters) {
            for (x, (k, g)) in f.x.iter_mut().zip(f.known.iter().zip(&f.gain)) {
                *x = k + g * a[p.from];
            }
        }
        run.largest = a.iter().fold(run.largest, |m, a| m.max(a.abs()));
        run.times.push(time);
        run.waves.extend(a);
        let m = run.times.len();
        if run.longest > 0.0 {
            for j in 0..n {
                let p = last_four(m, |k| (run.times[k], run.waves[k * n + j]));
                if corner(p, || least * run.largest) {
                    let bend = ((p[3].1 - p[2].1) / (p[3].0 - p[2].0) - (p[2].1 - p[1].1) / (p[2].0 - p[1].0)).abs();
                    if n <= 2 || bend * coarse > run.largest {
                        run.fronts.iter().filter(|(from, _)| *from == j).for_each(|(_, delay)| ask(p[2].0 + delay));
                    }
                }
            }
        }
        // what no later step can ask for (one point older than the longest delay is kept)
        let old = run.times.partition_point(|t| *t < time - run.longest);
        if old > 256 {
            run.times.drain(0..old - 1);
            run.waves.drain(0..(old - 1) * n);
        }
    }
}

impl Run {
    /// Every wave has had its present value for ever.
    fn rest(model: Arc<Delayed>, time: f64, a: Vec<f64>) -> Run {
        let filters = model.parts.iter().map(|p| {
            let x = p.poles.iter().map(|q| -a[p.from] / C::new(q.re, q.im)).collect();
            Filter { x, ..Filter::default() }
        }).collect();
        let n = model.n;
        let longest = model.parts.iter().map(|p| p.delay).fold(0.0, f64::max);
        // (an echo of less than a hundredth of the wave needs no time point of its own)
        let mut fronts: Vec<(usize, f64)> = model.parts.iter().filter(|p| p.delay > 0.0 && p.front() > 1e-2).map(|p| (p.from, p.delay)).collect();
        fronts.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        fronts.dedup();
        let largest = a.iter().fold(0.0, |m: f64, a| m.max(a.abs()));
        Run { model, longest, fronts, largest, filters, times: vec![time], waves: a, span: (f64::NAN, f64::NAN), s: vec![0.0; n * n], c: vec![0.0; n] }
    }

    /// The wave into port `j` at `t`, up to the last time point.
    fn wave(&self, n: usize, j: usize, t: f64) -> f64 {
        let k = self.times.partition_point(|x| *x <= t);
        let at = |k: usize| self.waves[k * n + j];
        if k == 0 {
            return at(0);
        }
        if k == self.times.len() {
            return at(k - 1);
        }
        at(k - 1) + (at(k) - at(k - 1)) * (t - self.times[k - 1]) / (self.times[k] - self.times[k - 1])
    }

    /// The step from the last accepted time point to `time`.
    fn prepare(&mut self, time: f64, n: usize) {
        let last = self.times[self.times.len() - 1];
        if self.span == (last, time) {
            return;
        }
        self.span = (last, time);
        self.s.fill(0.0);
        self.c.fill(0.0);
        let model = self.model.clone();
        let mut filters = std::mem::take(&mut self.filters);
        for (p, f) in model.parts.iter().zip(&mut filters) {
            let j = p.from;
            f.known.clone_from(&f.x);
            f.gain.clear();
            f.gain.resize(p.poles.len(), ZERO);
            // the wave leaves the delay with the times from `t` to `end`; `end` lies beyond the last time
            // point when the step is longer than the delay
            let (mut t, end) = (last - p.delay, time - p.delay);
            let mut u = self.wave(n, j, t);
            let mut k = self.times.partition_point(|x| *x <= t);
            while k < self.times.len() && self.times[k] < end {
                let next = self.waves[k * n + j];
                f.run(p, self.times[k] - t, time, u, next, 0.0);
                (t, u) = (self.times[k], next);
                k += 1;
            }
            // the part of the last value that is the wave in hand
            let own = if end > last { (end - last) / (time - last) } else { 0.0 };
            let known = if end > last { (1.0 - own) * u } else { self.wave(n, j, end) };
            f.run(p, end - t, time, u, known, own);
            for o in &p.outputs {
                let (mut c, mut s) = (o.d * known, o.d * own);
                for (q, (r, (x, g))) in p.poles.iter().zip(o.residues.iter().zip(f.known.iter().zip(&f.gain))) {
                    let twice = if q.im == 0.0 { 1.0 } else { 2.0 };
                    c += twice * (r * x).re;
                    s += twice * (r * g).re;
                }
                self.c[o.to] += c;
                self.s[o.to * n + j] += s;
            }
        }
        self.filters = filters;
    }
}

impl Filter {
    /// Over an interval in which the wave runs from `u0` to `u1 + own * (the wave in hand)`.
    fn run(&mut self, p: &crate::delayed::Part, interval: f64, now: f64, u0: f64, u1: f64, own: f64) {
        if interval <= 0.0 || p.poles.is_empty() {
            return;
        }
        // (the same interval, up to the rounding of the times)
        let at = self.memo.iter().position(|m| (m.0 - interval).abs() <= 1e-15 * now).unwrap_or_else(|| {
            if self.memo.len() >= 4 {
                self.memo.remove(0);
            }
            self.memo.push((interval, p.poles.iter().map(|q| {
                let [e, p1, p2] = exponentials(C::new(q.re, q.im) * interval);
                [e, (p1 - p2) * interval, p2 * interval]
            }).collect()));
            self.memo.len() - 1
        });
        for ((x, g), [e, first, last]) in self.known.iter_mut().zip(&mut self.gain).zip(&self.memo[at].1) {
            *x = *x * e + first * u0 + last * u1;
            *g = last * own;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delayed::{Output, Part};
    use crate::rational::Pole;

    #[test]
    fn exponentials_on_both_sides_of_the_series() {
        for z in [C::new(-1e-9, 0.0), C::new(-0.7, 0.0), C::new(-30.0, 0.0), C::new(-0.6, 0.79), C::new(-0.61, 0.8), C::new(-40.0, 3.0)] {
            let [e, p1, p2] = exponentials(z);
            assert!((e - z.exp()).norm() < 1e-15);
            // z p1 = e - 1 and z p2 = p1 - 1
            assert!((z * p1 - (e - 1.0)).norm() < 1e-15 && (z * p2 - (p1 - 1.0)).norm() < 1e-15);
        }
        assert!((exponentials(C::new(-1e-9, 0.0))[2] - 0.5).norm() < 1e-9);
    }

    /// Ramps through a delay and one pole are integrated without error, whatever the time steps.
    #[test]
    fn ramps_through_a_filter() {
        let (p, r, d, delay) = (-2e9, 3e9, 0.25, 0.7e-9);
        let part = |delay: f64| Part { from: 0, delay, poles: vec![Pole { re: p, im: 0.0 }], outputs: vec![Output { to: 0, d, residues: vec![C::new(r, 0.0)] }] };
        let model = Arc::new(Delayed { n: 1, parts: vec![part(delay), part(0.0)], max_error: 0.0, rms_error: 0.0 });
        // the wave: 1 until 1 ns, then falling by 2 per nanosecond until 2 ns, then -1
        let u = |t: f64| 1.0 - 2.0 * ((t * 1e9 - 1.0).clamp(0.0, 1.0));
        // the answer: the step response of the filter integrated once
        let ramp = |t: f64| if t > 0.0 { r / p * ((((p * t).exp() - 1.0) / p) - t) } else { 0.0 };
        let filter = |t: f64| d * u(t) - r / p - 2e9 * (ramp(t - 1e-9) - ramp(t - 2e-9));
        let mut run = Run::rest(model, 0.0, vec![u(0.0)]);
        for t in [0.3e-9, 0.9e-9, 1.0e-9, 1.05e-9, 1.8e-9, 2.0e-9, 2.6e-9, 2.65e-9, 5.0e-9, 5.1e-9] {
            // two loads at other times first: a step that is taken again leaves no trace
            run.prepare(t + 1e-9, 1);
            run.prepare(t, 1);
            let b = run.s[0] * u(t) + run.c[0];
            let want = filter(t - delay) + filter(t);
            assert!((b - want).abs() < 1e-12, "{t:e}: {b} {want}");
            for f in &mut run.filters {
                f.x[0] = f.known[0] + f.gain[0] * u(t);
            }
            run.times.push(t);
            run.waves.push(u(t));
        }
    }
}
