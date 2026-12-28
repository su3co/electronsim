//! Heat and charge in a network of conductors: Fourier conduction, Ohm's
//! law and the Seebeck, Peltier and Thomson effects, at rest, in time and
//! for a small modulation of the absorbed power. SI units.
//!
//! A node has a temperature and, where a conductor reaches it, a potential.
//! A link joins two nodes `a` and `b` through one material, with the
//! geometric factor area over length, and carries
//!
//! - heat by conduction, `K (Ta - Tb)` with `K = kappa(Tm) A/L`;
//! - a current, `I = g (Va - Vb + int_Tb^Ta S dT)` with `g = sigma(Tm) A/L`;
//! - heat with that current, `S(T) T I` at each end (Peltier).
//!
//! What the current loses between the two ends,
//! `I (Va - Vb) - I (Sb Tb - Sa Ta)`, is the Joule and the Thomson heat of
//! the link; the two nodes receive it in halves. A node therefore gives the
//! link the heat `K (Ta - Tb) + I (Sa Ta + Sb Tb)/2 - I (Va - Vb)/2`, and the
//! sums over a network close exactly: the electrical power fed into the
//! terminals plus the heat absorbed equals the heat that leaves and the heat
//! stored. Where links of two materials meet, the Peltier heat
//! `(Sp - Sn) T I` appears at the node without a further term, and an open
//! circuit shows `-int S dT` to rounding because the Seebeck integral of a
//! tabulated coefficient is taken exactly.
//!
//! The unknown is the rise of each node above the bath, so that a rise of a
//! microkelvin on 300 K keeps its digits.

use crate::dual::Dual;
use anyhow::{Context, Result, bail, ensure};
use electronsim_core::sparse::{General, Pattern};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// J/K.
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// W/(m² K⁴).
pub const STEFAN: f64 = 5.670_374_419e-8;
const NONE: usize = usize::MAX;

/// A material as tables against temperature (one entry: a constant). Between
/// entries the values are linear, outside they keep the end value.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Table {
    /// K, increasing.
    pub temperature: Vec<f64>,
    /// Thermal conductivity, W/(m K).
    pub conductivity: Vec<f64>,
    /// Heat capacity per volume, J/(m³ K).
    pub capacity: Vec<f64>,
    /// Electrical conductivity, S/m. Empty: an insulator.
    #[serde(default)]
    pub electrical: Vec<f64>,
    /// Seebeck coefficient, V/K. Empty: zero.
    #[serde(default)]
    pub seebeck: Vec<f64>,
}

impl Table {
    fn check(&self, k: usize) -> Result<()> {
        let n = self.temperature.len();
        ensure!(n > 0 && self.temperature.windows(2).all(|w| w[0] < w[1]) && self.temperature.iter().all(|t| t.is_finite() && *t > 0.), "material {k}: temperatures must be positive and increasing");
        for (name, v, optional) in [("conductivity", &self.conductivity, false), ("capacity", &self.capacity, false), ("electrical", &self.electrical, true), ("seebeck", &self.seebeck, true)] {
            ensure!(v.len() == n || optional && v.is_empty(), "material {k}: {name} needs one value per temperature");
            ensure!(v.iter().all(|x| x.is_finite() && (name == "seebeck" || *x >= 0.)), "material {k}: {name} must be finite and not negative");
        }
        ensure!(self.seebeck.is_empty() || !self.electrical.is_empty(), "material {k}: a Seebeck coefficient needs an electrical conductivity");
        Ok(())
    }

    /// The interval of the table that holds `t`: 0 below the first entry,
    /// the number of entries above the last.
    fn interval(&self, t: f64) -> usize {
        self.temperature.partition_point(|&x| x <= t)
    }

    fn at<const N: usize>(&self, values: &[f64], t: Dual<N>) -> Dual<N> {
        let k = self.interval(t.v);
        if values.len() == 1 || k == 0 { return Dual::c(values[0]); }
        if k == values.len() { return Dual::c(values[k-1]); }
        let (x0, x1) = (self.temperature[k-1], self.temperature[k]);
        (t - x0) * ((values[k] - values[k-1]) / (x1 - x0)) + values[k-1]
    }

    /// The integral of the Seebeck coefficient from the first entry to `t`.
    fn seebeck_integral<const N: usize>(&self, t: Dual<N>) -> Dual<N> {
        let (x, s) = (&self.temperature, &self.seebeck);
        if s.len() == 1 { return t * s[0]; }
        let k = self.interval(t.v);
        if k == 0 { return (t - x[0]) * s[0]; }
        let mut sum = 0.;
        for i in 1..k.min(s.len()) { sum += 0.5 * (s[i] + s[i-1]) * (x[i] - x[i-1]); }
        if k == s.len() { return (t - x[k-1]) * s[k-1] + sum; }
        let local = t - x[k-1];
        local * s[k-1] + local * local * (0.5 * (s[k] - s[k-1]) / (x[k] - x[k-1])) + sum
    }

    /// `int_tb^ta S dT`, with `difference = ta - tb` given by the caller so
    /// that a small difference of two large temperatures keeps its digits.
    fn emf<const N: usize>(&self, ta: Dual<N>, tb: Dual<N>, difference: Dual<N>) -> Dual<N> {
        if self.seebeck.is_empty() { return Dual::c(0.); }
        if self.seebeck.len() == 1 || self.interval(ta.v) == self.interval(tb.v) {
            // exact for a coefficient that is linear between the two
            return difference * (self.at(&self.seebeck, ta) + self.at(&self.seebeck, tb)) * 0.5;
        }
        self.seebeck_integral(ta) - self.seebeck_integral(tb)
    }
}

/// How a terminal is driven: exactly one of the three, an open circuit
/// (`current` 0) when none is given.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Terminal {
    pub name: String,
    /// The nodes joined by the terminal: one potential.
    pub nodes: Vec<usize>,
    /// Held at this potential (V).
    #[serde(default)]
    pub voltage: Option<f64>,
    /// This current is fed in (A).
    #[serde(default)]
    pub current: Option<f64>,
    /// A resistor of this value to zero potential (ohm).
    #[serde(default)]
    pub load: Option<f64>,
}

/// Absorbed power against time: the `power` of the network times `scale`,
/// linear between the times. The run starts from the steady state at the
/// first scale (or from `initial`) and reports at every time.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transient {
    pub times: Vec<f64>,
    pub scale: Vec<f64>,
    /// Equal steps taken between two reported times.
    #[serde(default = "one")]
    pub substeps: usize,
}

fn one() -> usize { 1 }
fn tolerance() -> f64 { 1e-10 }
fn iterations() -> usize { 60 }

#[derive(Clone, Debug)]
pub struct Network {
    /// The temperature of the surroundings (K): exchange and radiation go there.
    pub bath: f64,
    pub materials: Vec<Table>,
    pub nodes: usize,
    /// `(node, material, volume in m³)`: the heat capacity lumped at a node.
    pub capacity: Vec<(usize, usize, f64)>,
    /// `(a, b, material, area / length in m)`.
    pub links: Vec<(usize, usize, usize, f64)>,
    /// `(node, W/K)`: a conductance to the bath (gas, a support, a thermal resistance).
    pub exchange: Vec<(usize, f64)>,
    /// `(node, emissivity times area in m²)`: `eps A sigma (T⁴ - Tbath⁴)` leaves.
    pub radiation: Vec<(usize, f64)>,
    /// `(node, K)`: a held temperature.
    pub fixed: Vec<(usize, f64)>,
    /// `(node, W)`: absorbed power, multiplied by the scale of a transient.
    pub power: Vec<(usize, f64)>,
    pub terminals: Vec<Terminal>,
    /// The temperature of every node at the start of a transient (K).
    pub initial: Option<Vec<f64>>,
    pub transient: Option<Transient>,
    /// Hz: the response to a small modulation of the scale about the steady state.
    pub frequencies: Vec<f64>,
    /// Nodes whose temperature is reported in time and against frequency.
    pub probes: Vec<usize>,
    pub tolerance: f64,
    pub max_iterations: usize,
}

/// Where the heat goes (W). `absorbed + electrical = fixed + exchange + radiation + stored`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Balance {
    pub absorbed: f64,
    /// The electrical power fed into the terminals.
    pub electrical: f64,
    /// Into the nodes of held temperature.
    pub fixed: f64,
    pub exchange: f64,
    pub radiation: f64,
    pub stored: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TerminalState {
    pub voltage: f64,
    /// Fed into the network from outside (A).
    pub current: f64,
    /// Seen from the terminal with the other sources at rest (ohm), and the
    /// thermal noise of the conductors there (V²/Hz), each at its own
    /// temperature. Not given for a terminal of held potential.
    pub resistance: Option<f64>,
    pub noise: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct State {
    /// K per node; `null` for a node that nothing reaches.
    pub temperature: Vec<Option<f64>>,
    /// The rise above the bath, K.
    pub rise: Vec<Option<f64>>,
    /// V per node; `null` away from conductors.
    pub potential: Vec<Option<f64>>,
    pub terminals: BTreeMap<String, TerminalState>,
    pub balance: Balance,
    /// The heat that each held node takes up (W), in the order of `fixed`.
    pub fixed_heat: Vec<f64>,
    pub iterations: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct History {
    pub times: Vec<f64>,
    /// Per terminal, the voltage at every time.
    pub voltage: BTreeMap<String, Vec<f64>>,
    pub current: BTreeMap<String, Vec<f64>>,
    /// Per probe, the rise at every time (K).
    pub probes: Vec<Vec<f64>>,
    pub balance: Vec<Balance>,
    pub last: State,
}

/// The complex response per unit of scale: `[real, imaginary]`.
#[derive(Clone, Debug, Serialize)]
pub struct Response {
    pub frequencies: Vec<f64>,
    pub voltage: BTreeMap<String, Vec<[f64; 2]>>,
    pub probes: Vec<Vec<[f64; 2]>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Solution {
    pub steady: State,
    pub transient: Option<History>,
    pub harmonic: Option<Response>,
}

#[derive(Clone, Copy, PartialEq)]
enum Drive { Voltage(f64), Current(f64), Load(f64), Gauge }

struct Evaluation {
    residual: Vec<f64>,
    /// The current that leaves each electrical unknown through the links.
    leaving: Vec<f64>,
    /// The heat that arrives at each node of held temperature.
    arriving: Vec<f64>,
    balance: Balance,
}

struct Problem<'a> {
    net: &'a Network,
    /// The thermal unknown of a node; `NONE` when held or absent.
    thermal: Vec<usize>,
    /// The electrical unknown of a node, counted after the thermal ones.
    electrical: Vec<usize>,
    present: Vec<bool>,
    held: Vec<f64>,
    nt: usize,
    n: usize,
    drive: Vec<Drive>,
    terminal: Vec<usize>,
    pattern: Pattern,
    plan: Vec<u32>,
    values: Vec<f64>,
    cursor: usize,
    recorded: bool,
    lu: Option<General<f64>>,
}

/// The derivative of the rise in time as `a[0] now + rest`.
struct Step<'s> {
    a0: f64,
    rest: &'s [f64],
}

impl<'a> Problem<'a> {
    fn new(net: &'a Network) -> Result<Self> {
        let nn = net.nodes;
        ensure!(net.bath.is_finite() && net.bath > 0., "the bath temperature must be positive");
        ensure!(!net.materials.is_empty(), "a network needs a material");
        for (k, m) in net.materials.iter().enumerate() { m.check(k)?; }
        let mut present = vec![false; nn];
        for &(a, b, m, f) in &net.links {
            ensure!(a < nn && b < nn && a != b, "a link joins nodes {a} and {b} of {nn}");
            ensure!(m < net.materials.len(), "a link names material {m} of {}", net.materials.len());
            ensure!(f.is_finite() && f > 0., "the factor of a link must be positive");
            present[a] = true;
            present[b] = true;
        }
        for &(i, m, v) in &net.capacity {
            ensure!(i < nn && m < net.materials.len() && v.is_finite() && v >= 0., "capacity entry ({i}, {m}, {v})");
            present[i] = true;
        }
        for (name, list) in [("exchange", &net.exchange), ("radiation", &net.radiation)] {
            for &(i, v) in list.iter() { ensure!(i < nn && present[i] && v.is_finite() && v >= 0., "{name} at node {i}: {v}"); }
        }
        for &(i, v) in &net.power { ensure!(i < nn && present[i] && v.is_finite(), "power at node {i}: {v}"); }
        let mut held = vec![f64::NAN; nn];
        for &(i, t) in &net.fixed {
            ensure!(i < nn && present[i] && t.is_finite() && t > 0., "held temperature at node {i}: {t}");
            held[i] = t - net.bath;
        }
        let mut thermal = vec![NONE; nn];
        let mut nt = 0;
        for i in 0..nn {
            if present[i] && held[i].is_nan() { thermal[i] = nt; nt += 1; }
        }
        // electrical unknowns: one per terminal, then one per other node that a conductor reaches
        let mut electrical = vec![NONE; nn];
        let mut n = nt;
        let mut drive = vec![];
        let mut terminal = vec![];
        for t in &net.terminals {
            let given = [t.voltage.is_some(), t.current.is_some(), t.load.is_some()].iter().filter(|x| **x).count();
            ensure!(given <= 1, "terminal {}: give one of voltage, current and load", t.name);
            ensure!(!t.nodes.is_empty(), "terminal {} has no node", t.name);
            let d = if let Some(v) = t.voltage { Drive::Voltage(v) } else if let Some(r) = t.load {
                ensure!(r.is_finite() && r > 0., "terminal {}: the load must be positive", t.name);
                Drive::Load(r)
            } else { Drive::Current(t.current.unwrap_or(0.)) };
            for &i in &t.nodes {
                ensure!(i < nn && electrical[i] == NONE, "terminal {}: node {i} is outside the network or in two terminals", t.name);
                electrical[i] = n;
            }
            terminal.push(n);
            drive.push(d);
            n += 1;
        }
        let conducts: Vec<bool> = net.materials.iter().map(|m| !m.electrical.is_empty()).collect();
        for &(a, b, m, _) in &net.links {
            if !conducts[m] { continue; }
            for i in [a, b] {
                if electrical[i] == NONE { electrical[i] = n; drive.push(Drive::Current(0.)); n += 1; }
            }
        }
        for (t, &k) in net.terminals.iter().zip(&terminal) {
            ensure!(net.links.iter().any(|&(a, b, m, _)| conducts[m] && (electrical[a] == k || electrical[b] == k)), "terminal {} touches no conductor", t.name);
        }
        // a conductor without a held potential or a load has a free level: fix it at one unknown
        let ne = n - nt;
        let mut root: Vec<usize> = (0..ne).collect();
        fn find(root: &mut [usize], mut i: usize) -> usize {
            while root[i] != i { root[i] = root[root[i]]; i = root[i]; }
            i
        }
        for &(a, b, m, _) in &net.links {
            if !conducts[m] { continue; }
            let (ra, rb) = (find(&mut root, electrical[a] - nt), find(&mut root, electrical[b] - nt));
            root[ra] = rb;
        }
        let mut referenced = vec![false; ne];
        let mut fed = vec![0.; ne];
        for (k, d) in drive.iter().enumerate() {
            let r = find(&mut root, k);
            match *d {
                Drive::Voltage(_) | Drive::Load(_) => referenced[r] = true,
                Drive::Current(i) => fed[r] += i,
                Drive::Gauge => {}
            }
        }
        for k in 0..ne {
            let r = find(&mut root, k);
            if r == k && !referenced[r] {
                ensure!(fed[r] == 0., "the currents fed into a conductor without a held potential or a load must add up to zero");
                // the first unknown of the island that carries no terminal, else its root
                let pin = (0..ne).find(|&j| find(&mut root, j) == r && !terminal.contains(&(j + nt))).unwrap_or(r);
                ensure!(matches!(drive[pin], Drive::Current(i) if i == 0.), "a conductor is driven by currents only and has no free node to hold its level");
                drive[pin] = Drive::Gauge;
            }
        }
        for h in held.iter_mut() { if h.is_nan() { *h = 0.; } }
        Ok(Problem { net, thermal, electrical, present, held, nt, n, drive, terminal, pattern: Pattern::new(n), plan: vec![], values: vec![], cursor: 0, recorded: false, lu: None })
    }

    fn add(&mut self, r: usize, c: usize, v: f64) {
        if self.recorded {
            self.values[self.plan[self.cursor] as usize] += v;
        } else {
            let s = self.pattern.slot(r, c);
            self.plan.push(s as u32);
            if s == self.values.len() { self.values.push(0.); }
            self.values[s] += v;
        }
        self.cursor += 1;
    }

    fn rise(&self, x: &[f64], node: usize) -> f64 {
        if self.thermal[node] == NONE { self.held[node] } else { x[self.thermal[node]] }
    }

    fn fixed_drive(&self, unknown: usize) -> bool {
        matches!(self.drive[unknown - self.nt], Drive::Voltage(_) | Drive::Gauge)
    }

    /// The equations and their matrix at `x`: for every thermal unknown the
    /// heat that leaves minus what arrives (W), for every electrical unknown
    /// the current that leaves minus what is fed in (A).
    fn assemble(&mut self, x: &[f64], scale: f64, step: Option<&Step>) -> Evaluation {
        let net = self.net;
        let (nt, bath) = (self.nt, net.bath);
        self.cursor = 0;
        self.values.iter_mut().for_each(|v| *v = 0.);
        let mut residual = vec![0.; self.n];
        let mut leaving = vec![0.; self.n - nt];
        let mut arriving = vec![0.; net.nodes];
        let mut balance = Balance::default();
        for &(a, b, m, factor) in &net.links {
            let material = &net.materials[m];
            let (ia, ib) = (self.thermal[a], self.thermal[b]);
            let (ea, eb) = (self.electrical[a], self.electrical[b]);
            let conducts = !material.electrical.is_empty();
            let ra = Dual::<4>::var(self.rise(x, a), 0);
            let rb = Dual::<4>::var(self.rise(x, b), 1);
            let (ta, tb) = (ra + bath, rb + bath);
            let mid = (ta + tb) * 0.5;
            let difference = ra - rb;
            let mut heat_a = material.at(&material.conductivity, mid) * factor * difference;
            let mut heat_b = -heat_a;
            if conducts {
                let va = Dual::<4>::var(x[ea], 2);
                let vb = Dual::<4>::var(x[eb], 3);
                let drop = va - vb;
                let current = material.at(&material.electrical, mid) * factor * (drop + material.emf(ta, tb, difference));
                let carried = if material.seebeck.is_empty() { Dual::c(0.) } else {
                    current * (material.at(&material.seebeck, ta) * ta + material.at(&material.seebeck, tb) * tb) * 0.5
                };
                let lost = current * drop * 0.5;
                heat_a = heat_a + carried - lost;
                heat_b = heat_b - carried - lost;
                for (e, sign) in [(ea, 1.), (eb, -1.)] {
                    leaving[e - nt] += sign * current.v;
                    if self.fixed_drive(e) { continue; }
                    residual[e] += sign * current.v;
                    for (c, k) in [(ia, 0), (ib, 1), (ea, 2), (eb, 3)] {
                        if c != NONE { self.add(e, c, sign * current.d[k]); }
                    }
                }
            }
            for (i, node, heat) in [(ia, a, heat_a), (ib, b, heat_b)] {
                if i == NONE { arriving[node] -= heat.v; continue; }
                residual[i] += heat.v;
                for (c, k) in [(ia, 0), (ib, 1), (ea, 2), (eb, 3)] {
                    if c != NONE && (k < 2 || conducts) { self.add(i, c, heat.d[k]); }
                }
            }
        }
        for &(node, g) in &net.exchange {
            let (i, rise) = (self.thermal[node], self.rise(x, node));
            balance.exchange += g * rise;
            if i == NONE { arriving[node] -= g * rise; } else { residual[i] += g * rise; self.add(i, i, g); }
        }
        for &(node, area) in &net.radiation {
            let (i, r) = (self.thermal[node], self.rise(x, node));
            // T⁴ - Tbath⁴ in the rise, without the difference of two large numbers
            let out = area * STEFAN * r * (4. * bath.powi(3) + r * (6. * bath * bath + r * (4. * bath + r)));
            balance.radiation += out;
            if i == NONE { arriving[node] -= out; } else { residual[i] += out; self.add(i, i, area * STEFAN * 4. * (bath + r).powi(3)); }
        }
        for &(node, watts) in &net.power {
            let i = self.thermal[node];
            balance.absorbed += scale * watts;
            if i == NONE { arriving[node] += scale * watts; } else { residual[i] -= scale * watts; }
        }
        // the storage is entered at rest too (as nothing), so that every pass fills the same entries
        for &(node, m, volume) in &net.capacity {
            let i = self.thermal[node];
            if i == NONE { continue; }
            let Some(step) = step else { self.add(i, i, 0.); continue; };
            let material = &net.materials[m];
            let rate = step.a0 * x[i] + step.rest[i];
            let c = material.at(&material.capacity, Dual::<1>::var(x[i] + bath, 0)) * volume;
            residual[i] += c.v * rate;
            balance.stored += c.v * rate;
            self.add(i, i, c.v * step.a0 + c.d[0] * rate);
        }
        for k in nt..self.n {
            match self.drive[k - nt] {
                Drive::Voltage(v) => { residual[k] = x[k] - v; self.add(k, k, 1.); balance.electrical += x[k] * leaving[k - nt]; }
                Drive::Gauge => { residual[k] = x[k]; self.add(k, k, 1.); }
                Drive::Current(i) => { residual[k] -= i; balance.electrical += x[k] * i; }
                Drive::Load(r) => { residual[k] += x[k] / r; self.add(k, k, 1. / r); balance.electrical -= x[k] * x[k] / r; }
            }
        }
        balance.fixed = net.fixed.iter().map(|&(i, _)| arriving[i]).sum();
        self.recorded = true;
        Evaluation { residual, leaving, arriving, balance }
    }

    fn factor(&mut self) -> Result<()> {
        if self.lu.is_none() { self.lu = Some(General::new(&self.pattern, false)?); }
        if self.lu.as_mut().unwrap().factor(&self.values).is_err() {
            bail!("the heat and current equations are singular: a node without a path to a held temperature, the bath or a capacity, or a conductor without a terminal");
        }
        Ok(())
    }

    /// Newton's method from `x`. With `keep` the last factorisation is used
    /// as long as it converges (a step of a linear problem).
    fn solve(&mut self, x: &mut [f64], scale: f64, step: Option<&Step>, keep: bool) -> Result<(Evaluation, usize)> {
        let nt = self.nt;
        let mut fresh = !keep || self.lu.is_none();
        let mut last = f64::INFINITY;
        for iteration in 1..=self.net.max_iterations {
            let e = self.assemble(x, scale, step);
            if fresh { self.factor()?; }
            let mut dx: Vec<f64> = e.residual.iter().map(|r| -r).collect();
            self.lu.as_ref().unwrap().solve(&mut dx, false);
            ensure!(dx.iter().all(|v| v.is_finite()), "the heat and current equations gave no number");
            for (a, b) in x.iter_mut().zip(&dx) { *a += b; }
            let size = |v: &[f64]| v.iter().fold(0., |m: f64, a| m.max(a.abs()));
            let (dt, dv) = (size(&dx[..nt]), size(&dx[nt..]));
            let tol = self.net.tolerance;
            if dt <= tol * size(&x[..nt]) + 1e-15 * self.net.bath && dv <= tol * size(&x[nt..]) + 1e-18 {
                // the equations at the accepted point, for the flows that are reported
                let e = self.assemble(x, scale, step);
                return Ok((e, iteration));
            }
            // an old factorisation that stops helping is renewed
            let change = dt / self.net.bath + dv;
            if !fresh && (iteration >= 3 && change > 0.1 * last) { fresh = true; }
            last = change;
        }
        bail!("heat and current did not settle in {} iterations", self.net.max_iterations)
    }

    /// The resistance and the thermal noise at every terminal that is not
    /// held at a potential, from the conductances at the state `x`.
    fn small_signal(&self, x: &[f64]) -> Result<Vec<Option<(f64, f64)>>> {
        let (net, nt) = (self.net, self.nt);
        let ne = self.n - nt;
        if ne == 0 { return Ok(vec![]); }
        let mut pattern = Pattern::new(ne);
        let mut values: Vec<f64> = vec![];
        let mut add = |pattern: &mut Pattern, r: usize, c: usize, v: f64| {
            let s = pattern.slot(r, c);
            if s == values.len() { values.push(0.); }
            values[s] += v;
        };
        let mut conductors = vec![];
        for &(a, b, m, factor) in &net.links {
            let material = &net.materials[m];
            if material.electrical.is_empty() { continue; }
            let t = net.bath + 0.5 * (self.rise(x, a) + self.rise(x, b));
            let g = material.at(&material.electrical, Dual::<1>::c(t)).v * factor;
            let (ea, eb) = (self.electrical[a] - nt, self.electrical[b] - nt);
            conductors.push((ea, eb, g, t));
            for (r, c, sign) in [(ea, ea, 1.), (ea, eb, -1.), (eb, eb, 1.), (eb, ea, -1.)] {
                if !self.fixed_drive(r + nt) { add(&mut pattern, r, c, sign * g); }
            }
        }
        for k in 0..ne {
            match self.drive[k] {
                Drive::Voltage(_) | Drive::Gauge => add(&mut pattern, k, k, 1.),
                Drive::Load(r) => add(&mut pattern, k, k, 1. / r),
                Drive::Current(_) => {}
            }
        }
        let mut lu = General::<f64>::new(&pattern, false)?;
        ensure!(lu.factor(&values).is_ok(), "the conductors of the network are not joined to a terminal");
        let mut out = vec![];
        for &unknown in &self.terminal {
            let k = unknown - nt;
            if matches!(self.drive[k], Drive::Voltage(_)) { out.push(None); continue; }
            let mut u = vec![0.; ne];
            u[k] = 1.;
            lu.solve(&mut u, false);
            // by reciprocity the drop that a unit current at the terminal makes across a
            // conductor is the transfer of that conductor's noise current to the terminal
            let noise = conductors.iter().map(|&(a, b, g, t)| 4. * BOLTZMANN * t * g * (u[a] - u[b]).powi(2)).sum();
            out.push(Some((u[k], noise)));
        }
        Ok(out)
    }

    fn state(&self, x: &[f64], e: &Evaluation, iterations: usize) -> Result<State> {
        let (net, nt) = (self.net, self.nt);
        let small = self.small_signal(x)?;
        let mut terminals = BTreeMap::new();
        for (j, t) in net.terminals.iter().enumerate() {
            let k = self.terminal[j];
            let current = match self.drive[k - nt] {
                Drive::Voltage(_) => e.leaving[k - nt],
                Drive::Current(i) => i,
                Drive::Load(r) => -x[k] / r,
                Drive::Gauge => 0.,
            };
            let (resistance, noise) = small[j].map_or((None, None), |(r, s)| (Some(r), Some(s)));
            terminals.insert(t.name.clone(), TerminalState { voltage: x[k], current, resistance, noise });
        }
        let rise: Vec<Option<f64>> = (0..net.nodes).map(|i| self.present[i].then(|| self.rise(x, i))).collect();
        Ok(State {
            temperature: rise.iter().map(|r| r.map(|r| r + net.bath)).collect(),
            potential: self.electrical.iter().map(|&k| (k != NONE).then(|| x[k])).collect(),
            rise, terminals, balance: e.balance.clone(),
            fixed_heat: net.fixed.iter().map(|&(i, _)| e.arriving[i]).collect(),
            iterations,
        })
    }

    /// The heat capacity at every thermal unknown (J/K) at the state `x`.
    fn capacities(&self, x: &[f64]) -> Vec<f64> {
        let mut c = vec![0.; self.nt];
        for &(node, m, volume) in &self.net.capacity {
            let i = self.thermal[node];
            if i == NONE { continue; }
            let material = &self.net.materials[m];
            c[i] += material.at(&material.capacity, Dual::<1>::c(x[i] + self.net.bath)).v * volume;
        }
        c
    }

    fn harmonic(&mut self, x: &[f64], scale: f64) -> Result<Response> {
        let (net, nt, n) = (self.net, self.nt, self.n);
        self.assemble(x, scale, None);
        let capacity = self.capacities(x);
        let diagonal: Vec<usize> = (0..nt).map(|i| self.pattern.find(i, i).context("a node without a path for its heat")).collect::<Result<_>>()?;
        let mut lu = General::<Complex64>::new(&self.pattern, false)?;
        let mut drive = vec![Complex64::new(0., 0.); n];
        for &(node, watts) in &net.power {
            if self.thermal[node] != NONE { drive[self.thermal[node]] += watts; }
        }
        let mut voltage: BTreeMap<String, Vec<[f64; 2]>> = net.terminals.iter().map(|t| (t.name.clone(), vec![])).collect();
        let mut probes = vec![vec![]; net.probes.len()];
        for &f in &net.frequencies {
            ensure!(f.is_finite() && f >= 0., "a modulation frequency must not be negative");
            let mut values: Vec<Complex64> = self.values.iter().map(|&v| Complex64::new(v, 0.)).collect();
            for (i, &slot) in diagonal.iter().enumerate() { values[slot] += Complex64::new(0., 2. * std::f64::consts::PI * f * capacity[i]); }
            ensure!(lu.factor(&values).is_ok(), "the modulated heat equations are singular at {f} Hz");
            let mut y = drive.clone();
            lu.solve(&mut y, false);
            for (j, t) in net.terminals.iter().enumerate() {
                let v = y[self.terminal[j]];
                voltage.get_mut(&t.name).unwrap().push([v.re, v.im]);
            }
            for (p, &node) in probes.iter_mut().zip(&net.probes) {
                let v = if self.thermal[node] == NONE { Complex64::new(0., 0.) } else { y[self.thermal[node]] };
                p.push([v.re, v.im]);
            }
        }
        Ok(Response { frequencies: net.frequencies.clone(), voltage, probes })
    }
}

/// Solve a network: the steady state, then the transient and the response
/// to a modulation where asked for.
pub fn run(net: &Network) -> Result<Solution> {
    let mut problem = Problem::new(net)?;
    for &p in &net.probes { ensure!(p < net.nodes && problem.present[p], "probe {p} is not a node of the network"); }
    let (nt, n) = (problem.nt, problem.n);
    let scale = match &net.transient {
        Some(t) => {
            ensure!(t.times.len() == t.scale.len() && t.times.len() >= 2 && t.times.windows(2).all(|w| w[0] < w[1]) && t.substeps >= 1, "a transient needs increasing times, a scale for each and at least one substep");
            t.scale[0]
        }
        None => 1.,
    };
    let mut x = vec![0.; n];
    let (e, iterations) = problem.solve(&mut x, scale, None, false).context("the steady state")?;
    let steady = problem.state(&x, &e, iterations)?;
    let harmonic = if net.frequencies.is_empty() { None } else { Some(problem.harmonic(&x, scale)?) };
    let transient = match &net.transient {
        None => None,
        Some(t) => {
            if let Some(initial) = &net.initial {
                ensure!(initial.len() == net.nodes, "initial needs a temperature for every node");
                for i in 0..net.nodes {
                    if problem.thermal[i] != NONE {
                        ensure!(initial[i].is_finite() && initial[i] > 0., "the initial temperature of node {i}");
                        x[problem.thermal[i]] = initial[i] - net.bath;
                    }
                }
            }
            let mut history = History { times: t.times.clone(), voltage: net.terminals.iter().map(|t| (t.name.clone(), vec![])).collect(),
                current: net.terminals.iter().map(|t| (t.name.clone(), vec![])).collect(), probes: vec![vec![]; net.probes.len()], balance: vec![], last: steady.clone() };
            let record = |history: &mut History, state: &State| {
                for (name, s) in &state.terminals {
                    history.voltage.get_mut(name).unwrap().push(s.voltage);
                    history.current.get_mut(name).unwrap().push(s.current);
                }
                for (p, &node) in history.probes.iter_mut().zip(&net.probes) { p.push(state.rise[node].unwrap()); }
                history.balance.push(state.balance.clone());
            };
            // given temperatures come with potentials and flows of their own: those of a step so short that no heat moves
            let first = if net.initial.is_some() {
                let a0 = 1e7 * t.substeps as f64 / (t.times[1] - t.times[0]);
                let rest: Vec<f64> = x[..nt].iter().map(|r| -r * a0).collect();
                let mut start = x.clone();
                let (e, iterations) = problem.solve(&mut start, scale, Some(&Step { a0, rest: &rest }), false).context("the potentials at the initial temperatures")?;
                problem.state(&start, &e, iterations)?
            } else { steady.clone() };
            record(&mut history, &first);
            let mut previous: Option<(Vec<f64>, f64)> = None;
            let mut rest = vec![0.; nt];
            let mut last_a0 = 0.;
            let mut last = None;
            for w in 0..t.times.len() - 1 {
                let h = (t.times[w+1] - t.times[w]) / t.substeps as f64;
                for s in 1..=t.substeps {
                    let fraction = s as f64 / t.substeps as f64;
                    let scale = t.scale[w] + fraction * (t.scale[w+1] - t.scale[w]);
                    // second order backward differences on unequal steps, the first step backward Euler
                    let a0 = match &previous {
                        None => { for i in 0..nt { rest[i] = -x[i] / h; } 1. / h }
                        Some((before, h0)) => {
                            let ratio = h / h0;
                            let (a1, a2) = (-(1. + ratio) / h, ratio * ratio / ((1. + ratio) * h));
                            for i in 0..nt { rest[i] = a1 * x[i] + a2 * before[i]; }
                            (1. + 2. * ratio) / ((1. + ratio) * h)
                        }
                    };
                    let now = x[..nt].to_vec();
                    let keep = (a0 - last_a0).abs() <= 1e-12 * a0;
                    let (e, iterations) = problem.solve(&mut x, scale, Some(&Step { a0, rest: &rest }), keep).with_context(|| format!("the step to {} s", t.times[w] + fraction * (t.times[w+1] - t.times[w])))?;
                    last_a0 = a0;
                    previous = Some((now, h));
                    last = Some((e, iterations));
                }
                let (e, iterations) = last.as_ref().unwrap();
                let state = problem.state(&x, e, *iterations)?;
                record(&mut history, &state);
                history.last = state;
            }
            Some(history)
        }
    };
    Ok(Solution { steady, transient, harmonic })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Links { a: Vec<usize>, b: Vec<usize>, material: Vec<usize>, factor: Vec<f64> }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Volumes { node: Vec<usize>, material: Vec<usize>, volume: Vec<f64> }

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Values { node: Vec<usize>, value: Vec<f64> }

impl Values {
    fn pairs(self, name: &str) -> Result<Vec<(usize, f64)>> {
        ensure!(self.node.len() == self.value.len(), "{name}: one value per node");
        Ok(self.node.into_iter().zip(self.value).collect())
    }
}

/// A [`Network`] as JSON: the long lists by columns.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    bath: f64,
    materials: Vec<Table>,
    nodes: usize,
    links: Links,
    #[serde(default)]
    capacity: Option<Volumes>,
    #[serde(default)]
    exchange: Values,
    #[serde(default)]
    radiation: Values,
    #[serde(default)]
    fixed: Values,
    #[serde(default)]
    power: Values,
    #[serde(default)]
    terminals: Vec<Terminal>,
    #[serde(default)]
    initial: Option<Vec<f64>>,
    #[serde(default)]
    transient: Option<Transient>,
    #[serde(default)]
    frequencies: Vec<f64>,
    #[serde(default)]
    probes: Vec<usize>,
    #[serde(default = "tolerance")]
    tolerance: f64,
    #[serde(default = "iterations")]
    max_iterations: usize,
}

/// [`run`] from JSON to JSON. The links are the columns `a`, `b`,
/// `material` and `factor`, the capacity `node`, `material` and `volume`,
/// and exchange, radiation, fixed and power each `node` and `value`.
pub fn run_json(network: &str) -> Result<String> {
    let s: Spec = serde_json::from_str(network).context("the network")?;
    let l = s.links;
    ensure!(l.a.len() == l.b.len() && l.a.len() == l.material.len() && l.a.len() == l.factor.len(), "links: the four columns differ in length");
    let links = (0..l.a.len()).map(|k| (l.a[k], l.b[k], l.material[k], l.factor[k])).collect();
    let capacity = match s.capacity {
        None => vec![],
        Some(c) => {
            ensure!(c.node.len() == c.material.len() && c.node.len() == c.volume.len(), "capacity: the three columns differ in length");
            (0..c.node.len()).map(|k| (c.node[k], c.material[k], c.volume[k])).collect()
        }
    };
    let net = Network { bath: s.bath, materials: s.materials, nodes: s.nodes, capacity, links, exchange: s.exchange.pairs("exchange")?, radiation: s.radiation.pairs("radiation")?,
        fixed: s.fixed.pairs("fixed")?, power: s.power.pairs("power")?, terminals: s.terminals, initial: s.initial, transient: s.transient, frequencies: s.frequencies,
        probes: s.probes, tolerance: s.tolerance, max_iterations: s.max_iterations };
    Ok(serde_json::to_string(&run(&net)?)?)
}

/// Doped crystalline silicon as a thermoelectric material: what the device
/// solver's own carrier statistics and bulk mobility give, against
/// temperature. Densities in cm⁻³ as in the device solver; the results in SI.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Doped {
    #[serde(default)]
    pub donors: f64,
    #[serde(default)]
    pub acceptors: f64,
    /// K.
    pub temperature: Vec<f64>,
    /// The exponent `r` of the relaxation time against carrier energy,
    /// `tau ~ E^r`: -1/2 for acoustic phonons (the default), 3/2 for ionised
    /// impurities.
    #[serde(default = "acoustic")]
    pub scattering: f64,
    #[serde(default)]
    pub physics: crate::material::Physics,
}

fn acoustic() -> f64 { -0.5 }

#[derive(Clone, Debug, Serialize)]
pub struct Transport {
    pub temperature: Vec<f64>,
    /// cm⁻³.
    pub electrons: Vec<f64>,
    pub holes: Vec<f64>,
    /// The Fermi level above the conduction band edge and below the valence
    /// band edge, in `kT`.
    pub eta: Vec<[f64; 2]>,
    /// cm²/(V s), electrons then holes.
    pub mobility: Vec<[f64; 2]>,
    /// S/m.
    pub electrical: Vec<f64>,
    /// The diffusive Seebeck coefficient, V/K: the part that follows from
    /// the carriers' own energy. Phonon drag is not in it.
    pub seebeck: Vec<f64>,
    /// The thermal conductivity of the pure crystal, W/(m K).
    pub conductivity: Vec<f64>,
}

/// `int_0^inf x^j / (1 + exp(x - eta)) dx` for `j > -1/2`.
fn fermi_integral(j: f64, eta: f64) -> f64 {
    static RULE: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    let rule = RULE.get_or_init(|| crate::stats::gauss_legendre(12));
    // in t = sqrt(x) the integrand is smooth at zero; panels narrower than the Fermi edge
    let top = (eta.max(0.) + 50.).sqrt();
    let panels = ((64. + 4. * eta.max(0.)) as usize).min(40_000);
    let h = top / panels as f64;
    let mut sum = 0.;
    for p in 0..panels {
        let mid = (p as f64 + 0.5) * h;
        for (x, w) in rule {
            let t = mid + 0.5 * h * x;
            sum += w * 2. * t.powf(2. * j + 1.) * crate::stats::occupation(t * t - eta).0;
        }
    }
    0.5 * h * sum
}

/// The diffusive thermopower of one parabolic band in units of `k/q`,
/// positive: `(r + 5/2) F_(r+3/2) / ((r + 3/2) F_(r+1/2)) - eta`.
fn thermopower(eta: f64, r: f64) -> f64 {
    (r + 2.5) * fermi_integral(r + 1.5, eta) / ((r + 1.5) * fermi_integral(r + 0.5, eta)) - eta
}

pub fn silicon(d: &Doped) -> Result<Transport> {
    use crate::material::{Carrier, Material, Q};
    ensure!(d.donors >= 0. && d.acceptors >= 0. && d.donors.is_finite() && d.acceptors.is_finite(), "dopant densities must be finite and not negative");
    ensure!(d.scattering > -1.5 && d.scattering.is_finite(), "the scattering exponent must be above -3/2");
    let mut out = Transport { temperature: d.temperature.clone(), electrons: vec![], holes: vec![], eta: vec![], mobility: vec![], electrical: vec![], seebeck: vec![], conductivity: vec![] };
    for &t in &d.temperature {
        ensure!((1.0..=1000.).contains(&t), "silicon at {t} K: the conductivity data cover 1 to 1000 K");
        let m = Material::silicon(t, &d.physics)?;
        let level = [m.level(Carrier::Electron, d.donors), m.level(Carrier::Hole, d.acceptors)];
        let degeneracy = [m.ln_degeneracy(Carrier::Electron), m.ln_degeneracy(Carrier::Hole)];
        let total = [d.donors, d.acceptors];
        // the densities at a Fermi level `psi` (V) above the conduction band edge: free carriers and ionised dopants
        let at = |psi: f64| {
            let eta = [psi / m.vt, (-psi - m.gap) / m.vt];
            let free = [0, 1].map(|c| (m.all[c].eval(eta[c]).0 + m.ln_states[c]).exp());
            let ionised = [0, 1].map(|c| match level[c] {
                None => total[c],
                Some(e) => total[c] / (1. + (eta[c] + e + degeneracy[c]).exp()),
            });
            (eta, free, ionised)
        };
        let (mut lo, mut hi) = (-m.gap - 1.5, 1.5);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi { break; }
            let (_, free, ionised) = at(mid);
            // too few negative charges: the level lies higher
            if free[1] + ionised[0] > free[0] + ionised[1] { lo = mid } else { hi = mid }
        }
        let (eta, free, ionised) = at(0.5 * (lo + hi));
        let neutral: f64 = [Carrier::Electron, Carrier::Hole].into_iter().enumerate()
            .map(|(c, kind)| m.isolated(kind, total[c]) * (total[c] - ionised[c])).sum();
        let mobility = match d.physics.mobility_model {
            crate::mobility::MobilityModel::Constant => m.mobility,
            _ => [0, 1].map(|c| 1. / crate::mobility::Scattering::new(c, t, m.eps, m.mobile_tail()).rate(ionised, neutral, free)),
        };
        // S/cm of each band, and the thermopower of each weighted by it
        let sigma = [0, 1].map(|c| Q * free[c] * mobility[c]);
        let s = [0, 1].map(|c| [-1., 1.][c] * BOLTZMANN / Q * thermopower(eta[c], d.scattering));
        out.electrons.push(free[0]);
        out.holes.push(free[1]);
        out.eta.push(eta);
        out.mobility.push(mobility);
        out.electrical.push(100. * (sigma[0] + sigma[1]));
        out.seebeck.push((sigma[0] * s[0] + sigma[1] * s[1]) / (sigma[0] + sigma[1]));
        out.conductivity.push(100. * crate::solve::thermal::silicon(t, false));
    }
    Ok(out)
}

/// [`silicon`] from JSON to JSON.
pub fn silicon_json(doped: &str) -> Result<String> {
    let d: Doped = serde_json::from_str(doped).context("the doped silicon")?;
    Ok(serde_json::to_string(&silicon(&d)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(conductivity: f64, capacity: f64, electrical: f64, seebeck: f64) -> Table {
        Table { temperature: vec![300.], conductivity: vec![conductivity], capacity: vec![capacity], electrical: if electrical > 0. { vec![electrical] } else { vec![] }, seebeck: if seebeck != 0. { vec![seebeck] } else { vec![] } }
    }

    fn network(materials: Vec<Table>, nodes: usize) -> Network {
        Network { bath: 300., materials, nodes, capacity: vec![], links: vec![], exchange: vec![], radiation: vec![], fixed: vec![], power: vec![], terminals: vec![],
            initial: None, transient: None, frequencies: vec![], probes: vec![], tolerance: 1e-12, max_iterations: 60 }
    }

    fn terminal(name: &str, node: usize, voltage: Option<f64>, current: Option<f64>) -> Terminal {
        Terminal { name: name.into(), nodes: vec![node], voltage, current, load: None }
    }

    /// A bar of `cells` links of one material and the factor of each link.
    fn bar(net: &mut Network, first: usize, cells: usize, material: usize, area: f64, length: f64) {
        for k in 0..cells { net.links.push((first + k, first + k + 1, material, area * cells as f64 / length)); }
    }

    #[test]
    fn the_thermopower_has_its_two_limits() {
        // far below the band edge: r + 5/2 - eta; deep in the band: pi²/3 (r + 3/2) / eta
        for r in [-0.5, 0., 1.5] {
            assert!((thermopower(-12., r) - (r + 2.5 + 12.)).abs() < 1e-5, "{r}");
            let deep = thermopower(200., r) / (std::f64::consts::PI.powi(2) / 3. * (r + 1.5) / 200.);
            assert!((deep - 1.).abs() < 2e-3, "{r} {deep}");
        }
        // F_0 has a closed form, ln(1 + e^eta); F_1/2 is the device solver's own
        for eta in [-5., 0., 3., 40.] {
            assert!((fermi_integral(0., eta) / f64::exp(eta).ln_1p() - 1.).abs() < 1e-10);
            let half = crate::stats::fermi_half(eta).0 * std::f64::consts::PI.sqrt() / 2.;
            assert!((fermi_integral(0.5, eta) / half - 1.).abs() < 1e-8);
        }
    }

    #[test]
    fn doped_silicon_is_neutral_and_carries_the_sign_of_its_carriers() {
        let doped = |donors: f64, acceptors: f64| Doped { donors, acceptors, temperature: vec![300.], scattering: -0.5, physics: Default::default() };
        let n = silicon(&doped(1e16, 0.)).unwrap();
        // every donor ionised at this density and temperature to a few per cent, the holes negligible
        assert!((n.electrons[0] / 1e16 - 1.).abs() < 0.05 && n.holes[0] < 1e6, "{} {}", n.electrons[0], n.holes[0]);
        // non-degenerate: (k/q)(2 + ln(Nc/n)) with the solver's density of states
        let m = crate::material::Material::silicon(300., &Default::default()).unwrap();
        let expected = -BOLTZMANN / crate::material::Q * (2. + m.ln_states[0] - n.electrons[0].ln());
        assert!((n.seebeck[0] / expected - 1.).abs() < 2e-3, "{} {expected}", n.seebeck[0]);
        // 86.17 µV/K times (2 + ln 2800)
        assert!(n.seebeck[0] < -830e-6 && n.seebeck[0] > -880e-6, "{}", n.seebeck[0]);
        let p = silicon(&doped(0., 1e19)).unwrap();
        assert!(p.seebeck[0] > 150e-6 && p.seebeck[0] < 400e-6, "{}", p.seebeck[0]);
        // the conductivity is q n mu, in S/m
        assert!((n.electrical[0] / (100. * crate::material::Q * n.electrons[0] * n.mobility[0][0]) - 1.).abs() < 1e-9);
        assert!((n.conductivity[0] - 148.).abs() < 1.);
    }

    #[test]
    fn an_open_bar_shows_the_integral_of_its_seebeck_coefficient() {
        // a coefficient that varies with temperature, between 300 and 400 K
        let material = Table { temperature: vec![250., 320., 360., 450.], conductivity: vec![150., 130., 110., 90.], capacity: vec![1.6e6; 4],
            electrical: vec![1e4, 9e3, 8e3, 7e3], seebeck: vec![-400e-6, -430e-6, -470e-6, -520e-6] };
        let exact = {
            let m = &material;
            (m.seebeck_integral(Dual::<1>::c(400.)) - m.seebeck_integral(Dual::<1>::c(300.))).v
        };
        // by hand: 300..320, 320..360, 360..400 with the linear pieces
        let s = |t: f64| if t < 320. { -400e-6 - 30e-6 * (t - 250.) / 70. } else if t < 360. { -430e-6 - 40e-6 * (t - 320.) / 40. } else { -470e-6 - 50e-6 * (t - 360.) / 90. };
        let hand = 0.5 * (s(300.) + s(320.)) * 20. + 0.5 * (s(320.) + s(360.)) * 40. + 0.5 * (s(360.) + s(400.)) * 40.;
        assert!((exact / hand - 1.).abs() < 1e-13);
        for cells in [1, 7, 40] {
            let mut net = network(vec![material.clone()], cells + 1);
            bar(&mut net, 0, cells, 0, 1e-12, 1e-4);
            net.fixed = vec![(0, 300.), (cells, 400.)];
            net.terminals = vec![terminal("cold", 0, Some(0.), None), terminal("hot", cells, None, None)];
            let out = run(&net).unwrap().steady;
            // V(hot) - V(cold) = -int S dT, whatever the grid
            assert!((out.terminals["hot"].voltage / -hand - 1.).abs() < 1e-12, "{cells}: {}", out.terminals["hot"].voltage);
            assert!(out.terminals["hot"].current == 0.);
        }
    }

    #[test]
    fn a_junction_absorbs_the_peltier_heat_and_the_energy_closes() {
        // n and p legs in series between two held blocks, a current through them
        let (sn, sp) = (-200e-6, 150e-6);
        let cells = 20;
        let mut net = network(vec![constant(30., 1.6e6, 5e4, sn), constant(25., 1.6e6, 4e4, sp)], 2 * cells + 1);
        bar(&mut net, 0, cells, 0, 2e-12, 1e-4);
        bar(&mut net, cells, cells, 1, 2e-12, 1e-4);
        // the ends at the bath, the junction in the middle held at 310 K so that its heat can be read
        net.fixed = vec![(0, 300.), (cells, 310.), (2 * cells, 300.)];
        let current = 2e-4;
        net.terminals = vec![terminal("n", 0, None, Some(current)), terminal("p", 2 * cells, Some(0.), None)];
        let out = run(&net).unwrap().steady;
        let b = &out.balance;
        assert!(((b.absorbed + b.electrical) - (b.fixed + b.exchange + b.radiation)).abs() < 1e-12 * b.electrical.abs());
        // without current the junction would feed 2 K dT A/L into the legs by conduction alone
        let conduction = (30. + 25.) * 2e-12 / 1e-4 * 10.;
        // each leg leaves half of its Joule heat at the junction (a uniform source between two held ends)
        let joule = 0.5 * current * current * (1e-4 / (5e4 * 2e-12) + 1e-4 / (4e4 * 2e-12));
        // the current runs from n into p: the junction takes up (Sp - Sn) T I from its holder
        let peltier = (sp - sn) * 310. * current;
        let given = -out.fixed_heat[1];
        assert!((given - (conduction + peltier - joule)).abs() < 1e-9 * peltier, "{given} {conduction} {peltier} {joule}");
        // the voltage: the resistance drop less the two Seebeck voltages
        let v = current * (1e-4 / (5e4 * 2e-12) + 1e-4 / (4e4 * 2e-12)) + (sn - sp) * 10.;
        assert!((out.terminals["n"].voltage / v - 1.).abs() < 1e-10);
    }

    #[test]
    fn a_current_down_a_gradient_releases_the_thomson_heat() {
        // S = s1 T: the Thomson coefficient is T dS/dT = s1 T
        let s1 = 1e-6;
        let material = Table { temperature: vec![200., 500.], conductivity: vec![50.; 2], capacity: vec![1e6; 2], electrical: vec![1e5; 2], seebeck: vec![200. * s1, 500. * s1] };
        let (cells, area, length, current) = (200, 1e-12, 1e-4, 1e-4);
        let mut net = network(vec![material], cells + 1);
        bar(&mut net, 0, cells, 0, area, length);
        net.fixed = vec![(0, 300.), (cells, 400.)];
        net.terminals = vec![terminal("cold", 0, None, Some(-current)), terminal("hot", cells, Some(0.), None)];
        let out = run(&net).unwrap().steady;
        // the current runs from hot to cold. Per length the bar releases I²/(sigma A) + s1 T I dT/dx,
        // and the two ends take up, besides, the Peltier heats S T I that the leads do not carry
        let joule = current * current * length / (1e5 * area);
        let b = &out.balance;
        assert!((b.electrical - (b.fixed)).abs() < 1e-12 * b.electrical.abs());
        // electrical power in = Joule + Thomson + Peltier(hot end) + Peltier(cold end)
        //   Peltier taken up by the holders: at the hot end -S(400) 400 I (the current enters there), at the cold +S(300) 300 I
        //   Thomson released in the bar: int s1 T I dT = s1 I (400² - 300²)/2
        let thomson = s1 * current * (400f64.powi(2) - 300f64.powi(2)) / 2.;
        let peltier = current * (s1 * 300. * 300. - s1 * 400. * 400.);
        assert!((b.electrical / (joule + thomson + peltier) - 1.).abs() < 1e-9, "{} {}", b.electrical, joule + thomson + peltier);
        // the temperature against the closed form of d²T/dx² = -(q' + s1 I T' T ...)/(kA): compare the heat
        // that reaches the cold end with conduction alone plus half of the internal sources to first order
        let conduction = 50. * area / length * 100.;
        let cold = out.fixed_heat[0];
        let expected = conduction + 0.5 * (joule + thomson) + current * s1 * 300. * 300.;
        assert!((cold / expected - 1.).abs() < 2e-3, "{cold} {expected}");
    }

    #[test]
    fn a_couple_drives_a_load_as_its_open_voltage_and_resistance_say() {
        let (sn, sp) = (-180e-6, 220e-6);
        let cells = 10;
        let mut net = network(vec![constant(30., 1.6e6, 5e4, sn), constant(25., 1.6e6, 4e4, sp)], 2 * cells + 1);
        bar(&mut net, 0, cells, 0, 2e-12, 1e-4);
        bar(&mut net, cells, cells, 1, 2e-12, 1e-4);
        net.fixed = vec![(0, 300.), (cells, 350.), (2 * cells, 300.)];
        let r = 1e-4 / (5e4 * 2e-12) + 1e-4 / (4e4 * 2e-12);
        // the cold end of the n leg is the negative one
        let open = (sn - sp) * 50.;
        net.terminals = vec![terminal("n", 0, None, None), terminal("p", 2 * cells, Some(0.), None)];
        let out = run(&net).unwrap().steady;
        assert!((out.terminals["n"].voltage / open - 1.).abs() < 1e-12);
        assert!((out.terminals["n"].resistance.unwrap() / r - 1.).abs() < 1e-12);
        // the thermal noise of a resistor whose halves sit at different temperatures: 4 k int T dR
        let mean = 325.;
        assert!((out.terminals["n"].noise.unwrap() / (4. * BOLTZMANN * mean * r) - 1.).abs() < 1e-12);
        net.terminals[0].load = Some(r);
        let matched = run(&net).unwrap().steady;
        assert!((matched.terminals["n"].voltage / (0.5 * open) - 1.).abs() < 1e-11);
        assert!((-matched.balance.electrical / (open * open / (4. * r)) - 1.).abs() < 1e-11);
        net.terminals[0].load = None;
        net.terminals[0].voltage = Some(0.);
        let short = run(&net).unwrap().steady;
        assert!((short.terminals["n"].current / (-open / r) - 1.).abs() < 1e-11, "{}", short.terminals["n"].current);
    }

    #[test]
    fn a_bar_cools_with_its_first_mode() {
        // both ends held, the start a half sine: it decays as exp(-t pi² D / L²)
        let (cells, length, area) = (80, 1e-3, 1e-10);
        let (kappa, c) = (20., 1.6e6);
        let mut net = network(vec![constant(kappa, c, 0., 0.)], cells + 1);
        bar(&mut net, 0, cells, 0, area, length);
        let dx = length / cells as f64;
        for k in 0..=cells { net.capacity.push((k, 0, area * dx * if k == 0 || k == cells { 0.5 } else { 1. })); }
        net.fixed = vec![(0, 300.), (cells, 300.)];
        net.initial = Some((0..=cells).map(|k| 300. + (std::f64::consts::PI * k as f64 / cells as f64).sin()).collect());
        let tau = length * length / (std::f64::consts::PI.powi(2) * kappa / c);
        net.transient = Some(Transient { times: (0..=40).map(|k| k as f64 * tau / 20.).collect(), scale: vec![0.; 41], substeps: 10 });
        net.probes = vec![cells / 2];
        let out = run(&net).unwrap().transient.unwrap();
        let fitted = -(out.times[40] - out.times[20]) / (out.probes[0][40] / out.probes[0][20]).ln();
        // the grid's own first mode is slower by (pi dx / L)² / 12
        let grid = tau * (1. + (std::f64::consts::PI / cells as f64).powi(2) / 12.);
        assert!((fitted / grid - 1.).abs() < 2e-4, "{fitted} {grid} {tau}");
        assert!((out.probes[0][20] / (-1f64).exp() - 1.).abs() < 1e-3);
    }

    #[test]
    fn the_first_record_belongs_to_the_given_temperatures() {
        // a bar that starts with a linear profile: its open voltage is -S times the rise of the free
        // end at once, and the heat that leaves it at the start comes out of its own capacity
        let (cells, s, kappa, area, length) = (20, -2e-4, 30., 1e-10, 1e-4);
        let mut net = network(vec![constant(kappa, 1.66e6, 1e5, s)], cells + 1);
        bar(&mut net, 0, cells, 0, area, length);
        let dx = length / cells as f64;
        for k in 0..=cells { net.capacity.push((k, 0, area * dx * if k == 0 || k == cells { 0.5 } else { 1. })); }
        net.fixed = vec![(0, 300.)];
        net.terminals = vec![terminal("cold", 0, Some(0.), None), terminal("free", cells, None, None)];
        net.initial = Some((0..=cells).map(|k| 300. + 10. * k as f64 / cells as f64).collect());
        net.transient = Some(Transient { times: vec![0., 1e-7, 2e-7], scale: vec![0.; 3], substeps: 4 });
        net.probes = vec![cells];
        let out = run(&net).unwrap().transient.unwrap();
        assert!((out.probes[0][0] / 10. - 1.).abs() < 1e-6, "{}", out.probes[0][0]);
        for (v, r) in out.voltage["free"].iter().zip(&out.probes[0]) { assert!((v / (-s * r) - 1.).abs() < 1e-9, "{v} {r}"); }
        let flow = kappa * area * 10. / length;
        let b = &out.balance[0];
        assert!((b.fixed / flow - 1.).abs() < 1e-5 && (b.stored / -flow - 1.).abs() < 1e-5, "{b:?} {flow}");
    }

    #[test]
    fn a_modulated_absorber_rolls_off_at_its_time_constant() {
        // one mass on one conductance: dT = P / (G + i w C)
        let mut net = network(vec![constant(1., 2e6, 0., 0.)], 2);
        net.links = vec![(0, 1, 0, 1e-6)];
        net.capacity = vec![(1, 0, 1e-12)];
        net.fixed = vec![(0, 300.)];
        net.power = vec![(1, 1e-6)];
        net.probes = vec![1];
        let (g, c) = (1e-6, 2e-6);
        net.frequencies = vec![0., g / (2. * std::f64::consts::PI * c), 10. * g / (2. * std::f64::consts::PI * c)];
        let out = run(&net).unwrap();
        assert!((out.steady.rise[1].unwrap() - 1.).abs() < 1e-12);
        let h = &out.harmonic.unwrap().probes[0];
        assert!((h[0][0] - 1.).abs() < 1e-12 && h[0][1].abs() < 1e-15);
        assert!((h[1][0] - 0.5).abs() < 1e-12 && (h[1][1] + 0.5).abs() < 1e-12);
        assert!((h[2][0].hypot(h[2][1]) - 1. / 101f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn radiation_and_exchange_carry_the_absorbed_power() {
        let mut net = network(vec![constant(1., 2e6, 0., 0.)], 1);
        net.capacity = vec![(0, 0, 1e-12)];
        net.radiation = vec![(0, 1e-6)];
        net.exchange = vec![(0, 2e-6)];
        net.power = vec![(0, 1e-4)];
        let out = run(&net).unwrap().steady;
        let t = out.temperature[0].unwrap();
        let leaves = 1e-6 * STEFAN * (t.powi(4) - 300f64.powi(4)) + 2e-6 * (t - 300.);
        assert!((leaves / 1e-4 - 1.).abs() < 1e-10, "{t}");
        assert!(((out.balance.radiation + out.balance.exchange) / 1e-4 - 1.).abs() < 1e-10);
    }

    #[test]
    fn a_closed_loop_of_two_metals_needs_no_terminal() {
        // a ring of two materials between a hot and a cold node carries a current on its own
        let mut net = network(vec![constant(100., 2e6, 1e7, 5e-6), constant(100., 2e6, 2e7, -3e-6)], 2);
        net.links = vec![(0, 1, 0, 1e-6), (0, 1, 1, 1e-6)];
        net.fixed = vec![(0, 300.), (1, 400.)];
        let out = run(&net).unwrap().steady;
        // the loop current (S1 - S2) dT / (R1 + R2) dissipates in the ring; the heat comes from the hot node
        let i = 8e-6 * 100. / (1. / 10. + 1. / 20.);
        let b = &out.balance;
        assert!(b.electrical == 0. && (b.fixed).abs() < 1e-9 * i * i * 0.15);
        let hot = -out.fixed_heat[1];
        let cold = out.fixed_heat[0];
        assert!(((hot - cold).abs()) < 1e-9 * hot);
        // conduction 2 * 100 * 1e-6 * 100 K = 0.02 W; the Peltier heat taken at the hot junction (S1 - S2) T I
        let expected = 0.02 + 8e-6 * 400. * i - 0.5 * i * i * 0.15;
        assert!((hot / expected - 1.).abs() < 1e-9, "{hot} {expected} {i}");
    }
}
