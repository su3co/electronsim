//! The circuit: nodes, devices with their model parameters, sources and the
//! requested analyses.

use crate::behav::Program;
use crate::delayed::Delayed;
use crate::touchstone::Network;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Index of a node; 0 is ground.
pub type Node = usize;

/// Boltzmann constant over the elementary charge (V/K).
pub const K_OVER_Q: f64 = 1.380649e-23 / 1.602176634e-19;
pub const CHARGE: f64 = 1.602176634e-19;
pub const BOLTZMANN: f64 = 1.380649e-23;
pub const EPS0: f64 = 8.8541878128e-12;
pub const EPS_OX: f64 = 3.9 * EPS0;
pub const EPS_SI: f64 = 11.7 * EPS0;

/// The waveform of an independent source, with its parameters as they are
/// written. A parameter that is left out or zero takes the SPICE default,
/// which for the times comes from the transient analysis: its print step
/// TSTEP and its end TSTOP.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Waveform {
    /// PULSE(v1 v2 td tr tf pw per np): `tr` and `tf` default to TSTEP, `pw`
    /// and `per` to TSTOP; `np` pulses, without end when it is 0.
    Pulse {
        v1: f64,
        v2: f64,
        td: f64,
        tr: f64,
        tf: f64,
        pw: f64,
        per: f64,
        #[serde(default)]
        np: f64,
    },
    /// SIN(vo va freq td theta phase): `freq` defaults to 1/TSTOP.
    Sin { vo: f64, va: f64, freq: f64, td: f64, theta: f64, phase: f64 },
    /// PWL(t1 v1 t2 v2 ...)
    Pwl { points: Vec<(f64, f64)> },
    /// PWL(t1 v1 t2 v2 ...) r=from: after the last point the part from the
    /// time `from` to the last point is repeated without end.
    PwlRepeat { points: Vec<(f64, f64)>, from: f64 },
    /// EXP(v1 v2 td1 tau1 td2 tau2): the time constants default to TSTEP,
    /// `td2` to `td1` + TSTEP.
    Exp { v1: f64, v2: f64, td1: f64, tau1: f64, td2: f64, tau2: f64 },
    /// SFFM(vo va fm mdi fc td phasem phasec), a carrier of frequency `fc`
    /// modulated in frequency: `fm` defaults to 5/TSTOP, `fc` to 500/TSTOP.
    /// The phases are in degrees.
    Sffm { vo: f64, va: f64, fm: f64, mdi: f64, fc: f64, td: f64, phasem: f64, phasec: f64 },
    /// AM(vo vmo vma fm fc td phasem phasec), a carrier of frequency `fc`
    /// modulated in amplitude, with the same defaults.
    Am { vo: f64, vmo: f64, vma: f64, fm: f64, fc: f64, td: f64, phasem: f64, phasec: f64 },
}

/// `x`, or `default` when the parameter was left out or written as zero.
fn or_default(x: f64, default: f64) -> f64 {
    if x != 0.0 { x } else { default }
}

/// Linear interpolation in the points of a PWL source, the end values held.
fn pwl_at(points: &[(f64, f64)], t: f64) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if t <= points[0].0 {
        return points[0].1;
    }
    for w in points.windows(2) {
        if t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + f * (w[1].1 - w[0].1);
        }
    }
    points[points.len() - 1].1
}

impl Waveform {
    /// Value at time `t` outside a transient analysis: an edge of a pulse
    /// that is left out takes 1 fs, a width or a period that is left out is
    /// without end, a frequency that is left out is zero.
    pub fn at(&self, t: f64) -> f64 {
        self.at_in(t, None)
    }

    /// The edges, the width and the period of a pulse with their defaults.
    fn pulse_times(tr: f64, tf: f64, pw: f64, per: f64, tran: Option<(f64, f64)>) -> (f64, f64, f64, f64) {
        let (step, stop) = tran.unwrap_or((1e-15, f64::INFINITY));
        (or_default(tr, step), or_default(tf, step), or_default(pw, stop), or_default(per, stop))
    }

    /// The time constants and the second delay of EXP with their defaults.
    fn exp_times(td1: f64, tau1: f64, td2: f64, tau2: f64, tran: Option<(f64, f64)>) -> (f64, f64, f64) {
        match tran {
            Some((step, _)) => (or_default(tau1, step), or_default(td2, td1 + step), or_default(tau2, step)),
            None => (or_default(tau1, 1e-9), or_default(td2, f64::INFINITY), or_default(tau2, 1e-9)),
        }
    }

    /// Value at time `t`. `tran` is (TSTEP, TSTOP) of the transient
    /// analysis that is running: the parameters that are left out or zero
    /// take the SPICE defaults made of them.
    pub fn at_in(&self, t: f64, tran: Option<(f64, f64)>) -> f64 {
        let two_pi = 2.0 * std::f64::consts::PI;
        // the frequencies that are left out: so many cycles in TSTOP
        let cycles = |f: f64, n: f64| match tran {
            Some((_, stop)) => or_default(f, n / stop),
            None => f,
        };
        match self {
            Waveform::Pulse { v1, v2, td, tr, tf, pw, per, np } => {
                let (tr, tf, pw, per) = Self::pulse_times(*tr, *tf, *pw, *per, tran);
                let x = t - td;
                if *np > 0.0 && x > np * per {
                    return *v1;
                }
                let y = if x > per { x - per * (x / per).floor() } else { x };
                if y <= 0.0 || y >= tr + pw + tf {
                    *v1
                } else if y >= tr && y <= tr + pw {
                    *v2
                } else if y < tr {
                    v1 + (v2 - v1) * y / tr
                } else {
                    v2 + (v1 - v2) * (y - tr - pw) / tf
                }
            }
            Waveform::Sin { vo, va, freq, td, theta, phase } => {
                let ph = phase.to_radians();
                if t <= *td {
                    vo + va * ph.sin()
                } else {
                    vo + va * (two_pi * cycles(*freq, 1.0) * (t - td) + ph).sin() * (-(t - td) * theta).exp()
                }
            }
            Waveform::Pwl { points } => pwl_at(points, t),
            Waveform::PwlRepeat { points, from } => {
                let last = points.last().map(|p| p.0).unwrap_or(0.0);
                let span = last - from;
                if t > last && span > 0.0 { pwl_at(points, from + (t - last) % span) } else { pwl_at(points, t) }
            }
            Waveform::Exp { v1, v2, td1, tau1, td2, tau2 } => {
                let (tau1, td2, tau2) = Self::exp_times(*td1, *tau1, *td2, *tau2, tran);
                let mut v = *v1;
                if t > *td1 {
                    v += (v2 - v1) * (1.0 - (-(t - td1) / tau1).exp());
                }
                if t > td2 {
                    v += (v1 - v2) * (1.0 - (-(t - td2) / tau2).exp());
                }
                v
            }
            Waveform::Sffm { vo, va, fm, mdi, fc, td, phasem, phasec } => {
                let x = t - td;
                if x <= 0.0 {
                    return 0.0;
                }
                vo + va * (two_pi * cycles(*fc, 500.0) * x + mdi * (two_pi * cycles(*fm, 5.0) * x + phasem.to_radians()).sin() + phasec.to_radians()).sin()
            }
            Waveform::Am { vo, vmo, vma, fm, fc, td, phasem, phasec } => {
                let x = t - td;
                if x <= 0.0 {
                    return 0.0;
                }
                vo + (vmo + vma * (two_pi * cycles(*fm, 5.0) * x + phasem.to_radians()).sin()) * (two_pi * cycles(*fc, 500.0) * x + phasec.to_radians()).sin()
            }
        }
    }

    /// The waveform times `k`.
    pub fn scale(&mut self, k: f64) {
        match self {
            Waveform::Pulse { v1, v2, .. } | Waveform::Exp { v1, v2, .. } => {
                *v1 *= k;
                *v2 *= k;
            }
            Waveform::Sin { vo, va, .. } | Waveform::Sffm { vo, va, .. } => {
                *vo *= k;
                *va *= k;
            }
            Waveform::Am { vo, vmo, vma, .. } => {
                // (the modulating signal multiplies the carrier: one of the two factors is scaled)
                *vo *= k;
                *vmo *= k;
                *vma *= k;
            }
            Waveform::Pwl { points } | Waveform::PwlRepeat { points, .. } => points.iter_mut().for_each(|p| p.1 *= k),
        }
    }

    /// Times at which the waveform has a corner, up to `tstop`: the
    /// integrator steps onto them.
    pub fn breakpoints(&self, tstop: f64) -> Vec<f64> {
        self.breakpoints_in(tstop, None)
    }

    /// The corners up to `tstop`, with the defaults of the transient
    /// analysis `tran` = (TSTEP, TSTOP) as in [`Waveform::at_in`].
    pub fn breakpoints_in(&self, tstop: f64, tran: Option<(f64, f64)>) -> Vec<f64> {
        let mut b = vec![];
        match self {
            Waveform::Pulse { td, tr, tf, pw, per, np, .. } => {
                let (tr, tf, pw, per) = Self::pulse_times(*tr, *tf, *pw, *per, tran);
                let (mut t0, mut pulses) = (*td, 0.0);
                loop {
                    for c in [0.0, tr, tr + pw, tr + pw + tf] {
                        if t0 + c <= tstop {
                            b.push(t0 + c);
                        }
                    }
                    pulses += 1.0;
                    if !per.is_finite() || per <= 0.0 || t0 + per > tstop || b.len() > 200_000 || (*np > 0.0 && pulses >= *np) {
                        break;
                    }
                    t0 += per;
                }
            }
            Waveform::Sin { td, .. } | Waveform::Sffm { td, .. } | Waveform::Am { td, .. } => b.push(*td),
            Waveform::Pwl { points } => b.extend(points.iter().map(|p| p.0).filter(|t| *t <= tstop)),
            Waveform::PwlRepeat { points, from } => {
                b.extend(points.iter().map(|p| p.0).filter(|t| *t <= tstop));
                let last = points.last().map(|p| p.0).unwrap_or(0.0);
                let span = last - from;
                let mut t0 = last;
                while span > 0.0 && t0 < tstop && b.len() < 200_000 {
                    b.extend(points.iter().map(|p| p.0).filter(|t| *t > *from).map(|t| t0 + (t - from)).filter(|t| *t <= tstop));
                    t0 += span;
                }
            }
            Waveform::Exp { td1, tau1, td2, tau2, .. } => b.extend([*td1, Self::exp_times(*td1, *tau1, *td2, *tau2, tran).1]),
        }
        b
    }
}

/// An independent source: its DC value, small-signal amplitude and waveform.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Source {
    pub dc: f64,
    pub ac_mag: f64,
    /// Degrees.
    pub ac_phase: f64,
    pub wave: Option<Waveform>,
    /// The print step and the end of the transient analysis that is
    /// running: the defaults of the waveform's parameters come from them.
    #[serde(default)]
    pub tran: Option<(f64, f64)>,
}

impl Source {
    /// The source times `k` (a current source taken `k` times in parallel).
    pub fn scale(&mut self, k: f64) {
        self.dc *= k;
        self.ac_mag *= k;
        if let Some(w) = &mut self.wave {
            w.scale(k);
        }
    }
    /// Value at time `t` of a transient analysis.
    pub fn at(&self, t: f64) -> f64 {
        match &self.wave {
            Some(w) => w.at_in(t, self.tran),
            None => self.dc,
        }
    }
    /// The corners of the waveform up to `tstop`.
    pub fn breakpoints(&self, tstop: f64) -> Vec<f64> {
        match &self.wave {
            Some(w) => w.breakpoints_in(tstop, self.tran),
            None => vec![],
        }
    }
    /// Value in DC analyses: the DC value, or the waveform at time zero.
    pub fn dc_value(&self) -> f64 {
        match &self.wave {
            Some(w) if self.dc == 0.0 => w.at(0.0),
            _ => self.dc,
        }
    }
}

fn get(p: &HashMap<String, f64>, k: &str, default: f64) -> f64 {
    p.get(k).copied().unwrap_or(default)
}

/// Parameters of the junction diode (SPICE level 1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiodeModel {
    #[serde(default)] pub dark_curve: Vec<[f64;2]>,
    #[serde(default)] pub capacitance_curve: Vec<[f64;2]>,
    /// Responsivity (A/W) at the instance wavelength against junction voltage.
    #[serde(default)] pub responsivity: Vec<[f64;2]>,
    pub is: f64,
    pub rs: f64,
    pub n: f64,
    pub tt: f64,
    pub cjo: f64,
    pub vj: f64,
    pub m: f64,
    pub eg: f64,
    pub xti: f64,
    pub kf: f64,
    pub af: f64,
    pub fc: f64,
    /// Reverse breakdown voltage (0: none).
    pub bv: f64,
    pub ibv: f64,
    /// Nominal temperature (Celsius); NaN: the circuit's.
    pub tnom: f64,
    /// The side wall of the junction, per metre of its perimeter:
    /// saturation current, emission coefficient, zero-bias capacitance, its
    /// potential and grading, and where the forward-bias formula takes over.
    #[serde(default)]
    pub jsw: f64,
    /// Emission coefficient of the side wall (NaN: that of the bottom).
    #[serde(default = "nan")]
    pub ns: f64,
    #[serde(default)]
    pub cjsw: f64,
    #[serde(default = "one")]
    pub php: f64,
    #[serde(default = "third")]
    pub mjsw: f64,
    #[serde(default = "half")]
    pub fcs: f64,
    /// Perimeter of the device's junction (m; the `pj` of its line, times
    /// its multiplier): the side-wall terms scale with it as the others do
    /// with the area.
    #[serde(default)]
    pub pj: f64,
    /// The device's line says `off`: the search for the operating point
    /// starts with no voltage across the junction.
    #[serde(default)]
    pub off: bool,
    /// Recombination in the depletion region: saturation current (0: none)
    /// and emission coefficient.
    #[serde(default)]
    pub isr: f64,
    #[serde(default = "two")]
    pub nr: f64,
    /// Knee currents of high injection, forward and reverse (0: none).
    #[serde(default)]
    pub ik: f64,
    #[serde(default)]
    pub ikr: f64,
    /// Emission coefficient of the breakdown (NaN: that of the bottom).
    #[serde(default = "nan")]
    pub nbv: f64,
    /// The multiplier `m` of the device's line (the area holds it too; the
    /// breakdown current scales with it alone).
    #[serde(default = "one")]
    pub mult: f64,
    /// Temperature coefficients (per kelvin and per kelvin squared from the
    /// nominal temperature): of the breakdown voltage (`tcv`: `bv - tcv dT`,
    /// or `bv (1 - tcv dT)` with `tlev` 1 or 2), of the series resistance,
    /// the transit time and the grading coefficient (`x (1 + c1 dT + c2
    /// dT^2)`).
    #[serde(default)]
    pub tcv: f64,
    #[serde(default)]
    pub trs1: f64,
    #[serde(default)]
    pub trs2: f64,
    #[serde(default)]
    pub ttt1: f64,
    #[serde(default)]
    pub ttt2: f64,
    #[serde(default)]
    pub tm1: f64,
    #[serde(default)]
    pub tm2: f64,
    /// `tlevc=1`: the capacitances and potentials of bottom and side wall
    /// are linear in temperature, `cjo (1 + cta dT)`, `vj - tpb dT`, `cjp
    /// (1 + ctp dT)`, `php - tphp dT`, instead of following the energy gap.
    #[serde(default)]
    pub cta: f64,
    #[serde(default)]
    pub ctp: f64,
    #[serde(default)]
    pub tpb: f64,
    #[serde(default)]
    pub tphp: f64,
    /// `tlev=2`: the saturation currents follow the energy gap `eg - gap1
    /// T^2 / (T + gap2)` at both temperatures (`eg` then defaults to 1.16)
    /// instead of the constant `eg`.
    #[serde(default)]
    pub tlev: f64,
    #[serde(default)]
    pub tlevc: f64,
    #[serde(default = "default_gap1")]
    pub gap1: f64,
    #[serde(default = "default_gap2")]
    pub gap2: f64,
}

fn default_gap1() -> f64 {
    7.02e-4
}
fn default_gap2() -> f64 {
    1108.0
}

fn nan() -> f64 {
    f64::NAN
}
fn two() -> f64 {
    2.0
}

fn one() -> f64 {
    1.0
}
fn third() -> f64 {
    0.33
}
fn half() -> f64 {
    0.5
}

pub const DIODE_KEYS: &[&str] = &["is", "js", "rs", "n", "tt", "cjo", "cj0", "cj", "vj", "pb", "m", "mj", "eg", "xti", "kf", "af", "fc", "bv", "ibv", "tnom", "tref", "level", "jsw", "ns", "cjp", "cjsw", "php", "mjsw", "fcs", "isr", "nr", "ik", "ikf", "ikr", "nbv", "tcv", "tbv1", "trs1", "trs", "trs2", "ttt1", "ttt2", "tm1", "tm2", "cta", "ctc", "ctp", "tpb", "tvj", "tphp", "tlev", "tlevc", "gap1", "gap2"];

impl DiodeModel {
    pub fn from_params(p: &HashMap<String, f64>) -> DiodeModel {
        DiodeModel {
            dark_curve: vec![], capacitance_curve: vec![], responsivity: vec![],
            is: get(p, "is", get(p, "js", 1e-14)),
            rs: get(p, "rs", 0.0),
            n: get(p, "n", 1.0),
            tt: get(p, "tt", 0.0),
            cjo: get(p, "cjo", get(p, "cj0", get(p, "cj", 0.0))),
            vj: get(p, "vj", get(p, "pb", 1.0)),
            m: get(p, "m", get(p, "mj", 0.5)),
            eg: get(p, "eg", if get(p, "tlev", 0.0) == 2.0 { 1.16 } else { 1.11 }),
            xti: get(p, "xti", 3.0),
            kf: get(p, "kf", 0.0),
            af: get(p, "af", 1.0),
            fc: get(p, "fc", 0.5),
            bv: get(p, "bv", 0.0),
            ibv: get(p, "ibv", 1e-3),
            tnom: get(p, "tnom", get(p, "tref", f64::NAN)),
            jsw: get(p, "jsw", 0.0),
            ns: get(p, "ns", f64::NAN),
            cjsw: get(p, "cjp", get(p, "cjsw", 0.0)),
            php: get(p, "php", 1.0),
            mjsw: get(p, "mjsw", 0.33),
            fcs: get(p, "fcs", 0.5),
            pj: 0.0,
            off: false,
            isr: get(p, "isr", 0.0),
            nr: get(p, "nr", 2.0),
            ik: get(p, "ik", get(p, "ikf", 0.0)),
            ikr: get(p, "ikr", 0.0),
            nbv: get(p, "nbv", f64::NAN),
            mult: 1.0,
            tcv: get(p, "tcv", get(p, "tbv1", 0.0)),
            trs1: get(p, "trs1", get(p, "trs", 0.0)),
            trs2: get(p, "trs2", 0.0),
            ttt1: get(p, "ttt1", 0.0),
            ttt2: get(p, "ttt2", 0.0),
            tm1: get(p, "tm1", 0.0),
            tm2: get(p, "tm2", 0.0),
            cta: get(p, "cta", get(p, "ctc", 0.0)),
            ctp: get(p, "ctp", 0.0),
            tpb: get(p, "tpb", get(p, "tvj", 0.0)),
            tphp: get(p, "tphp", 0.0),
            tlev: get(p, "tlev", 0.0),
            tlevc: get(p, "tlevc", 0.0),
            gap1: get(p, "gap1", 7.02e-4),
            gap2: get(p, "gap2", 1108.0),
        }
    }
}

/// Parameters of the bipolar transistor (Gummel-Poon).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BjtModel {
    /// +1 for NPN, -1 for PNP.
    pub polarity: f64,
    pub is: f64,
    pub bf: f64,
    pub nf: f64,
    pub vaf: f64,
    pub ikf: f64,
    pub ise: f64,
    pub ne: f64,
    pub br: f64,
    pub nr: f64,
    pub var: f64,
    pub ikr: f64,
    pub isc: f64,
    pub nc: f64,
    /// The exponent of the high-level injection in the base charge, `q1 (1 + (1 + 4 q2)^nk) / 2`.
    #[serde(default = "half")]
    pub nk: f64,
    /// The base resistance without current.
    pub rb: f64,
    /// The base resistance at high current (`NaN`: `rb` at every current).
    #[serde(default = "nan")]
    pub rbm: f64,
    /// The base current at which the base resistance is half-way between `rb` and `rbm`
    /// (0: it follows the base charge, `rbm + (rb - rbm) / qb`).
    #[serde(default)]
    pub irb: f64,
    pub re: f64,
    pub rc: f64,
    pub cje: f64,
    pub vje: f64,
    pub mje: f64,
    pub tf: f64,
    pub cjc: f64,
    pub vjc: f64,
    pub mjc: f64,
    pub xcjc: f64,
    /// The rise of the forward transit time with current and with the
    /// base-collector voltage: `tf (1 + xtf (If / (If + itf))^2 exp(vbc / (1.44 vtf)))`
    /// (`vtf = 0`: no voltage dependence; `itf = 0`: no current dependence).
    #[serde(default)]
    pub xtf: f64,
    #[serde(default)]
    pub vtf: f64,
    #[serde(default)]
    pub itf: f64,
    /// The excess phase of the transport current at `1 / (2 pi tf)`, in degrees: a delay of `ptf pi / 180 tf`
    /// in the analyses over frequency.
    #[serde(default)]
    pub ptf: f64,
    pub tr: f64,
    pub cjs: f64,
    pub vjs: f64,
    pub mjs: f64,
    /// The saturation current and the emission coefficient of the substrate junction (0: it carries no current).
    #[serde(default)]
    pub iss: f64,
    #[serde(default = "one")]
    pub ns: f64,
    /// Where the substrate junction is: 1 at the collector (vertical), -1 at the base (lateral).
    #[serde(default = "one")]
    pub subs: f64,
    pub xtb: f64,
    pub eg: f64,
    pub xti: f64,
    pub fc: f64,
    pub kf: f64,
    pub af: f64,
    pub tnom: f64,
    /// The device's line says `off`: the search for the operating point
    /// starts with no voltage across the junctions.
    #[serde(default)]
    pub off: bool,
}

pub const BJT_KEYS: &[&str] = &[
    "is", "bf", "nf", "vaf", "va", "ikf", "ik", "ise", "ne", "br", "nr", "var", "vb", "ikr", "isc", "nc", "nk", "nkf", "rb", "rbm", "irb", "re", "rc", "cje", "vje", "pe", "mje", "me", "tf", "xtf", "vtf", "itf", "ptf", "cjc", "vjc", "pc", "mjc", "mc", "xcjc", "tr", "cjs", "ccs", "csub", "vjs", "ps", "mjs",
    "ms", "iss", "ns", "subs", "xtb", "eg", "xti", "fc", "kf", "af", "tnom", "level",
];

impl BjtModel {
    pub fn from_params(p: &HashMap<String, f64>, npn: bool) -> BjtModel {
        BjtModel {
            polarity: if npn { 1.0 } else { -1.0 },
            is: get(p, "is", 1e-16),
            bf: get(p, "bf", 100.0),
            nf: get(p, "nf", 1.0),
            vaf: get(p, "vaf", get(p, "va", 0.0)),
            ikf: get(p, "ikf", get(p, "ik", 0.0)),
            ise: get(p, "ise", 0.0),
            ne: get(p, "ne", 1.5),
            br: get(p, "br", 1.0),
            nr: get(p, "nr", 1.0),
            var: get(p, "var", get(p, "vb", 0.0)),
            ikr: get(p, "ikr", 0.0),
            isc: get(p, "isc", 0.0),
            nc: get(p, "nc", 2.0),
            nk: get(p, "nk", get(p, "nkf", 0.5)),
            rb: get(p, "rb", 0.0),
            rbm: get(p, "rbm", f64::NAN),
            irb: get(p, "irb", 0.0),
            re: get(p, "re", 0.0),
            rc: get(p, "rc", 0.0),
            cje: get(p, "cje", 0.0),
            vje: get(p, "vje", get(p, "pe", 0.75)),
            mje: get(p, "mje", get(p, "me", 0.33)),
            tf: get(p, "tf", 0.0),
            cjc: get(p, "cjc", 0.0),
            vjc: get(p, "vjc", get(p, "pc", 0.75)),
            mjc: get(p, "mjc", get(p, "mc", 0.33)),
            xcjc: get(p, "xcjc", 1.0),
            xtf: get(p, "xtf", 0.0),
            vtf: get(p, "vtf", 0.0),
            itf: get(p, "itf", 0.0),
            ptf: get(p, "ptf", 0.0),
            tr: get(p, "tr", 0.0),
            cjs: get(p, "cjs", get(p, "ccs", get(p, "csub", 0.0))),
            vjs: get(p, "vjs", get(p, "ps", 0.75)),
            mjs: get(p, "mjs", get(p, "ms", 0.0)),
            iss: get(p, "iss", 0.0),
            ns: get(p, "ns", 1.0),
            // (as ngspice: npn transistors are vertical and pnp transistors lateral unless the card says otherwise)
            subs: match get(p, "subs", 0.0) {
                x if x == 1.0 || x == -1.0 => x,
                _ => if npn { 1.0 } else { -1.0 },
            },
            xtb: get(p, "xtb", 0.0),
            eg: get(p, "eg", 1.11),
            xti: get(p, "xti", 3.0),
            fc: get(p, "fc", 0.5),
            kf: get(p, "kf", 0.0),
            af: get(p, "af", 1.0),
            tnom: get(p, "tnom", f64::NAN),
            off: false,
        }
    }
}

/// Parameters of the MOSFET (level 1, Shichman-Hodges, with Meyer gate
/// capacitances and junction capacitances).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MosModel {
    #[serde(default="default_nlev")] pub nlev: u8,
    /// +1 for NMOS, -1 for PMOS.
    pub polarity: f64,
    pub level: f64,
    pub vto: f64,
    pub kp: f64,
    pub gamma: f64,
    pub phi: f64,
    pub lambda: f64,
    pub rd: f64,
    pub rs: f64,
    pub cbd: f64,
    pub cbs: f64,
    pub is: f64,
    pub pb: f64,
    pub cgso: f64,
    pub cgdo: f64,
    pub cgbo: f64,
    pub cj: f64,
    pub mj: f64,
    pub cjsw: f64,
    pub mjsw: f64,
    pub js: f64,
    /// Oxide thickness (m); 0: no intrinsic gate capacitance.
    pub tox: f64,
    #[serde(default)]
    pub conserved_charge: bool,
    pub ld: f64,
    pub fc: f64,
    pub kf: f64,
    pub af: f64,
    pub tnom: f64,
    /// Process parameters, from which level 1 derives those of `vto`, `kp`,
    /// `gamma` and `phi` that the card does not give: substrate doping
    /// (1/cm^3; 0: not given), gate material `tpg` (1: doped opposite to the
    /// substrate, -1: as the substrate, 0: aluminium), surface-state density
    /// (1/cm^2) and surface mobility (cm^2/V/s).
    #[serde(default)]
    pub nsub: f64,
    #[serde(default = "one")]
    pub tpg: f64,
    #[serde(default)]
    pub nss: f64,
    #[serde(default = "default_u0")]
    pub u0: f64,
    /// Which of `vto`, `kp`, `gamma`, `phi` the card gives (the fields of
    /// the others hold what the process parameters give at 27 C; a device
    /// derives them again at its nominal temperature, [`MosModel::electrical`]).
    #[serde(default = "all_given")]
    pub given: [bool; 4],
    /// Factor on the channel thermal noise of `nlev=3`.
    #[serde(default = "one")]
    pub gdsnoi: f64,
    /// The card names a noise selector `nlev` (without one, the channel
    /// thermal noise is that of selector 3 with the channel-length
    /// modulation of the drain current in it).
    #[serde(default)]
    pub nlev_given: bool,
    /// What the levels 2 and 3 have beyond level 1.
    #[serde(default)]
    pub short: MosShort,
}

/// The parameters of the MOSFET levels 2 and 3 that level 1 does not have
/// (level 2 has no `theta`, `eta`, `kappa`, `wd`, `xw`, `xl` and `delvto`,
/// level 3 no `neff`, `ucrit` and `uexp`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct MosShort {
    /// Depth of the source and drain junctions (m).
    pub xj: f64,
    /// Narrow-channel effect on the threshold.
    pub delta: f64,
    /// Density of fast surface states (1/cm^2): weak inversion (0: none).
    pub nfs: f64,
    /// Saturation velocity of the carriers (m/s; 0: none).
    pub vmax: f64,
    /// Level 2: coefficient of the fixed and mobile charge in the drain depletion layer.
    pub neff: f64,
    /// Level 2: critical field (V/cm) and exponent of the mobility.
    pub ucrit: f64,
    pub uexp: f64,
    /// Level 3: the mobility falls with the gate voltage (1/V).
    pub theta: f64,
    /// Level 3: the threshold falls with the drain voltage.
    pub eta: f64,
    /// Level 3: field factor of the channel-length modulation.
    pub kappa: f64,
    /// Level 3: width lost at each side, and what the masks add to width and length (m).
    pub wd: f64,
    pub xw: f64,
    pub xl: f64,
    /// Level 3: shift of the threshold (V).
    pub delvto: f64,
}

fn default_nlev() -> u8 {3}
fn default_u0() -> f64 {
    600.0
}
fn all_given() -> [bool; 4] {
    [true; 4]
}

/// Energy gap of silicon (eV) at `t` kelvin, as SPICE has it.
pub fn silicon_gap(t: f64) -> f64 {
    1.16 - 7.02e-4 * t * t / (t + 1108.0)
}

pub const MOS_KEYS: &[&str] = &["level", "vto", "vt0", "kp", "gamma", "phi", "lambda", "rd", "rs", "cbd", "cbs", "is", "pb", "cgso", "cgdo", "cgbo", "cj", "mj", "cjsw", "mjsw", "js", "tox", "ld", "fc", "kf", "af", "tnom", "u0", "uo", "nsub", "tpg", "nss", "rsh", "capmod", "nlev", "gdsnoi", "l", "w"];
/// Parameters of the other levels: a level-1 card that sets them is told
/// that they do nothing.
pub const MOS_UNMODELLED: &[&str] = &["xj", "delta", "nfs", "vmax", "neff", "ucrit", "uexp", "utra", "theta", "eta", "kappa", "xd"];
/// What the cards of level 2 and of level 3 have beyond [`MOS_KEYS`] (`lambda`
/// is none of level 3's), and what of the other levels they are told does nothing.
pub const MOS2_KEYS: &[&str] = &["xj", "delta", "nfs", "vmax", "neff", "ucrit", "uexp"];
pub const MOS2_UNMODELLED: &[&str] = &["utra", "theta", "eta", "kappa", "xd"];
pub const MOS3_KEYS: &[&str] = &["xj", "delta", "nfs", "vmax", "theta", "eta", "kappa", "wd", "xw", "xl", "delvto", "delvt0"];
pub const MOS3_UNMODELLED: &[&str] = &["lambda", "neff", "ucrit", "uexp", "utra", "xd", "alpha"];

impl MosModel {
    pub fn from_params(p: &HashMap<String, f64>, nmos: bool) -> MosModel {
        let level = get(p, "level", 1.0);
        let higher = level == 2.0 || level == 3.0;
        let mut m = MosModel {
            nlev: get(p,"nlev",3.) as u8,
            polarity: if nmos { 1.0 } else { -1.0 },
            level,
            vto: get(p, "vto", get(p, "vt0", 0.0)),
            kp: get(p, "kp", 2e-5),
            gamma: get(p, "gamma", 0.0),
            phi: get(p, "phi", 0.6),
            lambda: get(p, "lambda", 0.0),
            rd: get(p, "rd", 0.0),
            rs: get(p, "rs", 0.0),
            cbd: get(p, "cbd", 0.0),
            cbs: get(p, "cbs", 0.0),
            is: get(p, "is", 1e-14),
            pb: get(p, "pb", 0.8),
            cgso: get(p, "cgso", 0.0),
            cgdo: get(p, "cgdo", 0.0),
            cgbo: get(p, "cgbo", 0.0),
            cj: get(p, "cj", 0.0),
            mj: get(p, "mj", 0.5),
            cjsw: get(p, "cjsw", 0.0),
            mjsw: get(p, "mjsw", if higher { 0.33 } else { 0.5 }),
            js: get(p, "js", 0.0),
            tox: get(p, "tox", if higher { 1e-7 } else { 0.0 }),
            conserved_charge: get(p, "capmod", 0.) == 1.,
            ld: get(p, "ld", 0.0),
            fc: get(p, "fc", 0.5),
            kf: get(p, "kf", 0.0),
            af: get(p, "af", 1.0),
            tnom: get(p, "tnom", f64::NAN),
            nsub: get(p, "nsub", 0.0),
            tpg: get(p, "tpg", 1.0),
            nss: get(p, "nss", 0.0),
            u0: get(p, "u0", get(p, "uo", 600.0)),
            given: [p.contains_key("vto") || p.contains_key("vt0"), p.contains_key("kp"), p.contains_key("gamma"), p.contains_key("phi")],
            gdsnoi: get(p, "gdsnoi", 1.0),
            nlev_given: p.contains_key("nlev"),
            short: MosShort {
                xj: get(p, "xj", 0.0),
                delta: get(p, "delta", 0.0),
                nfs: get(p, "nfs", 0.0),
                vmax: get(p, "vmax", 0.0),
                neff: get(p, "neff", 1.0),
                ucrit: get(p, "ucrit", 1e4),
                uexp: get(p, "uexp", 0.0),
                theta: get(p, "theta", 0.0),
                eta: get(p, "eta", 0.0),
                kappa: get(p, "kappa", 0.2),
                wd: get(p, "wd", 0.0),
                xw: get(p, "xw", 0.0),
                xl: get(p, "xl", 0.0),
                delvto: get(p, "delvto", get(p, "delvt0", 0.0)),
            },
        };
        // a sheet resistance stands in for a series resistance the card does not give (one square;
        // a device with `nrd`, `nrs` scales it)
        let rsh = get(p, "rsh", 0.0);
        if !p.contains_key("rd") {
            m.rd = rsh;
        }
        if !p.contains_key("rs") {
            m.rs = rsh;
        }
        (m.vto, m.kp, m.gamma, m.phi) = m.electrical(if m.tnom.is_nan() { 27.0 } else { m.tnom });
        m
    }

    /// `(vto, kp, gamma, phi)` at the nominal temperature `tnom` (Celsius):
    /// the card's values, and for those it does not give the ones SPICE
    /// level 1 derives from `tox`, `u0`, `nsub`, `tpg` and `nss` (ngspice,
    /// `mos1temp.c`): `kp = u0 cox`, `phi = 2 vt ln(nsub / ni)`, `gamma =
    /// sqrt(2 eps_si q nsub) / cox` and `vto = vfb + gamma sqrt(phi) + phi`
    /// (signed with the channel type), where the flat-band voltage `vfb`
    /// is the work-function difference of gate and substrate less `q nss /
    /// cox`. Without `tox` nothing is derived (levels 2 and 3 have a default,
    /// 100 nm). Level 3 takes the intrinsic concentration `ni` at `tnom`.
    pub fn electrical(&self, tnom: f64) -> (f64, f64, f64, f64) {
        let (mut vto, mut kp, mut gamma, mut phi) = (self.vto, self.kp, self.gamma, self.phi);
        let [has_vto, has_kp, has_gamma, has_phi] = self.given;
        if self.tox <= 0.0 {
            return (if has_vto { vto } else { 0.0 }, if has_kp { kp } else { 2e-5 }, if has_gamma { gamma } else { 0.0 }, if has_phi { phi } else { 0.6 });
        }
        let cox = EPS_OX / self.tox;
        if !has_kp {
            kp = self.u0 * 1e-4 * cox;
        }
        if self.nsub <= 0.0 {
            return (if has_vto { vto } else { 0.0 }, kp, if has_gamma { gamma } else { 0.0 }, if has_phi { phi } else { 0.6 });
        }
        let tk = tnom + 273.15;
        let n = self.nsub * 1e6;
        if !has_phi {
            phi = (2.0 * K_OVER_Q * tk * (n / self.intrinsic(tnom)).ln()).max(0.1);
        }
        if !has_gamma {
            gamma = (2.0 * EPS_SI * CHARGE * n).sqrt() / cox;
        }
        if !has_vto {
            let eg = silicon_gap(tk);
            let fermis = self.polarity * 0.5 * phi;
            let wkfng = if self.tpg != 0.0 { 3.25 + 0.5 * eg - self.polarity * self.tpg * 0.5 * eg } else { 3.2 };
            let vfb = wkfng - (3.25 + 0.5 * eg + fermis) - self.nss * 1e4 * CHARGE / cox;
            vto = vfb + self.polarity * (gamma * phi.sqrt() + phi);
        }
        (vto, kp, gamma, phi)
    }

    /// The intrinsic concentration of silicon (1/m^3) that the model has at
    /// the nominal temperature `tnom` (Celsius): SPICE's 1.45e10 /cm^3, in
    /// level 3 moved from 300 K to `tnom`.
    pub fn intrinsic(&self, tnom: f64) -> f64 {
        let t = tnom + 273.15;
        1.45e16 * if self.level == 3.0 { (t / 300.0).powf(1.5) * (0.5 * silicon_gap(t) * (1.0 / 300.0 - 1.0 / t) / K_OVER_Q).exp() } else { 1.0 }
    }
}

/// Parameters of the junction field-effect transistor (`njf`/`pjf`, SPICE
/// level 1 with the doping-tail parameter `b`) and of the MESFET (`nmf`/`pmf`,
/// level 1, the model of Statz et al.).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FetModel {
    /// +1 for an n-channel, -1 for a p-channel.
    pub polarity: f64,
    /// The MESFET of Statz et al. (else the JFET).
    pub mesfet: bool,
    pub vto: f64,
    pub beta: f64,
    pub lambda: f64,
    /// JFET: the doping-tail parameter (1: the square law). MESFET: the
    /// doping-tail extending parameter (1/V).
    pub b: f64,
    /// MESFET: the saturation-voltage parameter (1/V).
    pub alpha: f64,
    pub rd: f64,
    pub rs: f64,
    pub cgs: f64,
    pub cgd: f64,
    pub pb: f64,
    pub is: f64,
    pub n: f64,
    pub fc: f64,
    pub kf: f64,
    pub af: f64,
    /// Channel thermal noise: `None`, the form that is right at zero drain
    /// voltage and in saturation; 0 to 2, `(2/3) |gm|`; 3, ngspice's `nlev=3`.
    pub nlev: Option<u8>,
    pub gdsnoi: f64,
    pub tnom: Option<f64>,
    /// Threshold over temperature: `vtotc` (V/K) if given, else `-tcv`.
    pub tcv: f64,
    pub vtotc: Option<f64>,
    /// Gain over temperature: `1.01^(betatce dT)` if given, else `(T/Tnom)^bex`.
    pub bex: f64,
    pub betatce: Option<f64>,
    pub eg: f64,
    pub xti: Option<f64>,
}

pub const JFET_KEYS: &[&str] = &["vto", "vt0", "beta", "lambda", "b", "rd", "rs", "cgs", "cgd", "pb", "is", "n", "fc", "kf", "af", "nlev", "gdsnoi", "tnom", "tcv", "vtotc", "bex", "betatce", "eg", "xti", "level"];
pub const MESFET_KEYS: &[&str] = &["vto", "vt0", "beta", "lambda", "b", "alpha", "rd", "rs", "cgs", "cgd", "pb", "is", "fc", "kf", "af", "level"];

impl FetModel {
    /// From the parameters of a card of kind `njf`, `pjf`, `nmf` or `pmf`.
    pub fn from_params(p: &HashMap<String, f64>, kind: &str) -> FetModel {
        let mesfet = kind.ends_with("mf");
        FetModel {
            polarity: if kind.starts_with('n') { 1.0 } else { -1.0 },
            mesfet,
            vto: get(p, "vto", get(p, "vt0", -2.0)),
            beta: get(p, "beta", if mesfet { 2.5e-3 } else { 1e-4 }),
            lambda: get(p, "lambda", 0.0),
            b: get(p, "b", if mesfet { 0.3 } else { 1.0 }),
            alpha: get(p, "alpha", 2.0),
            rd: get(p, "rd", 0.0),
            rs: get(p, "rs", 0.0),
            cgs: get(p, "cgs", 0.0),
            cgd: get(p, "cgd", 0.0),
            pb: get(p, "pb", 1.0),
            is: get(p, "is", 1e-14),
            n: get(p, "n", 1.0),
            fc: get(p, "fc", 0.5).min(0.95),
            kf: get(p, "kf", 0.0),
            af: get(p, "af", 1.0),
            nlev: p.get("nlev").map(|x| *x as u8),
            gdsnoi: get(p, "gdsnoi", 1.0),
            tnom: p.get("tnom").copied(),
            tcv: get(p, "tcv", 0.0),
            vtotc: p.get("vtotc").copied(),
            bex: get(p, "bex", 0.0),
            betatce: p.get("betatce").copied(),
            eg: get(p, "eg", 1.11),
            xti: p.get("xti").copied(),
        }
    }
}

/// A switch, controlled by a voltage or (`Kind::CSwitch`: `vt` and `vh` in
/// amperes) by a current. A positive vh selects hysteresis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwitchModel {
    pub ron: f64,
    pub roff: f64,
    pub vt: f64,
    pub vh: f64,
}

pub const SWITCH_KEYS: &[&str] = &["ron", "roff", "vt", "vh"];
/// The model of a current-controlled switch: threshold and hysteresis currents.
pub const CSWITCH_KEYS: &[&str] = &["ron", "roff", "it", "ih"];
/// A capacitor model: capacitance per area and per perimeter, default and
/// lost dimensions, or the capacitance itself; temperature coefficients.
pub const CAPACITOR_KEYS: &[&str] = &["cj", "cjsw", "defw", "defl", "narrow", "short", "cap", "tc1", "tc2", "tnom"];
/// A resistor model (the semiconductor resistor of SPICE): sheet resistance,
/// default width and lost dimensions, or the resistance itself; temperature
/// coefficients.
pub const RESISTOR_KEYS: &[&str] = &["rsh", "defw", "narrow", "dw", "short", "dlr", "r", "res", "resistance", "tc1", "tc2", "tce", "tnom"];
/// Read but not modelled: the flicker noise of a resistor model and its voltage limit.
pub const RESISTOR_UNMODELLED: &[&str] = &["kf", "af", "lf", "wf", "ef", "bv_max"];

/// What the line of a resistor, capacitor or inductor says beyond its value.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Passive {
    /// Temperature coefficients of an element whose [`Kind`] has none (an
    /// inductor, a resistor written as a formula): the value carries `1 +
    /// tc1 dT + tc2 dT^2`.
    #[serde(default)]
    pub tc1: f64,
    #[serde(default)]
    pub tc2: f64,
    /// Exponential temperature coefficient of a resistor (`tce`, per cent
    /// per kelvin): the value carries `1.01^(tce dT)` instead of the
    /// polynomial.
    #[serde(default)]
    pub tce: Option<f64>,
    /// The element's own temperature (`temp=`, degrees C).
    #[serde(default)]
    pub temp: Option<f64>,
    /// Its temperature above the circuit's (`dtemp=`, kelvin), when `temp`
    /// is not given.
    #[serde(default)]
    pub dtemp: f64,
    /// The nominal temperature of its model (degrees C), when it has one
    /// that says so.
    #[serde(default)]
    pub tnom: Option<f64>,
    /// `noisy=0` (or `noise=0`): a resistor without thermal noise.
    #[serde(default)]
    pub noiseless: bool,
    /// `ac=`: the resistance in the small-signal analyses (ohm).
    #[serde(default)]
    pub ac: Option<f64>,
    /// What `m=` and `scale=` make of the resistance on the line, when they
    /// change it: a sweep of the resistor gives the value on the line.
    #[serde(default)]
    pub share: Option<f64>,
}

impl Passive {
    /// The temperature of the element (degrees C) and the factor its value
    /// carries there, in a circuit at `temp` with the nominal temperature
    /// `tnom`; `tc1` and `tc2` are the coefficients of the element's kind.
    pub fn at(&self, temp: f64, tnom: f64, tc1: f64, tc2: f64) -> (f64, f64) {
        let t = self.temp.unwrap_or(temp + self.dtemp);
        let dt = t - self.tnom.unwrap_or(tnom);
        let (tc1, tc2) = (tc1 + self.tc1, tc2 + self.tc2);
        (t, self.tce.map_or(1.0 + tc1 * dt + tc2 * dt * dt, |tce| 1.01f64.powf(tce * dt)))
    }
}

impl SwitchModel {
    pub fn from_params(p: &HashMap<String, f64>) -> SwitchModel {
        SwitchModel { ron: get(p, "ron", 1.0), roff: get(p, "roff", 1e12), vt: get(p, "vt", 0.0), vh: get(p, "vh", 0.0) }
    }

    /// The model of a current-controlled switch (`it`, `ih`).
    pub fn from_current_params(p: &HashMap<String, f64>) -> SwitchModel {
        SwitchModel { ron: get(p, "ron", 1.0), roff: get(p, "roff", 1e12), vt: get(p, "it", 0.0), vh: get(p, "ih", 0.0) }
    }
}

/// What a behavioural source sets between its terminals.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum BMode {
    /// `V = ...`: the voltage from `p` to `n`.
    Voltage,
    /// `I = ...`: the current from `p` through the source to `n`.
    Current,
    /// `Q = ...`: the charge of a nonlinear capacitor between `p` and `n`
    /// (its current is the time derivative, taken by the integrator).
    Charge,
    /// The derivative in time of the formula, for the other formulas of the
    /// circuit: it is the current of this element (`i(name)`), which stands
    /// between no nodes. With `backward` it is taken from the values of the
    /// formula alone (`ddt()`), else by the rule of the integrator, as the
    /// current of a capacitor is.
    Derivative { backward: bool },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Kind {
    /// A compact model from an OSDI library (compiled from Verilog-A).
    Osdi(crate::osdi::Device),
    Resistor { a: Node, b: Node, r: f64, tc1: f64, tc2: f64 },
    Capacitor {
        a: Node,
        b: Node,
        c: f64,
        ic: Option<f64>,
        /// Temperature coefficients, first and second order.
        #[serde(default)]
        tc1: f64,
        #[serde(default)]
        tc2: f64,
    },
    Inductor { a: Node, b: Node, l: f64, ic: Option<f64> },
    /// Coupling of two inductors (device indices) with coefficient `k`.
    Mutual { l1: usize, l2: usize, k: f64 },
    Vsource { p: Node, n: Node, src: Source },
    Isource { p: Node, n: Node, src: Source },
    Vcvs { p: Node, n: Node, cp: Node, cn: Node, gain: f64 },
    Vccs { p: Node, n: Node, cp: Node, cn: Node, gm: f64 },
    /// Controlled by the current through a voltage source (device index).
    Cccs { p: Node, n: Node, ctrl: usize, gain: f64 },
    Ccvs { p: Node, n: Node, ctrl: usize, r: f64 },
    Diode { a: Node, k: Node, model: DiodeModel, area: f64, #[serde(default)] optical: Option<Node> },
    Bjt { c: Node, b: Node, e: Node, s: Node, model: BjtModel, area: f64 },
    /// A JFET or a MESFET (`area`: the area factor times the multiplier).
    Fet { d: Node, g: Node, s: Node, model: FetModel, area: f64 },
    CryoEkv { nodes: [Node; 4], card: Box<crate::models::cryo_ekv::Card>, scale: f64 },
    Mosfet { d: Node, g: Node, s: Node, b: Node, model: MosModel, w: f64, l: f64, ad: f64, as_: f64, pd: f64, ps: f64, m: f64 },
    Switch { p: Node, n: Node, cp: Node, cn: Node, model: SwitchModel, #[serde(default)] initially_on: bool },
    /// A switch controlled by the current through a voltage source (device
    /// index): `vt` and `vh` of its model are the threshold current and the
    /// hysteresis current.
    CSwitch { p: Node, n: Node, ctrl: usize, model: SwitchModel, #[serde(default)] initially_on: bool },
    /// A source given by a formula of voltages, currents and time (`B`
    /// elements, `E` and `G` sources with `value =`, `POLY` and `TABLE`).
    Behav { p: Node, n: Node, mode: BMode, prog: Program },
    /// An ideal (lossless) transmission line between two ports: its
    /// characteristic impedance and its delay.
    Tline { p1: Node, n1: Node, p2: Node, n2: Node, z0: f64, td: f64 },
    /// A uniform line with losses, of one conductor or of several that are
    /// coupled: the pairs of nodes of the near ends, then those of the far
    /// ends; the matrices of the resistance, the inductance, the conductance
    /// and the capacitance per length (row-major), and the length.
    Line { ports: Vec<(Node, Node)>, r: Vec<f64>, l: Vec<f64>, g: Vec<f64>, c: Vec<f64>, len: f64 },
    /// A linear N-port given by its S-parameters over frequency (a
    /// Touchstone file). The small-signal analyses use the table itself;
    /// the operating point and the transient analysis use `model`, the
    /// delays and rational functions fitted to it.
    Nport { ports: Vec<(Node, Node)>, net: Network, model: Delayed },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Device {
    pub name: String,
    pub kind: Kind,
    /// What the line of a resistor, capacitor or inductor says beyond its
    /// value. A behavioural current source that has it is a resistor
    /// written as a formula of voltages or currents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passive: Option<Passive>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub enum SweepKind {
    Lin,
    Dec,
    Oct,
}

/// A sweep of the value of a source, of a resistor (`r1`), or of the
/// temperature (`temp`, degrees C).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DcSweep {
    pub source: String,
    pub start: f64,
    pub stop: f64,
    pub step: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Analysis {
    TranNoiseMoment { step:f64,stop:f64,low:f64,high:f64,out:Node,reference:Node,seeds:Vec<u64>,source:Option<String>,common_draws:bool },
    TranNoise(crate::transient_noise::TransientNoise),
    PhaseNoise(crate::periodic::PssOptions,Vec<f64>,crate::periodic::PhaseMethod),
    Conversion(crate::periodic::PssOptions,crate::conversion::Conversion),
    Pss(crate::periodic::PssOptions),
    Hb(crate::harmonic::HbOptions),
    Op,
    Dc { sweeps: Vec<DcSweep> },
    Ac { kind: SweepKind, points: usize, fstart: f64, fstop: f64 },
    Tran { tstep: f64, tstop: f64, tstart: f64, tmax: Option<f64>, uic: bool },
    Noise { out: Node, reference: Node, input: String, kind: SweepKind, points: usize, fstart: f64, fstop: f64 },
    Tf { out: Node, reference: Node, input: String },
    /// `.tf` with a current for its output: that through the element `branch`,
    /// a voltage source or another element whose current is an unknown.
    TfCurrent { branch: String, input: String },
    /// Sensitivities of an output (`.sens`) to the parameters of the
    /// elements: a sum of unknowns by name (`v(node)`, `i(device)`) with
    /// their factors, at the operating point or over an AC sweep.
    Sens { output: Vec<(String, f64)>, ac: Option<(SweepKind, usize, f64, f64)> },
    /// S-parameters between the RF ports of the circuit (`.sp`), with
    /// `noise` also the noise parameters of a two-port.
    Sp { kind: SweepKind, points: usize, fstart: f64, fstop: f64, #[serde(default)] noise: bool },
    /// Poles and zeros of the transfer function from a source to an output (`.pz`).
    Pz { out: Node, reference: Node, input: String },
}

/// An RF port: a voltage source written with `portnum`. It stands for a
/// source behind its reference resistance `z0`, in every analysis.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Port {
    /// Number of the port, from 1.
    pub num: usize,
    pub p: Node,
    pub n: Node,
    pub z0: f64,
    /// Name of the voltage source.
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Options {
    /// Circuit temperature (Celsius).
    pub temp: f64,
    /// Temperature at which model parameters were measured (Celsius).
    pub tnom: f64,
    pub gmin: f64,
    pub reltol: f64,
    pub abstol: f64,
    pub vntol: f64,
    pub chgtol: f64,
    pub trtol: f64,
    /// Newton iterations of a DC solution.
    pub itl1: usize,
    /// Newton iterations of a point of a DC sweep that starts from the one
    /// before, and of a step of gmin stepping, source stepping and the
    /// pseudo-transient.
    #[serde(default = "itl2")]
    pub itl2: usize,
    /// Gmin stepping: 0 none, 1 (default) with steps that follow the
    /// iterations, more than 1 that many decades (SPICE3).
    #[serde(default = "adaptive")]
    pub gminsteps: usize,
    /// Source stepping: 0 none, 1 (default) with steps that follow the
    /// iterations, more than 1 that many equal steps (SPICE3).
    #[serde(default = "adaptive")]
    pub srcsteps: usize,
    /// Newton iterations of a transient step.
    pub itl4: usize,
    /// `trap` (default) or `gear` (second order backward differences).
    pub method: String,
    /// The factorisation of the circuit matrix: `auto` (default: the
    /// recorded program, or faer's supernodal LU for a mesh), `program`,
    /// `general` or `supernodal`.
    #[serde(default)]
    pub solver: crate::sparse::Method,
}

fn itl2() -> usize {
    50
}

fn adaptive() -> usize {
    1
}

impl Default for Options {
    fn default() -> Self {
        Options { temp: 27.0, tnom: 27.0, gmin: 1e-12, reltol: 1e-3, abstol: 1e-12, vntol: 1e-6, chgtol: 1e-14, trtol: 7.0, itl1: 100, itl2: itl2(), gminsteps: 1, srcsteps: 1, itl4: 10, method: "trap".into(), solver: Default::default() }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Circuit {
    pub title: String,
    /// Node names; index 0 is ground.
    pub nodes: Vec<String>,
    pub devices: Vec<Device>,
    pub analyses: Vec<Analysis>,
    pub options: Options,
    /// Initial node voltages (`.ic`).
    pub ics: Vec<(Node, f64)>,
    /// Starting guesses of the operating point (`.nodeset`).
    pub nodesets: Vec<(Node, f64)>,
    /// Outputs asked for by `.print`, `.plot`, `.save`, `.probe`.
    pub outputs: Vec<String>,
    /// The signals of the `.save` lines: what a transient keeps, instead of
    /// everything.
    #[serde(default)]
    pub saves: Vec<String>,
    /// RF ports (voltage sources with `portnum`), for `.sp`.
    pub ports: Vec<Port>,
    /// What `.measure` and `.four` ask for (not written with the circuit).
    #[serde(skip)]
    pub statements: std::sync::Arc<crate::measure::Statements>,
    /// The values for which `.step` lines and a `.temp` line with several
    /// temperatures ask the analyses to be run ([`crate::step`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<crate::step::Step>,
    /// Values of this circuit are expressions of its temperature
    /// (`temper`), evaluated at the temperature of the options: at another
    /// one the netlist has to be read again.
    #[serde(default)]
    pub uses_temper: bool,
    /// `nodes` and `devices` by name (a netlist of a hundred thousand nodes
    /// names each of them several times).
    #[serde(skip)]
    node_names: Names,
    #[serde(skip)]
    device_names: Names,
    /// What the parser could not honour.
    pub warnings: Vec<String>,
}

impl Circuit {
    pub fn new(title: &str) -> Circuit {
        Circuit { title: title.into(), nodes: vec!["0".into()], ..Default::default() }
    }
    /// The index of a node, created on first use. `0` and `gnd` are ground.
    pub fn node(&mut self, name: &str) -> Node {
        let n = name.to_ascii_lowercase();
        if n == "0" || n == "gnd" || n == "gnd!" {
            return 0;
        }
        self.node_names.follow(&self.nodes, |x| x);
        if let Some(i) = self.node_names.at.get(&n) {
            return *i;
        }
        self.nodes.push(n);
        self.node_names.follow(&self.nodes, |x| x);
        self.nodes.len() - 1
    }
    pub fn find_node(&self, name: &str) -> Option<Node> {
        let n = name.to_ascii_lowercase();
        if n == "0" || n == "gnd" || n == "gnd!" {
            return Some(0);
        }
        self.node_names.find(&self.nodes, |x| x, &n)
    }
    pub fn find_device(&self, name: &str) -> Option<usize> {
        self.device_names.find(&self.devices, |d| &d.name, &name.to_ascii_lowercase())
    }
    pub fn add(&mut self, name: &str, kind: Kind) -> usize {
        self.devices.push(Device { name: name.to_ascii_lowercase(), kind, passive: None });
        self.device_names.follow(&self.devices, |d| &d.name);
        self.devices.len() - 1
    }
}

/// The names of a list that only grows, by position. Of two entries with the
/// same name the first one is found, as a walk through the list would.
#[derive(Clone, Debug, Default)]
struct Names {
    at: HashMap<String, usize>,
    /// How many entries of the list are in `at`.
    seen: usize,
}

impl Names {
    /// Takes in what the list has gained since the last call.
    fn follow<T>(&mut self, list: &[T], name: impl Fn(&T) -> &String) {
        if self.seen > list.len() {
            *self = Names::default();
        }
        for (i, x) in list.iter().enumerate().skip(self.seen) {
            self.at.entry(name(x).clone()).or_insert(i);
        }
        self.seen = list.len();
    }
    /// The position of a name; a list this index has not followed to its end
    /// (one that was read from a file, or changed from outside) is walked.
    fn find<T>(&self, list: &[T], name: impl Fn(&T) -> &String, wanted: &str) -> Option<usize> {
        if self.seen == list.len() {
            return self.at.get(wanted).copied();
        }
        list.iter().position(|x| name(x) == wanted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_found_as_a_walk_would_find_them() {
        let mut c = Circuit::new("names");
        assert_eq!((c.node("A"), c.node("b"), c.node("a"), c.node("GND"), c.node("0")), (1, 2, 1, 0, 0));
        assert_eq!((c.find_node("B"), c.find_node("c"), c.find_node("gnd!")), (Some(2), None, Some(0)));
        let r = |c: &mut Circuit, name: &str| c.add(name, Kind::Resistor { a: 1, b: 0, r: 1.0, tc1: 0.0, tc2: 0.0 });
        assert_eq!((r(&mut c, "R1"), r(&mut c, "r2"), r(&mut c, "r1")), (0, 1, 2));
        // the first of two elements with one name, in upper or lower case
        assert_eq!((c.find_device("r1"), c.find_device("R2"), c.find_device("r3")), (Some(0), Some(1), None));
        // a list that was changed from outside is walked, and followed again at the next addition
        c.nodes.push("late".into());
        c.devices.swap(0, 1);
        c.devices.truncate(2);
        assert_eq!((c.find_node("late"), c.find_device("r2"), c.find_device("r1")), (Some(3), Some(0), Some(1)));
        assert_eq!((c.node("late"), c.node("new")), (3, 4));
        // a copy that went through a file has no index: it answers the same
        let d: Circuit = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!((d.find_node("new"), d.find_device("r1"), d.find_node("none")), (Some(4), Some(1), None));
    }

    #[test]
    fn waveforms() {
        let p = Waveform::Pulse { v1: 0.0, v2: 5.0, td: 1e-9, tr: 1e-9, tf: 2e-9, pw: 3e-9, per: 10e-9, np: 0.0 };
        assert_eq!(p.at(0.0), 0.0);
        assert!((p.at(1.5e-9) - 2.5).abs() < 1e-9);
        assert_eq!(p.at(3e-9), 5.0);
        assert!((p.at(6e-9) - 2.5).abs() < 1e-9);
        assert_eq!(p.at(9e-9), 0.0);
        assert!((p.at(11.5e-9) - 2.5).abs() < 1e-9);
        let b = p.breakpoints(12e-9);
        assert!(b.contains(&1e-9) && b.iter().any(|t| (t - 11e-9).abs() < 1e-18));
        let s = Waveform::Sin { vo: 1.0, va: 2.0, freq: 1e3, td: 0.0, theta: 0.0, phase: 0.0 };
        assert!((s.at(0.25e-3) - 3.0).abs() < 1e-12);
        let w = Waveform::Pwl { points: vec![(0.0, 0.0), (1.0, 2.0), (3.0, 2.0), (4.0, 0.0)] };
        assert_eq!(w.at(0.5), 1.0);
        assert_eq!(w.at(2.0), 2.0);
        assert_eq!(w.at(5.0), 0.0);
        let e = Waveform::Exp { v1: 0.0, v2: 1.0, td1: 0.0, tau1: 1.0, td2: 100.0, tau2: 1.0 };
        assert!((e.at(1.0) - (1.0 - (-1.0f64).exp())).abs() < 1e-12);
    }

    #[test]
    fn mos_parameters_from_the_process() {
        let mut p = HashMap::new();
        p.insert("tox".to_string(), 10e-9);
        p.insert("u0".to_string(), 400.0);
        p.insert("nsub".to_string(), 1e17);
        let m = MosModel::from_params(&p, true);
        let cox = EPS_OX / 10e-9;
        assert!((m.kp - 0.04 * cox).abs() < 1e-12);
        assert!(m.phi > 0.7 && m.phi < 0.9, "{}", m.phi);
        assert!(m.gamma > 0.4 && m.gamma < 0.7, "{}", m.gamma);
    }
}
