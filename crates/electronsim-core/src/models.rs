//! Device physics: the currents, charges and their derivatives of the
//! semiconductor models, and the voltage limiting that keeps Newton's
//! method from overflowing their exponentials.
//!
//! Every function here is plain arithmetic on numbers (no circuit, no
//! matrix), written so that the same expressions run in the GPU kernels.

pub mod cryo_ekv;
pub mod mos_levels;

use crate::dual::Dual;
use mos_levels::Channel;
use crate::circuit::{BjtModel, CHARGE, DiodeModel, EPS_OX, FetModel, K_OVER_Q, MosModel, silicon_gap};

/// Largest exponent passed to `exp`.
pub const MAX_EXP: f64 = 709.0;

/// Limit the change of a junction voltage per Newton iteration (SPICE
/// `pnjlim`). Returns the limited voltage and whether it was limited.
#[inline]
pub fn pnjlim(vnew: f64, vold: f64, vt: f64, vcrit: f64) -> (f64, bool) {
    if vnew > vcrit && (vnew - vold).abs() > 2.0 * vt {
        if vold > 0.0 {
            let arg = 1.0 + (vnew - vold) / vt;
            if arg > 0.0 { (vold + vt * arg.ln(), true) } else { (vcrit, true) }
        } else {
            (vt * (vnew / vt).ln(), true)
        }
    } else {
        (vnew, false)
    }
}

/// Limit the change of a gate voltage per iteration (SPICE `fetlim`).
#[inline]
pub fn fetlim(mut vnew: f64, vold: f64, vto: f64) -> f64 {
    let vtsthi = (2.0 * (vold - vto)).abs() + 2.0;
    let vtstlo = vtsthi / 2.0 + 2.0;
    let vtox = vto + 3.5;
    let delv = vnew - vold;
    if vold >= vto {
        if vold >= vtox {
            if delv <= 0.0 {
                if vnew >= vtox {
                    if -delv > vtstlo {
                        vnew = vold - vtstlo;
                    }
                } else {
                    vnew = vnew.max(vto + 2.0);
                }
            } else if delv >= vtsthi {
                vnew = vold + vtsthi;
            }
        } else if delv <= 0.0 {
            vnew = vnew.max(vto - 0.5);
        } else {
            vnew = vnew.min(vto + 4.0);
        }
    } else if delv <= 0.0 {
        if -delv > vtsthi {
            vnew = vold - vtsthi;
        }
    } else {
        let vtemp = vto + 0.5;
        if vnew <= vtemp {
            if delv > vtstlo {
                vnew = vold + vtstlo;
            }
        } else {
            vnew = vtemp;
        }
    }
    vnew
}

/// Limit the change of a drain-source voltage per iteration (SPICE `limvds`).
#[inline]
pub fn limvds(mut vnew: f64, vold: f64) -> f64 {
    if vold >= 3.5 {
        if vnew > vold {
            vnew = vnew.min(3.0 * vold + 2.0);
        } else if vnew < 3.5 {
            vnew = vnew.max(2.0);
        }
    } else if vnew > vold {
        vnew = vnew.min(4.0);
    } else {
        vnew = vnew.max(-0.5);
    }
    vnew
}

/// Critical voltage of a junction for `pnjlim`.
#[inline]
pub fn vcrit(is: f64, vte: f64) -> f64 {
    vte * (vte / (std::f64::consts::SQRT_2 * is)).ln()
}

/// Thermal voltage at a temperature in Celsius.
#[inline]
pub fn thermal_voltage(temp_c: f64) -> f64 {
    K_OVER_Q * (temp_c + 273.15)
}

/// Saturation current scaled from the nominal to the device temperature:
/// `is (T/Tnom)^(xti/n) exp((T/Tnom - 1) eg / (n vt))`.
pub fn is_at(is: f64, temp_c: f64, tnom_c: f64, eg: f64, xti: f64, n: f64) -> f64 {
    let (t, tn) = (temp_c + 273.15, tnom_c + 273.15);
    if (t - tn).abs() < 1e-9 {
        return is;
    }
    let ratio = t / tn;
    is * (ratio.powf(xti / n) * ((ratio - 1.0) * eg / (n * K_OVER_Q * t)).exp())
}

/// The least saturation current that is kept as it is.
const LEAST_SATURATION: f64 = 1e-280;
/// The saturation current that stands for one below it (A).
const HELD_SATURATION: f64 = 1e-30;

/// A saturation current as `(is, lift)`, the current of its junction being
/// `is (exp(v / vte - lift) - 1)`. `is` is the current itself, and `lift`
/// zero, as long as it is in the range of a double. Below about 10 K that
/// of silicon is not (1e-5617 A at 1 K for a diode of 1e-14 A), while the
/// current it stands for is: `vte (ln I - ln Is)` tends to the energy gap.
/// Such a junction is given a current far below any other in a circuit, and
/// its exponential is moved so that it passes through the same points.
/// `is`: the current as computed, `ln_is`: its logarithm.
fn held(is: f64, ln_is: impl FnOnce() -> f64) -> (f64, f64) {
    if is >= LEAST_SATURATION {
        return (is, 0.0);
    }
    let ln_is = ln_is();
    // (a junction without a saturation current has none)
    if ln_is.is_finite() { (HELD_SATURATION, HELD_SATURATION.ln() - ln_is) } else { (is, 0.0) }
}

/// [`is_at`] as a saturation current and its lift (see [`held`]).
fn saturation_at(is: f64, temp_c: f64, tnom_c: f64, eg: f64, xti: f64, n: f64) -> (f64, f64) {
    let (t, tn) = (temp_c + 273.15, tnom_c + 273.15);
    held(is_at(is, temp_c, tnom_c, eg, xti, n), || is.ln() + xti / n * (t / tn).ln() + (t / tn - 1.0) * eg / (n * K_OVER_Q * t))
}

/// [`pnjlim`] for a junction whose exponential is moved by `from` volts
/// (see [`held`]), `vcrit` counted from there.
#[inline]
pub fn pnjlim_from(from: f64, vnew: f64, vold: f64, vt: f64, vcrit: f64) -> (f64, bool) {
    if from == 0.0 {
        return pnjlim(vnew, vold, vt, vcrit);
    }
    let (v, limited) = pnjlim(vnew - from, vold - from, vt, vcrit);
    if limited { (v + from, true) } else { (vnew, false) }
}

/// The temperature (K) at which SPICE's junction formulas are anchored.
const REFTEMP: f64 = 300.15;

/// The term `pbfact = -2 vt (1.5 ln(T / 300.15) + q arg)` of SPICE's
/// built-in potentials at `t` kelvin, with `q arg = -eg(T) / (2 vt) +
/// 1.1150877 / (2 vt(300.15))`.
fn pbfact(t: f64) -> f64 {
    pbfact_of(t, silicon_gap(t))
}

/// [`pbfact`] with the energy gap `eg` (eV) at `t` given.
fn pbfact_of(t: f64, eg: f64) -> f64 {
    let vt = K_OVER_Q * t;
    -2.0 * vt * (1.5 * (t / REFTEMP).ln() - eg / (2.0 * vt) + 1.1150877 / (2.0 * K_OVER_Q * REFTEMP))
}

/// A potential that follows the energy gap (a junction's built-in
/// potential, the surface potential of a MOSFET) at `t` kelvin, from its
/// value at `tnom`: `pb(T) = (T / Tnom) (pb - pbfact(Tnom)) + pbfact(T)`.
pub fn potential_at(pb: f64, t: f64, tnom: f64) -> f64 {
    if (t - tnom).abs() < 1e-9 {
        return pb;
    }
    t / tnom * (pb - pbfact(tnom)) + pbfact(t)
}

/// Built-in potential of a junction at `t` kelvin and the factor on its
/// zero-bias capacitance, from the potential `pb` and the grading `mj` at
/// `tnom` (SPICE: the capacitance carries `1 + mj (4e-4 (T - 300.15) -
/// (pb(T) - pb0) / pb0)`, with `pb0` the potential referred to 300.15 K).
pub fn junction_at(pb: f64, mj: f64, t: f64, tnom: f64) -> (f64, f64) {
    junction_with_gap(pb, mj, t, tnom, silicon_gap(t), silicon_gap(tnom))
}

/// [`junction_at`] with the energy gaps (eV) at `t` and at `tnom` given.
pub fn junction_with_gap(pb: f64, mj: f64, t: f64, tnom: f64, eg: f64, egnom: f64) -> (f64, f64) {
    if (t - tnom).abs() < 1e-9 {
        return (pb, 1.0);
    }
    let pbo = (pb - pbfact_of(tnom, egnom)) * REFTEMP / tnom;
    let pbt = t / REFTEMP * pbo + pbfact_of(t, eg);
    let factor = |temp: f64, p: f64| 1.0 + mj * (4e-4 * (temp - REFTEMP) - (p - pbo) / pbo);
    (pbt, factor(t, pbt) / factor(tnom, pb))
}

/// Current and conductance of a p-n junction with saturation current `is`
/// and emission voltage `vte = n vt` (without gmin).
#[inline]
pub fn junction(v: f64, is: f64, vte: f64) -> (f64, f64) {
    if v >= -3.0 * vte {
        let e = (v / vte).min(MAX_EXP).exp();
        (is * (e - 1.0), is * e / vte)
    } else {
        // reverse: a smooth tail instead of exp underflow
        let mut arg = 3.0 * vte / (v * std::f64::consts::E);
        arg = arg * arg * arg;
        (-is * (1.0 + arg), is * 3.0 * arg / v)
    }
}

/// Charge and capacitance of a depletion region: zero-bias capacitance
/// `cj0`, built-in potential `vj`, grading `m`, forward coefficient `fc`.
#[inline]
pub fn depletion(v: f64, cj0: f64, vj: f64, m: f64, fc: f64) -> (f64, f64) {
    if cj0 == 0.0 {
        return (0.0, 0.0);
    }
    if v < fc * vj {
        let arg = 1.0 - v / vj;
        let sarg = arg.powf(-m);
        (vj * cj0 * (1.0 - arg * sarg) / (1.0 - m), cj0 * sarg)
    } else {
        let f1 = vj * (1.0 - (1.0 - fc).powf(1.0 - m)) / (1.0 - m);
        let f2 = (1.0 - fc).powf(1.0 + m);
        let f3 = 1.0 - fc * (1.0 + m);
        let fcv = fc * vj;
        (cj0 * f1 + cj0 / f2 * (f3 * (v - fcv) + m / (2.0 * vj) * (v * v - fcv * fcv)), cj0 / f2 * (f3 + m * v / vj))
    }
}

/// A diode prepared for a temperature and an area: the equations of the
/// level-1 diode of SPICE as ngspice has them. The bottom of the junction and
/// its side wall each have an exponential (the side wall its own emission
/// coefficient when the model gives one); recombination in the depletion
/// region adds a current with the factor of the depletion width; high
/// injection bends the current at the knee currents; and the breakdown is
/// placed so that the current at the breakdown voltage is the one the model
/// names.
#[derive(Clone, Debug)]
pub struct DiodeOp {
    pub(crate) dark_curve: Vec<[f64;2]>,
    capacitance_curve: Vec<[f64;2]>,
    pub is: f64,
    /// By how much its exponential is moved (see [`held`]), and those of the side wall and of the recombination.
    pub lift: f64,
    pub liftsw: f64,
    pub liftr: f64,
    pub vte: f64,
    pub vcrit: f64,
    /// Where the exponential starts that `vcrit` and `vlim` belong to (0 but at a few kelvin).
    pub vfrom: f64,
    pub cjo: f64,
    pub vj: f64,
    pub m: f64,
    pub fc: f64,
    pub tt: f64,
    /// Breakdown voltage as the model gives it (0: none).
    pub bv: f64,
    /// Series conductance (0: none).
    pub gs: f64,
    pub kf: f64,
    pub af: f64,
    /// The side wall of the junction (0: none): saturation current and its
    /// `n kT/q`, zero-bias capacitance, potential, grading, `fcs`.
    pub isw: f64,
    pub vtesw: f64,
    pub cjsw: f64,
    pub php: f64,
    pub mjsw: f64,
    pub fcs: f64,
    /// `n kT/q` of the steeper of the two exponentials: the limit of a
    /// voltage step follows it.
    pub vlim: f64,
    /// The junction voltage the search for the operating point starts from.
    pub v0: f64,
    /// Recombination: saturation current (0: none), `nr kT/q`, and the
    /// current it keeps below `-3 n kT/q`.
    pub isr: f64,
    pub vter: f64,
    pub rec_tail: f64,
    /// Knee currents, scaled (0: none).
    pub ik: f64,
    pub ikr: f64,
    /// The voltage the breakdown exponential starts from (matched to the
    /// breakdown current) and its `nbv kT/q`.
    pub bvt: f64,
    pub vtebrk: f64,
}

/// Value and slope of a nonempty, increasing table, held at its ends.
pub(crate) fn curve_value(table:&[[f64;2]], x:f64) -> (f64,f64) {
    let hi=table.partition_point(|p| p[0]<=x);
    if hi==0 {return (table[0][1],0.)}
    let [a,y]=table[hi-1];
    if hi==table.len() {return (y,0.)}
    let [b,z]=table[hi];
    let slope=(z-y)/(b-a);
    (y+slope*(x-a),slope)
}

impl DiodeOp {
    pub fn new(m: &DiodeModel, area: f64, temp: f64, tnom: f64) -> DiodeOp {
        let tn = if m.tnom.is_nan() { tnom } else { m.tnom };
        let vt = thermal_voltage(temp);
        // temperature coefficients of the card (ngspice, `diotemp.c`)
        let dt = temp - tn;
        let poly = |c1: f64, c2: f64| 1.0 + c1 * dt + c2 * dt * dt;
        let (tk, tnk) = (temp + 273.15, tn + 273.15);
        let grading = (m.m * poly(m.tm1, m.tm2)).min(0.9);
        // the energy gap of the card (`tlev=2`), or silicon's
        let gap = |t: f64| if m.tlev == 2.0 { m.eg - m.gap1 * t * t / (t + m.gap2) } else { silicon_gap(t) };
        let ((vj, cfac), (php, cfacsw)) = if m.tlevc == 0.0 {
            (junction_with_gap(m.vj, grading, tk, tnk, gap(tk), gap(tnk)), junction_with_gap(m.php, m.mjsw, tk, tnk, gap(tk), gap(tnk)))
        } else {
            ((m.vj - m.tpb * dt, 1.0 + m.cta * dt), (m.php - m.tphp * dt, 1.0 + m.ctp * dt))
        };
        let bv = if m.bv > 0.0 { if m.tlev == 0.0 { m.bv - m.tcv * dt } else { m.bv * (1.0 - m.tcv * dt) } } else { m.bv };
        let m = &DiodeModel { m: grading, vj, php, bv, cjo: m.cjo * cfac, cjsw: m.cjsw * cfacsw, tt: m.tt * poly(m.ttt1, m.ttt2), rs: m.rs * poly(m.trs1, m.trs2), ..m.clone() };
        // a saturation current at the device temperature: with the constant gap of the card, or
        // (`tlev=2`) with a gap that follows the temperature
        let sat = |is: f64, n: f64| {
            if m.tlev != 2.0 || dt.abs() < 1e-9 {
                return saturation_at(is, temp, tn, m.eg, m.xti, n);
            }
            let exponent = gap(tnk) / (n * K_OVER_Q * tnk) - gap(tk) / (n * vt) + m.xti / n * (tk / tnk).ln();
            held(is * exponent.exp(), || is.ln() + exponent)
        };
        let (is, lift) = sat(m.is, m.n);
        let is = is * area;
        let vte = m.n * vt;
        let ns = if m.ns.is_nan() { m.n } else { m.ns };
        let ((jsw, liftsw), vtesw) = (sat(m.jsw, ns), ns * vt);
        let isw = jsw * m.pj;
        let ((isr, liftr), vter) = (sat(m.isr, m.nr), m.nr * vt);
        let isr = isr * area;
        // the voltage where the current takes off, and the slope a step is limited by: those of the
        // exponential that gets there first (a side wall with a smaller emission coefficient than the bottom)
        let (mut vc, mut vlim, mut vfrom) = (f64::INFINITY, vte, 0.0);
        if is > 0.0 {
            (vc, vfrom) = (vcrit(is, vte), lift * vte);
        }
        if isw > 0.0 && vcrit(isw, vtesw) + liftsw * vtesw < vc + vfrom {
            (vc, vlim, vfrom) = (vcrit(isw, vtesw), vtesw, liftsw * vtesw);
        }
        if !vc.is_finite() {
            vc = 0.0;
        }
        // breakdown: the voltage from which the exponential runs, such that the current at the
        // breakdown voltage is the breakdown current (ngspice's fixed-point iteration)
        let vtebrk = if m.nbv.is_nan() { vte } else { m.nbv * vt };
        let total = is + isw;
        let mut bvt = m.bv;
        if m.bv > 0.0 && total > 0.0 {
            let cbv = m.mult * m.ibv;
            if cbv >= total * m.bv / vt {
                let mut x = m.bv - vtebrk * (1.0 + cbv / total).ln();
                for _ in 0..25 {
                    x = m.bv - vtebrk * (cbv / total + 1.0 - x / vt).ln();
                    let got = total * (((m.bv - x) / vtebrk).exp() - 1.0 + x / vt);
                    if (got - cbv).abs() <= 1e-3 * cbv {
                        break;
                    }
                }
                bvt = x;
            }
        }
        let scale = |points:&[[f64;2]]| points.iter().map(|&[v,y]| [v,y*area]).collect();
        let mut op = DiodeOp {
            dark_curve: scale(&m.dark_curve), capacitance_curve: scale(&m.capacitance_curve),
            is,
            lift,
            liftsw,
            liftr,
            vte,
            vcrit: vc,
            vfrom,
            cjo: m.cjo * area,
            vj: m.vj,
            m: m.m,
            fc: m.fc,
            tt: m.tt,
            bv: m.bv,
            gs: if m.rs > 0.0 { area / m.rs } else { 0.0 },
            kf: m.kf,
            af: m.af,
            isw,
            vtesw,
            cjsw: m.cjsw * m.pj,
            php: m.php,
            mjsw: m.mjsw,
            fcs: m.fcs,
            vlim,
            v0: if m.off { 0.0 } else { vc + vfrom },
            isr,
            vter,
            rec_tail: 0.0,
            ik: m.ik * area,
            ikr: m.ikr * area,
            bvt,
            vtebrk,
        };
        if isr > 0.0 {
            op.rec_tail = op.recombination(-3.0 * vte).0;
        }
        op
    }
    /// Recombination current and its conductance at `v`: the exponential
    /// with `nr`, times `((1 - v / vj)^2 + 0.005)^(m / 2)` for the width of
    /// the depletion region.
    #[inline]
    fn recombination(&self, v: f64) -> (f64, f64) {
        let e = (v / self.vter - self.liftr).min(MAX_EXP).exp();
        let (r, gr) = (self.isr * (e - 1.0), self.isr * e / self.vter);
        let u = 1.0 - v / self.vj;
        let t1 = u * u + 0.005;
        let f = t1.powf(self.m / 2.0);
        let df = -self.m * u / self.vj * t1.powf(self.m / 2.0 - 1.0);
        (r * f, gr * f + r * df)
    }
    /// The breakdown exponential of SPICE below `-3 n vt`: `-is exp(-(bvt +
    /// v) / (nbv vt))`.
    ///
    /// A broad breakdown (a large `nbv`) starts from a voltage `bvt` inside
    /// `-3 n vt`, where the exponential already exceeds the reverse
    /// saturation current by orders of magnitude: SPICE's current jumps
    /// there, and with it the stored diffusion charge. The jump is taken
    /// out over the next `3 n vt` (a cubic step, so that the current stays
    /// continuous and rising); beyond them the current is SPICE's, which is
    /// what a card's leakage below the breakdown voltage was fitted with.
    fn breakdown(&self, v:f64, is:f64, vte:f64) -> (f64,f64) {
        let exp=(-(self.bvt+v)/self.vtebrk).min(MAX_EXP).exp();
        let (mut i,mut g)=(-is*exp,is*exp/self.vtebrk);
        let knee=3.*vte;
        let s=2.+v/knee; // 1 at -3 n vt, 0 at -6 n vt
        if self.bvt<knee && s>0. {
            let jump=-is*((knee-self.bvt)/self.vtebrk).min(MAX_EXP).exp()-junction(-knee,is,vte).0;
            i-=jump*s*s*(3.-2.*s);
            g-=jump*6.*s*(1.-s)/knee;
        }
        (i,g)
    }
    /// Current and conductance at the junction voltage `v`, gmin included.
    #[inline]
    pub fn current(&self, v: f64, gmin: f64) -> (f64, f64) {
        if !self.dark_curve.is_empty() {
            let (i,g)=curve_value(&self.dark_curve,v);
            return (i+gmin*v,g+gmin);
        }
        let breaks = self.bv > 0.0 && v < -self.bvt;
        // the bottom of the junction
        let (mut i, mut g);
        if v >= -3.0 * self.vte {
            (i, g) = junction(v - self.lift * self.vte, self.is, self.vte);
            if self.isr > 0.0 {
                let (r, gr) = self.recombination(v);
                i += r;
                g += gr;
            }
            if self.ik > 0.0 && i > 1e-18 {
                // high injection: the current bends over at the knee current
                let s = (i / self.ik).sqrt();
                g = ((1.0 + s) * g - i * g / (2.0 * s * self.ik)) / (1.0 + 2.0 * s + i / self.ik);
                i /= 1.0 + s;
            }
        } else {
            if breaks {
                (i, g) = self.breakdown(v,self.is,self.vte);
            } else {
                (i, g) = junction(v, self.is, self.vte);
            }
            i += self.rec_tail;
            if self.ikr > 0.0 && i < -1e-18 {
                let s = (i / -self.ikr).sqrt();
                g = ((1.0 + s) * g + i * g / (2.0 * s * self.ikr)) / (1.0 + 2.0 * s - i / self.ikr);
                i /= 1.0 + s;
            }
        }
        // its side wall
        if self.isw > 0.0 {
            let (isw, gsw) = if breaks && v < -3.0 * self.vtesw {
                self.breakdown(v,self.isw,self.vtesw)
            } else {
                junction(v - self.liftsw * self.vtesw, self.isw, self.vtesw)
            };
            i += isw;
            g += gsw;
        }
        (i + gmin * v, g + gmin)
    }
    /// Charge and capacitance at `v` given the junction current and conductance.
    #[inline]
    pub fn charge(&self, v: f64, i: f64, g: f64) -> (f64, f64) {
        if let Some(&[start,first])=self.capacitance_curve.first() {
            // Integrate the same piecewise-linear C used by AC so dQ/dV=C in transient.
            let mut q=(v.min(start)-start)*first;
            for w in self.capacitance_curve.windows(2) {
                let ([a,ca],[b,cb])=(w[0],w[1]);
                if v<=a {break}
                let dx=v.min(b)-a;
                q+=dx*(ca+0.5*dx*(cb-ca)/(b-a));
            }
            let [end,last]=*self.capacitance_curve.last().unwrap();
            return (q+(v-end).max(0.)*last,curve_value(&self.capacitance_curve,v).0);
        }
        let (mut qd, mut cd) = depletion(v, self.cjo, self.vj, self.m, self.fc);
        if self.cjsw > 0.0 {
            let (qs, cs) = depletion(v, self.cjsw, self.php, self.mjsw, self.fcs);
            qd += qs;
            cd += cs;
        }
        (qd + self.tt * i, cd + self.tt * g)
    }
}

/// A bipolar transistor prepared for a temperature and an area.
#[derive(Clone, Debug)]
pub struct BjtOp {
    pub polarity: f64,
    pub is: f64,
    /// By how much the exponentials of `is`, `ise` and `isc` are moved (see [`held`]).
    pub lift: [f64; 3],
    pub vt: f64,
    pub vcrit: f64,
    pub m: BjtModel,
    pub ise: f64,
    pub isc: f64,
    pub bf: f64,
    pub br: f64,
    pub cje: f64,
    /// The base-collector capacitance at the internal base (the fraction `xcjc`).
    pub cjc: f64,
    /// The rest of it, between the external base and the internal collector.
    pub cjx: f64,
    pub cjs: f64,
    pub ikf: f64,
    pub ikr: f64,
    /// The current at which the transit time has risen half-way (`itf` of this area; 0: none).
    pub itf: f64,
    /// The saturation current of the substrate junction, by how much its exponential is moved, and its critical voltage.
    pub iss: f64,
    pub lift_sub: f64,
    pub vcrit_sub: f64,
    /// The delay of the transport current in the analyses over frequency (s).
    pub delay: f64,
    /// The base resistance at high current, how much it is higher without current (0: it does not depend on the
    /// current) and the base current at which half of that is left (0: it follows the base charge), of this area.
    pub rbm: f64,
    pub rbi: f64,
    pub irb: f64,
    /// The conductances of the series resistances (of the base: without current).
    pub gb: f64,
    pub ge: f64,
    pub gc: f64,
}

/// Currents and charges of the intrinsic transistor at `(vbe, vbc)` (in the
/// polarity-normalised frame) with their derivatives.
#[derive(Clone, Copy, Debug, Default)]
pub struct BjtEval {
    /// Transport current collector to emitter, and its derivatives.
    pub it: f64,
    pub dit_dvbe: f64,
    pub dit_dvbc: f64,
    /// Base-emitter and base-collector diode currents.
    pub ibe: f64,
    pub gpi: f64,
    pub ibc: f64,
    pub gmu: f64,
    /// Charges: base-emitter (depends on both voltages through the base
    /// charge), base-collector, and their derivatives.
    pub qbe: f64,
    pub cbe_dvbe: f64,
    pub cbe_dvbc: f64,
    pub qbc: f64,
    pub cbc: f64,
    /// The conductance of a base resistance that depends on the current (`BjtOp::rbi`), and its derivatives.
    pub gb: f64,
    pub dgb_dvbe: f64,
    pub dgb_dvbc: f64,
}

/// `3 (tan z - z) / (z tan^2 z)`, the part of the base resistance that current crowding leaves (1 at `z = 0`, 0 at
/// `pi / 2`), and its derivative.
pub(crate) fn crowded(z: f64) -> (f64, f64) {
    if z < 0.02 {
        let u = z * z;
        return (1.0 - u * (4.0 / 15.0 + u * 4.0 / 105.0), -z * (8.0 / 15.0 + u * 16.0 / 105.0));
    }
    // (the constants of SPICE's formula reach beyond pi / 2 by 5e-6)
    let z = z.min(std::f64::consts::FRAC_PI_2 - 1e-9);
    let t = z.tan();
    let f = 3.0 * (t - z) / (z * t * t);
    let dt = 1.0 + t * t;
    (f, 3.0 * (dt - 1.0) / (z * t * t) - f * (1.0 / z + 2.0 * dt / t))
}

impl BjtOp {
    pub fn new(m: &BjtModel, area: f64, temp: f64, tnom: f64) -> BjtOp {
        let tn = if m.tnom.is_nan() { tnom } else { m.tnom };
        let vt = thermal_voltage(temp);
        let [(is, lift), (ise, lifte), (isc, liftc)] = [(m.is, 1.0), (m.ise, m.ne), (m.isc, m.nc)].map(|(is, n)| saturation_at(is, temp, tn, m.eg, m.xti, n));
        // (the current of the substrate junction follows the temperature as `is`, whatever `ns` is)
        let (iss, lift_sub) = if m.iss > 0.0 { saturation_at(m.iss, temp, tn, m.eg, m.xti, 1.0) } else { (0.0, 0.0) };
        let iss = iss * area;
        let is = is * area;
        let rbm = if m.rbm.is_nan() { m.rb } else { m.rbm };
        let ratio = (temp + 273.15) / (tn + 273.15);
        let bfac = ratio.powf(m.xtb);
        // the junction potentials and their capacitances at the device temperature
        let at = |pb: f64, mj: f64| junction_at(pb, mj, temp + 273.15, tn + 273.15);
        let ((vje, fe), (vjc, fc), (vjs, fs)) = (at(m.vje, m.mje), at(m.vjc, m.mjc), at(m.vjs, m.mjs));
        let m = &BjtModel { vje, vjc, vjs, ..m.clone() };
        BjtOp {
            polarity: m.polarity,
            is,
            lift: [lift, lifte, liftc],
            vt,
            vcrit: vcrit(is, vt),
            ise: ise / bfac * area,
            isc: isc / bfac * area,
            bf: m.bf * bfac,
            br: m.br * bfac,
            cje: m.cje * area * fe,
            cjc: m.cjc * area * fc * m.xcjc,
            cjx: m.cjc * area * fc * (1.0 - m.xcjc),
            cjs: m.cjs * area * fs,
            ikf: m.ikf * area,
            ikr: m.ikr * area,
            itf: m.itf * area,
            iss,
            lift_sub,
            vcrit_sub: if iss > 0.0 { vcrit(iss, m.ns * vt) } else { 0.0 },
            delay: m.ptf.to_radians() * m.tf,
            rbm: rbm / area,
            rbi: if m.rb > 0.0 { (m.rb - rbm) / area } else { 0.0 },
            irb: m.irb * area,
            gb: if m.rb > 0.0 { area / m.rb } else { 0.0 },
            ge: if m.re > 0.0 { area / m.re } else { 0.0 },
            gc: if m.rc > 0.0 { area / m.rc } else { 0.0 },
            m: m.clone(),
        }
    }

    pub fn eval(&self, vbe: f64, vbc: f64, gmin: f64) -> BjtEval {
        let m = &self.m;
        let vt = self.vt;
        let [lift, lifte, liftc] = self.lift;
        let (cbe, gbe) = junction(vbe - lift * m.nf * vt, self.is, m.nf * vt);
        let (cbc, gbc) = junction(vbc - lift * m.nr * vt, self.is, m.nr * vt);
        let (cben, gben) = if self.ise > 0.0 { junction(vbe - lifte * m.ne * vt, self.ise, m.ne * vt) } else { (0.0, 0.0) };
        let (cbcn, gbcn) = if self.isc > 0.0 { junction(vbc - liftc * m.nc * vt, self.isc, m.nc * vt) } else { (0.0, 0.0) };
        // base charge
        let oavf = if m.vaf > 0.0 { 1.0 / m.vaf } else { 0.0 };
        let oavr = if m.var > 0.0 { 1.0 / m.var } else { 0.0 };
        let oik = if self.ikf > 0.0 { 1.0 / self.ikf } else { 0.0 };
        let oikr = if self.ikr > 0.0 { 1.0 / self.ikr } else { 0.0 };
        let q1 = 1.0 / (1.0 - oavf * vbc - oavr * vbe);
        let (qb, dqb_dvbe, dqb_dvbc) = if oik == 0.0 && oikr == 0.0 {
            (q1, q1 * q1 * oavr, q1 * q1 * oavf)
        } else {
            let q2 = oik * cbe + oikr * cbc;
            let arg = (1.0 + 4.0 * q2).max(0.0);
            // the root (or the power `nk`) and half its derivative in `q2`
            let (sq, s) = if m.nk == 0.5 {
                let sq = arg.sqrt();
                (sq, if sq > 0.0 { 1.0 / sq } else { 0.0 })
            } else {
                let sq = arg.powf(m.nk);
                (sq, if arg > 0.0 { 2.0 * m.nk * sq / arg } else { 0.0 })
            };
            let qb = q1 * (1.0 + sq) / 2.0;
            (qb, q1 * (qb * oavr + oik * gbe * s), q1 * (qb * oavf + oikr * gbc * s))
        };
        let it = (cbe - cbc) / qb;
        let mut e = BjtEval {
            it,
            dit_dvbe: (gbe - it * dqb_dvbe) / qb,
            dit_dvbc: (-gbc - it * dqb_dvbc) / qb,
            ibe: cbe / self.bf + cben + gmin * vbe,
            gpi: gbe / self.bf + gben + gmin,
            ibc: cbc / self.br + cbcn + gmin * vbc,
            gmu: gbc / self.br + gbcn + gmin,
            ..Default::default()
        };
        // the base resistance: less of it with the base charge, or with the crowding of the base current
        if self.rbi != 0.0 {
            let (part, d_dvbe, d_dvbc) = if self.irb == 0.0 {
                (1.0 / qb, -dqb_dvbe / (qb * qb), -dqb_dvbc / (qb * qb))
            } else {
                let x = (e.ibe + e.ibc) / self.irb;
                let given = x > 1e-9;
                let x = x.max(1e-9);
                let (root, low) = ((1.0 + 14.59025 * x).sqrt(), 2.4317 * x.sqrt());
                let z = (root - 1.0) / low;
                let (part, dpart) = crowded(z);
                let d = if given { dpart * (14.59025 / (2.0 * root * low) - z / (2.0 * x)) / self.irb } else { 0.0 };
                (part, d * e.gpi, d * e.gmu)
            };
            e.gb = 1.0 / (self.rbm + self.rbi * part);
            let d = -e.gb * e.gb * self.rbi;
            (e.dgb_dvbe, e.dgb_dvbc) = (d * d_dvbe, d * d_dvbc);
        }
        // charges: diffusion (transit times) and depletion
        let (qje, cje) = depletion(vbe, self.cje, m.vje, m.mje, m.fc);
        let (qjc, cjc) = depletion(vbc, self.cjc, m.vjc, m.mjc, m.fc);
        // The transit time rises with the current and with the base-collector voltage (SPICE's `xtf`, `itf`,
        // `vtf`): the stored charge is `tf (1 + x) If / qb`, `x = xtf (If / (If + itf))^2 exp(vbc / (1.44 vtf))`,
        // for a forward-biased emitter junction.
        let (mut x, mut dx_dvbe, mut x_dvbc) = (0.0, 0.0, 0.0);
        if m.xtf != 0.0 && vbe > 0.0 {
            let ovtf = if m.vtf != 0.0 { 1.0 / (1.44 * m.vtf) } else { 0.0 };
            x = m.xtf * (vbc * ovtf).exp();
            // (the derivative of `If x` in `If`, less 1)
            dx_dvbe = x;
            if self.itf != 0.0 {
                let part = cbe / (cbe + self.itf);
                x *= part * part;
                dx_dvbe = x * (3.0 - 2.0 * part);
            }
            x_dvbc = cbe * x * ovtf;
        }
        let stored = cbe * (1.0 + x) / qb;
        e.qbe = m.tf * stored + qje;
        e.cbe_dvbe = m.tf * (gbe * (1.0 + dx_dvbe) - stored * dqb_dvbe) / qb + cje;
        e.cbe_dvbc = m.tf * (x_dvbc - stored * dqb_dvbc) / qb;
        e.qbc = m.tr * cbc + qjc;
        e.cbc = m.tr * gbc + cjc;
        e
    }

    /// The current of the substrate junction at the voltage `v` across it, and its derivative.
    pub fn substrate(&self, v: f64, gmin: f64) -> (f64, f64) {
        let vt = self.m.ns * self.vt;
        let (i, g) = junction(v - self.lift_sub * vt, self.iss, vt);
        (i + gmin * v, g + gmin)
    }

    /// The sign of the voltage of the substrate junction, seen from the substrate: that of the transistor for a
    /// vertical one (the junction is at the collector), the other one for a lateral one (at the base).
    pub fn substrate_sign(&self) -> f64 {
        self.polarity * self.m.subs
    }
}

/// A JFET or a MESFET at its temperature and area. Voltages are in the frame
/// of the channel type (those of a p-channel are reversed by the caller).
#[derive(Clone, Debug)]
pub struct FetOp {
    pub m: FetModel,
    pub polarity: f64,
    pub vto: f64,
    pub beta: f64,
    /// Saturation current of each gate junction and its emission voltage `n vt`.
    pub is: f64,
    pub vte: f64,
    pub vcrit: f64,
    /// Where the exponential of the gate junctions starts (0 but at a few kelvin, see [`held`]).
    pub vfrom: f64,
    pub cgs: f64,
    pub cgd: f64,
    pub pb: f64,
    /// JFET: the slope of the doping tail, `(1 - b) / (pb - vto)`.
    pub bfac: f64,
    pub gd: f64,
    pub gs: f64,
}

/// Currents, conductances and gate charges of a FET at one bias.
#[derive(Clone, Copy, Debug, Default)]
pub struct FetEval {
    /// Channel current from drain to source and its derivatives in `vgs` (at
    /// constant `vds`) and in `vds`.
    pub id: f64,
    pub gm: f64,
    pub gds: f64,
    pub igs: f64,
    pub ggs: f64,
    pub igd: f64,
    pub ggd: f64,
    /// Gate-source and gate-drain charges (JFET) and capacitances.
    pub qgs: f64,
    pub cgs: f64,
    pub qgd: f64,
    pub cgd: f64,
    /// MESFET: the derivatives of `cgs` and `cgd` in `(vgs, vgd)`.
    pub slopes: [[f64; 2]; 2],
    /// Conductance of the channel's thermal noise (times `4 k T`).
    pub noise: f64,
}

impl FetOp {
    pub fn new(m: &FetModel, area: f64, temp: f64, tnom: f64) -> FetOp {
        let (t, tn) = (temp + 273.15, m.tnom.unwrap_or(tnom) + 273.15);
        let (gd, gs) = (if m.rd > 0.0 { area / m.rd } else { 0.0 }, if m.rs > 0.0 { area / m.rs } else { 0.0 });
        let mut op = FetOp { m: m.clone(), polarity: m.polarity, vto: m.vto, beta: m.beta * area, is: m.is * area, vte: K_OVER_Q * REFTEMP, vcrit: 0.0, vfrom: 0.0, cgs: m.cgs * area, cgd: m.cgd * area, pb: m.pb, bfac: 0.0, gd, gs };
        if m.mesfet {
            // (the MESFET of SPICE does not follow the temperature: its junctions are at 300.15 K)
            op.vcrit = op.vte * (op.vte / (std::f64::consts::SQRT_2 * m.is)).ln();
            return op;
        }
        let vt = K_OVER_Q * t;
        let ratio = t / tn - 1.0;
        op.vte = m.n * vt;
        let (is, lift) = held(m.is * (ratio * m.eg / op.vte).exp() * m.xti.map_or(1.0, |x| (ratio + 1.0).powf(x)),
            || m.is.ln() + ratio * m.eg / op.vte + m.xti.unwrap_or(0.0) * (ratio + 1.0).ln());
        op.is = is * area;
        op.vfrom = lift * op.vte;
        op.vcrit = vt * (vt / (std::f64::consts::SQRT_2 * is)).ln();
        let (pb, factor) = junction_at(m.pb, 0.5, t, tn);
        op.pb = pb;
        op.cgs *= factor;
        op.cgd *= factor;
        op.vto = m.vto + m.vtotc.unwrap_or(-m.tcv) * (t - tn);
        op.beta *= match m.betatce {
            Some(c) => 1.01f64.powf(c * (t - tn)),
            None => (t / tn).powf(m.bex),
        };
        op.bfac = (1.0 - m.b) / (m.pb - m.vto);
        op
    }

    /// Channel current for `vds >= 0` and its derivatives in the gate voltage and in `vds`.
    fn channel(&self, vg: f64, vds: f64) -> (f64, f64, f64) {
        let m = &self.m;
        let vgst = vg - self.vto;
        if vgst <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let betap = self.beta * (1.0 + m.lambda * vds);
        if m.mesfet {
            // Statz et al.: beta vgst^2 / (1 + b vgst), times 1 - (1 - alpha vds / 3)^3 below the knee
            let denom = 1.0 + m.b * vgst;
            let (sat, gm) = (vgst * vgst / denom, vgst * (1.0 + denom) / (denom * denom));
            if vds >= 3.0 / m.alpha {
                return (betap * sat, betap * gm, m.lambda * self.beta * sat);
            }
            let a = 1.0 - m.alpha * vds / 3.0;
            let knee = 1.0 - a * a * a;
            return (betap * sat * knee, betap * gm * knee, self.beta * sat * (m.alpha * a * a * (1.0 + m.lambda * vds) + knee * m.lambda));
        }
        // Shichman and Hodges with the doping tail of Parker and Skellern (`b = 1`: the square law)
        if vgst >= vds {
            let apart = 2.0 * m.b + 3.0 * self.bfac * (vgst - vds);
            let cpart = vds * (vds * (self.bfac * vds - m.b) + vgst * apart);
            (betap * cpart, betap * vds * (apart + 3.0 * self.bfac * vgst), betap * (vgst - vds) * apart + self.beta * m.lambda * cpart)
        } else {
            let tail = vgst * self.bfac;
            let cpart = vgst * vgst * (m.b + tail);
            (betap * cpart, betap * vgst * (2.0 * m.b + 3.0 * tail), m.lambda * self.beta * cpart)
        }
    }

    /// The device at gate-source and gate-drain voltages (`gmin` across each junction).
    pub fn eval(&self, vgs: f64, vgd: f64, gmin: f64) -> FetEval {
        let m = &self.m;
        let mut e = FetEval::default();
        let (i, g) = junction(vgs - self.vfrom, self.is, self.vte);
        (e.igs, e.ggs) = (i + gmin * vgs, g + gmin);
        let (i, g) = junction(vgd - self.vfrom, self.is, self.vte);
        (e.igd, e.ggd) = (i + gmin * vgd, g + gmin);
        // the channel is symmetric: with the drain below the source the two change places
        let vds = vgs - vgd;
        let (current, gate, drain) = if vds >= 0.0 { self.channel(vgs, vds) } else { self.channel(vgd, -vds) };
        (e.id, e.gm, e.gds) = if vds >= 0.0 { (current, gate, drain) } else { (-current, -gate, gate + drain) };
        // Thermal noise of the channel, in the frame of the conducting direction.
        let vgst = vgs.max(vgd) - self.vto;
        e.noise = match m.nlev {
            // ngspice's nlev = 3 (its `beta` is half the square-law gain factor of a JFET)
            Some(3) if vgst > 0.0 => {
                let a = if vgst >= vds.abs() { 1.0 - vds.abs() / vgst } else { 0.0 };
                2.0 / 3.0 * self.beta * vgst * (1.0 + a + a * a) / (1.0 + a) * m.gdsnoi
            }
            Some(3) => 0.0,
            Some(_) => 2.0 / 3.0 * gate,
            // (2/3) gm in saturation and the channel conductance at zero drain voltage (Nyquist); between
            // them as in a long channel, where the factor on the conductance is (2/3) (1 + 2 a) / (1 + a)
            // with a = gch / (gm + gch). The output conductance of `lambda` is no channel conductance.
            None => {
                let gch = (drain - m.lambda * current / (1.0 + m.lambda * vds.abs())).max(0.0);
                let a = if gate + gch > 0.0 { gch / (gate + gch) } else { 0.0 };
                2.0 / 3.0 * (gate + gch * (1.0 + 2.0 * a) / (1.0 + a))
            }
        };
        if m.mesfet {
            let c = self.statz(Dual::var(vgs, 0), Dual::var(vgd, 1));
            ([e.cgs, e.cgd], e.slopes) = (c.map(|c| c.v), c.map(|c| c.d));
        } else {
            (e.qgs, e.cgs) = depletion(vgs, self.cgs, self.pb, 0.5, m.fc);
            (e.qgd, e.cgd) = depletion(vgd, self.cgd, self.pb, 0.5, m.fc);
        }
        e
    }

    /// Gate-source and gate-drain capacitances of the MESFET (Statz et al.): the derivatives of one gate
    /// charge, a depletion charge on the larger of the two voltages and `cgd` times the smaller one, with
    /// smooth changes of side (over `1 / alpha`) and at the threshold (over 0.2 V).
    fn statz(&self, vgs: Dual<2>, vgd: Dual<2>) -> [Dual<2>; 2] {
        let (width, vmax) = (1.0 / self.m.alpha, 0.5);
        let root = ((vgs - vgd) * (vgs - vgd) + width * width).sqrt();
        let upper = (vgs + vgd + root) * 0.5;
        let above = ((upper - self.vto) * (upper - self.vto) + 0.04).sqrt();
        let v = (upper + self.vto + above) * 0.5;
        let v = if v.v < vmax { v } else { Dual::c(vmax) };
        let depletion = ((upper - self.vto) / above + 1.0) / (-v / self.pb + 1.0).sqrt() * (0.5 * self.cgs);
        let side = (vgs - vgd) / root;
        let (source, drain) = ((side + 1.0) * 0.5, (-side + 1.0) * 0.5);
        [depletion * source + drain * self.cgd, depletion * drain + source * self.cgd]
    }
}

/// A MOSFET prepared for a geometry and a temperature (levels 1, 2 and 3).
#[derive(Clone, Debug, PartialEq)]
pub struct MosOp {
    pub nlev:u8,
    width:f64,
    mult:f64,
    pub polarity: f64,
    pub beta: f64,
    pub vto: f64,
    pub gamma: f64,
    pub phi: f64,
    pub lambda: f64,
    /// `vto - polarity gamma sqrt(phi)` in the normalised frame.
    pub vbi: f64,
    pub vt: f64,
    /// Total oxide capacitance `cox W Leff` (0 without `tox`).
    pub cox: f64,
    pub conserved_charge: bool,
    pub cgso: f64,
    pub cgdo: f64,
    pub cgbo: f64,
    pub isd: f64,
    pub iss: f64,
    /// Where the exponential of the bulk junctions starts (0 but at a few kelvin, see [`held`]).
    pub vfrom: f64,
    pub cbd: f64,
    pub cbs: f64,
    pub cbdsw: f64,
    pub cbssw: f64,
    pub pb: f64,
    pub mj: f64,
    pub mjsw: f64,
    pub fc: f64,
    pub gd: f64,
    pub gs: f64,
    pub kf: f64,
    pub af: f64,
    pub leff: f64,
    pub coxa: f64,
    /// Factor on the channel thermal noise of `nlev=3`.
    pub gdsnoi: f64,
    /// The card names its noise selector.
    pub nlev_given: bool,
    /// The channel of level 2 or 3 (`None`: level 1).
    pub levels: Option<Box<mos_levels::Levels>>,
}

/// Drain current of the channel (normalised frame, drain to source) and its
/// derivatives with respect to `vgs`, `vds` and `vbs`, for either sign of `vds`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MosEval {
    pub ids: f64,
    pub gm: f64,
    pub gds: f64,
    pub gmbs: f64,
    /// Threshold and saturation voltage of the mode in use.
    pub von: f64,
    pub vdsat: f64,
    /// Their derivatives in `(vgs, vds, vbs)`.
    pub dvon: [f64; 3],
    pub dvdsat: [f64; 3],
    /// Its gate overdrive and its bulk voltage (against the conducting source).
    pub vgst: f64,
    pub vbs: f64,
    /// True when source and drain are exchanged (`vds < 0`).
    pub reversed: bool,
}

impl MosOp {
    /// Whether its gate stores a charge.
    pub fn has_gate_capacitance(&self) -> bool {
        [self.cox, self.cgso, self.cgdo, self.cgbo].iter().any(|c| *c != 0.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(m: &MosModel, w: f64, l: f64, ad: f64, as_: f64, pd: f64, ps: f64, mult: f64, temp: f64, tnom: f64) -> MosOp {
        let tn = if m.tnom.is_nan() { tnom } else { m.tnom };
        let vt = thermal_voltage(temp);
        let (tk, tnk) = (temp + 273.15, tn + 273.15);
        let ratio = tk / tnk;
        // (what the masks add and the width that is lost are parameters of level 3)
        let width = w - 2.0 * m.short.wd;
        let (w, l) = (width + m.short.xw, l + m.short.xl);
        let leff = (l - 2.0 * m.ld).max(1e-12);
        let (vto, kp, gamma, phi) = m.electrical(tn);
        let vto = vto + m.short.delvto;
        let kp = kp / (ratio * ratio.sqrt());
        let coxa = if m.tox > 0.0 { EPS_OX / m.tox } else { 0.0 };
        // SPICE level 1 over temperature (ngspice, `mos1temp.c`): the surface potential follows the
        // energy gap as a junction potential does, and the threshold moves with half the change of
        // the gap (signed with the channel type) and half that of the surface potential
        let tphi = potential_at(phi, tk, tnk);
        let shift = if (tk - tnk).abs() < 1e-9 { 0.0 } else { m.polarity * 0.5 * (silicon_gap(tnk) - silicon_gap(tk)) + 0.5 * (tphi - phi) };
        let vbi = vto * m.polarity - gamma * phi.sqrt() + shift;
        // the junctions: saturation current with the gap, potential and capacitances as SPICE's junctions
        let leak = if (tk - tnk).abs() < 1e-9 { 0.0 } else { -silicon_gap(tk) / vt + silicon_gap(tnk) / (K_OVER_Q * tnk) };
        let (leak, lift) = held(leak.exp(), || leak);
        let sat = |area: f64| if m.js > 0.0 && area > 0.0 { m.js * area } else { m.is } * leak;
        let (pb, cfac) = junction_at(m.pb, m.mj, tk, tnk);
        let cfacsw = junction_at(m.pb, m.mjsw, tk, tnk).1;
        MosOp {
            polarity: m.polarity,
            beta: kp * w / leff * mult, nlev:m.nlev, width, mult,
            vto: (vbi + gamma * tphi.sqrt()) * m.polarity,
            gamma,
            phi: tphi,
            lambda: m.lambda,
            vbi,
            vt,
            conserved_charge: m.conserved_charge,
            cox: coxa * w * leff * mult,
            cgso: m.cgso * w * mult,
            cgdo: m.cgdo * w * mult,
            cgbo: m.cgbo * leff * mult,
            isd: sat(ad) * mult,
            iss: sat(as_) * mult,
            vfrom: lift * vt,
            cbd: if m.cbd > 0.0 { m.cbd } else { m.cj * ad } * mult * cfac,
            cbs: if m.cbs > 0.0 { m.cbs } else { m.cj * as_ } * mult * cfac,
            cbdsw: m.cjsw * pd * mult * cfacsw,
            cbssw: m.cjsw * ps * mult * cfacsw,
            pb,
            mj: m.mj,
            mjsw: m.mjsw,
            fc: m.fc,
            gd: if m.rd > 0.0 { mult / m.rd } else { 0.0 },
            gs: if m.rs > 0.0 { mult / m.rs } else { 0.0 },
            kf: m.kf,
            af: m.af,
            leff,
            coxa,
            gdsnoi: m.gdsnoi,
            nlev_given: m.nlev_given,
            levels: (m.level != 1.0).then(|| Box::new(mos_levels::Levels::new(m, w, leff, vt, ratio, pb))),
        }
    }

    /// Channel noise conductance and flicker PSD at 1 Hz with its frequency exponent.
    ///
    /// Thermal noise: selectors 0 to 2 give SPICE's `(2/3) |gm|`, which is
    /// right in saturation and vanishes with the drain voltage, where the
    /// channel is a conductance `gds` in equilibrium. Selector 3 is
    /// ngspice's `(2/3) beta vov (1 + a + a^2) / (1 + a)` with `a = 1 -
    /// |vds| / vdsat` (0 in saturation): the conductance `beta vov` at zero
    /// drain voltage, and `(2/3) beta vov` in saturation, which is `(2/3)
    /// gm` less the channel-length modulation. A card without a selector
    /// gets that expression with the `beta (1 + lambda |vds|)` of the drain
    /// current: `gds` at zero drain voltage and `(2/3) gm` in saturation.
    ///
    /// Levels 2 and 3 have the same selectors (ngspice, `mos2noi.c`,
    /// `mos3noi.c`: the overdrive `vgs - von` in the place of `vov`). Without
    /// one, the noise is `(2/3) (gm + g (1 + 2 a) / (1 + a))` with `a = g /
    /// (gm + g)`, where `g` is the channel conductance `gds` less the part
    /// `|vds| / vdsat` of its value at `vdsat`, and none in saturation: the
    /// same two limits, and between them the long-channel law of level 1.
    pub fn channel_noise(&self, ev:&MosEval, vd:f64) -> (f64,f64,f64) {
        let thermal=if self.nlev<3 {2./3.*ev.gm.abs()} else if self.levels.is_some() && !self.nlev_given {
            let gm=ev.gm.abs();
            let gds=if ev.reversed {ev.gds+ev.gm+ev.gmbs} else {ev.gds};
            let end=self.forward(ev.vgst+ev.von,ev.vdsat,ev.vbs).id.d[1];
            let g=if vd.abs()<ev.vdsat {(gds-end*vd.abs()/ev.vdsat).max(0.)} else {0.};
            let a=if gm+g>0. {g/(gm+g)} else {0.};
            2./3.*(gm+g*(1.+2.*a)/(1.+a))
        } else if ev.vgst>0. && ev.vdsat>0. {
            let alpha=(1.-vd.abs()/ev.vdsat).max(0.);
            let beta=if self.nlev_given {self.beta} else {self.beta*(1.+self.lambda*vd.abs())};
            (2./3.)*beta*ev.vgst*(1.+alpha+alpha*alpha)/(1.+alpha)*self.gdsnoi
        } else {0.};
        let cox=if self.coxa>0. {self.coxa} else {EPS_OX/1e-7};
        let (flicker,exponent)=if self.nlev<2 {
            let width=if self.nlev==0 {self.leff} else {self.width};
            (self.mult*self.kf*(ev.ids.abs()/self.mult).powf(self.af)/(width*self.leff*cox),1.)
        } else {
            (self.kf*ev.gm.powi(2)/(self.mult*self.width*self.leff*cox),self.af)
        };
        (thermal,flicker,exponent)
    }

    /// Channel current, threshold and saturation voltage in the normalised
    /// frame for `vds >= 0`, with their derivatives in `(vgs, vds, vbs)`.
    #[inline]
    fn forward(&self, vgs: f64, vds: f64, vbs: f64) -> Channel {
        if let Some(levels) = &self.levels {
            return levels.channel(self.beta, self.vbi, self.gamma, self.phi, vgs, vds, vbs);
        }
        // sqrt(phi - vbs), continued linearly for a forward-biased bulk
        let (sarg, dsarg) = if vbs <= 0.0 {
            let s = (self.phi - vbs).sqrt();
            (s, -0.5 / s)
        } else {
            let s = self.phi.sqrt();
            let v = s - vbs / (2.0 * s);
            if v > 0.0 { (v, -0.5 / s) } else { (0.0, 0.0) }
        };
        let von = self.vbi + self.gamma * sarg;
        let vgst = vgs - von;
        // d ids / d vbs = gm * (-d von / d vbs)
        let arg = -self.gamma * dsarg;
        let von = Dual { v: von, d: [0.0, 0.0, -arg] };
        if vgst <= 0.0 {
            return Channel { id: Dual::c(0.0), von, vdsat: Dual::c(0.0) };
        }
        let vdsat = Dual { v: vgst, d: [1.0, 0.0, arg] };
        let betap = self.beta * (1.0 + self.lambda * vds);
        if vgst <= vds {
            let ids = betap * vgst * vgst * 0.5;
            let gm = betap * vgst;
            Channel { id: Dual { v: ids, d: [gm, self.lambda * self.beta * vgst * vgst * 0.5, gm * arg] }, von, vdsat }
        } else {
            let ids = betap * vds * (vgst - 0.5 * vds);
            let gm = betap * vds;
            Channel { id: Dual { v: ids, d: [gm, betap * (vgst - vds) + self.lambda * self.beta * vds * (vgst - 0.5 * vds), gm * arg] }, von, vdsat }
        }
    }

    /// Channel current drain to source and its derivatives with respect to
    /// `(vgs, vds, vbs)` in the normalised frame, for either sign of `vds`.
    pub fn eval(&self, vgs: f64, vds: f64, vbs: f64) -> MosEval {
        if vds >= 0.0 {
            let Channel { id, von, vdsat } = self.forward(vgs, vds, vbs);
            let [gm, gds, gmbs] = id.d;
            MosEval { ids: id.v, gm, gds, gmbs, von: von.v, vdsat: vdsat.v, dvon: von.d, dvdsat: vdsat.d, vgst: vgs - von.v, vbs, reversed: false }
        } else {
            // source and drain exchanged: i(d->s) = -f(vgd, -vds, vbd)
            let Channel { id, von, vdsat } = self.forward(vgs - vds, -vds, vbs - vds);
            let turn = |[g, d, b]: [f64; 3]| [g, -(g + d + b), b];
            let [gm, gds, gmbs] = turn(id.d);
            MosEval { ids: -id.v, gm: -gm, gds: -gds, gmbs: -gmbs, von: von.v, vdsat: vdsat.v, dvon: turn(von.d), dvdsat: turn(vdsat.d), vgst: vgs - vds - von.v, vbs: vbs - vds, reversed: true }
        }
    }

    /// Quasistatic terminal charges (gate, drain, bulk) in the polarity-normalised
    /// frame. Linear Ward-Dutton partition assigns the channel charge to drain
    /// and source. Source charge is the negative sum of the three returned here.
    pub fn terminal_charges(&self, vg:f64, vd:f64, vb:f64) -> [Dual<3>;3] {
        let (g,d,b)=(Dual::var(vg,0),Dual::var(vd,1),Dual::var(vb,2));
        let zero=Dual::c(0.);
        let (gate,drain,bulk)=if vd>=0. {(g,d,b)} else {(g-d,-d,b-d)};
        let root=if bulk.v<=0. { (Dual::c(self.phi)-bulk).sqrt() } else {
            let root=Dual::c(self.phi.sqrt())-bulk/(2.*self.phi.sqrt());
            if root.v>0. {root} else {zero}
        };
        let over=gate-self.vbi-root*self.gamma;
        let (inversion,qd,depletion)=if over.v>0. {
            let r=if drain.v<over.v {(over-drain)/over} else {zero};
            // Integrate the gradual-channel sheet charge and its first moment.
            let den=r+1.;
            let total=over*(r*r+r+1.)/den*(2./3.);
            let end=over*(((r*3.+6.)*r+4.)*r+2.)/(den*den)*(2./15.);
            (total,if vd>=0. {end} else {total-end},root*self.gamma)
        } else {
            let drop=over+root*(root+self.gamma);
            let depletion=if drop.v<=0. {drop} else {
                ((drop+self.gamma.powi(2)/4.).sqrt()-self.gamma/2.)*self.gamma
            };
            (zero,zero,depletion)
        };
        let qgd=(g-d)*self.cgdo;
        let qgb=(g-b)*self.cgbo;
        [(inversion+depletion)*self.cox+g*self.cgso+qgd+qgb,
         -qd*self.cox-qgd,-depletion*self.cox-qgb]
    }

    /// Half the Meyer gate capacitances `[cgs, cgd, cgb]` at the bias of `ev`
    /// with their derivatives in `(vgs, vds, vbs)`: the caller sums two of
    /// them (now and the previous time point) for the trapezoidal average.
    pub fn gate_capacitances(&self, vgs: f64, vds: f64, ev: &MosEval) -> [Dual<3>; 3] {
        let (g, d) = (Dual::var(vgs, 0), Dual::var(vds, 1));
        let (von, vdsat) = (Dual { v: ev.von, d: ev.dvon }, Dual { v: ev.vdsat, d: ev.dvdsat });
        if !ev.reversed {
            self.meyer(g - von, d, vdsat)
        } else {
            let [s, d, b] = self.meyer(g - d - von, -d, vdsat);
            [d, s, b]
        }
    }

    /// Half the Meyer gate capacitances `[cgs, cgd, cgb]` for the gate
    /// overdrive `vgst = vgs - von`, `vds >= 0` and saturation voltage
    /// `vdsat` (ngspice's `DEVqmeyer`).
    ///
    /// The gate-channel capacitance (which rises from half the surface
    /// potential below the threshold to `2/3 cox` at it) is divided
    /// between source and drain by the same weights below the threshold as
    /// above it, so that the two are equal at `vds = 0` and continuous at
    /// the threshold; the saturation voltage in the weights is at least
    /// 25 mV.
    fn meyer(&self, vgst: Dual<3>, vds: Dual<3>, vdsat: Dual<3>) -> [Dual<3>; 3] {
        let cox = self.cox;
        let phi = self.phi;
        let none = Dual::c(0.0);
        let vdsat = if vdsat.v < 0.025 { Dual::c(0.025) } else { vdsat };
        // half the gate-channel capacitance `c` (of a saturated channel) to the source and to the drain
        let divide = |c: Dual<3>| {
            if vdsat.v <= vds.v {
                (c, none)
            } else {
                let vddif = vdsat * 2.0 - vds;
                let (source, drain) = ((vdsat - vds) / vddif, vdsat / vddif);
                (c * (-(source * source) + 1.0), c * (-(drain * drain) + 1.0))
            }
        };
        if vgst.v <= -phi {
            [none, none, Dual::c(cox / 2.0)]
        } else if vgst.v <= -phi / 2.0 {
            [none, none, vgst * (-cox / (2.0 * phi))]
        } else if vgst.v <= 0.0 {
            let (cgs, cgd) = divide(vgst * (cox / (1.5 * phi)) + cox / 3.0);
            [cgs, cgd, vgst * (-cox / (2.0 * phi))]
        } else {
            let (cgs, cgd) = divide(Dual::c(cox / 3.0));
            [cgs, cgd, none]
        }
    }

    /// Bulk junction current and conductance (bulk to source or drain).
    #[inline]
    pub fn bulk_diode(&self, v: f64, is: f64, gmin: f64) -> (f64, f64) {
        if v <= -3.0 * self.vt {
            (gmin * v - is, gmin)
        } else {
            let e = ((v - self.vfrom) / self.vt).min(MAX_EXP).exp();
            (is * (e - 1.0) + gmin * v, is * e / self.vt + gmin)
        }
    }

    /// Bulk junction charge and capacitance: bottom and sidewall.
    #[inline]
    pub fn bulk_charge(&self, v: f64, cb: f64, cbsw: f64) -> (f64, f64) {
        let (q1, c1) = depletion(v, cb, self.pb, self.mj, self.fc);
        let (q2, c2) = depletion(v, cbsw, self.pb, self.mjsw, self.fc);
        (q1 + q2, c1 + c2)
    }
}

/// Shot-noise density `2 q I` (A^2/Hz).
#[inline]
pub fn shot(i: f64) -> f64 {
    2.0 * CHARGE * i.abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn fd(f: impl Fn(f64) -> f64, x: f64) -> f64 {
        let h = 1e-6 * x.abs().max(1.0);
        (f(x + h) - f(x - h)) / (2.0 * h)
    }

    #[test]
    fn junction_and_depletion_derivatives() {
        let d = DiodeOp::new(&DiodeModel::from_params(&[("is", 1e-14), ("n", 1.2), ("cjo", 2e-12), ("tt", 5e-9), ("bv", 6.0)].iter().map(|(k, v)| (k.to_string(), *v)).collect()), 1.0, 27.0, 27.0);
        for v in [-7.0, -2.0, -0.05, 0.2, 0.55, 0.7, 0.9] {
            let (i, g) = d.current(v, 1e-12);
            let gf = fd(|x| d.current(x, 1e-12).0, v);
            assert!((g - gf).abs() < 1e-5 * g.abs().max(1e-12), "g at {v}: {g} vs {gf}");
            let (_, c) = d.charge(v, i, g);
            let cf = fd(
                |x| {
                    let (i, g) = d.current(x, 1e-12);
                    d.charge(x, i, g).0
                },
                v,
            );
            assert!((c - cf).abs() < 1e-5 * c.abs().max(1e-15), "c at {v}: {c} vs {cf}");
        }
        // 0.6 V at 27 C: i = is (exp(v / (n vt)) - 1)
        let vt = thermal_voltage(27.0);
        assert!((d.current(0.6, 0.0).0 - 1e-14 * ((0.6 / (1.2 * vt)).exp() - 1.0)).abs() < 1e-18);
    }

    #[test]
    fn a_broad_breakdown_tail_preserves_charge_across_the_reverse_junction() {
        let p=[("is",2e-19),("bv",12.),("ibv",3e-7),("nbv",49.),("tt",7e-7)]
            .into_iter().map(|(k,v)|(k.to_owned(),v)).collect();
        let op=DiodeOp::new(&DiodeModel::from_params(&p),1.,27.,27.);
        let knee=-3.*op.vte;
        let left=op.current(knee-1e-10,0.);
        let right=op.current(knee+1e-10,0.);
        assert!((left.0-right.0).abs()<1e-19);
        assert!((op.charge(knee,left.0,left.1).0-op.charge(knee,right.0,right.1).0).abs()<1e-25);
        assert!((op.current(-12.,0.).0/(-3e-7)-1.).abs()<1e-3);
        assert!((op.current(-1.,0.).1/fd(|v|op.current(v,0.).0,-1.)-1.).abs()<1e-6);
    }

    #[test]
    fn bjt_derivatives() {
        let p: HashMap<String, f64> = [("is", 1e-15), ("bf", 120.0), ("br", 2.0), ("vaf", 60.0), ("var", 20.0), ("ikf", 0.05), ("ikr", 0.01), ("ise", 1e-13), ("ne", 1.6), ("isc", 1e-12), ("cje", 1e-12), ("cjc", 0.5e-12), ("tf", 0.3e-9), ("tr", 10e-9)]
            .iter()
            .map(|(k, v)| (k.to_string(), *v))
            .collect();
        let q = BjtOp::new(&BjtModel::from_params(&p, true), 1.0, 27.0, 27.0);
        for (vbe, vbc) in [(0.65, -3.0), (0.75, 0.3), (0.4, 0.6), (-1.0, -2.0), (0.8, 0.75)] {
            let e = q.eval(vbe, vbc, 0.0);
            let check = |name: &str, got: f64, f: &dyn Fn(f64) -> f64, x: f64| {
                let want = fd(f, x);
                assert!((got - want).abs() < 2e-5 * want.abs().max(1e-14), "{name} at ({vbe}, {vbc}): {got} vs {want}");
            };
            check("dit/dvbe", e.dit_dvbe, &|x| q.eval(x, vbc, 0.0).it, vbe);
            check("dit/dvbc", e.dit_dvbc, &|x| q.eval(vbe, x, 0.0).it, vbc);
            check("gpi", e.gpi, &|x| q.eval(x, vbc, 0.0).ibe, vbe);
            check("gmu", e.gmu, &|x| q.eval(vbe, x, 0.0).ibc, vbc);
            check("dqbe/dvbe", e.cbe_dvbe, &|x| q.eval(x, vbc, 0.0).qbe, vbe);
            check("dqbe/dvbc", e.cbe_dvbc, &|x| q.eval(vbe, x, 0.0).qbe, vbc);
            check("cbc", e.cbc, &|x| q.eval(vbe, x, 0.0).qbc, vbc);
        }
        // forward active: collector current over base current near bf at low injection
        let e = q.eval(0.6, -2.0, 0.0);
        let beta = (e.it - e.ibc) / (e.ibe + e.ibc);
        assert!(beta > 20.0 && beta < 130.0, "{beta}"); // the leakage ise lowers it at low current
    }

    #[test]
    fn mos_regions_and_derivatives() {
        let p: HashMap<String, f64> = [("vto", 0.7), ("kp", 110e-6), ("gamma", 0.4), ("phi", 0.7), ("lambda", 0.04), ("tox", 14e-9)].iter().map(|(k, v)| (k.to_string(), *v)).collect();
        let m = MosOp::new(&MosModel::from_params(&p, true), 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, 27.0, 27.0);
        // saturation without body bias: beta/2 (vgs - vto)^2 (1 + lambda vds)
        let e = m.eval(1.5, 2.0, 0.0);
        let want = 0.5 * 110e-6 * 10.0 * 0.8 * 0.8 * 1.08;
        assert!((e.ids - want).abs() < 1e-12 * want, "{} vs {want}", e.ids);
        assert!(m.eval(0.5, 2.0, 0.0).ids == 0.0);
        // body effect raises the threshold
        assert!(m.eval(1.5, 2.0, -1.0).ids < e.ids);
        for (vgs, vds, vbs) in [(1.5, 2.0, 0.0), (1.5, 0.3, -0.5), (2.0, -0.4, -0.2), (1.2, -1.5, 0.0), (0.9, 0.05, 0.2)] {
            let e = m.eval(vgs, vds, vbs);
            let check = |name: &str, got: f64, f: &dyn Fn(f64) -> f64, x: f64| {
                let want = fd(f, x);
                assert!((got - want).abs() < 1e-5 * want.abs().max(1e-12), "{name} at ({vgs}, {vds}, {vbs}): {got} vs {want}");
            };
            check("gm", e.gm, &|x| m.eval(x, vds, vbs).ids, vgs);
            check("gds", e.gds, &|x| m.eval(vgs, x, vbs).ids, vds);
            check("gmbs", e.gmbs, &|x| m.eval(vgs, vds, x).ids, vbs);
        }
        // the device is symmetric: exchanging drain and source reverses the current
        let (a, b) = (m.eval(1.5, 0.4, -0.3), m.eval(1.5 - 0.4, -0.4, -0.3 - 0.4));
        assert!((a.ids + b.ids).abs() < 1e-15);
        // Meyer capacitances: 2/3 cox to the source in saturation, split evenly at vds = 0
        let cox = m.cox;
        let meyer = |g, d, s| m.meyer(Dual::c(g), Dual::c(d), Dual::c(s)).map(|c| c.v);
        let [cgs, cgd, cgb] = meyer(0.8, 2.0, 0.8);
        assert!((2.0 * cgs - 2.0 / 3.0 * cox).abs() < 1e-20 && cgd == 0.0 && cgb == 0.0);
        let [cgs, cgd, _] = meyer(0.8, 0.0, 0.8);
        assert!((2.0 * cgs - 0.5 * cox).abs() < 1e-20 && (cgs - cgd).abs() < 1e-22);
    }

    fn params(list: &[(&str, f64)]) -> HashMap<String, f64> {
        list.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    /// The level-1 MOSFET over temperature against ngspice 45.2 (`ngspice -b` on the deck below with
    /// `.temp` -40, 27 and 125; `print i(vd) @m1[von] i(vdp) @m2[von]`):
    ///
    /// ```text
    /// Vd d 0 3
    /// Vg g 0 2
    /// Vb b 0 -1
    /// M1 d g 0 b nch w=10u l=1u
    /// Vdp dp 0 -3
    /// Vgp gp 0 -2
    /// M2 dp gp 0 0 pch w=10u l=1u
    /// .model nch nmos (level=1 vto=0.7 kp=110u gamma=0.45 phi=0.7 lambda=0.04)
    /// .model pch pmos (level=1 vto=-0.8 kp=40u gamma=0.5 phi=0.65 lambda=0.05)
    /// ```
    #[test]
    fn mos_threshold_and_gain_follow_spice_over_temperature() {
        let n = MosModel::from_params(&params(&[("vto", 0.7), ("kp", 110e-6), ("gamma", 0.45), ("phi", 0.7), ("lambda", 0.04)]), true);
        let p = MosModel::from_params(&params(&[("vto", -0.8), ("kp", 40e-6), ("gamma", 0.5), ("phi", 0.65), ("lambda", 0.05)]), false);
        // temperature, von and id of the n-channel device at vbs = -1 V, von and |id| of the p-channel one
        let reference = [
            (-40.0, 9.852506338593e-01, 9.26515487478e-04, -9.16010404025e-01, 3.947593807045e-04),
            (27.0, 9.102312045279e-01, 7.31559157002e-04, -8.00000000000e-01, 3.312000030100e-04),
            (125.0, 7.935106661996e-01, 5.86902323948e-04, -6.09142561444e-01, 2.912271939777e-04),
        ];
        let close = |got: f64, want: f64| (got - want).abs() <= 2e-7 * want.abs();
        for (temp, von_n, id_n, von_p, id_p) in reference {
            // the current of the drain supply: the channel's and the reverse current of the drain
            // junction (the default `is` of 1e-14 A grows to a nanoampere at 125 C; gmin is 1e-12 S)
            let op = MosOp::new(&n, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, temp, 27.0);
            let e = op.eval(2.0, 3.0, -1.0);
            let id = e.ids - op.bulk_diode(-4.0, op.isd, 1e-12).0;
            assert!(close(e.von, von_n) && close(id, id_n), "nmos at {temp} C: von {} id {id}", e.von);
            // (the p-channel device in its own frame: the signs of its voltages and of the threshold reversed)
            let op = MosOp::new(&p, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, temp, 27.0);
            let e = op.eval(2.0, 3.0, 0.0);
            let id = e.ids - op.bulk_diode(-3.0, op.isd, 1e-12).0;
            assert!(close(-e.von, von_p) && close(id, id_p) && close(op.vto, von_p), "pmos at {temp} C: von {} id {id}", -e.von);
        }
        // the nominal temperature of the card decides, not that of the circuit, and at it nothing moves
        let hot = MosModel::from_params(&params(&[("vto", 0.7), ("kp", 110e-6), ("gamma", 0.45), ("phi", 0.7), ("tnom", 125.0)]), true);
        let op = MosOp::new(&hot, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, 125.0, 27.0);
        assert!((op.vto - 0.7).abs() < 1e-15 && op.phi == 0.7 && (op.beta - 110e-6 * 10.0).abs() < 1e-18);
    }

    /// A level-1 card that gives the process instead of the electrical parameters, against ngspice
    /// 45.2 (`.temp` -40, 27, 125; `print i(vd) @m2[von] i(vdq) @m3[von]`):
    ///
    /// ```text
    /// Vd d 0 3
    /// Vg g 0 2
    /// M2 d g 0 0 nproc w=10u l=1u
    /// Vdq dq 0 -3
    /// Vgq gq 0 -2
    /// M3 dq gq 0 0 pproc w=10u l=1u
    /// .model nproc nmos (level=1 tox=20n nsub=5e16 u0=600 tpg=1 nss=1e10 lambda=0.04)
    /// .model pproc pmos (level=1 tox=20n nsub=2e16 u0=250 tpg=-1 nss=2e10 lambda=0.04)
    /// ```
    ///
    /// ngspice's vacuum permittivity is 3e-6 above the CODATA value used here, which moves the oxide
    /// capacitance, and with it the threshold by a microvolt and the current by a few parts in a million.
    #[test]
    fn mos_threshold_from_the_process_parameters() {
        let n = MosModel::from_params(&params(&[("tox", 20e-9), ("nsub", 5e16), ("u0", 600.0), ("tpg", 1.0), ("nss", 1e10), ("lambda", 0.04)]), true);
        let p = MosModel::from_params(&params(&[("tox", 20e-9), ("nsub", 2e16), ("u0", 250.0), ("tpg", -1.0), ("nss", 2e10), ("lambda", 0.04)]), false);
        let reference = [
            (-40.0, 5.698341480107e-01, 1.73320984330e-03, -1.44340933114e+00, 1.093802597236e-04),
            (27.0, 4.809861740455e-01, 1.33858945796e-03, -1.34532789689e+00, 1.036001506783e-04),
            (125.0, 3.362474437636e-01, 1.05108841733e-03, -1.18492222563e+00, 1.051119668933e-04),
        ];
        for (temp, von_n, id_n, von_p, id_p) in reference {
            let e = MosOp::new(&n, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, temp, 27.0).eval(2.0, 3.0, 0.0);
            assert!((e.von - von_n).abs() < 5e-6 && (e.ids / id_n - 1.0).abs() < 2e-5, "nmos at {temp} C: von {} id {}", e.von, e.ids);
            let e = MosOp::new(&p, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, temp, 27.0).eval(2.0, 3.0, 0.0);
            assert!((-e.von - von_p).abs() < 5e-6 && (e.ids / id_p - 1.0).abs() < 2e-5, "pmos at {temp} C: von {} id {}", -e.von, e.ids);
        }
        // what the card gives is kept: only the threshold is derived here
        let m = MosModel::from_params(&params(&[("tox", 20e-9), ("nsub", 5e16), ("kp", 50e-6), ("gamma", 0.3), ("phi", 0.7)]), true);
        assert!(m.kp == 50e-6 && m.gamma == 0.3 && m.phi == 0.7 && m.vto != 0.0);
        // and without an oxide thickness nothing is derived
        let m = MosModel::from_params(&params(&[("nsub", 5e16)]), true);
        assert_eq!((m.vto, m.kp, m.gamma, m.phi), (0.0, 2e-5, 0.0, 0.6));
    }

    /// The bulk junctions of the level-1 MOSFET over temperature against ngspice 45.2: all four
    /// terminals but the bulk grounded, the bulk at -2 V (`op`, `print i(vb)`; `ac lin 1 1e6 1e6`,
    /// `print imag(i(vb))/(2*pi*1e6)`), `.temp` -40, 27, 125:
    ///
    /// ```text
    /// Vb b 0 dc -2 ac 1
    /// M1 0 0 0 b nch w=10u l=1u ad=20p as=30p pd=14u ps=16u
    /// .model nch nmos (level=1 vto=0.7 kp=110u cj=4e-4 mj=0.45 cjsw=3e-10 mjsw=0.3 pb=0.85 js=1e-4)
    /// ```
    #[test]
    fn mos_bulk_junctions_follow_spice_over_temperature() {
        let m = MosModel::from_params(&params(&[("vto", 0.7), ("kp", 110e-6), ("cj", 4e-4), ("mj", 0.45), ("cjsw", 3e-10), ("mjsw", 0.3), ("pb", 0.85), ("js", 1e-4)]), true);
        // temperature, capacitance of the two junctions at -2 V (F), their reverse current less ngspice's gmin (A)
        let reference = [(-40.0, 1.73926079295e-14, 9.177e-21), (27.0, 1.78640640970e-14, 5.0e-15), (125.0, 1.83420891456e-14, 4.763254131154e-10 - 4e-12)];
        for (temp, cap, leak) in reference {
            let op = MosOp::new(&m, 10e-6, 1e-6, 20e-12, 30e-12, 14e-6, 16e-6, 1.0, temp, 27.0);
            let c = op.bulk_charge(-2.0, op.cbd, op.cbdsw).1 + op.bulk_charge(-2.0, op.cbs, op.cbssw).1;
            assert!((c / cap - 1.0).abs() < 1e-7, "capacitance at {temp} C: {c}");
            // (the current to four digits: it carries exp(eg / vt), and ngspice's constants differ in the ninth digit)
            assert!(((op.isd + op.iss) / leak - 1.0).abs() < 2e-4, "leakage at {temp} C: {}", op.isd + op.iss);
        }
    }

    /// Meyer's gate capacitances around the threshold against ngspice 45.2: the capacitance seen at
    /// the gate (`ac lin 1 1e6 1e6`, `print imag(i(vg))/(2*pi*1e6)`) of
    ///
    /// ```text
    /// Vg g 0 dc <vgs> ac 1
    /// Vd d 0 <vds>
    /// Vs s 0 0
    /// M1 d g s 0 n w=10u l=1u
    /// .model n nmos (level=1 vto=0.7 kp=110u gamma=0.45 phi=0.7 tox=20n)
    /// ```
    ///
    /// (ngspice's vacuum permittivity is 3e-6 above the CODATA value: the tolerance is 1e-5.)
    #[test]
    fn meyer_capacitances_divide_between_source_and_drain_below_the_threshold() {
        let m = MosOp::new(&MosModel::from_params(&params(&[("vto", 0.7), ("kp", 110e-6), ("gamma", 0.45), ("phi", 0.7), ("tox", 20e-9)]), true), 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, 27.0, 27.0);
        // vgs, vds, gate capacitance (F)
        let reference = [
            (0.3, 0.0, 9.866125142e-15),
            (0.4, 0.0, 9.866125142e-15),
            (0.4, 0.01, 9.814739074e-15),
            (0.4, 0.1, 9.043948047e-15),
            (0.6, 0.0, 1.479918771e-14),
            (0.6, 0.01, 1.454225737e-14),
            (0.6, 0.1, 1.068830224e-14),
            (0.7, 0.0, 1.726571900e-14),
            (0.7, 0.01, 1.690601652e-14),
            (0.71, 0.01, 1.690601652e-14),
            (1.0, 0.01, 1.726406567e-14),
            (1.0, 0.1, 1.703550941e-14),
        ];
        for (vgs, vds, total) in reference {
            let e = m.eval(vgs, vds, 0.0);
            let [cgs, cgd, cgb] = m.gate_capacitances(vgs, vds, &e).map(|c| c.v);
            assert!((2.0 * (cgs + cgd + cgb) / total - 1.0).abs() < 1e-5, "vgs {vgs} vds {vds}: {}", 2.0 * (cgs + cgd + cgb));
            // a device without drain bias is symmetric
            assert!(vds != 0.0 || cgs == cgd, "vgs {vgs}: {cgs} {cgd}");
        }
        // nothing jumps at the threshold
        let meyer = |g, s| m.meyer(Dual::c(g), Dual::c(0.0), Dual::c(s)).map(|c| c.v);
        let (below, above) = (meyer(-1e-9, 0.0), meyer(1e-9, 1e-9));
        assert!(below.iter().zip(&above).all(|(below, above)| (below - above).abs() < 1e-6 * m.cox));
    }

    /// The gate capacitances change with every terminal, and Newton's matrix
    /// needs to know how: their derivatives against differences.
    #[test]
    fn gate_capacitance_derivatives() {
        let card = |level: f64, more: &[(&str, f64)]| MosModel::from_params(&params(&[&[("level", level), ("vto", 0.7), ("kp", 50e-6), ("gamma", 0.5), ("phi", 0.65), ("tox", 20e-9)], more].concat()), true);
        let short = [("nsub", 1e16), ("uo", 600.0), ("xj", 0.3e-6), ("nfs", 1e11), ("vmax", 1e5), ("eta", 0.05)];
        for m in [card(1.0, &[]), card(2.0, &short), card(3.0, &short)] {
            let m = MosOp::new(&m, 10e-6, 2e-6, 0.0, 0.0, 0.0, 0.0, 1.0, 27.0, 27.0);
            let at = |v: [f64; 3]| m.gate_capacitances(v[0], v[1], &m.eval(v[0], v[1], v[2]));
            // depletion, below and above the threshold, linear and saturated, in both directions
            for bias in [[0.1, 0.05, -0.4], [0.8, 0.02, -0.6], [0.75, 1.5, 0.0], [2.0, 0.3, -1.0], [2.5, 3.0, -0.5], [1.2, -0.04, -0.7], [0.3, -0.6, -1.0], [1.5, -2.0, -2.5]] {
                let now = at(bias);
                for k in 0..3 {
                    let h = 1e-6;
                    let (mut up, mut down) = (bias, bias);
                    up[k] += h;
                    down[k] -= h;
                    let (up, down) = (at(up), at(down));
                    for c in 0..3 {
                        let slope = (up[c].v - down[c].v) / (2.0 * h);
                        assert!((now[c].d[k] - slope).abs() < 1e-5 * m.cox, "{bias:?}: capacitance {c} in voltage {k}: {} and {slope}", now[c].d[k]);
                    }
                }
            }
        }
        let m = FetModel::from_params(&params(&[("vto", -1.3), ("beta", 1e-3), ("alpha", 2.3), ("b", 0.3), ("cgs", 1e-12), ("cgd", 0.3e-12), ("pb", 0.7)]), "nmf");
        let m = FetOp::new(&m, 1.0, 27.0, 27.0);
        for (vgs, vgd) in [(-0.5, -2.0), (0.1, 0.0), (-1.3, -1.2), (-2.5, 0.2)] {
            let (now, h) = (m.eval(vgs, vgd, 0.0), 1e-6);
            for (k, (dgs, dgd)) in [(h, 0.0), (0.0, h)].into_iter().enumerate() {
                let (up, down) = (m.eval(vgs + dgs, vgd + dgd, 0.0), m.eval(vgs - dgs, vgd - dgd, 0.0));
                for (c, slope) in [(up.cgs - down.cgs) / (2.0 * h), (up.cgd - down.cgd) / (2.0 * h)].into_iter().enumerate() {
                    assert!((now.slopes[c][k] - slope).abs() < 1e-5 * m.cgs, "({vgs}, {vgd}): capacitance {c} in voltage {k}: {} and {slope}", now.slopes[c][k]);
                }
            }
        }
    }

    #[test]
    fn limiting() {
        let vt = 0.025852;
        let vc = vcrit(1e-14, vt);
        assert!(vc > 0.6 && vc < 0.8);
        let (v, lim) = pnjlim(5.0, 0.6, vt, vc);
        assert!(lim && v < 0.75);
        assert_eq!(pnjlim(0.3, 0.2, vt, vc), (0.3, false));
        assert_eq!(fetlim(20.0, 1.0, 0.7), 4.7);
        assert_eq!(fetlim(20.0, 10.0, 0.7), 20.0);
        assert_eq!(fetlim(60.0, 10.0, 0.7), 10.0 + 2.0 * 9.3 + 2.0);
        assert_eq!(limvds(10.0, 1.0), 4.0);
        assert_eq!(limvds(-3.0, 1.0), -0.5);
    }
}
