//! Device physics: the currents, charges and their derivatives of the
//! semiconductor models, and the voltage limiting that keeps Newton's
//! method from overflowing their exponentials.
//!
//! Every function here is plain arithmetic on numbers (no circuit, no
//! matrix), written so that the same expressions run in the GPU kernels.

pub mod cryo_ekv;

use crate::dual::Dual;
use crate::circuit::{BjtModel, CHARGE, DiodeModel, EPS_OX, K_OVER_Q, MosModel};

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
    pub vte: f64,
    pub vcrit: f64,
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
        let is = is_at(m.is, temp, tn, m.eg, m.xti, m.n) * area;
        let vte = m.n * vt;
        let ns = if m.ns.is_nan() { m.n } else { m.ns };
        let (isw, vtesw) = (is_at(m.jsw, temp, tn, m.eg, m.xti, ns) * m.pj, ns * vt);
        let (isr, vter) = (is_at(m.isr, temp, tn, m.eg, m.xti, m.nr) * area, m.nr * vt);
        // the voltage where the current takes off, and the slope a step is limited by: those of the
        // exponential that gets there first (a side wall with a smaller emission coefficient than the bottom)
        let (mut vc, mut vlim) = (f64::INFINITY, vte);
        if is > 0.0 {
            vc = vcrit(is, vte);
        }
        if isw > 0.0 && vcrit(isw, vtesw) < vc {
            (vc, vlim) = (vcrit(isw, vtesw), vtesw);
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
            vte,
            vcrit: vc,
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
            v0: if m.off { 0.0 } else { vc },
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
        let e = (v / self.vter).min(MAX_EXP).exp();
        let (r, gr) = (self.isr * (e - 1.0), self.isr * e / self.vter);
        let u = 1.0 - v / self.vj;
        let t1 = u * u + 0.005;
        let f = t1.powf(self.m / 2.0);
        let df = -self.m * u / self.vj * t1.powf(self.m / 2.0 - 1.0);
        (r * f, gr * f + r * df)
    }
    fn breakdown(&self, v:f64, is:f64, vte:f64) -> (f64,f64) {
        let knee=3.*vte;
        if self.bvt<knee && self.bv>knee {
            // A broad breakdown exponential can already exceed the reverse
            // saturation current at the forward/reverse branch boundary.
            // Match its offset and amplitude at -3 n Vt and -BV. A jump in
            // current here would also be a jump in stored diffusion charge.
            let start=junction(-knee,is,vte).0;
            let end=-is*((self.bv-self.bvt)/self.vtebrk).min(MAX_EXP).exp();
            let amplitude=(end-start)/-((knee-self.bv)/self.vtebrk).exp_m1();
            let exp=((-self.bv-v)/self.vtebrk).min(MAX_EXP).exp();
            return (start-amplitude*exp*((v+knee)/self.vtebrk).exp_m1(), -amplitude*exp/self.vtebrk);
        }
        let exp=(-(self.bvt+v)/self.vtebrk).min(MAX_EXP).exp();
        (-is*exp,is*exp/self.vtebrk)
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
            (i, g) = junction(v, self.is, self.vte);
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
                junction(v, self.isw, self.vtesw)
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
    pub vt: f64,
    pub vcrit: f64,
    pub m: BjtModel,
    pub ise: f64,
    pub isc: f64,
    pub bf: f64,
    pub br: f64,
    pub cje: f64,
    pub cjc: f64,
    pub cjs: f64,
    pub ikf: f64,
    pub ikr: f64,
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
}

impl BjtOp {
    pub fn new(m: &BjtModel, area: f64, temp: f64, tnom: f64) -> BjtOp {
        let tn = if m.tnom.is_nan() { tnom } else { m.tnom };
        let vt = thermal_voltage(temp);
        let is = is_at(m.is, temp, tn, m.eg, m.xti, 1.0) * area;
        let ratio = (temp + 273.15) / (tn + 273.15);
        let bfac = ratio.powf(m.xtb);
        BjtOp {
            polarity: m.polarity,
            is,
            vt,
            vcrit: vcrit(is, vt),
            ise: is_at(m.ise, temp, tn, m.eg, m.xti, m.ne) / bfac * area,
            isc: is_at(m.isc, temp, tn, m.eg, m.xti, m.nc) / bfac * area,
            bf: m.bf * bfac,
            br: m.br * bfac,
            cje: m.cje * area,
            cjc: m.cjc * area,
            cjs: m.cjs * area,
            ikf: m.ikf * area,
            ikr: m.ikr * area,
            gb: if m.rb > 0.0 { area / m.rb } else { 0.0 },
            ge: if m.re > 0.0 { area / m.re } else { 0.0 },
            gc: if m.rc > 0.0 { area / m.rc } else { 0.0 },
            m: m.clone(),
        }
    }

    pub fn eval(&self, vbe: f64, vbc: f64, gmin: f64) -> BjtEval {
        let m = &self.m;
        let vt = self.vt;
        let (cbe, gbe) = junction(vbe, self.is, m.nf * vt);
        let (cbc, gbc) = junction(vbc, self.is, m.nr * vt);
        let (cben, gben) = if self.ise > 0.0 { junction(vbe, self.ise, m.ne * vt) } else { (0.0, 0.0) };
        let (cbcn, gbcn) = if self.isc > 0.0 { junction(vbc, self.isc, m.nc * vt) } else { (0.0, 0.0) };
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
            let sq = (1.0 + 4.0 * q2).max(0.0).sqrt();
            let qb = q1 * (1.0 + sq) / 2.0;
            let s = if sq > 0.0 { 1.0 / sq } else { 0.0 };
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
        // charges: diffusion (transit times) and depletion
        let (qje, cje) = depletion(vbe, self.cje, m.vje, m.mje, m.fc);
        let (qjc, cjc) = depletion(vbc, self.cjc, m.vjc, m.mjc, m.fc);
        e.qbe = m.tf * cbe / qb + qje;
        e.cbe_dvbe = m.tf * (gbe - cbe * dqb_dvbe / qb) / qb + cje;
        e.cbe_dvbc = -m.tf * cbe * dqb_dvbc / (qb * qb);
        e.qbc = m.tr * cbc + qjc;
        e.cbc = m.tr * gbc + cjc;
        e
    }
}

/// A MOSFET prepared for a geometry and a temperature (level 1).
#[derive(Clone, Debug)]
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
    /// True when source and drain are exchanged (`vds < 0`).
    pub reversed: bool,
}

impl MosOp {
    #[allow(clippy::too_many_arguments)]
    pub fn new(m: &MosModel, w: f64, l: f64, ad: f64, as_: f64, pd: f64, ps: f64, mult: f64, temp: f64, tnom: f64) -> MosOp {
        let tn = if m.tnom.is_nan() { tnom } else { m.tnom };
        let vt = thermal_voltage(temp);
        let ratio = (temp + 273.15) / (tn + 273.15);
        let leff = (l - 2.0 * m.ld).max(1e-12);
        let kp = m.kp / (ratio * ratio.sqrt());
        let coxa = if m.tox > 0.0 { EPS_OX / m.tox } else { 0.0 };
        let sat = |area: f64| if m.js > 0.0 && area > 0.0 { m.js * area } else { m.is };
        MosOp {
            polarity: m.polarity,
            beta: kp * w / leff * mult, nlev:m.nlev, width:w, mult,
            vto: m.vto,
            gamma: m.gamma,
            phi: m.phi,
            lambda: m.lambda,
            vbi: m.vto * m.polarity - m.gamma * m.phi.sqrt(),
            vt,
            conserved_charge: m.conserved_charge,
            cox: coxa * w * leff * mult,
            cgso: m.cgso * w * mult,
            cgdo: m.cgdo * w * mult,
            cgbo: m.cgbo * leff * mult,
            isd: sat(ad) * mult,
            iss: sat(as_) * mult,
            cbd: if m.cbd > 0.0 { m.cbd } else { m.cj * ad } * mult,
            cbs: if m.cbs > 0.0 { m.cbs } else { m.cj * as_ } * mult,
            cbdsw: m.cjsw * pd * mult,
            cbssw: m.cjsw * ps * mult,
            pb: m.pb,
            mj: m.mj,
            mjsw: m.mjsw,
            fc: m.fc,
            gd: if m.rd > 0.0 { mult / m.rd } else { 0.0 },
            gs: if m.rs > 0.0 { mult / m.rs } else { 0.0 },
            kf: m.kf,
            af: m.af,
            leff,
            coxa,
        }
    }

    /// Channel noise conductance and flicker PSD at 1 Hz with its frequency exponent.
    pub fn channel_noise(&self, ev:&MosEval, vd:f64) -> (f64,f64,f64) {
        let thermal=if self.nlev<3 {2./3.*ev.gm.abs()} else if ev.vdsat>0. {
            let alpha=(1.-vd.abs()/ev.vdsat).max(0.);
            (2./3.)*self.beta*ev.vdsat*(1.+alpha+alpha*alpha)/(1.+alpha)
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

    /// Channel current in the normalised frame for `vds >= 0`.
    #[inline]
    fn forward(&self, vgs: f64, vds: f64, vbs: f64) -> (f64, f64, f64, f64, f64, f64) {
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
        let vdsat = vgst.max(0.0);
        // d ids / d vbs = gm * (-d von / d vbs)
        let arg = -self.gamma * dsarg;
        if vgst <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0, von, vdsat);
        }
        let betap = self.beta * (1.0 + self.lambda * vds);
        if vgst <= vds {
            let ids = betap * vgst * vgst * 0.5;
            let gm = betap * vgst;
            (ids, gm, self.lambda * self.beta * vgst * vgst * 0.5, gm * arg, von, vdsat)
        } else {
            let ids = betap * vds * (vgst - 0.5 * vds);
            let gm = betap * vds;
            (ids, gm, betap * (vgst - vds) + self.lambda * self.beta * vds * (vgst - 0.5 * vds), gm * arg, von, vdsat)
        }
    }

    /// Channel current drain to source and its derivatives with respect to
    /// `(vgs, vds, vbs)` in the normalised frame, for either sign of `vds`.
    pub fn eval(&self, vgs: f64, vds: f64, vbs: f64) -> MosEval {
        if vds >= 0.0 {
            let (ids, gm, gds, gmbs, von, vdsat) = self.forward(vgs, vds, vbs);
            MosEval { ids, gm, gds, gmbs, von, vdsat, reversed: false }
        } else {
            // source and drain exchanged: i(d->s) = -f(vgd, -vds, vbd)
            let (i, gm, gds, gmbs, von, vdsat) = self.forward(vgs - vds, -vds, vbs - vds);
            MosEval { ids: -i, gm: -gm, gds: gm + gds + gmbs, gmbs: -gmbs, von, vdsat, reversed: true }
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

    /// Half the Meyer gate capacitances `(cgs, cgd, cgb)` for the gate
    /// overdrive `vgst = vgs - von`, `vds >= 0` and saturation voltage
    /// `vdsat` (SPICE `qmeyer`): the caller sums two of them (now and the
    /// previous time point) for the trapezoidal average.
    pub fn meyer(&self, vgst: f64, vds: f64, vdsat: f64) -> (f64, f64, f64) {
        let cox = self.cox;
        let phi = self.phi;
        if vgst <= -phi {
            (0.0, 0.0, cox / 2.0)
        } else if vgst <= -phi / 2.0 {
            (0.0, 0.0, -vgst * cox / (2.0 * phi))
        } else if vgst <= 0.0 {
            (vgst * cox / (1.5 * phi) + cox / 3.0, 0.0, -vgst * cox / (2.0 * phi))
        } else if vdsat <= vds {
            (cox / 3.0, 0.0, 0.0)
        } else {
            let vddif = 2.0 * vdsat - vds;
            let vddif1 = vdsat - vds;
            let vddif2 = vddif * vddif;
            (cox * (1.0 - vddif1 * vddif1 / vddif2) / 3.0, cox * (1.0 - vdsat * vdsat / vddif2) / 3.0, 0.0)
        }
    }

    /// Bulk junction current and conductance (bulk to source or drain).
    #[inline]
    pub fn bulk_diode(&self, v: f64, is: f64, gmin: f64) -> (f64, f64) {
        if v <= -3.0 * self.vt {
            (gmin * v - is, gmin)
        } else {
            let e = (v / self.vt).min(MAX_EXP).exp();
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
        let (cgs, cgd, cgb) = m.meyer(0.8, 2.0, 0.8);
        assert!((2.0 * cgs - 2.0 / 3.0 * cox).abs() < 1e-20 && cgd == 0.0 && cgb == 0.0);
        let (cgs, cgd, _) = m.meyer(0.8, 0.0, 0.8);
        assert!((2.0 * cgs - 0.5 * cox).abs() < 1e-20 && (cgs - cgd).abs() < 1e-22);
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
