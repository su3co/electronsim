//! The channel current of the MOSFET levels 2 and 3 of SPICE.
//!
//! Level 2 (Grove and Frohman) integrates the bulk charge along the channel
//! and adds short- and narrow-channel thresholds, a mobility that falls with
//! the gate field, saturation by the drift velocity (Baum) and a weak
//! inversion current. Level 3 is the semi-empirical short-channel model.
//! Vladimirescu and Liu (1980), "The simulation of MOS integrated circuits
//! using SPICE2", UCB/ERL M80/7; the forms, constants and defaults are those
//! of ngspice (`mos2load.c`, `mos3load.c`, `mos2temp.c`, `mos3temp.c`).
//!
//! Junctions, overlap and Meyer capacitances, temperature laws and noise
//! are those of level 1 ([`super::MosOp`]). The derivatives come from the
//! equations themselves (dual numbers), so that they agree with the current
//! also where SPICE's hand-written ones are approximate.

use crate::circuit::{CHARGE, EPS_OX, EPS_SI, MosModel, MosShort};
use crate::dual::Dual;

type D = Dual<3>;

/// Constants of one device at its temperature, in the frame of an
/// n-channel (`vbi`, `phi`, `beta`: those of [`super::MosOp`]).
#[derive(Clone, Debug)]
pub struct Levels {
    /// Level 3 (else level 2).
    three: bool,
    vt: f64,
    cox: f64,
    /// Effective width and length (m).
    width: f64,
    length: f64,
    /// Width of a depletion layer that carries 1 V (m; 0 without `nsub`).
    xd: f64,
    /// The width of the drain depletion at zero bias (level 2): the shortest channel before punch-through.
    xwb: f64,
    /// Surface mobility (m^2/V/s): of the card (level 2) or at the temperature (level 3), as ngspice has it.
    mobility: f64,
    lambda: f64,
    ld: f64,
    m: MosShort,
}

/// What a channel gives at one bias: the current and its derivatives in
/// `(vgs, vds, vbs)`, the threshold and the saturation voltage.
pub struct Channel {
    pub id: D,
    pub von: f64,
    pub vdsat: f64,
}

impl Levels {
    /// `pb`: the potential of the bulk junctions at the temperature.
    pub fn new(m: &MosModel, width: f64, length: f64, vt: f64, ratio: f64, pb: f64) -> Levels {
        let three = m.level == 3.0;
        let xd = if m.nsub > 0.0 { (2.0 * EPS_SI / (CHARGE * m.nsub * 1e6)).sqrt() } else { 0.0 };
        Levels {
            three,
            vt,
            cox: EPS_OX / m.tox,
            width,
            length,
            xd,
            xwb: if xd > 0.0 { xd * pb.sqrt() } else { 0.25e-6 },
            mobility: m.u0 * 1e-4 / if three { ratio * ratio.sqrt() } else { 1.0 },
            lambda: m.lambda,
            ld: m.ld,
            m: m.short.clone(),
        }
    }

    /// The channel for `vds >= 0` (`beta = kp W / Leff` at the temperature).
    #[allow(clippy::too_many_arguments)]
    pub fn channel(&self, beta: f64, vbi: f64, gamma: f64, phi: f64, vgs: f64, vds: f64, vbs: f64) -> Channel {
        let (g, d, b) = (D::var(vgs, 0), D::var(vds, 1), D::var(vbs, 2));
        if self.three { self.level3(beta, vbi, gamma, phi, g, d, b) } else { self.level2(beta, vbi, gamma, phi, g, d, b) }
    }

    #[allow(clippy::too_many_arguments)]
    fn level2(&self, beta: f64, vbi: f64, gamma: f64, phi: f64, g: D, d: D, b: D) -> Channel {
        let m = &self.m;
        let l = self.length;
        let sphi = phi.sqrt();
        // sqrt(phi - v), the depletion charge where the bulk is at `v` against the channel, and its slope in `v`
        // (continued smoothly for a forward-biased bulk)
        let depth = |v: D| if v.v <= 0.0 { (-v + phi).sqrt() } else { D::c(sphi) / (v * (0.5 / phi) + 1.0) };
        let slope = |v: D, s: D| if v.v <= 0.0 { D::c(-0.5) / s } else { s * s * (-0.5 / (phi * sphi)) };
        let cube = |s: D| s * s * s;
        let (sarg, barg) = (depth(b), depth(b - d));
        // narrow channel: the bulk charge at the edges of the width
        let factor = 0.25 * m.delta * std::f64::consts::PI * EPS_SI / (self.cox * self.width);
        let eta = 1.0 + factor;
        // (a bulk forward biased beyond `phi`: 0, where SPICE's saturation voltage jumps)
        let phib = if b.v < phi { -b + phi } else { D::c(0.0) };
        let vbin = phib * factor + vbi;
        // short channel: the charge that source and drain junctions take over (Yau)
        let (dsarg, dbarg) = (slope(b, sarg), slope(b - d, barg));
        let (mut gs, mut dgs) = (D::c(gamma), D::c(0.0)); // the body effect and its slope in vbs
        if m.xj > 0.0 && self.xd > 0.0 {
            let (a, e) = ((sarg * (2.0 * self.xd / m.xj) + 1.0).sqrt(), (barg * (2.0 * self.xd / m.xj) + 1.0).sqrt());
            gs = -(a + e - 2.0) * (0.5 * m.xj / l * gamma) + gamma;
            dgs = -(dsarg / a + dbarg / e) * (0.5 * self.xd / l * gamma);
        }
        let mut von = vbin + gs * sarg;
        // weak inversion below `von`
        let mut tail = None;
        if m.nfs != 0.0 {
            let xn = -(gs * dsarg + dgs * sarg) + factor + 1.0 + CHARGE * m.nfs * 1e4 / self.cox;
            von = von + xn * self.vt;
            tail = Some(xn * self.vt);
        } else if g.v <= vbin.v {
            return Channel { id: D::c(0.0), von: von.v, vdsat: 0.0 };
        }
        // (without a weak inversion the current ends where `vdsat` does: at `von`, or just below it when the bulk
        // is forward biased)
        let gx = if tail.is_none() || g.v > von.v { g } else { von };
        // mobility falls with the gate field above `ucrit`
        let over = g - von;
        let field = m.ucrit * 100.0 * EPS_SI / self.cox;
        let ufact = if over.v > field && m.uexp != 0.0 { (D::c(field) / over).powf(m.uexp) } else { D::c(1.0) };
        let mobility = ufact * self.mobility;
        // saturation where the channel charge vanishes at the drain
        let gd = gs / eta;
        let drive = (gx - vbin) / eta;
        let mut vdsat = if gd.v > 0.0 {
            let arg = drive + phib;
            if arg.v <= 0.0 { D::c(0.0) } else { drive + gd * gd * (-((arg * 4.0) / (gd * gd) + 1.0).sqrt() + 1.0) * 0.5 }
        } else {
            drive
        };
        if vdsat.v <= 0.0 {
            vdsat = D::c(0.0);
        }
        let mut xdv = self.xd;
        if m.vmax > 0.0 {
            // or where the carriers reach `vmax`: with x^2 = vds + phi - vbs, the smallest root of
            // x^4 + a x^3 + b x^2 + c x + e, which is 2 xv times the charge at the drain less twice the
            // normalised current: positive without drain voltage and falling to a negative value at `vdsat`
            let xv = D::c(m.vmax * l) / mobility;
            let v1 = drive + phib;
            let e = v1 * (phib + xv) * 2.0 - phib * phib - gd * cube(sarg) * (4.0 / 3.0);
            let poly = |x: D| (((x + gd * (4.0 / 3.0)) * x - (v1 + xv) * 2.0) * x - gd * xv * 2.0) * x + e;
            let (mut lo, mut hi) = (phib.v.max(0.0).sqrt(), (vdsat.v + phib.v).max(0.0).sqrt());
            if vdsat.v > 0.0 && poly(D::c(lo)).v > 0.0 {
                // Newton's iteration, kept inside the interval by bisection
                let dpoly = |x: f64| ((x + gd.v) * x - (v1.v + xv.v)) * x * 4.0 - 2.0 * gd.v * xv.v;
                let mut x = hi;
                for _ in 0..60 {
                    let f = poly(D::c(x)).v;
                    if f > 0.0 { lo = x } else { hi = x }
                    let next = x - f / dpoly(x);
                    let next = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
                    let done = (next - x).abs() <= 1e-15 * x;
                    x = next;
                    if done {
                        break;
                    }
                }
                // the derivatives of the root: one step of Newton's iteration with those of the coefficients
                let root = D::c(x) - poly(D::c(x)) / dpoly(x);
                vdsat = root * root - phib;
            } else {
                vdsat = D::c(0.0);
            }
            xdv /= m.neff.sqrt();
        }
        // channel-length modulation, by `lambda` or by the depletion layer beyond the end of the channel
        let shorter = if self.lambda > 0.0 {
            d * (self.lambda * l)
        } else if m.vmax > 0.0 {
            let xlv = D::c(0.5 * m.vmax * xdv) / mobility;
            let beyond = if d.v > vdsat.v { d - vdsat } else { D::c(0.0) };
            if xdv > 0.0 { ((xlv * xlv + beyond).sqrt() - xlv) * xdv } else { D::c(0.0) }
        } else {
            let beyond = (d - vdsat) * 0.25;
            (beyond + (beyond * beyond + 1.0).sqrt()).sqrt() * self.xd
        };
        let mut left = -shorter + l;
        if left.v < self.xwb {
            // punch-through: the channel shortens ever more slowly
            left = D::c(self.xwb) / ((shorter - (l - self.xwb)) / self.xwb + 1.0);
        }
        let end = if d.v < vdsat.v { d } else { vdsat };
        let body = cube(depth(b - end)) - cube(sarg);
        let mut id = ufact * D::c(beta * l) / left * ((gx - vbin - end * (0.5 * eta)) * end - gs * body * (2.0 / 3.0));
        if let Some(tail) = tail && g.v < von.v {
            id = id * ((g - von) / tail).exp();
        }
        Channel { id, von: von.v, vdsat: vdsat.v }
    }

    #[allow(clippy::too_many_arguments)]
    fn level3(&self, beta: f64, vbi: f64, gamma: f64, phi: f64, g: D, d: D, b: D) -> Channel {
        let m = &self.m;
        let l = self.length;
        // sqrt(phi - vbs), continued smoothly for a forward-biased bulk
        let root = if b.v <= 0.0 { (-b + phi).sqrt() } else { D::c(phi.sqrt()) / (b * (0.5 / phi) + 1.0) };
        let phib = root * root;
        // short channel: the trapezoid of bulk charge between junctions of the depth `xj` (Dang)
        let mut short = D::c(1.0);
        if m.xj != 0.0 && self.xd != 0.0 {
            let w = root * (self.xd / m.xj);
            let side = self.ld / m.xj;
            let wc = (w * -0.01110777 + 0.8013292) * w + 0.0631353;
            let c = w / (w + 1.0);
            short = -((wc + side) * (-(c * c) + 1.0).sqrt() - side) * (m.xj / l) + 1.0;
        }
        let gs = short * gamma;
        let narrow = m.delta * 0.5 * std::f64::consts::PI * EPS_SI / self.cox / self.width;
        let body = gs / (root * 4.0) + narrow + 1.0;
        let bulk = gs * root + phib * narrow;
        // the drain voltage lowers the barrier (`eta`)
        let vth = bulk + vbi - d * (m.eta * 8.15e-22 / (self.cox * l * l * l));
        let (mut von, mut tail) = (vth, None);
        if m.nfs != 0.0 {
            let xn = bulk / (phib * 2.0) + 1.0 + CHARGE * m.nfs * 1e4 / self.cox;
            von = vth + xn * self.vt;
            tail = Some(xn * self.vt);
        } else if g.v <= von.v {
            return Channel { id: D::c(0.0), von: von.v, vdsat: 0.0 };
        }
        let over = if g.v > von.v { g } else { von } - vth;
        // mobility falls with the gate voltage (`theta`); saturation by pinch-off, or by the velocity `vmax`
        let fgate = (over * m.theta + 1.0).recip();
        let mut vdsat = over / body;
        let mut vdsc = None;
        if m.vmax > 0.0 {
            let v = D::c(l * m.vmax / self.mobility) / fgate;
            vdsat = vdsat + v - (vdsat * vdsat + v * v).sqrt();
            vdsc = Some(v);
        }
        let end = if d.v < vdsat.v { d } else { vdsat };
        let mut id = fgate * beta * (over - body * end * 0.5) * end;
        let mut velocity = D::c(1.0);
        if let Some(v) = vdsc {
            velocity = (end / v + 1.0).recip();
            id = id * velocity;
        }
        // channel-length modulation: the depletion layer between the end of the channel and the drain
        let ka = m.kappa * self.xd * self.xd;
        let shorter = match vdsc {
            _ if ka == 0.0 => None,
            Some(_) if d.v <= vdsat.v => None,
            Some(v) => {
                // (the field at the end of the channel)
                let gdsat = id * (-velocity + 1.0) / v;
                let gdsat = if gdsat.v > 1e-12 { gdsat } else { D::c(1e-12) };
                let a = id / gdsat * (0.5 * ka / l);
                Some((a * a + (d - vdsat) * ka).sqrt() - a)
            }
            None if d.v <= vdsat.v => {
                let part = d / vdsat;
                let part = part * part;
                Some((vdsat * (ka / 8.0)).sqrt() * part * part)
            }
            None => Some(((d - vdsat * 0.875) * ka).sqrt()),
        };
        if let Some(mut dl) = shorter {
            if dl.v > 0.5 * l {
                // punch-through: the channel shortens ever more slowly
                dl = D::c(-0.25 * l * l) / dl + l;
            }
            id = id / (-dl / l + 1.0);
        }
        if let Some(tail) = tail && g.v < von.v {
            id = id * ((g - von) / tail).exp();
        }
        Channel { id, von: von.v, vdsat: vdsat.v }
    }
}

#[cfg(test)]
mod tests {
    use crate::circuit::MosModel;
    use crate::models::MosOp;

    fn model(level: f64, nmos: bool, list: &[(&str, f64)]) -> MosModel {
        MosModel::from_params(&list.iter().map(|(k, v)| (k.to_string(), *v)).chain([("level".to_string(), level)]).collect(), nmos)
    }

    fn at(m: &MosModel, temp: f64) -> MosOp {
        MosOp::new(m, 10e-6, 1e-6, 0.0, 0.0, 0.0, 0.0, 1.0, temp, 27.0)
    }

    fn n2() -> MosModel {
        model(2.0, true, &[("vto", 0.7), ("kp", 50e-6), ("gamma", 0.5), ("phi", 0.65), ("tox", 20e-9), ("nsub", 1e16), ("uo", 600.0), ("ucrit", 1e4), ("uexp", 0.1), ("xj", 0.3e-6), ("delta", 0.5), ("nfs", 1e11), ("vmax", 5e4), ("lambda", 0.02)])
    }

    fn p2() -> MosModel {
        model(2.0, false, &[("vto", -0.8), ("tox", 25e-9), ("nsub", 3e16), ("uo", 250.0), ("ld", 50e-9), ("gamma", 0.6), ("xj", 0.2e-6), ("uexp", 0.15), ("ucrit", 2e4)])
    }

    fn v2() -> MosModel {
        model(2.0, true, &[("vto", 0.6), ("kp", 80e-6), ("gamma", 0.4), ("tox", 20e-9), ("nsub", 2e16), ("uo", 700.0), ("vmax", 6e4), ("neff", 3.0)])
    }

    fn n3() -> MosModel {
        model(3.0, true, &[("vto", 0.7), ("kp", 50e-6), ("gamma", 0.5), ("phi", 0.65), ("tox", 20e-9), ("nsub", 1e16), ("uo", 600.0), ("xj", 0.3e-6), ("ld", 30e-9), ("delta", 0.5), ("nfs", 1e11), ("vmax", 1e5), ("theta", 0.1), ("eta", 0.05), ("kappa", 0.4)])
    }

    fn p3() -> MosModel {
        model(3.0, false, &[("tox", 25e-9), ("nsub", 3e16), ("uo", 250.0), ("nss", 1e10), ("nfs", 4e11), ("xj", 0.2e-6), ("theta", 0.08), ("eta", 0.1), ("wd", 0.1e-6), ("xl", 0.1e-6), ("delvto", 0.1)])
    }

    /// Drain currents of levels 2 and 3 over temperature against ngspice 45.2:
    ///
    /// ```text
    /// Vd d 0 <vds>
    /// Vg g 0 <vgs>
    /// Vb b 0 <vbs>
    /// M1 d g 0 b <card> w=10u l=1u
    /// .model n2 nmos (level=2 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 ucrit=1e4 uexp=0.1 xj=0.3u delta=0.5 nfs=1e11 vmax=5e4 lambda=0.02 is=1e-20)
    /// .model p2 pmos (level=2 vto=-0.8 tox=25n nsub=3e16 uo=250 ld=50n gamma=0.6 xj=0.2u uexp=0.15 ucrit=2e4 is=1e-20)
    /// .model v2 nmos (level=2 vto=0.6 kp=80u gamma=0.4 tox=20n nsub=2e16 uo=700 vmax=6e4 neff=3 is=1e-20)
    /// .model n3 nmos (level=3 vto=0.7 kp=50u gamma=0.5 phi=0.65 tox=20n nsub=1e16 uo=600 xj=0.3u ld=30n delta=0.5 nfs=1e11 vmax=1e5 theta=0.1 eta=0.05 kappa=0.4 is=1e-20)
    /// .model p3 pmos (level=3 tox=25n nsub=3e16 uo=250 nss=1e10 nfs=4e11 xj=0.2u theta=0.08 eta=0.1 wd=0.1u xl=0.1u delvto=0.1 is=1e-20)
    /// .temp <-40, 27, 125>
    /// .options gmin=1e-20 reltol=1e-9 abstol=1e-20
    /// ```
    ///
    /// (all voltages of the p-channel cards negated; `op`, `print i(vd)`). The biases are the linear
    /// region, saturation, a gate just above the threshold, source and drain exchanged, a
    /// forward-biased bulk, and a gate below the threshold.
    #[test]
    fn currents_follow_ngspice_over_temperature() {
        let bias = [(2.0, 0.3, -0.5), (2.0, 3.0, -0.5), (1.0, 1.0, 0.0), (2.0, -0.3, -0.5), (1.5, 1.0, 0.3), (0.6, 1.0, 0.0)];
        let reference = [
            ("n2", n2(), [
                (-40.0, [1.737896276e-04, 3.415306113e-04, 2.659949901e-05, -2.228428978e-04, 1.726269911e-04, 3.024217562e-09]),
                (27.0, [1.265827103e-04, 2.556170198e-04, 2.769469333e-05, -1.602893890e-04, 1.374340638e-04, 9.272548800e-08]),
                (125.0, [9.056097357e-05, 1.899585959e-04, 3.006077057e-05, -1.128503679e-04, 1.112535730e-04, 2.416977073e-06]),
            ]),
            ("p2", p2(), [
                (-40.0, [1.448349998e-04, 3.149107416e-04, 1.164504754e-05, -1.905029746e-04, 1.514187287e-04, 0.0]),
                (27.0, [1.067323537e-04, 2.442925185e-04, 1.571364188e-05, -1.377875880e-04, 1.249351839e-04, 0.0]),
                (125.0, [7.768240222e-05, 1.919271997e-04, 2.154030183e-05, -9.787305579e-05, 1.068123863e-04, 2.470891379e-07]),
            ]),
            // (at -40 C the last gate voltage is below the threshold, 0.67 V, of a card without weak
            // inversion: no current. ngspice has 1.6 uA there, from a root of its equation for `vmax`
            // that puts the end of the channel below the source.)
            ("v2", v2(), [
                (-40.0, [3.688429394e-04, 7.522053293e-04, 5.609802914e-05, -4.921805290e-04, 3.842587660e-04, 0.0]),
                (27.0, [2.693235728e-04, 5.619682765e-04, 5.738388554e-05, -3.543497121e-04, 3.010279848e-04, 0.0]),
                (125.0, [1.934946876e-04, 4.168052597e-04, 6.133017823e-05, -2.498772839e-04, 2.383875214e-04, 3.607731238e-06]),
            ]),
            ("n3", n3(), [
                (-40.0, [1.794194933e-04, 4.010800647e-04, 3.301226379e-05, -2.297124415e-04, 1.647176036e-04, 6.787059952e-09]),
                (27.0, [1.393671271e-04, 3.261113602e-04, 3.449056358e-05, -1.757877060e-04, 1.415804779e-04, 1.648606521e-07]),
                (125.0, [1.047806967e-04, 2.548864045e-04, 3.811356702e-05, -1.297359020e-04, 1.226347553e-04, 3.351096919e-06]),
            ]),
            ("p3", p3(), [
                (-40.0, [1.607545863e-04, 5.227445808e-04, 8.608657224e-05, -1.999700048e-04, 2.699299173e-04, 1.440159263e-05]),
                (27.0, [1.167005235e-04, 3.932890602e-04, 7.611659855e-05, -1.434890603e-04, 2.091541319e-04, 1.822690579e-05]),
                (125.0, [8.329429936e-05, 2.960431802e-04, 7.042585445e-05, -1.008154711e-04, 1.618624019e-04, 2.406236370e-05]),
            ]),
        ];
        for (name, m, rows) in reference {
            for (temp, want) in rows {
                let op = at(&m, temp);
                for ((vgs, vds, vbs), want) in bias.into_iter().zip(want) {
                    let (id, want): (f64, f64) = (op.eval(vgs, vds, vbs).ids, want);
                    // (ngspice's constants differ in the sixth digit; a current that rises tenfold in 60 to 110 mV shows it most)
                    let tol = if want.abs() < 1e-5 { 2e-4 } else { 3e-5 };
                    assert!((id - want).abs() <= tol * want.abs() + 1e-18, "{name} at {temp} C, ({vgs}, {vds}, {vbs}): {id} against {want}");
                }
            }
        }
    }

    /// The derivatives are those of the current in every region: difference quotients.
    #[test]
    fn derivatives_are_those_of_the_current() {
        for (name, m) in [("n2", n2()), ("p2", p2()), ("v2", v2()), ("n3", n3()), ("p3", p3())] {
            let op = at(&m, 27.0);
            for vgs in [0.55, 0.9, 1.7, 3.0] {
                for vds in [-1.5, -0.2, 0.07, 0.6, 4.0] {
                    for vbs in [-2.0, -0.4, 0.25] {
                        let e = op.eval(vgs, vds, vbs);
                        let h = 1e-6;
                        let slope = |a: f64, b: f64, c: f64| (op.eval(vgs + a * h, vds + b * h, vbs + c * h).ids - op.eval(vgs - a * h, vds - b * h, vbs - c * h).ids) / (2.0 * h);
                        let scale = e.gm.abs() + e.gds.abs() + e.gmbs.abs() + 1e-12;
                        for (g, want) in [(e.gm, slope(1.0, 0.0, 0.0)), (e.gds, slope(0.0, 1.0, 0.0)), (e.gmbs, slope(0.0, 0.0, 1.0))] {
                            assert!((g - want).abs() < 2e-6 * scale, "{name} ({vgs}, {vds}, {vbs}): {g} against {want}");
                        }
                    }
                }
            }
        }
    }

    /// Nothing jumps: neither where the channel opens (a card without weak inversion ends its current
    /// a little below `von` when the bulk is forward biased), nor where it saturates or punches through,
    /// nor at zero drain voltage.
    #[test]
    fn the_current_is_continuous() {
        let bare = model(2.0, true, &[("vto", 0.886), ("uo", 505.7), ("nsub", 6.48e16), ("ucrit", 3.06e5), ("uexp", 0.65), ("lambda", 0.0148), ("tox", 45e-9), ("xj", 0.6e-6)]);
        for (name, m) in [("n2", n2()), ("p2", p2()), ("v2", v2()), ("n3", n3()), ("p3", p3()), ("bare", bare)] {
            let op = at(&m, 125.0);
            let step = 1e-4;
            let sweep = |f: &dyn Fn(f64) -> f64, from: f64, what: &str| {
                let mut last = f(from);
                for k in 1..40000 {
                    let v = from + k as f64 * step;
                    let i = f(v);
                    // (beta is below 2 mA/V^2 and the voltages below 5 V: no slope reaches 10 mS)
                    assert!((i - last).abs() < 1e-2 * step, "{name}: {what} jumps at {v}: {last} to {i}");
                    last = i;
                }
            };
            for vbs in [-1.0, 0.0, 0.3, 0.5] {
                sweep(&|v| op.eval(v, 0.5, vbs).ids, -0.5, "id(vgs)");
                sweep(&|v| op.eval(1.5, v, vbs - v.min(0.0)).ids, -1.0, "id(vds)");
            }
        }
        // and the smallest steps find no step either: below, at and above the threshold
        let op = at(&model(2.0, true, &[("vto", 0.7), ("kp", 5e-5), ("gamma", 1.5), ("phi", 0.7), ("tox", 45e-9)]), 27.0);
        let von = op.eval(1.0, 1.0, 0.4).von;
        let (below, above) = (op.eval(von - 1e-9, 1.0, 0.4).ids, op.eval(von + 1e-9, 1.0, 0.4).ids);
        assert!((above - below).abs() < 1e-11 && above > 0.0, "{below} {above}");
    }

    /// Baum's saturation voltage: there the carriers move at `vmax`, so that the current is `W vmax`
    /// times the mobile charge at the drain, `cox (vgs - vbi - vds - gamma sqrt(vds + phi - vbs))`.
    /// The root is found for a slow and for a fast channel (for the latter SPICE's closed solution of
    /// the quartic misses it, and it runs the device without `vmax`).
    #[test]
    fn saturation_velocity_of_level_2() {
        for (vmax, l) in [(2e4, 1e-6), (5e4, 2e-6), (2e5, 5e-6), (1e6, 10e-6)] {
            let m = model(2.0, true, &[("vto", 0.7), ("gamma", 0.5), ("phi", 0.7), ("tox", 20e-9), ("uo", 600.0), ("vmax", vmax)]);
            let cox = crate::circuit::EPS_OX / 20e-9;
            let op = MosOp::new(&m, 10e-6, l, 0.0, 0.0, 0.0, 0.0, 1.0, 27.0, 27.0);
            // (kp of the default card is that of the mobility: uo cox)
            let op = MosOp { beta: 600e-4 * cox * 10e-6 / l, ..op };
            for (vgs, vbs) in [(1.0, 0.0), (2.0, -1.0), (4.0, -3.0)] {
                let vdsat = op.eval(vgs, 5.0, vbs).vdsat;
                let id = op.eval(vgs, vdsat, vbs).ids;
                let charge = cox * (vgs - op.vbi - vdsat - 0.5 * (vdsat + 0.7 - vbs).sqrt());
                assert!(vdsat > 0.0 && (id / (10e-6 * vmax * charge) - 1.0).abs() < 1e-6, "vmax {vmax}, vgs {vgs}, vbs {vbs}: id {id}, {}", 10e-6 * vmax * charge);
            }
        }
    }
}
