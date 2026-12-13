//! Geometry-specific simplified EKV card, with terminal order D, G, S, B.
//! Enz, Krummenacher & Vittoz (1995), Analog Integrated Circuits and Signal
//! Processing 8, 83–114; charge linearization as in Sallese et al. (2003),
//! Solid-State Electronics 47, 677–683. The source and drain end charges
//! obey 2q + ln q = (Vp - V)/U and their transport integral is q²+q.
//! Ghibaudo et al. (2020), SSE 170, 107820, describe band-tail slope
//! saturation. Here a quadrature interpolation joins its two asymptotes.
//! The mobility and threshold coefficients are extracted for one geometry.
use crate::dual::Dual;
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all="lowercase")]
pub enum Polarity { N, P }

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct Card {
    pub polarity:Polarity,
    /// Cold threshold and its linear and band-gap temperature shifts, in V.
    pub vth0:f64,
    pub vth_linear:f64,
    pub vth_gap:f64,
    /// Cold limit of the depletion slope factor.
    pub slope:f64,
    /// Band-tail energy in eV.
    pub tail_ev:f64,
    /// Cold transport prefactor for this W/L, in A/V².
    pub beta0:f64,
    /// Room-temperature phonon contribution to normalized channel resistance.
    pub phonon:f64,
    pub phonon_power:f64,
    /// Depletion slope factor at room temperature.
    pub slope_room:f64,
    /// Unscreened impurity contribution to normalized channel resistance.
    pub coulomb:f64,
    /// Linear and temperature-dependent surface terms in 1/V.
    pub theta:f64,
    pub theta_phonon:f64,
    /// Quadratic surface term in 1/V².
    pub roughness:f64,
    /// Longitudinal velocity saturation coefficient in 1/V.
    pub velocity:f64,
    /// Drain-induced barrier lowering, V/V.
    pub dibl:f64,
    /// Total channel oxide capacitance in F.
    pub cox_wl:f64,
    /// Gate overlap capacitance of each end in F.
    pub overlap:f64,
}

impl Default for Card {
    fn default() -> Self {
        Self { polarity:Polarity::N,vth0:0.45,vth_linear:-0.12,vth_gap:-0.05,slope:1.15,tail_ev:0.002,
            beta0:0.004,phonon:1.,phonon_power:1.5,slope_room:1.15,coulomb:0.5,theta:0.5,theta_phonon:0.5,roughness:1.,velocity:1.,dibl:0.02,cox_wl:3.5e-15,overlap:1e-16 }
    }
}

#[derive(Clone,Debug,Serialize)]
pub struct OperatingPoint {
    pub id:f64,
    /// None at exactly zero drain bias. Retained below the f64 current floor.
    pub ln_abs_id:Option<f64>,
    pub did_dv:[f64;4],
    pub charge:[f64;4],
    pub dq_dv:[[f64;4];4],
}

fn log_charge(x:Dual<4>) -> Dual<4> {
    let mut y = if x.v<0. {x.v} else {(0.5*x.v+0.5).ln()};
    for _ in 0..12 {
        let q2 = 2.*y.exp();
        let step = (q2+y-x.v)/(1.+q2);
        y -= step;
        if step.abs()<2e-15*y.abs().max(1.) { break; }
    }
    x.chain(y,1./(1.+2.*y.exp()))
}

impl Card {
    pub fn validate(&self) -> Result<()> {
        ensure!([self.vth0,self.vth_linear,self.vth_gap].iter().all(|v| v.is_finite())
            && [self.tail_ev,self.phonon,self.coulomb,self.theta,self.theta_phonon,self.roughness,self.velocity,self.dibl,self.overlap].iter().all(|v| v.is_finite() && *v>=0.)
            && self.phonon_power.is_finite() && self.phonon_power>0. && self.slope_room.is_finite() && self.slope_room>=1.
            && self.slope.is_finite() && self.slope>=1. && self.beta0.is_finite() && self.beta0>0.
            && self.cox_wl.is_finite() && self.cox_wl>0., "invalid cryogenic EKV card");
        Ok(())
    }

    pub fn evaluate(&self, temperature:f64, volts:[f64;4]) -> Result<OperatingPoint> {
        self.validate()?;
        ensure!(temperature>0. && temperature.is_finite() && volts.iter().all(|v| v.is_finite()),"invalid temperature or terminal voltage");
        let sign = if self.polarity==Polarity::N {1.} else {-1.};
        let [d,g,s,b] = std::array::from_fn(|k| Dual::var(volts[k],k)*sign);
        let u = (8.617333262e-5*temperature).hypot(self.tail_ev);
        let t = temperature/300.;
        // Linear work-function shift plus the normalized Varshni Si gap law.
        let threshold = self.vth0+self.vth_linear*t+self.vth_gap*t*t*936./(temperature+636.);
        let vds = d-s;
        let drain_magnitude = vds.chain(vds.v.hypot(u)-u,vds.v/vds.v.hypot(u));
        // The depletion-to-oxide capacitance ratio changes as the substrate cools.
        // Interpolate its two endpoint values over the extraction range.
        let slope = self.slope+(self.slope_room-self.slope)*t.min(1.);
        let drive = g-b-threshold+drain_magnitude*self.dibl;
        // Continue the threshold tangent into subthreshold. In inversion,
        // integrate Cdep proportional to 1/sqrt(surface potential).
        // Eg/q approximates the threshold bending of strongly doped silicon.
        let tc = temperature.min(300.);
        let phi = 1.17-4.73e-4*tc*tc/(tc+636.);
        let vp = if drive.v>0. {
            let root = (drive/phi+slope*slope).sqrt();
            let a = drive/(root+slope);
            a*(a/phi+2.)
        } else { drive/slope };
        let ls = log_charge((vp-(s-b))/u);
        let ld = log_charge((vp-(d-b))/u);
        let (qs,qd) = (ls.exp(),ld.exp());
        let total = qs+qd+1.;
        let delta = vds/u;
        // At zero Vds the charges coincide, but their voltage derivatives
        // differ. Integrate dq/dv at their midpoint for very small steps.
        let (diff,log_diff) = if delta.v.abs()<1e-6 {
            let mean = (qs+qd)*0.5;
            (delta*mean/total,delta.v.abs().ln()+0.5*(ls.v+ld.v)-total.v.ln())
        } else {
            let (hi,lo) = if delta.v>0. {(ls,ld)} else {(ld,ls)};
            let fraction = -(lo-hi).exp_m1();
            (hi.exp()*fraction*delta.v.signum(), hi.v+fraction.v.ln())
        };
        let overdrive = (qs+qd)*(slope*u);
        let channel_drop = diff*(2.*u);
        let abs_drop = channel_drop.chain(channel_drop.v.hypot(1e-9)-1e-9,channel_drop.v/channel_drop.v.hypot(1e-9));
        // A screened impurity contribution decreases as mobile charge fills the channel.
        // Inverse saturation velocity follows the silicon temperature law
        // used by the device solver, normalized at its cold limit.
        let velocity = self.velocity*(1.+0.8*(tc/600.).exp())/1.8;
        let resistance = Dual::c(self.coulomb)/total+overdrive*(self.theta+self.theta_phonon*t)+overdrive*overdrive*self.roughness+abs_drop*velocity+1.+self.phonon*t.powf(self.phonon_power);
        let scale = 2.*slope*self.beta0*u*u;
        let id = diff*total*(sign*scale)/resistance;
        // Ward–Dutton partition in the charge coordinate. The integrand is
        // quartic, so a three-point Gauss rule is exact even at pinch-off.
        let (mut source,mut drain) = (Dual::c(0.),Dual::c(0.));
        for (z,w) in [(0.5-0.6_f64.sqrt()/2.,5./18.),(0.5,4./9.),(0.5+0.6_f64.sqrt()/2.,5./18.)] {
            let q = qd+(qs-qd)*z;
            let x = (qs+q+1.)*(1.-z)/total;
            let element = q*(q*2.+1.)/total*(-2.*slope*u*self.cox_wl*w);
            drain = drain+x*element;
            source = source+(Dual::c(1.)-x)*element;
        }
        let gate = -(drain+source)/slope+(drive-vp-drain_magnitude*(self.dibl*(1.-1./slope)))*self.cox_wl;
        let body = -(gate+drain+source);
        let qgd = (g-d)*self.overlap;
        let qgs = (g-s)*self.overlap;
        let charges = [drain-qgd,gate+qgd+qgs,source-qgs,body].map(|q| q*sign);
        let op = OperatingPoint { id:id.v, ln_abs_id:(vds.v!=0.).then(|| scale.ln()+log_diff+total.v.ln()-resistance.v.ln()),
            did_dv:id.d,charge:charges.map(|q|q.v),dq_dv:charges.map(|q|q.d) };
        ensure!(op.id.is_finite() && op.ln_abs_id.is_none_or(f64::is_finite)
            && op.charge.iter().chain(&op.did_dv).chain(op.dq_dv.iter().flatten()).all(|v|v.is_finite()),"compact model left its finite evaluation range");
        Ok(op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_compact_charges_conserve_charge_and_the_derivatives_follow_the_terminals() {
        let model = Card::default();
        for t in [300.,77.,4.2,0.1] {
            let v = [0.05,0.6,0.,-0.05];
            let op = model.evaluate(t,v).unwrap();
            assert!(op.charge.iter().sum::<f64>().abs()<1e-29);
            for j in 0..4 {
                let mut lo=v; let mut hi=v; lo[j]-=1e-6; hi[j]+=1e-6;
                let (a,b)=(model.evaluate(t,lo).unwrap(),model.evaluate(t,hi).unwrap());
                assert!(((b.id-a.id)/2e-6-op.did_dv[j]).abs()<1e-10);
                for k in 0..4 { assert!(((b.charge[k]-a.charge[k])/2e-6-op.dq_dv[k][j]).abs()<1e-23); }
            }
            let reverse = model.evaluate(t,[v[2],v[1],v[0],v[3]]).unwrap();
            assert!((reverse.id+op.id).abs()<1e-15 && (reverse.charge[0]-op.charge[2]).abs()<1e-28);
        }
        let cold = Card { tail_ev:0.,..model }.evaluate(0.1,[0.05,0.,0.,0.]).unwrap();
        assert!(cold.id==0. && cold.ln_abs_id.unwrap() < -1000.);
    }
}
