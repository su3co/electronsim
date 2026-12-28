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

/// Noise extraction at the reference width. Flat arrays are ordered by
/// increasing temperature, |Vds|, then |Vgs| (gate index varies fastest).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoiseTable {
    pub temperature:Vec<f64>,
    pub drain:Vec<f64>,
    pub gate:Vec<f64>,
    pub white_ratio:Vec<f64>,
    pub gate_flicker:Vec<f64>,
    /// PSP white PSD at the card's own drain current, divided by the card
    /// thermal PSD, on the warm bias plane.
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub room_white_ratio:Vec<f64>,
    /// Warm gate-referred spectrum with the measured temperature transfer.
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub measured_gate_flicker:Vec<f64>,
}

fn weights(axis:&[f64],v:f64) -> [(usize,f64);2] {
    let hi=axis.partition_point(|x| *x<v).min(axis.len()-1);
    let lo=hi.saturating_sub(1);
    let b=if hi==lo {0.} else {((v-axis[lo])/(axis[hi]-axis[lo])).clamp(0.,1.)};
    [(lo,1.-b),(hi,b)]
}

/// Suppression of shot noise relative to 2q|Id| plus the chord-resistance
/// thermal term. The measured equilibrium factor is constrained to unity.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotNoise {
    pub temperature:Vec<f64>,
    pub drain:Vec<f64>,
    pub gate:Vec<f64>,
    pub fano:Vec<f64>,
}

impl ShotNoise {
    fn validate(&self) -> Result<()> {
        let axes=[&self.temperature,&self.drain,&self.gate];
        ensure!(axes.iter().all(|a| !a.is_empty() && a.iter().all(|x| x.is_finite()) && a.windows(2).all(|p| p[0]<p[1]))
            && self.temperature.len()>=2 && self.temperature[0]>0. && self.temperature.last()==Some(&300.)
            && self.drain[0]==0., "invalid EKV shot noise axes");
        ensure!(axes.iter().try_fold(1usize,|n,a| n.checked_mul(a.len()))==Some(self.fano.len())
            && self.fano.iter().all(|x| *x>0. && *x<=1.)
            && self.fano.chunks_exact(self.gate.len()*self.drain.len()).all(|row| row[..self.gate.len()].iter().all(|x| *x==1.)),
            "EKV shot noise needs a suppression factor in (0,1] per point and unity at equilibrium");
        Ok(())
    }

    fn factor(&self,t:f64,vd:f64,vg:f64) -> f64 {
        let mut f=0.;
        for (i,a) in weights(&self.temperature,t) {
            for (j,b) in weights(&self.drain,vd) {
                for (l,c) in weights(&self.gate,vg) {
                    f+=a*b*c*self.fano[(i*self.drain.len()+j)*self.gate.len()+l];
                }
            }
        }
        f
    }
}

impl NoiseTable {
    fn validate(&self) -> Result<()> {
        let axes=[&self.temperature,&self.drain,&self.gate];
        ensure!(axes.iter().all(|a| !a.is_empty() && a.iter().all(|v| v.is_finite()) && a.windows(2).all(|p| p[1]>p[0])),
            "EKV noise axes must be finite and strictly increasing");
        ensure!(self.temperature[0]>0. && self.drain[0]>=0.,"invalid EKV noise temperature or drain magnitude");
        let count=axes.iter().try_fold(1usize,|n,a| n.checked_mul(a.len()));
        ensure!([&self.white_ratio,&self.gate_flicker].iter().all(|v| Some(v.len())==count && v.iter().all(|x| *x>0. && x.is_finite())),
            "EKV noise tables need one positive density factor per bias and temperature");
        ensure!(self.measured_gate_flicker.is_empty() || (Some(self.measured_gate_flicker.len())==count &&
            self.measured_gate_flicker.iter().all(|x| *x>0. && x.is_finite())), "invalid EKV measured flicker table");
        if !self.room_white_ratio.is_empty() {
            ensure!(self.temperature.last()==Some(&300.) && self.drain[0]==0. &&
                self.room_white_ratio.len()==self.gate.len()*self.drain.len() &&
                self.room_white_ratio.iter().all(|x| x.is_finite() && *x>0.) &&
                self.room_white_ratio[..self.gate.len()].iter().all(|x| *x==1.),
                "EKV room white calibration requires a 300 K bias plane with unit equilibrium ratios");
        }
        Ok(())
    }

    fn interpolate(&self, t:f64, vd:f64, vg:f64, measured:bool, shot:bool) -> (f64,f64) {
        let (mut w,mut k)=(0.,0.);
        for (i,a) in weights(&self.temperature,t) {
            for (j,b) in weights(&self.drain,vd) {
                for (l,c) in weights(&self.gate,vg) {
                    let n=(i*self.drain.len()+j)*self.gate.len()+l;
                    let white=if measured && (shot || i+1==self.temperature.len()) {
                        self.room_white_ratio[j*self.gate.len()+l]
                    } else { self.white_ratio[n] };
                    w+=a*b*c*white.ln();
                    let flicker=if measured && !self.measured_gate_flicker.is_empty() {
                        self.measured_gate_flicker[n]
                    } else { self.gate_flicker[n] };
                    k+=a*b*c*flicker.ln();
                }
            }
        }
        (w.exp(),k.exp())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct Card {
    pub polarity:Polarity,
    /// Geometry at extraction. Older cards assumed a 1 µm width.
    pub width_um:f64,
    pub length_um:Option<f64>,
    /// Input-referred flicker PSD at 1 Hz, V²/Hz at the reference width.
    pub kf:f64,
    /// 0 selects the device grid, 1 selects the measurement calibration.
    #[serde(skip_serializing_if="is_zero")]
    pub noisemod:f64,
    #[serde(skip_serializing_if="Option::is_none")]
    pub noise:Option<NoiseTable>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub shot:Option<ShotNoise>,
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
    /// Fractional length modulation per natural logarithm of the drain-field ratio.
    pub clm:f64,
    /// Additional room-temperature channel-length modulation coefficient.
    pub clm_thermal:f64,
    /// Characteristic drain voltage of the high-field region.
    pub clm_voltage:f64,
    /// Total channel oxide capacitance in F.
    pub cox_wl:f64,
    /// Gate overlap capacitance of each end in F.
    pub overlap:f64,
}

fn is_zero(v:&f64) -> bool { *v==0. }

impl Default for Card {
    fn default() -> Self {
        Self { polarity:Polarity::N,width_um:1.,length_um:None,kf:0.,noisemod:0.,noise:None,shot:None,vth0:0.45,vth_linear:-0.12,vth_gap:-0.05,slope:1.15,tail_ev:0.002,
            beta0:0.004,phonon:1.,phonon_power:1.5,slope_room:1.15,coulomb:0.5,theta:0.5,theta_phonon:0.5,roughness:1.,velocity:1.,dibl:0.02,clm:0.,clm_thermal:0.,clm_voltage:0.2,cox_wl:3.5e-15,overlap:1e-16 }
    }
}

#[derive(Clone,Debug,Serialize)]
pub struct OperatingPoint {
    pub id:f64,
    /// Mobility times the mean mobile channel charge divided by length².
    /// Its product with 4 kT is the one-sided thermal current spectrum.
    pub noise_conductance:f64,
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
        if let Some(table)=&self.noise {table.validate()?;}
        if let Some(table)=&self.shot {table.validate()?;}
        ensure!(self.noisemod==0. || (self.noisemod==1. &&
            self.noise.as_ref().is_some_and(|n| !n.room_white_ratio.is_empty())),
            "EKV noisemod must be 0 (grid) or 1 with a measured noise calibration");
        ensure!(self.width_um.is_finite() && self.width_um>0.
            && self.length_um.is_none_or(|l|l.is_finite() && l>0.) && self.kf.is_finite() && self.kf>=0., "invalid EKV reference geometry or flicker coefficient");
        ensure!([self.vth0,self.vth_linear,self.vth_gap].iter().all(|v| v.is_finite())
            && [self.tail_ev,self.phonon,self.coulomb,self.theta,self.theta_phonon,self.roughness,self.velocity,self.dibl,self.clm,self.clm_thermal,self.clm_voltage,self.overlap].iter().all(|v| v.is_finite() && *v>=0.)
            && self.phonon_power.is_finite() && self.phonon_power>0. && self.slope_room.is_finite() && self.slope_room>=1.
            && self.slope.is_finite() && self.slope>=1. && self.beta0.is_finite() && self.beta0>0.
            && self.cox_wl.is_finite() && self.cox_wl>0., "invalid cryogenic EKV card");
        Ok(())
    }

    /// Return white drain current PSD and its 1/f coefficient (A²/Hz at 1 Hz).
    pub fn drain_noise(&self, t:f64, volts:[f64;4], op:&OperatingPoint) -> (f64,f64) {
        let sign=if self.polarity==Polarity::N {1.} else {-1.};
        let [d,g,s,_]=volts.map(|v| sign*v);
        let (vd,vg)=((d-s).abs(),g-d.min(s));
        let measured=self.noisemod==1.;
        let (ratio,kf)=self.noise.as_ref().map_or((1.,self.kf),|table| table.interpolate(t,vd,vg,measured,self.shot.is_some()));
        let kt4=4.*crate::circuit::BOLTZMANN*t;
        let mut white=kt4*op.noise_conductance*ratio;
        if measured && t<300. && vd>0. && let Some(shot)=&self.shot {
            // Ohmori & Amakawa, TED 68 (2021), Eqs. 2 and 4. Under
            // reversal, differentiate at the higher signed end of the channel.
            let g=op.did_dv[if d>s {0} else {2}].abs();
            let chord=op.id.abs()/vd;
            let thermal=if chord>0. {kt4*g*(g/chord)} else {kt4*op.noise_conductance};
            let cold=shot.factor(t,vd,vg)*(2.*1.602176634e-19*op.id.abs()+thermal);
            // The highest cold measurement is the last knot before 300 K.
            // Join its source to the warm kit calibration continuously.
            let last_cold=shot.temperature[shot.temperature.len()-2];
            let warm=((t-last_cold)/(300.-last_cold)).clamp(0.,1.);
            white=(1.-warm)*cold+warm*white;
        }
        (white,kf*op.did_dv[1].powi(2))
    }

    pub fn evaluate(&self, temperature:f64, volts:[f64;4]) -> Result<OperatingPoint> {
        self.validate()?;
        ensure!(temperature>0. && temperature.is_finite() && volts.iter().all(|v| v.is_finite()),"invalid temperature or terminal voltage");
        let op = self.at(temperature,volts);
        ensure!(op.id.is_finite() && op.ln_abs_id.is_none_or(f64::is_finite) && op.noise_conductance.is_finite()
            && op.charge.iter().chain(&op.did_dv).chain(op.dq_dv.iter().flatten()).all(|v|v.is_finite()),"compact model left its finite evaluation range");
        Ok(op)
    }

    pub(crate) fn at(&self, temperature:f64, volts:[f64;4]) -> OperatingPoint {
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
        // In a gated high-field region the drain perturbation decays
        // exponentially along the channel. Its extent grows logarithmically
        // with the drain field beyond the end of the gradual channel.
        // Regularize both fields at the same voltage for smooth reversal.
        let log_field = |v:Dual<4>| {
            let voltage=v.v.hypot(u.hypot(self.clm_voltage));
            v.chain(voltage.ln(),(v.v/voltage)/voltage)
        };
        let depleted = log_field(vds)-log_field(channel_drop);
        // The gradual-channel shortening applies to the drift fraction of
        // the EKV transport integral. DIBL acts on the diffusion current.
        let modulation = depleted*((qs+qd)/total)*(self.clm+self.clm_thermal*t)+1.;
        // Shortening also increases the longitudinal field at the same drop.
        let resistance = resistance+abs_drop*velocity*(modulation-1.);
        let id = diff*total*(sign*scale)*modulation/resistance;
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
        let qmean = (qs.v+qd.v)*0.5+(qs.v-qd.v)*((qs.v-qd.v)/total.v)/6.;
        OperatingPoint { id:id.v, noise_conductance:2.*slope*self.beta0*u*qmean*modulation.v/resistance.v,
            ln_abs_id:(vds.v!=0.).then(|| scale.ln()+log_diff+total.v.ln()+modulation.v.ln()-resistance.v.ln()),
            did_dv:id.d,charge:charges.map(|q|q.v),dq_dv:charges.map(|q|q.d) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversing_a_symmetric_drain_drive_interchanges_the_charges_and_their_slopes() {
        for polarity in [Polarity::N,Polarity::P] {
            let sign=if polarity==Polarity::N {1.} else {-1.};
            let card=Card { polarity,..Card::default() };
            for t in [300.,77.,4.2,1.] {
                let r=t/300.;
                let threshold=card.vth0+card.vth_linear*r+card.vth_gap*r*r*936./(t+636.);
                for gate in [threshold-0.02,threshold,threshold+0.15] {
                    let at=|h| card.evaluate(t,[h,sign*gate,-h,0.]).unwrap();
                    let center=at(0.);
                    for h in [1e-2,1e-6,1e-12] {
                        let (a,b)=(at(h),at(-h));
                        assert!((a.id+b.id).abs()<a.id.abs()*1e-9+1e-30);
                        for (i,ri) in [2,1,0,3].into_iter().enumerate() {
                            assert!((a.charge[i]-b.charge[ri]).abs()<1e-28);
                            assert!((a.did_dv[i]+b.did_dv[ri]).abs()<1e-15);
                            for (j,rj) in [2,1,0,3].into_iter().enumerate() {
                                assert!((a.dq_dv[i][j]-b.dq_dv[ri][rj]).abs()<1e-27);
                            }
                        }
                        if h==1e-12 {
                            let slope=center.did_dv[0]-center.did_dv[2];
                            for j in 0..4 {
                                assert!((a.did_dv[j]-center.did_dv[j]).abs()<1e-8*slope.abs()+1e-25);
                                for k in 0..4 { assert!((a.dq_dv[k][j]-center.dq_dv[k][j]).abs()<1e-23); }
                            }
                            assert!((a.id/h-slope).abs()<1e-8*slope.abs()+1e-25);
                            assert!((a.did_dv[0]-a.did_dv[2]-slope).abs()<1e-8*slope.abs()+1e-25);
                        }
                    }
                }
                // Cross the depletion tangent at finite drain current.
                let u=(8.617333262e-5*t).hypot(card.tail_ev);
                let gate=threshold-card.dibl*(0.05_f64.hypot(u)-u);
                let at=|dv| card.evaluate(t,[sign*0.05,sign*(gate+dv),0.,0.]).unwrap();
                let (lo,hi)=(at(-1e-10),at(1e-10));
                for (a,b) in lo.dq_dv.iter().flatten().zip(hi.dq_dv.iter().flatten()) {
                    assert!((a-b).abs()<2e-21);
                }
                for j in 0..4 { assert!((lo.did_dv[j]-hi.did_dv[j]).abs()<1e-11); }

            }
        }
    }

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
