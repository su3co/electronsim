//! Joint extraction from I-V and gate C-V data. MPFIT (MINPACK's
//! Levenberg–Marquardt method) solves for dimensionless parameter values.
use anyhow::{Result,ensure};
use electronsim_core::models::cryo_ekv::Card;
use rmpfit::{MPError,MPFitter,MPPar,MPResult,MPSuccess};
use serde::{Deserialize,Serialize};
use std::collections::BTreeMap;

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    pub temperature:f64,
    /// Voltages in D, G, S, B order. The SOI back electrode occupies B.
    pub volts:Vec<[f64;4]>,
    #[serde(default)]
    pub id:Option<Vec<f64>>,
    #[serde(default)]
    pub cgg:Option<Vec<f64>>,
}

#[derive(Clone,Debug,Deserialize,Serialize)]
#[serde(default,deny_unknown_fields)]
pub struct Settings {
    pub initial:Card,
    /// Geometry width in micrometres, for classifying currents in A/µm.
    pub width_um:f64,
    /// Gate length of the measured device, when supplied.
    pub length_um:Option<f64>,
    pub floor_current:f64,
    pub weak_current:f64,
    /// Include secant gm/Id from consecutive transfer points above the floor.
    pub fit_gm_over_id:bool,
    /// Include output conductance from adjacent drain-bias points.
    pub fit_gds:bool,
    /// Relative scale for saturation output conductance.
    pub gds_scale:f64,
    /// Residual scales in decades (weak current) and fractions (all other data).
    pub weak_scale:f64,
    pub relative_scale:f64,
}

impl Default for Settings {
    fn default() -> Self { Self { initial:Card::default(),width_um:1.,length_um:None,floor_current:1e-15,weak_current:1e-7,fit_gm_over_id:false,fit_gds:false,gds_scale:0.2,weak_scale:0.3,relative_scale:0.1 } }
}

#[derive(Clone,Copy,Debug,Serialize)]
#[serde(rename_all="snake_case")]
pub enum Quantity { WeakCurrent, StrongCurrent, GateCapacitance, GmOverId, OutputConductance }

#[derive(Debug,Serialize)]
pub struct Residual {
    pub curve:usize,
    pub point:usize,
    pub quantity:Quantity,
    pub measured:f64,
    pub predicted:f64,
    /// Decades for weak current, fraction for strong current, gm/Id and Cgg.
    pub residual:f64,
}

#[derive(Debug,Serialize)]
pub struct Fit {
    pub card:Card,
    /// Local linearized one-sigma errors, rescaled by residual scatter.
    pub standard_errors:BTreeMap<&'static str,Option<f64>>,
    pub residuals:Vec<Residual>,
    pub converged:bool,
    pub termination:String,
    pub iterations:usize,
}

const COUNT:usize=20;
const NAMES:[&str;COUNT]=[
    "vth0","vth_linear","vth_gap","slope","tail_ev","beta0","phonon","theta","roughness",
    "velocity","dibl","cox_wl","overlap","phonon_power","slope_room","coulomb","theta_phonon","clm","clm_thermal","clm_voltage",
];

struct Data {
    curve:usize,
    point:usize,
    t:f64,
    volt:[f64;4],
    quantity:Quantity,
    previous_voltage:Option<f64>,
    measured:f64,
}

struct Problem {
    data:Vec<Data>,
    initial:Card,
    scale:[f64;COUNT],
    limits:Vec<MPPar>,
    weak_scale:f64,
    relative_scale:f64,
    gds_scale:f64,
}

fn values(c:&Card) -> [f64;COUNT] {
    [c.vth0,c.vth_linear,c.vth_gap,c.slope,c.tail_ev,c.beta0,c.phonon,c.theta,c.roughness,c.velocity,c.dibl,c.cox_wl,c.overlap,c.phonon_power,c.slope_room,c.coulomb,c.theta_phonon,c.clm,c.clm_thermal,c.clm_voltage]
}

impl Problem {
    fn card(&self,x:&[f64]) -> Card {
        let [vth0,vth_linear,vth_gap,slope,tail_ev,beta0,phonon,theta,roughness,velocity,dibl,cox_wl,overlap,phonon_power,slope_room,coulomb,theta_phonon,clm,clm_thermal,clm_voltage] =
            std::array::from_fn(|j|x[j]*self.scale[j]);
        Card { polarity:self.initial.polarity,vth0,vth_linear,vth_gap,slope,tail_ev,beta0,phonon,theta,roughness,velocity,dibl,cox_wl,overlap,phonon_power,slope_room,coulomb,theta_phonon,clm,clm_thermal,clm_voltage,..self.initial.clone() }
    }
}

impl Data {
    fn residual(&self, card:&Card) -> Result<(f64,f64)> {
        let op = card.evaluate(self.t,self.volt)?;
        Ok(match self.quantity {
            Quantity::WeakCurrent => (op.id,(op.ln_abs_id.unwrap()-self.measured.abs().ln())/std::f64::consts::LN_10),
            Quantity::StrongCurrent => (op.id,op.id/self.measured-1.),
            Quantity::GmOverId => {
                let mut previous=self.volt;
                previous[1]=self.previous_voltage.unwrap();
                let prev=card.evaluate(self.t,previous)?;
                let delta=op.ln_abs_id.unwrap()-prev.ln_abs_id.unwrap();
                let gm_over_id=2.*(0.5*delta).tanh()/(self.volt[1]-previous[1]);
                (gm_over_id,gm_over_id/self.measured-1.)
            }
            Quantity::OutputConductance => {
                let mut previous=self.volt;
                previous[0]=self.previous_voltage.unwrap();
                let prev=card.evaluate(self.t,previous)?;
                let gd=(op.id-prev.id)/(self.volt[0]-previous[0]);
                (gd,gd/self.measured-1.)
            }
            Quantity::GateCapacitance => (op.dq_dv[1][1],op.dq_dv[1][1]/self.measured-1.),
        })
    }
}

impl MPFitter for Problem {
    fn eval(&mut self,x:&[f64],deviates:&mut [f64]) -> MPResult<()> {
        let card = self.card(x);
        for (d,r) in self.data.iter().zip(deviates) {
            let scale=if matches!(d.quantity,Quantity::WeakCurrent) {self.weak_scale} else if matches!(d.quantity,Quantity::OutputConductance) {self.gds_scale} else {self.relative_scale};
            *r=d.residual(&card).map_err(|_|MPError::Eval)?.1/scale;
        }
        Ok(())
    }
    fn number_of_points(&self) -> usize { self.data.len() }
    fn parameters(&self) -> &[MPPar] { &self.limits }
}

pub fn extract(curves:&[Curve], settings:&Settings) -> Result<Fit> {
    settings.initial.validate()?;
    let (width,lo,cut)=(settings.width_um,settings.floor_current,settings.weak_current);
    ensure!(width.is_finite() && width>0. && lo>0. && cut.is_finite() && cut>lo,"need positive width and ordered current windows");
    ensure!([settings.weak_scale,settings.relative_scale,settings.gds_scale].iter().all(|s| s.is_finite() && *s>0.),"residual scales must be finite and positive");
    let mut data=Vec::new();
    for (k,curve) in curves.iter().enumerate() {
        let len=curve.volts.len();
        ensure!(curve.temperature>0. && curve.temperature.is_finite() && len>0 && (curve.id.is_some() || curve.cgg.is_some()),
            "curve {k} needs temperature, voltages and measurements");
        ensure!(curve.id.iter().chain(&curve.cgg).all(|v| v.len()==len && v.iter().all(|v| v.is_finite())),"invalid measurement array in curve {k}");
        for (i,&volt) in curve.volts.iter().enumerate() {
            ensure!(volt.iter().all(|v|v.is_finite()),"invalid voltages in curve {k}");
            let mut add = |quantity,measured,previous_voltage| data.push(Data { curve:k,point:i,t:curve.temperature,volt,quantity,measured,previous_voltage });
            if let Some(id) = &curve.id {
                let current = id[i].abs()/width;
                if current>=lo {
                    ensure!(id[i].signum()==(volt[0]-volt[2]).signum() && volt[0]!=volt[2],"drain current must have the sign of Vds at curve {k}, point {i}");
                    add(if current<=cut {Quantity::WeakCurrent} else {Quantity::StrongCurrent},id[i],None);
                    if settings.fit_gds && i>0 && id[i-1].abs()/width>=lo {
                        let prev=curve.volts[i-1];
                        if volt[0]!=prev[0] && volt[1..]==prev[1..] {
                            let gd=(id[i]-id[i-1])/(volt[0]-prev[0]);
                            // Beyond pinch-off the incremental conductance is a small
                            // fraction of the DC (chord) conductance.
                            if gd>0. && (gd*(volt[0]-volt[2])/id[i]).abs()<0.1 { add(Quantity::OutputConductance,gd,Some(prev[0])); }
                        }
                    }
                    if settings.fit_gm_over_id && i>0 && id[i-1].abs()/width>=lo {
                        let prev=curve.volts[i-1];
                        let dv=volt[1]-prev[1];
                        if dv!=0. && [0,2,3].iter().all(|&j|volt[j]==prev[j]) && id[i]!=id[i-1] {
                            let delta=id[i].abs().ln()-id[i-1].abs().ln();
                            let gm_over_id=2.*(0.5*delta).tanh()/dv;
                            if gm_over_id!=0. { add(Quantity::GmOverId,gm_over_id,Some(prev[1])); }
                        }
                    }
                }
            }
            if let Some(c)=&curve.cgg {
                ensure!(c[i]>0.,"Cgg must be positive at curve {k}, point {i}");
                add(Quantity::GateCapacitance,c[i],None);
            }
        }
    }
    ensure!(!settings.fit_gds || data.iter().any(|d| matches!(d.quantity,Quantity::OutputConductance)),
        "fit_gds needs saturation output intervals above the current floor");
    let free_parameters=if settings.fit_gds { COUNT } else { COUNT-3 };
    ensure!(data.len()>free_parameters,"insufficient observations to extract a card");
    ensure!(data.iter().any(|d| matches!(d.quantity,Quantity::GateCapacitance)) &&
        data.iter().any(|d| matches!(d.quantity,Quantity::StrongCurrent)),"the extraction needs both current and gate C-V");
    let initial=Card { width_um:width,length_um:settings.length_um.or(settings.initial.length_um),..settings.initial.clone() };
    initial.validate()?;
    ensure!(initial.phonon_power>=0.05,"extraction needs an initial phonon_power of at least 0.05");
    let scale=[1.,0.1,0.1,1.,0.003,initial.beta0,1.,1.,1.,1.,0.05,initial.cox_wl,initial.cox_wl,1.,1.,1.,1.,0.1,0.1,0.2];
    let mut limits:Vec<_>=(0..COUNT).map(|_| MPPar::default()).collect();
    for (j,p) in limits.iter_mut().enumerate().skip(3) {
        p.limited_low=true;
        p.limit_low=match NAMES[j] {
            "slope"|"slope_room"=>1.,
            // A zero power makes the phonon rate indistinguishable from
            // the constant mobility. Keep the fitted power away from that limit.
            "phonon_power"=>0.05,
            "beta0"|"cox_wl"=>1e-12,
            _=>0.,
        };
    }
    // Preserve the original extraction when only transfer and C-V data are
    // supplied. Length modulation needs independent drain-bias observations.
    for j in COUNT-3..COUNT { limits[j].fixed=!settings.fit_gds; }
    let mut x=values(&initial);
    for (p,s) in x.iter_mut().zip(scale) { *p/=s; }
    let mut problem=Problem { data,initial,scale,limits,weak_scale:settings.weak_scale,relative_scale:settings.relative_scale,gds_scale:settings.gds_scale };
    let status=problem.mpfit(&mut x).map_err(|e| anyhow::anyhow!("compact-model least squares: {e:?}"))?;
    let card=problem.card(&x);
    let scatter=(status.best_norm/(status.n_func-status.n_free) as f64).sqrt();
    let standard_errors=(0..COUNT).map(|j| {
        let error=status.xerror[j]*scale[j]*scatter;
        let bound=problem.limits[j].limited_low && x[j]<=problem.limits[j].limit_low+1e-10;
        (NAMES[j],(!bound && status.xerror[j]>0. && error.is_finite()).then_some(error))
    }).collect();
    let mut residuals=Vec::with_capacity(problem.data.len());
    for d in &problem.data {
        let (predicted,residual)=d.residual(&card)?;
        residuals.push(Residual { curve:d.curve,point:d.point,quantity:d.quantity,measured:d.measured,predicted,residual });
    }
    Ok(Fit { card,standard_errors,residuals,iterations:status.n_iter,converged:!matches!(status.success,MPSuccess::NotDone|MPSuccess::MaxIter),
        termination:format!("{:?}",status.success) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracting_synthetic_curves_recovers_one_card_across_temperatures() {
        let card=Card { vth0:0.48,vth_linear:-0.1,vth_gap:-0.06,slope:1.18,tail_ev:0.0035,
            beta0:0.003,phonon:1.3,phonon_power:1.7,slope_room:1.22,coulomb:0.75,theta_phonon:0.7,theta:0.4,roughness:1.2,velocity:0.8,dibl:0.0025,clm:0.06,clm_thermal:0.03,clm_voltage:0.12,cox_wl:4e-15,overlap:2e-16,..Card::default() };
        let mut curves=Vec::new();
        for t in [300.,150.,77.,4.2] {
            for vd in [0.01,0.1,0.6] {
                let volts:Vec<_>=(0..22).map(|i|[vd,i as f64/20.,0.,0.]).collect();
                let ops:Vec<_>=volts.iter().map(|&v|card.evaluate(t,v).unwrap()).collect();
                curves.push(Curve { temperature:t, volts,id:Some(ops.iter().map(|p|p.id).collect()),
                    cgg:Some(ops.iter().map(|p|p.dq_dv[1][1]).collect()) });
            }
        }
        for t in [300.,77.,4.2] {
            let volts:Vec<_>=(1..18).map(|i|[i as f64/20.,0.6,0.,0.]).collect();
            let id=volts.iter().map(|&v|card.evaluate(t,v).unwrap().id).collect();
            curves.push(Curve { temperature:t,volts,id:Some(id),cgg:None });
        }
        let fit=extract(&curves,&Settings { fit_gds:true,..Settings::default() }).unwrap();
        assert!(fit.converged,"{}",fit.termination);
        for ((a,b),name) in values(&fit.card).into_iter().zip(values(&card)).zip(NAMES) {
            assert!((a/b-1.).abs()<0.01,"{name}: {a} vs {b}");
        }
    }
}
