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
    pub floor_current:f64,
    pub weak_current:f64,
}

impl Default for Settings {
    fn default() -> Self { Self { initial:Card::default(),width_um:1.,floor_current:1e-15,weak_current:1e-7 } }
}

#[derive(Clone,Copy,Debug,Serialize)]
#[serde(rename_all="snake_case")]
pub enum Quantity { WeakCurrent, StrongCurrent, GateCapacitance }

#[derive(Debug,Serialize)]
pub struct Residual {
    pub curve:usize,
    pub point:usize,
    pub quantity:Quantity,
    pub measured:f64,
    pub predicted:f64,
    /// Decades for weak current, fraction for strong current and Cgg.
    pub residual:f64,
}

#[derive(Debug,Serialize)]
pub struct Fit {
    pub card:Card,
    pub standard_errors:BTreeMap<&'static str,Option<f64>>,
    pub residuals:Vec<Residual>,
    pub converged:bool,
    pub termination:String,
    pub iterations:usize,
}

const COUNT:usize=13;
const NAMES:[&str;COUNT]=["vth0","vth_linear","vth_gap","slope","tail_ev","beta0","phonon","theta","roughness","velocity","dibl","cox_wl","overlap"];

struct Data {
    curve:usize,
    point:usize,
    t:f64,
    volt:[f64;4],
    quantity:Quantity,
    measured:f64,
}

struct Problem {
    data:Vec<Data>,
    initial:Card,
    scale:[f64;COUNT],
    limits:Vec<MPPar>,
}

fn values(c:&Card) -> [f64;COUNT] {
    [c.vth0,c.vth_linear,c.vth_gap,c.slope,c.tail_ev,c.beta0,c.phonon,c.theta,c.roughness,c.velocity,c.dibl,c.cox_wl,c.overlap]
}

impl Problem {
    fn card(&self,x:&[f64]) -> Card {
        let [vth0,vth_linear,vth_gap,slope,tail_ev,beta0,phonon,theta,roughness,velocity,dibl,cox_wl,overlap] =
            std::array::from_fn(|j|x[j]*self.scale[j]);
        Card { polarity:self.initial.polarity,vth0,vth_linear,vth_gap,slope,tail_ev,beta0,phonon,theta,roughness,velocity,dibl,cox_wl,overlap }
    }
}

impl Data {
    fn residual(&self, card:&Card) -> Result<(f64,f64)> {
        let op = card.evaluate(self.t,self.volt)?;
        Ok(match self.quantity {
            Quantity::WeakCurrent => (op.id,(op.ln_abs_id.unwrap()-self.measured.abs().ln())/std::f64::consts::LN_10),
            Quantity::StrongCurrent => (op.id,op.id/self.measured-1.),
            Quantity::GateCapacitance => (op.dq_dv[1][1],op.dq_dv[1][1]/self.measured-1.),
        })
    }
}

impl MPFitter for Problem {
    fn eval(&mut self,x:&[f64],deviates:&mut [f64]) -> MPResult<()> {
        let card = self.card(x);
        for (d,r) in self.data.iter().zip(deviates) { *r=d.residual(&card).map_err(|_|MPError::Eval)?.1; }
        Ok(())
    }
    fn number_of_points(&self) -> usize { self.data.len() }
    fn parameters(&self) -> &[MPPar] { &self.limits }
}

pub fn extract(curves:&[Curve], settings:&Settings) -> Result<Fit> {
    settings.initial.validate()?;
    let (width,lo,cut)=(settings.width_um,settings.floor_current,settings.weak_current);
    ensure!(width.is_finite() && width>0. && lo>0. && cut.is_finite() && cut>lo,"need positive width and ordered current windows");
    let mut data=Vec::new();
    for (k,curve) in curves.iter().enumerate() {
        let len=curve.volts.len();
        ensure!(curve.temperature>0. && curve.temperature.is_finite() && len>0 && (curve.id.is_some() || curve.cgg.is_some()),
            "curve {k} needs temperature, voltages and measurements");
        ensure!(curve.id.iter().chain(&curve.cgg).all(|v| v.len()==len && v.iter().all(|v| v.is_finite())),"invalid measurement array in curve {k}");
        for (i,&volt) in curve.volts.iter().enumerate() {
            ensure!(volt.iter().all(|v|v.is_finite()),"invalid voltages in curve {k}");
            let mut add = |quantity,measured| data.push(Data { curve:k,point:i,t:curve.temperature,volt,quantity,measured });
            if let Some(id) = &curve.id {
                let current = id[i].abs()/width;
                if current>=lo {
                    ensure!(id[i].signum()==(volt[0]-volt[2]).signum() && volt[0]!=volt[2],"drain current must have the sign of Vds at curve {k}, point {i}");
                    add(if current<=cut {Quantity::WeakCurrent} else {Quantity::StrongCurrent},id[i]);
                }
            }
            if let Some(c)=&curve.cgg {
                ensure!(c[i]>0.,"Cgg must be positive at curve {k}, point {i}");
                add(Quantity::GateCapacitance,c[i]);
            }
        }
    }
    ensure!(data.len()>COUNT,"insufficient observations to extract a card");
    ensure!(data.iter().any(|d| matches!(d.quantity,Quantity::GateCapacitance)) &&
        data.iter().any(|d| matches!(d.quantity,Quantity::StrongCurrent)),"the extraction needs both current and gate C-V");
    let initial=settings.initial.clone();
    let scale=[1.,0.1,0.1,1.,0.003,initial.beta0,1.,1.,1.,1.,0.05,initial.cox_wl,initial.cox_wl];
    let mut limits:Vec<_>=(0..COUNT).map(|_| MPPar::default()).collect();
    for (j,p) in limits.iter_mut().enumerate().skip(3) {
        p.limited_low=true;
        p.limit_low=match j {3=>1.,5|11=>1e-12,_=>0.};
    }
    let mut x=values(&initial);
    for (p,s) in x.iter_mut().zip(scale) { *p/=s; }
    let mut problem=Problem { data,initial,scale,limits };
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
            beta0:0.003,phonon:1.3,theta:0.4,roughness:1.2,velocity:0.8,dibl:0.035,cox_wl:4e-15,overlap:2e-16,..Card::default() };
        let mut curves=Vec::new();
        for t in [300.,150.,77.,4.2] {
            for vd in [0.01,0.1,0.6] {
                let volts:Vec<_>=(0..22).map(|i|[vd,i as f64/20.,0.,0.]).collect();
                let ops:Vec<_>=volts.iter().map(|&v|card.evaluate(t,v).unwrap()).collect();
                curves.push(Curve { temperature:t, volts,id:Some(ops.iter().map(|p|p.id).collect()),
                    cgg:Some(ops.iter().map(|p|p.dq_dv[1][1]).collect()) });
            }
        }
        let fit=extract(&curves,&Settings::default()).unwrap();
        assert!(fit.converged,"{}",fit.termination);
        for ((a,b),name) in values(&fit.card).into_iter().zip(values(&card)).zip(NAMES) {
            assert!((a/b-1.).abs()<0.01,"{name}: {a} vs {b}");
        }
    }
}
