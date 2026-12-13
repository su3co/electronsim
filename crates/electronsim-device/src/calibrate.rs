//! Fit one planar cross-section to measured currents at one temperature.
//! Source and drain access resistances are in Ω µm per terminal.
use crate::device::Mosfet;
use crate::material::{Material,Physics};
use crate::solve::{Controls,Simulation};
use anyhow::{Result,bail,ensure};
use std::collections::HashSet;
use rmpfit::{MPConfig,MPError,MPFitter,MPPar,MPResult,MPSuccess};
use serde::{Deserialize,Serialize};

#[derive(Clone,Deserialize,Serialize)]
#[serde(deny_unknown_fields)]
pub struct CrossSection {
    pub structure:Mosfet,
    #[serde(default)]
    pub physics:Physics,
    #[serde(default)]
    pub access_ohm_um:f64,
    /// Shift of the native gate barrier (which follows the Si gap for pMOS).
    #[serde(default)]
    pub barrier_shift:f64,
}

impl CrossSection {
    fn simulation(&self,t:f64) -> Result<Simulation> {
        ensure!(self.access_ohm_um.is_finite() && self.access_ohm_um>=0. && self.barrier_shift.is_finite(),"invalid access resistance or gate barrier");
        let mat=Material::silicon(t,&self.physics)?;
        let mut mos=self.structure.clone();
        mos.gate_barrier=Some(mos.gate_barrier.unwrap_or(if mos.channel=="p" {mat.gap} else {0.})+self.barrier_shift);
        let mut sim=Simulation::new(mos.build(mat.gap)?,mat,Controls::default())?;
        sim.solve(&[0.;4])?;
        Ok(sim)
    }
}

fn at(sim:&mut Simulation, [d,g,s,b]:[f64;4], drop:f64) -> Result<f64> {
    sim.solve(&[s+drop,d-drop,g,b])?;
    Ok(sim.terminals()[1].current)
}

/// Solve the intrinsic device and both equal contact drops. The bracket
/// extends to zero intrinsic Vds, where the channel current vanishes.
pub fn currents(section:&CrossSection,t:f64,volts:&[[f64;4]]) -> Result<Vec<f64>> {
    ensure!(volts.iter().flatten().all(|x| x.is_finite()),"terminal voltages must be finite");
    let mut sim=section.simulation(t)?;
    let r=section.access_ohm_um/(section.structure.width*1e4);
    volts.iter().map(|&v| {
        let i0=at(&mut sim,v,0.)?;
        if r==0. || r*i0==0. { return Ok(i0); }
        let limit=(v[0]-v[2])*0.5;
        if limit==0. { return Ok(i0); }
        let (mut lo,mut hi)=(0.,1.);
        let (mut prev,mut fprev)=(1.,-limit);
        let (mut x,mut f)=(0.,r*i0);
        for _ in 0..50 {
            let secant=x-f*(x-prev)/(f-fprev);
            prev=x; fprev=f;
            x=if secant>lo && secant<hi {secant} else {(lo+hi)*0.5};
            let i=at(&mut sim,v,x*limit)?;
            f=r*i-x*limit;
            if f.abs()<1e-11+1e-8*(r*i).abs() { return Ok(i); }
            if f*limit>0. {lo=x;} else {hi=x;}
        }
        bail!("series voltage did not converge at {v:?}")
    }).collect()
}

#[derive(Clone,Copy,Deserialize,Hash,PartialEq,Eq)]
#[serde(rename_all="snake_case")]
pub enum Parameter { PocketDoping, PocketReach, PocketDepth, ChannelDoping, GateLength, SubstrateDoping, BarrierShift, JunctionDepth, Overlap, AccessOhmUm, SurfaceScatterers, SaturationVelocityScale }

#[derive(Deserialize)]
pub struct Knob { parameter:Parameter, initial:f64, min:f64, max:f64, step:f64 }

impl Parameter {
    fn assign(self,c:&mut CrossSection,x:f64) {
        match self {
            Self::PocketDoping=>c.structure.pocket_doping=x,
            Self::PocketReach=>c.structure.pocket_reach=x,
            Self::PocketDepth=>c.structure.pocket_depth=x,
            Self::ChannelDoping=>c.structure.channel_doping=Some(x),
            Self::GateLength=>c.structure.gate_length=x,
            Self::SubstrateDoping=>c.structure.substrate_doping=x,
            Self::BarrierShift=>c.barrier_shift=x,
            Self::JunctionDepth=>c.structure.junction_depth=x,
            Self::Overlap=>c.structure.overlap=x,
            Self::AccessOhmUm=>c.access_ohm_um=x,
            Self::SaturationVelocityScale=>c.physics.saturation_velocity_scale=x,
            Self::SurfaceScatterers=>c.physics.surface_scatterers=x,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    section:CrossSection, temperature:f64, volts:Vec<[f64;4]>, id:Vec<f64>, knobs:Vec<Knob>,
    /// Drawn length minus the reference drawn length at each bias, in cm.
    #[serde(default)]
    length_offsets_cm:Vec<f64>,
}

impl Data {
    fn section(&self,x:&[f64]) -> CrossSection {
        let mut c=self.section.clone();
        for (j,k) in self.knobs.iter().enumerate() { k.parameter.assign(&mut c,k.min+x[j]*(k.max-k.min)); }
        c
    }
    fn residuals(&self,x:&[f64],out:&mut [f64]) -> Result<()> {
        let c=self.section(x);
        let width=c.structure.width*1e4;
        let r=c.access_ohm_um/width;
        let offset=|i:usize| self.length_offsets_cm.get(i).copied().unwrap_or(0.);
        // Consecutive biases at one geometry share the grid and previous solution.
        let mut first=0;
        while first<out.len() {
            let delta=offset(first);
            let mut section=c.clone();
            section.structure.gate_length+=delta;
            let mut sim=section.simulation(self.temperature)?;
            let mut i=first;
            while i<out.len() && offset(i)==delta {
                // Measured current specifies the internal contact voltages during
                // extraction. Forward validation independently solves the load line.
                let measured=self.id[i];
                let predicted=at(&mut sim,self.volts[i],r*measured)?;
                out[i]=if measured.abs()/width<=1e-7 {
                    ((predicted*measured.signum()).max(1e-300)/measured.abs()).log10()/0.3
                } else { (predicted/measured-1.)/0.1 };
                i+=1;
            }
            first=i;
        }
        Ok(())
    }
}

struct Fit<'a> { data:&'a Data, limits:Vec<MPPar>, config:MPConfig, error:Option<anyhow::Error> }

impl MPFitter for Fit<'_> {
    fn eval(&mut self,x:&[f64],out:&mut [f64]) -> MPResult<()> {
        self.data.residuals(x,out).map_err(|e| { self.error=Some(e); MPError::Eval })
    }
    fn number_of_points(&self) -> usize { self.data.id.len() }
    fn parameters(&self) -> &[MPPar] { &self.limits }
    fn config(&self) -> &MPConfig { &self.config }
}

pub fn calibrate(data:&Data) -> Result<serde_json::Value> {
    ensure!(!data.knobs.is_empty() && data.id.len()>data.knobs.len() && data.volts.len()==data.id.len(),"invalid calibration dimensions");
    ensure!(data.volts.iter().zip(&data.id).all(|(v,i)| v.iter().all(|v|v.is_finite()) && i.is_finite() && i*(v[0]-v[2])>0.),"calibration needs signed channel currents at finite biases");
    ensure!(data.length_offsets_cm.is_empty() || (data.length_offsets_cm.len()==data.id.len() && data.length_offsets_cm.iter().all(|d| d.is_finite())),
        "length offsets must be finite and match the number of currents");
    let mut seen=HashSet::new();
    let mut limits=Vec::new();
    let mut x=Vec::new();
    for k in &data.knobs {
        ensure!(seen.insert(k.parameter),"duplicate calibration parameter");
        ensure!(k.min.is_finite() && k.max.is_finite() && k.max>k.min && (k.min..=k.max).contains(&k.initial) && k.step>0. && k.step.is_finite(),"invalid calibration bounds");
        limits.push(MPPar {limited_low:true,limited_up:true,limit_low:0.,limit_up:1.,step:k.step/(k.max-k.min),..MPPar::default()});
        x.push((k.initial-k.min)/(k.max-k.min));
    }
    let mut fit=Fit {data,limits,config:MPConfig {ftol:1e-4,xtol:1e-4,max_iter:40,..MPConfig::default()},error:None};
    let result=fit.mpfit(&mut x).map_err(|e| fit.error.take().unwrap_or_else(||anyhow::anyhow!("device calibration: {e:?}")))?;
    Ok(serde_json::json!({"section":data.section(&x),"converged":!matches!(result.success,MPSuccess::MaxIter|MPSuccess::NotDone),
        "termination":format!("{:?}",result.success),"iterations":result.n_iter,"chi_square":result.best_norm}))
}
