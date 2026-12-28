//! Fit one planar cross-section to measured currents at one temperature.
//! Source and drain access resistances are in Ω µm per terminal.
use crate::device::Mosfet;
use crate::material::{Material,Physics};
use crate::solve::{Controls,Simulation,Effort};
use crate::spec::{Output,Point};
use crate::solve::dynamics::{cutoff,noise::NoiseControls};
use electronsim_core::kept::on_own_threads;
use rayon::prelude::*;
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
    fn build(&self,mat:Material,controls:Controls) -> Result<Simulation> {
        ensure!(self.access_ohm_um.is_finite() && self.access_ohm_um>=0. && self.barrier_shift.is_finite(),"invalid access resistance or gate barrier");
        let mut mos=self.structure.clone();
        mos.gate_barrier=Some(mos.gate_barrier.unwrap_or(if mos.channel=="p" {mat.gap} else {0.})+self.barrier_shift);
        Simulation::new(mos.build(mat.gap)?,mat,controls)
    }
    fn simulation(&self,t:f64) -> Result<Simulation> {
        let mut sim=self.build(Material::silicon(t,&self.physics)?,Controls::default())?;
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
    volts.iter().map(|&v| loaded(&mut sim,v,r,0.,&mut Effort::default()).map(|(i,_)|i)).collect()
}

// Solve the external load line. A coarser mesh can supply the first drop.
// Secants stay bracketed between zero drop and zero intrinsic Vds.
fn loaded(sim:&mut Simulation,v:[f64;4],r:f64,guess:f64,effort:&mut Effort) -> Result<(f64,f64)> {
    let [d,g,s,b]=v;
    let mut eval=|drop| -> Result<f64> {
        let e=sim.solve(&[s+drop,d-drop,g,b])?;
        effort.rounds+=e.rounds; effort.factorisations+=e.factorisations;
        effort.steps+=e.steps; effort.retries+=e.retries;
        Ok(sim.terminals()[1].current)
    };
    let limit=(d-s)*0.5;
    let mut i=eval(guess)?;
    if limit==0. || r==0. || r*i==guess {return Ok((i,guess));}
    let mut x=guess/limit;
    let mut f=r*i-guess;
    if guess!=0. && f.abs()<1e-11+1e-8*(r*i).abs() {return Ok((i,guess));}
    let (mut lo,mut hi)=if f*limit>0. {(x,1.)} else {(0.,x)};
    let (mut prev,mut fprev)=(1.,-limit);
    for _ in 0..50 {
        let secant=x-f*(x-prev)/(f-fprev);
        prev=x; fprev=f;
        x=if secant>lo && secant<hi {secant} else {(lo+hi)*0.5};
        i=eval(x*limit)?;
        f=r*i-x*limit;
        if f.abs()<1e-11+1e-8*(r*i).abs() {return Ok((i,x*limit));}
        if f*limit>0. {lo=x;} else {hi=x;}
    }
    bail!("series voltage did not converge at {v:?}")
}

/// Intrinsic admittance and noise at each external bias. Solve on nested
/// meshes at the same physical bias, then linearize the settled fine state.
pub fn spectra(section:&CrossSection,t:f64,volts:&[[f64;4]],frequencies:&[f64],noise:Option<NoiseControls>) -> Result<Output> {
    spectra_with_fields(section,t,volts,frequencies,noise,&crate::solve::fields::FieldSelection::All(false))
}

pub fn spectra_with_fields(section:&CrossSection,t:f64,volts:&[[f64;4]],frequencies:&[f64],noise:Option<NoiseControls>,selection:&crate::solve::fields::FieldSelection) -> Result<Output> {
    selection.validate(volts.len())?;
    let with_axes=(0..volts.len()).any(|i|selection.at(i));
    ensure!(!volts.is_empty() && volts.iter().flatten().all(|x|x.is_finite()),"expected finite external bias points");
    ensure!(!frequencies.is_empty() && frequencies.iter().all(|f|f.is_finite() && *f>0.)
        && frequencies.windows(2).all(|p|p[0]<p[1]),"expected positive, finite, strictly increasing frequencies");
    if let Some(cfg)=&noise {cfg.validate()?;}
    let divisions=section.structure.mesh_divisions;
    let overlap=section.structure.overlap_divisions;
    let windows=&section.structure.mesh_window;
    ensure!(divisions>0 && overlap>0 && windows.iter().all(|w|w.divisions>0),"mesh_divisions, overlap_divisions and mesh_window divisions must be positive");
    let r=section.access_ohm_um/(section.structure.width*1e4);
    let material=Material::silicon(t,&section.physics)?;
    let at_bias=|(index,&v):(usize,&[f64;4])| -> Result<_> {
        let begin=std::time::Instant::now();
        let mut model=section.clone();
        model.structure.mesh_divisions=1;
        model.structure.overlap_divisions=1;
        for w in &mut model.structure.mesh_window {w.divisions=1;}
        let mut sim=model.build(material.clone(),Controls::default())?;
        sim.solve(&[0.;4])?;
        let mut effort=Effort::default();
        let (_,mut drop)=loaded(&mut sim,v,r,0.,&mut effort)?;
        while model.structure.mesh_divisions<divisions || model.structure.overlap_divisions<overlap
            || model.structure.mesh_window.iter().zip(windows).any(|(w,target)|w.divisions<target.divisions) {
            for (w,target) in model.structure.mesh_window.iter_mut().zip(windows) {
                w.divisions=w.divisions.saturating_mul(2).min(target.divisions);
            }
            model.structure.overlap_divisions=model.structure.overlap_divisions.saturating_mul(2).min(overlap);
            model.structure.mesh_divisions=model.structure.mesh_divisions.saturating_mul(2).min(divisions);
            let mut fine=model.build(material.clone(),Controls::default())?;
            fine.start_from_section(&sim);
            std::mem::drop(sim);
            drop=match loaded(&mut fine,v,r,drop,&mut effort) {
                Ok((_,drop))=>drop,
                Err(transfer)=>{
                    // A depleted fine node can acquire a singular tangent at
                    // the interpolated state. Continue from equilibrium with
                    // the gate already biased before applying the drain load.
                    if std::env::var_os("ELECTRONSIM_DEVICE_STEP_LOG").is_some() {eprintln!("retry mesh {} from equilibrium: {transfer:#}",model.structure.mesh_divisions);}
                    std::mem::drop(fine);
                    fine=model.build(material.clone(),Controls::default())?;
                    fine.solve(&[0.;4])?;
                    fine.solve(&[v[2],v[2],v[1],v[3]])?;
                    loaded(&mut fine,v,r,drop,&mut effort)?.1
                }
            };
            sim=fine;
        }
        let dc=begin.elapsed().as_secs_f64();
        sim.controls.noise=noise.clone();
        sim.controls.frequencies=frequencies.to_vec();
        let (gate,drain)=(sim.device.contact("gate")?,sim.device.contact("drain")?);
        let grid=(vec![sim.device.nx(),sim.device.ny()],sim.device.ohmic_contacts());
        let (effective_mobility,effective_field)=sim.effective_mobility();
        let bias=sim.device.contacts.iter().zip(&sim.bias).map(|(c,&v)|(c.name.clone(),v)).collect();
        let export_fields=selection.at(index);
        let (terminals,charges)=(sim.terminal_currents(export_fields),sim.contact_charges());
        let axes=(index==0 && with_axes).then(||[sim.device.x.clone(),sim.device.y.clone(),sim.device.z.clone()]);
        let fields=export_fields.then(||sim.fields());
        let spectrum=sim.into_admittance(frequencies)?;
        let cutoff_frequency=cutoff(&spectrum,gate,drain);
        if std::env::var_os("ELECTRONSIM_DEVICE_STEP_LOG").is_some() {
            eprintln!("external bias {v:?} mesh {divisions} drop {drop} DC {dc:.3} s spectrum {:.3} s",begin.elapsed().as_secs_f64()-dc);
        }
        let point=Point {carrier_counts:Default::default(),dot:None,fields,bias,terminals,charges,effective_mobility,effective_field,capacitance:None,
            spectrum,cutoff_frequency,heat:None,effort,linear_profile:None};
        Ok((grid,point,axes))
    };
    let mut result=on_own_threads(|| volts.par_iter().enumerate().map(at_bias).collect::<Result<Vec<_>>>())?;
    let (grid,ohmic_contacts)=result[0].0.clone();
    Ok(Output {axes:result[0].2.take(),temperature:t,grid,ohmic_contacts,points:result.into_iter().map(|(_,p,_)|p).collect(),transient:None,run_profile:None,solver_fallback:None})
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
