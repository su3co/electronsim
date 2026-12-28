//! A simulation as data: a structure, its physics and the bias points to
//! solve, in and out as JSON.

use crate::device::{ExtrudedMosfet, Mosfet, Soi, Stack, Wire, QuantumDot};
use crate::material::{Material, Physics};
use crate::solve::{Controls, Effort, Simulation, Terminal};
use anyhow::{Context, Result};
use crate::solve::dynamics::{Spectrum,TimePoint,cutoff};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

/// The structure simulated.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Structure {
    /// The cross-section of a planar MOSFET (contacts `source`, `drain`,
    /// `gate`, `body`).
    Mosfet(Mosfet),
    Regions(crate::device::regions::Regions),
    ExtrudedMosfet(ExtrudedMosfet),
    Wire(Wire),
    QuantumDot(QuantumDot),
    Soi(Soi),
    /// Layers on top of one another, in one dimension (currents per cm^2).
    Stack(Stack),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    /// Kelvin.
    pub temperature: f64,
    #[serde(default)]
    pub physics: Physics,
    pub structure: Structure,
    #[serde(default)]
    pub controls: Controls,
    /// The bias points, solved in this order: the voltage of each contact
    /// by name. A contact a point leaves out stays where it was (0 V at
    /// first).
    pub bias: Vec<BTreeMap<String, f64>>,
}

/// One bias point.
#[derive(Clone, Debug, Serialize)]
pub struct Point {
    #[serde(skip_serializing_if="BTreeMap::is_empty")]
    pub carrier_counts:BTreeMap<String,[f64;2]>,
    #[serde(flatten,skip_serializing_if="Option::is_none")]
    pub dot:Option<crate::solve::dot::DotPoint>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub fields:Option<crate::solve::fields::Fields>,
    /// The voltage of every contact.
    pub bias: BTreeMap<String, f64>,
    pub terminals: Vec<Terminal>,
    /// Contact order, as in terminals. C for a transistor, C/cm² for a stack.
    pub charges: Vec<f64>,
    /// Lateral low-field values on the central column, electrons then holes.
    pub effective_mobility: [f64; 2],
    pub effective_field: [f64; 2],
    /// Signed dQ_i/dV_j (F or F/cm²), row and column in contact order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capacitance: Option<Vec<Vec<f64>>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub spectrum: Vec<Spectrum>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heat: Option<crate::solve::thermal::Heat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cutoff_frequency: Option<f64>,
    pub effort: Effort,
    #[serde(skip_serializing_if="Option::is_none")]
    pub linear_profile:Option<crate::solve::LinearProfile>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunProfile {
    pub device:String,
    #[serde(skip_serializing_if="Option::is_none")]
    pub device_reason:Option<String>,
    pub device_buffers:BTreeMap<String,u64>,
    pub grid_seconds:f64, pub initialization_seconds:f64, pub neutral_seconds:f64, pub mobility_table_seconds:f64, pub equilibrium_seconds:f64,
    #[serde(skip_serializing_if="Option::is_none")] pub transient:Option<crate::solve::dynamics::TransientProfile>,
    pub equilibrium:crate::solve::LinearProfile, pub bias_steps:Vec<Vec<crate::solve::StepProfile>>,
    pub bias_seconds:f64, pub observables_seconds:f64, pub ac_seconds:f64, pub noise_seconds:f64, pub release_seconds:f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Output {
    #[serde(skip_serializing_if="Option::is_none")]
    pub axes:Option<[Vec<f64>;3]>,
    #[serde(skip_serializing_if="Option::is_none")]
    pub run_profile:Option<RunProfile>,
    /// Bath temperature (K) used by this run.
    pub temperature:f64,
    /// The grid: points along and across.
    pub grid: Vec<usize>,
    /// The contacts that exchange carriers with the silicon. The others are
    /// gates.
    pub ohmic_contacts: Vec<String>,
    pub points: Vec<Point>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transient: Option<Vec<TimePoint>>,
    /// Why sparse LU took over from the iterative solver.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solver_fallback: Option<String>,
}

/// The simulation a specification describes, at equilibrium.
pub fn simulation(spec: &Spec) -> Result<Simulation> {
    Ok(prepare(spec)?.0)
}

fn initialize(spec:&Spec) -> Result<(Simulation,f64,f64)> {
    let start=Instant::now();
    let material = Material::silicon(spec.temperature, &spec.physics)?;
    if matches!(spec.structure,Structure::ExtrudedMosfet(_)|Structure::Wire(_)) {
        spec.controls.check_volume(spec.physics.quantum)?;
    }
    let mut surfaces=None;
    let device = match &spec.structure {
        Structure::Mosfet(m) => m.build(material.gap)?,
        Structure::ExtrudedMosfet(m) => m.build(material.gap)?,
        Structure::Wire(w) => w.build()?,
        Structure::QuantumDot(dot) => dot.build()?,
        Structure::Soi(s) => s.build(material.gap)?,
        Structure::Stack(s) => s.build()?,
        Structure::Regions(r) => {let (d,s)=r.build()?; surfaces=Some(std::sync::Arc::new(s));d},
    };
    let grid_seconds=start.elapsed().as_secs_f64();
    let start=Instant::now();
    let mut controls=spec.controls.clone();
    if let Structure::QuantumDot(_) = &spec.structure {
        anyhow::ensure!(matches!(controls.device.as_str(),"auto"|"cpu") && controls.transient.is_none() && !controls.capacitance && controls.frequencies.is_empty() &&
            controls.carriers.as_deref().is_none_or(|c|c=="none"),"quantum dots use CPU electrostatics with fixed reservoir Fermi levels");
        controls.device="cpu".into();
        controls.carriers=Some("none".into());
        if controls.linear_solver==crate::solve::LinearSolver::Auto {controls.linear_solver=crate::solve::LinearSolver::Lu;}
    }
    let mut sim = Simulation::build(device,material,controls,false,surfaces)?;
    if let Structure::QuantumDot(dot)=&spec.structure {sim.set_empty_dot(dot)?;}
    Ok((sim,grid_seconds,start.elapsed().as_secs_f64()))
}

/// Bytes of volume DC Poisson and coupled solver buffers, including readback.
#[cfg(feature="gpu")]
pub fn planned_device_bytes(spec:&Spec) -> Result<u64> {
    use crate::solve::{LinearSolver,KRYLOV_VOLUME_POINTS};
    let controls=&spec.controls;
    if let Structure::Wire(w)=&spec.structure {
        // The warm, single-carrier DC matrix couples a node to itself and
        // its six neighbors. Cold mobility derivatives add further columns.
        if spec.physics.generation.is_none() && spec.temperature>=10. && controls.carriers.as_deref().is_none_or(|c|c=="n" || c=="p")
            && !controls.capacitance && (1..=16).contains(&controls.patch_size) && crate::gpu::names_gpu(&controls.device) {
            controls.check_volume(spec.physics.quantum)?;
            Material::silicon(spec.temperature,&spec.physics)?;
            let [x,y,z]=w.axes()?;
            if controls.linear_solver==LinearSolver::Gmres || controls.linear_solver==LinearSolver::Auto && x.len()*y.len()*z.len()>=KRYLOV_VOLUME_POINTS {
                let x=x.iter().enumerate().map(|(i,&v)|if i==0 || i+1==x.len() {2}
                    else {u8::from(v>=w.extension && v<=w.extension+w.gate_length)}).collect::<Vec<_>>();
                let cross=|axis:&[f64],size:f64|axis.iter().enumerate().map(|(i,&v)|if i==0 || i+1==axis.len() {2}
                    else {u8::from(v>=0. && v<=size)}).collect::<Vec<_>>();
                let (y,z)=(cross(&y,w.height),cross(&z,w.width));
                let dev=crate::gpu::VolumeDevice::open(&controls.device)?;
                return dev.wire_dc_bytes([&x,&y,&z],controls.patch_size);
            }
        }
    }
    initialize(spec)?.0.planned_device_bytes()
}

fn prepare(spec:&Spec) -> Result<(Simulation,Option<RunProfile>)> {
    let (mut sim,grid_seconds,initialization_seconds)=initialize(spec)?;
    let start=Instant::now();
    let zeros = vec![0.0; sim.bias.len()];
    sim.solve(&zeros).context("the device at equilibrium")?;
    let equilibrium_seconds=start.elapsed().as_secs_f64();
    let profile=spec.controls.profile.then(|| RunProfile {transient:None,device:sim.controls.device.clone(),device_reason:sim.device_reason.clone(),device_buffers:BTreeMap::new(),grid_seconds,initialization_seconds:initialization_seconds-sim.neutral_seconds-sim.mobility_table_seconds,
        neutral_seconds:sim.neutral_seconds,mobility_table_seconds:sim.mobility_table_seconds,equilibrium_seconds,
        equilibrium:sim.take_linear_profile(),bias_steps:vec![],bias_seconds:0.,observables_seconds:0.,ac_seconds:0.,noise_seconds:0.,release_seconds:0.});
    sim.step_profiles.clear();
    Ok((sim,profile))
}

/// Solve every bias point of a specification.
pub fn run(spec: &Spec) -> Result<Output> {
    spec.controls.fields.validate(spec.bias.len())?;
    anyhow::ensure!(spec.controls.floating.is_empty() || spec.controls.floating.len()==spec.bias.len(), "floating needs one list of contact names per bias point");
    anyhow::ensure!(spec.controls.waveform.is_empty() || (spec.bias.len()==1 && spec.controls.transient.is_some()),
        "a transient waveform needs one initial DC bias and transient controls");
    let (mut sim,mut profile)=prepare(spec)?;
    let names: Vec<String> = sim.device.contacts.iter().map(|c| c.name.clone()).collect();
    let mut points = vec![];
    let mut trace = None;
    for (k, point) in spec.bias.iter().enumerate() {
        let mut to = sim.bias.clone();
        for (name, v) in point {
            to[sim.device.contact(name)?] = *v;
        }
        let start=Instant::now();
        let free=sim.floating_at(k)?;
        let effort = sim.solve_floating(&to,&free).with_context(|| format!("bias point {k}"))?;
        if let Some(p)=&mut profile {
            p.bias_seconds+=start.elapsed().as_secs_f64();
            p.bias_steps.push(std::mem::take(&mut sim.step_profiles));
        }
        let start=Instant::now();
        let (effective_mobility, effective_field) = sim.effective_mobility();
        let capacitance = if spec.controls.capacitance { Some(sim.capacitance().with_context(|| format!("capacitance at bias point {k}"))?) } else { None };
        let spectrum = if spec.controls.frequencies.is_empty() { vec![] } else {
            let (spectrum,ac_seconds,noise_seconds)=sim.profiled_admittance(&spec.controls.frequencies)?;
            if let Some(p)=&mut profile {p.ac_seconds+=ac_seconds;p.noise_seconds+=noise_seconds;}
            spectrum
        };
        let cutoff_frequency = sim.device.contact("gate").ok().zip(sim.device.contact("drain").ok()).and_then(|(g,d)| cutoff(&spectrum,g,d));
        if let Some(control) = spec.controls.transient.as_ref().filter(|_| k==0) {
            let mut target = sim.bias.clone();
            let mut levels = vec![];
            for point in &spec.bias[1..] {
                for (name,v) in point { target[sim.device.contact(name)?] = *v; }
                levels.push(target.clone());
            }
            for hold in &spec.controls.waveform {
                for (name,v) in &hold.bias {target[sim.device.contact(name)?]=*v;}
                levels.push(target.clone());
            }
            let (times,effort)=sim.profiled_transient(&levels,control)?;
            if let Some(p)=&mut profile {p.transient=Some(effort);}
            trace=Some(times);
        }
        let dot=if let Structure::QuantumDot(dot)=&spec.structure {Some(sim.dot_observables(dot)?)} else {None};
        let export_fields=spec.controls.fields.at(k);
        let terminals=sim.terminal_currents(export_fields);
        let fields=export_fields.then(||sim.fields());
        points.push(Point { carrier_counts:sim.carrier_counts()?,dot,fields,bias: names.iter().cloned().zip(sim.bias.iter().copied()).collect(), terminals, charges: sim.contact_charges(),
            effective_mobility, effective_field, capacitance, spectrum, cutoff_frequency, heat:sim.heat.clone(), effort,linear_profile:spec.controls.profile.then(|| sim.take_linear_profile()) });
        if let Some(p)=&mut profile {p.observables_seconds+=start.elapsed().as_secs_f64();}
    }
    let mut grid=vec![sim.device.nx(),sim.device.ny()];
    if !sim.device.z.is_empty() {grid.push(sim.device.z.len());}
    let start=Instant::now();
    if let Some(p)=&mut profile {
        p.device=sim.controls.device.clone();
        p.device_reason=sim.device_reason.clone();
        p.device_buffers=sim.device_buffers();
    }
    let axes=(matches!(spec.structure,Structure::QuantumDot(_)) || points.iter().any(|p|p.fields.is_some())).then(||[sim.device.x.clone(),sim.device.y.clone(),sim.device.z.clone()]);
    let ohmic_contacts=sim.device.ohmic_contacts();
    let solver_fallback=sim.solver_reason.take();
    drop(sim);
    if let Some(p)=&mut profile {p.release_seconds=start.elapsed().as_secs_f64();}
    Ok(Output { axes, run_profile:profile, temperature:spec.temperature, grid, ohmic_contacts, points, transient:trace, solver_fallback })
}

/// [`run`] from JSON to JSON. A current too small to be a number is 0 with
/// its logarithm; a logarithm of zero current is `null`.
pub fn run_json(spec: &str) -> Result<String> {
    let spec: Spec = serde_json::from_str(spec).context("the specification")?;
    Ok(serde_json::to_string(&run(&spec)?)?)
}
