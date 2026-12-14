//! A simulation as data: a structure, its physics and the bias points to
//! solve, in and out as JSON.

use crate::device::{ExtrudedMosfet, Mosfet, Soi, Stack, Wire};
use crate::material::{Material, Physics};
use crate::solve::{Controls, Effort, Simulation, Terminal};
use anyhow::{Context, Result};
use crate::solve::dynamics::{Spectrum,TimePoint,cutoff};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The structure simulated.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Structure {
    /// The cross-section of a planar MOSFET (contacts `source`, `drain`,
    /// `gate`, `body`).
    Mosfet(Mosfet),
    ExtrudedMosfet(ExtrudedMosfet),
    Wire(Wire),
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
pub struct Output {
    /// Bath temperature (K) used by this run.
    pub temperature:f64,
    /// The grid: points along and across.
    pub grid: Vec<usize>,
    pub points: Vec<Point>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transient: Option<Vec<TimePoint>>,
}

/// The simulation a specification describes, at equilibrium.
pub fn simulation(spec: &Spec) -> Result<Simulation> {
    let material = Material::silicon(spec.temperature, &spec.physics)?;
    if matches!(spec.structure,Structure::ExtrudedMosfet(_)|Structure::Wire(_)) {
        anyhow::ensure!(!spec.physics.quantum && spec.controls.transient.is_none() && spec.controls.thermal.is_none() &&
            spec.controls.frequencies.is_empty() && spec.controls.noise.is_none(),
            "the 3-D box solver supports classical isothermal DC and quasi-static capacitance");
    }
    let device = match &spec.structure {
        Structure::Mosfet(m) => m.build(material.gap)?,
        Structure::ExtrudedMosfet(m) => m.build(material.gap)?,
        Structure::Wire(w) => w.build()?,
        Structure::Soi(s) => s.build(material.gap)?,
        Structure::Stack(s) => s.build()?,
    };
    let mut sim = Simulation::new(device, material, spec.controls.clone())?;
    let zeros = vec![0.0; sim.bias.len()];
    sim.solve(&zeros).context("the device at equilibrium")?;
    Ok(sim)
}

/// Solve every bias point of a specification.
pub fn run(spec: &Spec) -> Result<Output> {
    let mut sim = simulation(spec)?;
    let names: Vec<String> = sim.device.contacts.iter().map(|c| c.name.clone()).collect();
    let mut points = vec![];
    let mut trace = None;
    for (k, point) in spec.bias.iter().enumerate() {
        let mut to = sim.bias.clone();
        for (name, v) in point {
            to[sim.device.contact(name)?] = *v;
        }
        if spec.controls.profile {sim.take_linear_profile();}
        let effort = sim.solve(&to).with_context(|| format!("bias point {k}"))?;
        let (effective_mobility, effective_field) = sim.effective_mobility();
        let capacitance = if spec.controls.capacitance { Some(sim.capacitance().with_context(|| format!("capacitance at bias point {k}"))?) } else { None };
        let spectrum = if spec.controls.frequencies.is_empty() { vec![] } else { sim.admittance(&spec.controls.frequencies)? };
        let cutoff_frequency = sim.device.contact("gate").ok().zip(sim.device.contact("drain").ok()).and_then(|(g,d)| cutoff(&spectrum,g,d));
        if let Some(control) = spec.controls.transient.as_ref().filter(|_| k==0) {
            let mut target = to.clone();
            let mut levels = vec![];
            for point in &spec.bias[1..] {
                for (name,v) in point { target[sim.device.contact(name)?] = *v; }
                levels.push(target.clone());
            }
            trace = Some(sim.transient(&levels,control)?);
        }
        points.push(Point { bias: names.iter().cloned().zip(to).collect(), terminals: sim.terminals(), charges: sim.contact_charges(),
            effective_mobility, effective_field, capacitance, spectrum, cutoff_frequency, heat:sim.heat.clone(), effort,linear_profile:spec.controls.profile.then(|| sim.take_linear_profile()) });
    }
    let mut grid=vec![sim.device.nx(),sim.device.ny()];
    if !sim.device.z.is_empty() {grid.push(sim.device.z.len());}
    Ok(Output { temperature:spec.temperature, grid, points, transient:trace })
}

/// [`run`] from JSON to JSON. A current too small to be a number is 0 with
/// its logarithm; a logarithm of zero current is `null`.
pub fn run_json(spec: &str) -> Result<String> {
    let spec: Spec = serde_json::from_str(spec).context("the specification")?;
    Ok(serde_json::to_string(&run(&spec)?)?)
}
