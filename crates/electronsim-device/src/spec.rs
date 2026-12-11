//! A simulation as data: a structure, its physics and the bias points to
//! solve, in and out as JSON.

use crate::device::{Mosfet, Stack};
use crate::material::{Material, Physics};
use crate::solve::{Controls, Effort, Simulation, Terminal};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The structure simulated.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Structure {
    /// The cross-section of a planar MOSFET (contacts `source`, `drain`,
    /// `gate`, `body`).
    Mosfet(Mosfet),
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
    pub effort: Effort,
}

#[derive(Clone, Debug, Serialize)]
pub struct Output {
    /// The grid: points along and across.
    pub grid: [usize; 2],
    pub points: Vec<Point>,
}

/// The simulation a specification describes, at equilibrium.
pub fn simulation(spec: &Spec) -> Result<Simulation> {
    let material = Material::silicon(spec.temperature, &spec.physics)?;
    let device = match &spec.structure {
        Structure::Mosfet(m) => m.build(material.gap)?,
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
    for (k, point) in spec.bias.iter().enumerate() {
        let mut to = sim.bias.clone();
        for (name, v) in point {
            to[sim.device.contact(name)?] = *v;
        }
        let effort = sim.solve(&to).with_context(|| format!("bias point {k}"))?;
        points.push(Point { bias: names.iter().cloned().zip(to).collect(), terminals: sim.terminals(), effort });
    }
    Ok(Output { grid: [sim.device.nx(), sim.device.ny()], points })
}

/// [`run`] from JSON to JSON. A current too small to be a number is 0 with
/// its logarithm; a logarithm of zero current is `null`.
pub fn run_json(spec: &str) -> Result<String> {
    let spec: Spec = serde_json::from_str(spec).context("the specification")?;
    Ok(serde_json::to_string(&run(&spec)?)?)
}
