//! The equations of a device and their solution.
//!
//! Unknowns at the grid points: the electrostatic potential `psi` (the
//! conduction band edge of silicon is at `-q psi`) and the quasi-Fermi
//! potentials of electrons and holes. Three equations by the box method:
//! Poisson's, and the continuity of each carrier with the flux of
//! Scharfetter and Gummel generalised to any statistics (the diffusion
//! enhancement averaged along the edge, which keeps the flux zero at equal
//! Fermi levels).
//!
//! # Arithmetic that holds at any temperature
//!
//! At 4 K the densities of one device span `exp(-3000)` to `exp(5)` times
//! the density of states, and so do the terms of a continuity equation from
//! one grid point to the next. Nothing here ever forms such a term:
//!
//! - a flux is a logarithm and a factor of order one: `exp(A) * M`, with
//!   `A` from the logarithmic statistics and the logarithm of the Bernoulli
//!   function, `M = 1 - exp(-|difference of quasi-Fermi potentials|)`;
//! - the continuity equation of a point is divided by its own largest
//!   term: every row of the Jacobian is of order one, wherever the carriers
//!   of that row are, down to none at all;
//! - a Newton step of a quasi-Fermi potential is taken as the ratio of
//!   densities it means, in which a continuity equation is nearly linear;
//! - a terminal current is summed where the quasi-Fermi potential leaves
//!   the value of its contact, as a logarithm: `1e-300` A is a result.
//!
//! # Method
//!
//! At each bias: Poisson's equation at the present quasi-Fermi potentials
//! (Newton with a line search), then Newton's method on the three equations
//! together. Where that does not get there (a threshold crossed in one step
//! of a thousand `kT/q`), a round of Gummel's iteration, whose continuity
//! step is linear and keeps every density positive, then Newton again.

use crate::device::{Device, Edge, Geometry};
use crate::dual::Dual;
use crate::material::{Carrier, Material, Q};
use crate::stats::occupation;
use crate::mobility::{self, MobilityModel};
use anyhow::{Result, bail};
use std::{collections::HashMap, sync::Arc};
use electronsim_core::sparse::{General, Pattern};
use serde::{Deserialize, Serialize};

#[cfg(feature="gpu")]
use crate::gpu::{VolumeBudget,VolumeDevice,VolumeMatrix};

pub mod dot;
pub mod fields;
mod floating;
mod krylov;
pub mod dynamics;
pub mod thermal;

const NONE: usize = usize::MAX;
// The cost benchmark brackets the volume crossover between 11k and 99k nodes.
pub(crate) const KRYLOV_VOLUME_POINTS:usize = 20_000;
/// Iterative solves that may stall on the way to one bias point.
const STALLS:usize = 4;

#[derive(Clone,Copy,Debug,Default,PartialEq,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum LinearSolver {#[default] Auto, Lu, Gmres}

#[derive(Clone,Copy,Debug,Default,Serialize)]
pub struct LinearProfile {
    pub assembly_seconds:f64, pub first_assembly_seconds:f64, pub symbolic_seconds:f64, pub factor_seconds:f64, pub solve_seconds:f64,
    pub linear_solves:usize, pub krylov_iterations:usize, pub newton_iterations:usize,
    /// Iterative solves that ended without a solution.
    pub stalled_solves:usize,
    pub device_submissions:usize, pub device_host_waits:usize,
}

impl LinearProfile {
    fn add(&mut self, other: &LinearProfile) {
        self.assembly_seconds += other.assembly_seconds;
        self.first_assembly_seconds += other.first_assembly_seconds;
        self.symbolic_seconds += other.symbolic_seconds;
        self.factor_seconds += other.factor_seconds;
        self.solve_seconds += other.solve_seconds;
        self.linear_solves += other.linear_solves;
        self.krylov_iterations += other.krylov_iterations;
        self.stalled_solves += other.stalled_solves;
    }
}

/// How a solution is sought.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Controls {
    /// The carriers whose transport is solved: `n`, `p`, `np` or `none`
    /// (electrostatics only). By default those the device says: both, or
    /// the carriers of the channel of a MOSFET.
    pub carriers: Option<String>,
    pub linear_solver:LinearSolver,
    pub device:String,
    pub patch_size:usize,
    pub profile:bool,
    pub light:Option<crate::generation::Light>,
    #[serde(skip_serializing_if="Vec::is_empty")]
    pub floating:Vec<Vec<String>>,
    pub waveform:Vec<dynamics::Hold>,
    pub carrier_probes:std::collections::BTreeMap<String,dynamics::probes::Aperture>,
    pub fields:fields::FieldSelection,
    /// Report quasi-static differential contact charges at each requested bias.
    pub capacitance: bool,
    pub frequencies: Vec<f64>,
    pub noise: Option<dynamics::noise::NoiseControls>,
    pub thermal: Option<thermal::ThermalControls>,
    pub transient: Option<dynamics::TransientControls>,
    /// A solution is accepted when a further iteration moves no potential
    /// by more than this many `kT/q`.
    pub tolerance: f64,
    /// The largest change of a contact voltage taken in one step (V).
    pub max_step: f64,
    pub max_iterations: usize,
    /// The iterations Newton's method on the three equations together is
    /// given before a round of Gummel's iteration.
    pub newton_iterations: usize,
}

const VOLUME_ANALYSES:&str = "the 3-D box solver supports classical isothermal DC, quasi-static capacitance, transient, AC and noise";

impl Controls {
    pub(crate) fn check_volume(&self, quantum:bool) -> Result<()> {
        anyhow::ensure!(!quantum && self.thermal.is_none(), VOLUME_ANALYSES);
        Ok(())
    }
}

impl Default for Controls {
    fn default() -> Controls {
        Controls { device:"auto".into(),patch_size:8,linear_solver:LinearSolver::Auto,profile:false,light:None,floating:vec![],waveform:vec![],carrier_probes:Default::default(),fields:fields::FieldSelection::All(false),carriers: None, capacitance: false, noise:None, frequencies: vec![], transient: None, thermal: None, tolerance: 1e-6, max_step: 0.1, max_iterations: 400, newton_iterations: 30 }
    }
}

/// The potentials at every grid point (V).
#[derive(Clone, Debug)]
pub struct State {
    pub psi: Vec<f64>,
    /// The quasi-Fermi potentials of electrons and of holes.
    pub phi: [Vec<f64>; 2],
}

/// A matrix whose entries are stamped in the same order at every assembly:
/// the first assembly records where each stamp goes.
struct Stamps {
    pattern: Pattern,
    plan: Vec<u32>,
    values: Vec<f64>,
    cursor: usize,
    lu: Option<General<f64>>,
    groups:Option<Vec<usize>>,
    gmres:Option<krylov::Krylov>,
    #[cfg(feature="gpu")]
    adapter:Option<Arc<VolumeDevice>>,
    #[cfg(feature="gpu")]
    budget:Option<Arc<VolumeBudget>>,
    #[cfg(feature="gpu")]
    gpu:Option<VolumeMatrix>,
    #[cfg(feature="gpu")]
    rhs_capacity:usize,
    #[cfg(all(test,feature="gpu"))]
    allocation_failure:bool,
    #[cfg(feature="gpu")]
    grid_coordinates:Option<Arc<[[u32;3]]>>,
    profile:LinearProfile,
}

impl Stamps {
    fn new(n:usize,volume:bool) -> Stamps {
        Stamps { #[cfg(feature="gpu")] adapter:None, #[cfg(feature="gpu")] budget:None, #[cfg(feature="gpu")] gpu:None, #[cfg(feature="gpu")] rhs_capacity:1, #[cfg(all(test,feature="gpu"))] allocation_failure:false, #[cfg(feature="gpu")] grid_coordinates:None, pattern:if volume {Pattern::stencil(n)} else {Pattern::new(n)}, plan: vec![], values: vec![], cursor: 0, lu: None, groups:None,gmres:None,profile:LinearProfile::default() }
    }
    fn recording(&self) -> bool {
        #[cfg(feature="gpu")]
        if self.gpu.is_some() {return false;}
        self.gmres.is_none() && self.lu.is_none()
    }
    fn begin(&mut self) {
        self.cursor = 0;
        self.values.iter_mut().for_each(|v| *v = 0.0);
    }
    fn add(&mut self, r: usize, c: usize, v: f64) {
        if self.recording() {
            let s = self.pattern.slot(r, c);
            self.plan.push(s as u32);
            if s == self.values.len() {
                self.values.push(0.0);
            }
            self.values[s] += v;
        } else {
            self.values[self.plan[self.cursor] as usize] += v;
            self.cursor += 1;
        }
    }
    /// The memory of a sparse LU factorization (bytes) from the count of its
    /// updates: the factors of a volume grow as its power 2/3. Wires and
    /// extruded sections of up to 260,000 unknowns take 60 to 110% of this.
    fn direct_bytes(&self) -> Result<f64> { Ok(160.*self.pattern.predicted_updates()?.powf(2./3.)) }

    /// The same equations for sparse LU on the CPU, from the next assembly on.
    fn solve_directly(&mut self) {
        *self=Stamps { profile:self.profile, ..Stamps::new(self.pattern.n,true) };
    }

    fn record_assembly(&mut self,start:std::time::Instant,matrix:bool) {
        let elapsed=start.elapsed().as_secs_f64();
        self.profile.assembly_seconds+=elapsed;
        if matrix && self.recording() {self.profile.first_assembly_seconds+=elapsed;}
    }

    #[cfg(feature="gpu")]
    fn reset_to_cpu(&mut self) {
        let mut cpu=Stamps::new(self.pattern.n,true);
        cpu.groups=self.groups.take();
        cpu.profile=self.profile;
        if let Some(gpu)=&self.gpu {
            let count=gpu.take_fenced_submissions();
            cpu.profile.device_submissions+=count;
            cpu.profile.device_host_waits+=count;
        }
        *self=cpu;
    }

    #[cfg(feature="gpu")]
    fn prepare_gpu(&mut self) -> Result<()> {
        if self.gpu.is_none() {
            let start=std::time::Instant::now();
            #[cfg(test)]
            anyhow::ensure!(!self.allocation_failure,"allocating device storage: out of memory");
            let dev=self.adapter.as_ref().expect("device matrix");
            self.gpu=Some(VolumeMatrix::with_budget(dev.clone(),&self.pattern,self.groups.as_deref(),self.rhs_capacity,self.grid_coordinates.as_deref(),self.budget.as_ref())?);
            self.profile.symbolic_seconds+=start.elapsed().as_secs_f64();
        }
        Ok(())
    }

    fn factor(&mut self) -> Result<()> {
        let start=std::time::Instant::now();
        #[cfg(feature="gpu")]
        if self.adapter.is_some() {
            self.prepare_gpu()?;
            let start=std::time::Instant::now();
            self.gpu.as_ref().unwrap().factor(&self.values)?;
            self.profile.factor_seconds+=start.elapsed().as_secs_f64();
            return Ok(());
        }
        if self.recording() {
            if let Some(groups)=&self.groups { self.gmres=Some(krylov::Krylov::new(&self.pattern,groups)?); }
            else { self.lu=Some(General::new(&self.pattern,false)?); }
            self.profile.symbolic_seconds+=start.elapsed().as_secs_f64();
        }
        let start=std::time::Instant::now();
        if let Some(solver)=&mut self.gmres {
            solver.factor(&self.values)?;
        } else {
            self.lu.as_mut().unwrap().factor_unchecked(&self.values)
                .map_err(|_| anyhow::anyhow!("the equations of the device are singular"))?;
        }
        self.profile.factor_seconds+=start.elapsed().as_secs_f64();
        Ok(())
    }

    fn backsolve(&mut self,rhs:&mut [f64]) -> Result<()> {
        let start=std::time::Instant::now();
        if let Some(solver)=&self.gmres {
            self.profile.krylov_iterations+=solver.solve(rhs).inspect_err(|_|self.profile.stalled_solves+=1)?;
        }
        else if let Some(lu)=&self.lu {lu.solve(rhs,false);}
        else {
            #[cfg(feature="gpu")]
            {self.profile.krylov_iterations+=self.gpu.as_ref().expect("factored matrix").solve(rhs)?;}
            #[cfg(not(feature="gpu"))]
            unreachable!("factored matrix");
        }
        self.profile.solve_seconds+=start.elapsed().as_secs_f64();
        self.profile.linear_solves+=1;
        if rhs.iter().any(|x| !x.is_finite()) {bail!("the equations of the device have no finite solution");}
        Ok(())
    }

    fn solve(&mut self,rhs:&mut [f64]) -> Result<()> {
        #[cfg(feature="gpu")]
        if self.adapter.is_some() && self.groups.is_none() {
            self.prepare_gpu()?;
            let start=std::time::Instant::now();
            self.gpu.as_ref().unwrap().factor_solve_direct(&self.values,rhs)?;
            self.profile.solve_seconds+=start.elapsed().as_secs_f64();
            self.profile.linear_solves+=1;
            return Ok(());
        }
        self.factor()?;
        self.backsolve(rhs)
    }
}

/// Dirichlet columns go directly into one right hand side per contact.
struct SmallSignal {
    lift: Vec<usize>,
    matrix: Stamps,
    rhs: Vec<Vec<f64>>,
}

impl SmallSignal {
    fn add(&mut self, r: usize, c: usize, value: f64) {
        let n = self.matrix.pattern.n;
        if c == NONE { return; }
        if c < n { self.matrix.add(r, c, value); }
        // Solve for departures from the nearby contact voltage. As each
        // complete row annihilates a uniform shift, only differences of
        // the imposed shifts enter the RHS, even deep inside an ohmic well.
        if self.rhs.is_empty() {return;} // Transient Newton needs only the free columns.
        let (a, b) = (self.lift[r], self.lift[c]);
        if a != b { self.rhs[a][r] += value; self.rhs[b][r] -= value; }
    }
}

/// The response of every unknown to the voltage of one contact, stored as
/// the departure from the voltage of the contact each unknown is lifted to.
#[derive(Clone, Copy)]
struct Tangent<'a> { x: &'a [f64], lift: &'a [usize], drive: usize }

impl Tangent<'_> {
    fn drop(&self, a: usize, b: usize) -> f64 {
        let base = (self.lift[a] == self.drive) as i8 - (self.lift[b] == self.drive) as i8;
        f64::from(base) + (self.x.get(a).unwrap_or(&0.0) - self.x.get(b).unwrap_or(&0.0))
    }
}

/// The flux of an edge from `a` to `b` is `exp(scale) * (exp(la) B(-x) -
/// exp(lb) B(x))`, which is `exp(scale + la) B(-x) (1 - exp(-delta))`.
struct EdgeTerms<const N:usize> {
    enhancement:f64,
    scale: Dual<N>,
    /// The logarithms of the occupations of the two ends.
    la: Dual<N>,
    lb: Dual<N>,
    /// The steps of the potential and of the quasi-Fermi potential, over
    /// the diffusion enhancement and `kT/q`.
    x: Dual<N>,
    delta: Dual<N>,
}

/// The logarithm of the Bernoulli function `x / (exp(x) - 1)`, at any `x`.
fn ln_bernoulli<const N: usize>(x: Dual<N>) -> Dual<N> {
    let v = x.v;
    let (f, d) = if v.abs() < 1e-2 {
        (-v / 2.0 - v * v / 24.0 + v.powi(4) / 2880.0, -0.5 - v / 12.0 + v.powi(3) / 720.0)
    } else if v > 0.0 {
        let e = (-v).exp();
        (v.ln() - v - (-e).ln_1p(), 1.0 / v - 1.0 / (1.0 - e))
    } else {
        let e = v.exp();
        ((-v).ln() - (-e).ln_1p(), 1.0 / v + e / (1.0 - e))
    };
    x.chain(f, d)
}

/// The current into the device at one contact.
#[derive(Clone, Debug, Serialize)]
pub struct Terminal {
    pub contact: String,
    /// Amperes (for the width of the device; per cm^2 for a stack).
    pub current: f64,
    /// Conventional electrode current due to electrons and holes, separately.
    #[serde(skip_serializing_if="Option::is_none")]
    pub carrier_currents:Option<[f64;2]>,
    /// The natural logarithm of its size, which exists where the current
    /// itself is below the smallest double, and its sign.
    pub ln_current: f64,
    pub sign: f64,
}

/// How a bias point was reached.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Effort {
    /// Rounds of the three equations, and the factorisations in them.
    pub rounds: usize,
    pub factorisations: usize,
    /// Steps taken between the previous bias and this one.
    pub steps: usize,
    /// Steps that found no solution and were halved.
    pub retries: usize,
}

#[derive(Clone,Debug,Serialize)]
pub struct StepProfile {
    pub bias:Vec<f64>, pub requested:bool, pub accepted:bool, pub seconds:f64, pub linear:LinearProfile,
}

pub struct Simulation {
    pub(crate) neutral_seconds:f64,
    pub(crate) mobility_table_seconds:f64,
    trace_steps:bool,
    interpolated:bool,
    selected_device:String,
    pub(crate) device_reason:Option<String>,
    pub(crate) solver_reason:Option<String>,
    // Stalled solves in the profile at which a bias point is given up.
    stall_limit:usize,
    pub(crate) step_profiles:Vec<StepProfile>,
    pub device: Device,
    pub geometry: Geometry,
    pub material: Material,
    local: Vec<Material>,
    empty_dot:Vec<bool>,
    sheet_reservoir:bool,
    fixed_electrons:Vec<f64>,
    fixed_interface_charge:f64,
    surfaces:Option<Arc<crate::device::regions::Surfaces>>,
    log_pairs:Vec<f64>,
    log_light:f64,
    seed_light:bool,
    pub heat: Option<thermal::Heat>,
    pub controls: Controls,
    /// The carriers solved (electrons, holes).
    pub solved: [bool; 2],
    pub state: State,
    /// The voltage of each contact.
    pub bias: Vec<f64>,
    contact_of: Vec<usize>,
    // psi, phi_n, phi_p columns, including the imposed contact voltages
    columns: Vec<[usize; 3]>,
    reference: [usize; 2],
    previous: Option<(Vec<f64>, State)>,
    /// The dopant levels in `kT` (NaN: every dopant ionised), donors and
    /// acceptors.
    level: [Vec<f64>; 2],
    /// The potential of each silicon point when it is neutral at zero
    /// quasi-Fermi potentials.
    neutral: Vec<f64>,
    /// The sum of the couplings of each point (the diagonal of Poisson's
    /// equation).
    diagonal: Vec<f64>,
    quantum_lines: Vec<crate::quantum::Line>,
    shift: Vec<[f64; 2]>,
    bulk_rate: Vec<[f64; 2]>,
    impurity_tables: Vec<Arc<[[f64; 2]]>>,
    ion_slope: Vec<[f64; 3]>,
    rate_slope: Vec<[f64; 2]>,
    hosts: Vec<mobility::Host>,
    ionized: Vec<f64>,
    acoustic: Vec<[f64; 2]>,
    lateral_rate: Vec<[f64; 2]>,
    /// The points that follow an ohmic contact rigidly: its doped region.
    region: Vec<Vec<usize>>,
    psi_index: Vec<usize>,
    phi_index: Vec<usize>,
    poisson: Stamps,
    continuity: [Stamps; 2],
    /// The three equations together: the potentials first, then the
    /// quasi-Fermi potentials of each solved carrier from `offset`.
    coupled: Stamps,
    capacitance_stamps:Option<(bool,bool,Stamps)>,
    offset: [usize; 2],
    factorisations: usize,
}

impl Simulation {
    pub fn new(device: Device, material: Material, controls: Controls) -> Result<Simulation> {
        Self::build(device, material, controls, false,None)
    }

    pub(crate) fn build(device: Device, material: Material, mut controls: Controls, dynamic: bool, surfaces:Option<Arc<crate::device::regions::Surfaces>>) -> Result<Simulation> {
        if !device.z.is_empty() { controls.check_volume(material.physics.quantum)?; }
        if controls.device!="auto" && controls.device!="cpu" {
            crate::gpu::check(&controls.device)?;
            anyhow::ensure!(!device.z.is_empty() || surfaces.is_some(),"device {} requires a volume grid or region mesh",controls.device);
        }
        let geometry = device.geometry(material.eps);
        let log_pairs=if let Some(g)=&material.physics.generation {g.log_pairs(&device,&geometry,material.t)?} else {Vec::new()};
        if let Some(light)=&controls.light {
            light.check()?;
            anyhow::ensure!(material.physics.generation.is_some(),"light controls require a generation profile");
        }
        let log_light=controls.light.as_ref().map_or(0.,|light|light.dc.ln());
        let nn = device.nodes();
        let mut contact_of = vec![NONE; nn];
        for (k, c) in device.contacts.iter().enumerate() {
            for n in &c.nodes {
                if !geometry.exists[*n] {
                    bail!("contact {} is on a grid point outside the device", c.name);
                }
                if c.barrier.is_none() && !geometry.semi[*n] {
                    bail!("contact {} is ohmic and not on silicon", c.name);
                }
                if contact_of[*n] != NONE {
                    bail!("contacts {} and {} share a grid point", device.contacts[contact_of[*n]].name, c.name);
                }
                contact_of[*n] = k;
            }
        }
        if let Some(noise) = &controls.noise {
            noise.validate()?;
            if controls.frequencies.is_empty() { bail!("noise needs a frequency grid in controls.frequencies"); }
        }
        let by_device = [device.reference[0].is_none(), device.reference[1].is_none()];
        let solved = match controls.carriers.as_deref() {
            None => by_device,
            Some("n") => [true, false],
            Some("p") => [false, true],
            Some("np") | Some("pn") => [true, true],
            Some("none") => [false, false],
            Some(other) => bail!("carriers {other:?}: use n, p, np or none"),
        };
        let single_reservoir = device.contacts.iter().filter(|c| c.barrier.is_none()).count() == 1
            && device.reference[0].is_some() && device.reference[0] == device.reference[1]
            && device.contacts.iter().any(|c| c.barrier.is_none() && Some(&c.name) == device.reference[0].as_ref());
        let solved = if single_reservoir && !dynamic { [false; 2] }
            else if single_reservoir && controls.carriers.is_none() { [true; 2] } else { solved };
        let solved=if log_pairs.is_empty() {solved} else {
            anyhow::ensure!(controls.carriers.as_deref().is_none_or(|s|s=="np" || s=="pn"),"pair generation requires both carriers");
            [true;2]
        };
        let level = [
            (0..nn).map(|i| material.level(Carrier::Electron, device.donors[i]).unwrap_or(f64::NAN)).collect::<Vec<_>>(),
            (0..nn).map(|i| material.level(Carrier::Hole, device.acceptors[i]).unwrap_or(f64::NAN)).collect::<Vec<_>>(),
        ];
        let mut diagonal = vec![0.0; nn];
        for e in &geometry.edges {
            diagonal[e.a] += e.c_eps;
            diagonal[e.b] += e.c_eps;
        }
        let ohmic = |i: usize| contact_of[i] != NONE && device.contacts[contact_of[i]].barrier.is_none();
        let (mut psi_index, mut phi_index) = (vec![NONE; nn], vec![NONE; nn]);
        let (mut np, mut nf) = (0, 0);
        for i in 0..nn {
            if geometry.exists[i] && contact_of[i] == NONE {
                psi_index[i] = np;
                np += 1;
            }
            if geometry.semi[i] && !ohmic(i) {
                phi_index[i] = nf;
                nf += 1;
            }
        }
        let n = np + nf * (solved[0] as usize + solved[1] as usize);
        let reference = [0, 1].map(|c| device.reference[c].as_ref().and_then(|name| device.contact(name).ok())
            .or_else(|| device.contacts.iter().position(|terminal| terminal.barrier.is_none())).unwrap_or(0));
        let columns = (0..nn).map(|i| {
            let held = contact_of[i];
            let potential = if psi_index[i] != NONE { psi_index[i] } else if held != NONE { n + held } else { NONE };
            let fermi = |c: usize| {
                if !geometry.semi[i] { NONE } else if ohmic(i) { n + held } else if solved[c] {
                    np + (if c == 1 && solved[0] { nf } else { 0 }) + phi_index[i]
                } else { n + reference[c] }
            };
            [potential, fermi(0), fermi(1)]
        }).collect();
        let quantum_lines = if material.physics.quantum { crate::quantum::Line::build(&device, &geometry) } else { vec![] };
        // A section keeps sparse LU at any size: it has few enough updates there. A region mesh may be sent to
        // a GPU by name, so its matrices have the layout for one.
        let solid=!device.z.is_empty();
        let volume=solid || surfaces.is_some();
        let automatic=controls.device=="auto";
        let mut device_reason=None;
        if automatic {
            controls.device="cpu".into();
            if solid && nn>=48_000 && controls.linear_solver!=LinearSolver::Lu {
                #[cfg(feature="gpu")]
                match VolumeDevice::automatic_candidate(n) {
                    Ok(id)=>controls.device=id,
                    Err(e)=>device_reason=Some(e.to_string()),
                }
                #[cfg(not(feature="gpu"))]
                {device_reason=Some("this build has no GPU volume solve".into());}
            }
        }
        let mut sim = Simulation {
            seed_light:!log_pairs.is_empty(),log_pairs,log_light,
            selected_device:controls.device.clone(),device_reason,solver_reason:None,stall_limit:STALLS,interpolated:false,trace_steps:std::env::var_os("ELECTRONSIM_DEVICE_STEP_LOG").is_some(),
            step_profiles:vec![],neutral_seconds:0.,mobility_table_seconds:0.,
            state: State { psi: vec![0.0; nn], phi: [vec![0.0; nn], vec![0.0; nn]] },
            bias: vec![0.0; device.contacts.len()],
            neutral: vec![0.0; nn],
            region: vec![vec![]; device.contacts.len()],
            poisson: Stamps::new(np,volume),
            continuity: [Stamps::new(nf,volume), Stamps::new(nf,volume)],
            capacitance_stamps:None,coupled: Stamps::new(n,volume),
            offset: [if solved[0] { np } else { NONE }, if solved[1] { np + nf * solved[0] as usize } else { NONE }],
            factorisations: 0,
            device,
            geometry,
            material,
            local:vec![], empty_dot:vec![], sheet_reservoir:false, fixed_electrons:vec![], fixed_interface_charge:0., surfaces, heat:None,
            controls,
            solved,
            contact_of,
            columns,
            reference,
            previous: None,
            level,
            diagonal,
            quantum_lines,
            shift: vec![[0.0; 2]; nn],
            bulk_rate: vec![[0.0; 2]; nn],
            impurity_tables: vec![Arc::from([]); nn],
            ion_slope: vec![[0.0; 3]; nn],
            rate_slope: vec![[0.0; 2]; nn],
            hosts: vec![Default::default(); nn],
            ionized: vec![1.0; nn],
            acoustic: vec![[0.0; 2]; nn],
            lateral_rate: vec![[0.0; 2]; nn],
            psi_index,
            phi_index,
        };
        #[cfg(feature="gpu")]
        if sim.controls.device!="cpu" {
            let name=sim.controls.device.clone();
            sim.attach_volume(&name,automatic,VolumeDevice::automatic_budget)?;
        }
        let iterative=sim.controls.linear_solver==LinearSolver::Gmres ||
            sim.controls.linear_solver==LinearSolver::Auto && solid && nn>=krylov::volume_points();
        #[cfg(feature="gpu")]
        if !iterative && sim.coupled.adapter.is_some() && n>np && (128..=20000).contains(&n) {
            let (nx,ny)=(sim.device.nx(),sim.device.ny());
            let mut xyz=vec![[0;3];n];
            for (i,cols) in sim.columns.iter().enumerate() {
                for &c in cols {if c<n {xyz[c]=[(i%nx) as u32,(i/nx%ny) as u32,(i/(nx*ny)) as u32];}}
            }
            sim.coupled.grid_coordinates=Some(xyz.into());
        }
        if iterative {
            let mut poisson=vec![0;np];
            let mut carrier=vec![0;nf];
            let mut coupled=vec![0;n];
            let side=sim.controls.patch_size;
            anyhow::ensure!(side>0,"patch_size must be positive");
            let (nx,ny)=(sim.device.nx(),sim.device.ny());
            let (bx,by)=(nx.div_ceil(side),ny.div_ceil(side));
            for (i,cols) in sim.columns.iter().enumerate() {
                let patch=(i%nx)/side+bx*((i/nx%ny)/side+by*((i/(nx*ny))/side));
                let block=3*patch;
                if sim.psi_index[i]!=NONE {poisson[sim.psi_index[i]]=block;}
                if sim.phi_index[i]!=NONE {carrier[sim.phi_index[i]]=block;}
                for (field,&col) in cols.iter().enumerate() {if col<n {coupled[col]=block+field;}}
            }
            sim.poisson.groups=Some(poisson);
            sim.coupled.groups=Some(coupled);
            for matrix in &mut sim.continuity {matrix.groups=Some(carrier.clone());}
        }
        let start=std::time::Instant::now();
        // At uniform temperature, equal dopant concentrations have the
        // same neutrality equation on every plane of an extrusion.
        let mut potentials=HashMap::new();
        for i in 0..nn {
            if sim.geometry.semi[i] {
                let key=(sim.device.donors[i].to_bits(),sim.device.acceptors[i].to_bits());
                sim.neutral[i]=*potentials.entry(key).or_insert_with(|| sim.neutral_potential(i));
            }
        }
        sim.neutral_seconds=start.elapsed().as_secs_f64();
        let start=std::time::Instant::now();
        sim.init_mobility();
        sim.mobility_table_seconds=start.elapsed().as_secs_f64();
        sim.regions();
        sim.start();
        Ok(sim)
    }

    #[cfg(feature="gpu")]
    fn attach_volume(&mut self,name:&str,automatic:bool,budget:impl FnOnce(&VolumeDevice)->Arc<VolumeBudget>) -> Result<()> {
        let adapter=match VolumeDevice::open(name) {
            Ok(dev)=>dev,
            Err(e) if automatic=>{
                self.device_reason=Some(format!("opening {name}: {e:#}"));
                self.selected_device="cpu".into();
                self.controls.device="cpu".into();
                return Ok(());
            }
            Err(e)=>return Err(e),
        };
        let budget=automatic.then(||budget(&adapter));
        for m in [&mut self.poisson,&mut self.coupled].into_iter().chain(self.continuity.iter_mut()) {
            m.adapter=Some(adapter.clone());
            m.budget=budget.clone();
        }
        self.selected_device=name.into();
        self.controls.device=name.into();
        Ok(())
    }

    fn init_mobility(&mut self) {
        let mut representative:HashMap<_,usize>=HashMap::new();
        for i in 0..self.device.nodes() {
            let m = self.local.get(i).unwrap_or(&self.material);
            if !self.geometry.semi[i] { continue; }
            let key=(m.t.to_bits(),self.device.donors[i].to_bits(),self.device.acceptors[i].to_bits());
            if let Some(&j)=representative.get(&key) {
                self.hosts[i]=self.hosts[j];
                self.bulk_rate[i]=self.bulk_rate[j];
                self.acoustic[i]=self.acoustic[j];
                self.impurity_tables[i]=self.impurity_tables[j].clone();
                continue;
            }
            representative.insert(key,i);
            let psi = self.neutral[i];
            let eta = [psi / m.vt, (-psi - m.gap) / m.vt];
            let dop = [self.device.donors[i], self.device.acceptors[i]];
            let kinds = [Carrier::Electron, Carrier::Hole];
            let ion: f64 = (0..2).map(|c| if self.level[c][i].is_nan() { dop[c] } else {
                dop[c] * occupation(eta[c] + self.level[c][i] + m.ln_degeneracy(kinds[c])).0
            }).sum();
            let total = dop[0] + dop[1];
            // No diffusive mobility can represent a mean free path longer
            // than a finite specimen in the zero-temperature, impurity-free
            // limit. For its lowest box mode p = pi hbar / L, mu = q L / p.
            // The stack's transverse normalization width is arbitrary; use
            // the physical section depth for the finite-size ceiling.
            let length = self.device.y.last().unwrap() - self.device.y[0];
            let floor = std::f64::consts::PI * mobility::HBAR / (Q * length * length);
            let among = [0, 1].map(|c| mobility::Scattering::new(c, m.t, m.eps, m.mobile_tail()));
            let host = mobility::Host::new(&among, dop, [0, 1].map(|c| m.isolated(kinds[c], dop[c])), floor);
            self.hosts[i] = host;
            self.bulk_rate[i] = match m.physics.mobility_model {
                MobilityModel::Constant => m.mobility.map(|mu| 1.0 / mu),
                _ => host.neutral_rates(&among, if total > 0.0 { ion / total } else { 1.0 }),
            };
            for c in 0..2 { self.acoustic[i][c] = mobility::acoustic_coefficient(c, total, m.t); }
            if m.physics.mobility_model != MobilityModel::Constant && total > 0.0 && (0..2).any(|c| !self.level[c][i].is_nan()) {
                // Only the ionised fraction varies with bias. Tabulating its
                // scattering rate avoids its powers on every edge of every
                // line-search trial.
                self.impurity_tables[i] = (0..=128).map(|k| host.neutral_rates(&among, k as f64 / 128.0)).collect();
            }
        }
        self.lateral_rate.clone_from(&self.bulk_rate);
    }

    // Ionisation and the transverse field couple an edge to other
    // potentials. Refresh both at every residual. Small-signal analysis and
    // cold isothermal Newton steps also differentiate the rates.
    fn refresh_mobility(&mut self) {
        if self.material.physics.mobility_model == MobilityModel::Constant { return; }
        for (i, normal) in self.geometry.normal.iter().enumerate() {
            let m = self.local.get(i).unwrap_or(&self.material);
            let table = &self.impurity_tables[i];
            if !table.is_empty() {
                let dop = [self.device.donors[i], self.device.acceptors[i]];
                let total = dop[0] + dop[1];
                let eta = [(self.state.psi[i] - self.state.phi[0][i]) / m.vt,
                    (self.state.phi[1][i] - self.state.psi[i] - m.gap) / m.vt];
                let mut ion = 0.0;
                let mut df = [0.0; 3];
                for (c, kind) in [Carrier::Electron, Carrier::Hole].into_iter().enumerate() {
                    if self.level[c][i].is_nan() {
                        ion += dop[c];
                    } else {
                        let (f, g) = occupation(eta[c] + self.level[c][i] + m.ln_degeneracy(kind));
                        ion += dop[c] * f;
                        let deriv = (if c == 0 { -1.0 } else { 1.0 }) * g * (dop[c] / total) / m.vt;
                        df[0] += deriv;
                        df[c+1] = -deriv;
                    }
                }
                let steps = table.len()-1;
                self.ionized[i] = (ion / total).clamp(0.0, 1.0);
                let u = self.ionized[i] * steps as f64;
                let k = (u as usize).min(steps-1);
                self.ion_slope[i] = df;
                for c in 0..2 {
                    let slope = table[k+1][c] - table[k][c];
                    self.bulk_rate[i][c] = table[k][c] + (u-k as f64) * slope;
                    self.rate_slope[i][c] = steps as f64 * slope;
                }
            }
            self.lateral_rate[i] = self.bulk_rate[i];
            if m.physics.mobility_model == MobilityModel::Bulk { continue; }
            let Some((surface, a, b, inv)) = *normal else { continue };
            let field = (self.state.psi[a] - self.state.psi[b]) * inv;
            let c = usize::from(self.device.donors[i] > self.device.acceptors[i]);
            self.lateral_rate[i][c] = self.hosts[i].inversion_rate(self.ionized[i], self.density(i,c,0.0));
            for c in 0..2 {
                let f = if c == 0 { field } else { -field };
                self.lateral_rate[i][c] += self.interface_rate(i, surface, c, f);
            }
        }
    }

    fn density(&self, i: usize, c: usize, energy_step: f64) -> f64 {
        let m = self.local.get(i).unwrap_or(&self.material);
        let energy = if c == 0 { self.state.psi[i]-self.state.phi[c][i] } else { self.state.phi[c][i]-self.state.psi[i]-m.gap };
        (m.mobile[c].eval((energy + energy_step - self.shift[i][c]) / m.vt).0 + m.ln_states[c]).exp()
    }

    fn interface_rate(&self, i: usize, surface: usize, c: usize, field: f64) -> f64 {
        let m = self.local.get(i).unwrap_or(&self.material);
        let acoustic_roughness = mobility::surface_rate(c, field, self.acoustic[i][c]);
        if m.physics.surface_scatterers == 0.0 { return acoustic_roughness; }
        let depth=self.device.depth(i,surface);
        let eps = 0.5 * (m.eps + self.geometry.interface_eps[surface]);
        let sheet = m.eps * field.max(0.0) / Q;
        acoustic_roughness + mobility::coulomb_rate(c, m.t, eps, depth, m.physics.surface_scatterers, sheet)
    }

    /// The doped region each ohmic contact sits on: the silicon points
    /// reached from it through doping of the same kind.
    fn regions(&mut self) {
        let nn = self.device.nodes();
        let kind = |i: usize| self.device.donors[i] >= self.device.acceptors[i];
        let mut next = vec![vec![]; nn];
        for e in &self.geometry.edges {
            if e.c_semi > 0.0 {
                next[e.a].push(e.b);
                next[e.b].push(e.a);
            }
        }
        for (k, c) in self.device.contacts.iter().enumerate() {
            if c.barrier.is_some() {
                continue;
            }
            let mut seen = vec![false; nn];
            let mut queue: Vec<usize> = c.nodes.clone();
            for n in &queue {
                seen[*n] = true;
            }
            while let Some(i) = queue.pop() {
                for j in &next[i] {
                    if !seen[*j] && kind(*j) == kind(i) && self.contact_of[*j] == NONE {
                        seen[*j] = true;
                        queue.push(*j);
                        self.region[k].push(*j);
                    }
                }
            }
        }
    }

    /// The logarithms of the positive and of the negative charge of a
    /// silicon point (per cm^3) at given potentials.
    fn ln_charges(&self, i: usize, psi: f64, phin: f64, phip: f64) -> (f64, f64) {
        let m = self.local.get(i).unwrap_or(&self.material);
        let eta = [(psi - phin) / m.vt, (phip - psi - m.gap) / m.vt];
        let free = |c: usize| m.all[c].eval(eta[c]).0 + m.ln_states[c];
        let ionised = |c: usize, total: f64| {
            if total <= 0.0 {
                return f64::NEG_INFINITY;
            }
            if self.level[c][i].is_nan() {
                return total.ln();
            }
            // ln of 1 / (1 + exp(z))
            let z = eta[c] + self.level[c][i] + m.ln_degeneracy(if c == 0 { Carrier::Electron } else { Carrier::Hole });
            total.ln() - if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() }
        };
        let sum = |a: f64, b: f64| {
            let top = a.max(b);
            if top == f64::NEG_INFINITY { top } else { top + ((a - top).exp() + (b - top).exp()).ln() }
        };
        (sum(free(1), ionised(0, self.device.donors[i])), sum(free(0), ionised(1, self.device.acceptors[i])))
    }

    /// The potential at which a silicon point is neutral with both
    /// quasi-Fermi potentials at zero, found on the logarithms of its
    /// charges: at 4 K the charges of a frozen point are far below the
    /// smallest double.
    fn neutral_potential(&self, i: usize) -> f64 {
        let (mut lo, mut hi) = (-self.material.gap - 1.5, 1.5);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if mid==lo || mid==hi {break;}
            let (plus, minus) = self.ln_charges(i, mid, 0.0, 0.0);
            if plus > minus { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    }

    /// Every contact at zero volts and every point neutral: where the
    /// first solution starts from.
    fn start(&mut self) {
        for i in 0..self.device.nodes() {
            self.state.psi[i] = if self.geometry.semi[i] { self.neutral[i] } else { 0.0 };
        }
        self.state.phi = [vec![0.0; self.device.nodes()], vec![0.0; self.device.nodes()]];
        for b in &mut self.bias {
            *b = 0.0;
        }
        self.hold_contacts();
    }

    /// The values the contacts impose.
    fn hold_contacts(&mut self) {
        for (k, c) in self.device.contacts.iter().enumerate() {
            let v = self.bias[k];
            for n in &c.nodes {
                match c.barrier {
                    Some(b) => self.state.psi[*n] = v - b,
                    None => {
                        self.state.psi[*n] = v + self.neutral[*n];
                        self.state.phi[0][*n] = v;
                        self.state.phi[1][*n] = v;
                    }
                }
            }
        }
        // a carrier that is not solved follows its reference contact
        for c in 0..2 {
            if !self.solved[c] {
                let v = self.bias.get(self.reference[c]).copied().unwrap_or(0.0);
                for i in 0..self.device.nodes() {
                    if self.geometry.semi[i] && self.phi_index[i] != NONE {
                        self.state.phi[c][i] = v;
                    }
                }
            }
        }
    }

    /// Move the contacts to new voltages; the doped region of each ohmic
    /// contact follows it rigidly, which is nearly where it ends up.
    fn move_contacts(&mut self, to: &[f64]) {
        for k in 0..to.len() {
            let dv = to[k] - self.bias[k];
            if dv != 0.0 && self.device.contacts[k].barrier.is_none() {
                for i in &self.region[k] {
                    self.state.psi[*i] += dv;
                    let majority = if self.device.donors[*i] >= self.device.acceptors[*i] { 0 } else { 1 };
                    if self.solved[majority] {
                        self.state.phi[majority][*i] += dv;
                    }
                }
            }
            self.bias[k] = to[k];
        }
        self.hold_contacts();
    }

    /// The net charge of a silicon point in elementary charges per cm^3,
    /// with its derivatives to the potential and the two quasi-Fermi
    /// potentials.
    fn charge(&self, i: usize, psi: f64) -> Dual<3> {
        let m = self.local.get(i).unwrap_or(&self.material);
        let psi = Dual::<3>::var(psi, 0);
        let eta = [(psi - Dual::var(self.state.phi[0][i], 1)) / m.vt, (Dual::var(self.state.phi[1][i], 2) - psi - m.gap) / m.vt];
        let free = |c: usize| (m.all[c].ln(eta[c] - self.shift[i][c] / m.vt) + m.ln_states[c]).exp();
        let ionised = |c: usize, total: f64| {
            if total <= 0.0 || self.level[c][i].is_nan() {
                return Dual::c(total.max(0.0));
            }
            let z = eta[c] + (self.level[c][i] + m.ln_degeneracy(if c == 0 { Carrier::Electron } else { Carrier::Hole }));
            let (f, g) = occupation(z.v);
            z.chain(total * f, -total * g)
        };
        // Ohmic ends impose the neutral potential of the bulk doped contact.
        // Retain its compensating carriers in the terminal Gauss charge.
        let depleted=self.contact_of[i]==NONE && (self.sheet_reservoir || self.empty_dot.get(i)==Some(&true));
        let mobile=if depleted {Dual::c(0.)} else {free(1)-free(0)};
        mobile + ionised(0, self.device.donors[i]) - ionised(1, self.device.acceptors[i])
    }

    fn sheet_electrons(&self,i:usize,psi:f64) -> Dual<3> {
        if self.sheet_reservoir && self.contact_of[i]==NONE && !self.empty_dot[i] && self.geometry.interface_length[i]>0. {
            let energy=Dual::var(psi,0)-Dual::var(self.state.phi[0][i],1);
            let vt=self.material.vt;
            let eta=energy.v/vt;
            let density=energy.v.max(0.)+vt*(-eta.abs()).exp().ln_1p();
            let states=crate::quantum::subband_dos(0)*self.geometry.interface_length[i];
            energy.chain(density,occupation(-eta).0)*states
        } else {Dual::c(0.)}
    }

    /// Number of elementary charges per unit depth in a silicon box,
    /// including its share of each adjoining Si/oxide face.
    fn box_charge(&self, i: usize, psi: f64) -> Dual<3> {
        let mut charge = self.charge(i, psi) * self.geometry.area[i];
        if self.sheet_reservoir {charge=charge-self.sheet_electrons(i,psi);}
        charge=charge+self.fixed_interface_charge*self.geometry.interface_length[i];
        if let Some(q)=self.surfaces.as_ref().and_then(|s|s.charge.get(i)) {charge=charge+*q;}
        if let Some(count)=self.fixed_electrons.get(i) {charge=charge-*count/self.device.width;}
        if let Some(traps) = self.material.physics.interface_traps {
            let m = self.local.get(i).unwrap_or(&self.material);
            let length = self.geometry.interface_length[i];
            if length > 0.0 {
                charge = charge + traps.charge(Dual::var(psi, 0), Dual::var(self.state.phi[0][i], 1),
                    Dual::var(self.state.phi[1][i], 2), m.vt, m.gap) * length;
            }
        }
        charge
    }

    /// Poisson's equation at every free point, in volts (each row divided
    /// by the couplings of its point); with `matrix`, its Jacobian too.
    /// Returns the residual.
    fn poisson_equation(&mut self, psi: &[f64], matrix: bool) -> Vec<f64> {
        let start=std::time::Instant::now();
        let mut r = vec![0.0; self.poisson.pattern.n];
        if matrix {
            self.poisson.begin();
        }
        for i in 0..psi.len() {
            let k = self.psi_index[i];
            if k == NONE {
                continue;
            }
            let rho = if self.geometry.semi[i] { self.box_charge(i, psi[i]) } else { Dual::c(0.0) };
            let scale = Q / self.diagonal[i];
            r[k] -= scale * rho.v;
            if matrix {
                self.poisson.add(k, k, 1.0 - scale * rho.d[0]);
            }
        }
        for e in 0..self.geometry.edges.len() {
            let Edge { a, b, c_eps, .. } = self.geometry.edges[e];
            let (ka, kb) = (self.psi_index[a], self.psi_index[b]);
            let d = psi[a] - psi[b];
            if ka != NONE {
                r[ka] += c_eps * d / self.diagonal[a];
                if matrix && kb != NONE {
                    self.poisson.add(ka, kb, -c_eps / self.diagonal[a]);
                }
            }
            if kb != NONE {
                r[kb] -= c_eps * d / self.diagonal[b];
                if matrix && ka != NONE {
                    self.poisson.add(kb, ka, -c_eps / self.diagonal[b]);
                }
            }
        }
        // each row was stamped as psi_i - sum(c psi_j) / sum(c): a held neighbour is in the residual only
        self.poisson.record_assembly(start,matrix);
        r
    }

    /// Solve Poisson's equation for the potential at the present
    /// quasi-Fermi potentials. Returns the largest change of the potential.
    fn solve_poisson(&mut self) -> Result<f64> {
        let tol = self.controls.tolerance * self.material.vt;
        let mut psi = self.state.psi.clone();
        let start = psi.clone();
        let norm = |r: &[f64]| r.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for _ in 0..self.controls.max_iterations {
            let mut r = self.poisson_equation(&psi, true);
            let before = norm(&r);
            r.iter_mut().for_each(|x| *x = -*x);
            self.poisson.solve(&mut r)?;
            self.factorisations += 1;
            let step = norm(&r);
            // no point moves by more than a volt in one iteration
            let mut t = if step > 1.0 { 1.0 / step } else { 1.0 };
            let mut trial = psi.clone();
            loop {
                for i in 0..psi.len() {
                    if self.psi_index[i] != NONE {
                        trial[i] = psi[i] + t * r[self.psi_index[i]];
                    }
                }
                if step < tol {
                    break;
                }
                let after = norm(&self.poisson_equation(&trial, false));
                // (a residual of 1e-14 V is the rounding of the sums)
                if after.is_finite() && (after < before || before < 1e-14) {
                    break;
                }
                t *= 0.5;
                if t < 1e-10 {
                    bail!("Poisson's equation: no step lowers the residual ({before:.3e} V)");
                }
            }
            psi = trial;
            if step < tol {
                let moved = psi.iter().zip(&start).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                self.state.psi = psi;
                return Ok(moved);
            }
        }
        bail!("Poisson's equation did not converge in {} iterations", self.controls.max_iterations)
    }

    /// What the flux of a carrier along an edge is made of, with derivatives
    /// to the potentials of `a` and `b` and the quasi-Fermi potentials of
    /// `a` and `b`.
    fn edge_terms<const N:usize>(&self, carrier: usize, e: &Edge) -> EdgeTerms<N> {
        let m = self.local.get(e.a).unwrap_or(&self.material);
        let mb = self.local.get(e.b).unwrap_or(&self.material);
        // holes are electrons in potentials of the opposite sign
        let sign = if carrier == 0 { 1.0 } else { -1.0 };
        let offset = if carrier == 0 { 0.0 } else { m.gap / m.vt };
        let var = |v,k| if N==0 { Dual::<N>::c(v) } else { Dual::var(v,k) };
        let (pa, pb) = (var(self.state.psi[e.a], 0) * sign, var(self.state.psi[e.b], 1) * sign);
        let (fa, fb) = (var(self.state.phi[carrier][e.a], 2) * sign, var(self.state.phi[carrier][e.b], 3) * sign);
        let longitudinal = pb - pa;
        let (pa, pb) = (pa - self.shift[e.a][carrier], pb - self.shift[e.b][carrier]);
        let offset_b = if carrier == 0 { 0.0 } else { mb.gap / mb.vt };
        let (eta_a, eta_b) = ((pa - fa) / m.vt - offset, (pb - fb) / mb.vt - offset_b);
        let st = &m.mobile[carrier];
        let (la, lb) = (st.ln(eta_a), mb.mobile[carrier].ln(eta_b));
        // the diffusion enhancement along the edge: the step of eta over the step of the logarithm of the density
        let de = eta_b - eta_a;
        let g = if de.v.abs() > 1e-3 {
            let dl = if m.t!=mb.t && m.physics.tail_width>0. {
                ((st.ln(eta_b)-la) + (lb-mb.mobile[carrier].ln(eta_a)))*0.5
            } else { lb-la };
            de/dl
        } else { st.slope((eta_a + eta_b) * 0.5).recip() };
        // The mobility falls with the field along the edge so that the drift velocity saturates (Caughey and
        // Thomas: exponent 2 for electrons, 1 for holes). The field is that of the potential, the component
        // along the current: the equation stays linear in the density at a given potential.
        let rate = if self.device.lateral(e,&self.geometry) { &self.lateral_rate } else { &self.bulk_rate };
        let low = 2.0 / (rate[e.a][carrier] + rate[e.b][carrier]);
        let mut mobility = Dual::<N>::c(low);
        let saturation = 0.5*(m.saturation[carrier]+mb.saturation[carrier]);
        if saturation > 0.0 {
            let r = longitudinal * (low / (e.len * saturation));
            mobility = if carrier == 0 { mobility / (r * r + 1.0).sqrt() } else { mobility / ((r * r + 1e-30).sqrt() + 1.0) };
        }
        if m.t != mb.t {
            // In the absence of thermopower the driving force is the Fermi
            // voltage gradient. Fit the edge to both local endpoint densities.
            let diffusion = g*(0.5*(m.vt+mb.vt));
            let delta = (fb-fa)/diffusion;
            let (la,lb) = (la+m.ln_states[carrier],lb+mb.ln_states[carrier]);
            return EdgeTerms { enhancement:g.v, scale:(mobility*diffusion*e.c_semi).ln(), la, lb, x:lb-la+delta, delta };
        }
        EdgeTerms { enhancement:g.v, scale: (mobility * g * (m.vt * e.c_semi)).ln() + m.ln_states[carrier], la, lb, x: (pb - pa) / (g * m.vt), delta: (fb - fa) / (g * m.vt) }
    }

    /// The flux of a carrier along an edge from `a` to `b`, in carriers per
    /// second and cm of depth, as `exp(A) * M`.
    fn flux(&self, carrier: usize, e: &Edge) -> (Dual<4>, Dual<4>) {
        self.edge_flux(carrier,e)
    }

    fn edge_flux<const N:usize>(&self, carrier:usize, e:&Edge) -> (Dual<N>,Dual<N>) {
        let t = self.edge_terms::<N>(carrier, e);
        Self::net_flux(t)
    }

    fn net_flux<const N:usize>(t:EdgeTerms<N>) -> (Dual<N>,Dual<N>) {
        if t.delta.v >= 0.0 {
            (t.scale + t.la + ln_bernoulli(-t.x), -((-t.delta).exp_m1()))
        } else {
            (t.scale + t.lb + ln_bernoulli(t.x), t.delta.exp_m1())
        }
    }

    /// The recombination of a point times its area is `exp(a) * (1 -
    /// exp(-split))`: `a` (the logarithm of the rate of capture) and
    /// `split` (the distance of the two quasi-Fermi potentials in `kT/q`),
    /// with derivatives to its potential and its two quasi-Fermi potentials.
    fn recombination_terms(&self, i: usize) -> (Dual<3>, Dual<3>) {
        let m = self.local.get(i).unwrap_or(&self.material);
        let psi = Dual::<3>::var(self.state.psi[i], 0);
        let (fn_, fp) = (Dual::<3>::var(self.state.phi[0][i], 1), Dual::<3>::var(self.state.phi[1][i], 2));
        let ln_n = m.mobile[0].ln((psi - fn_ - self.shift[i][0]) / m.vt) + m.ln_states[0];
        let ln_p = m.mobile[1].ln((fp - psi - m.gap - self.shift[i][1]) / m.vt) + m.ln_states[1];
        // traps at mid-gap: n1 = p1 = the intrinsic density
        let ln_ni = 0.5 * (m.ln_states[0] + m.ln_states[1] - m.gap / m.vt);
        let terms = [ln_n + m.lifetime[1].ln(), ln_p + m.lifetime[0].ln(), Dual::c(ln_ni + m.lifetime[1].ln()), Dual::c(ln_ni + m.lifetime[0].ln())];
        let top = terms.iter().fold(f64::NEG_INFINITY, |t, x| t.max(x.v));
        let den = (terms[0] - top).exp() + (terms[1] - top).exp() + (terms[2] - top).exp() + (terms[3] - top).exp();
        let bulk=ln_n + ln_p - (den.ln() + top) + self.geometry.area[i].ln();
        let split=(fp-fn_)/m.vt;
        let capture=self.surfaces.as_ref().and_then(|s|s.capture.get(i)).copied().unwrap_or(0.);
        if capture==0. {return (if m.physics.recombination {bulk} else {Dual::c(f64::NEG_INFINITY)},split);}
        // Equal electron and hole capture velocities at a midgap surface trap.
        // Add the integrated surface and volume rates before the common
        // (1-exp(-split)) term, so equilibrium and cold detailed balance hold.
        let hi=ln_n.v.max(ln_p.v).max(ln_ni);
        let den=(ln_n-hi).exp()+(ln_p-hi).exp()+2.*(ln_ni-hi).exp();
        let surface=ln_n+ln_p-(den.ln()+hi)+capture.ln();
        if !m.physics.recombination {return (surface,split);}
        let hi=surface.v.max(bulk.v);
        (((surface-hi).exp()+(bulk-hi).exp()).ln()+hi,split)
    }

    /// The net recombination of a point times its area, as `exp(A) * M`.
    fn recombination(&self, i: usize) -> (Dual<3>, Dual<3>) {
        let (a, split) = self.recombination_terms(i);
        if split.v >= 0.0 { (a, -((-split).exp_m1())) } else { (a - split, split.exp_m1()) }
    }

    fn recombines(&self) -> bool {
        self.solved[0] && self.solved[1] && (self.material.physics.recombination || self.surfaces.as_ref().is_some_and(|s|!s.capture.is_empty()))
    }

    /// The three equations together at the present state: Poisson's in
    /// volts, each continuity equation divided by the largest term of its
    /// row (by `fixed` when given, so that two states can be compared);
    /// with `matrix`, their Jacobian too. Returns the residual and the
    /// logarithms of the row divisors.
    fn coupled_equations(&mut self, matrix: bool, fixed: Option<&[Vec<f64>; 2]>) -> (Vec<f64>, [Vec<f64>; 2]) {
        self.assemble(matrix, fixed, None)
    }

    fn assemble(&mut self, matrix: bool, fixed: Option<&[Vec<f64>; 2]>, mut signal: Option<&mut SmallSignal>) -> (Vec<f64>, [Vec<f64>; 2]) {
        let start=std::time::Instant::now();
        self.refresh_mobility();
        let n = self.coupled.pattern.n;
        macro_rules! stamp {
            ($row:expr, $col:expr, $value:expr) => {{
                let col = $col;
                if let Some(ac) = signal.as_deref_mut() { ac.add($row, col, $value); }
                else if col < n { self.coupled.add($row, col, $value); }
            }}
        }
        let nn = self.device.nodes();
        let mut r = vec![0.0; self.coupled.pattern.n];
        if matrix && signal.is_none() {
            self.coupled.begin();
        }
        for i in 0..nn {
            let k = self.psi_index[i];
            if k == NONE {
                continue;
            }
            let rho = if self.geometry.semi[i] { self.box_charge(i, self.state.psi[i]) } else { Dual::c(0.0) };
            let scale = Q / self.diagonal[i];
            r[k] -= scale * rho.v;
            if matrix {
                stamp!(k, k, 1.0 - scale * rho.d[0]);
                for c in 0..2 {
                    stamp!(k, self.columns[i][1 + c], -scale * rho.d[1 + c]);
                }
            }
        }
        for e in 0..self.geometry.edges.len() {
            let Edge { a, b, c_eps, .. } = self.geometry.edges[e];
            let (ka, kb) = (self.psi_index[a], self.psi_index[b]);
            let d = self.state.psi[a] - self.state.psi[b];
            if ka != NONE {
                r[ka] += c_eps * d / self.diagonal[a];
                if matrix {
                    stamp!(ka, self.columns[b][0], -c_eps / self.diagonal[a]);
                }
            }
            if kb != NONE {
                r[kb] -= c_eps * d / self.diagonal[b];
                if matrix {
                    stamp!(kb, self.columns[a][0], -c_eps / self.diagonal[b]);
                }
            }
        }
        let both = self.recombines();
        let edges: Vec<usize> = (0..self.geometry.edges.len()).filter(|e| self.geometry.edges[*e].c_semi > 0.0).collect();
        let lost: Vec<(Dual<3>, Dual<3>)> = if both { (0..nn).map(|i| if self.phi_index[i] != NONE { self.recombination(i) } else { (Dual::c(0.0), Dual::c(0.0)) }).collect() } else { vec![] };
        let mut tops = [vec![], vec![]];
        for carrier in 0..2 {
            let at = self.offset[carrier];
            if at == NONE {
                continue;
            }
            // Once kT is narrow, screening and freeze-out can change markedly
            // within a gate step. Include their tangent in the cold DC matrix.
            let implicit = matrix && self.material.physics.mobility_model!=MobilityModel::Constant
                && (signal.is_some() || self.controls.thermal.is_none() && self.material.t<10.);
            let gradients:Vec<_> = if implicit {
                (0..nn).map(|i| [false,true].map(|lateral| self.mobility_gradient(i,carrier,lateral))).collect()
            } else { Vec::new() };
            let fluxes: Vec<(Dual<4>, Dual<4>)> = edges.iter().map(|e| {
                if matrix { self.flux(carrier,&self.geometry.edges[*e]) }
                else {
                    let (a,m) = self.edge_flux::<0>(carrier,&self.geometry.edges[*e]);
                    (Dual::c(a.v),Dual::c(m.v))
                }
            }).collect();
            let top = match fixed {
                Some(f) => f[carrier].clone(),
                None => {
                    let mut top = vec![f64::NEG_INFINITY; nn];
                    for (k, e) in edges.iter().enumerate() {
                        let Edge { a, b, .. } = self.geometry.edges[*e];
                        top[a] = top[a].max(fluxes[k].0.v);
                        top[b] = top[b].max(fluxes[k].0.v);
                    }
                    if both {
                        for i in 0..nn {
                            if self.phi_index[i] != NONE {
                                top[i] = top[i].max(lost[i].0.v);
                            }
                        }
                    }
                    for (scale,&pairs) in top.iter_mut().zip(&self.log_pairs) {*scale=scale.max(pairs+self.log_light);}
                    top
                }
            };
            for (k, e) in edges.iter().enumerate() {
                let Edge { a, b, .. } = self.geometry.edges[*e];
                let (ln, m) = fluxes[k];
                // the flux leaves a and enters b
                for (node, out, own, far) in [(a, 1.0, 2, 3), (b, -1.0, 3, 2)] {
                    let row = self.phi_index[node];
                    if row == NONE {
                        continue;
                    }
                    let other = if node == a { b } else { a };
                    let w = out * (ln.v - top[node]).exp();
                    r[at + row] += w * m.v;
                    if matrix {
                        let d = |k: usize| w * (ln.d[k] * m.v + m.d[k]);
                        stamp!(at + row, self.columns[node][carrier + 1], d(own));
                        stamp!(at + row, self.columns[other][carrier + 1], d(far));
                        stamp!(at + row, self.columns[node][0], d(own - 2));
                        stamp!(at + row, self.columns[other][0], d(far - 2));
                        if implicit {
                            let lateral = self.device.lateral(&self.geometry.edges[*e],&self.geometry);
                            let weight = w*m.v*self.mobility_weight(&self.geometry.edges[*e],carrier,lateral);
                            for i in [a,b] {
                                let d = gradients[i][usize::from(lateral)];
                                for j in 0..3 { stamp!(at+row,self.columns[i][j],weight*d[j]); }
                                if let Some((_,lo,hi,_)) = self.geometry.normal[i].filter(|_| lateral) {
                                    stamp!(at+row,self.columns[lo][0],weight*d[3]);
                                    stamp!(at+row,self.columns[hi][0],-weight*d[3]);
                                }
                            }
                        }
                    }
                }
            }
            if both {
                for i in 0..nn {
                    let k = self.phi_index[i];
                    if k == NONE {
                        continue;
                    }
                    let (ln, m) = lost[i];
                    let w = (ln.v - top[i]).exp();
                    r[at + k] += w * m.v;
                    if matrix {
                        let d = |k: usize| w * (ln.d[k] * m.v + m.d[k]);
                        for j in 0..3 { stamp!(at + k, self.columns[i][j], d(j)); }
                    }
                }
            }
            for (i,&pairs) in self.log_pairs.iter().enumerate() {
                let row=self.phi_index[i];
                if row!=NONE {r[at+row]-=(pairs+self.log_light-top[i]).exp();}
            }
            tops[carrier] = top;
        }
        if let Some(ac)=signal {ac.matrix.record_assembly(start,matrix);} else {self.coupled.record_assembly(start,matrix);}
        (r, tops)
    }

    // Rate derivatives at a node with respect to (psi, Fn, Fp) and
    // the normal potential difference. Several edge rows share these.
    fn mobility_gradient(&self, i:usize, c:usize, lateral:bool) -> [f64;4] {
        let m = &self.material;
        let mut ion = self.rate_slope[i][c];
        let mut crowd = 0.0;
        let mut field = 0.0;
        let sign = if c==0 {1.} else {-1.};
        if let Some((surface,a,b,inv)) = self.geometry.normal[i].filter(|_| lateral && m.physics.mobility_model==MobilityModel::Surface) {
            if c == usize::from(self.device.donors[i] > self.device.acceptors[i]) {
                let f = self.ionized[i];
                let host = self.hosts[i];
                let density = self.density(i,c,0.);
                let (lo,hi) = ((f-1e-5).max(0.),(f+1e-5).min(1.));
                ion = (host.inversion_rate(hi,density)-host.inversion_rate(lo,density))/(hi-lo);
                let h = 1e-4*m.vt;
                crowd = sign*(host.inversion_rate(f,self.density(i,c,h))-host.inversion_rate(f,self.density(i,c,-h)))/(2.*h);
            }
            let f = sign*inv*(self.state.psi[a]-self.state.psi[b]);
            if f>0. {
                let h = 1e-5*f;
                field = sign*inv*(self.interface_rate(i,surface,c,f+h)-self.interface_rate(i,surface,c,f-h))/(2.*h);
            }
        }
        let mut d = self.ion_slope[i].map(|s| s*ion);
        d[0] += crowd;
        d[c+1] -= crowd;
        [d[0],d[1],d[2],field]
    }

    fn mobility_weight(&self, edge:&Edge, c:usize, lateral:bool) -> f64 {
        let rate = if lateral { &self.lateral_rate } else { &self.bulk_rate };
        let rates = rate[edge.a][c]+rate[edge.b][c];
        let mut weight = -1./rates;
        let vs = self.material.saturation[c];
        if vs>0. {
            let r = (self.state.psi[edge.a]-self.state.psi[edge.b]).abs()*2./(edge.len*vs*rates);
            weight /= if c==0 { 1.+r*r } else { 1.+r };
        }
        weight
    }

    fn mobility_derivatives(&self, edge:&Edge, c:usize, flux:f64, mut add:impl FnMut(usize,f64)) {
        if self.material.physics.mobility_model==MobilityModel::Constant || flux==0. { return; }
        let lateral = self.device.lateral(edge,&self.geometry);
        let weight = flux*self.mobility_weight(edge,c,lateral);
        for i in [edge.a,edge.b] {
            let d = self.mobility_gradient(i,c,lateral);
            for j in 0..3 { add(self.columns[i][j],weight*d[j]); }
            if let Some((_,a,b,_)) = self.geometry.normal[i].filter(|_| lateral) {
                add(self.columns[a][0],weight*d[3]);
                add(self.columns[b][0],-weight*d[3]);
            }
        }
    }

    /// Move the state from `base` by the fraction `t` of a Newton step.
    /// The potential takes its step as it is. The density of a carrier
    /// follows the two parts of its step each in the variable its equation
    /// is nearly linear in: the part from the potential in the potential
    /// (what Poisson's equation sees), the part from the quasi-Fermi
    /// potential as the ratio of densities it means (what a continuity
    /// equation sees: a ratio below 1e-8 cannot be told from zero and is
    /// taken as that). Where the two parts oppose, what is left of the
    /// larger. Returns the largest change, in `kT/q`.
    fn apply(&mut self, base: &State, step: &[f64], t: f64) -> f64 {
        let mut moved = 0.0f64;
        for i in 0..self.device.nodes() {
            let m = self.local.get(i).unwrap_or(&self.material);
            let dpsi = if self.psi_index[i] != NONE { t * step[self.psi_index[i]] } else { 0.0 };
            self.state.psi[i] = base.psi[i] + dpsi;
            moved = moved.max(dpsi.abs() / m.vt);
            for c in 0..2 {
                if self.offset[c] == NONE || self.phi_index[i] == NONE {
                    continue;
                }
                let sign = if c == 0 { 1.0 } else { -1.0 };
                let offset = if c == 0 { 0.0 } else { m.gap / m.vt };
                let st = &m.mobile[c];
                let eta = (sign * (base.psi[i] - base.phi[c][i]) - self.shift[i][c]) / m.vt - offset;
                let dphi = t * step[self.offset[c] + self.phi_index[i]];
                let (a, b) = (sign * dpsi / m.vt, -sign * dphi / m.vt);
                // what the quasi-Fermi potential's part adds to eta, as a ratio of densities from `at`
                let ratio = |at: f64, by: f64| st.shift(at, (1.0 + st.eval(at).1 * by).clamp(1e-8, 1e300).ln());
                let change = if a * b >= 0.0 {
                    ratio(eta + a, b)
                } else if a.abs() >= b.abs() {
                    b
                } else {
                    ratio(eta, a + b) - a
                };
                // (a step this small is the step itself, to its last digit)
                let change = if (change - b).abs() <= 1e-9 * b.abs() { dphi } else { -sign * m.vt * change };
                moved = moved.max(change.abs() / m.vt);
                self.state.phi[c][i] = base.phi[c][i] + change;
            }
        }
        moved
    }

    /// Newton's method on the three equations together, from the present
    /// state. False, and the state as it was, where it does not get there.
    fn newton(&mut self) -> Result<bool> {
        let saved = self.state.clone();
        let vt = self.material.vt;
        let np = self.poisson.pattern.n;
        // Poisson's rows in kT/q, the continuity rows as fractions of their largest term
        let size = |r: &[f64]| r.iter().enumerate().fold(0.0f64, |m, (k, x)| m.max(if k < np { x.abs() / vt } else { x.abs() }));
        for _ in 0..self.controls.newton_iterations {
            self.coupled.profile.newton_iterations+=1;
            let (mut r, tops) = self.coupled_equations(true, None);
            let before = size(&r);
            r.iter_mut().for_each(|x| *x = -*x);
            if let Err(error)=self.coupled.solve(&mut r) {
                if self.controls.device!="cpu" || self.gives_up(&self.coupled,&error)? {return Err(error);}
                break;
            }
            self.factorisations += 1;
            let base = self.state.clone();
            // no potential moves by more than a volt in one iteration
            let far = r[..np].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let mut t = if far > 1.0 { 1.0 / far } else { 1.0 };
            let mut longer = f64::INFINITY;
            loop {
                let moved = self.apply(&base, &r, t);
                if t == 1.0 && moved < self.controls.tolerance {
                    return Ok(true);
                }
                let after = size(&self.coupled_equations(false, Some(&tops)).0);
                // (below 1e-12 the residual is the rounding of its sums)
                if after.is_finite() && (after < before || before < 1e-12) {
                    break;
                }
                // (a shorter step that moves as far is one of densities falling to nothing: Gummel's ground)
                t *= 0.5;
                if t < 1e-3 || moved > 0.7 * longer {
                    self.state = saved;
                    return Ok(false);
                }
                longer = moved;
            }
        }
        self.state = saved;
        Ok(false)
    }

    /// On transfer the contact voltages are already right. Follow the
    /// Newton direction in the three potentials with a common line search.
    /// Scaling each residual by its original row norm makes trial lengths
    /// comparable even in regions with an exponentially small population.
    fn correct_section(&mut self) -> Result<bool> {
        let vt=self.material.vt;
        let np=self.poisson.pattern.n;
        let norm=|r:&[f64]| r.iter().enumerate().map(|(i,v)| if i<np {v/vt} else {*v})
            .map(|v|v*v).sum::<f64>().sqrt();
        let ohmic=self.device.contacts.iter().zip(&self.bias).filter(|(c,_)|c.barrier.is_none()).map(|(_,v)|*v);
        let lo=ohmic.clone().fold(f64::INFINITY,f64::min);
        let hi=ohmic.fold(f64::NEG_INFINITY,f64::max);
        for _ in 0..self.controls.newton_iterations {
            let (mut step,tops)=self.coupled_equations(true,None);
            let before=norm(&step);
            self.coupled.profile.newton_iterations+=1;
            step.iter_mut().for_each(|v|*v= -*v);
            if let Err(error)=self.coupled.solve(&mut step) {
                if self.gives_up(&self.coupled,&error)? {return Err(error);}
                return Ok(false);
            }
            self.factorisations+=1;
            let far=step.iter().map(|v|v.abs()).fold(0.,f64::max);
            let base=self.state.clone();
            // A depleted node can request a huge voltage. Limit that node
            // locally so the conducting channel can still take its step.
            for i in 0..self.device.nodes() {
                let cols=self.columns[i];
                if cols[0]<np {step[cols[0]]=step[cols[0]].clamp(-0.1,0.1);}
                for c in 0..2 {
                    if self.solved[c] && self.phi_index[i]!=NONE {
                        let f=base.phi[c][i];
                        step[cols[c+1]]=(f+step[cols[c+1]].clamp(-0.1,0.1)).clamp(lo,hi)-f;
                    }
                }
            }
            let mut t=1.;
            loop {
                for i in 0..self.device.nodes() {
                    let cols=self.columns[i];
                    if cols[0]<np {self.state.psi[i]=base.psi[i]+t*step[cols[0]];}
                    for c in 0..2 {
                        if self.solved[c] && self.phi_index[i]!=NONE {
                            self.state.phi[c][i]=base.phi[c][i]+t*step[cols[c+1]];
                        }
                    }
                }
                if t==1. && far<self.controls.tolerance*vt {return Ok(true);}
                let after=norm(&self.coupled_equations(false,Some(&tops)).0);
                if after<before*(1.-1e-7) {break;}
                t*=0.5;
                if t<1./4096. {
                    self.state=base;
                    return Ok(false);
                }
            }
        }
        Ok(false)
    }

    /// One step of Gummel's iteration for a carrier: its continuity
    /// equation at the present potential, with the diffusion enhancement of
    /// every edge as it is now. That equation is linear in the densities,
    /// and its solution is positive whatever the state it starts from. The
    /// unknown is the ratio of the new density of each point to its present
    /// one. Returns the largest change of the quasi-Fermi potential, in
    /// `kT/q`.
    fn continuity_step(&mut self, carrier: usize) -> Result<(f64, bool)> {
        let start=std::time::Instant::now();
        self.refresh_mobility();
        let nn = self.device.nodes();
        let sign = if carrier == 0 { 1.0 } else { -1.0 };
        let both = self.recombines();
        let edges: Vec<usize> = (0..self.geometry.edges.len()).filter(|e| self.geometry.edges[*e].c_semi > 0.0).collect();
        // the flux from a to b is exp(parts.0) of the ratio at a less exp(parts.1) of the ratio at b
        let parts: Vec<(f64, f64)> = edges
            .iter()
            .map(|e| {
                let t = self.edge_terms::<0>(carrier, &self.geometry.edges[*e]);
                ((t.scale + t.la + ln_bernoulli(-t.x)).v, (t.scale + t.lb + ln_bernoulli(t.x)).v)
            })
            .collect();
        // capture is proportional to the density, release is not
        let lost: Vec<(f64, f64)> = if both { (0..nn).map(|i| if self.phi_index[i] != NONE { let (a, split) = self.recombination_terms(i); (a.v, a.v - split.v) } else { (0.0, 0.0) }).collect() } else { vec![] };
        let mut top = vec![f64::NEG_INFINITY; nn];
        for (k, e) in edges.iter().enumerate() {
            let Edge { a, b, .. } = self.geometry.edges[*e];
            top[a] = top[a].max(parts[k].0).max(parts[k].1);
            top[b] = top[b].max(parts[k].0).max(parts[k].1);
        }
        if both {
            for i in 0..nn {
                if self.phi_index[i] != NONE {
                    top[i] = top[i].max(lost[i].0).max(lost[i].1);
                }
            }
        }
        for (scale,&pairs) in top.iter_mut().zip(&self.log_pairs) {*scale=scale.max(pairs+self.log_light);}
        let stamps = &mut self.continuity[carrier];
        stamps.begin();
        let mut r = vec![0.0; stamps.pattern.n];
        for (k, e) in edges.iter().enumerate() {
            let Edge { a, b, .. } = self.geometry.edges[*e];
            let (ka, kb) = (self.phi_index[a], self.phi_index[b]);
            for (row, other, node, own, far) in [(ka, kb, a, parts[k].0, parts[k].1), (kb, ka, b, parts[k].1, parts[k].0)] {
                if row == NONE {
                    continue;
                }
                stamps.add(row, row, (own - top[node]).exp());
                if other != NONE {
                    stamps.add(row, other, -(far - top[node]).exp());
                } else {
                    // a contact keeps its density
                    r[row] += (far - top[node]).exp();
                }
            }
        }
        if both {
            for i in 0..nn {
                let k = self.phi_index[i];
                if k != NONE {
                    stamps.add(k, k, (lost[i].0 - top[i]).exp());
                    r[k] += (lost[i].1 - top[i]).exp();
                }
            }
        }
        for (i,&pairs) in self.log_pairs.iter().enumerate() {
            let row=self.phi_index[i];
            if row!=NONE {r[row]+=(pairs+self.log_light-top[i]).exp();}
        }
        stamps.record_assembly(start,true);
        stamps.solve(&mut r)?;
        self.factorisations += 1;
        let (mut moved, mut floored) = (0.0f64, false);
        for i in 0..nn {
            let k = self.phi_index[i];
            if k == NONE {
                continue;
            }
            if r[k].is_nan() {
                bail!("the continuity equation of the {} has no solution", if carrier == 0 { "electrons" } else { "holes" });
            }
            // (next to ratios of order one, a ratio below 1e-8 is known no better than as zero: it is taken as 1e-8)
            let ratio = r[k].max(1e-8);
            floored |= r[k] < 1e-8;
            let m = self.local.get(i).unwrap_or(&self.material);
            let offset = if carrier == 0 { 0.0 } else { m.gap/m.vt };
            let st = &m.mobile[carrier];
            let eta = (sign * (self.state.psi[i] - self.state.phi[carrier][i]) - self.shift[i][carrier]) / m.vt - offset;
            // (the logarithm of a ratio next to one, from its distance to one)
            let change = st.shift(eta, if (ratio - 1.0).abs() < 0.5 { (ratio - 1.0).ln_1p() } else { ratio.ln() });
            moved = moved.max(change.abs());
            self.state.phi[carrier][i] -= sign * m.vt * change;
        }
        Ok((moved, floored))
    }

    /// The continuity equation of a carrier at the present potential, solved
    /// again wherever a density fell by more than one solution can tell.
    fn solve_continuity(&mut self, carrier: usize) -> Result<f64> {
        let mut most = 0.0f64;
        for _ in 0..self.controls.max_iterations {
            let (moved, floored) = self.continuity_step(carrier)?;
            most = most.max(moved);
            if !floored {
                return Ok(most);
            }
        }
        bail!("the continuity equation of the {} did not settle in {} solutions", if carrier == 0 { "electrons" } else { "holes" }, self.controls.max_iterations)
    }

    /// The solution at the present contact voltages, from the present
    /// state: Poisson's equation at the present quasi-Fermi potentials,
    /// then Newton's method on the three equations together; where that
    /// does not get there, a round of Gummel's iteration (each continuity
    /// equation, then Poisson's) and Newton's method again. Returns the
    /// number of rounds.
    fn settle(&mut self) -> Result<usize> {
        if self.quantum_lines.is_empty() { return self.settle_transport(); }
        let mut rounds = 0;
        for _ in 0..self.controls.max_iterations {
            rounds += self.settle_transport()?;
            let next = crate::quantum::correction(&self.quantum_lines, &self.material, &self.state)?;
            let mut error: f64 = 0.0;
            for (old, new) in self.shift.iter_mut().zip(next) {
                for c in 0..2 {
                    let diff = new[c] - old[c];
                    error = error.max(diff.abs());
                    old[c] += 0.5 * diff;
                }
            }
            if error < self.material.vt * self.controls.tolerance {
                return Ok(rounds);
            }
        }
        bail!("the normal subbands did not settle with the electrostatic potential")
    }

    // In cold dark silicon a minority population can be thousands of log
    // units below the illuminated solution. Seed the first nonlinear iterate
    // in log density. The residual and the accepted state have no floor.
    fn seed_generated_carriers(&mut self, residence:f64) {
        if !self.log_light.is_finite() {return;}
        let m=&self.material;
        // Diffusion carries minority charge into initially dark neighboring
        // cells too. Give those unknowns a representable starting tangent.
        let peak=self.log_pairs.iter().zip(&self.geometry.area).filter(|(_,area)|**area>0.)
            .map(|(pairs,area)|pairs-area.ln()).fold(f64::NEG_INFINITY,f64::max);
        for (i,&pairs) in self.log_pairs.iter().enumerate() {
            if self.phi_index[i]==NONE {continue;}
            let rate=(pairs-self.geometry.area[i].ln()).max(peak-32.);
            let log_density=rate+self.log_light+residence.ln();
            for c in 0..2 {
                let sign=if c==0 {1.} else {-1.};
                let edge=if c==0 {0.} else {m.gap};
                let eta=(sign*(self.state.psi[i]-self.state.phi[c][i])-edge-self.shift[i][c])/m.vt;
                let target=log_density-m.ln_states[c];
                if m.mobile[c].eval(eta).0<target-8. {
                    self.state.phi[c][i]=self.state.psi[i]-sign*(m.mobile[c].inverse(target,eta)*m.vt+edge+self.shift[i][c]);
                }
            }
        }
    }

    fn settle_transport(&mut self) -> Result<usize> {
        self.solve_poisson()?;
        if std::mem::take(&mut self.seed_light) {self.seed_generated_carriers(1e-12);}
        if !(self.solved[0] || self.solved[1]) {
            return Ok(1);
        }
        for round in 1..=self.controls.max_iterations {
            if self.newton()? {
                return Ok(round);
            }
            let mut moved = 0.0f64;
            for c in 0..2 {
                if self.solved[c] {
                    moved = moved.max(self.solve_continuity(c)?);
                }
            }
            moved = moved.max(self.solve_poisson()? / self.material.vt);
            if moved < self.controls.tolerance {
                return Ok(round);
            }
        }
        bail!("the potential and the carriers did not settle in {} rounds", self.controls.max_iterations)
    }

    // Two settled points on the same bias sweep give a secant predictor.
    // Keep the previous guess at a turn or a long jump. Limit Fermi
    // voltages to the contact range to preserve the passive boundaries.
    fn predict(&mut self, target: &[f64]) -> bool {
        if !self.log_pairs.is_empty() {return false;} // illuminated Fermi levels can exceed the contact voltages
        let Some((older, state)) = &self.previous else { return false };
        let mut ratio = None;
        for ((v, u), to) in self.bias.iter().zip(older).zip(target) {
            let (past, next) = (v-u, to-v);
            if past.abs() < 1e-14 {
                if next.abs() > 1e-14 { return false; }
            } else {
                let r = next / past;
                if r <= 0.0 || r > 1.5 || ratio.is_some_and(|prior: f64| (r-prior).abs() > 1e-8) { return false; }
                ratio = Some(r);
            }
        }
        let Some(r) = ratio else { return false };
        let ohmic = self.device.contacts.iter().zip(target).filter(|(c, _)| c.barrier.is_none()).map(|(_, &v)| v);
        let lo = ohmic.clone().fold(f64::INFINITY, f64::min);
        let hi = ohmic.fold(f64::NEG_INFINITY, f64::max);
        for i in 0..self.device.nodes() {
            self.state.psi[i] += r * (self.state.psi[i] - state.psi[i]);
            for c in 0..2 {
                let at = self.state.phi[c][i];
                if lo <= hi { self.state.phi[c][i] = (at + r * (at-state.phi[c][i])).clamp(lo, hi); }
            }
        }
        true
    }

    fn linear_profile(&self) -> LinearProfile {
        let mut p=LinearProfile::default();
        for m in [&self.poisson,&self.coupled].into_iter().chain(self.continuity.iter()) {
            p.assembly_seconds+=m.profile.assembly_seconds;
            p.first_assembly_seconds+=m.profile.first_assembly_seconds;
            p.symbolic_seconds+=m.profile.symbolic_seconds;
            p.factor_seconds+=m.profile.factor_seconds;
            p.solve_seconds+=m.profile.solve_seconds;
            p.linear_solves+=m.profile.linear_solves;
            p.krylov_iterations+=m.profile.krylov_iterations;
            p.stalled_solves+=m.profile.stalled_solves;
            p.newton_iterations+=m.profile.newton_iterations;
            p.device_submissions+=m.profile.device_submissions;
            p.device_host_waits+=m.profile.device_host_waits;
            #[cfg(feature="gpu")]
            if let Some(matrix)=&m.gpu {
                let count=matrix.fenced_submissions();
                p.device_submissions+=count;
                p.device_host_waits+=count;
            }
        }
        p
    }

    #[cfg(feature="gpu")]
    pub(crate) fn planned_device_bytes(&mut self) -> Result<u64> {
        let adapter=self.poisson.adapter.clone().ok_or_else(||anyhow::anyhow!("memory planning needs a volume adapter"))?;
        self.poisson_equation(&self.state.psi.clone(),true);
        self.coupled_equations(true,None);
        let mut persistent=0;
        let mut readback=0;
        for m in [&self.poisson,&self.coupled] {
            let (buffers,staging)=VolumeMatrix::planned_grid_bytes(&adapter,&m.pattern,m.groups.as_deref(),m.grid_coordinates.as_deref())?;
            persistent+=buffers;
            readback=readback.max(staging);
        }
        Ok(persistent+readback)
    }

    pub(crate) fn device_buffers(&self) -> std::collections::BTreeMap<String,u64> {
        #[allow(unused_mut)]
        let mut sizes=std::collections::BTreeMap::new();
        #[cfg(feature="gpu")]
        for (name,m) in [("poisson",&self.poisson),("coupled",&self.coupled),("electron",&self.continuity[0]),("hole",&self.continuity[1])] {
            if let Some(gpu)=&m.gpu {for (k,v) in gpu.memory() {sizes.insert(format!("{name}.{k}"),v);}}
        }
        #[cfg(feature="gpu")]
        if let Some((_,_,m))=&self.capacitance_stamps {
            if let Some(gpu)=&m.gpu {for (k,v) in gpu.memory() {sizes.insert(format!("capacitance.{k}"),v);}}
        }
        sizes
    }

    /// Prolong a settled planar solution onto the next nested tensor mesh.
    /// Contact values are imposed exactly again on the fine geometry.
    pub(crate) fn start_from_section(&mut self,coarse:&Simulation) {
        let interval=|x:&[f64],u:f64| {
            let i=x.partition_point(|&v|v<=u).saturating_sub(1).min(x.len()-2);
            (i,((u-x[i])/(x[i+1]-x[i])).clamp(0.,1.))
        };
        // With a linear electrostatic potential and frozen diffusion
        // enhancement, the SG flux is constant along the subdivided edge.
        // Interpolate its exponential integrating factor in log space.
        let fermi=|c:usize,pa:f64,pb:f64,fa:f64,fb:f64,t:f64| {
            if t==0. || fa==fb {return fa;}
            if t==1. {return fb;}
            let sign=if c==0 {1.} else {-1.};
            let m=&coarse.material;
            let offset=if c==0 {0.} else {m.gap/m.vt};
            let a=sign*(pa-fa)/m.vt-offset;
            let b=sign*(pb-fb)/m.vt-offset;
            let st=&m.mobile[c];
            let g=if (b-a).abs()>1e-3 {(b-a)/(st.eval(b).0-st.eval(a).0)} else {1./st.eval(0.5*(a+b)).1};
            let thermal=g*m.vt;
            let x=sign*(pb-pa)/thermal;
            // ln(abs(1-exp(-u))), including large negative arguments.
            let log_diff=|u:f64| if u<0. {-u+(-u.exp_m1()).ln()} else {(-(-u).exp_m1()).ln()};
            let (ln_a,ln_b)=if x.abs()<1e-8 {((-t).ln_1p(),t.ln())} else {
                let denom=log_diff(x);
                (-t*x+log_diff((1.-t)*x)-denom,log_diff(t*x)-denom)
            };
            let y=ln_b-sign*(fb-fa)/thermal;
            let top=ln_a.max(y);
            let f=fa-sign*thermal*(top+((ln_a-top).exp()+(y-top).exp()).ln());
            f.clamp(fa.min(fb),fa.max(fb))
        };
        let nx=coarse.device.nx();
        for (iy,&y) in self.device.y.iter().enumerate() {
            let (j,fy)=interval(&coarse.device.y,y);
            for (ix,&x) in self.device.x.iter().enumerate() {
                let (i,fx)=interval(&coarse.device.x,x);
                let k=self.device.node(ix,iy);
                let sample=|v:&[f64]| {
                    let a=j*nx+i;
                    let top=v[a]+fx*(v[a+1]-v[a]);
                    let bottom=v[a+nx]+fx*(v[a+nx+1]-v[a+nx]);
                    top+fy*(bottom-top)
                };
                self.state.psi[k]=sample(&coarse.state.psi);
                let a=j*nx+i;
                let p=&coarse.state.psi;
                let top=p[a]+fx*(p[a+1]-p[a]);
                let bottom=p[a+nx]+fx*(p[a+nx+1]-p[a+nx]);
                for c in 0..2 {
                    let f=&coarse.state.phi[c];
                    let upper=fermi(c,p[a],p[a+1],f[a],f[a+1],fx);
                    let lower=fermi(c,p[a+nx],p[a+nx+1],f[a+nx],f[a+nx+1],fx);
                    self.state.phi[c][k]=fermi(c,top,bottom,upper,lower,fy);
                }
            }
        }
        self.bias.clone_from(&coarse.bias);
        self.hold_contacts();
        self.interpolated=true;
        self.previous=None;
    }

    pub(crate) fn take_linear_profile(&mut self) -> LinearProfile {
        let p=self.linear_profile();
        for m in [&mut self.poisson,&mut self.coupled].into_iter().chain(self.continuity.iter_mut()) {
            m.profile=LinearProfile::default();
            #[cfg(feature="gpu")]
            if let Some(matrix)=&m.gpu {matrix.take_fenced_submissions();}
        }
        p
    }

    // Return to the last accepted bias on the CPU. Discard the GPU stamp
    // plans as a failed allocation may have interrupted their first use.
    #[cfg(feature="gpu")]
    fn continue_on_cpu(&mut self,reason:String) {
        self.device_reason=Some(reason);
        self.selected_device="cpu".into();
        self.controls.device="cpu".into();
        self.capacitance_stamps=None;
        for m in [&mut self.poisson,&mut self.coupled].into_iter().chain(self.continuity.iter_mut()) {m.reset_to_cpu();}
    }

    fn fallback(&mut self,error:&anyhow::Error) -> bool {
        #[cfg(feature="gpu")]
        if self.poisson.budget.is_some() {
            self.continue_on_cpu(format!("{}: {error:#}",self.selected_device));
            return true;
        }
        if !self.takes_direct(&self.coupled,error).unwrap_or(false) {return false;}
        self.continue_directly(format!("{error:#}"));
        true
    }

    // Return to the last accepted bias with sparse LU in place of GMRES.
    fn continue_directly(&mut self,reason:String) {
        self.solver_reason=Some(reason);
        self.controls.linear_solver=LinearSolver::Lu;
        self.capacitance_stamps=None;
        for m in [&mut self.poisson,&mut self.coupled].into_iter().chain(self.continuity.iter_mut()) {m.solve_directly();}
    }

    // Sparse LU takes over from GMRES on the CPU where the choice was left
    // to the simulator, up to a memory that does not depend on the machine.
    fn takes_direct(&self,matrix:&Stamps,error:&anyhow::Error) -> Result<bool> {
        let stalled=error.chain().any(|e|e.is::<krylov::Stalled>());
        Ok(stalled && self.controls.linear_solver==LinearSolver::Auto && self.direct_bytes(matrix)?<=krylov::direct_limit())
    }

    // The potential alone couples as many neighbors as every carrier does.
    fn direct_bytes(&self,matrix:&Stamps) -> Result<f64> {
        if !matrix.recording() {return matrix.direct_bytes();}
        let fields=1.+self.solved.iter().filter(|&&s|s).count() as f64;
        Ok(fields*fields*self.poisson.direct_bytes()?)
    }

    // A Newton step without a solution is left to Gummel's iteration,
    // unless sparse LU can take it or it has happened too often.
    fn gives_up(&self,matrix:&Stamps,error:&anyhow::Error) -> Result<bool> {
        Ok(self.takes_direct(matrix,error)? || self.stalled_out())
    }

    fn stalled_out(&self) -> bool { self.linear_profile().stalled_solves>=self.stall_limit }

    fn explain_stall(&self,error:anyhow::Error) -> anyhow::Error {
        if !error.chain().any(|e|e.is::<krylov::Stalled>()) {return error;}
        error.context(if self.controls.linear_solver==LinearSolver::Gmres {
            "this device needs controls.linear_solver \"lu\" or \"auto\"".to_string()
        } else {
            format!("this device needs a coarser grid or controls.linear_solver \"lu\", which takes about {:.0} GB (it is not chosen above {:.0} GB)",
                self.direct_bytes(&self.coupled).unwrap_or(f64::NAN)/1e9,krylov::direct_limit()/1e9)
        })
    }

    fn check_selected_device(&self) -> Result<()> {
        anyhow::ensure!(self.controls.device==self.selected_device,
            "the simulation was constructed on {}, construct a new simulation to use {}",self.selected_device,self.controls.device);
        Ok(())
    }

    /// The solution with the contacts at these voltages (one per contact,
    /// in the order of the device), reached from the present solution in
    /// steps no larger than the controls allow, halved where a step fails.
    pub fn solve(&mut self, to: &[f64]) -> Result<Effort> {
        if !self.empty_dot.is_empty() {return self.dot_bias(to);}
        self.check_selected_device()?;
        if to.len() != self.bias.len() {
            bail!("{} voltages for {} contacts", to.len(), self.bias.len());
        }
        // Rust callers can change controls between operating points.
        if !self.device.z.is_empty() { self.controls.check_volume(self.material.physics.quantum)?; }
        if let Some(settings) = self.controls.thermal.clone() {
            return self.solve_thermal(to,&settings);
        }
        self.solve_bias(to)
    }

    fn solve_bias(&mut self, to: &[f64]) -> Result<Effort> {
        let from = self.bias.clone();
        let span = from.iter().zip(to).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let pieces = ((span / self.controls.max_step).ceil() as usize).max(1);
        let mut effort = Effort::default();
        let before = self.factorisations;
        self.stall_limit = self.linear_profile().stalled_solves+STALLS;
        let mut at = 0.0;
        let mut piece = 1.0 / pieces as f64;
        while at < 1.0 {
            let next = (at + piece).min(1.0);
            let target: Vec<f64> = from.iter().zip(to).map(|(a, b)| a + (b - a) * next).collect();
            let timing=(self.controls.profile || self.trace_steps).then(|| (std::time::Instant::now(),self.linear_profile()));
            if self.trace_steps {eprintln!("attempt {:?} -> {:?}",self.bias,target);}
            let saved = (self.state.clone(), self.bias.clone());
            let old_shift = self.material.physics.quantum.then(|| self.shift.clone());
            let transferred=std::mem::take(&mut self.interpolated) && target==self.bias;
            let predicted = transferred || self.predict(&target);
            if predicted {
                self.bias.clone_from(&target);
                self.hold_contacts();
            } else { self.move_contacts(&target); }
            // The secant predicts the coupled solution. A separate Poisson
            // solve would discard its change along the transport tangent.
            let correction=if transferred && self.quantum_lines.is_empty() {self.correct_section()}
                else {Ok(false)};
            let prediction=correction.and_then(|done| {
                if !done && predicted && self.quantum_lines.is_empty() && self.solved.iter().any(|&s|s) {self.newton()}
                else {Ok(done)}
            });
            let solved=match prediction {
                Ok(true)=>Ok(1),
                Ok(false)=>self.settle(),
                Err(e)=>{
                    (self.state,self.bias)=saved;
                    if self.fallback(&e) {self.refresh_mobility();continue;}
                    return Err(self.explain_stall(e));
                }
            };
            if let Some((start,old))=timing {
                let mut linear=self.linear_profile();
                linear.assembly_seconds-=old.assembly_seconds;
                linear.first_assembly_seconds-=old.first_assembly_seconds;
                linear.symbolic_seconds-=old.symbolic_seconds;
                linear.factor_seconds-=old.factor_seconds;
                linear.solve_seconds-=old.solve_seconds;
                linear.linear_solves-=old.linear_solves;
                linear.krylov_iterations-=old.krylov_iterations;
                linear.stalled_solves-=old.stalled_solves;
                linear.newton_iterations-=old.newton_iterations;
                linear.device_submissions-=old.device_submissions;
                linear.device_host_waits-=old.device_host_waits;
                let step=StepProfile {bias:target.clone(),requested:next==1.,accepted:solved.is_ok(),
                    seconds:start.elapsed().as_secs_f64(),linear};
                if self.trace_steps {eprintln!("device step {}",serde_json::to_string(&step)?);}
                if self.controls.profile {self.step_profiles.push(step);}
            }
            match solved {
                Ok(rounds) => {
                    if target.iter().zip(&saved.1).any(|(a,b)| (a-b).abs() > 1e-14) {
                        self.previous = Some((saved.1, saved.0));
                    }
                    effort.rounds += rounds;
                    effort.steps += 1;
                    at = next;
                }
                Err(e) => {
                    effort.retries += 1;
                    (self.state, self.bias) = saved;
                    if let Some(old) = old_shift { self.shift = old; }
                    if self.fallback(&e) { self.refresh_mobility(); continue; }
                    if self.stalled_out() { self.refresh_mobility(); return Err(self.explain_stall(e)); }
                    piece *= 0.5;
                    if piece * span < 1e-6 {
                        self.refresh_mobility();
                        return Err(e.context(format!("no solution beyond {:?} V on the way to {to:?} V", self.bias)));
                    }
                }
            }
        }
        self.refresh_mobility();
        effort.factorisations = self.factorisations - before;
        Ok(effort)
    }

    /// The current into the device at every contact (amperes, and its
    /// logarithm).
    ///
    /// What enters at a contact crosses any surface around it, less what
    /// recombines inside. The surface taken for each carrier is where its
    /// quasi-Fermi potential leaves the value of the contact: inside, in
    /// the conducting region the contact sits on, a small current drops
    /// less than the last digit of the potential; at that surface it is a
    /// logarithm and a factor of order one, whatever its size.
    pub fn terminals(&self) -> Vec<Terminal> {
        self.terminal_currents(false)
    }

    pub(crate) fn terminal_currents(&self, split:bool) -> Vec<Terminal> {
        let nn = self.device.nodes();
        let both = self.recombines();
        let edges: Vec<&Edge> = self.geometry.edges.iter().filter(|e| e.c_semi > 0.0).collect();
        let mut next = vec![vec![]; nn];
        for e in &edges {
            next[e.a].push(e.b);
            next[e.b].push(e.a);
        }
        let unit = Q * self.device.width;
        let mut out = vec![];
        for (k, contact) in self.device.contacts.iter().enumerate() {
            let mut terms: Vec<(f64, f64)> = vec![];
            let mut components=split.then(||[Vec::new(),Vec::new()]);
            if contact.barrier.is_none() {
                let mut inside = [vec![false; nn], vec![false; nn]];
                for c in 0..2 {
                    if !self.solved[c] {
                        continue;
                    }
                    let mut queue = contact.nodes.clone();
                    for n in &queue {
                        inside[c][*n] = true;
                    }
                    while let Some(i) = queue.pop() {
                        for j in &next[i] {
                            if !inside[c][*j] && self.contact_of[*j] == NONE && (self.state.phi[c][*j] - self.bias[k]).abs() <= 1e-3 * self.material.vt {
                                inside[c][*j] = true;
                                queue.push(*j);
                            }
                        }
                    }
                    // electrons that leave a contact carry current out of the device, holes into it
                    let charge = if c == 0 { -1.0 } else { 1.0 };
                    for e in &edges {
                        if inside[c][e.a] != inside[c][e.b] {
                            let (ln, m) = self.flux(c, e);
                            let term=(ln.v, if inside[c][e.a] { charge * m.v } else { -charge * m.v });
                            terms.push(term);
                            if let Some(parts)=&mut components {parts[c].push(term);}
                        }
                    }
                }
                // A pair created inside both surfaces cancels in the total
                // charge current but contributes once to each carrier flux.
                let mut pair_term=|i:usize,ln:f64,net:f64| {
                    if inside[0][i]!=inside[1][i] {terms.push((ln,if inside[0][i] {net} else {-net}));}
                    if let Some(parts)=&mut components {
                        if inside[0][i] {parts[0].push((ln,net));}
                        if inside[1][i] {parts[1].push((ln,-net));}
                    }
                };
                for (i,&pairs) in self.log_pairs.iter().enumerate() {
                    if pairs.is_finite() && self.log_light.is_finite() && self.phi_index[i]!=NONE {
                        pair_term(i,pairs+self.log_light,1.);
                    }
                }
                if both {
                    for i in 0..nn {
                        let needed=if split {inside[0][i] || inside[1][i]} else {inside[0][i]!=inside[1][i]};
                        if self.phi_index[i]!=NONE && needed {
                            let (ln,m)=self.recombination(i);
                            pair_term(i,ln.v,-m.v);
                        }
                    }
                }
            }
            let sum_current = |contributions:&[(f64,f64)]| {
                let top=contributions.iter().fold(f64::NEG_INFINITY, |m,x|m.max(x.0));
                let sum:f64=contributions.iter().map(|(ln,m)|(ln-top).exp()*m).sum();
                let ln=if sum==0. || top==f64::NEG_INFINITY {f64::NEG_INFINITY} else {unit.ln()+top+sum.abs().ln()};
                (if ln==f64::NEG_INFINITY {0.} else {sum.signum()*ln.exp()},ln,sum.signum())
            };
            let carrier_currents=components.map(|by_carrier|by_carrier.map(|contributions|sum_current(&contributions).0));
            let (current,ln_current,sign)=sum_current(&terms);
            out.push(Terminal {contact:contact.name.clone(),current,ln_current,sign,carrier_currents});
        }
        out
    }

    // Gauss flux out of each metal box less the silicon and sheet charge
    // inside it. Compensated sums retain small faces beside large ones.
    fn gauss_charges(&self, tangent: Option<Tangent>) -> Vec<f64> {
        let difference = |a: usize, b: usize| tangent.unwrap().drop(a, b);
        self.integrate_gauss(|e| if tangent.is_some() { difference(self.columns[e.a][0], self.columns[e.b][0]) }
            else { self.state.psi[e.a]-self.state.psi[e.b] }, |i| {
            let charge=self.box_charge(i,self.state.psi[i]);
            if tangent.is_some() { (1..3).map(|j| charge.d[j]*difference(self.columns[i][j],self.columns[i][0])).sum() }
            else { charge.v }
        })
    }

    fn integrate_gauss(&self,voltage:impl Fn(&Edge)->f64,box_charge:impl Fn(usize)->f64) -> Vec<f64> {
        let mut sum = vec![0.0; self.bias.len()];
        let mut err = sum.clone();
        let mut add = |k: usize, x: f64| {
            let next = sum[k] + x;
            err[k] += if sum[k].abs() >= x.abs() { (sum[k] - next) + x } else { (x - next) + sum[k] };
            sum[k] = next;
        };
        for e in &self.geometry.edges {
            let (a,b)=(self.contact_of[e.a],self.contact_of[e.b]);
            if a==b {continue;}
            let flux=e.c_eps*voltage(e);
            if a!=NONE {add(a,flux);}
            if b!=NONE {add(b,-flux);}
        }
        for (k,contact) in self.device.contacts.iter().enumerate() {
            for &i in &contact.nodes {
                if self.geometry.semi[i] {add(k,-Q*box_charge(i));}
            }
        }
        sum.iter().zip(err).map(|(s, e)| (s + e) * self.device.width).collect()
    }

    /// The charge on the metal of each contact by Gauss's law, in C (C/cm²
    /// for a stack), in contact order. For a gate on an insulator that is
    /// its terminal charge. The metal of an ohmic contact lies in neutral
    /// silicon and holds next to none, whatever the contact has supplied to
    /// the device as carriers. With one ohmic contact that charge is minus
    /// the sum of all the others. Between several ohmic contacts only its
    /// changes are defined: [`Simulation::capacitance`], or the charge
    /// transferred in a transient.
    pub fn contact_charges(&self) -> Vec<f64> { self.gauss_charges(None) }

    // Chain the local derivatives of the charge and flux residuals to the
    // normal Schrödinger problem. Five colors separate a node and its four
    // neighbors, so each residual difference identifies one shift column.
    fn stamp_subbands(&mut self, ac: &mut SmallSignal, tops: &[Vec<f64>; 2], gradients: &[crate::quantum::Gradient]) {
        if gradients.is_empty() { return; }
        let nx = self.device.nx();
        let h = (0.002 * self.material.vt).min(2e-6);
        let saved = self.shift.clone();
        for c in 0..2 {
            for color in 0..5 {
                let group: Vec<_> = gradients.iter().filter(|g| g.carrier == c && ((g.node % nx) + 2 * (g.node / nx)) % 5 == color).collect();
                if group.is_empty() { continue; }
                for g in &group { self.shift[g.node][c] = saved[g.node][c] + h; }
                let plus = self.coupled_equations(false, Some(tops)).0;
                for g in &group { self.shift[g.node][c] = saved[g.node][c] - h; }
                let minus = self.coupled_equations(false, Some(tops)).0;
                for g in group {
                    let i = g.node;
                    self.shift[i][c] = saved[i][c];
                    let mut stamp = |row: usize| {
                        if row >= plus.len() { return; }
                        let d = (plus[row] - minus[row]) / (2.0 * h);
                        if d != 0.0 { for &(col, v) in &g.columns { ac.add(row, col, d * v); } }
                    };
                    for row in self.columns[i] { stamp(row); }
                    if self.solved[c] {
                        if i % nx > 0 { stamp(self.columns[i-1][c+1]); }
                        if i % nx + 1 < nx { stamp(self.columns[i+1][c+1]); }
                        if i >= nx { stamp(self.columns[i-nx][c+1]); }
                        if i + nx < self.columns.len() { stamp(self.columns[i+nx][c+1]); }
                    }
                }
            }
        }
    }

    fn small_signal(&self) -> SmallSignal {
        let n = self.coupled.pattern.n;
        let count = self.bias.len();
        let mut lift = vec![0; n];
        for (k, region) in self.region.iter().enumerate() {
            for &i in region {
                for &col in &self.columns[i] { if col < n { lift[col] = k; } }
            }
        }
        lift.extend(0..count);
        let matrix=Stamps::new(n,!self.device.z.is_empty());
        #[cfg(feature="gpu")]
        let matrix={let mut m=matrix;m.adapter=self.coupled.adapter.clone();m.budget=self.coupled.budget.clone();m.rhs_capacity=count;m.grid_coordinates=self.coupled.grid_coordinates.clone();m};
        SmallSignal { lift, matrix, rhs: vec![vec![0.0; n]; count] }
    }

    /// Quasi-static dQ_i/dV_j, including the signs of the mutual entries:
    /// the limit of Im(Y)/ω at low frequency, at any bias. The charge of a
    /// contact is what it has given to the device, on its metal and as
    /// carriers through an ohmic contact. Every column adds to zero, and at
    /// equilibrium the matrix is symmetric.
    pub fn capacitance(&mut self) -> Result<Vec<Vec<f64>>> {
        self.check_selected_device()?;
        anyhow::ensure!(self.heat.is_none(),"capacitance requires an isothermal operating point");
        match self.contact_capacitance() {
            Err(e) if self.fallback(&e)=>self.contact_capacitance(),
            result=>result.map_err(|e|self.explain_stall(e)),
        }
    }

    fn contact_capacitance(&mut self) -> Result<Vec<Vec<f64>>> {
        let mut ac = self.small_signal();
        let mobility=self.material.physics.mobility_model!=MobilityModel::Constant;
        let recombination=self.recombines();
        if let Some((m,r,matrix))=self.capacitance_stamps.take() {
            if (m,r)==(mobility,recombination) {ac.matrix=matrix;}
        }
        ac.matrix.begin();
        ac.matrix.profile=LinearProfile::default();
        let n = ac.matrix.pattern.n;
        let count = self.bias.len();
        let (_, tops) = self.assemble(true, None, Some(&mut ac));
        let gradients = if self.quantum_lines.is_empty() { vec![] } else {
            crate::quantum::gradients(&self.quantum_lines, &self.material, &self.state, &self.columns)?
        };
        self.stamp_subbands(&mut ac, &tops, &gradients);
        let mut matrix = vec![vec![0.0; count]; count];
        if n>0 {
            ac.matrix.groups=self.coupled.groups.clone();
            ac.matrix.factor()?;
            let original=ac.matrix.groups.is_none().then(||ac.rhs.clone());
            #[cfg(feature="gpu")]
            let on_gpu=ac.matrix.gpu.is_some();
            #[cfg(not(feature="gpu"))]
            let on_gpu=false;
            if on_gpu {
                #[cfg(feature="gpu")]
                {
                    let start=std::time::Instant::now();
                    let gpu=ac.matrix.gpu.as_ref().unwrap();
                    ac.matrix.profile.krylov_iterations+=gpu.solve_many(&mut ac.rhs)?;
                    ac.matrix.profile.linear_solves+=count;
                    if let Some(mut residuals)=original {
                        // Screened terminal responses can be smaller than the
                        // normwise roundoff in the first triangular solve.
                        for (residual,rhs) in residuals.iter_mut().zip(&ac.rhs) {
                            let mut error=vec![0.;n];
                            for (&(r,c),&a) in ac.matrix.pattern.entries.iter().zip(&ac.matrix.values) {
                                let r=r as usize;let x=rhs[c as usize];let product= -a*x;
                                let sum=residual[r]+product;
                                error[r]+=(-a).mul_add(x,-product)+if residual[r].abs()>=product.abs() {
                                    (residual[r]-sum)+product
                                } else {(product-sum)+residual[r]};
                                residual[r]=sum;
                            }
                            for (r,e) in residual.iter_mut().zip(error) {*r+=e;}
                        }
                        gpu.solve_many(&mut residuals)?;
                        for (rhs,dx) in ac.rhs.iter_mut().zip(residuals) {
                            for (x,d) in rhs.iter_mut().zip(dx) {*x+=d;}
                        }
                        ac.matrix.profile.linear_solves+=count;
                    }
                    ac.matrix.profile.solve_seconds+=start.elapsed().as_secs_f64();
                }
            } else {
                for rhs in &mut ac.rhs {ac.matrix.backsolve(rhs)?;}
                if let (Some(original),Some(lu))=(original,&ac.matrix.lu) {
                    let start=std::time::Instant::now();
                    for (orig,rhs) in original.iter().zip(&mut ac.rhs) {lu.refine_solution(orig,rhs);}
                    ac.matrix.profile.linear_solves+=count;
                    ac.matrix.profile.solve_seconds+=start.elapsed().as_secs_f64();
                }
            }
            anyhow::ensure!(ac.rhs.iter().flatten().all(|v|v.is_finite()),"nonfinite refined capacitance response");
            self.coupled.profile.add(&ac.matrix.profile);
            #[cfg(feature="gpu")]
            if let Some(matrix)=&ac.matrix.gpu {
                let count=matrix.take_fenced_submissions();
                self.coupled.profile.device_submissions+=count;
                self.coupled.profile.device_host_waits+=count;
            }
        }
        // Gauss's law at an ohmic contact misses what it supplies as carriers.
        let shares = self.supply_shares(&gradients)?;
        for (j, rhs) in ac.rhs.iter().enumerate() {
            let tangent = Tangent { x: rhs, lift: &ac.lift, drive: j };
            let supplied = self.supplied_charges(&shares, &gradients, tangent);
            for (i, (metal, carriers)) in self.gauss_charges(Some(tangent)).into_iter().zip(supplied).enumerate() { matrix[i][j] = metal + carriers; }
        }
        // Classical volume stamps have the same order at every bias. Keep
        // their symbolic factors and device allocations across a C–V sweep.
        if !self.device.z.is_empty() {self.capacitance_stamps=Some((mobility,recombination,ac.matrix));}
        Ok(matrix)
    }

    /// Mobile-charge weighted lateral low-field mobility and transverse
    /// field magnitude on the central silicon column. The weights are box
    /// areas per unit lateral width. Scaling by the peak log density keeps
    /// this defined even below threshold at 0.1 K.
    pub fn effective_mobility(&self) -> ([f64; 2], [f64; 2]) {
        let nx = self.device.nx();
        let mid = (self.device.x[0] + self.device.x[nx - 1]) * 0.5;
        let ix = (0..nx).min_by(|a, b| (self.device.x[*a] - mid).abs().total_cmp(&(self.device.x[*b] - mid).abs())).unwrap();
        let nodes: Vec<_> = (ix..self.device.nodes()).step_by(nx).filter(|i| self.geometry.semi[*i]).collect();
        let mut mu = [f64::NAN; 2];
        let mut field = [f64::NAN; 2];
        for c in 0..2 {
            let logs: Vec<f64> = nodes.iter().map(|&i| {
                let m = self.local.get(i).unwrap_or(&self.material);
                let eta = if c == 0 { self.state.psi[i] - self.state.phi[c][i] } else { self.state.phi[c][i] - self.state.psi[i] - m.gap };
                m.mobile[c].eval((eta - self.shift[i][c]) / m.vt).0 + m.ln_states[c] + self.geometry.area[i].ln()
            }).collect();
            let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut mass, mut weighted, mut normal_field) = (0.0, 0.0, 0.0);
            for (&i, log) in nodes.iter().zip(logs) {
                let w = (log - top).exp();
                mass += w;
                weighted += w / self.lateral_rate[i][c];
                normal_field += w * self.geometry.normal[i].map_or(0.0, |(_, a, b, inv)| ((self.state.psi[a] - self.state.psi[b]) * inv).abs());
            }
            if mass > 0.0 { mu[c] = weighted / mass; field[c] = normal_field / mass; }
        }
        (mu, field)
    }

    /// The natural logarithms of the electron and hole densities (cm^-3) at
    /// every silicon point (NaN elsewhere).
    pub fn ln_densities(&self) -> [Vec<f64>; 2] {
        let mut out = [vec![f64::NAN; self.device.nodes()], vec![f64::NAN; self.device.nodes()]];
        for i in 0..self.device.nodes() {
            let m = self.local.get(i).unwrap_or(&self.material);
            if self.geometry.semi[i] {
                out[0][i] = m.all[0].eval((self.state.psi[i] - self.state.phi[0][i] - self.shift[i][0]) / m.vt).0 + m.ln_states[0];
                out[1][i] = m.all[1].eval((self.state.phi[1][i] - self.state.psi[i] - m.gap - self.shift[i][1]) / m.vt).0 + m.ln_states[1];
            }
        }
        out
    }

    /// The net charge of the silicon per cm of depth (C/cm): what Gauss's
    /// law says the contacts hold together, with the opposite sign.
    pub fn total_charge(&self) -> f64 {
        (0..self.device.nodes()).filter(|i| self.geometry.semi[*i]).map(|i| Q * self.box_charge(i, self.state.psi[i]).v).sum()
    }

    /// The charge density (C/cm^3) a silicon point would have at the
    /// potential `psi` with its present quasi-Fermi potentials.
    pub fn charge_density(&self, i: usize, psi: f64) -> f64 {
        Q * self.charge(i, psi).v
    }

    /// The potential of a neutral silicon point at zero quasi-Fermi
    /// potentials.
    pub fn neutral(&self, i: usize) -> f64 {
        self.neutral[i]
    }
}


#[cfg(all(test,feature="gpu"))]
mod selection_tests {
    use super::*;
    use crate::device::Wire;

    #[test]
    fn a_transient_that_fits_the_live_card_budget_keeps_its_adapter() {
        let Ok(name)=std::env::var("ELECTRONSIM_TEST_DEVICE") else {return};
        let wire=Wire {spacing:3e-7,..Default::default()}.build().unwrap();
        let mut sim=Simulation::new(wire,Material::silicon(300.,&Default::default()).unwrap(),
            Controls {device:"cpu".into(),linear_solver:LinearSolver::Gmres,..Default::default()}).unwrap();
        sim.attach_volume(&name,true,VolumeDevice::automatic_budget).unwrap();
        sim.solve(&[0.,0.001,0.]).unwrap();
        let buffers=sim.device_buffers();
        let (_,profile)=sim.profiled_transient(&[vec![0.,0.001,0.01]],
            &dynamics::TransientControls {duration:1e-14,tolerance:2e-5}).unwrap();
        assert_eq!(profile.device,name);
        assert!(profile.device_reason.is_none() && profile.linear.device_submissions>0);
        assert!(!buffers.is_empty() && sim.device_buffers()==buffers);
        assert_eq!(sim.controls.device,name);
    }

    #[test]
    fn a_transient_that_exceeds_the_live_card_budget_finishes_on_the_cpu() {
        let Ok(name)=std::env::var("ELECTRONSIM_TEST_DEVICE") else {return};
        let wire=Wire {spacing:3e-7,..Default::default()}.build().unwrap();
        let material=Material::silicon(300.,&Default::default()).unwrap();
        let cpu=||Simulation::new(wire.clone(),material.clone(),Controls {device:"cpu".into(),
            linear_solver:LinearSolver::Gmres,..Default::default()}).unwrap();
        let bytes={
            let mut plan=cpu();
            plan.attach_volume(&name,false,VolumeDevice::automatic_budget).unwrap();
            plan.planned_device_bytes().unwrap()
        };
        let mut sim=cpu();
        sim.attach_volume(&name,true,|_|VolumeBudget::new(bytes,u64::MAX)).unwrap();
        sim.solve(&[0.,0.001,0.]).unwrap();
        assert_eq!(sim.controls.device,name);
        assert!(!sim.device_buffers().is_empty());

        // Start both traces from the very same card DC solution. Only
        // the additional live transient allocation crosses this budget.
        let mut baseline=cpu();
        baseline.state=sim.state.clone();
        baseline.bias=sim.bias.clone();
        let levels=[vec![0.,0.001,0.01]];
        let pulse=dynamics::TransientControls {duration:1e-14,tolerance:2e-5};
        let expected=baseline.transient(&levels,&pulse).unwrap();
        let (trace,profile)=sim.profiled_transient(&levels,&pulse).unwrap();
        assert_eq!(sim.controls.device,"cpu");
        assert!(sim.device_buffers().is_empty());
        assert_eq!(profile.device,"cpu");
        assert!(profile.device_reason.unwrap().contains("memory budget"));
        assert!(profile.linear.krylov_iterations>0);
        assert_eq!(trace.len(),expected.len());
        for (a,b) in trace.iter().zip(expected) {
            assert_eq!(a.time,b.time);
            assert_eq!(a.transferred,b.transferred);
        }
        sim.solve(&levels[0]).unwrap();
    }

    #[test]
    fn automatic_resource_failures_resume_the_wire_on_the_cpu() {
        let Ok(name)=std::env::var("ELECTRONSIM_TEST_DEVICE") else {return};
        let wire=Wire::default().build().unwrap();
        let material=Material::silicon(300.,&Default::default()).unwrap();
        let cpu=||Simulation::new(wire.clone(),material.clone(),Controls {device:"cpu".into(),
            linear_solver:LinearSolver::Gmres,..Default::default()}).unwrap();
        let mut reference=cpu();
        let bias=[0.,0.001,0.];
        reference.solve(&bias).unwrap();
        let current=reference.terminals()[1].current;
        for (adapter,total,binding,allocation,reason) in [
            ("vulkan:999999",u64::MAX,u64::MAX,false,"opening"),
            (name.as_str(),u64::MAX,1024,false,"binding limit"),
            (name.as_str(),1024,u64::MAX,false,"memory budget"),
            (name.as_str(),u64::MAX,u64::MAX,true,"out of memory"),
        ] {
            let mut sim=cpu();
            sim.attach_volume(adapter,true,|_|VolumeBudget::new(total,binding)).unwrap();
            // Poisson succeeds first. The subsequent coupled allocation fails.
            sim.coupled.allocation_failure=allocation;
            sim.solve(&bias).unwrap();
            assert_eq!(sim.controls.device,"cpu");
            assert!(sim.device_reason.as_ref().unwrap().contains(reason));
            assert!(sim.device_buffers().is_empty());
            assert!((sim.terminals()[1].current/current-1.).abs()<1e-9);
            sim.solve(&[0.,0.002,0.]).unwrap();
        }
        // The DC plan fits exactly. Adding the capacitance Jacobian
        // crosses the aggregate limit only after DC has succeeded.
        let bytes={
            let mut plan=cpu();
            plan.attach_volume(&name,false,VolumeDevice::automatic_budget).unwrap();
            plan.planned_device_bytes().unwrap()
        };
        let mut sim=cpu();
        sim.attach_volume(&name,true,|_|VolumeBudget::new(bytes,u64::MAX)).unwrap();
        sim.solve(&bias).unwrap();
        assert_eq!(sim.controls.device,name);
        let c=sim.capacitance().unwrap();
        assert_eq!(sim.controls.device,"cpu");
        assert!(sim.device_reason.unwrap().contains("memory budget"));
        let expected=reference.capacitance().unwrap();
        for (row,reference) in c.iter().zip(expected) {
            for (a,b) in row.iter().zip(reference) {assert!((a-b).abs()<1e-8*b.abs());}
        }
        let mut explicit=cpu();
        explicit.attach_volume(&name,false,VolumeDevice::automatic_budget).unwrap();
        explicit.coupled.allocation_failure=true;
        assert!(format!("{:#}",explicit.solve(&bias).unwrap_err()).contains("out of memory"));
        assert_eq!(explicit.controls.device,name);
    }
}
