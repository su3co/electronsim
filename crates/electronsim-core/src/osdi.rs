//! Compact models from OSDI libraries.
//!
//! OSDI (the Open Source Device Interface) is the C interface of compact
//! models compiled from Verilog-A, as the OpenVAF compiler writes them and as
//! ngspice loads them: a shared library (`.osdi`) exports a table of
//! descriptors, one per Verilog-A module, with the module's nodes,
//! parameters, the pattern of its Jacobian and the functions that evaluate
//! it. Foundry models that exist as Verilog-A (PSP, BSIM-BULK, BSIM-CMG,
//! HiSIM, HICUM, MEXTRAM, ...) reach the simulator this way.
//!
//! This module holds the interface ([`abi`], versions 0.3 and 0.4), the
//! loading of a library ([`load`]), a module's parameters ([`Module`]), and
//! one prepared device ([`Instance`]): its memory, its set-up at a
//! temperature, the nodes the model collapsed, and the evaluation and loads
//! in a numbering local to the device. The engine maps the local numbers to
//! the unknowns of the circuit.

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// The C interface, as the OSDI specification lays it out.
#[allow(missing_docs)]
pub mod abi {
    use std::ffi::{c_char, c_void};

    pub const PARA_TY_MASK: u32 = 3;
    pub const PARA_TY_REAL: u32 = 0;
    pub const PARA_TY_INT: u32 = 1;
    pub const PARA_TY_STR: u32 = 2;
    pub const PARA_KIND_MASK: u32 = 3 << 30;
    pub const PARA_KIND_MODEL: u32 = 0 << 30;
    pub const PARA_KIND_INST: u32 = 1 << 30;
    pub const PARA_KIND_OPVAR: u32 = 2 << 30;

    pub const ACCESS_FLAG_READ: u32 = 0;
    pub const ACCESS_FLAG_SET: u32 = 1;
    pub const ACCESS_FLAG_INSTANCE: u32 = 4;

    pub const JACOBIAN_ENTRY_RESIST_CONST: u32 = 1;
    pub const JACOBIAN_ENTRY_REACT_CONST: u32 = 2;
    pub const JACOBIAN_ENTRY_RESIST: u32 = 4;
    pub const JACOBIAN_ENTRY_REACT: u32 = 8;

    pub const CALC_RESIST_RESIDUAL: u32 = 1;
    pub const CALC_REACT_RESIDUAL: u32 = 2;
    pub const CALC_RESIST_JACOBIAN: u32 = 4;
    pub const CALC_REACT_JACOBIAN: u32 = 8;
    pub const CALC_NOISE: u32 = 16;
    pub const CALC_OP: u32 = 32;
    pub const CALC_RESIST_LIM_RHS: u32 = 64;
    pub const CALC_REACT_LIM_RHS: u32 = 128;
    pub const ENABLE_LIM: u32 = 256;
    pub const INIT_LIM: u32 = 512;
    pub const ANALYSIS_NOISE: u32 = 1024;
    pub const ANALYSIS_DC: u32 = 2048;
    pub const ANALYSIS_AC: u32 = 4096;
    pub const ANALYSIS_TRAN: u32 = 8192;
    pub const ANALYSIS_IC: u32 = 16384;
    pub const ANALYSIS_STATIC: u32 = 32768;
    pub const ANALYSIS_NODESET: u32 = 65536;

    pub const EVAL_RET_FLAG_LIM: u32 = 1;
    pub const EVAL_RET_FLAG_FATAL: u32 = 2;
    pub const EVAL_RET_FLAG_FINISH: u32 = 4;
    pub const EVAL_RET_FLAG_STOP: u32 = 8;

    pub const LOG_LVL_MASK: u32 = 7;
    pub const LOG_LVL_DEBUG: u32 = 0;
    pub const LOG_LVL_DISPLAY: u32 = 1;
    pub const LOG_LVL_INFO: u32 = 2;
    pub const LOG_LVL_WARN: u32 = 3;
    pub const LOG_LVL_ERR: u32 = 4;
    pub const LOG_LVL_FATAL: u32 = 5;
    pub const LOG_FMT_ERR: u32 = 16;

    pub const INIT_ERR_OUT_OF_BOUNDS: u32 = 1;

    /// "No node": the ground end of a pair, an offset that does not exist.
    pub const NONE: u32 = u32::MAX;

    #[repr(C)]
    pub struct LimFunction {
        pub name: *const c_char,
        pub num_args: u32,
        pub func_ptr: *const c_void,
    }

    #[repr(C)]
    pub struct SimParas {
        pub names: *mut *mut c_char,
        pub vals: *mut f64,
        pub names_str: *mut *mut c_char,
        pub vals_str: *mut *mut c_char,
    }

    #[repr(C)]
    pub struct SimInfo {
        pub paras: SimParas,
        pub abstime: f64,
        pub prev_solve: *mut f64,
        pub prev_state: *mut f64,
        pub next_state: *mut f64,
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct InitError {
        pub code: u32,
        /// The identifier of the parameter (the only payload there is).
        pub parameter_id: u32,
    }

    #[repr(C)]
    pub struct InitInfo {
        pub flags: u32,
        pub num_errors: u32,
        pub errors: *mut InitError,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct NodePair {
        pub node_1: u32,
        pub node_2: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct JacobianEntry {
        pub nodes: NodePair,
        pub react_ptr_off: u32,
        pub flags: u32,
    }

    #[repr(C)]
    pub struct Node {
        pub name: *const c_char,
        pub units: *const c_char,
        pub residual_units: *const c_char,
        pub resist_residual_off: u32,
        pub react_residual_off: u32,
        pub resist_limit_rhs_off: u32,
        pub react_limit_rhs_off: u32,
        pub is_flow: bool,
    }

    #[repr(C)]
    pub struct ParamOpvar {
        pub name: *const *const c_char,
        pub num_alias: u32,
        pub description: *const c_char,
        pub units: *const c_char,
        pub flags: u32,
        pub len: u32,
    }

    #[repr(C)]
    pub struct NoiseSource {
        pub name: *const c_char,
        pub nodes: NodePair,
    }

    pub type Access = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, id: u32, flags: u32) -> *mut c_void;
    pub type SetupModel = unsafe extern "C" fn(handle: *mut c_void, model: *mut c_void, sim: *mut SimParas, res: *mut InitInfo);
    pub type SetupInstance = unsafe extern "C" fn(handle: *mut c_void, inst: *mut c_void, model: *mut c_void, temperature: f64, num_terminals: u32, sim: *mut SimParas, res: *mut InitInfo);
    pub type Eval = unsafe extern "C" fn(handle: *mut c_void, inst: *mut c_void, model: *mut c_void, info: *mut SimInfo) -> u32;
    pub type LoadNoise = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, freq: f64, noise_dens: *mut f64);
    pub type LoadVec = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, dst: *mut f64);
    pub type LoadRhsDc = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, dst: *mut f64, prev_solve: *mut f64);
    pub type LoadRhsTran = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, dst: *mut f64, prev_solve: *mut f64, alpha: f64);
    pub type LoadJac = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void);
    pub type LoadJacAlpha = unsafe extern "C" fn(inst: *mut c_void, model: *mut c_void, alpha: f64);
    pub type Log = unsafe extern "C" fn(handle: *mut c_void, msg: *const c_char, lvl: u32);

    /// The descriptor of a module: the fields of version 0.3, with which
    /// version 0.4 begins too (it adds fields after them, which are not
    /// needed here).
    #[repr(C)]
    pub struct Descriptor {
        pub name: *const c_char,

        pub num_nodes: u32,
        pub num_terminals: u32,
        pub nodes: *const Node,

        pub num_jacobian_entries: u32,
        pub jacobian_entries: *const JacobianEntry,

        pub num_collapsible: u32,
        pub collapsible: *const NodePair,
        pub collapsed_offset: u32,

        pub noise_sources: *const NoiseSource,
        pub num_noise_src: u32,

        pub num_params: u32,
        pub num_instance_params: u32,
        pub num_opvars: u32,
        pub param_opvar: *const ParamOpvar,

        pub node_mapping_offset: u32,
        pub jacobian_ptr_resist_offset: u32,

        pub num_states: u32,
        pub state_idx_off: u32,

        pub bound_step_offset: u32,

        pub instance_size: u32,
        pub model_size: u32,

        pub access: Access,
        pub setup_model: SetupModel,
        pub setup_instance: SetupInstance,
        pub eval: Eval,
        pub load_noise: LoadNoise,
        pub load_residual_resist: LoadVec,
        pub load_residual_react: LoadVec,
        pub load_limit_rhs_resist: LoadVec,
        pub load_limit_rhs_react: LoadVec,
        pub load_spice_rhs_dc: LoadRhsDc,
        pub load_spice_rhs_tran: LoadRhsTran,
        pub load_jacobian_resist: LoadJac,
        pub load_jacobian_react: LoadJacAlpha,
        pub load_jacobian_tran: LoadJacAlpha,
    }
}

fn text(p: *const c_char) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

/// Messages of the models (`$strobe`, `$warning`, ...), through the `log` crate.
unsafe extern "C" fn log_message(handle: *mut c_void, msg: *const c_char, lvl: u32) {
    let who = if handle.is_null() { String::new() } else { text(handle as *const c_char) };
    let what = text(msg);
    let what = what.trim_end();
    if lvl & abi::LOG_FMT_ERR != 0 {
        log::warn!("{who}: a message of the model could not be formatted ({what})");
        return;
    }
    match lvl & abi::LOG_LVL_MASK {
        abi::LOG_LVL_DEBUG => log::debug!("{who}: {what}"),
        abi::LOG_LVL_DISPLAY | abi::LOG_LVL_INFO => log::info!("{who}: {what}"),
        abi::LOG_LVL_WARN => log::warn!("{who}: {what}"),
        _ => log::error!("{who}: {what}"),
    }
}

// The limiting functions a model may ask for (`$limit`), with the meaning
// they have in SPICE. On the first iteration (`init`) each returns the
// starting value of its voltage.
unsafe extern "C" fn lim_pnjlim(init: bool, check: *mut bool, vnew: f64, vold: f64, vt: f64, vcrit: f64) -> f64 {
    if init {
        unsafe { *check = true };
        return vcrit;
    }
    let (v, limited) = crate::models::pnjlim(vnew, vold, vt, vcrit);
    unsafe { *check = limited };
    v
}
unsafe extern "C" fn lim_limvds(init: bool, check: *mut bool, vnew: f64, vold: f64) -> f64 {
    if init {
        unsafe { *check = true };
        return 0.1;
    }
    let v = crate::models::limvds(vnew, vold);
    unsafe { *check = v != vnew };
    v
}
unsafe extern "C" fn lim_fetlim(init: bool, check: *mut bool, vnew: f64, vold: f64, vto: f64) -> f64 {
    if init {
        unsafe { *check = true };
        return vto + 0.1;
    }
    let v = crate::models::fetlim(vnew, vold, vto);
    unsafe { *check = v != vnew };
    v
}
unsafe extern "C" fn lim_limitlog(init: bool, check: *mut bool, vnew: f64, vold: f64, tol: f64) -> f64 {
    if init {
        unsafe { *check = true };
        return 0.0;
    }
    // logarithmic damping of a change beyond `tol`
    let v = if vnew > vold + tol {
        vold + tol + ((vnew - vold) / tol).log10()
    } else if vnew < vold - tol {
        vold - tol - ((vold - vnew) / tol).log10()
    } else {
        vnew
    };
    unsafe { *check = v != vnew };
    v
}

/// A loaded OSDI library.
pub struct Library {
    pub path: PathBuf,
    /// Version of the interface the library was compiled for.
    pub version: (u32, u32),
    descs: Vec<*const abi::Descriptor>,
    /// Parameter names of each module, lower case, to identifier and flags.
    params: Vec<HashMap<String, (u32, u32)>>,
    /// Of each module, the parameter that `m` on a device line sets.
    multipliers: Vec<Option<u32>>,
    _lib: libloading::Library,
}

// The descriptors are constant data of the library, and the functions they
// name work on the model and instance memory they are given.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Library({}, OSDI {}.{}, {} modules)", self.path.display(), self.version.0, self.version.1, self.descs.len())
    }
}

static LIBS: OnceLock<Mutex<HashMap<PathBuf, Arc<Library>>>> = OnceLock::new();

/// Load an OSDI library (once per file: later calls return the same one).
pub fn load(path: &Path) -> Result<Arc<Library>> {
    let key = path.canonicalize().with_context(|| format!("no OSDI library at {}", path.display()))?;
    let mut libs = LIBS.get_or_init(Default::default).lock().unwrap();
    if let Some(l) = libs.get(&key) {
        return Ok(l.clone());
    }
    let lib = Arc::new(unsafe { Library::open(&key) }.with_context(|| format!("loading the OSDI library {}", key.display()))?);
    libs.insert(key, lib.clone());
    Ok(lib)
}

impl Library {
    unsafe fn open(path: &Path) -> Result<Library> {
        unsafe {
            let lib = libloading::Library::new(path)?;
            let word = |name: &[u8]| -> Result<u32> { Ok(**lib.get::<*const u32>(name).map_err(|_| anyhow!("it does not export {} (not an OSDI library)", String::from_utf8_lossy(name)))?) };
            let version = (word(b"OSDI_VERSION_MAJOR")?, word(b"OSDI_VERSION_MINOR")?);
            if version.0 != 0 || !(3..=4).contains(&version.1) {
                bail!("it is compiled for OSDI {}.{}; versions 0.3 and 0.4 are read", version.0, version.1);
            }
            let count = word(b"OSDI_NUM_DESCRIPTORS")? as usize;
            let first = *lib.get::<*const u8>(b"OSDI_DESCRIPTORS")?;
            // version 0.4 says how far apart the descriptors are; in 0.3 they are the fields above
            let stride = match word(b"OSDI_DESCRIPTOR_SIZE") {
                Ok(s) if version.1 >= 4 => s as usize,
                _ => std::mem::size_of::<abi::Descriptor>(),
            };
            if stride < std::mem::size_of::<abi::Descriptor>() {
                bail!("its descriptors are {stride} bytes, less than the interface needs");
            }
            let descs: Vec<*const abi::Descriptor> = (0..count).map(|i| first.add(i * stride) as *const abi::Descriptor).collect();
            // the library reports through a function it expects us to provide
            if let Ok(slot) = lib.get::<*mut Option<abi::Log>>(b"osdi_log") {
                **slot = Some(log_message);
            }
            if let (Ok(table), Ok(len)) = (lib.get::<*mut abi::LimFunction>(b"OSDI_LIM_TABLE"), word(b"OSDI_LIM_TABLE_LEN")) {
                for i in 0..len as usize {
                    let f = &mut *(*table).add(i);
                    f.func_ptr = match (text(f.name).as_str(), f.num_args) {
                        ("pnjlim", 2) => lim_pnjlim as *const c_void,
                        ("limvds", 0) => lim_limvds as *const c_void,
                        ("fetlim", 1) => lim_fetlim as *const c_void,
                        ("limitlog", 1) => lim_limitlog as *const c_void,
                        (other, n) => bail!("a model asks for the limiting function {other} with {n} arguments, which is not known"),
                    };
                }
            }
            let (mut params, mut multipliers) = (vec![], vec![]);
            for d in &descs {
                let d = &**d;
                let mut map = HashMap::new();
                // a parameter spelled `m`, the `$mfactor` of the compiler, a parameter that is `m` but for its case
                let (mut spelled_m, mut mfactor, mut other_case) = (None, None, None);
                for id in 0..(d.num_params + d.num_opvars) {
                    let p = &*d.param_opvar.add(id as usize);
                    for a in 0..=p.num_alias as usize {
                        let name = text(*p.name.add(a));
                        if id < d.num_params {
                            match name.as_str() {
                                "m" => spelled_m = spelled_m.or(Some(id)),
                                "$mfactor" => mfactor = mfactor.or(Some(id)),
                                n if n.eq_ignore_ascii_case("m") => other_case = other_case.or(Some(id)),
                                _ => {}
                            }
                        }
                        map.entry(name.to_ascii_lowercase()).or_insert((id, p.flags));
                    }
                }
                params.push(map);
                multipliers.push(spelled_m.or(mfactor).or(other_case));
            }
            Ok(Library { path: path.to_path_buf(), version, descs, params, multipliers, _lib: lib })
        }
    }

    /// The modules of the library.
    pub fn modules(self: &Arc<Self>) -> Vec<Module> {
        (0..self.descs.len()).map(|index| Module { lib: self.clone(), index }).collect()
    }

    /// The module of a name (case does not matter, as in a netlist).
    pub fn module(self: &Arc<Self>, name: &str) -> Option<Module> {
        self.modules().into_iter().find(|m| m.name().eq_ignore_ascii_case(name))
    }
}

/// The type of a parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Type {
    Real,
    Integer,
    Text,
}

/// A parameter or an operating-point variable of a module.
#[derive(Clone, Debug)]
pub struct Param {
    pub id: u32,
    /// Name and aliases.
    pub names: Vec<String>,
    pub ty: Type,
    /// Set on an instance line (it may also be given on the model, as the default of its instances).
    pub instance: bool,
    pub description: String,
    pub units: String,
    /// Length of an array parameter; 0 for a single value.
    pub len: u32,
}

/// The value of a parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Value {
    Real(f64),
    Text(String),
}

/// One Verilog-A module of a library.
#[derive(Clone, Debug)]
pub struct Module {
    lib: Arc<Library>,
    index: usize,
}

impl Module {
    fn d(&self) -> &abi::Descriptor {
        unsafe { &*self.lib.descs[self.index] }
    }
    pub fn library(&self) -> &Arc<Library> {
        &self.lib
    }
    pub fn name(&self) -> String {
        text(self.d().name)
    }
    /// Number of terminals: the nodes an instance line can connect.
    pub fn terminals(&self) -> usize {
        self.d().num_terminals as usize
    }
    /// Names of the nodes: the terminals, then the internal ones.
    pub fn node_names(&self) -> Vec<String> {
        let d = self.d();
        (0..d.num_nodes as usize).map(|i| text(unsafe { &*d.nodes.add(i) }.name)).collect()
    }
    fn describe(&self, id: u32) -> Param {
        let d = self.d();
        let p = unsafe { &*d.param_opvar.add(id as usize) };
        Param {
            id,
            names: (0..=p.num_alias as usize).map(|a| text(unsafe { *p.name.add(a) })).collect(),
            ty: match p.flags & abi::PARA_TY_MASK {
                abi::PARA_TY_INT => Type::Integer,
                abi::PARA_TY_STR => Type::Text,
                _ => Type::Real,
            },
            instance: p.flags & abi::PARA_KIND_MASK == abi::PARA_KIND_INST,
            description: text(p.description),
            units: text(p.units),
            len: p.len,
        }
    }
    /// The parameters: those of an instance first, then those of the model.
    pub fn params(&self) -> Vec<Param> {
        (0..self.d().num_params).map(|id| self.describe(id)).collect()
    }
    /// The operating-point variables.
    pub fn opvars(&self) -> Vec<Param> {
        let d = self.d();
        (d.num_params..d.num_params + d.num_opvars).map(|id| self.describe(id)).collect()
    }
    /// A parameter by name or alias (case does not matter).
    pub fn param(&self, name: &str) -> Option<Param> {
        let (id, flags) = *self.lib.params[self.index].get(&name.to_ascii_lowercase())?;
        (flags & abi::PARA_KIND_MASK != abi::PARA_KIND_OPVAR).then(|| self.describe(id))
    }
    /// The parameter that `m` on a device line sets: the number of devices
    /// in parallel, which a compiled module has as `$mfactor` (it scales
    /// every current, charge and noise power of the device). A module that
    /// declares a parameter spelled `m` has taken the name for it, as in
    /// ngspice, whose rule this is. A parameter of the module that is `m`
    /// but for its case (`M`) has not: a netlist does not tell the two
    /// apart, and there `m` is the multiplier.
    pub fn multiplier(&self) -> Option<Param> {
        self.lib.multipliers[self.index].map(|id| self.describe(id))
    }
}

/// A row of the table of levels: the compiled module that stands for a
/// `.model` card of a SPICE type (`nmos`, `pmos`, `npn`, `pnp`) and of a
/// level that has no built-in model.
///
/// Kits written for the models a SPICE has built in give a transistor as
/// `.model NAME nmos level=54 ...` on an `M` element. With a row for
/// (`nmos`, 54) such a card is a model of the row's module once a library
/// that holds the module is loaded: the parameters of the card go to the
/// module by name, after those of the row (the type word of the card
/// becomes a parameter there: `type=1` for `nmos`).
#[derive(Clone, Debug, PartialEq)]
pub struct Level {
    /// The type of the card: `nmos`, `pmos`, `npn` or `pnp`.
    pub kind: String,
    pub level: i64,
    /// Name of the module (case does not matter).
    pub module: String,
    /// Parameters of the module the row sets; the card's own stand over them.
    pub params: Vec<(String, f64)>,
}

/// The types of model card a row of the table of levels can be for.
pub const LEVEL_KINDS: [&str; 4] = ["nmos", "pmos", "npn", "pnp"];

/// The rows every netlist starts with, for the public Verilog-A sources of
/// models that ngspice has built in under these levels (the netlist adds
/// rows with `.osdi_level`):
///
/// * BSIM4, MOSFET levels 14 and 54: the module `bsim4va` (BSIM4 4.8.0 in
///   Verilog-A). That source takes 1 for the selectors `gidlmod` and
///   `cvchargemod` when a card does not give them; BSIM4 itself (the
///   manual of 4.8.0, and the C code that ngspice has) takes 0, so the
///   rows set both to 0.
/// * VBIC, bipolar levels 4 and 9: the modules `vbic13` (three terminals),
///   `vbic13_4t` (with the substrate) and `vbic13_5t` (with the thermal
///   node) of VBIC 1.3; of those loaded, the first with as many terminals
///   as the device line has nodes is taken.
///
/// The reader adds the nominal temperature of the circuit where neither the
/// row nor the card gives `tnom`.
pub fn levels() -> Vec<Level> {
    let mut rows = vec![];
    for (kind, ty) in [("nmos", 1.0), ("pmos", -1.0)] {
        for level in [14, 54] {
            rows.push(Level { kind: kind.into(), level, module: "bsim4va".into(), params: vec![("type".into(), ty), ("gidlmod".into(), 0.0), ("cvchargemod".into(), 0.0)] });
        }
    }
    for (kind, ty) in [("npn", 1.0), ("pnp", -1.0)] {
        for level in [4, 9] {
            for module in ["vbic13", "vbic13_4t", "vbic13_5t"] {
                rows.push(Level { kind: kind.into(), level, module: module.into(), params: vec![("type".into(), ty)] });
            }
        }
    }
    rows
}

/// What a library holds, as JSON: per module its name, terminals, nodes,
/// parameters (of the instance and of the model) and operating-point
/// variables.
pub fn describe(lib: &Arc<Library>) -> serde_json::Value {
    let param = |p: &Param| {
        serde_json::json!({"name": p.names[0], "aliases": p.names[1..], "type": match p.ty { Type::Real => "real", Type::Integer => "integer", Type::Text => "text" },
            "of": if p.instance { "instance" } else { "model" }, "units": p.units, "description": p.description})
    };
    let modules: Vec<serde_json::Value> = lib
        .modules()
        .iter()
        .map(|m| {
            let nodes = m.node_names();
            serde_json::json!({"name": m.name(), "terminals": nodes[..m.terminals()], "internal_nodes": nodes[m.terminals()..],
                "parameters": m.params().iter().map(param).collect::<Vec<_>>(),
                "operating_point": m.opvars().iter().map(|p| serde_json::json!({"name": p.names[0], "units": p.units, "description": p.description})).collect::<Vec<_>>()})
        })
        .collect();
    serde_json::json!({"library": lib.path, "osdi": format!("{}.{}", lib.version.0, lib.version.1), "modules": modules})
}

/// An OSDI device of a circuit: the module, the nodes of its connected
/// terminals and the parameters given on its model and on its line.
#[derive(Clone, Debug)]
pub struct Device {
    pub module: Module,
    /// Circuit nodes of the terminals, in the order of the module (0 is ground).
    pub nodes: Vec<usize>,
    pub model_params: Vec<(u32, Value)>,
    pub inst_params: Vec<(u32, Value)>,
}

/// What is written of a device: the library by its path and the module by name.
#[derive(Serialize, Deserialize)]
struct Stored {
    library: PathBuf,
    module: String,
    nodes: Vec<usize>,
    model_params: Vec<(u32, Value)>,
    inst_params: Vec<(u32, Value)>,
}

impl Serialize for Device {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        Stored { library: self.module.lib.path.clone(), module: self.module.name(), nodes: self.nodes.clone(), model_params: self.model_params.clone(), inst_params: self.inst_params.clone() }.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Device {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let st = Stored::deserialize(d)?;
        let lib = load(&st.library).map_err(serde::de::Error::custom)?;
        let module = lib.module(&st.module).ok_or_else(|| serde::de::Error::custom(format!("{} has no module {}", st.library.display(), st.module)))?;
        Ok(Device { module, nodes: st.nodes, model_params: st.model_params, inst_params: st.inst_params })
    }
}

/// The simulator parameters a model may ask for (`$simparam`).
struct SimEnv {
    _names: Vec<CString>,
    name_ptrs: Vec<*mut c_char>,
    vals: Vec<f64>,
    none: [*mut c_char; 1],
}

const SIM_NAMES: [&str; 9] = ["gmin", "gdev", "tnom", "simulatorVersion", "sourceScaleFactor", "reltol", "vntol", "abstol", "minr"];

impl SimEnv {
    fn new() -> SimEnv {
        let names: Vec<CString> = SIM_NAMES.iter().map(|n| CString::new(*n).unwrap()).collect();
        let mut name_ptrs: Vec<*mut c_char> = names.iter().map(|n| n.as_ptr() as *mut c_char).collect();
        name_ptrs.push(std::ptr::null_mut());
        SimEnv { _names: names, name_ptrs, vals: vec![1e-12, 1e-12, 27.0, 0.1, 1.0, 1e-3, 1e-6, 1e-12, 1e-3], none: [std::ptr::null_mut()] }
    }
    fn paras(&mut self) -> abi::SimParas {
        abi::SimParas { names: self.name_ptrs.as_mut_ptr(), vals: self.vals.as_mut_ptr(), names_str: self.none.as_mut_ptr(), vals_str: self.none.as_mut_ptr() }
    }
}

/// An unknown the device needs besides the nodes it is connected to.
#[derive(Clone, Debug)]
pub struct Internal {
    /// Local index of the unknown.
    pub local: usize,
    /// Name of the node in the module.
    pub name: String,
    /// A branch current rather than a node voltage.
    pub is_flow: bool,
}

/// A noise source of a device, between two local indices.
#[derive(Clone, Debug)]
pub struct NoiseBranch {
    pub name: String,
    pub p: usize,
    pub n: usize,
}

/// One prepared device: the memory of its model and of its instance, set up
/// at a temperature.
///
/// The device numbers its unknowns locally: 0 is ground, then one index per
/// group of nodes that the model did not collapse into each other.
/// [`Instance::terminals`] gives the local index of each connected terminal
/// and [`Instance::internals`] the indices that need an unknown of their
/// own. The vectors `x` (the iterate), `rhs` and `q` (charges) and the
/// Jacobian values `jac` are in that numbering.
pub struct Instance {
    module: Module,
    handle: CString,
    model: Vec<u64>,
    inst: Vec<u64>,
    _strings: Vec<CString>,
    env: SimEnv,
    states: Vec<f64>,
    connected: usize,
    /// Local index of each node of the module.
    local_of: Vec<u32>,
    /// Number of local indices, ground included.
    pub nlocal: usize,
    /// Local index of each connected terminal.
    pub terminals: Vec<usize>,
    pub internals: Vec<Internal>,
    /// Row and column (local) of each Jacobian entry.
    pub entries: Vec<(usize, usize)>,
    /// Jacobian values of the last load, per entry: the resistive part (or,
    /// after [`Instance::load_tran`], resistive plus `a0` times reactive).
    pub jac: Box<[f64]>,
    /// Reactive part of the Jacobian after [`Instance::load_small_signal`].
    pub jac_react: Box<[f64]>,
    /// The iterate, local (set before an evaluation; index 0 stays zero).
    pub x: Vec<f64>,
    /// Right-hand side of the Newton step of the last load, local.
    pub rhs: Vec<f64>,
    /// Charges of the last evaluation, local.
    pub q: Vec<f64>,
    /// Local indices that carry a charge.
    pub charged: Vec<usize>,
    pub noise: Vec<NoiseBranch>,
}

// The memory of a device belongs to it alone.
unsafe impl Send for Instance {}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Instance({} of {})", self.handle.to_string_lossy(), self.module.name())
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn free(p: *mut c_void);
}

impl Instance {
    fn d(&self) -> &abi::Descriptor {
        self.module.d()
    }
    fn model_ptr(&mut self) -> *mut c_void {
        self.model.as_mut_ptr() as *mut c_void
    }
    fn inst_ptr(&mut self) -> *mut c_void {
        self.inst.as_mut_ptr() as *mut c_void
    }

    /// Prepare the device `name` at the temperature `kelvin`.
    pub fn new(dev: &Device, name: &str, kelvin: f64, gmin: f64, tnom_celsius: f64) -> Result<Instance> {
        let module = dev.module.clone();
        let d = module.d();
        if dev.nodes.len() > d.num_terminals as usize {
            bail!("{name}: {} has {} terminals, {} nodes are given", module.name(), d.num_terminals, dev.nodes.len());
        }
        let words = |bytes: u32| vec![0u64; (bytes as usize).div_ceil(8).max(1)];
        let mut env = SimEnv::new();
        env.vals[0] = gmin;
        env.vals[1] = gmin;
        env.vals[2] = tnom_celsius;
        let mut me = Instance {
            handle: CString::new(name).unwrap_or_default(),
            model: words(d.model_size),
            inst: words(d.instance_size),
            _strings: vec![],
            env,
            states: vec![0.0; d.num_states as usize],
            connected: dev.nodes.len(),
            local_of: vec![],
            nlocal: 1,
            terminals: vec![],
            internals: vec![],
            entries: vec![],
            jac: vec![0.0; d.num_jacobian_entries as usize].into_boxed_slice(),
            jac_react: vec![0.0; d.num_jacobian_entries as usize].into_boxed_slice(),
            x: vec![],
            rhs: vec![],
            q: vec![],
            charged: vec![],
            noise: vec![],
            module,
        };
        for (id, v) in &dev.model_params {
            me.set(*id, v, false)?;
        }
        me.setup_model()?;
        // A parameter of the instance that the model line gives is the default of the model's devices:
        // it is given to the instance, before what the device line gives itself. (The model's memory has
        // a place for it too, but a library need not copy it from there into the instance, where the
        // evaluation reads it: OpenVAF 23.5, which writes OSDI 0.3, does not. ngspice sets such values on
        // every instance as well.)
        for (id, v) in &dev.model_params {
            if me.module.describe(*id).instance {
                me.set(*id, v, true)?;
            }
        }
        for (id, v) in &dev.inst_params {
            me.set(*id, v, true)?;
        }
        me.setup_instance(kelvin)?;
        me.number_nodes()?;
        Ok(me)
    }

    /// Write a parameter into the model or the instance memory.
    fn set(&mut self, id: u32, v: &Value, on_instance: bool) -> Result<()> {
        let p = self.module.describe(id);
        let flags = abi::ACCESS_FLAG_SET | if on_instance { abi::ACCESS_FLAG_INSTANCE } else { 0 };
        let (inst, model) = (if on_instance { self.inst_ptr() } else { std::ptr::null_mut() }, self.model_ptr());
        let at = unsafe { (self.d().access)(inst, model, id, flags) };
        if at.is_null() {
            bail!("{}: parameter {} cannot be set", self.handle.to_string_lossy(), p.names[0]);
        }
        if p.len > 0 {
            bail!("{}: parameter {} is an array, which a netlist cannot give", self.handle.to_string_lossy(), p.names[0]);
        }
        match (p.ty, v) {
            (Type::Real, Value::Real(x)) => unsafe { *(at as *mut f64) = *x },
            (Type::Integer, Value::Real(x)) => {
                // (a real given to an integer parameter is rounded to the nearest whole number, as Verilog-A converts
                // it: the model cards of the IHP kit give PSP's integer LEVEL as 103.6)
                if !x.is_finite() || x.abs() > i32::MAX as f64 {
                    bail!("{}: parameter {} takes a whole number, not {x}", self.handle.to_string_lossy(), p.names[0]);
                }
                unsafe { *(at as *mut i32) = x.round() as i32 }
            }
            (Type::Text, Value::Text(t)) => {
                let c = CString::new(t.as_str()).map_err(|_| anyhow!("parameter {}: the text holds a zero byte", p.names[0]))?;
                unsafe { *(at as *mut *const c_char) = c.as_ptr() };
                self._strings.push(c);
            }
            (Type::Text, Value::Real(_)) => bail!("{}: parameter {} takes a text in quotes", self.handle.to_string_lossy(), p.names[0]),
            (_, Value::Text(t)) => bail!("{}: parameter {} takes a number, not the text {t:?}", self.handle.to_string_lossy(), p.names[0]),
        }
        Ok(())
    }

    /// What a set-up reported: a parameter outside its range is an error.
    fn check(&self, info: &abi::InitInfo, what: &str) -> Result<()> {
        let mut msgs = vec![];
        for i in 0..info.num_errors as usize {
            let e = unsafe { *info.errors.add(i) };
            msgs.push(match e.code {
                abi::INIT_ERR_OUT_OF_BOUNDS => format!("parameter {} is outside its range", self.module.describe(e.parameter_id).names[0]),
                code => format!("error {code}"),
            });
        }
        #[cfg(unix)]
        if !info.errors.is_null() {
            unsafe { free(info.errors as *mut c_void) };
        }
        if msgs.is_empty() { Ok(()) } else { bail!("{}: the {what} of {} cannot be set up: {}", self.handle.to_string_lossy(), self.module.name(), msgs.join("; ")) }
    }

    fn setup_model(&mut self) -> Result<()> {
        let mut info = abi::InitInfo { flags: 0, num_errors: 0, errors: std::ptr::null_mut() };
        let mut paras = self.env.paras();
        let (handle, model) = (self.handle.as_ptr() as *mut c_void, self.model_ptr());
        unsafe { (self.d().setup_model)(handle, model, &mut paras, &mut info) };
        self.check(&info, "model")
    }

    fn setup_instance(&mut self, kelvin: f64) -> Result<()> {
        let mut info = abi::InitInfo { flags: 0, num_errors: 0, errors: std::ptr::null_mut() };
        let mut paras = self.env.paras();
        let (handle, inst, model) = (self.handle.as_ptr() as *mut c_void, self.inst_ptr(), self.model_ptr());
        unsafe { (self.d().setup_instance)(handle, inst, model, kelvin, self.connected as u32, &mut paras, &mut info) };
        self.check(&info, "instance")
    }

    /// Set the device up again at another temperature. The nodes the model
    /// collapses must stay the same (the unknowns of the circuit are fixed).
    pub fn set_temperature(&mut self, kelvin: f64) -> Result<()> {
        let before = self.collapsed();
        self.setup_model()?;
        self.setup_instance(kelvin)?;
        if self.collapsed() != before {
            bail!("{}: the model merges other nodes at this temperature; the circuit has to be built again", self.handle.to_string_lossy());
        }
        // the set-up cleared what was refused, and the memory keeps the numbering
        self.write_numbering();
        Ok(())
    }

    fn collapsed(&self) -> Vec<bool> {
        let d = self.d();
        let (n, off) = (d.num_collapsible as usize, d.collapsed_offset as usize);
        let at = unsafe { (self.inst.as_ptr() as *const u8).add(off) as *const bool };
        (0..n).map(|i| unsafe { *at.add(i) }).collect()
    }

    /// Give every node a local index: nodes the model collapsed share one,
    /// nodes collapsed to ground get 0.
    fn number_nodes(&mut self) -> Result<()> {
        let d = self.d();
        let n = d.num_nodes as usize;
        let nodes: Vec<(String, bool)> = (0..n).map(|i| unsafe { &*d.nodes.add(i) }).map(|x| (text(x.name), x.is_flow)).collect();
        let pairs: Vec<abi::NodePair> = (0..d.num_collapsible as usize).map(|i| unsafe { *d.collapsible.add(i) }).collect();
        let entries: Vec<abi::JacobianEntry> = (0..d.num_jacobian_entries as usize).map(|i| unsafe { *d.jacobian_entries.add(i) }).collect();
        let noise: Vec<(String, abi::NodePair)> = (0..d.num_noise_src as usize).map(|i| unsafe { &*d.noise_sources.add(i) }).map(|s| (text(s.name), s.nodes)).collect();
        let react: Vec<bool> = (0..n).map(|i| unsafe { &*d.nodes.add(i) }.react_residual_off != abi::NONE).collect();
        let (collapsed_off, connected) = (d.collapsed_offset as usize, self.connected);
        // groups of nodes; `n` stands for ground
        let mut group: Vec<usize> = (0..=n).collect();
        fn root(g: &[usize], mut i: usize) -> usize {
            while g[i] != i {
                i = g[i];
            }
            i
        }
        let flags = self.collapsed();
        for (i, pair) in pairs.iter().enumerate() {
            if !flags[i] {
                continue;
            }
            let (a, b) = (root(&group, pair.node_1 as usize), root(&group, if pair.node_2 == abi::NONE { n } else { pair.node_2 as usize }));
            let fixed = |r: usize| r == n || (0..connected).any(|t| root(&group, t) == r);
            if a == b {
                continue;
            }
            if fixed(a) && fixed(b) {
                // two nodes of the circuit cannot become one: tell the model
                unsafe { *((self.inst.as_mut_ptr() as *mut u8).add(collapsed_off + i) as *mut bool) = false };
                continue;
            }
            // the group that holds a node of the circuit (or ground) keeps its root
            if fixed(a) { group[b] = a } else { group[a] = b }
        }
        // local indices: ground, the connected terminals, then the rest
        let mut local = vec![usize::MAX; n + 1];
        local[root(&group, n)] = 0;
        let mut next = 1;
        self.terminals.clear();
        self.internals.clear();
        for i in 0..n {
            let r = root(&group, i);
            if local[r] == usize::MAX {
                local[r] = next;
                next += 1;
                if i >= connected {
                    self.internals.push(Internal { local: local[r], name: nodes[i].0.clone(), is_flow: nodes[i].1 });
                }
            }
            if i < connected {
                self.terminals.push(local[r]);
            }
        }
        let of = |node: u32| if node == abi::NONE { 0 } else { local[root(&group, node as usize)] };
        self.nlocal = next;
        self.entries = entries.iter().map(|e| (of(e.nodes.node_1), of(e.nodes.node_2))).collect();
        self.noise = noise.into_iter().map(|(name, p)| NoiseBranch { name, p: of(p.node_1), n: of(p.node_2) }).collect();
        let mut charged: Vec<usize> = (0..n).filter(|i| react[*i]).map(|i| of(i as u32)).filter(|l| *l != 0).collect();
        charged.sort_unstable();
        charged.dedup();
        self.charged = charged;
        self.x = vec![0.0; next];
        self.rhs = vec![0.0; next];
        self.q = vec![0.0; next];
        self.local_of = (0..n).map(|i| of(i as u32) as u32).collect();
        self.write_numbering();
        Ok(())
    }

    /// Write the numbering and the places of the Jacobian values into the
    /// memory of the instance, where the model's functions read them.
    fn write_numbering(&mut self) {
        let d = self.d();
        let (map_off, jac_off, state_off, nstates) = (d.node_mapping_offset as usize, d.jacobian_ptr_resist_offset as usize, d.state_idx_off as usize, d.num_states as usize);
        let react_offs: Vec<u32> = (0..d.num_jacobian_entries as usize).map(|i| unsafe { *d.jacobian_entries.add(i) }.react_ptr_off).collect();
        let base = self.inst.as_mut_ptr() as *mut u8;
        unsafe {
            let map = base.add(map_off) as *mut u32;
            for (i, l) in self.local_of.iter().enumerate() {
                *map.add(i) = *l;
            }
            let resist = base.add(jac_off) as *mut *mut f64;
            for (k, off) in react_offs.iter().enumerate() {
                *resist.add(k) = self.jac.as_mut_ptr().add(k);
                if *off != abi::NONE {
                    *(base.add(*off as usize) as *mut *mut f64) = self.jac_react.as_mut_ptr().add(k);
                }
            }
            if state_off as u32 != abi::NONE {
                let idx = base.add(state_off) as *mut u32;
                for s in 0..nstates {
                    *idx.add(s) = s as u32;
                }
            }
        }
    }

    /// Evaluate the model at `x`. Returns the flags of the evaluation
    /// (`EVAL_RET_FLAG_*`).
    pub fn eval(&mut self, flags: u32, abstime: f64, gmin: f64, source_scale: f64) -> u32 {
        self.env.vals[0] = gmin;
        self.env.vals[1] = gmin;
        self.env.vals[4] = source_scale;
        self.x[0] = 0.0;
        let mut info = abi::SimInfo { paras: self.env.paras(), abstime, prev_solve: self.x.as_mut_ptr(), prev_state: self.states.as_mut_ptr(), next_state: self.states.as_mut_ptr(), flags };
        let (handle, inst, model) = (self.handle.as_ptr() as *mut c_void, self.inst_ptr(), self.model_ptr());
        unsafe { (self.d().eval)(handle, inst, model, &mut info) }
    }

    fn clear(&mut self) {
        self.jac.iter_mut().for_each(|v| *v = 0.0);
        self.jac_react.iter_mut().for_each(|v| *v = 0.0);
        self.rhs.iter_mut().for_each(|v| *v = 0.0);
    }

    /// After an evaluation: the Jacobian and the right-hand side
    /// `J x - f(x)` of a Newton step of the static equations.
    pub fn load_dc(&mut self) {
        self.clear();
        let (inst, model, rhs, x) = (self.inst_ptr(), self.model_ptr(), self.rhs.as_mut_ptr(), self.x.as_mut_ptr());
        unsafe {
            (self.d().load_jacobian_resist)(inst, model);
            (self.d().load_spice_rhs_dc)(inst, model, rhs, x);
        }
    }

    /// After an evaluation: the Jacobian `J + a0 dq/dx` and the right-hand
    /// side without the currents of the charges, which the caller integrates
    /// from `q` and subtracts.
    pub fn load_tran(&mut self, a0: f64) {
        self.clear();
        let (inst, model, rhs, x) = (self.inst_ptr(), self.model_ptr(), self.rhs.as_mut_ptr(), self.x.as_mut_ptr());
        unsafe {
            (self.d().load_jacobian_tran)(inst, model, a0);
            (self.d().load_spice_rhs_tran)(inst, model, rhs, x, a0);
        }
        self.charges();
    }

    /// After an evaluation: the charge that belongs to each local index.
    pub fn charges(&mut self) {
        self.q.iter_mut().for_each(|v| *v = 0.0);
        let (inst, model, q) = (self.inst_ptr(), self.model_ptr(), self.q.as_mut_ptr());
        unsafe { (self.d().load_residual_react)(inst, model, q) };
    }

    pub(crate) fn capacitance_column(&self, local:usize) -> Vec<(usize,usize)> {
        let d=self.d();
        self.entries.iter().enumerate().filter(|(k,(_,c))| *c==local &&
            unsafe { (*d.jacobian_entries.add(*k)).react_ptr_off!=abi::NONE })
            .map(|(k,&(r,_))| (r,k)).collect()
    }

    pub(crate) fn load_capacitances(&mut self) {
        self.jac_react.fill(0.);
        unsafe { (self.d().load_jacobian_react)(self.inst_ptr(),self.model_ptr(),1.); }
    }

    /// After an evaluation: the resistive Jacobian in `jac` and the reactive
    /// one (`dq/dx`) in `jac_react`, for the small-signal analyses.
    pub fn load_small_signal(&mut self) {
        self.clear();
        let (inst, model) = (self.inst_ptr(), self.model_ptr());
        unsafe {
            (self.d().load_jacobian_resist)(inst, model);
            (self.d().load_jacobian_react)(inst, model, 1.0);
        }
    }

    /// After an evaluation with `CALC_NOISE`: the density of each noise
    /// source at a frequency (A^2/Hz), in the order of [`Instance::noise`].
    /// A density is a power and counts by its magnitude, as in ngspice:
    /// some models return it with the sign of a current (the CMC resistors
    /// write `if (I < 0) fn = -fn;` before their `flicker_noise`).
    pub fn noise_density(&mut self, freq: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.noise.len()];
        if !out.is_empty() {
            let (inst, model) = (self.inst_ptr(), self.model_ptr());
            unsafe { (self.d().load_noise)(inst, model, freq, out.as_mut_ptr()) };
            out.iter_mut().for_each(|d| *d = d.abs());
        }
        out
    }

    /// After an evaluation with `CALC_OP`: the operating-point variables.
    pub fn opvars(&mut self) -> Vec<(String, f64)> {
        let mut out = vec![];
        for p in self.module.opvars() {
            if p.len > 0 || p.ty == Type::Text {
                continue;
            }
            let (inst, model) = (self.inst_ptr(), self.model_ptr());
            let at = unsafe { (self.d().access)(inst, model, p.id, abi::ACCESS_FLAG_READ | abi::ACCESS_FLAG_INSTANCE) };
            if at.is_null() {
                continue;
            }
            let v = match p.ty {
                Type::Integer => unsafe { *(at as *const i32) as f64 },
                _ => unsafe { *(at as *const f64) },
            };
            out.push((p.names[0].clone(), v));
        }
        out
    }

    /// The largest time step the model allows (`$bound_step`), if it sets one.
    pub fn bound_step(&self) -> Option<f64> {
        let off = self.d().bound_step_offset;
        if off == abi::NONE {
            return None;
        }
        let v = unsafe { *((self.inst.as_ptr() as *const u8).add(off as usize) as *const f64) };
        (v.is_finite() && v > 0.0).then_some(v)
    }

    pub fn module(&self) -> &Module {
        &self.module
    }
}
