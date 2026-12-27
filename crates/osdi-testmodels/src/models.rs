// The models; `MINOR` (the version of the interface the library says it has) is defined by the file that includes this one.

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

// ----- the interface (OSDI 0.3) -------------------------------------------

const PARA_TY_REAL: u32 = 0;
const PARA_TY_INT: u32 = 1;
const PARA_KIND_MODEL: u32 = 0 << 30;
const PARA_KIND_INST: u32 = 1 << 30;
const PARA_KIND_OPVAR: u32 = 2 << 30;
const ACCESS_FLAG_SET: u32 = 1;
const ACCESS_FLAG_INSTANCE: u32 = 4;
const JACOBIAN_ENTRY_RESIST: u32 = 4;
const JACOBIAN_ENTRY_REACT: u32 = 8;
const ENABLE_LIM: u32 = 256;
const INIT_LIM: u32 = 512;
const EVAL_RET_FLAG_LIM: u32 = 1;
const INIT_ERR_OUT_OF_BOUNDS: u32 = 1;
const NONE: u32 = u32::MAX;

#[repr(C)]
pub struct OsdiLimFunction {
    name: *const c_char,
    num_args: u32,
    func_ptr: *const c_void,
}

#[repr(C)]
pub struct OsdiSimParas {
    names: *mut *mut c_char,
    vals: *mut f64,
    names_str: *mut *mut c_char,
    vals_str: *mut *mut c_char,
}

#[repr(C)]
pub struct OsdiSimInfo {
    paras: OsdiSimParas,
    abstime: f64,
    prev_solve: *mut f64,
    prev_state: *mut f64,
    next_state: *mut f64,
    flags: u32,
}

#[repr(C)]
pub struct OsdiInitError {
    code: u32,
    parameter_id: u32,
}

#[repr(C)]
pub struct OsdiInitInfo {
    flags: u32,
    num_errors: u32,
    errors: *mut OsdiInitError,
}

#[repr(C)]
pub struct OsdiNodePair {
    node_1: u32,
    node_2: u32,
}

#[repr(C)]
pub struct OsdiJacobianEntry {
    nodes: OsdiNodePair,
    react_ptr_off: u32,
    flags: u32,
}

#[repr(C)]
pub struct OsdiNode {
    name: *const c_char,
    units: *const c_char,
    residual_units: *const c_char,
    resist_residual_off: u32,
    react_residual_off: u32,
    resist_limit_rhs_off: u32,
    react_limit_rhs_off: u32,
    is_flow: bool,
}

#[repr(C)]
pub struct OsdiParamOpvar {
    name: *const *const c_char,
    num_alias: u32,
    description: *const c_char,
    units: *const c_char,
    flags: u32,
    len: u32,
}

#[repr(C)]
pub struct OsdiNoiseSource {
    name: *const c_char,
    nodes: OsdiNodePair,
}

#[repr(C)]
pub struct OsdiDescriptor {
    name: *const c_char,
    num_nodes: u32,
    num_terminals: u32,
    nodes: *const OsdiNode,
    num_jacobian_entries: u32,
    jacobian_entries: *const OsdiJacobianEntry,
    num_collapsible: u32,
    collapsible: *const OsdiNodePair,
    collapsed_offset: u32,
    noise_sources: *const OsdiNoiseSource,
    num_noise_src: u32,
    num_params: u32,
    num_instance_params: u32,
    num_opvars: u32,
    param_opvar: *const OsdiParamOpvar,
    node_mapping_offset: u32,
    jacobian_ptr_resist_offset: u32,
    num_states: u32,
    state_idx_off: u32,
    bound_step_offset: u32,
    instance_size: u32,
    model_size: u32,
    access: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32) -> *mut c_void,
    setup_model: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut OsdiSimParas, *mut OsdiInitInfo),
    setup_instance: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, f64, u32, *mut OsdiSimParas, *mut OsdiInitInfo),
    eval: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut OsdiSimInfo) -> u32,
    load_noise: unsafe extern "C" fn(*mut c_void, *mut c_void, f64, *mut f64),
    load_residual_resist: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64),
    load_residual_react: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64),
    load_limit_rhs_resist: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64),
    load_limit_rhs_react: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64),
    load_spice_rhs_dc: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64, *mut f64),
    load_spice_rhs_tran: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f64, *mut f64, f64),
    load_jacobian_resist: unsafe extern "C" fn(*mut c_void, *mut c_void),
    load_jacobian_react: unsafe extern "C" fn(*mut c_void, *mut c_void, f64),
    load_jacobian_tran: unsafe extern "C" fn(*mut c_void, *mut c_void, f64),
}

/// Constant tables hold pointers, which a `static` may only do in a type
/// that says it can be shared.
#[repr(transparent)]
pub struct Shared<T>(T);
unsafe impl<T> Sync for Shared<T> {}

unsafe extern "C" {
    fn malloc(size: usize) -> *mut c_void;
}

// ----- what the library exports --------------------------------------------

#[unsafe(no_mangle)]
pub static OSDI_VERSION_MAJOR: u32 = 0;
#[unsafe(no_mangle)]
pub static OSDI_VERSION_MINOR: u32 = MINOR;
#[unsafe(no_mangle)]
pub static OSDI_NUM_DESCRIPTORS: u32 = 4;
/// A descriptor as the library lays it out. Version 0.4 of the interface
/// has more fields after those of 0.3 and says how large a descriptor is
/// (the library of that version exports `OSDI_DESCRIPTOR_SIZE`; one of
/// version 0.3 must not, or ngspice takes it for a newer library and
/// refuses its version). These models leave the added fields empty.
#[repr(C)]
pub struct Slot<const TAIL: usize> {
    descriptor: OsdiDescriptor,
    added: [usize; TAIL],
}
const ADDED: usize = if MINOR >= 4 { 15 } else { 0 };
#[unsafe(no_mangle)]
pub static OSDI_DESCRIPTORS: Shared<[Slot<ADDED>; 4]> = Shared([
    Slot { descriptor: DIODE, added: [0; ADDED] },
    Slot { descriptor: MOS, added: [0; ADDED] },
    Slot { descriptor: rc_descriptor(c"es_rc", &RC_PARAMS), added: [0; ADDED] },
    Slot { descriptor: rc_descriptor(c"es_rc_m", &RC_M_PARAMS), added: [0; ADDED] },
]);
/// The simulator's logging function; the simulator sets it.
#[unsafe(no_mangle)]
pub static mut osdi_log: Option<unsafe extern "C" fn(*mut c_void, *const c_char, u32)> = None;
/// The limiting functions the models use; the simulator fills in the pointers.
#[unsafe(no_mangle)]
pub static mut OSDI_LIM_TABLE: [OsdiLimFunction; 1] = [OsdiLimFunction { name: c"pnjlim".as_ptr(), num_args: 2, func_ptr: core::ptr::null() }];
#[unsafe(no_mangle)]
pub static OSDI_LIM_TABLE_LEN: u32 = 1;

const BOLTZMANN: f64 = 1.380649e-23;
const CHARGE: f64 = 1.602176634e-19;
/// `analysis("noise")` among the flags of an evaluation.
const ANALYSIS_NOISE: u32 = 1024;

/// A simulator parameter by name (`$simparam`), or `default`.
unsafe fn simparam(p: &OsdiSimParas, name: &[u8], default: f64) -> f64 {
    unsafe {
        let mut i = 0;
        while !p.names.is_null() && !(*p.names.add(i)).is_null() {
            let mut k = 0;
            let s = *p.names.add(i) as *const u8;
            while k < name.len() && *s.add(k) == name[k] {
                k += 1;
            }
            if k == name.len() && *s.add(k) == 0 {
                return *p.vals.add(i);
            }
            i += 1;
        }
        default
    }
}

/// Report a parameter outside its range from a set-up function.
unsafe fn out_of_bounds(res: *mut OsdiInitInfo, ids: &[u32]) {
    unsafe {
        (*res).flags = 0;
        (*res).num_errors = ids.len() as u32;
        (*res).errors = core::ptr::null_mut();
        if !ids.is_empty() {
            // the simulator frees the list
            let list = malloc(ids.len() * size_of::<OsdiInitError>()) as *mut OsdiInitError;
            for (i, id) in ids.iter().enumerate() {
                *list.add(i) = OsdiInitError { code: INIT_ERR_OUT_OF_BOUNDS, parameter_id: *id };
            }
            (*res).errors = list;
        }
    }
}

const fn real(names: &'static Shared<[*const c_char; 1]>, kind: u32, what: &'static core::ffi::CStr, units: &'static core::ffi::CStr) -> OsdiParamOpvar {
    OsdiParamOpvar { name: &names.0 as *const [*const c_char; 1] as *const *const c_char, num_alias: 0, description: what.as_ptr(), units: units.as_ptr(), flags: PARA_TY_REAL | kind, len: 0 }
}

macro_rules! names {
    ($($id:ident = $text:literal),* $(,)?) => { $(static $id: Shared<[*const c_char; 1]> = Shared([$text.as_ptr()]);)* };
}

// ===== es_diode =============================================================
//
// Nodes: A (anode), C (cathode), CI (the junction side of the series
// resistance). A - rs - CI - junction - C.

#[repr(C)]
struct DiodeModel {
    // defaults of the instance parameters, then the model parameters
    area: f64,
    mfactor: f64,
    is: f64,
    n: f64,
    rs: f64,
    cj0: f64,
    tt: f64,
    kf: f64,
    af: f64,
    given: u32,
}

#[repr(C)]
struct DiodeInst {
    area: f64,
    mfactor: f64,
    given: u32,
    temperature: f64,
    // written by the simulator
    node_mapping: [u32; 3],
    collapsed: [bool; 1],
    jacobian_ptr_resist: [*mut f64; 7],
    jacobian_ptr_react: [*mut f64; 4],
    state_idx: [u32; 1],
    // the last evaluation
    vd: f64,
    id: f64,
    gd: f64,
    cd: f64,
    grs: f64,
    resist_residual: [f64; 3],
    react_residual: [f64; 3],
    lim_rhs_resist: [f64; 3],
    lim_rhs_react: [f64; 3],
    jr: [f64; 7],
    jq: [f64; 7],
}

const D_A: usize = 0;
const D_C: usize = 1;
const D_CI: usize = 2;
/// Row and column of each Jacobian entry.
const D_ENTRIES: [(usize, usize); 7] = [(D_A, D_A), (D_A, D_CI), (D_CI, D_A), (D_CI, D_CI), (D_CI, D_C), (D_C, D_CI), (D_C, D_C)];

const fn dnode(name: &'static core::ffi::CStr, i: usize, charge: bool) -> OsdiNode {
    OsdiNode {
        name: name.as_ptr(),
        units: c"V".as_ptr(),
        residual_units: c"A".as_ptr(),
        resist_residual_off: (offset_of!(DiodeInst, resist_residual) + 8 * i) as u32,
        react_residual_off: if charge { (offset_of!(DiodeInst, react_residual) + 8 * i) as u32 } else { NONE },
        resist_limit_rhs_off: (offset_of!(DiodeInst, lim_rhs_resist) + 8 * i) as u32,
        react_limit_rhs_off: if charge { (offset_of!(DiodeInst, lim_rhs_react) + 8 * i) as u32 } else { NONE },
        is_flow: false,
    }
}
static D_NODES: Shared<[OsdiNode; 3]> = Shared([dnode(c"A", D_A, false), dnode(c"C", D_C, true), dnode(c"CI", D_CI, true)]);

const fn dentry(k: usize) -> OsdiJacobianEntry {
    let react = k >= 3;
    OsdiJacobianEntry {
        nodes: OsdiNodePair { node_1: D_ENTRIES[k].0 as u32, node_2: D_ENTRIES[k].1 as u32 },
        react_ptr_off: if react { (offset_of!(DiodeInst, jacobian_ptr_react) + 8 * (k - 3)) as u32 } else { NONE },
        flags: JACOBIAN_ENTRY_RESIST | if react { JACOBIAN_ENTRY_REACT } else { 0 },
    }
}
static D_JACOBIAN: Shared<[OsdiJacobianEntry; 7]> = Shared([dentry(0), dentry(1), dentry(2), dentry(3), dentry(4), dentry(5), dentry(6)]);
/// The internal node joins the anode when there is no series resistance.
static D_COLLAPSIBLE: Shared<[OsdiNodePair; 1]> = Shared([OsdiNodePair { node_1: D_CI as u32, node_2: D_A as u32 }]);
static D_NOISE: Shared<[OsdiNoiseSource; 3]> = Shared([
    OsdiNoiseSource { name: c"shot".as_ptr(), nodes: OsdiNodePair { node_1: D_CI as u32, node_2: D_C as u32 } },
    OsdiNoiseSource { name: c"flicker".as_ptr(), nodes: OsdiNodePair { node_1: D_CI as u32, node_2: D_C as u32 } },
    OsdiNoiseSource { name: c"thermal".as_ptr(), nodes: OsdiNodePair { node_1: D_A as u32, node_2: D_CI as u32 } },
]);

names!(N_AREA = c"area", N_MFACTOR = c"$mfactor", N_IS = c"is", N_N = c"n", N_RS = c"rs", N_CJ0 = c"cj0", N_TT = c"tt", N_KF = c"kf", N_AF = c"af", N_ID = c"id", N_GD = c"gd", N_VD = c"vd");
static D_PARAMS: Shared<[OsdiParamOpvar; 12]> = Shared([
    real(&N_AREA, PARA_KIND_INST, c"area factor", c""),
    real(&N_MFACTOR, PARA_KIND_INST, c"number of devices in parallel", c""),
    real(&N_IS, PARA_KIND_MODEL, c"saturation current", c"A"),
    real(&N_N, PARA_KIND_MODEL, c"emission coefficient", c""),
    real(&N_RS, PARA_KIND_MODEL, c"series resistance", c"Ohm"),
    real(&N_CJ0, PARA_KIND_MODEL, c"junction capacitance", c"F"),
    real(&N_TT, PARA_KIND_MODEL, c"transit time", c"s"),
    real(&N_KF, PARA_KIND_MODEL, c"flicker noise coefficient", c""),
    real(&N_AF, PARA_KIND_MODEL, c"flicker noise exponent", c""),
    real(&N_ID, PARA_KIND_OPVAR, c"junction current", c"A"),
    real(&N_GD, PARA_KIND_OPVAR, c"junction conductance", c"S"),
    real(&N_VD, PARA_KIND_OPVAR, c"junction voltage", c"V"),
]);

unsafe extern "C" fn d_access(inst: *mut c_void, model: *mut c_void, id: u32, flags: u32) -> *mut c_void {
    unsafe {
        let set = flags & ACCESS_FLAG_SET != 0;
        if flags & ACCESS_FLAG_INSTANCE != 0 {
            let i = &mut *(inst as *mut DiodeInst);
            if set && id < 2 {
                i.given |= 1 << id;
            }
            return match id {
                0 => &raw mut i.area as *mut c_void,
                1 => &raw mut i.mfactor as *mut c_void,
                9 => &raw mut i.id as *mut c_void,
                10 => &raw mut i.gd as *mut c_void,
                11 => &raw mut i.vd as *mut c_void,
                _ => core::ptr::null_mut(),
            };
        }
        let m = &mut *(model as *mut DiodeModel);
        if set && id < 9 {
            m.given |= 1 << id;
        }
        (match id {
            0 => &raw mut m.area,
            1 => &raw mut m.mfactor,
            2 => &raw mut m.is,
            3 => &raw mut m.n,
            4 => &raw mut m.rs,
            5 => &raw mut m.cj0,
            6 => &raw mut m.tt,
            7 => &raw mut m.kf,
            8 => &raw mut m.af,
            _ => return core::ptr::null_mut(),
        }) as *mut c_void
    }
}

unsafe extern "C" fn d_setup_model(_handle: *mut c_void, model: *mut c_void, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let m = &mut *(model as *mut DiodeModel);
        let defaults = [1.0, 1.0, 1e-14, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let fields = [&raw mut m.area, &raw mut m.mfactor, &raw mut m.is, &raw mut m.n, &raw mut m.rs, &raw mut m.cj0, &raw mut m.tt, &raw mut m.kf, &raw mut m.af];
        for (id, (f, d)) in fields.iter().zip(defaults).enumerate() {
            if m.given & (1 << id) == 0 {
                **f = d;
            }
        }
        let mut bad = [0u32; 4];
        let mut n = 0;
        for (id, ok) in [(2u32, m.is > 0.0), (3, m.n > 0.0), (4, m.rs >= 0.0), (5, m.cj0 >= 0.0)] {
            if !ok {
                bad[n] = id;
                n += 1;
            }
        }
        out_of_bounds(res, &bad[..n]);
    }
}

unsafe extern "C" fn d_setup_instance(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, temperature: f64, _terminals: u32, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let (i, m) = (&mut *(inst as *mut DiodeInst), &*(model as *const DiodeModel));
        if i.given & 1 == 0 {
            i.area = m.area;
        }
        if i.given & 2 == 0 {
            i.mfactor = m.mfactor;
        }
        i.temperature = temperature;
        i.collapsed[0] = m.rs == 0.0;
        let mut bad = [0u32; 2];
        let mut n = 0;
        for (id, ok) in [(0u32, i.area > 0.0), (1, i.mfactor > 0.0)] {
            if !ok {
                bad[n] = id;
                n += 1;
            }
        }
        out_of_bounds(res, &bad[..n]);
    }
}

unsafe extern "C" fn d_eval(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, info: *mut OsdiSimInfo) -> u32 {
    unsafe {
        let (i, m, info) = (&mut *(inst as *mut DiodeInst), &*(model as *const DiodeModel), &*info);
        let x = |node: usize| *info.prev_solve.add(i.node_mapping[node] as usize);
        let (va, vc, vci) = (x(D_A), x(D_C), x(D_CI));
        let scale = i.area * i.mfactor;
        let nvt = m.n * BOLTZMANN * i.temperature / CHARGE;
        let is = m.is * scale;
        let raw = vci - vc;
        let mut vd = raw;
        let mut ret = 0;
        let state = i.state_idx[0] as usize;
        if info.flags & ENABLE_LIM != 0 {
            let vcrit = nvt * (nvt / (core::f64::consts::SQRT_2 * is)).ln();
            let pnjlim: unsafe extern "C" fn(bool, *mut bool, f64, f64, f64, f64) -> f64 = core::mem::transmute((&raw const OSDI_LIM_TABLE[0]).read().func_ptr);
            let mut limited = false;
            vd = pnjlim(info.flags & INIT_LIM != 0, &mut limited, raw, *info.prev_state.add(state), nvt, vcrit);
            if limited {
                ret |= EVAL_RET_FLAG_LIM;
            }
        }
        *info.next_state.add(state) = vd;
        let gmin = simparam(&info.paras, b"gmin", 1e-12);
        let e = (vd / nvt).exp();
        let id = is * (e - 1.0) + gmin * vd;
        let gd = is * e / nvt + gmin;
        let cd = m.tt * gd + m.cj0 * scale;
        let qd = m.tt * id + m.cj0 * scale * vd;
        let grs = if i.collapsed[0] { 0.0 } else { scale / m.rs };
        let irs = grs * (va - vci);
        (i.vd, i.id, i.gd, i.cd, i.grs) = (vd, id, gd, cd, grs);
        // currents that leave each node into the device, and the charges
        i.resist_residual = [irs, -id, id - irs];
        i.react_residual = [0.0, -qd, qd];
        // the junction was evaluated at `vd`, not at the iterate: J (x_lim - x)
        let dv = vd - raw;
        i.lim_rhs_resist = [0.0, -gd * dv, gd * dv];
        i.lim_rhs_react = [0.0, -cd * dv, cd * dv];
        i.jr = [grs, -grs, -grs, grs + gd, -gd, -gd, gd];
        i.jq = [0.0, 0.0, 0.0, cd, -cd, -cd, cd];
        ret
    }
}

unsafe extern "C" fn d_load_noise(inst: *mut c_void, model: *mut c_void, freq: f64, dens: *mut f64) {
    unsafe {
        let (i, m) = (&*(inst as *const DiodeInst), &*(model as *const DiodeModel));
        *dens = 2.0 * CHARGE * i.id.abs();
        *dens.add(1) = if m.kf > 0.0 { m.kf * i.id.abs().powf(m.af) / freq } else { 0.0 };
        *dens.add(2) = 4.0 * BOLTZMANN * i.temperature * i.grs;
    }
}

macro_rules! loads {
    ($inst:ty, $entries:expr, $nodes:expr, $first_react:expr, $prefix:ident) => {
        mod $prefix {
            use super::*;
            unsafe fn add(inst: *mut c_void, dst: *mut f64, what: impl Fn(&$inst) -> [f64; $nodes]) {
                unsafe {
                    let i = &*(inst as *const $inst);
                    let v = what(i);
                    for n in 0..$nodes {
                        *dst.add(i.node_mapping[n] as usize) += v[n];
                    }
                }
            }
            pub unsafe extern "C" fn residual_resist(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
                unsafe { add(inst, dst, |i| i.resist_residual) }
            }
            pub unsafe extern "C" fn residual_react(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
                unsafe { add(inst, dst, |i| i.react_residual) }
            }
            pub unsafe extern "C" fn limit_rhs_resist(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
                unsafe { add(inst, dst, |i| i.lim_rhs_resist) }
            }
            pub unsafe extern "C" fn limit_rhs_react(inst: *mut c_void, _m: *mut c_void, dst: *mut f64) {
                unsafe { add(inst, dst, |i| i.lim_rhs_react) }
            }
            /// `J x - f(x_lim) + J (x_lim - x)`, with `J = Jr + alpha Jq`
            /// (the current of the charges is the simulator's to integrate).
            unsafe fn spice_rhs(inst: *mut c_void, dst: *mut f64, x: *mut f64, alpha: f64) {
                unsafe {
                    let i = &*(inst as *const $inst);
                    for (k, (r, c)) in $entries.iter().enumerate() {
                        *dst.add(i.node_mapping[*r] as usize) += (i.jr[k] + alpha * i.jq[k]) * *x.add(i.node_mapping[*c] as usize);
                    }
                    for n in 0..$nodes {
                        *dst.add(i.node_mapping[n] as usize) += i.lim_rhs_resist[n] + alpha * i.lim_rhs_react[n] - i.resist_residual[n];
                    }
                }
            }
            pub unsafe extern "C" fn spice_rhs_dc(inst: *mut c_void, _m: *mut c_void, dst: *mut f64, x: *mut f64) {
                unsafe { spice_rhs(inst, dst, x, 0.0) }
            }
            pub unsafe extern "C" fn spice_rhs_tran(inst: *mut c_void, _m: *mut c_void, dst: *mut f64, x: *mut f64, alpha: f64) {
                unsafe { spice_rhs(inst, dst, x, alpha) }
            }
            pub unsafe extern "C" fn jacobian_resist(inst: *mut c_void, _m: *mut c_void) {
                unsafe {
                    let i = &*(inst as *const $inst);
                    for k in 0..$entries.len() {
                        *i.jacobian_ptr_resist[k] += i.jr[k];
                    }
                }
            }
            pub unsafe extern "C" fn jacobian_react(inst: *mut c_void, _m: *mut c_void, alpha: f64) {
                unsafe {
                    let i = &*(inst as *const $inst);
                    for k in $first_react..$entries.len() {
                        *i.jacobian_ptr_react[k - $first_react] += alpha * i.jq[k];
                    }
                }
            }
            pub unsafe extern "C" fn jacobian_tran(inst: *mut c_void, _m: *mut c_void, alpha: f64) {
                unsafe {
                    let i = &*(inst as *const $inst);
                    for k in 0..$entries.len() {
                        *i.jacobian_ptr_resist[k] += i.jr[k] + alpha * i.jq[k];
                    }
                }
            }
        }
    };
}
loads!(DiodeInst, D_ENTRIES, 3, 3, diode);

const DIODE: OsdiDescriptor = OsdiDescriptor {
    name: c"es_diode".as_ptr(),
    num_nodes: 3,
    num_terminals: 2,
    nodes: &D_NODES.0 as *const [OsdiNode; 3] as *const OsdiNode,
    num_jacobian_entries: 7,
    jacobian_entries: &D_JACOBIAN.0 as *const [OsdiJacobianEntry; 7] as *const OsdiJacobianEntry,
    num_collapsible: 1,
    collapsible: &D_COLLAPSIBLE.0 as *const [OsdiNodePair; 1] as *const OsdiNodePair,
    collapsed_offset: offset_of!(DiodeInst, collapsed) as u32,
    noise_sources: &D_NOISE.0 as *const [OsdiNoiseSource; 3] as *const OsdiNoiseSource,
    num_noise_src: 3,
    num_params: 9,
    num_instance_params: 2,
    num_opvars: 3,
    param_opvar: &D_PARAMS.0 as *const [OsdiParamOpvar; 12] as *const OsdiParamOpvar,
    node_mapping_offset: offset_of!(DiodeInst, node_mapping) as u32,
    jacobian_ptr_resist_offset: offset_of!(DiodeInst, jacobian_ptr_resist) as u32,
    num_states: 1,
    state_idx_off: offset_of!(DiodeInst, state_idx) as u32,
    bound_step_offset: NONE,
    instance_size: size_of::<DiodeInst>() as u32,
    model_size: size_of::<DiodeModel>() as u32,
    access: d_access,
    setup_model: d_setup_model,
    setup_instance: d_setup_instance,
    eval: d_eval,
    load_noise: d_load_noise,
    load_residual_resist: diode::residual_resist,
    load_residual_react: diode::residual_react,
    load_limit_rhs_resist: diode::limit_rhs_resist,
    load_limit_rhs_react: diode::limit_rhs_react,
    load_spice_rhs_dc: diode::spice_rhs_dc,
    load_spice_rhs_tran: diode::spice_rhs_tran,
    load_jacobian_resist: diode::jacobian_resist,
    load_jacobian_react: diode::jacobian_react,
    load_jacobian_tran: diode::jacobian_tran,
};

// ===== es_mos ===============================================================
//
// Nodes: D, G, S, B. A square-law transistor (SPICE level 1 without body
// effect) of the polarity `type` (+1: n channel, -1: p channel), with
// constant overlap capacitances from the gate to the source and the drain.
// The bulk is a terminal without a current. `version` and `tnom` are there
// for what a reader makes of them on a model card; no equation has them.
// The noise of the channel is worked out in a noise analysis only, as the
// public BSIM4 has it for `tnoimod=1` (`if (analysis("noise")) ...`).

#[repr(C)]
struct MosModel {
    w: f64,
    l: f64,
    mfactor: f64,
    ty: i32,
    vto: f64,
    kp: f64,
    lambda: f64,
    cgso: f64,
    cgdo: f64,
    version: f64,
    tnom: f64,
    given: u32,
}

#[repr(C)]
struct MosInst {
    w: f64,
    l: f64,
    mfactor: f64,
    given: u32,
    temperature: f64,
    node_mapping: [u32; 4],
    jacobian_ptr_resist: [*mut f64; 9],
    jacobian_ptr_react: [*mut f64; 7],
    // the last evaluation (voltages and current in the sense of the polarity)
    ids: f64,
    gm: f64,
    gds: f64,
    vgs: f64,
    vds: f64,
    vth: f64,
    noise_gm: f64,
    resist_residual: [f64; 4],
    react_residual: [f64; 4],
    lim_rhs_resist: [f64; 4],
    lim_rhs_react: [f64; 4],
    jr: [f64; 9],
    jq: [f64; 9],
}

const M_D: usize = 0;
const M_G: usize = 1;
const M_S: usize = 2;
/// Entries without a charge first (drain and source against each other),
/// then those that also, or only, carry one.
const M_ENTRIES: [(usize, usize); 9] = [(M_D, M_S), (M_S, M_D), (M_D, M_G), (M_D, M_D), (M_S, M_G), (M_S, M_S), (M_G, M_G), (M_G, M_S), (M_G, M_D)];

const fn mnode(name: &'static core::ffi::CStr, i: usize, connected: bool) -> OsdiNode {
    OsdiNode {
        name: name.as_ptr(),
        units: c"V".as_ptr(),
        residual_units: c"A".as_ptr(),
        resist_residual_off: if connected { (offset_of!(MosInst, resist_residual) + 8 * i) as u32 } else { NONE },
        react_residual_off: if connected { (offset_of!(MosInst, react_residual) + 8 * i) as u32 } else { NONE },
        resist_limit_rhs_off: NONE,
        react_limit_rhs_off: NONE,
        is_flow: false,
    }
}
static M_NODES: Shared<[OsdiNode; 4]> = Shared([mnode(c"D", 0, true), mnode(c"G", 1, true), mnode(c"S", 2, true), mnode(c"B", 3, false)]);

const fn mentry(k: usize) -> OsdiJacobianEntry {
    let (resist, react) = (k < 6, k >= 2);
    OsdiJacobianEntry {
        nodes: OsdiNodePair { node_1: M_ENTRIES[k].0 as u32, node_2: M_ENTRIES[k].1 as u32 },
        react_ptr_off: if react { (offset_of!(MosInst, jacobian_ptr_react) + 8 * (k - 2)) as u32 } else { NONE },
        flags: if resist { JACOBIAN_ENTRY_RESIST } else { 0 } | if react { JACOBIAN_ENTRY_REACT } else { 0 },
    }
}
static M_JACOBIAN: Shared<[OsdiJacobianEntry; 9]> = Shared([mentry(0), mentry(1), mentry(2), mentry(3), mentry(4), mentry(5), mentry(6), mentry(7), mentry(8)]);
static M_NOISE: Shared<[OsdiNoiseSource; 1]> = Shared([OsdiNoiseSource { name: c"channel".as_ptr(), nodes: OsdiNodePair { node_1: M_D as u32, node_2: M_S as u32 } }]);

names!(
    N_W = c"w", N_L = c"l", N_TYPE = c"type", N_VTO = c"vto", N_KP = c"kp", N_LAMBDA = c"lambda", N_CGSO = c"cgso", N_CGDO = c"cgdo",
    N_VERSION = c"version", N_TNOM = c"tnom",
    N_IDS = c"ids", N_GM = c"gm", N_GDS = c"gds", N_VGS = c"vgs", N_VDS = c"vds", N_VTH = c"vth",
);
static M_PARAMS: Shared<[OsdiParamOpvar; 17]> = Shared([
    real(&N_W, PARA_KIND_INST, c"channel width", c"m"),
    real(&N_L, PARA_KIND_INST, c"channel length", c"m"),
    real(&N_MFACTOR, PARA_KIND_INST, c"number of devices in parallel", c""),
    OsdiParamOpvar { name: &N_TYPE.0 as *const [*const c_char; 1] as *const *const c_char, num_alias: 0, description: c"polarity: +1 for an n channel, -1 for a p channel".as_ptr(), units: c"".as_ptr(), flags: PARA_TY_INT | PARA_KIND_MODEL, len: 0 },
    real(&N_VTO, PARA_KIND_MODEL, c"threshold voltage", c"V"),
    real(&N_KP, PARA_KIND_MODEL, c"transconductance parameter", c"A/V^2"),
    real(&N_LAMBDA, PARA_KIND_MODEL, c"channel-length modulation", c"1/V"),
    real(&N_CGSO, PARA_KIND_MODEL, c"gate-source overlap capacitance per width", c"F/m"),
    real(&N_CGDO, PARA_KIND_MODEL, c"gate-drain overlap capacitance per width", c"F/m"),
    real(&N_VERSION, PARA_KIND_MODEL, c"version of the equations", c""),
    real(&N_TNOM, PARA_KIND_MODEL, c"temperature of the parameters", c"C"),
    real(&N_IDS, PARA_KIND_OPVAR, c"drain current", c"A"),
    real(&N_GM, PARA_KIND_OPVAR, c"transconductance", c"S"),
    real(&N_GDS, PARA_KIND_OPVAR, c"output conductance", c"S"),
    real(&N_VGS, PARA_KIND_OPVAR, c"gate-source voltage", c"V"),
    real(&N_VDS, PARA_KIND_OPVAR, c"drain-source voltage", c"V"),
    real(&N_VTH, PARA_KIND_OPVAR, c"threshold voltage", c"V"),
]);

unsafe extern "C" fn m_access(inst: *mut c_void, model: *mut c_void, id: u32, flags: u32) -> *mut c_void {
    unsafe {
        let set = flags & ACCESS_FLAG_SET != 0;
        if flags & ACCESS_FLAG_INSTANCE != 0 {
            let i = &mut *(inst as *mut MosInst);
            if set && id < 3 {
                i.given |= 1 << id;
            }
            return (match id {
                0 => &raw mut i.w,
                1 => &raw mut i.l,
                2 => &raw mut i.mfactor,
                11 => &raw mut i.ids,
                12 => &raw mut i.gm,
                13 => &raw mut i.gds,
                14 => &raw mut i.vgs,
                15 => &raw mut i.vds,
                16 => &raw mut i.vth,
                _ => return core::ptr::null_mut(),
            }) as *mut c_void;
        }
        let m = &mut *(model as *mut MosModel);
        if set && id < 11 {
            m.given |= 1 << id;
        }
        match id {
            0 => &raw mut m.w as *mut c_void,
            1 => &raw mut m.l as *mut c_void,
            2 => &raw mut m.mfactor as *mut c_void,
            3 => &raw mut m.ty as *mut c_void,
            4 => &raw mut m.vto as *mut c_void,
            5 => &raw mut m.kp as *mut c_void,
            6 => &raw mut m.lambda as *mut c_void,
            7 => &raw mut m.cgso as *mut c_void,
            8 => &raw mut m.cgdo as *mut c_void,
            9 => &raw mut m.version as *mut c_void,
            10 => &raw mut m.tnom as *mut c_void,
            _ => core::ptr::null_mut(),
        }
    }
}

unsafe extern "C" fn m_setup_model(_handle: *mut c_void, model: *mut c_void, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let m = &mut *(model as *mut MosModel);
        let given = |id: u32| m.given & (1 << id) != 0;
        if !given(0) {
            m.w = 1e-6;
        }
        if !given(1) {
            m.l = 1e-6;
        }
        if !given(2) {
            m.mfactor = 1.0;
        }
        if !given(3) {
            m.ty = 1;
        }
        if !given(4) {
            m.vto = 0.5 * m.ty as f64;
        }
        if !given(5) {
            m.kp = 1e-4;
        }
        for (id, f) in [(6u32, &raw mut m.lambda), (7, &raw mut m.cgso), (8, &raw mut m.cgdo)] {
            if !given(id) {
                *f = 0.0;
            }
        }
        if !given(9) {
            m.version = 1.0;
        }
        if !given(10) {
            m.tnom = 25.0;
        }
        let mut bad = [0u32; 3];
        let mut n = 0;
        for (id, ok) in [(3u32, m.ty == 1 || m.ty == -1), (5, m.kp > 0.0), (6, m.lambda >= 0.0)] {
            if !ok {
                bad[n] = id;
                n += 1;
            }
        }
        out_of_bounds(res, &bad[..n]);
    }
}

unsafe extern "C" fn m_setup_instance(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, temperature: f64, _terminals: u32, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let (i, m) = (&mut *(inst as *mut MosInst), &*(model as *const MosModel));
        if i.given & 1 == 0 {
            i.w = m.w;
        }
        if i.given & 2 == 0 {
            i.l = m.l;
        }
        if i.given & 4 == 0 {
            i.mfactor = m.mfactor;
        }
        i.temperature = temperature;
        let mut bad = [0u32; 3];
        let mut n = 0;
        for (id, ok) in [(0u32, i.w > 0.0), (1, i.l > 0.0), (2, i.mfactor > 0.0)] {
            if !ok {
                bad[n] = id;
                n += 1;
            }
        }
        out_of_bounds(res, &bad[..n]);
    }
}

/// Channel current and its derivatives with respect to the gate-source and
/// the drain-source voltage, for a drain-source voltage that is not negative.
fn channel(beta: f64, vto: f64, lambda: f64, vgs: f64, vds: f64) -> (f64, f64, f64) {
    let vov = vgs - vto;
    if vov <= 0.0 {
        (0.0, 0.0, 0.0)
    } else if vds < vov {
        let b = beta * (1.0 + lambda * vds);
        (b * (vov - 0.5 * vds) * vds, b * vds, b * (vov - vds) + beta * lambda * (vov - 0.5 * vds) * vds)
    } else {
        let b = beta * (1.0 + lambda * vds);
        (0.5 * b * vov * vov, b * vov, 0.5 * beta * lambda * vov * vov)
    }
}

unsafe extern "C" fn m_eval(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, info: *mut OsdiSimInfo) -> u32 {
    unsafe {
        let (i, m, info) = (&mut *(inst as *mut MosInst), &*(model as *const MosModel), &*info);
        let x = |node: usize| *info.prev_solve.add(i.node_mapping[node] as usize);
        let ty = m.ty as f64;
        let (vd, vg, vs) = (x(M_D), x(M_G), x(M_S));
        let (vgs, vds) = (ty * (vg - vs), ty * (vd - vs));
        let beta = m.kp * i.w / i.l * i.mfactor;
        let vto = ty * m.vto;
        // for a negative drain-source voltage the drain acts as the source
        let (ids, gm, gds) = if vds >= 0.0 {
            channel(beta, vto, m.lambda, vgs, vds)
        } else {
            let (c, a, b) = channel(beta, vto, m.lambda, vgs - vds, -vds);
            (-c, -a, a + b)
        };
        let gmin = simparam(&info.paras, b"gmin", 1e-12);
        (i.ids, i.gm, i.gds, i.vgs, i.vds, i.vth) = (ty * ids, gm, gds, ty * vgs, ty * vds, m.vto);
        i.noise_gm = if info.flags & ANALYSIS_NOISE != 0 { gm.abs() } else { 0.0 };
        // the current from the drain to the source, in the sense of the nodes
        let cur = ty * ids + gmin * (vd - vs);
        let (cgs, cgd) = (m.cgso * i.w * i.mfactor, m.cgdo * i.w * i.mfactor);
        let (qgs, qgd) = (cgs * (vg - vs), cgd * (vg - vd));
        i.resist_residual = [cur, 0.0, -cur, 0.0];
        i.react_residual = [-qgd, qgs + qgd, -qgs, 0.0];
        let (gdd, gss) = (gds + gmin, gm + gds + gmin);
        //       (D,S)  (S,D)  (D,G) (D,D) (S,G) (S,S) (G,G) (G,S) (G,D)
        i.jr = [-gss, -gdd, gm, gdd, -gm, gss, 0.0, 0.0, 0.0];
        i.jq = [0.0, 0.0, -cgd, cgd, -cgs, cgs, cgs + cgd, -cgs, -cgd];
        0
    }
}

unsafe extern "C" fn m_load_noise(inst: *mut c_void, _model: *mut c_void, _freq: f64, dens: *mut f64) {
    unsafe {
        let i = &*(inst as *const MosInst);
        // thermal noise of the channel, as SPICE level 1 has it
        *dens = 4.0 * BOLTZMANN * i.temperature * 2.0 / 3.0 * i.noise_gm;
    }
}

loads!(MosInst, M_ENTRIES, 4, 2, mos);

const MOS: OsdiDescriptor = OsdiDescriptor {
    name: c"es_mos".as_ptr(),
    num_nodes: 4,
    num_terminals: 4,
    nodes: &M_NODES.0 as *const [OsdiNode; 4] as *const OsdiNode,
    num_jacobian_entries: 9,
    jacobian_entries: &M_JACOBIAN.0 as *const [OsdiJacobianEntry; 9] as *const OsdiJacobianEntry,
    num_collapsible: 0,
    collapsible: core::ptr::null(),
    collapsed_offset: 0,
    noise_sources: &M_NOISE.0 as *const [OsdiNoiseSource; 1] as *const OsdiNoiseSource,
    num_noise_src: 1,
    num_params: 11,
    num_instance_params: 3,
    num_opvars: 6,
    param_opvar: &M_PARAMS.0 as *const [OsdiParamOpvar; 17] as *const OsdiParamOpvar,
    node_mapping_offset: offset_of!(MosInst, node_mapping) as u32,
    jacobian_ptr_resist_offset: offset_of!(MosInst, jacobian_ptr_resist) as u32,
    num_states: 0,
    state_idx_off: NONE,
    bound_step_offset: NONE,
    instance_size: size_of::<MosInst>() as u32,
    model_size: size_of::<MosModel>() as u32,
    access: m_access,
    setup_model: m_setup_model,
    setup_instance: m_setup_instance,
    eval: m_eval,
    load_noise: m_load_noise,
    load_residual_resist: mos::residual_resist,
    load_residual_react: mos::residual_react,
    load_limit_rhs_resist: mos::limit_rhs_resist,
    load_limit_rhs_react: mos::limit_rhs_react,
    load_spice_rhs_dc: mos::spice_rhs_dc,
    load_spice_rhs_tran: mos::spice_rhs_tran,
    load_jacobian_resist: mos::jacobian_resist,
    load_jacobian_react: mos::jacobian_react,
    load_jacobian_tran: mos::jacobian_tran,
};

// ===== es_rc, es_rc_m =======================================================
//
// Nodes: A, C. A resistor beside a capacitor that holds a charge at zero
// voltage, with what published Verilog-A models and their compilers do at
// the edges of the interface:
//
// * a parameter of its own for a number of parallel parts, which scales the
//   capacitor only (`M` in `es_rc`, `m` in `es_rc_m`), beside the `$mfactor`
//   of every module, which scales the whole device;
// * flicker noise whose density carries the sign of the current, as the CMC
//   resistor models write it (`if (I < 0) fn = -fn;`);
// * instance parameters that the model line may give too. As a library of
//   version 0.3 the set-up of an instance behaves as the code that OpenVAF
//   23.5 writes: a value given on the model only is used by the set-up, and
//   the instance's own copy, which the evaluation reads, is written only
//   with the default. As a library of version 0.4 the copy gets the value,
//   as OpenVAF-Reloaded writes it;
// * a charge `M (c0 V + q0)` that is not zero at zero voltage.
//
//     I(A, C) <+ V(A, C) / r + ddt(M * (c0 * V(A, C) + q0));
//     I(A, C) <+ white_noise(4 k T / r, "thermal") + flicker_noise(sign(I) * kf * pow(abs(I), af), 1, "flicker");

#[repr(C)]
struct RcModel {
    // the model's values of the instance parameters, then the model parameters
    mfactor: f64,
    r: f64,
    parts: f64,
    c0: f64,
    q0: f64,
    kf: f64,
    af: f64,
    given: u32,
}

#[repr(C)]
struct RcInst {
    mfactor: f64,
    r: f64,
    parts: f64,
    given: u32,
    temperature: f64,
    node_mapping: [u32; 2],
    jacobian_ptr_resist: [*mut f64; 4],
    jacobian_ptr_react: [*mut f64; 4],
    // the last evaluation
    cur: f64,
    resist_residual: [f64; 2],
    react_residual: [f64; 2],
    lim_rhs_resist: [f64; 2],
    lim_rhs_react: [f64; 2],
    jr: [f64; 4],
    jq: [f64; 4],
}

const RC_ENTRIES: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

const fn rcnode(name: &'static core::ffi::CStr, i: usize) -> OsdiNode {
    OsdiNode {
        name: name.as_ptr(),
        units: c"V".as_ptr(),
        residual_units: c"A".as_ptr(),
        resist_residual_off: (offset_of!(RcInst, resist_residual) + 8 * i) as u32,
        react_residual_off: (offset_of!(RcInst, react_residual) + 8 * i) as u32,
        resist_limit_rhs_off: NONE,
        react_limit_rhs_off: NONE,
        is_flow: false,
    }
}
static RC_NODES: Shared<[OsdiNode; 2]> = Shared([rcnode(c"A", 0), rcnode(c"C", 1)]);

const fn rcentry(k: usize) -> OsdiJacobianEntry {
    OsdiJacobianEntry {
        nodes: OsdiNodePair { node_1: RC_ENTRIES[k].0 as u32, node_2: RC_ENTRIES[k].1 as u32 },
        react_ptr_off: (offset_of!(RcInst, jacobian_ptr_react) + 8 * k) as u32,
        flags: JACOBIAN_ENTRY_RESIST | JACOBIAN_ENTRY_REACT,
    }
}
static RC_JACOBIAN: Shared<[OsdiJacobianEntry; 4]> = Shared([rcentry(0), rcentry(1), rcentry(2), rcentry(3)]);
static RC_NOISE: Shared<[OsdiNoiseSource; 2]> =
    Shared([OsdiNoiseSource { name: c"thermal".as_ptr(), nodes: OsdiNodePair { node_1: 0, node_2: 1 } }, OsdiNoiseSource { name: c"flicker".as_ptr(), nodes: OsdiNodePair { node_1: 0, node_2: 1 } }]);

names!(N_R = c"r", N_PARTS_UPPER = c"M", N_PARTS_LOWER = c"m", N_C0 = c"c0", N_Q0 = c"q0");
const fn rc_params(parts: &'static Shared<[*const c_char; 1]>) -> [OsdiParamOpvar; 7] {
    [
        real(&N_MFACTOR, PARA_KIND_INST, c"number of devices in parallel", c""),
        real(&N_R, PARA_KIND_INST, c"resistance", c"Ohm"),
        real(parts, PARA_KIND_INST, c"number of parallel parts of the capacitor", c""),
        real(&N_C0, PARA_KIND_MODEL, c"capacitance of one part", c"F"),
        real(&N_Q0, PARA_KIND_MODEL, c"charge of one part at zero voltage", c"C"),
        real(&N_KF, PARA_KIND_MODEL, c"flicker noise coefficient", c""),
        real(&N_AF, PARA_KIND_MODEL, c"flicker noise exponent", c""),
    ]
}
static RC_PARAMS: Shared<[OsdiParamOpvar; 7]> = Shared(rc_params(&N_PARTS_UPPER));
static RC_M_PARAMS: Shared<[OsdiParamOpvar; 7]> = Shared(rc_params(&N_PARTS_LOWER));

unsafe extern "C" fn rc_access(inst: *mut c_void, model: *mut c_void, id: u32, flags: u32) -> *mut c_void {
    unsafe {
        let set = flags & ACCESS_FLAG_SET != 0;
        if flags & ACCESS_FLAG_INSTANCE != 0 {
            let i = &mut *(inst as *mut RcInst);
            if set && id < 3 {
                i.given |= 1 << id;
            }
            return (match id {
                0 => &raw mut i.mfactor,
                1 => &raw mut i.r,
                2 => &raw mut i.parts,
                _ => return core::ptr::null_mut(),
            }) as *mut c_void;
        }
        let m = &mut *(model as *mut RcModel);
        if set && id < 7 {
            m.given |= 1 << id;
        }
        (match id {
            0 => &raw mut m.mfactor,
            1 => &raw mut m.r,
            2 => &raw mut m.parts,
            3 => &raw mut m.c0,
            4 => &raw mut m.q0,
            5 => &raw mut m.kf,
            6 => &raw mut m.af,
            _ => return core::ptr::null_mut(),
        }) as *mut c_void
    }
}

unsafe extern "C" fn rc_setup_model(_handle: *mut c_void, model: *mut c_void, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let m = &mut *(model as *mut RcModel);
        // (the model's values of the instance parameters are left as they were given)
        for (id, f, d) in [(3u32, &raw mut m.c0, 0.0), (4, &raw mut m.q0, 0.0), (5, &raw mut m.kf, 0.0), (6, &raw mut m.af, 2.0)] {
            if m.given & (1 << id) == 0 {
                *f = d;
            }
        }
        let mut bad = [0u32; 2];
        let mut n = 0;
        for (id, ok) in [(3u32, m.c0 >= 0.0), (5, m.kf >= 0.0)] {
            if !ok {
                bad[n] = id;
                n += 1;
            }
        }
        out_of_bounds(res, &bad[..n]);
    }
}

unsafe extern "C" fn rc_setup_instance(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, temperature: f64, _terminals: u32, _sim: *mut OsdiSimParas, res: *mut OsdiInitInfo) {
    unsafe {
        let (i, m) = (&mut *(inst as *mut RcInst), &*(model as *const RcModel));
        // the value the set-up works with: the instance's, else the model's, else the default
        let mut bad = [0u32; 3];
        let mut n = 0;
        for (id, own, of_model, default) in [(0u32, &raw mut i.mfactor, m.mfactor, 1.0), (1, &raw mut i.r, m.r, 1e3), (2, &raw mut i.parts, m.parts, 1.0)] {
            let bit = 1 << id;
            let value = if i.given & bit != 0 {
                *own
            } else if m.given & bit != 0 {
                // version 0.3, as OpenVAF 23.5 compiles it: only `$mfactor` and the defaults are stored
                if MINOR >= 4 || id == 0 {
                    *own = of_model;
                }
                of_model
            } else {
                *own = default;
                default
            };
            if value.is_nan() || value <= 0.0 {
                bad[n] = id;
                n += 1;
            }
        }
        i.temperature = temperature;
        out_of_bounds(res, &bad[..n]);
    }
}

unsafe extern "C" fn rc_eval(_handle: *mut c_void, inst: *mut c_void, model: *mut c_void, info: *mut OsdiSimInfo) -> u32 {
    unsafe {
        let (i, m, info) = (&mut *(inst as *mut RcInst), &*(model as *const RcModel), &*info);
        let x = |node: usize| *info.prev_solve.add(i.node_mapping[node] as usize);
        let v = x(0) - x(1);
        // the instance's own values, as compiled models read them
        let g = i.mfactor / i.r;
        let scale = i.mfactor * i.parts;
        let (cur, q, cap) = (g * v, scale * (m.c0 * v + m.q0), scale * m.c0);
        i.cur = cur;
        i.resist_residual = [cur, -cur];
        i.react_residual = [q, -q];
        i.jr = [g, -g, -g, g];
        i.jq = [cap, -cap, -cap, cap];
        0
    }
}

unsafe extern "C" fn rc_load_noise(inst: *mut c_void, model: *mut c_void, freq: f64, dens: *mut f64) {
    unsafe {
        let (i, m) = (&*(inst as *const RcInst), &*(model as *const RcModel));
        *dens = 4.0 * BOLTZMANN * i.temperature * i.mfactor / i.r;
        // of each of the devices in parallel, with the sign of the current
        let one = (i.cur / i.mfactor).abs();
        let flicker = if m.kf > 0.0 { i.mfactor * m.kf * one.powf(m.af) / freq } else { 0.0 };
        *dens.add(1) = if i.cur < 0.0 { -flicker } else { flicker };
    }
}

loads!(RcInst, RC_ENTRIES, 2, 0, rc);

const fn rc_descriptor(name: &'static core::ffi::CStr, params: &'static Shared<[OsdiParamOpvar; 7]>) -> OsdiDescriptor {
    OsdiDescriptor {
        name: name.as_ptr(),
        num_nodes: 2,
        num_terminals: 2,
        nodes: &RC_NODES.0 as *const [OsdiNode; 2] as *const OsdiNode,
        num_jacobian_entries: 4,
        jacobian_entries: &RC_JACOBIAN.0 as *const [OsdiJacobianEntry; 4] as *const OsdiJacobianEntry,
        num_collapsible: 0,
        collapsible: core::ptr::null(),
        collapsed_offset: 0,
        noise_sources: &RC_NOISE.0 as *const [OsdiNoiseSource; 2] as *const OsdiNoiseSource,
        num_noise_src: 2,
        num_params: 7,
        num_instance_params: 3,
        num_opvars: 0,
        param_opvar: &params.0 as *const [OsdiParamOpvar; 7] as *const OsdiParamOpvar,
        node_mapping_offset: offset_of!(RcInst, node_mapping) as u32,
        jacobian_ptr_resist_offset: offset_of!(RcInst, jacobian_ptr_resist) as u32,
        num_states: 0,
        state_idx_off: NONE,
        bound_step_offset: NONE,
        instance_size: size_of::<RcInst>() as u32,
        model_size: size_of::<RcModel>() as u32,
        access: rc_access,
        setup_model: rc_setup_model,
        setup_instance: rc_setup_instance,
        eval: rc_eval,
        load_noise: rc_load_noise,
        load_residual_resist: rc::residual_resist,
        load_residual_react: rc::residual_react,
        load_limit_rhs_resist: rc::limit_rhs_resist,
        load_limit_rhs_react: rc::limit_rhs_react,
        load_spice_rhs_dc: rc::spice_rhs_dc,
        load_spice_rhs_tran: rc::spice_rhs_tran,
        load_jacobian_resist: rc::jacobian_resist,
        load_jacobian_react: rc::jacobian_react,
        load_jacobian_tran: rc::jacobian_tran,
    }
}
