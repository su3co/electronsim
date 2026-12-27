// The device kernel of electronsim for wgpu (Vulkan): one small-signal
// system per invocation. System `s` of a batch is sample `s / nfreq` at
// frequency `s % nfreq`: the invocation fills its matrix `G + j w C`,
// replays the recorded factorisation on it (crates/electronsim-core,
// `sparse::Lu`: the same program the CPU replays), solves, refines the
// solution once with the residual of the matrix itself (`sparse::Lu::refine`)
// and writes the unknowns asked for. Double precision; complex numbers as
// (re, im).

struct Params {
    // systems in this dispatch, invocations per row of workgroups, the first system
    count: u32,
    row: u32,
    first: u32,
    // unknowns, matrix entries, slots of the factorisation, frequencies, unknowns to return
    n: u32,
    nnz: u32,
    nslots: u32,
    nfreq: u32,
    nsel: u32,
}
var<immediate> p: Params;

// the program: a head of fourteen offsets, then the arrays they point to
// (those of `sparse::Lu`, then the row and the column of every matrix entry)
@group(0) @binding(0) var<storage, read> prog: array<u32>;
// per sample: G then C, by matrix entry
@group(0) @binding(1) var<storage, read> gc: array<f64>;
// per sample: the right-hand side (re, im per unknown)
@group(0) @binding(2) var<storage, read> rhs: array<f64>;
@group(0) @binding(3) var<storage, read> omega: array<f64>;
@group(0) @binding(4) var<storage, read> sel: array<u32>;
// per system of the dispatch: the slots, then three vectors of unknowns (re, im each)
@group(0) @binding(5) var<storage, read_write> work: array<f64>;
// per system: the unknowns asked for (re, im)
@group(0) @binding(6) var<storage, read_write> out: array<f64>;
// per system: 0 solved, 1 a recorded pivot did not hold
@group(0) @binding(7) var<storage, read_write> status: array<u32>;

// a pivot this far below its row and column is a failed refactorisation (REFACTOR_TOL of the CPU, squared)
const TOL2: f64 = 1e-22lf;

// Forward and backward substitution with the factors at `v`: the right-hand
// side at `y` (overwritten) gives the solution at `x`.
fn substitute(v: u32, y: u32, x: u32) {
    let n = p.n;
    let prow = prog[0];
    let pcol = prog[1];
    let pslot = prog[2];
    let lstart = prog[3];
    let lslot = prog[4];
    let lrow = prog[5];
    let ustart = prog[6];
    let uslot = prog[7];
    let ucol = prog[8];
    for (var k = 0u; k < n; k++) {
        let r = y + 2u * prog[prow + k];
        let br = work[r];
        let bi = work[r + 1u];
        for (var l = prog[lstart + k]; l < prog[lstart + k + 1u]; l++) {
            let q = v + 2u * prog[lslot + l];
            let d = y + 2u * prog[lrow + l];
            work[d] -= work[q] * br - work[q + 1u] * bi;
            work[d + 1u] -= work[q] * bi + work[q + 1u] * br;
        }
    }
    for (var kk = 0u; kk < n; kk++) {
        let k = n - 1u - kk;
        let r = y + 2u * prog[prow + k];
        var sr = work[r];
        var si = work[r + 1u];
        for (var u = prog[ustart + k]; u < prog[ustart + k + 1u]; u++) {
            let q = v + 2u * prog[uslot + u];
            let c = x + 2u * prog[ucol + u];
            sr -= work[q] * work[c] - work[q + 1u] * work[c + 1u];
            si -= work[q] * work[c + 1u] + work[q + 1u] * work[c];
        }
        let ps = v + 2u * prog[pslot + k];
        let pr = work[ps];
        let pi = work[ps + 1u];
        let pm = pr * pr + pi * pi;
        let d = x + 2u * prog[pcol + k];
        work[d] = (sr * pr + si * pi) / pm;
        work[d + 1u] = (si * pr - sr * pi) / pm;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * p.row;
    if (item >= p.count) {
        return;
    }
    let s = p.first + item;
    let sample = s / p.nfreq;
    let w = omega[s % p.nfreq];
    let n = p.n;
    // where this system keeps its numbers
    let v = item * (p.nslots + 3u * n) * 2u;
    let y = v + p.nslots * 2u;
    let x = y + n * 2u;
    let dx = x + n * 2u;
    let pslot = prog[2];
    let lstart = prog[3];
    let lslot = prog[4];
    let ustart = prog[6];
    let uslot = prog[7];
    let tstart = prog[9];
    let tslot = prog[10];
    let erow = prog[11];
    let ecol = prog[12];

    // the matrix, and zeros in the fill-in
    let g0 = sample * p.nnz * 2u;
    for (var e = 0u; e < p.nnz; e++) {
        work[v + 2u * e] = gc[g0 + e];
        work[v + 2u * e + 1u] = w * gc[g0 + p.nnz + e];
    }
    for (var e = p.nnz; e < p.nslots; e++) {
        work[v + 2u * e] = 0.0lf;
        work[v + 2u * e + 1u] = 0.0lf;
    }
    // the factorisation: the recorded pivots, no search
    var failed = 0u;
    for (var k = 0u; k < n; k++) {
        let ps = v + 2u * prog[pslot + k];
        let pr = work[ps];
        let pi = work[ps + 1u];
        let pm = pr * pr + pi * pi;
        let u0 = prog[ustart + k];
        let u1 = prog[ustart + k + 1u];
        let l0 = prog[lstart + k];
        let l1 = prog[lstart + k + 1u];
        var big = 0.0lf;
        for (var u = u0; u < u1; u++) {
            let q = v + 2u * prog[uslot + u];
            big = max(big, work[q] * work[q] + work[q + 1u] * work[q + 1u]);
        }
        for (var l = l0; l < l1; l++) {
            let q = v + 2u * prog[lslot + l];
            big = max(big, work[q] * work[q] + work[q + 1u] * work[q + 1u]);
        }
        if (!(pm > TOL2 * big) || pm == 0.0lf) {
            failed = 1u;
            break;
        }
        let nu = u1 - u0;
        var t = prog[tstart + k];
        for (var l = l0; l < l1; l++) {
            let q = v + 2u * prog[lslot + l];
            // m = entry / pivot
            let ar = work[q];
            let ai = work[q + 1u];
            let mr = (ar * pr + ai * pi) / pm;
            let mi = (ai * pr - ar * pi) / pm;
            work[q] = mr;
            work[q + 1u] = mi;
            for (var u = 0u; u < nu; u++) {
                let a = v + 2u * prog[uslot + u0 + u];
                let d = v + 2u * prog[tslot + t + u];
                work[d] -= mr * work[a] - mi * work[a + 1u];
                work[d + 1u] -= mr * work[a + 1u] + mi * work[a];
            }
            t += nu;
        }
    }
    status[item] = failed;
    if (failed != 0u) {
        return;
    }
    // the solution of a copy of the right-hand side
    let b0 = sample * n * 2u;
    for (var i = 0u; i < 2u * n; i++) {
        work[y + i] = rhs[b0 + i];
    }
    substitute(v, y, x);
    // one step of refinement: the residual of the matrix itself, solved and added
    for (var i = 0u; i < 2u * n; i++) {
        work[y + i] = rhs[b0 + i];
    }
    for (var e = 0u; e < p.nnz; e++) {
        let ar = gc[g0 + e];
        let ai = w * gc[g0 + p.nnz + e];
        let r = y + 2u * prog[erow + e];
        let c = x + 2u * prog[ecol + e];
        work[r] -= ar * work[c] - ai * work[c + 1u];
        work[r + 1u] -= ar * work[c + 1u] + ai * work[c];
    }
    substitute(v, y, dx);
    for (var i = 0u; i < p.nsel; i++) {
        let c = 2u * sel[i];
        out[(item * p.nsel + i) * 2u] = work[x + c] + work[dx + c];
        out[(item * p.nsel + i) * 2u + 1u] = work[x + c + 1u] + work[dx + c + 1u];
    }
}
