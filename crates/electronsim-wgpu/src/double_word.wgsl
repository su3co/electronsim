// The device kernels of electronsim for a GPU without double precision
// (Metal): the replay of `kernels.wgsl` in double-word arithmetic, a number
// being the unevaluated sum of two f32 (about 47 bits). `factor` fills and
// factors the matrix of one system per invocation, `solve` substitutes one
// right-hand side per invocation. What they give is an approximate
// solution: the host (`double_word.rs`) forms the residual in double
// precision, sends it back as the next right-hand side, and accepts a
// solution only when that residual is at the rounding level of double
// precision.
//
// Sums and products are error-free transformations (Dekker 1971, Knuth's
// TwoSum, the product with a fused multiply-add or in halves), put together as in
// Joldes, Muller, Popescu, "Tight and rigorous error bounds for basic
// building blocks of double-word arithmetic", ACM TOMS 44 (2017). They hold
// only if the compiler evaluates them as written, and shader compilers do
// not promise that: Metal's reassociates by default, Mesa's may. `keep`
// passes a number through an integer operation with a value the compiler
// does not know, so no rewriting crosses it.

struct Params {
    // systems of this dispatch, invocations per row of workgroups
    count: u32,
    row: u32,
    // the first system of the chunk; systems of the chunk (the stride of `work`)
    first: u32,
    stride: u32,
    // unknowns, matrix entries, slots of the factorisation, frequencies
    n: u32,
    nnz: u32,
    nslots: u32,
    nfreq: u32,
    // zero, which the compiler does not know
    zero: u32,
}
var<immediate> p: Params;

// A complex number is a vec4: the high words (re, im), then the low words.

// the program: a head of fourteen offsets, then the arrays they point to (as in `kernels.wgsl`)
@group(0) @binding(0) var<storage, read> prog: array<u32>;
// per sample and matrix entry: the conductance and the capacitance (g, c high; g, c low)
@group(0) @binding(1) var<storage, read> gc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> omega: array<vec2<f32>>;
// the systems of the chunk that `solve` is to work on
@group(0) @binding(3) var<storage, read> which: array<u32>;
// per system: the right-hand side
@group(0) @binding(4) var<storage, read> rhs: array<vec4<f32>>;
// the slots of the factorisation, then two vectors of unknowns, the systems interleaved
@group(0) @binding(5) var<storage, read_write> work: array<vec4<f32>>;
// per system: every unknown
@group(0) @binding(6) var<storage, read_write> out: array<vec4<f32>>;
// per system: 0 factored, 1 a recorded pivot did not hold
@group(0) @binding(7) var<storage, read_write> status: array<u32>;

// a pivot this far below its row and column is a failed refactorisation (REFACTOR_TOL of the CPU)
const TOL: f32 = 1e-11;

fn keep(x: vec2<f32>) -> vec2<f32> {
    return bitcast<vec2<f32>>(bitcast<vec2<u32>>(x) ^ vec2(p.zero));
}

// a + b exactly: the rounded sum and what rounding left behind
fn two_sum(a: vec2<f32>, b: vec2<f32>) -> vec4<f32> {
    let s = keep(a + b);
    let bb = keep(s - a);
    let aa = keep(s - bb);
    return vec4(s, keep(a - aa) + keep(b - bb));
}

// a * b exactly, by one of the two functions below. Not every driver's `fma` rounds once: WGSL and Vulkan allow a
// product and a sum. The host tries `fused` first and takes `split` where that does not keep the arithmetic.
fn two_prod(a: vec2<f32>, b: vec2<f32>) -> vec4<f32> {
    return PRODUCT(a, b);
}
fn fused(a: vec2<f32>, b: vec2<f32>) -> vec4<f32> {
    let h = keep(a * b);
    return vec4(h, fma(a, b, -h));
}
// the factors cut into halves of 12 bits, whose products are exact (Dekker)
fn split(a: vec2<f32>, b: vec2<f32>) -> vec4<f32> {
    let h = keep(a * b);
    let ca = keep(4097.0 * a);
    let cb = keep(4097.0 * b);
    let ah = keep(ca - keep(ca - a));
    let bh = keep(cb - keep(cb - b));
    let al = keep(a - ah);
    let bl = keep(b - bh);
    let e = keep(keep(ah * bh) - h);
    return vec4(h, keep(keep(keep(e + keep(ah * bl)) + keep(al * bh)) + keep(al * bl)));
}

// the two real products of the high words of a complex product, and the
// products of a high with a low word: a b = (ar br - ai bi, ar bi + ai br)
const SIGN = vec2<f32>(-1.0, 1.0);

// a b
fn mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let q = two_prod(a.xx, b.xy);
    let r = two_prod(SIGN * a.yy, b.yx);
    let s = two_sum(q.xy, r.xy);
    let cross = (a.xx * b.zw + a.zz * b.xy) + SIGN * (a.yy * b.wz + a.ww * b.yx);
    return two_sum(s.xy, keep(s.zw + ((q.zw + r.zw) + cross)));
}

// d - a b
fn sub_mul(d: vec4<f32>, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let q = two_prod(-a.xx, b.xy);
    let r = two_prod(-SIGN * a.yy, b.yx);
    let s = two_sum(d.xy, q.xy);
    let t = two_sum(s.xy, r.xy);
    let cross = (a.xx * b.zw + a.zz * b.xy) + SIGN * (a.yy * b.wz + a.ww * b.yx);
    return two_sum(t.xy, keep((d.zw + (s.zw + t.zw)) + ((q.zw + r.zw) - cross)));
}

fn size(a: vec4<f32>) -> f32 {
    return max(abs(a.x), abs(a.y));
}

// 1 / a, of a brought near one by a power of two first
fn inverse(a0: vec4<f32>) -> vec4<f32> {
    let exponent = bitcast<u32>(size(a0)) & 0x7f800000u;
    let f = bitcast<f32>(0x7f000000u - exponent);
    let a = a0 * f;
    // |a|^2
    let q = two_prod(a.xy, a.xy);
    let s = two_sum(q.xx, q.yy);
    let d = two_sum(s.xx, keep(s.zz + ((q.zz + q.ww) + 2.0 * (a.xx * a.zz + a.yy * a.ww))));
    // its reciprocal: one Newton step on the quotient in single precision
    let t = keep(1.0 / d.xx);
    let u = two_prod(-t, d.xx);
    let e = (keep(1.0 + u.xy) + u.zw) - t * d.zz;
    let r = two_sum(t, keep(t * e));
    // conj(a) r
    let c = vec4(a.x, -a.y, a.z, -a.w);
    let m = two_prod(c.xy, r.xy);
    return two_sum(m.xy, keep(m.zw + (c.xy * r.zw + c.zw * r.xy))) * f;
}

@compute @workgroup_size(64)
fn factor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * p.row;
    if (item >= p.count) {
        return;
    }
    let s = p.first + item;
    let g0 = s / p.nfreq * p.nnz;
    let w = omega[s % p.nfreq];
    let st = p.stride;
    let pslot = prog[2];
    let lstart = prog[3];
    let lslot = prog[4];
    let ustart = prog[6];
    let uslot = prog[7];
    let tstart = prog[9];
    let tslot = prog[10];

    // the matrix, and zeros in the fill-in
    for (var e = 0u; e < p.nnz; e++) {
        let a = gc[g0 + e];
        let c = two_prod(w.xx, a.yy);
        let wc = two_sum(c.xx, keep(c.zz + (w.xx * a.ww + w.yy * a.yy)));
        work[st * e + item] = vec4(a.x, wc.x, a.z, wc.z);
    }
    for (var e = p.nnz; e < p.nslots; e++) {
        work[st * e + item] = vec4(0.0);
    }
    // the factorisation: the recorded pivots, no search; the reciprocal of a pivot takes its place
    var failed = 0u;
    for (var k = 0u; k < p.n; k++) {
        let ps = st * prog[pslot + k] + item;
        let pivot = work[ps];
        let u0 = prog[ustart + k];
        let u1 = prog[ustart + k + 1u];
        let l0 = prog[lstart + k];
        let l1 = prog[lstart + k + 1u];
        var big = 0.0;
        for (var u = u0; u < u1; u++) {
            big = max(big, size(work[st * prog[uslot + u] + item]));
        }
        for (var l = l0; l < l1; l++) {
            big = max(big, size(work[st * prog[lslot + l] + item]));
        }
        let small = size(pivot);
        if (!(small > TOL * big) || small == 0.0) {
            failed = 1u;
            break;
        }
        let inv = inverse(pivot);
        work[ps] = inv;
        let nu = u1 - u0;
        var t = prog[tstart + k];
        for (var l = l0; l < l1; l++) {
            let q = st * prog[lslot + l] + item;
            let m = mul(work[q], inv);
            work[q] = m;
            for (var u = 0u; u < nu; u++) {
                let d = st * prog[tslot + t + u] + item;
                work[d] = sub_mul(work[d], m, work[st * prog[uslot + u0 + u] + item]);
            }
            t += nu;
        }
    }
    status[item] = failed;
}

@compute @workgroup_size(64)
fn solve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let job = gid.x + gid.y * p.row;
    if (job >= p.count) {
        return;
    }
    let item = which[job];
    if (status[item] != 0u) {
        return;
    }
    let st = p.stride;
    let n = p.n;
    let y = st * p.nslots + item;
    let x = st * (p.nslots + n) + item;
    let prow = prog[0];
    let pcol = prog[1];
    let pslot = prog[2];
    let lstart = prog[3];
    let lslot = prog[4];
    let lrow = prog[5];
    let ustart = prog[6];
    let uslot = prog[7];
    let ucol = prog[8];
    for (var i = 0u; i < n; i++) {
        work[y + st * i] = rhs[item * n + i];
    }
    for (var k = 0u; k < n; k++) {
        let b = work[y + st * prog[prow + k]];
        for (var l = prog[lstart + k]; l < prog[lstart + k + 1u]; l++) {
            let d = y + st * prog[lrow + l];
            work[d] = sub_mul(work[d], work[st * prog[lslot + l] + item], b);
        }
    }
    for (var kk = 0u; kk < n; kk++) {
        let k = n - 1u - kk;
        var s = work[y + st * prog[prow + k]];
        for (var u = prog[ustart + k]; u < prog[ustart + k + 1u]; u++) {
            s = sub_mul(s, work[st * prog[uslot + u] + item], work[x + st * prog[ucol + u]]);
        }
        let v = mul(s, work[st * prog[pslot + k] + item]);
        work[x + st * prog[pcol + k]] = v;
        out[item * n + prog[pcol + k]] = v;
    }
}
