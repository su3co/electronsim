//! Device kernels of the device simulator's volume solve for CUDA, in double
//! precision: band factors of spatial patches and of the coarse matrix,
//! multifrontal factors of a direct solve, and restarted GMRES whose
//! vectors, Hessenberg matrix, rotations and convergence decisions stay on
//! the device. `crates/electronsim-wgpu/src/volume/volume.wgsl` is the same
//! set of kernels for Vulkan; `electronsim_core::volume` plans what both
//! read (`idx`: the topology words of a `Layout`).
//!
//! Every kernel takes the same arguments: the buffers
//!
//! * `idx`: topology, `coeff`: the matrix entries, `lu`: the factors,
//! * `v`: b, x, A q (or b - A x), the preconditioned work vector, the coarse
//!   right-hand side and solution (and the frontal work vectors),
//! * `q`: the Arnoldi basis, `h`: the Hessenberg matrix and the small state
//!   of the iteration, `ctl`: the status word (0 running, 1 converged,
//!   2 a zero or non-finite pivot, 3 breakdown),
//!
//! and eight numbers (`n` rows, `patches`, `fields`, `entries`, then `k`,
//! `first`, `last`, `mode`, whose meaning each kernel states). All fine
//! vectors use patch order. One block owns a patch during elimination and
//! substitution. A second band holds the Galerkin coarse matrix.
//!
//! The eight numbers are 64 bits wide, the width of the slots the host fills.
//! As `u32` they made the compiler of CUDA 13.0, which the drivers of the 580
//! series also carry, add `v + 32 n` in 32 bits on Blackwell (sm_120, sm_121):
//! `lift`, `restrict_rhs` and `front_substitute` then used an address without
//! its upper half (error 700 on a GB10). The compiler of CUDA 13.4 does not.
//!
//! Every launch gets 9216 bytes of dynamic shared memory: a window of 1024
//! numbers and 128 partial sums, or two tiles of 256.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{DynamicSharedArray, kernel, thread};
use cuda_host::cuda_module;

// where the small state of GMRES lives in `h`
const CS: usize = 1056;
const SN: usize = 1088;
const BETA: usize = 1120;
const Y: usize = 1153;
const REF: usize = 1185;
const TOTAL: usize = 1186;
const DOT: usize = 1187;
const UPDATED: usize = 1219;
const NORM: usize = 1220;
const PART: usize = 1221;
/// Side of a tile of the band and frontal updates.
const TILE: usize = 16;
/// An index that names nothing.
const NONE: usize = 0xffff_ffff;
/// Where the partial sums start in shared memory, after the window.
const SUMS: usize = 1024;
/// Where the second tile starts in shared memory.
const RIGHT: usize = 256;

/// The buffers and numbers of a launch.
#[derive(Clone, Copy)]
struct P {
    idx: *const u32,
    coeff: *const f64,
    lu: *mut f64,
    v: *mut f64,
    q: *mut f64,
    h: *mut f64,
    ctl: *mut u32,
    n: usize,
    patches: usize,
    fields: usize,
    entries: usize,
    k: usize,
    first: usize,
    last: usize,
    mode: usize,
}

#[inline(always)]
fn params(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) -> P {
    P { idx, coeff, lu, v, q, h, ctl, n: n as usize, patches: patches as usize, fields: fields as usize, entries: entries as usize, k: k as usize, first: first as usize, last: last as usize, mode: mode as usize }
}

/// Word `i` of the topology.
#[inline(always)]
unsafe fn ix(p: &P, i: usize) -> usize {
    unsafe { *p.idx.add(i) as usize }
}
/// Word `i` of the descriptor of band `b`: start in the vectors, size, bandwidth, base in the factors.
#[inline(always)]
unsafe fn desc(p: &P, b: usize, i: usize) -> usize {
    unsafe { ix(p, ix(p, 2) + 4 * b + i) }
}
#[inline(always)]
unsafe fn stopped(p: &P) -> bool {
    unsafe { core::ptr::read_volatile(p.ctl) != 0 }
}
#[inline(always)]
unsafe fn stop(p: &P, code: u32) {
    unsafe { core::ptr::write_volatile(p.ctl, code) }
}
#[inline(always)]
fn bad(x: f64) -> bool {
    !(x.abs() <= f64::MAX)
}
#[inline(always)]
unsafe fn lu(p: &P, i: usize) -> f64 {
    unsafe { *p.lu.add(i) }
}
#[inline(always)]
unsafe fn set_lu(p: &P, i: usize, x: f64) {
    unsafe { *p.lu.add(i) = x }
}
#[inline(always)]
unsafe fn v(p: &P, i: usize) -> f64 {
    unsafe { *p.v.add(i) }
}
#[inline(always)]
unsafe fn set_v(p: &P, i: usize, x: f64) {
    unsafe { *p.v.add(i) = x }
}
#[inline(always)]
unsafe fn q(p: &P, i: usize) -> f64 {
    unsafe { *p.q.add(i) }
}
#[inline(always)]
unsafe fn h(p: &P, i: usize) -> f64 {
    unsafe { *p.h.add(i) }
}
#[inline(always)]
unsafe fn set_h(p: &P, i: usize, x: f64) {
    unsafe { *p.h.add(i) = x }
}
#[inline(always)]
fn min(a: usize, b: usize) -> usize {
    if a < b { a } else { b }
}
#[inline(always)]
fn max(a: usize, b: usize) -> usize {
    if a > b { a } else { b }
}
/// Thread of the block, counting rows first in a two-dimensional block.
#[inline(always)]
fn lane() -> usize {
    thread::threadIdx_x() as usize
}
#[inline(always)]
fn block() -> usize {
    thread::blockIdx_x() as usize
}
/// Item of a one-dimensional launch.
#[inline(always)]
fn item() -> usize {
    block() * thread::blockDim_x() as usize + lane()
}
/// The shared memory of the block.
#[inline(always)]
fn shared() -> *mut f64 {
    DynamicSharedArray::<f64>::get()
}

/// The sum over the 128 threads of a block of each thread's `x`, in the
/// partial sums of shared memory.
#[inline(always)]
unsafe fn reduce_sum(x: f64, lane: usize) -> f64 {
    unsafe {
        let sums = shared().add(SUMS);
        *sums.add(lane) = x;
        thread::sync_threads();
        let mut half = 64usize;
        while half > 0 {
            if lane < half {
                *sums.add(lane) += *sums.add(lane + half);
            }
            thread::sync_threads();
            half /= 2;
        }
        let acc = *sums;
        thread::sync_threads();
        acc
    }
}

/// The vector GMRES orthogonalises: the patch solution with the coarse
/// correction (`mode` 0), or the work vector as it is.
#[inline(always)]
unsafe fn work_value(p: &P, i: usize) -> f64 {
    unsafe {
        if p.mode == 0 {
            return v(p, 3 * p.n + i) + v(p, 4 * p.n + ix(p, ix(p, 4) + i));
        }
        v(p, 3 * p.n + i)
    }
}

// A direct volume matrix is one long band. Eliminate a diagonal tile, solve
// its two adjacent panels, then update the trailing band with many blocks.
// Tile x indexes a row, the contiguous direction in storage.
#[inline(always)]
fn band_slot(row: usize, col: usize, size: usize, bw: usize) -> usize {
    if row >= size || col >= size || max(row, col) - min(row, col) > bw {
        return NONE;
    }
    col * (2 * bw + 1) + bw + row - col
}
#[inline(always)]
unsafe fn band_value(p: &P, row: usize, col: usize, size: usize, bw: usize) -> f64 {
    let slot = band_slot(row, col, size, bw);
    if slot == NONE {
        return 0.0;
    }
    unsafe { lu(p, slot) }
}

/// Apply a diagonal inverse in parallel, then update its adjacent band.
/// Reverse substitution pads the last tile at the high end of the matrix;
/// the same 512-entry ranges can therefore be used in both directions.
#[inline(always)]
unsafe fn block_substitution(p: &P, lane: usize, size: usize, bw: usize, base: usize, vecbase: usize) {
    unsafe {
        let window = shared();
        let stride = 2 * bw + 1;
        let reverse = p.k == 1;
        let pad = if reverse { (16 - size % 16) % 16 } else { 0 };
        let stop = size + pad;
        let end = min(p.last, stop);
        let limit = min(stop, end + bw);
        let mut t = p.first + lane;
        while t < limit {
            if t >= pad {
                *window.add(t - p.first) = v(p, vecbase + if reverse { stop - 1 - t } else { t });
            }
            t += 64;
        }
        thread::sync_threads();
        let mut blk = p.first;
        while blk < end {
            let low = max(blk, pad);
            let high = min(blk + 16, stop);
            let t = low + lane;
            let mut x = 0.0f64;
            if t < high {
                let i = if reverse { stop - 1 - t } else { t };
                let mut j = low;
                while j <= t {
                    let c = if reverse { stop - 1 - j } else { j };
                    let a = if !reverse && t == j { 1.0 } else { lu(p, base + c * stride + bw + i - c) };
                    x += a * *window.add(j - p.first);
                    j += 1;
                }
            }
            thread::sync_threads();
            if t < high {
                *window.add(t - p.first) = x;
            }
            thread::sync_threads();
            let mut row = high + lane;
            let rows = min(limit, high + bw);
            while row < rows {
                let i = if reverse { stop - 1 - row } else { row };
                let mut y = *window.add(row - p.first);
                let mut j = max(low, row - min(row, bw));
                while j < high {
                    let c = if reverse { stop - 1 - j } else { j };
                    y -= lu(p, base + c * stride + bw + i - c) * *window.add(j - p.first);
                    j += 1;
                }
                *window.add(row - p.first) = y;
                row += 64;
            }
            thread::sync_threads();
            blk += 16;
        }
        let mut t = p.first + lane;
        while t < limit {
            if t >= pad {
                set_v(p, vecbase + if reverse { stop - 1 - t } else { t }, *window.add(t - p.first));
            }
            t += 64;
        }
    }
}

/// Where the eight words of front `id` start.
#[inline(always)]
unsafe fn front_desc(p: &P, id: usize) -> usize {
    unsafe { ix(p, 7) + 8 * id }
}
// A front of at most 32 rows is factored in shared memory.
#[inline(always)]
unsafe fn front_read(p: &P, base: usize, size: usize, slot: usize) -> f64 {
    unsafe { if size <= 32 { *shared().add(slot) } else { lu(p, base + slot) } }
}
#[inline(always)]
unsafe fn front_write(p: &P, base: usize, size: usize, slot: usize, x: f64) {
    unsafe {
        if size <= 32 {
            *shared().add(slot) = x;
        } else {
            set_lu(p, base + slot, x);
        }
    }
}

/// One block factors the diagonal (at most 16 pivots) in shared memory.
/// Each remaining row of L and column of U then solves independently
/// against that tile, reading and writing each global panel entry once.
#[inline(always)]
unsafe fn front_panels(p: &P, base: usize, size: usize, w: usize, lane: usize) {
    unsafe {
        let window = shared();
        let mut i = lane;
        while i < w * w {
            *window.add(i) = lu(p, base + (i / w) * size + i % w);
            i += 128;
        }
        thread::sync_threads();
        let mut k = 0usize;
        while k < w {
            let pivot = *window.add(k * w + k);
            if lane == 0 && (bad(pivot) || pivot == 0.0) {
                stop(p, 2);
            }
            let tail = w - k - 1;
            if lane < tail {
                *window.add(k * w + k + 1 + lane) /= pivot;
            }
            thread::sync_threads();
            let mut t = lane;
            while t < tail * tail {
                let (r, c) = (k + 1 + t % tail, k + 1 + t / tail);
                *window.add(c * w + r) -= *window.add(k * w + r) * *window.add(c * w + k);
                t += 128;
            }
            thread::sync_threads();
            k += 1;
        }
        let mut i = lane;
        while i < w * w {
            set_lu(p, base + (i / w) * size + i % w, *window.add(i));
            i += 128;
        }
        let mut r = w + lane;
        while r < size {
            let mut lower = [0.0f64; 16];
            let mut upper = [0.0f64; 16];
            let mut k = 0usize;
            while k < w {
                let mut a = lu(p, base + k * size + r);
                let mut b = lu(p, base + r * size + k);
                let mut j = 0usize;
                while j < k {
                    a -= lower[j] * *window.add(k * w + j);
                    b -= *window.add(j * w + k) * upper[j];
                    j += 1;
                }
                lower[k] = a / *window.add(k * w + k);
                upper[k] = b;
                set_lu(p, base + k * size + r, lower[k]);
                set_lu(p, base + r * size + k, b);
                k += 1;
            }
            r += 128;
        }
    }
}

// Use shared memory for the update vector whenever this front fits. Only
// the forward solution and its Schur right-hand side leave the block.
#[inline(always)]
unsafe fn rhs_get(p: &P, local: bool, base: usize, i: usize) -> f64 {
    unsafe { if local { *shared().add(i) } else { v(p, base + i) } }
}
#[inline(always)]
unsafe fn rhs_set(p: &P, local: bool, base: usize, i: usize, x: f64) {
    unsafe {
        if local {
            *shared().add(i) = x;
        } else {
            set_v(p, base + i, x);
        }
    }
}

/// The forward solve of front `d` (the words at `d`) for the right-hand
/// side at `rhs_base`, by the `lanes` threads of a block.
#[inline(always)]
unsafe fn front_forward(p: &P, d: usize, rhs_base: usize, lane: usize, lanes: usize) {
    unsafe {
        let window = shared();
        let (base, size, w) = (ix(p, d), ix(p, d + 1), ix(p, d + 2));
        let first = ix(p, d + 3);
        let work = rhs_base + 4 * p.n + ix(p, d + 7);
        let fits = size <= 1024;
        let kids = ix(p, d + 5);
        let nkids = ix(p, d + 6);
        if size >= 64 && fits {
            // The assembly map gives each parent row its position in every
            // child. One lane owns the sum, including for overlapping children.
            let mut row = lane;
            while row < size {
                let mut x = 0.0f64;
                if row < w {
                    x = v(p, rhs_base + p.n + first + row);
                }
                let mut k = 0usize;
                while k < nkids {
                    let child = front_desc(p, ix(p, kids + 2 * k));
                    let cs = ix(p, child + 1);
                    let map = ix(p, kids + 2 * k + 1) + cs - ix(p, child + 2);
                    let i = ix(p, map + row);
                    if i < cs {
                        x += v(p, rhs_base + 4 * p.n + ix(p, child + 7) + i);
                    }
                    k += 1;
                }
                *window.add(row) = x;
                row += lanes;
            }
            thread::sync_threads();
            let mut k = 0usize;
            while k < w {
                if lane > k && lane < w {
                    *window.add(lane) -= lu(p, base + k * size + lane) * *window.add(k);
                }
                thread::sync_threads();
                k += 1;
            }
            let mut row = lane;
            while row < size {
                let mut x = *window.add(row);
                if row >= w {
                    let mut k = 0usize;
                    while k < w {
                        x -= lu(p, base + k * size + row) * *window.add(k);
                        k += 1;
                    }
                }
                set_v(p, work + row, x);
                row += lanes;
            }
            return;
        }
        let mut i = lane;
        while i < size {
            let mut x = 0.0f64;
            if i < w {
                x = v(p, rhs_base + p.n + first + i);
            }
            rhs_set(p, fits, work, i, x);
            i += lanes;
        }
        thread::sync_threads();
        let mut kid = 0usize;
        while kid < nkids {
            let child = front_desc(p, ix(p, kids + 2 * kid));
            let map = ix(p, kids + 2 * kid + 1);
            let cw = ix(p, child + 2);
            let tail = ix(p, child + 1) - cw;
            let child_work = rhs_base + 4 * p.n + ix(p, child + 7) + cw;
            let mut i = lane;
            while i < tail {
                let row = ix(p, map + i);
                rhs_set(p, fits, work, row, rhs_get(p, fits, work, row) + v(p, child_work + i));
                i += lanes;
            }
            thread::sync_threads();
            kid += 1;
        }
        let mut k = 0usize;
        while k < w {
            let x = rhs_get(p, fits, work, k);
            let mut i = k + 1 + lane;
            while i < size {
                rhs_set(p, fits, work, i, rhs_get(p, fits, work, i) - lu(p, base + k * size + i) * x);
                i += lanes;
            }
            thread::sync_threads();
            k += 1;
        }
        if fits {
            let mut i = lane;
            while i < size {
                set_v(p, work + i, *window.add(i));
                i += lanes;
            }
        }
    }
}

#[cuda_module]
pub mod electronsim_volume {
    use super::*;

    /// The matrix entries into the factors, one thread per entry (blocks of 128).
    #[kernel]
    pub unsafe fn scatter(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let i = item();
        unsafe {
            if i < p.entries {
                let dest = ix(&p, ix(&p, 3) + i);
                if dest != NONE {
                    set_lu(&p, dest, *p.coeff.add(i));
                }
            }
        }
    }

    /// Pivots `first .. last` of every band, one block of 64 per band. A
    /// row owner updates the remaining band columns after eliminating `k`.
    #[kernel]
    pub unsafe fn factor(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (b, lane) = (block(), lane());
        unsafe {
            let (size, bw, base) = (desc(&p, b, 1), desc(&p, b, 2), desc(&p, b, 3));
            let stride = 2 * bw + 1;
            let end = min(p.last, size);
            let mut k = p.first;
            while k < end {
                let diag = base + k * stride + bw;
                let pivot = super::lu(&p, diag);
                if lane == 0 && (pivot == 0.0 || bad(pivot)) {
                    stop(&p, 2);
                }
                let rows = min(size, k + bw + 1);
                let cols = min(bw, size - 1 - k);
                let mut i = k + 1 + lane;
                while i < rows {
                    let slot = diag + i - k;
                    let m = super::lu(&p, slot) / pivot;
                    set_lu(&p, slot, m);
                    let mut j = 1usize;
                    while j <= cols {
                        let step = j * (stride - 1);
                        set_lu(&p, slot + step, super::lu(&p, slot + step) - m * super::lu(&p, diag + step));
                        j += 1;
                    }
                    i += 64;
                }
                thread::sync_threads();
                k += 1;
            }
        }
    }

    /// `A q_k`, or the residual `b - A x` when `k` is 32, one thread per row (blocks of 128).
    #[kernel]
    pub unsafe fn matvec(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let i = item();
        unsafe {
            if i >= p.n || stopped(&p) {
                return;
            }
            let mut a = 0.0f64;
            let mut s = ix(&p, ix(&p, 0) + i);
            let end = ix(&p, ix(&p, 0) + i + 1);
            let cols = ix(&p, 1);
            while s < end {
                let j = ix(&p, cols + s);
                a += *p.coeff.add(s) * if p.k == 32 { super::v(&p, p.n + j) } else { super::q(&p, p.k * p.n + j) };
                s += 1;
            }
            set_v(&p, 2 * p.n + i, if p.k == 32 { super::v(&p, i) - a } else { a });
        }
    }

    /// The coarse right-hand side: the sum of the residual over each field (blocks of 64).
    #[kernel]
    pub unsafe fn restrict_rhs(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let f = item();
        unsafe {
            if f >= p.fields || stopped(&p) {
                return;
            }
            let mut sum = 0.0f64;
            let mut j = ix(&p, ix(&p, 5) + f);
            let end = ix(&p, ix(&p, 5) + f + 1);
            let members = ix(&p, 6);
            while j < end {
                sum += super::v(&p, 2 * p.n + ix(&p, members + j));
                j += 1;
            }
            set_v(&p, 4 * p.n + f, sum);
        }
    }

    /// The right-hand side of the patches: the residual less the matrix
    /// times the lifted coarse solution (blocks of 128).
    #[kernel]
    pub unsafe fn lift(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let i = item();
        unsafe {
            if i >= p.n || stopped(&p) {
                return;
            }
            let mut sum = 0.0f64;
            let mut s = ix(&p, ix(&p, 0) + i);
            let end = ix(&p, ix(&p, 0) + i + 1);
            let (cols, field) = (ix(&p, 1), ix(&p, 4));
            while s < end {
                sum += *p.coeff.add(s) * super::v(&p, 4 * p.n + ix(&p, field + ix(&p, cols + s)));
                s += 1;
            }
            set_v(&p, 3 * p.n + i, super::v(&p, 2 * p.n + i) - sum);
        }
    }

    /// Rows `first .. last` of a triangular solve (`k` 0 forward, 1
    /// backward), one block of 64 per band. Modes: the patch work vector
    /// (0), the coarse vector (1) or the direct solve in x (2). The active
    /// triangular wavefront is brought into shared memory; nearby lanes
    /// fetch consecutive entries of a factor column. Longer bands use the
    /// same column ordering with global storage for the work vector.
    #[kernel]
    pub unsafe fn substitute(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        unsafe {
            let b = if p.mode == 1 { p.patches } else { block() };
            let (size, bw, base) = (desc(&p, b, 1), desc(&p, b, 2), desc(&p, b, 3));
            let stride = 2 * bw + 1;
            let vecbase = (if p.mode == 2 { p.n } else { 3 * p.n }) + desc(&p, b, 0);
            if stopped(&p) || p.first >= size {
                return;
            }
            if bw >= 15 && bw <= 512 && size >= 32 {
                block_substitution(&p, lane, size, bw, base, vecbase);
                return;
            }
            let window = shared();
            let end = min(p.last, size);
            let limit = end + min(size - end, bw);
            let fits_window = limit - p.first <= 1024;
            let reverse = p.k == 1;
            if fits_window {
                let mut t = p.first + lane;
                while t < limit {
                    *window.add(t - p.first) = super::v(&p, vecbase + if reverse { size - 1 - t } else { t });
                    t += 64;
                }
                thread::sync_threads();
            }
            let mut t = p.first;
            while t < end {
                let k = if reverse { size - 1 - t } else { t };
                let diag = base + k * stride + bw;
                let reach = min(bw, size - 1 - t);
                if fits_window {
                    if reverse && lane == 0 {
                        *window.add(t - p.first) /= super::lu(&p, diag);
                    }
                    thread::sync_threads();
                    let pivot = *window.add(t - p.first);
                    let mut d = lane + 1;
                    while d <= reach {
                        *window.add(t + d - p.first) -= pivot * super::lu(&p, if reverse { diag - d } else { diag + d });
                        d += 64;
                    }
                    thread::sync_threads();
                } else {
                    if reverse && lane == 0 {
                        set_v(&p, vecbase + k, super::v(&p, vecbase + k) / super::lu(&p, diag));
                    }
                    thread::sync_threads();
                    let pivot = super::v(&p, vecbase + k);
                    let mut d = lane + 1;
                    while d <= reach {
                        let i = if reverse { k - d } else { k + d };
                        set_v(&p, vecbase + i, super::v(&p, vecbase + i) - pivot * super::lu(&p, if reverse { diag - d } else { diag + d }));
                        d += 64;
                    }
                    thread::sync_threads();
                }
                t += 1;
            }
            if fits_window {
                let mut t = p.first + lane;
                while t < limit {
                    set_v(&p, vecbase + if reverse { size - 1 - t } else { t }, *window.add(t - p.first));
                    t += 64;
                }
            }
        }
    }

    /// The norm of the new vector, the Givens rotation of column `k` of the
    /// Hessenberg matrix and the convergence decision; for `k` 32 the norm
    /// of the residual at the start of restart `first`. One block of 128.
    /// A restart has at most 32 vectors. The dot and its following update
    /// stay on the device; the small Hessenberg matrix and rotations too.
    #[kernel]
    pub unsafe fn rotate(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        unsafe {
            if stopped(&p) {
                return;
            }
            let k = p.k;
            let mut ss = 0.0f64;
            let mut i = lane;
            while i < p.last {
                ss += super::h(&p, PART + 32 * p.last + i);
                i += 128;
            }
            let norm = reduce_sum(ss, lane).sqrt();
            if lane != 0 {
                return;
            }
            set_h(&p, NORM, norm);
            if k == 32 {
                set_h(&p, BETA, norm);
                if p.first == 0 {
                    set_h(&p, REF, norm);
                }
                if norm <= 2e-11 * super::h(&p, REF) {
                    stop(&p, 1);
                }
                if bad(norm) {
                    stop(&p, 3);
                }
                return;
            }
            let col = 33 * k;
            set_h(&p, col + k + 1, norm);
            let mut i = 0usize;
            while i < k {
                let (a, b) = (super::h(&p, col + i), super::h(&p, col + i + 1));
                let (c, s) = (super::h(&p, CS + i), super::h(&p, SN + i));
                set_h(&p, col + i, c * a + s * b);
                set_h(&p, col + i + 1, -s * a + c * b);
                i += 1;
            }
            let diagonal = super::h(&p, col + k);
            let scale = if diagonal.abs() > norm { diagonal.abs() } else { norm };
            let denom = scale * ((diagonal / scale) * (diagonal / scale) + (norm / scale) * (norm / scale)).sqrt();
            let (c, s) = (diagonal / denom, norm / denom);
            set_h(&p, col + k, denom);
            set_h(&p, CS + k, c);
            set_h(&p, SN + k, s);
            set_h(&p, BETA + k + 1, -s * super::h(&p, BETA + k));
            set_h(&p, BETA + k, super::h(&p, BETA + k) * c);
            set_h(&p, TOTAL, super::h(&p, TOTAL) + 1.0);
            let finished = super::h(&p, BETA + k + 1).abs() <= 2e-11 * super::h(&p, REF);
            if finished || k == 31 {
                set_h(&p, UPDATED, (1 + p.first * 33 + k) as f64);
                let mut j = k + 1;
                while j > 0 {
                    let i = j - 1;
                    let mut a = super::h(&p, BETA + i);
                    let mut l = i + 1;
                    while l <= k {
                        a -= super::h(&p, 33 * l + i) * super::h(&p, Y + l);
                        l += 1;
                    }
                    set_h(&p, Y + i, a / super::h(&p, 33 * i + i));
                    j -= 1;
                }
                if finished {
                    stop(&p, 1);
                }
            }
            if bad(denom) || denom == 0.0 || bad(super::h(&p, BETA + k + 1)) {
                stop(&p, 3);
            }
        }
    }

    /// Partial sums of the dots of the work vector with the columns
    /// `0 ..= k`: block `tile + last * column` (128 threads) sums its
    /// stride of the rows; `last` tiles per column. Two classical
    /// Gram-Schmidt passes; only the partial sums and the small Hessenberg
    /// column are shared between launches.
    #[kernel]
    pub unsafe fn partial_dot(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        let (tile, col) = (block() % p.last, block() / p.last);
        unsafe {
            if stopped(&p) || col > p.k {
                return;
            }
            let mut acc = 0.0f64;
            let mut i = 128 * tile + lane;
            while i < p.n {
                acc += super::q(&p, col * p.n + i) * work_value(&p, i);
                i += 128 * p.last;
            }
            let sum = reduce_sum(acc, lane);
            if lane == 0 {
                set_h(&p, PART + col * p.last + tile, sum);
            }
        }
    }

    /// The dot of column `block` from its `last` partial sums, into the
    /// Hessenberg column `k` (`mode` 0 sets it, 1 adds the second pass).
    #[kernel]
    pub unsafe fn finish_dot(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        let col = block();
        unsafe {
            if stopped(&p) || col > p.k {
                return;
            }
            let mut acc = 0.0f64;
            let mut i = lane;
            while i < p.last {
                acc += super::h(&p, PART + col * p.last + i);
                i += 128;
            }
            let sum = reduce_sum(acc, lane);
            if lane == 0 {
                set_h(&p, DOT + col, sum);
                let slot = 33 * p.k + col;
                set_h(&p, slot, if p.mode == 0 { sum } else { super::h(&p, slot) + sum });
            }
        }
    }

    /// The work vector less its components along the columns `0 ..= k`,
    /// and the partial sums of its squared norm (for `k` 32: the
    /// preconditioned residual and its norm). `last` blocks of 128.
    #[kernel]
    pub unsafe fn project(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        let tile = block();
        unsafe {
            if stopped(&p) {
                return;
            }
            let mut ss = 0.0f64;
            let mut i = 128 * tile + lane;
            while i < p.n {
                let mut x = work_value(&p, i);
                if p.k != 32 {
                    let mut j = 0usize;
                    while j <= p.k {
                        x -= super::h(&p, DOT + j) * super::q(&p, j * p.n + i);
                        j += 1;
                    }
                }
                set_v(&p, 3 * p.n + i, x);
                ss += x * x;
                i += 128 * p.last;
            }
            if p.k == 32 || p.mode == 1 {
                let sum = reduce_sum(ss, lane);
                if lane == 0 {
                    set_h(&p, PART + 32 * p.last + tile, sum);
                }
            }
        }
    }

    /// The normalised work vector as the next column of the basis, and the
    /// correction of the solution when column `k` of restart `first` ended
    /// the iteration. One thread per row (blocks of 128).
    #[kernel]
    pub unsafe fn publish_column(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let i = item();
        unsafe {
            let k = p.k;
            if i >= p.n {
                return;
            }
            // A convergence decision belongs to this column only. Later empty
            // columns in the final restart must not add the same correction twice.
            let update = super::h(&p, UPDATED) == (1 + p.first * 33 + k) as f64;
            if stopped(&p) && !update {
                return;
            }
            let column = if k == 32 { 0 } else { k + 1 };
            let norm = super::h(&p, NORM);
            *p.q.add(column * p.n + i) = if norm > 0.0 { super::v(&p, 3 * p.n + i) / norm } else { 0.0 };
            if update {
                let mut dx = 0.0f64;
                let mut j = 0usize;
                while j <= k {
                    dx += super::q(&p, j * p.n + i) * super::h(&p, Y + j);
                    j += 1;
                }
                set_v(&p, p.n + i, super::v(&p, p.n + i) + dx);
            }
        }
    }

    /// The diagonal tile of 16 pivots from row `first` of the direct band,
    /// one block of 16 x 16.
    #[kernel]
    pub unsafe fn diagonal_tile(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (r, c) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        unsafe {
            let left = shared();
            let size = p.n;
            let bw = desc(&p, 0, 2);
            let cell = r + TILE * c;
            let (i, j) = (p.first + r, p.first + c);
            *left.add(cell) = band_value(&p, i, j, size, bw);
            if i >= size && i == j {
                *left.add(cell) = 1.0;
            }
            thread::sync_threads();
            let mut k = 0usize;
            while k < TILE {
                let pivot = *left.add(k + TILE * k);
                if cell == 0 && (pivot == 0.0 || bad(pivot)) {
                    stop(&p, 2);
                }
                if c == k && r > k {
                    *left.add(cell) /= pivot;
                }
                thread::sync_threads();
                if r > k && c > k {
                    *left.add(cell) -= *left.add(r + TILE * k) * *left.add(k + TILE * c);
                }
                thread::sync_threads();
                k += 1;
            }
            let slot = band_slot(i, j, size, bw);
            if slot != NONE {
                set_lu(&p, slot, *left.add(cell));
            }
        }
    }

    /// The panels beside the diagonal tile at `first`: blocks `0 .. last`
    /// the upper ones, `last .. 2 last` the lower ones (16 x 16 each).
    #[kernel]
    pub unsafe fn panel_tiles(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (r, c) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let gid = block();
        unsafe {
            let left = shared();
            let right = left.add(RIGHT);
            let bw = desc(&p, 0, 2);
            let lower = gid >= p.last;
            let start = p.first + TILE * (1 + gid % p.last);
            let cell = r + TILE * c;
            let i = (if lower { start } else { p.first }) + r;
            let j = (if lower { p.first } else { start }) + c;
            *left.add(cell) = band_value(&p, p.first + r, p.first + c, p.n, bw);
            *right.add(cell) = band_value(&p, i, j, p.n, bw);
            thread::sync_threads();
            let mut k = 0usize;
            while k < TILE {
                if lower {
                    if c == k {
                        *right.add(cell) /= *left.add(k + TILE * k);
                    }
                    thread::sync_threads();
                    if c > k {
                        *right.add(cell) -= *right.add(r + TILE * k) * *left.add(k + TILE * c);
                    }
                } else if r > k {
                    *right.add(cell) -= *left.add(r + TILE * k) * *right.add(k + TILE * c);
                }
                thread::sync_threads();
                k += 1;
            }
            let slot = band_slot(i, j, p.n, bw);
            if slot != NONE {
                set_lu(&p, slot, *right.add(cell));
            }
        }
    }

    /// The trailing band less the product of the panels: block
    /// `row + last * column` owns one tile (16 x 16) of `last` x `last`.
    #[kernel]
    pub unsafe fn trailing_tiles(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (x, y) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let blk = block();
        unsafe {
            if blk >= p.last * p.last {
                return;
            }
            let left = shared();
            let right = left.add(RIGHT);
            let bw = desc(&p, 0, 2);
            let i = p.first + (1 + blk % p.last) * TILE + x;
            let j = p.first + (1 + blk / p.last) * TILE + y;
            let cell = x + TILE * y;
            *left.add(cell) = band_value(&p, i, p.first + y, p.n, bw);
            *right.add(cell) = band_value(&p, p.first + x, j, p.n, bw);
            thread::sync_threads();
            let slot = band_slot(i, j, p.n, bw);
            if slot != NONE {
                let mut value = super::lu(&p, slot);
                let mut k = 0usize;
                while k < TILE {
                    value -= *left.add(x + TILE * k) * *right.add(k + TILE * y);
                    k += 1;
                }
                set_lu(&p, slot, value);
            }
        }
    }

    /// Invert only the small diagonal triangular blocks after
    /// factorisation, one block of 16 threads per tile of the schedule.
    /// Off-block L and U remain in the original band. The inverse of unit L
    /// has an implicit unit diagonal, so both inverses fit in the same slots.
    #[kernel]
    pub unsafe fn invert_diagonal(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let col = lane();
        let tile = block();
        unsafe {
            if tile >= p.last {
                return;
            }
            let left = shared();
            let b = ix(&p, ix(&p, 7) + 2 * tile);
            let first = ix(&p, ix(&p, 7) + 2 * tile + 1);
            let (size, bw, base) = (desc(&p, b, 1), desc(&p, b, 2), desc(&p, b, 3));
            let stride = 2 * bw + 1;
            if first >= size || bw < 15 || bw > 512 || size < 32 {
                return;
            }
            let length = min(16, size - first);
            let mut i = 0usize;
            while i < length {
                let mut value = 0.0f64;
                if col < length {
                    value = super::lu(&p, base + (first + col) * stride + bw + i - col);
                }
                *left.add(i + 16 * col) = value;
                i += 1;
            }
            thread::sync_threads();
            // Each lane solves the two triangular equations for one unit column.
            let mut lo = [0.0f64; 16];
            let mut hi = [0.0f64; 16];
            let mut k = 0usize;
            while k < length {
                let mut x = if k == col { 1.0 } else { 0.0 };
                let mut j = 0usize;
                while j < k {
                    x -= *left.add(k + 16 * j) * lo[j];
                    j += 1;
                }
                lo[k] = x;
                let i = length - 1 - k;
                let mut y = if i == col { 1.0 } else { 0.0 };
                let mut j = i + 1;
                while j < length {
                    y -= *left.add(i + 16 * j) * hi[j];
                    j += 1;
                }
                hi[i] = y / *left.add(i + 16 * i);
                k += 1;
            }
            if col < length {
                let mut i = 0usize;
                while i < length {
                    set_lu(&p, base + (first + col) * stride + bw + i - col, if i > col { lo[i] } else { hi[i] });
                    i += 1;
                }
            }
        }
    }

    /// The fronts of one level of the tree, one block of 128 per front
    /// (`first`: where the level's list starts): the children's Schur
    /// complements, then the elimination of the front's pivots. With
    /// `mode` 1 the forward solve of the right-hand side follows.
    #[kernel]
    pub unsafe fn front_factor(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        unsafe {
            let window = shared();
            let d = front_desc(&p, ix(&p, p.first + block()));
            let (base, size, w) = (ix(&p, d), ix(&p, d + 1), ix(&p, d + 2));
            if size <= 32 {
                let mut s = lane;
                while s < size * size {
                    *window.add(s) = super::lu(&p, base + s);
                    s += 128;
                }
                thread::sync_threads();
            }
            let kids = ix(&p, d + 5);
            let nkids = if size < 64 { ix(&p, d + 6) } else { 0 };
            let mut kid = 0usize;
            while kid < nkids {
                let child = front_desc(&p, ix(&p, kids + 2 * kid));
                let map = ix(&p, kids + 2 * kid + 1);
                let (cb, cs, cw) = (ix(&p, child), ix(&p, child + 1), ix(&p, child + 2));
                let tail = cs - cw;
                let mut s = lane;
                while s < tail * tail {
                    let (r, c) = (s % tail, s / tail);
                    let pos = ix(&p, map + c) * size + ix(&p, map + r);
                    front_write(&p, base, size, pos, front_read(&p, base, size, pos) + super::lu(&p, cb + (c + cw) * cs + r + cw));
                    s += 128;
                }
                thread::sync_threads();
                kid += 1;
            }
            if size >= 64 {
                front_panels(&p, base, size, w, lane);
            } else {
                let mut k = 0usize;
                while k < w {
                    let pivot = front_read(&p, base, size, k * size + k);
                    if lane == 0 && (bad(pivot) || pivot == 0.0) {
                        stop(&p, 2);
                    }
                    let tail = size - k - 1;
                    let mut i = lane;
                    while i < tail {
                        let slot = k * size + k + 1 + i;
                        front_write(&p, base, size, slot, front_read(&p, base, size, slot) / pivot);
                        i += 128;
                    }
                    thread::sync_threads();
                    let mut s = lane;
                    while s < tail * tail {
                        let (r, c) = (k + 1 + s % tail, k + 1 + s / tail);
                        let value = front_read(&p, base, size, c * size + r) - front_read(&p, base, size, k * size + r) * front_read(&p, base, size, c * size + k);
                        front_write(&p, base, size, c * size + r, value);
                        s += 128;
                    }
                    thread::sync_threads();
                    k += 1;
                }
            }
            if size <= 32 {
                let mut s = lane;
                while s < size * size {
                    set_lu(&p, base + s, *window.add(s));
                    s += 128;
                }
            }
            // At a Newton step the right-hand side is already available. Its
            // forward solve follows the same tree as factorisation and a parent
            // can consume both results after this level completes.
            if p.mode == 1 {
                thread::sync_threads();
                front_forward(&p, d, 0, lane, 128);
            }
        }
    }

    /// One level of the triangular solves of the fronts (`k` 0 forward, 1
    /// backward), one block of 64 per front; with `mode` right-hand sides
    /// (0: one), block `front + last * rhs`, each right-hand side `entries`
    /// numbers after the one before.
    #[kernel]
    pub unsafe fn front_substitute(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let lane = lane();
        let blk = block();
        unsafe {
            let window = shared();
            let sums = window.add(SUMS);
            let (mut rhs_base, mut node) = (0usize, blk);
            if p.mode > 0 {
                if blk >= p.last * p.mode {
                    return;
                }
                rhs_base = (blk / p.last) * p.entries;
                node = blk % p.last;
            }
            let d = front_desc(&p, ix(&p, p.first + node));
            let (base, size, w) = (ix(&p, d), ix(&p, d + 1), ix(&p, d + 2));
            let (first, vars) = (ix(&p, d + 3), ix(&p, d + 4));
            let work = rhs_base + 4 * p.n + ix(&p, d + 7);
            let fits = size <= 1024;
            if p.k == 0 {
                front_forward(&p, d, rhs_base, lane, 64);
                return;
            }
            if size >= 64 && fits {
                // Gather each solved ancestor once. Split each pivot row's
                // dot product over the block before solving its diagonal block.
                let mut c = w + lane;
                while c < size {
                    *window.add(c) = super::v(&p, rhs_base + p.n + ix(&p, vars + c));
                    c += 64;
                }
                thread::sync_threads();
                let parts = 64 / w;
                let (row, part) = (lane % w, lane / w);
                let mut dot = 0.0f64;
                if part < parts {
                    let mut c = w + part;
                    while c < size {
                        dot += super::lu(&p, base + c * size + row) * *window.add(c);
                        c += parts;
                    }
                }
                *sums.add(lane) = dot;
                thread::sync_threads();
                if lane < w {
                    let mut x = super::v(&p, work + lane);
                    let mut j = 0usize;
                    while j < parts {
                        x -= *sums.add(j * w + lane);
                        j += 1;
                    }
                    *window.add(lane) = x;
                }
            } else {
                let mut i = lane;
                while i < w {
                    let mut x = super::v(&p, work + i);
                    let mut c = w;
                    while c < size {
                        x -= super::lu(&p, base + c * size + i) * super::v(&p, rhs_base + p.n + ix(&p, vars + c));
                        c += 1;
                    }
                    rhs_set(&p, fits, work, i, x);
                    i += 64;
                }
            }
            thread::sync_threads();
            let mut j = w;
            while j > 0 {
                let k = j - 1;
                let x = rhs_get(&p, fits, work, k) / super::lu(&p, base + k * size + k);
                if lane == 0 {
                    set_v(&p, rhs_base + p.n + first + k, x);
                }
                let mut i = lane;
                while i < k {
                    rhs_set(&p, fits, work, i, rhs_get(&p, fits, work, i) - super::lu(&p, base + k * size + i) * x);
                    i += 64;
                }
                thread::sync_threads();
                j -= 1;
            }
        }
    }

    /// The Schur complement of the wide fronts of a level, each block of
    /// 16 x 16 owning one trailing tile (`first`: the level's tile list of
    /// `last` triples: front, row, column).
    #[kernel]
    pub unsafe fn front_update(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (x, y) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let tile = block();
        unsafe {
            if tile >= p.last {
                return;
            }
            let left = shared();
            let right = left.add(RIGHT);
            let spec = p.first + 3 * tile;
            let d = front_desc(&p, ix(&p, spec));
            let (base, size, w) = (ix(&p, d), ix(&p, d + 1), ix(&p, d + 2));
            let (r, c) = (ix(&p, spec + 1) + x, ix(&p, spec + 2) + y);
            let slot = x + 16 * y;
            if r < size && y < w {
                *left.add(slot) = super::lu(&p, base + y * size + r);
            }
            if c < size && x < w {
                *right.add(slot) = super::lu(&p, base + c * size + x);
            }
            thread::sync_threads();
            if r < size && c < size {
                let mut value = super::lu(&p, base + c * size + r);
                let mut k = 0usize;
                while k < w {
                    value -= *left.add(x + 16 * k) * *right.add(k + 16 * y);
                    k += 1;
                }
                set_lu(&p, base + c * size + r, value);
            }
        }
    }

    /// The Schur complements of the children into the wide fronts of a
    /// level, each block of 16 x 16 owning one tile of a parent (`first`:
    /// the level's tile list of `last` triples).
    #[kernel]
    pub unsafe fn front_assemble(idx: *const u32, coeff: *const f64, lu: *mut f64, v: *mut f64, q: *mut f64, h: *mut f64, ctl: *mut u32, n: u64, patches: u64, fields: u64, entries: u64, k: u64, first: u64, last: u64, mode: u64) {
        let p = params(idx, coeff, lu, v, q, h, ctl, n, patches, fields, entries, k, first, last, mode);
        let (x, y) = (thread::threadIdx_x() as usize, thread::threadIdx_y() as usize);
        let tile = block();
        unsafe {
            if tile >= p.last {
                return;
            }
            let spec = p.first + 3 * tile;
            let d = front_desc(&p, ix(&p, spec));
            let size = ix(&p, d + 1);
            let (r, c) = (ix(&p, spec + 1) + x, ix(&p, spec + 2) + y);
            if r >= size || c >= size {
                return;
            }
            let slot = ix(&p, d) + c * size + r;
            let mut value = super::lu(&p, slot);
            let kids = ix(&p, d + 5);
            let nkids = ix(&p, d + 6);
            let mut k = 0usize;
            while k < nkids {
                let child = front_desc(&p, ix(&p, kids + 2 * k));
                let (cs, cw) = (ix(&p, child + 1), ix(&p, child + 2));
                let map = ix(&p, kids + 2 * k + 1) + cs - cw;
                let (i, j) = (ix(&p, map + r), ix(&p, map + c));
                if i < cs && j < cs {
                    value += super::lu(&p, ix(&p, child) + j * cs + i);
                }
                k += 1;
            }
            set_lu(&p, slot, value);
        }
    }
}

// The crate is only built for its PTX module.
fn main() {}
