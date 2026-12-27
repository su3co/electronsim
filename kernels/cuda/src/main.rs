//! The device kernel of electronsim for CUDA: one small-signal system per
//! thread, in double precision.
//!
//! System `s` of a batch is sample `s / nfreq` at frequency `s % nfreq`. Its
//! thread fills the matrix `G + j w C`, replays the recorded factorisation on
//! it (`crates/electronsim-core`, `sparse::Lu`: the same program the CPU
//! replays), solves, refines the solution once with the residual of the
//! matrix itself (`sparse::Lu::refine`) and writes the unknowns asked for.
//! Complex numbers are (re, im) pairs. `crates/electronsim-wgpu/src/kernels.wgsl`
//! is the same kernel for Vulkan.
//!
//! `prog` is the program: a head of fourteen offsets, then the arrays they
//! point to (those of `sparse::Lu`, then the row and the column of every
//! matrix entry). `work` holds, per system of the launch, the slots of the
//! factorisation and three vectors of unknowns, the systems interleaved:
//! all threads replay the same program, so at every step they touch the
//! same entry of their own system, and those lie side by side.

#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]

use cuda_device::{kernel, thread};
use cuda_host::cuda_module;

/// A pivot this far below its row and column is a failed refactorisation
/// (`REFACTOR_TOL` of the CPU, squared).
const TOL2: f64 = 1e-22;

/// Word `i` of the program.
#[inline(always)]
unsafe fn word(prog: *const u32, i: usize) -> usize {
    unsafe { *prog.add(i) as usize }
}

/// Forward and backward substitution with the factors at `v`: the
/// right-hand side at `y` (overwritten) gives the solution at `x`. Entry
/// `i` of each is the pair at `i * st`.
#[inline(always)]
unsafe fn substitute(prog: *const u32, n: usize, st: usize, v: *const f64, y: *mut f64, x: *mut f64) {
    unsafe {
        let (prow, pcol, pslot) = (word(prog, 0), word(prog, 1), word(prog, 2));
        let (lstart, lslot, lrow) = (word(prog, 3), word(prog, 4), word(prog, 5));
        let (ustart, uslot, ucol) = (word(prog, 6), word(prog, 7), word(prog, 8));
        let mut k = 0usize;
        while k < n {
            let r = y.add(st * word(prog, prow + k));
            let (br, bi) = (*r, *r.add(1));
            let mut l = word(prog, lstart + k);
            let l1 = word(prog, lstart + k + 1);
            while l < l1 {
                let q = v.add(st * word(prog, lslot + l));
                let d = y.add(st * word(prog, lrow + l));
                *d -= *q * br - *q.add(1) * bi;
                *d.add(1) -= *q * bi + *q.add(1) * br;
                l += 1;
            }
            k += 1;
        }
        let mut kk = 0usize;
        while kk < n {
            let k = n - 1 - kk;
            let r = y.add(st * word(prog, prow + k));
            let (mut sr, mut si) = (*r, *r.add(1));
            let mut u = word(prog, ustart + k);
            let u1 = word(prog, ustart + k + 1);
            while u < u1 {
                let q = v.add(st * word(prog, uslot + u));
                let c = x.add(st * word(prog, ucol + u));
                sr -= *q * *c - *q.add(1) * *c.add(1);
                si -= *q * *c.add(1) + *q.add(1) * *c;
                u += 1;
            }
            let ps = v.add(st * word(prog, pslot + k));
            let (pr, pi) = (*ps, *ps.add(1));
            let pm = pr * pr + pi * pi;
            let d = x.add(st * word(prog, pcol + k));
            *d = (sr * pr + si * pi) / pm;
            *d.add(1) = (si * pr - sr * pi) / pm;
            kk += 1;
        }
    }
}

#[cuda_module]
pub mod electronsim_kernels {
    use super::*;

    /// Systems `first .. first + count` of the batch, one per thread.
    /// `status[item]` becomes 0 (solved) or 1 (a recorded pivot did not
    /// hold: the system is left to the CPU).
    #[kernel]
    pub unsafe fn small_signal(prog: *const u32, gc: *const f64, rhs: *const f64, omega: *const f64, sel: *const u32, work: *mut f64, out: *mut f64, status: *mut u32, count: u64, first: u64, n: u64, nnz: u64, nslots: u64, nfreq: u64, nsel: u64) {
        let item = (thread::blockIdx_x() as u64) * (thread::blockDim_x() as u64) + thread::threadIdx_x() as u64;
        if item >= count {
            return;
        }
        unsafe {
            let (n, nnz, nslots, nsel) = (n as usize, nnz as usize, nslots as usize, nsel as usize);
            let s = first + item;
            let sample = (s / nfreq) as usize;
            let w = *omega.add((s % nfreq) as usize);
            let item = item as usize;
            // where this system keeps its numbers: entry `i` of system `item` is the pair at
            // `(i * count + item) * 2`, so that the threads of a block, which run the same program
            // in step, read and write neighbouring memory
            let st = 2 * count as usize;
            let v = work.add(item * 2);
            let y = v.add(nslots * st);
            let x = y.add(n * st);
            let dx = x.add(n * st);
            let pslot = word(prog, 2);
            let (lstart, lslot) = (word(prog, 3), word(prog, 4));
            let (ustart, uslot) = (word(prog, 6), word(prog, 7));
            let (tstart, tslot) = (word(prog, 9), word(prog, 10));
            let (erow, ecol) = (word(prog, 11), word(prog, 12));

            // the matrix, and zeros in the fill-in
            let g = gc.add(sample * nnz * 2);
            let c = g.add(nnz);
            let mut e = 0usize;
            while e < nnz {
                *v.add(st * e) = *g.add(e);
                *v.add(st * e + 1) = w * *c.add(e);
                e += 1;
            }
            while e < nslots {
                *v.add(st * e) = 0.0;
                *v.add(st * e + 1) = 0.0;
                e += 1;
            }
            // the factorisation: the recorded pivots, no search
            let mut failed = 0u32;
            let mut k = 0usize;
            while k < n {
                let ps = v.add(st * word(prog, pslot + k));
                let (pr, pi) = (*ps, *ps.add(1));
                let pm = pr * pr + pi * pi;
                let (u0, u1) = (word(prog, ustart + k), word(prog, ustart + k + 1));
                let (l0, l1) = (word(prog, lstart + k), word(prog, lstart + k + 1));
                let mut big = 0.0f64;
                let mut u = u0;
                while u < u1 {
                    let q = v.add(st * word(prog, uslot + u));
                    let m = *q * *q + *q.add(1) * *q.add(1);
                    if m > big {
                        big = m;
                    }
                    u += 1;
                }
                let mut l = l0;
                while l < l1 {
                    let q = v.add(st * word(prog, lslot + l));
                    let m = *q * *q + *q.add(1) * *q.add(1);
                    if m > big {
                        big = m;
                    }
                    l += 1;
                }
                if !(pm > TOL2 * big) || pm == 0.0 {
                    failed = 1;
                    break;
                }
                let nu = u1 - u0;
                let mut t = word(prog, tstart + k);
                let mut l = l0;
                while l < l1 {
                    let q = v.add(st * word(prog, lslot + l));
                    // m = entry / pivot
                    let (ar, ai) = (*q, *q.add(1));
                    let mr = (ar * pr + ai * pi) / pm;
                    let mi = (ai * pr - ar * pi) / pm;
                    *q = mr;
                    *q.add(1) = mi;
                    let mut u = 0usize;
                    while u < nu {
                        let a = v.add(st * word(prog, uslot + u0 + u));
                        let d = v.add(st * word(prog, tslot + t + u));
                        *d -= mr * *a - mi * *a.add(1);
                        *d.add(1) -= mr * *a.add(1) + mi * *a;
                        u += 1;
                    }
                    t += nu;
                    l += 1;
                }
                k += 1;
            }
            *status.add(item) = failed;
            if failed != 0 {
                return;
            }
            // the solution of a copy of the right-hand side
            let b = rhs.add(sample * n * 2);
            let mut i = 0usize;
            while i < n {
                *y.add(st * i) = *b.add(2 * i);
                *y.add(st * i + 1) = *b.add(2 * i + 1);
                i += 1;
            }
            substitute(prog, n, st, v, y, x);
            // one step of refinement: the residual of the matrix itself, solved and added
            let mut i = 0usize;
            while i < n {
                *y.add(st * i) = *b.add(2 * i);
                *y.add(st * i + 1) = *b.add(2 * i + 1);
                i += 1;
            }
            let mut e = 0usize;
            while e < nnz {
                let (ar, ai) = (*g.add(e), w * *c.add(e));
                let r = y.add(st * word(prog, erow + e));
                let col = x.add(st * word(prog, ecol + e));
                *r -= ar * *col - ai * *col.add(1);
                *r.add(1) -= ar * *col.add(1) + ai * *col;
                e += 1;
            }
            substitute(prog, n, st, v, y, dx);
            let mut i = 0usize;
            while i < nsel {
                let col = st * *sel.add(i) as usize;
                let o = out.add((item * nsel + i) * 2);
                *o = *x.add(col) + *dx.add(col);
                *o.add(1) = *x.add(col + 1) + *dx.add(col + 1);
                i += 1;
            }
        }
    }
}

// The crate is only built for its PTX module.
fn main() {}
