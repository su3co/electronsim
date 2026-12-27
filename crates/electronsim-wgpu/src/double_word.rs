//! Batches of small-signal systems on a GPU without double precision
//! (Metal), to the accuracy of double precision.
//!
//! The device replays the recorded factorisation in double-word arithmetic
//! (`double_word.wgsl`: a number is the sum of two f32, about 47 bits) and
//! gives an approximate solution of every system. The CPU improves it by
//! iterative refinement (Wilkinson 1963; Skeel 1980; LAPACK's xGERFS): it
//! forms the residual `b - A x` of the unrounded equations in double
//! precision, the device solves for the correction with the factors it has
//! kept, and this repeats until the correction no longer matters
//! ([`CONVERGED`]) and in every equation
//!
//! ```text
//! |b - A x|  <=  2 (m + 3) u (|A| |x| + |b|)
//! ```
//!
//! with `u` the rounding of double precision and `m` the entries of the
//! row: `(m + 3) u` bounds the rounding of the residual itself and of `x`.
//! `x` is then the exact solution of equations that differ from the ones
//! asked for by a few roundings in each coefficient (Oettli, Prager 1964),
//! which is what a solution computed in double precision is. The test runs
//! on the CPU, so no property of the GPU's arithmetic can make a wrong
//! number pass it. A system that does not get there comes back as `None`,
//! like one whose recorded pivots do not hold, and the caller solves it on
//! the CPU.
//!
//! The exponent of a double-word number is that of f32 (1e-38 to 1e38). The
//! equations and the unknowns are scaled by powers of two, which rounds
//! nothing, so that the matrix has entries near one, and every right-hand
//! side is scaled to a largest entry near [`TOP`]. Once a solution has
//! converged, equations at the rounding level are left out of the next
//! right-hand side: what remains, for example the far end of a line that
//! attenuates by 1e-100, is then in range in its turn.

use super::{CHUNK_TARGET, CHUNK_WAIT, Gpu, Kernels, THREADS, UNTOUCHED, WORK_FIRST, bytes_of, pack};
use anyhow::{Context as _, Result, anyhow, bail};
use electronsim_core::batch::SmallSignal;
use electronsim_core::kept::on_own_threads;
use electronsim_core::sparse::{Lu, Pattern};
use num_complex::Complex64;
use rayon::prelude::*;
use std::time::Instant;

/// A rounding of double precision.
const ROUNDING: f64 = f64::EPSILON / 2.0;
/// Largest entry of a right-hand side on the device, 2^64: below it a pair of
/// f32 keeps all its digits for some fifty decades, and above it there are
/// nineteen for what the equations amplify.
const TOP: f64 = 18446744073709551616.0;
/// Terms this small have no digits to keep: the range of double precision
/// ends here (LAPACK's bound, `safmin / eps` with a margin).
const UNDERFLOW: f64 = 1e-290;
/// A correction of the solution this small (relative) is the last one its
/// digits need: the device's solutions are good to at least as much, so the
/// next correction would be the square of it, below a rounding.
const CONVERGED: f64 = 1.0 / (1u64 << 27) as f64;
/// Solutions of a system on the device (the first, then corrections) before
/// it is left to the CPU. Two or three are the rule; a line that attenuates
/// by 280 decades takes up to 17.
const SOLVES: usize = 32;
/// Solves in a row without progress before that. (One may bring none: an
/// equation accepted before is pushed back over the rounding level by its
/// neighbours, and hides from the device what is far smaller.)
const STALLED: usize = 3;
/// Bytes of work space one chunk may take, and systems it may have: enough
/// to fill a GPU, and no more (the first use of the memory costs time).
const WORK_BYTES: u64 = 1 << 29;
const SYSTEMS: u64 = 1 << 16;

/// What became of a batch's systems, for tests and for the note to the user.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Refinement {
    /// Systems of the batch.
    pub systems: usize,
    /// Solutions computed on the device, corrections included.
    pub solves: usize,
    /// Systems whose recorded pivots did not hold.
    pub pivots: usize,
    /// Systems whose residual did not reach the rounding level of double
    /// precision.
    pub unsettled: usize,
    /// Largest residual of a first solution, relative to the size of the
    /// terms of its equation: what the device's arithmetic gives by itself.
    pub first: f64,
}

/// `2^-floor(log2 x)` for a positive finite x, 1 otherwise.
fn unit(x: f64) -> f64 {
    if x.is_normal() && x > 0.0 { (-x.log2().floor()).clamp(-900.0, 900.0).exp2() } else { 1.0 }
}

/// The two words of a number.
fn words(x: f64) -> [f32; 2] {
    let high = x as f32;
    if high.is_finite() { [high, (x - high as f64) as f32] } else { [high, 0.0] }
}

/// Powers of two that scale the equations, the unknowns and the frequency.
struct Scaling {
    rows: Vec<f64>,
    cols: Vec<f64>,
    omega: f64,
}

impl Scaling {
    /// From the entries of one sample in the middle of the sweep.
    fn new(n: usize, pattern: &Pattern, sample: &SmallSignal, omegas: &[f64]) -> Scaling {
        let logs: Vec<f64> = omegas.iter().filter(|w| w.is_normal()).map(|w| w.abs().log2()).collect();
        let omega = if logs.is_empty() { 1.0 } else { (logs.iter().sum::<f64>() / logs.len() as f64).round().exp2() };
        let sizes: Vec<f64> = sample.g.iter().zip(&sample.c).map(|(g, c)| g.abs().max(omega * c.abs())).collect();
        let (mut rows, mut cols) = (vec![0.0f64; n], vec![0.0f64; n]);
        for ((r, _), a) in pattern.entries.iter().zip(&sizes) {
            rows[*r as usize] = rows[*r as usize].max(*a);
        }
        rows.iter_mut().for_each(|r| *r = unit(*r));
        for ((r, c), a) in pattern.entries.iter().zip(&sizes) {
            cols[*c as usize] = cols[*c as usize].max(*a * rows[*r as usize]);
        }
        cols.iter_mut().for_each(|c| *c = unit(*c));
        Scaling { rows, cols, omega }
    }
}

impl Scaling {
    /// The right-hand side `r` in the device's units, brought near
    /// [`TOP`] by the power of two that is returned.
    fn rhs(&self, r: &[Complex64], largest: f64, row: &mut Vec<[f32; 4]>) -> f64 {
        let scale = unit(largest) * TOP;
        row.clear();
        row.extend(r.iter().zip(&self.rows).map(|(r, k)| {
            let (re, im) = (words(r.re * k * scale), words(r.im * k * scale));
            [re[0], im[0], re[1], im[1]]
        }));
        scale
    }

    /// Add the solution the device gives for a right-hand side of
    /// [`Scaling::rhs`] to `x`; returns its size relative to `x`.
    fn correct(&self, x: &mut [Complex64], from: &[u8], scale: f64) -> f64 {
        let (mut step, mut whole) = (0.0f64, 0.0f64);
        for ((x, k), c) in x.iter_mut().zip(&self.cols).zip(from.as_chunks::<16>().0) {
            let word = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]) as f64;
            let d = Complex64::new(word(0) + word(8), word(4) + word(12)) / scale;
            *x += d * k;
            (step, whole) = (step.max(size(d)), whole.max(size(*x) / k));
        }
        if whole > 0.0 { step / whole } else { 0.0 }
    }
}

/// Buffers of one task.
#[derive(Default)]
struct Terms {
    residual: Vec<Complex64>,
    /// `|A| |x| + |b|`, the size of the terms of each equation.
    size: Vec<f64>,
    row: Vec<[f32; 4]>,
}

/// `|re| + |im|`, the size LAPACK measures residuals with.
fn size(z: Complex64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// One system between two solves on the device.
#[derive(Clone, Copy, Debug, Default)]
struct Progress {
    /// Power of two the right-hand side was multiplied with.
    scale: f64,
    /// Size of the last correction relative to the solution.
    moved: f64,
    /// Equations above the rounding level, the largest residual of one
    /// relative to its terms, and the largest entry of the next right-hand
    /// side.
    open: usize,
    worst: f64,
    largest: f64,
    /// Solves in a row that brought none of these down.
    stalled: usize,
    settled: bool,
    given_up: bool,
}

impl Progress {
    /// Form the residual of `x` in double precision and see where the
    /// system stands after a correction of relative size `moved`.
    #[allow(clippy::too_many_arguments)]
    fn look(&mut self, moved: f64, terms: &mut Terms, pattern: &Pattern, sample: &SmallSignal, omega: f64, x: &[Complex64], level: &[f64], rows: &[f64]) {
        let (r, d) = (&mut terms.residual, &mut terms.size);
        r.clear();
        r.extend_from_slice(&sample.b);
        d.clear();
        d.extend(sample.b.iter().map(|b| size(*b)));
        for ((g, c), (row, col)) in sample.g.iter().zip(&sample.c).zip(&pattern.entries) {
            let (a, v) = (Complex64::new(*g, omega * c), x[*col as usize]);
            r[*row as usize] -= a * v;
            d[*row as usize] += size(a) * size(v);
        }
        let before = std::mem::replace(self, Progress { moved, ..Progress::default() });
        let converged = moved <= CONVERGED;
        for (((r, d), level), k) in r.iter_mut().zip(d.iter()).zip(level).zip(rows) {
            let ratio = if *d <= UNDERFLOW { 0.0 } else { size(*r) / d };
            // (a NaN is above every level)
            if ratio.is_nan() || ratio > *level {
                self.open += 1;
                self.worst = if ratio.is_nan() { f64::INFINITY } else { self.worst.max(ratio) };
            } else if converged {
                // what is left of an equation at the rounding level is noise, and would keep the
                // residuals of others that are far smaller out of the range of the next solve
                *r = Complex64::default();
            }
            self.largest = self.largest.max(size(*r) * k);
        }
        self.settled = converged && self.open == 0;
        let better = moved <= 0.5 * before.moved || self.open < before.open || self.worst <= 0.5 * before.worst || self.largest <= 0.5 * before.largest;
        self.stalled = if better { 0 } else { before.stalled + 1 };
        self.given_up = !self.settled && (self.stalled >= STALLED || !self.worst.is_finite() || !self.largest.is_finite());
    }
}

/// Per sample and frequency, the selected unknowns, or `None` for a system
/// that is left to the CPU: what [`Device::solve`] returns.
///
/// [`Device::solve`]: electronsim_core::batch::Device::solve
pub type Solutions = Vec<Vec<Option<Vec<Complex64>>>>;

impl Gpu {
    /// A batch on a GPU opened with [`Gpu::new_double_word`] (or on Metal),
    /// as [`Device::solve`] gives it, and how the refinement went.
    ///
    /// [`Device::solve`]: electronsim_core::batch::Device::solve
    pub fn solve_double_word(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<(Solutions, Refinement)> {
        on_own_threads(|| self.replay_and_refine(lu, pattern, samples, omegas, select))
    }

    fn replay_and_refine(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<(Solutions, Refinement)> {
        let Kernels::DoubleWord { factor, solve } = &self.kernels else { bail!("{} has the kernels in double precision", self.info.name) };
        let (n, nnz, nslots, nfreq) = (lu.n, pattern.len(), lu.nslots, omegas.len());
        let systems = samples.len() * nfreq;
        let program = pack(lu, pattern);
        if program.len() as u64 * 4 > self.info.max_buffer || systems > u32::MAX as usize {
            bail!("the factorisation ({} updates) or the batch ({systems} systems) is more than {} holds", lu.tslot.len(), self.info.name);
        }
        let scaling = Scaling::new(n, pattern, &samples[0], omegas);
        // the residual at which an equation is satisfied, relative to the size of its terms
        let mut level = vec![6.0 * ROUNDING; n];
        for (row, _) in &pattern.entries {
            level[*row as usize] += 2.0 * ROUNDING;
        }
        let gc: Vec<[f32; 4]> = samples
            .par_iter()
            .flat_map_iter(|s| {
                let scaling = &scaling;
                s.g.iter().zip(&s.c).zip(&pattern.entries).map(move |((g, c), (row, col))| {
                    let k = scaling.rows[*row as usize] * scaling.cols[*col as usize];
                    let (g, c) = (words(g * k), words(c * scaling.omega * k));
                    [g[0], c[0], g[1], c[1]]
                })
            })
            .collect();
        let frequencies: Vec<[f32; 2]> = omegas.iter().map(|w| words(w / scaling.omega)).collect();
        // what one system costs: operations, and bytes of work space
        let ops = (2 * lu.tslot.len() + 6 * nslots + 2 * nnz + 16 * n) as f64;
        let per_work = ((nslots + 2 * n) * 16) as u64;
        let per_vector = (n * 16) as u64;
        if per_work > self.info.max_buffer {
            bail!("one system of {nslots} slots is more than {} holds", self.info.name);
        }
        let most = (WORK_BYTES.min(self.info.max_buffer) / per_work).clamp(1, SYSTEMS).min(systems as u64) as usize;
        // the CPU reads and writes the right-hand sides, the solutions and the marks where the GPU
        // has them: an Apple GPU shares its memory with the CPU
        let shared = |bytes: u64, map: wgpu::BufferUsages| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | map, mapped_at_creation: false });
        let rhs = shared(most as u64 * per_vector, wgpu::BufferUsages::MAP_WRITE);
        let solved = shared(most as u64 * per_vector, wgpu::BufferUsages::MAP_READ);
        let marks = shared(most as u64 * 4, wgpu::BufferUsages::MAP_READ);
        self.check().context("creating device storage")?;
        let program = self.buffer(program.len() as u64 * 4, Some(bytes_of(&program)))?;
        let matrices = self.buffer(gc.len() as u64 * 16, Some(bytes_of(&gc)))?;
        let frequencies = self.buffer(nfreq as u64 * 8, Some(bytes_of(&frequencies)))?;
        let which = self.buffer(most as u64 * 4, None)?;
        let work = self.buffer(most as u64 * per_work, None)?;
        let bound = [&program, &matrices, &frequencies, &which, &rhs, &work, &solved, &marks];
        let entries: Vec<wgpu::BindGroupEntry> = bound.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layout, entries: &entries });
        self.check()?;
        let per_row = self.info.max_workgroups.min(65535);
        let grid = |count: usize| {
            let groups = (count as u32).div_ceil(THREADS);
            if groups <= per_row { (groups, 1) } else { (per_row, groups.div_ceil(per_row)) }
        };

        let mut done = Refinement { systems, ..Refinement::default() };
        let mut out: Solutions = samples.iter().map(|_| Vec::with_capacity(nfreq)).collect();
        let mut x: Vec<Complex64> = vec![];
        // (the rate of one circuit says little about another: every batch starts small)
        let mut budget = WORK_FIRST;
        let mut first = 0usize;
        while first < systems {
            let count = ((budget / ops) as usize).clamp(1, most).min(systems - first);
            let vectors = count as u64 * per_vector;
            x.resize(count * n, Complex64::default());
            let mut state = vec![Progress::default(); count];
            // systems per task of the CPU's part
            let block = count.div_ceil(8 * rayon::current_num_threads());

            // the first right-hand sides: those of the equations
            self.map(&[(&rhs, vectors, wgpu::MapMode::Write)], None)?;
            let part = |k: usize, systems: usize| {
                let at = (k * block) as u64 * per_vector;
                rhs.get_mapped_range_mut(at..at + systems as u64 * per_vector).map_err(|e| anyhow!("mapping the right-hand sides: {e:?}"))
            };
            state.par_chunks_mut(block).zip(x.par_chunks_mut(block * n)).enumerate().try_for_each_init(Vec::new, |row, (k, (state, x))| {
                let mut to = part(k, state.len())?;
                x.fill(Complex64::default());
                for (i, p) in state.iter_mut().enumerate() {
                    let b = &samples[(first + k * block + i) / nfreq].b;
                    p.largest = b.iter().zip(&scaling.rows).fold(0.0, |m, (b, k)| m.max(size(*b) * k));
                    // without a drive the solution is zero
                    p.settled = p.largest == 0.0;
                    (p.moved, p.worst, p.open) = (f64::INFINITY, f64::INFINITY, n);
                    p.scale = scaling.rhs(b, p.largest, row);
                    to.slice(i * n * 16..(i + 1) * n * 16).copy_from_slice(bytes_of(row));
                }
                anyhow::Ok(())
            })?;
            rhs.unmap();
            // every system of the chunk must report: the marks say whether the kernel reached it
            self.queue.write_buffer(&marks, 0, bytes_of(&vec![UNTOUCHED; count]));
            let mut status = vec![0u32; count];
            let mut open: Vec<u32> = (0..count as u32).filter(|i| !state[*i as usize].settled).collect();
            for step in 0..SOLVES {
                if open.is_empty() && step > 0 {
                    break;
                }
                self.queue.write_buffer(&which, 0, bytes_of(&open));
                let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                    pass.set_bind_group(0, &group, &[]);
                    let mut run = |pipeline: &wgpu::ComputePipeline, count_here: usize| {
                        let (gx, gy) = grid(count_here);
                        let parameters = [count_here as u32, gx * THREADS, first as u32, count as u32, n as u32, nnz as u32, nslots as u32, nfreq as u32, 0];
                        pass.set_pipeline(pipeline);
                        pass.set_immediates(0, bytes_of(&parameters));
                        pass.dispatch_workgroups(gx, gy, 1);
                    };
                    if step == 0 {
                        run(factor, count);
                    }
                    if !open.is_empty() {
                        run(solve, open.len());
                    }
                }
                let t0 = Instant::now();
                let submitted = self.queue.submit(Some(enc.finish()));
                self.map(&[(&solved, vectors, wgpu::MapMode::Read), (&marks, count as u64 * 4, wgpu::MapMode::Read), (&rhs, vectors, wgpu::MapMode::Write)], Some(submitted))?;
                if step == 0 {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    budget = (count as f64 * ops / dt * CHUNK_TARGET.as_secs_f64()).min(4.0 * budget).max(ops);
                    let view = marks.get_mapped_range(..count as u64 * 4).map_err(|e| anyhow!("mapping the marks: {e:?}"))?;
                    status = view.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
                    if status.contains(&UNTOUCHED) {
                        bail!("{} ({}) dropped queued work: {} of {count} systems of a chunk did not run, and the results are not valid", self.info.name, self.info.api.name(), status.iter().filter(|s| **s == UNTOUCHED).count());
                    }
                }
                done.solves += open.len();
                {
                    // the corrections, the residuals they leave and the next right-hand sides
                    let from = solved.get_mapped_range(..vectors).map_err(|e| anyhow!("mapping the solutions: {e:?}"))?;
                    let from: &[u8] = &from;
                    let from = from.par_chunks(block * n * 16);
                    state.par_chunks_mut(block).zip(x.par_chunks_mut(block * n)).zip(from).enumerate().try_for_each_init(Terms::default, |terms, (k, ((state, x), from))| {
                        let mut to = part(k, state.len())?;
                        for (i, (p, x)) in state.iter_mut().zip(x.chunks_exact_mut(n)).enumerate() {
                            let item = k * block + i;
                            if p.settled || p.given_up || status[item] != 0 {
                                continue;
                            }
                            let bytes = i * n * 16..(i + 1) * n * 16;
                            let moved = scaling.correct(x, &from[bytes.clone()], p.scale);
                            let system = first + item;
                            p.look(moved, terms, pattern, &samples[system / nfreq], omegas[system % nfreq], x, &level, &scaling.rows);
                            if !p.settled && !p.given_up {
                                p.scale = scaling.rhs(&terms.residual, p.largest, &mut terms.row);
                                to.slice(bytes).copy_from_slice(bytes_of(&terms.row));
                            }
                        }
                        anyhow::Ok(())
                    })?;
                }
                solved.unmap();
                marks.unmap();
                rhs.unmap();
                self.check()?;
                if step == 0 {
                    done.first = state.iter().zip(&status).filter(|(p, s)| **s == 0 && p.open > 0).fold(done.first, |m, (p, _)| m.max(p.worst));
                }
                open.retain(|i| status[*i as usize] == 0 && !state[*i as usize].settled && !state[*i as usize].given_up);
            }
            for item in 0..count {
                let good = status[item] == 0 && state[item].settled;
                if !good {
                    if status[item] != 0 { done.pivots += 1 } else { done.unsettled += 1 }
                }
                out[(first + item) / nfreq].push(good.then(|| select.iter().map(|i| x[item * n + i]).collect()));
            }
            first += count;
        }
        Ok((out, done))
    }

    /// Wait for the work submitted and map buffers for the CPU.
    fn map(&self, buffers: &[(&wgpu::Buffer, u64, wgpu::MapMode)], after: Option<wgpu::SubmissionIndex>) -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        for (buffer, bytes, mode) in buffers {
            let tx = tx.clone();
            buffer.map_async(*mode, ..*bytes, move |r| {
                let _ = tx.send(r);
            });
        }
        self.device.poll(wgpu::PollType::Wait { submission_index: after, timeout: Some(CHUNK_WAIT) }).map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        for _ in buffers {
            rx.recv().map_err(|e| anyhow!("{e}"))?.map_err(|e| anyhow!("mapping a buffer of {}: {e}", self.info.name))?;
        }
        self.check()
    }

    /// Refuse a device whose compiler does not keep the double-word
    /// arithmetic as written: 64 systems of 24 unknowns with a dominant
    /// diagonal, whose first solution must have a residual of double-word
    /// size (2^-42; in single precision it is 2^-23).
    pub(super) fn check_double_word(&self) -> Result<()> {
        let n = 24;
        let mut pattern = Pattern::new(n);
        let mut sample = SmallSignal { g: vec![], c: vec![], b: (0..n).map(|i| Complex64::new((0.7 * i as f64).cos(), (1.1 * i as f64).sin())).collect() };
        for i in 0..n {
            for j in 0..n {
                pattern.slot(i, j);
                let k = (7 * i + 13 * j) as f64;
                sample.g.push(if i == j { 5.0 + (0.3 * k).sin() } else { 0.3 * k.sin() });
                sample.c.push(0.2 * (0.9 * k).cos());
            }
        }
        let omegas: Vec<f64> = (0..64).map(|k| 0.1 + 0.05 * k as f64).collect();
        let (lu, _) = Lu::analyze(&pattern, &sample.values(omegas[32]), &|i| format!("unknown {i}"))?;
        let (solved, done) = self.solve_double_word(&lu, &pattern, std::slice::from_ref(&sample), &omegas, &[0]).context("the self-test of the kernels")?;
        if solved[0].iter().any(|x| x.is_none()) || done.first >= 2f64.powi(-42) {
            bail!("{}:{} ({}): the driver's shader compiler does not keep the double-word arithmetic of the kernels (a first solution is off by {:.0e}, where it should be below 2e-13): this GPU is not used", self.info.api.name(), self.info.index, self.info.name, done.first);
        }
        Ok(())
    }
}
