//! The sparse linear solver of the circuit equations.
//!
//! A circuit matrix has a fixed pattern: every Newton iteration and every
//! time step fills the same entries with new numbers. The solver therefore
//! works in two stages, as SPICE does. [`Lu::analyze`] factorises one matrix
//! with Markowitz ordering and threshold pivoting and records what it did as
//! a program of slot operations (which entry is the pivot, which entries are
//! eliminated, where each update lands, fill-in included).
//! [`Lu::factor`] then replays the program on new numbers without searching
//! for pivots, and [`Lu::solve`] substitutes.
//!
//! The program is plain index arrays, so the same factorisation runs per
//! circuit instance on a GPU thread (`kernels/cuda`).
//!
//! A program holds one entry per update of the elimination. On the matrices
//! of circuits (few entries per row, little fill-in) it is short and nothing
//! replays faster. On a mesh (a power grid, extracted interconnect) the
//! fill-in forms dense blocks and the program grows with the cube of their
//! size: such a matrix goes to faer's sparse LU instead ([`General`]), which
//! orders the columns for little fill-in and factorises the dense blocks as
//! blocks (supernodes). [`Solver`] chooses from the pattern alone, by the
//! number of updates an elimination of it takes, see [`LONG`].

use anyhow::{Result, anyhow, bail};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::linalg::amd as faer_amd;
use faer::sparse::linalg::lu as faer_lu;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat};
use faer::{Conj, MatMut, Par};
use num_complex::Complex64;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub trait Num: Copy + Default + PartialEq + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self> + AddAssign + SubAssign + faer::traits::ComplexField {
    fn mag(self) -> f64;
    fn from_f64(x: f64) -> Self;
}

impl Num for f64 {
    #[inline]
    fn mag(self) -> f64 {
        self.abs()
    }
    #[inline]
    fn from_f64(x: f64) -> f64 {
        x
    }
}

impl Num for Complex64 {
    #[inline]
    fn mag(self) -> f64 {
        self.norm()
    }
    #[inline]
    fn from_f64(x: f64) -> Complex64 {
        Complex64::new(x, 0.0)
    }
}

/// The entries of a matrix: each `(row, column)` that any device stamps has
/// a slot in the value array.
#[derive(Clone, Debug, Default)]
pub struct Pattern {
    pub n: usize,
    slots: HashMap<(u32, u32), u32>,
    stencil:Option<(Vec<u32>,Vec<u32>)>,
    pub entries: Vec<(u32, u32)>,
    /// Whether the elimination of this pattern is long (see [`LONG`]), once
    /// a solver has found out: a solver of a copy of the pattern (the
    /// small-signal solver of the same circuit) does not ask again.
    pub long: Option<bool>,
}

impl Pattern {
    pub fn new(n: usize) -> Pattern {
        Pattern { n, slots: HashMap::new(), stencil:None, entries: vec![], long: None }
    }
    /// For a grid stencil, search only the handful of entries already in
    /// this row. One link per slot replaces a global hash of coordinates.
    pub fn stencil(n:usize) -> Self {
        Self {stencil:Some((vec![u32::MAX;n],Vec::new())),..Self::new(n)}
    }
    /// The slot of entry `(r, c)`, created on first use.
    pub fn slot(&mut self, r: usize, c: usize) -> usize {
        debug_assert!(r < self.n && c < self.n);
        if let Some((head,links))=&mut self.stencil {
            let mut k=head[r];
            while k!=u32::MAX {
                if self.entries[k as usize].1==c as u32 {return k as usize;}
                k=links[k as usize];
            }
            let k=self.entries.len();
            self.entries.push((r as u32,c as u32));
            links.push(head[r]);
            head[r]=k as u32;
            return k;
        }
        let next = self.entries.len() as u32;
        let s = *self.slots.entry((r as u32, c as u32)).or_insert(next);
        if s == next {
            self.entries.push((r as u32, c as u32));
        }
        s as usize
    }
    pub fn find(&self, r: usize, c: usize) -> Option<usize> {
        if let Some((head,links))=&self.stencil {
            let mut k=*head.get(r)?;
            while k!=u32::MAX {
                if self.entries[k as usize].1==c as u32 {return Some(k as usize);}
                k=links[k as usize];
            }
            return None;
        }
        self.slots.get(&(r as u32, c as u32)).map(|s| *s as usize)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    /// The pattern in compressed columns (rows sorted within a column), and
    /// the position of each slot in it.
    pub fn columns(&self) -> (SymbolicSparseColMat<usize>, Vec<usize>) {
        let n = self.n;
        let (col_ptr,rows)=self.compressed(|r,c|(c as usize,r));
        let mut row_idx=Vec::with_capacity(rows.len());
        let mut place=vec![0;rows.len()];
        for (k,(r,slot)) in rows.into_iter().enumerate() {
            row_idx.push(r as usize);
            place[slot as usize]=k;
        }
        (SymbolicSparseColMat::<usize>::new_checked(n,n,col_ptr,None,row_idx),place)
    }
    /// Bucket entries by their outer index, then sort just the short inner
    /// lists. Keep the original slot alongside each reordered coordinate.
    pub fn compressed(&self,indices:impl Fn(u32,u32)->(usize,u32)) -> (Vec<usize>,Vec<(u32,u32)>) {
        let mut starts=vec![0;self.n+1];
        for &(r,c) in &self.entries {starts[indices(r,c).0+1]+=1;}
        for i in 0..self.n {starts[i+1]+=starts[i];}
        let mut next=starts[..self.n].to_vec();
        let mut entries=vec![(0,0);self.len()];
        for (s,&(r,c)) in self.entries.iter().enumerate() {
            let (outer,inner)=indices(r,c);
            entries[next[outer]]=(inner,s as u32);
            next[outer]+=1;
        }
        for w in starts.windows(2) {entries[w[0]..w[1]].sort_unstable();}
        (starts,entries)
    }
    /// The number of updates an elimination of this pattern takes when the
    /// pivots are taken in an order of least fill-in, counted without doing
    /// it: faer's approximate minimum-degree ordering of the pattern of
    /// `A + A^T` returns the count. The recorded program holds about as
    /// many (its pivot search follows the same rule).
    pub fn predicted_updates(&self) -> Result<f64> {
        Ok(self.minimum_degree_order()?.1)
    }
    /// Symmetric fill-reducing permutation and the estimated LU update count.
    pub fn minimum_degree_order(&self) -> Result<(Vec<usize>,f64)> {
        let n = self.n;
        let (structure, _) = self.columns();
        let (mut perm, mut inverse) = (vec![0usize; n], vec![0usize; n]);
        let mut work = MemBuffer::try_new(faer_amd::order_scratch::<usize>(n, self.len())).map_err(|e| anyhow!("ordering of {n} unknowns: {e:?}"))?;
        let count = faer_amd::order(&mut perm, &mut inverse, structure.as_ref(), Default::default(), MemStack::new(&mut work)).map_err(|e| anyhow!("ordering of {n} unknowns: {e:?}"))?;
        Ok((perm,count.n_mult_subs_lu))
    }
}

/// A recorded factorisation (see the module documentation).
#[derive(Clone, Debug)]
pub struct Lu {
    pub n: usize,
    /// Slots of the matrix entries plus the fill-in.
    pub nslots: usize,
    /// Pivot row, column and slot of each elimination step.
    pub prow: Vec<u32>,
    pub pcol: Vec<u32>,
    pub pslot: Vec<u32>,
    /// Per step: the entries below the pivot (slot and row).
    pub lstart: Vec<u32>,
    pub lslot: Vec<u32>,
    pub lrow: Vec<u32>,
    /// Per step: the entries of the pivot row right of the pivot (slot and column).
    pub ustart: Vec<u32>,
    pub uslot: Vec<u32>,
    pub ucol: Vec<u32>,
    /// Per step: the slot each update lands in, `l` entries x `u` entries.
    pub tstart: Vec<u32>,
    pub tslot: Vec<u32>,
    /// Per step: the updates that went into its pivot, as the slots of
    /// their two factors (an entry below an earlier pivot and one of that
    /// pivot's row). [`Lu::factor`] reads from them what the pivot may have
    /// cancelled from.
    pub cstart: Vec<u32>,
    pub cl: Vec<u32>,
    pub cu: Vec<u32>,
    /// The analysis found no better pivot at some step than one that had
    /// lost the digits [`CANCELLED`] asks for.
    pub weak: bool,
}

/// A pivot fell below the tolerance during [`Lu::factor`]: analyse again
/// with the current values.
#[derive(Debug, Clone, Copy)]
pub struct SmallPivot {
    pub step: usize,
}

/// Relative pivot threshold of the analysis.
const THRESHOLD: f64 = 1e-3;
/// Columns and rows of the fewest entries in which a pivot is searched.
const SEARCH: usize = 4;
/// Entries of a column from which a pivot alone in its row is taken at any size.
const LONG_COLUMN: usize = 64;
/// A pivot this far below its row is a failed refactorisation.
const REFACTOR_TOL: f64 = 1e-11;
/// An entry smaller than this fraction of the largest update that went into
/// it has lost thirteen of its sixteen digits to cancellation: the pivot
/// search passes it over while another entry offers itself, and a recorded
/// pivot that falls to it asks for a new analysis.
const CANCELLED: f64 = 1e-13;
/// What rounding can leave of an entry that has cancelled altogether, as a
/// fraction of the sum of the sizes of the updates that went into it: each
/// update rounds its product and its difference and carries the rounding of
/// its two factors, four units of rounding (two of the machine precision)
/// in all. An entry within this of zero is no pivot at all, and a matrix
/// that offers nothing else is singular. An entry above it is a number,
/// with few digits. SPICE takes such pivots (it tests against a fixed
/// 1e-13 S), and the iteration that uses the solution corrects what the
/// digits leave.
const ROUNDING: f64 = 2.0 * f64::EPSILON;
/// Updates per matrix entry (as [`Pattern::predicted_updates`] counts them)
/// above which the recorded program gives way to faer's supernodal
/// factorisation. Measured with `examples/lu_bench.rs` on resistor meshes:
/// at 60 x 60 nodes (111 per entry) the program refactorises in 1.3 ms and
/// faer in 1.6 ms; at 70 x 70 (135 per entry) in 2.5 ms and 2.2 ms; at
/// 200 x 200 (595 per entry) in 86 ms and 34 ms, and recording the program
/// takes 2.8 s there against 56 ms for faer's ordering. Circuits without
/// such meshes stay below one update per entry.
pub const LONG: usize = 128;
/// Matrices up to this size are not asked: no elimination of them is long.
const SMALL: usize = 100;

impl Lu {
    /// Factorise `values` (one per pattern slot) and record the program.
    /// Returns the program and the factorised values (fill-in included).
    /// `names` labels the unknowns for the error of a singular matrix.
    pub fn analyze<T: Num>(pattern: &Pattern, values: &[T], names: &dyn Fn(usize) -> String) -> Result<(Lu, Vec<T>)> {
        match Lu::analyze_within(pattern, values, names, u32::MAX as usize)? {
            Some(done) => Ok(done),
            None => bail!("the elimination of this matrix of {} unknowns takes more than {} updates: too long to record", pattern.n, u32::MAX),
        }
    }

    /// [`Lu::analyze`] that gives up (`None`) once the program holds more
    /// than `budget` updates.
    pub fn analyze_within<T: Num>(pattern: &Pattern, values: &[T], names: &dyn Fn(usize) -> String, budget: usize) -> Result<Option<(Lu, Vec<T>)>> {
        let n = pattern.n;
        // the program indexes its arrays with 32 bits
        let budget = budget.min(u32::MAX as usize);
        let mut v: Vec<T> = values.to_vec();
        let mut rows: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); n];
        let mut cols: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); n];
        for (s, &(r, c)) in pattern.entries.iter().enumerate() {
            rows[r as usize].insert(c, s as u32);
            cols[c as usize].insert(r, s as u32);
        }
        let mut lu = Lu { n, nslots: 0, prow: vec![], pcol: vec![], pslot: vec![], lstart: vec![0], lslot: vec![], lrow: vec![], ustart: vec![0], uslot: vec![], ucol: vec![], tstart: vec![0], tslot: vec![], cstart: vec![0], cl: vec![], cu: vec![], weak: false };
        let mut row_done = vec![false; n];
        let mut col_done = vec![false; n];
        // An entry that has cancelled offers no pivot while another entry does, and a matrix whose
        // remaining entries are all within rounding of zero is singular. What an entry may have cancelled
        // from is the largest update that went into it: the entries of one column can differ by more
        // than 13 orders of magnitude without any cancellation (a compiled model's internal equations
        // beside a capacitance at a low frequency), so the scale is kept per entry and not per column.
        let mut scale: Vec<f64> = vec![0.0; v.len()];
        // (and the sum of the sizes of those updates, for the test against rounding)
        let mut total: Vec<f64> = vec![0.0; v.len()];
        let carries = |m: f64, scale: f64| m > CANCELLED * scale;
        // the largest remaining entry of each column that carries a value, kept up to date: the pivot search asks for it per candidate
        let mut colmax = vec![0.0f64; n];
        for (s, &(_, c)) in pattern.entries.iter().enumerate() {
            colmax[c as usize] = colmax[c as usize].max(v[s].mag());
        }
        // Active columns and rows ordered by their number of entries. The
        // pivot of a step is searched in the few columns and the few rows
        // with the fewest entries (a limited Markowitz search): an entry of a
        // column with `nc` entries and a row with `nr` creates at most
        // `(nc - 1) (nr - 1)` fill-ins, so the best pivots are there, and the
        // search does not grow with the size of the matrix.
        let mut col_order: BTreeSet<(u32, u32)> = (0..n).map(|c| (cols[c].len() as u32, c as u32)).collect();
        let mut row_order: BTreeSet<(u32, u32)> = (0..n).map(|r| (rows[r].len() as u32, r as u32)).collect();
        for step in 0..n {
            // Markowitz: the entry that creates the least fill-in among those
            // large enough in their column; the diagonal, then the larger
            // entry, win ties
            // (pivot, its cost, whether it is on the diagonal, its magnitude)
            let mut best: (Option<(usize, usize, u32)>, usize, bool, f64) = (None, usize::MAX, false, 0.0);
            let consider = |best: &mut (Option<(usize, usize, u32)>, usize, bool, f64), r: usize, c: usize, s: u32, cmax: f64, v: &[T]| {
                let m = v[s as usize].mag();
                // (The only entry of its row, as of the equation of a voltage source, changes no other entry
                // when it is eliminated, however large the ones in its column are: nothing can grow. Left for
                // later, the column of a supply net would be searched for its largest entry at every step. A
                // short column costs nothing to search, and what is in it is best eliminated by its size:
                // the current of the source then has the same rounding in every iteration of an operating
                // point.)
                let alone = rows[r].len() == 1 && cols[c].len() > LONG_COLUMN;
                if (m < THRESHOLD * cmax && !alone) || !carries(m, scale[s as usize]) {
                    return;
                }
                let cost = (rows[r].len() - 1) * (cols[c].len() - 1);
                let diag = r == c;
                if cost < best.1 || (cost == best.1 && ((diag && !best.2) || (diag == best.2 && m > best.3))) {
                    *best = (Some((r, c, s)), cost, diag, m);
                }
            };
            // `limit` columns and rows are looked at; all of them when nothing passes (a
            // matrix whose sparsest lines have cancelled)
            for limit in [SEARCH, usize::MAX] {
                let mut seen = 0;
                for &(_, c) in col_order.iter() {
                    let c = c as usize;
                    let cmax = colmax[c];
                    // a column whose entries have cancelled to rounding offers no pivot
                    if !(cmax > 0.0) {
                        continue;
                    }
                    for (&r, &s) in &cols[c] {
                        consider(&mut best, r as usize, c, s, cmax, &v);
                    }
                    seen += 1;
                    if seen >= limit {
                        break;
                    }
                }
                let mut seen = 0;
                for &(_, r) in row_order.iter() {
                    for (&c, &s) in &rows[r as usize] {
                        let cmax = colmax[c as usize];
                        if cmax > 0.0 {
                            consider(&mut best, r as usize, c as usize, s, cmax, &v);
                        }
                    }
                    seen += 1;
                    if seen >= limit {
                        break;
                    }
                }
                if best.0.is_some() {
                    break;
                }
            }
            let mut best = best.0;
            if best.is_none() {
                // Every entry left has cancelled below `CANCELLED`. One that is still more than rounding
                // is a pivot with few digits (conductances thirteen orders of magnitude apart at one
                // node): the largest of its column among those, at the least fill-in.
                let mut found: (Option<(usize, usize, u32)>, usize, f64) = (None, usize::MAX, 0.0);
                for c in (0..n).filter(|c| !col_done[*c]) {
                    let real = |s: &u32| v[*s as usize].mag() > ROUNDING * total[*s as usize];
                    let cmax = cols[c].values().filter(|s| real(s)).map(|s| v[*s as usize].mag()).fold(0.0f64, f64::max);
                    for (&r, &s) in cols[c].iter().filter(|(_, s)| real(s)) {
                        let m = v[s as usize].mag();
                        let cost = (rows[r as usize].len() - 1) * (cols[c].len() - 1);
                        if m >= THRESHOLD * cmax && (cost < found.1 || (cost == found.1 && m > found.2)) {
                            found = (Some((r as usize, c, s)), cost, m);
                        }
                    }
                }
                best = found.0;
                lu.weak |= best.is_some();
            }
            let Some((r, c, ps)) = best else {
                // no usable pivot: name an unknown that is left without an equation
                let who = (0..n).find(|c| !col_done[*c]).map(names).unwrap_or_default();
                bail!("singular matrix at elimination step {step}: {who} cannot be determined (a node without a DC path to ground, a loop of voltage sources or inductors, or a cut-set of current sources)");
            };
            row_done[r] = true;
            col_done[c] = true;
            lu.prow.push(r as u32);
            lu.pcol.push(c as u32);
            lu.pslot.push(ps);
            // remove the pivot row and column from the active structure
            let prow: Vec<(u32, u32)> = rows[r].iter().filter(|(cc, _)| **cc as usize != c).map(|(a, b)| (*a, *b)).collect();
            let pcol: Vec<(u32, u32)> = cols[c].iter().filter(|(rr, _)| **rr as usize != r).map(|(a, b)| (*a, *b)).collect();
            // the lines this step changes leave the two orders, and come back with their new counts
            col_order.remove(&(cols[c].len() as u32, c as u32));
            row_order.remove(&(rows[r].len() as u32, r as u32));
            for (cc, _) in &prow {
                col_order.remove(&(cols[*cc as usize].len() as u32, *cc));
            }
            for (rr, _) in &pcol {
                row_order.remove(&(rows[*rr as usize].len() as u32, *rr));
            }
            for (cc, _) in &prow {
                cols[*cc as usize].remove(&(r as u32));
            }
            for (rr, _) in &pcol {
                rows[*rr as usize].remove(&(c as u32));
            }
            rows[r].clear();
            cols[c].clear();
            let piv = v[ps as usize];
            for (cc, us) in &prow {
                lu.uslot.push(*us);
                lu.ucol.push(*cc);
            }
            for (rr, ls) in &pcol {
                let m = v[*ls as usize] / piv;
                v[*ls as usize] = m;
                lu.lslot.push(*ls);
                lu.lrow.push(*rr);
                for (cc, us) in &prow {
                    let t = match rows[*rr as usize].get(cc) {
                        Some(t) => *t,
                        None => {
                            let t = v.len() as u32;
                            v.push(T::default());
                            scale.push(0.0);
                            total.push(0.0);
                            rows[*rr as usize].insert(*cc, t);
                            cols[*cc as usize].insert(*rr, t);
                            t
                        }
                    };
                    let upd = m * v[*us as usize];
                    v[t as usize] -= upd;
                    scale[t as usize] = scale[t as usize].max(upd.mag());
                    total[t as usize] += upd.mag();
                    lu.tslot.push(t);
                }
            }
            for (cc, _) in &prow {
                col_order.insert((cols[*cc as usize].len() as u32, *cc));
                colmax[*cc as usize] = cols[*cc as usize].values().map(|s| (v[*s as usize].mag(), scale[*s as usize])).filter(|(m, sc)| carries(*m, *sc)).map(|(m, _)| m).fold(0.0f64, f64::max);
            }
            for (rr, _) in &pcol {
                row_order.insert((rows[*rr as usize].len() as u32, *rr));
            }
            if lu.tslot.len() > budget || v.len() > u32::MAX as usize {
                return Ok(None);
            }
            lu.lstart.push(lu.lslot.len() as u32);
            lu.ustart.push(lu.uslot.len() as u32);
            lu.tstart.push(lu.tslot.len() as u32);
        }
        lu.nslots = v.len();
        // the updates that went into each pivot, for the same test when the program is replayed
        let mut step_of = vec![u32::MAX; v.len()];
        for (k, s) in lu.pslot.iter().enumerate() {
            step_of[*s as usize] = k as u32;
        }
        let mut into: Vec<Vec<(u32, u32)>> = vec![vec![]; n];
        for k in 0..n {
            let (u0, u1) = (lu.ustart[k] as usize, lu.ustart[k + 1] as usize);
            let mut t = lu.tstart[k] as usize;
            for l in lu.lstart[k] as usize..lu.lstart[k + 1] as usize {
                for u in u0..u1 {
                    let step = step_of[lu.tslot[t] as usize];
                    if step != u32::MAX {
                        into[step as usize].push((lu.lslot[l], lu.uslot[u]));
                    }
                    t += 1;
                }
            }
        }
        for pairs in &into {
            for (l, u) in pairs {
                lu.cl.push(*l);
                lu.cu.push(*u);
            }
            lu.cstart.push(lu.cl.len() as u32);
        }
        Ok(Some((lu, v)))
    }

    /// Factorise new values in place with the recorded program. `values`
    /// holds the matrix entries in the first slots; the fill-in slots must be
    /// zero.
    pub fn factor<T: Num>(&self, v: &mut [T]) -> Result<(), SmallPivot> {
        self.replay(v, false)
    }

    /// The same, with the test of cancellation of the analysis when `strict`
    /// (see [`Solver::strict`]).
    fn replay<T: Num>(&self, v: &mut [T], strict: bool) -> Result<(), SmallPivot> {
        debug_assert_eq!(v.len(), self.nslots);
        let mut row: Vec<T> = Vec::new();
        for k in 0..self.n {
            let piv = v[self.pslot[k] as usize];
            let above = &self.uslot[self.ustart[k] as usize..self.ustart[k + 1] as usize];
            let below = &self.lslot[self.lstart[k] as usize..self.lstart[k + 1] as usize];
            // (the row of the pivot: the updates change none of it)
            row.clear();
            row.extend(above.iter().map(|s| v[*s as usize]));
            // (a pivot alone in its row changes no other entry, whatever its size)
            let big = if row.is_empty() { 0.0 } else { row.iter().map(|x| x.mag()).chain(below.iter().map(|s| v[*s as usize].mag())).fold(0.0, f64::max) };
            if !(piv.mag() > REFACTOR_TOL * big) || piv.mag() == 0.0 || (strict && self.cancelled(k, piv, v)) {
                return Err(SmallPivot { step: k });
            }
            let mut t = self.tstart[k] as usize;
            for l in below {
                let m = v[*l as usize] / piv;
                v[*l as usize] = m;
                for (s, x) in self.tslot[t..t + row.len()].iter().zip(&row) {
                    v[*s as usize] -= m * *x;
                }
                t += row.len();
            }
        }
        Ok(())
    }

    /// The same test of cancellation as in the analysis: a pivot within
    /// rounding of zero, or (when the analysis found pivots with all their
    /// digits) one that has lost them, sends the matrix to a new analysis.
    /// (Apart from the loop over the pivots, which a transient repeats
    /// without it.)
    #[inline(never)]
    fn cancelled<T: Num>(&self, k: usize, piv: T, v: &[T]) -> bool {
        let went = self.cstart[k] as usize..self.cstart[k + 1] as usize;
        if went.is_empty() {
            return false;
        }
        let (mut scale, mut total) = (0.0f64, 0.0f64);
        for (l, u) in self.cl[went.clone()].iter().zip(&self.cu[went]) {
            let upd = (v[*l as usize] * v[*u as usize]).mag();
            scale = scale.max(upd);
            total += upd;
        }
        let left = piv.mag();
        left.is_nan() || left <= ROUNDING * total || (!self.weak && left <= CANCELLED * scale)
    }

    /// Solve with factorised values: `rhs` is overwritten by the solution.
    pub fn solve<T: Num>(&self, v: &[T], rhs: &mut [T]) {
        let n = self.n;
        for k in 0..n {
            let b = rhs[self.prow[k] as usize];
            for l in self.lstart[k] as usize..self.lstart[k + 1] as usize {
                let upd = v[self.lslot[l] as usize] * b;
                rhs[self.lrow[l] as usize] -= upd;
            }
        }
        let mut x = vec![T::default(); n];
        for k in (0..n).rev() {
            let mut s = rhs[self.prow[k] as usize];
            for u in self.ustart[k] as usize..self.ustart[k + 1] as usize {
                s -= v[self.uslot[u] as usize] * x[self.ucol[u] as usize];
            }
            x[self.pcol[k] as usize] = s / v[self.pslot[k] as usize];
        }
        rhs.copy_from_slice(&x);
    }

    /// Solve the transposed system (the adjoint of noise and sensitivity
    /// analyses) with factorised values.
    pub fn solve_transposed<T: Num>(&self, v: &[T], rhs: &mut [T]) {
        let n = self.n;
        // A = P^T L U Q^T in pivot order; A^T y = b: first U^T, then L^T
        let mut w = vec![T::default(); n];
        for k in 0..n {
            let s = rhs[self.pcol[k] as usize] / v[self.pslot[k] as usize];
            w[k] = s;
            for u in self.ustart[k] as usize..self.ustart[k + 1] as usize {
                let upd = v[self.uslot[u] as usize] * s;
                rhs[self.ucol[u] as usize] -= upd;
            }
        }
        let mut y = vec![T::default(); n];
        for k in (0..n).rev() {
            let mut s = w[k];
            for l in self.lstart[k] as usize..self.lstart[k + 1] as usize {
                s -= v[self.lslot[l] as usize] * y[self.lrow[l] as usize];
            }
            y[self.prow[k] as usize] = s;
        }
        rhs.copy_from_slice(&y);
    }

    /// One step of iterative refinement of the solution `x` of `A x = b`
    /// (of `A^T x = b` when `transposed`): the residual, formed with the
    /// entries `a` of the matrix as they were before the factorisation (by
    /// pattern slot), is solved with the factorised values `v` and added
    /// to `x`.
    ///
    /// The program eliminates in the order that keeps the matrix sparse,
    /// and that order can add a small entry to a much larger update: once
    /// the currents of the inductors at a node are eliminated, the
    /// capacitance there is added to their admittance `1 / (j w L)`, and
    /// its digits below the rounding of the sum are gone. The factors are
    /// then those of a matrix whose large entries are right to rounding
    /// and whose small ones are not, which no pivot threshold sees, and at
    /// a sharp resonance the solution depends on exactly those digits. A
    /// solution refined once with the residual of the entries themselves
    /// has the error of a matrix in which every entry is perturbed by its
    /// own rounding only (R. D. Skeel, "Iterative refinement implies
    /// numerical stability for Gaussian elimination", Math. Comp. 35, 1980;
    /// M. Arioli, J. W. Demmel and I. S. Duff, "Solving sparse linear
    /// systems with sparse backward error", SIAM J. Matrix Anal. Appl. 10,
    /// 1989): what LAPACK's expert drivers and UMFPACK do after a solve.
    pub fn refine<T: Num>(&self, pattern: &Pattern, a: &[T], v: &[T], b: &[T], x: &mut [T], transposed: bool) {
        let mut r = b.to_vec();
        subtract_product(pattern, a, x, &mut r, transposed);
        if transposed {
            self.solve_transposed(v, &mut r);
        } else {
            self.solve(v, &mut r);
        }
        for (x, d) in x.iter_mut().zip(r) {
            *x += d;
        }
    }
}

/// `r -= A x` (`r -= A^T x` when `transposed`) with the entries `a` of the
/// matrix by pattern slot: the residual of [`Lu::refine`].
pub fn subtract_product<T: Num>(pattern: &Pattern, a: &[T], x: &[T], r: &mut [T], transposed: bool) {
    for (a, &(i, j)) in a.iter().zip(&pattern.entries) {
        let (i, j) = if transposed { (j as usize, i as usize) } else { (i as usize, j as usize) };
        r[i] -= *a * x[j];
    }
}

/// faer's sparse LU of a matrix with the same pattern: the columns ordered
/// for little fill-in (COLAMD), the numbers factorised column by column or,
/// where the fill-in forms dense blocks, block by block (supernodes), with
/// partial pivoting at every factorisation.
pub struct General<T: Num> {
    /// The pattern in compressed columns, and where each slot sits in it.
    structure: SymbolicSparseColMat<usize>,
    place: Vec<usize>,
    columns: Vec<T>,
    symbolic: faer_lu::SymbolicLu<usize>,
    numeric: faer_lu::NumericLu<usize, T>,
    work: MemBuffer,
}

impl<T: Num> General<T> {
    /// The ordering and the symbolic factorisation of a pattern. With
    /// `supernodes` the factorisation is by blocks whatever the pattern
    /// (for the patterns whose fill-in forms dense blocks; it is slow on
    /// others); without, faer chooses between columns and blocks by its own
    /// estimate.
    pub fn new(pattern: &Pattern, supernodes: bool) -> Result<General<T>> {
        let n = pattern.n;
        let (structure, place) = pattern.columns();
        let threshold = if supernodes { faer::sparse::linalg::SupernodalThreshold::FORCE_SUPERNODAL } else { faer::sparse::linalg::SupernodalThreshold::AUTO };
        let params = faer_lu::LuSymbolicParams { supernodal_flop_ratio_threshold: threshold, ..Default::default() };
        let symbolic = faer_lu::factorize_symbolic_lu(structure.as_ref(), params).map_err(|e| anyhow!("sparse LU of {n} unknowns: {e:?}"))?;
        // one thread: the blocks of a circuit matrix are too small to share out
        let work = symbolic.factorize_numeric_lu_scratch::<T>(Par::Seq, Default::default());
        let work = MemBuffer::try_new(work).map_err(|e| anyhow!("sparse LU of {n} unknowns: {e:?}"))?;
        Ok(General { structure, columns: vec![T::default(); place.len()], place, symbolic, numeric: faer_lu::NumericLu::new(), work })
    }

    /// Factorise new values (one per pattern slot) without the check of
    /// [`General::factor`]: for a caller whose matrices are badly scaled by
    /// design and who checks the solution itself.
    pub fn factor_unchecked(&mut self, values: &[T]) -> Result<(), Singular> {
        for (x, k) in values.iter().zip(&self.place) {
            self.columns[*k] = *x;
        }
        let a = SparseColMatRef::<'_, usize, T>::new(self.structure.as_ref(), &self.columns);
        if self.symbolic.factorize_numeric_lu(&mut self.numeric, a, Par::Seq, MemStack::new(&mut self.work), Default::default()).is_err() {
            return Err(Singular);
        }
        Ok(())
    }

    /// Factorise new values (one per pattern slot).
    pub fn factor(&mut self, values: &[T]) -> Result<(), Singular> {
        self.factor_unchecked(values)?;
        // A pivot that is zero, or zero to rounding, raises no error in a
        // factorisation with partial pivoting: it shows in a solution. The
        // system whose solution is all ones is solved as the check.
        let n = self.structure.nrows();
        let mut probe = vec![T::default(); n];
        for (s, x) in values.iter().enumerate() {
            probe[self.structure.row_idx()[self.place[s]]] += *x;
        }
        self.solve(&mut probe, false);
        let one = T::from_f64(1.0);
        if probe.iter().all(|x| (*x - one).mag() < PROBE) { Ok(()) } else { Err(Singular) }
    }

    /// Solve with the last factorisation (`transposed`: the transposed
    /// system): `rhs` is overwritten by the solution.
    pub fn solve(&self, rhs: &mut [T], transposed: bool) {
        let n = rhs.len();
        let lu = faer_lu::LuRef::<'_, usize, T>::new_unchecked(&self.symbolic, &self.numeric);
        let x = MatMut::from_column_major_slice_mut(rhs, n, 1);
        if transposed {
            let mut work = MemBuffer::new(self.symbolic.solve_transpose_in_place_scratch::<T>(1, Par::Seq));
            lu.solve_transpose_in_place_with_conj(Conj::No, x, Par::Seq, MemStack::new(&mut work));
        } else {
            let mut work = MemBuffer::new(self.symbolic.solve_in_place_scratch::<T>(1, Par::Seq));
            lu.solve_in_place_with_conj(Conj::No, x, Par::Seq, MemStack::new(&mut work));
        }
    }
}

impl General<f64> {
    /// One residual correction recovers small responses hidden by roundoff
    /// in sparse triangular substitution. Retain rounding from products and
    /// sums while evaluating b - A x in the numerical matrix's column order.
    pub fn refine_solution(&self,rhs:&[f64],solution:&mut [f64]) {
        let mut residual=rhs.to_vec();
        let mut error=vec![0.;rhs.len()];
        let starts=self.structure.col_ptr();
        let rows=self.structure.row_idx();
        for (c,&x) in solution.iter().enumerate() {
            for k in starts[c]..starts[c+1] {
                let r=rows[k];
                let a=-self.columns[k];
                let term=a*x;
                let next=residual[r]+term;
                error[r]+=a.mul_add(x,-term)+if residual[r].abs()>=term.abs() {
                    (residual[r]-next)+term
                } else {(term-next)+residual[r]};
                residual[r]=next;
            }
        }
        for (r,e) in residual.iter_mut().zip(error) {*r+=e;}
        self.solve(&mut residual,false);
        for (x,dx) in solution.iter_mut().zip(residual) {*x+=dx;}
    }
}

/// [`General::factor`] found the matrix singular, or singular to rounding.
#[derive(Debug, Clone, Copy)]
pub struct Singular;

/// How far the solution of the check system of [`General::factor`] may be
/// from one. The error of a solution is the rounding (1e-16) times the
/// condition of the matrix: beyond this distance no digit of a solution
/// would be right.
const PROBE: f64 = 1e4;

/// The error of a singular matrix when the general factorisation finds it:
/// an unknown that no equation holds, or that appears in no equation, is
/// named.
fn singular<T: Num>(pattern: &Pattern, values: &[T], names: &dyn Fn(usize) -> String) -> anyhow::Error {
    let (mut row, mut col) = (vec![0.0f64; pattern.n], vec![0.0f64; pattern.n]);
    for (x, &(r, c)) in values.iter().zip(&pattern.entries) {
        row[r as usize] = row[r as usize].max(x.mag());
        col[c as usize] = col[c as usize].max(x.mag());
    }
    let who = (0..pattern.n).find(|i| col[*i] == 0.0 || !col[*i].is_finite()).or_else(|| (0..pattern.n).find(|i| row[*i] == 0.0 || !row[*i].is_finite()));
    let who = who.map(names).unwrap_or_else(|| "an unknown".into());
    anyhow!("singular matrix: {who} cannot be determined (a node without a DC path to ground, a loop of voltage sources or inductors, or a cut-set of current sources)")
}

/// Which factorisation a [`Solver`] uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    /// The recorded program, or faer's supernodal factorisation for a
    /// pattern whose elimination is long ([`LONG`]).
    #[default]
    Auto,
    /// The recorded program ([`Lu`]).
    Program,
    /// faer's sparse LU ([`General`]) as it configures itself: with partial
    /// pivoting at every factorisation, for a circuit whose recorded pivots
    /// keep failing.
    General,
    /// faer's sparse LU by supernodes: what `Auto` takes for a long pattern.
    Supernodal,
}

impl Method {
    /// One of the two factorisations of faer.
    pub fn is_general(self) -> bool {
        matches!(self, Method::General | Method::Supernodal)
    }
}

/// A matrix with its factorisation: stamp, factor, solve; the analysis is
/// redone when a recorded pivot becomes too small.
pub struct Solver<T: Num> {
    pub pattern: Pattern,
    /// Matrix values (pattern slots, then fill-in).
    pub values: Vec<T>,
    /// The factorisation to use; [`Method::Auto`] unless a test or a
    /// measurement asks for one.
    pub method: Method,
    /// Do not factorise a matrix equal to the last one factorised. The
    /// circuit of linear elements sets this: its matrix changes with the
    /// time step only, and comparing the numbers costs far less than
    /// factorising them.
    pub reuse: bool,
    /// Apply the test of cancellation of the analysis to a replayed
    /// elimination as well, so that what is called singular does not depend
    /// on the matrices solved before. The equations of a DC solution ask for
    /// it: a node they do not determine has no voltage. In a time step such
    /// a node is ordinary (the two plates of a capacitor between open
    /// switches: `C / h` in every entry, and beside it a leak that rounding
    /// swallows when `h` is short), what the step needs of it is the charge
    /// on the capacitor, which is determined, and shortening the step makes
    /// the pivot only smaller.
    pub strict: bool,
    /// Refine every solution once with the residual of the matrix as it was
    /// stamped (see [`Lu::refine`]). The solver of the small-signal
    /// equations sets this: a linear system that is solved once has nothing
    /// after it that would correct the digits an elimination order lost,
    /// where a Newton iteration ends on the residual of the circuit itself.
    pub refine: bool,
    lu: Option<std::sync::Arc<Lu>>,
    factored: Vec<T>,
    /// faer's factorisation, and whether it is by supernodes.
    general: Option<(General<T>, bool)>,
    /// The values of the last factorisation, kept for `reuse` and `refine`.
    last: Vec<T>,
    names: Vec<String>,
    /// Number of full analyses done (pivot searches, orderings).
    pub analyses: usize,
    /// Number of factorisations done (those that `reuse` saved are not counted).
    pub factorisations: usize,
}

/// A time step keeps its numerical factors while later steps reuse the ordering.
pub(crate) enum StepFactor {
    Program(std::sync::Arc<Lu>, Vec<f64>),
    General(General<f64>),
}

impl StepFactor {
    pub fn transpose(&self, rhs: &mut [f64]) {
        match self {
            Self::Program(lu, values) => lu.solve_transposed(values,rhs),
            Self::General(g) => g.solve(rhs,true),
        }
    }

    pub fn solve(&self, rhs: &mut [f64]) {
        match self {
            Self::Program(lu, values) => lu.solve(values, rhs),
            Self::General(g) => g.solve(rhs, false),
        }
    }
}

impl Solver<f64> {
    pub(crate) fn save_factor(&mut self) -> StepFactor {
        if let Some(lu) = &self.lu {
            StepFactor::Program(lu.clone(), self.factored.clone())
        } else {
            self.last.clear();
            StepFactor::General(self.general.take().expect("factor before saving").0)
        }
    }
}

impl<T: Num> Solver<T> {
    pub fn new(pattern: Pattern, names: Vec<String>) -> Solver<T> {
        let len = pattern.len();
        Solver { pattern, values: vec![T::default(); len], method: Method::Auto, reuse: false, strict: false, refine: false, lu: None, factored: vec![], general: None, last: vec![], names, analyses: 0, factorisations: 0 }
    }
    pub fn n(&self) -> usize {
        self.pattern.n
    }
    pub fn clear(&mut self) {
        let len = self.pattern.len();
        self.values.clear();
        self.values.resize(len, T::default());
    }
    #[inline]
    pub fn add(&mut self, slot: usize, x: T) {
        self.values[slot] += x;
    }
    /// The recorded program of the last analysis (none when the general
    /// factorisation is in use).
    pub fn program(&self) -> Option<&Lu> {
        self.lu.as_deref()
    }
    /// The factorisation in use: [`Method::Auto`] before the first one.
    pub fn in_use(&self) -> Method {
        match (&self.general, &self.lu) {
            (Some((_, true)), _) => Method::Supernodal,
            (Some((_, false)), _) => Method::General,
            (None, Some(_)) => Method::Program,
            (None, None) => Method::Auto,
        }
    }
    /// Factorise the current values.
    pub fn factor(&mut self) -> Result<()> {
        if self.reuse && self.in_use() != Method::Auto && self.last == self.values {
            return Ok(());
        }
        self.last.clear();
        self.factor_values()?;
        self.factorisations += 1;
        if self.reuse || self.refine {
            self.last.extend_from_slice(&self.values);
        }
        Ok(())
    }
    fn factor_values(&mut self) -> Result<()> {
        let names = &self.names;
        let name = |i: usize| names.get(i).cloned().unwrap_or_else(|| format!("unknown {i}"));
        // which factorisation: as asked, or by the work an elimination of the pattern takes
        let mut method = self.method;
        if method == Method::Auto {
            if self.pattern.long.is_none() {
                let long = self.pattern.n > SMALL && self.pattern.predicted_updates()? > (LONG * self.pattern.len()) as f64;
                self.pattern.long = Some(long);
            }
            method = if self.pattern.long == Some(true) { Method::Supernodal } else { Method::Program };
        }
        if method == Method::Program {
            self.general = None;
            if let Some(lu) = &self.lu {
                self.factored.clear();
                self.factored.extend_from_slice(&self.values);
                self.factored.resize(lu.nslots, T::default());
                if lu.replay(&mut self.factored, self.strict).is_ok() {
                    return Ok(());
                }
            }
            // the count was of another ordering: a program several times longer than the limit is given up
            let budget = if self.method == Method::Program { usize::MAX } else { (4 * LONG).saturating_mul(self.pattern.len()) };
            self.analyses += 1;
            match Lu::analyze_within(&self.pattern, &self.values, &name, budget)? {
                Some((lu, f)) => {
                    self.lu = Some(std::sync::Arc::new(lu));
                    self.factored = f;
                    return Ok(());
                }
                None if self.method == Method::Program => bail!("the elimination of this matrix of {} unknowns takes more than {} updates: too long to record", self.pattern.n, u32::MAX),
                None => {
                    self.pattern.long = Some(true);
                    method = Method::Supernodal;
                }
            }
        }
        self.lu = None;
        self.factored = vec![];
        let supernodes = method == Method::Supernodal;
        if !matches!(&self.general, Some((_, s)) if *s == supernodes) {
            self.general = Some((General::new(&self.pattern, supernodes)?, supernodes));
            self.analyses += 1;
        }
        let (g, _) = self.general.as_mut().expect("just made");
        g.factor(&self.values).map_err(|Singular| singular(&self.pattern, &self.values, &name))
    }
    /// Solve with the last factorisation.
    pub fn solve(&self, rhs: &mut [T]) {
        self.solve_refined(rhs, false);
    }
    pub fn solve_transposed(&self, rhs: &mut [T]) {
        self.solve_refined(rhs, true);
    }
    fn substitute(&self, rhs: &mut [T], transposed: bool) {
        match (&self.general, &self.lu, transposed) {
            (Some((g, _)), _, _) => g.solve(rhs, transposed),
            (None, lu, false) => lu.as_ref().expect("factor before solve").solve(&self.factored, rhs),
            (None, lu, true) => lu.as_ref().expect("factor before solve").solve_transposed(&self.factored, rhs),
        }
    }
    /// The solution, refined once when `refine` is set (whichever
    /// factorisation is in use: the step is that of [`Lu::refine`]).
    fn solve_refined(&self, rhs: &mut [T], transposed: bool) {
        if !self.refine {
            return self.substitute(rhs, transposed);
        }
        let mut r = rhs.to_vec();
        self.substitute(rhs, transposed);
        subtract_product(&self.pattern, &self.last, rhs, &mut r, transposed);
        self.substitute(&mut r, transposed);
        for (x, d) in rhs.iter_mut().zip(r) {
            *x += d;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(n: usize, f: impl Fn(usize, usize) -> f64) -> (Pattern, Vec<f64>, Vec<f64>) {
        let mut p = Pattern::new(n);
        let mut v = vec![];
        let mut a = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let x = f(r, c);
                if x != 0.0 {
                    let s = p.slot(r, c);
                    assert_eq!(s, v.len());
                    v.push(x);
                    a[r * n + c] = x;
                }
            }
        }
        (p, v, a)
    }

    /// The node a source holds goes first, also where conductances of a
    /// short time step stand beside the 1 of the source's equation: its
    /// column, with an entry per device at the supply, is gone then.
    #[test]
    fn a_supply_net_leaves_the_matrix_first() {
        let n = 300;
        let (vdd, source) = (n, n + 1);
        let mut p = Pattern::new(n + 2);
        let mut v: Vec<f64> = vec![];
        let mut add = |r: usize, c: usize, x: f64| {
            let s = p.slot(r, c);
            if s == v.len() {
                v.push(0.0);
            }
            v[s] += x;
        };
        for i in 0..n {
            for (a, b, g) in [(i, vdd, 1e7), (i, (i + 1) % n, 1.0 + i as f64)] {
                for (r, c, x) in [(a, a, g), (a, b, -g), (b, a, -g), (b, b, g)] {
                    add(r, c, x);
                }
            }
            add(i, i, 1e7);
        }
        add(vdd, source, 1.0);
        add(source, vdd, 1.0);
        let (lu, f) = Lu::analyze(&p, &v, &|i| i.to_string()).unwrap();
        assert!(lu.pcol[..2].contains(&(vdd as u32)), "{:?}", &lu.pcol[..5]);
        let mut again = v.clone();
        again.resize(lu.nslots, 0.0);
        lu.factor(&mut again).unwrap();
        assert_eq!(f, again);
        let mut x = vec![0.0; n + 2];
        x[source] = 2.0;
        lu.solve(&f, &mut x);
        assert!(x[..n].iter().all(|x| (x - 1.0).abs() < 1e-14) && x[vdd] == 2.0, "{:?}", &x[..3]);
    }

    /// A mesh of `m x m` nodes (a conductance between neighbours, a leak to
    /// ground at every node) and a voltage source at the first node, whose
    /// current is the last unknown: its row and column have a zero diagonal.
    fn mesh<T: Num>(m: usize, conductance: impl Fn(usize) -> T) -> (Pattern, Vec<T>) {
        let n = m * m + 1;
        let mut p = Pattern::new(n);
        let mut v: Vec<T> = vec![];
        let mut add = |r: usize, c: usize, x: T| {
            let s = p.slot(r, c);
            if s == v.len() {
                v.push(x);
            } else {
                v[s] += x;
            }
        };
        let mut k = 0;
        for i in 0..m {
            for j in 0..m {
                let a = i * m + j;
                add(a, a, T::from_f64(1e-3));
                for b in [(i + 1 < m).then_some(a + m), (j + 1 < m).then_some(a + 1)].into_iter().flatten() {
                    let g = conductance(k);
                    k += 1;
                    add(a, a, g);
                    add(b, b, g);
                    add(a, b, -g);
                    add(b, a, -g);
                }
            }
        }
        add(0, n - 1, T::from_f64(1.0));
        add(n - 1, 0, T::from_f64(1.0));
        (p, v)
    }

    /// Largest entry of `A x - b` (of `A^T x - b` when `transposed`).
    fn defect<T: Num>(p: &Pattern, v: &[T], x: &[T], b: &[T], transposed: bool) -> f64 {
        let mut r: Vec<T> = b.iter().map(|y| -*y).collect();
        for (a, &(row, col)) in v.iter().zip(&p.entries) {
            let (row, col) = if transposed { (col as usize, row as usize) } else { (row as usize, col as usize) };
            r[row] += *a * x[col];
        }
        r.iter().fold(0.0, |m, y| m.max(y.mag()))
    }

    fn solver<T: Num>(p: &Pattern, v: &[T], method: Method) -> Solver<T> {
        let mut s = Solver::<T>::new(p.clone(), (0..p.n).map(|i| format!("x{i}")).collect());
        s.method = method;
        s.values.copy_from_slice(v);
        s
    }

    fn both_agree<T: Num>(p: &Pattern, v: &[T], rhs: &[T], general: Method) {
        let (mut a, mut b) = (solver(p, v, Method::Program), solver(p, v, general));
        a.factor().unwrap();
        b.factor().unwrap();
        assert_eq!((a.in_use(), b.in_use()), (Method::Program, general));
        for transposed in [false, true] {
            let (mut x, mut y) = (rhs.to_vec(), rhs.to_vec());
            if transposed {
                a.solve_transposed(&mut x);
                b.solve_transposed(&mut y);
            } else {
                a.solve(&mut x);
                b.solve(&mut y);
            }
            let scale = x.iter().fold(0.0f64, |m, z| m.max(z.mag()));
            assert!(defect(p, v, &y, rhs, transposed) < 1e-9 * scale, "defect of the general factorisation");
            assert!(x.iter().zip(&y).all(|(p, q)| (*p - *q).mag() < 1e-9 * scale), "the two factorisations differ");
        }
        // new numbers in the same pattern: both refactorise
        let v2: Vec<T> = v.iter().enumerate().map(|(i, x)| *x * T::from_f64(1.0 + 0.02 * (i % 7) as f64)).collect();
        for s in [&mut a, &mut b] {
            s.values.copy_from_slice(&v2);
            s.factor().unwrap();
            assert_eq!(s.analyses, 1);
        }
        let (mut x, mut y) = (rhs.to_vec(), rhs.to_vec());
        a.solve(&mut x);
        b.solve(&mut y);
        let scale = x.iter().fold(0.0f64, |m, z| m.max(z.mag()));
        assert!(defect(p, &v2, &y, rhs, false) < 1e-9 * scale);
        assert!(x.iter().zip(&y).all(|(p, q)| (*p - *q).mag() < 1e-9 * scale));
    }

    #[test]
    fn the_general_factorisation_solves_the_same_systems() {
        let (p, v) = mesh(24, |k| 1.0 + 0.1 * (k % 7) as f64);
        let rhs: Vec<f64> = (0..p.n).map(|i| ((i * 37 % 101) as f64 - 50.0) * 1e-2).collect();
        both_agree(&p, &v, &rhs, Method::General);
        both_agree(&p, &v, &rhs, Method::Supernodal);
        // complex numbers: admittances at one frequency
        let (p, v) = mesh(17, |k| Complex64::new(1.0 + 0.1 * (k % 7) as f64, 0.3 * (k % 5) as f64 - 0.4));
        let rhs: Vec<Complex64> = (0..p.n).map(|i| Complex64::new((i % 13) as f64 - 6.0, (i % 5) as f64)).collect();
        both_agree(&p, &v, &rhs, Method::General);
        both_agree(&p, &v, &rhs, Method::Supernodal);
    }

    #[test]
    fn a_long_elimination_goes_to_the_supernodal_factorisation() {
        // a mesh of 110 x 110 nodes: the fill-in of its elimination forms dense blocks
        let (p, v) = mesh(110, |k| 1.0 + 0.1 * (k % 7) as f64);
        assert!(p.predicted_updates().unwrap() > (LONG * p.len()) as f64);
        let mut s = solver(&p, &v, Method::Auto);
        s.factor().unwrap();
        assert_eq!((s.in_use(), s.analyses, s.pattern.long), (Method::Supernodal, 1, Some(true)));
        assert!(s.program().is_none());
        let rhs: Vec<f64> = (0..p.n).map(|i| ((i * 37 % 101) as f64 - 50.0) * 1e-2).collect();
        let mut x = rhs.clone();
        s.solve(&mut x);
        let scale = x.iter().fold(0.0f64, |m, z| m.max(z.abs()));
        assert!(defect(&p, &v, &x, &rhs, false) < 1e-9 * scale);
        // the count is of the pattern: about that of the program which is recorded when asked for
        let (p, v) = mesh(40, |k| 1.0 + 0.1 * (k % 7) as f64);
        let mut s = solver(&p, &v, Method::Auto);
        s.factor().unwrap();
        assert_eq!((s.in_use(), s.pattern.long), (Method::Program, Some(false)));
        let (counted, recorded) = (p.predicted_updates().unwrap(), s.program().unwrap().tslot.len() as f64);
        assert!(counted > 0.5 * recorded && counted < 2.0 * recorded, "{counted} against {recorded}");
        // a long chain stays with the program
        let n = 50_000;
        let mut p = Pattern::new(n);
        let mut v = vec![];
        for i in 0..n {
            for (c, x) in [(i.wrapping_sub(1), -1.0), (i, 2.5), (i + 1, -1.0)] {
                if c < n {
                    assert_eq!(p.slot(i, c), v.len());
                    v.push(x);
                }
            }
        }
        let mut s = solver(&p, &v, Method::Auto);
        s.factor().unwrap();
        assert_eq!(s.in_use(), Method::Program);
        assert!(s.program().unwrap().tslot.len() < n);
    }

    #[test]
    fn entries_far_apart_in_size_are_not_cancellations() {
        // Two unknowns of different kinds: the equation of the first holds a coefficient of 1e6 for the
        // second, whose own equation has 1e-9 (the internal equations of a compiled model beside a
        // capacitance at a low frequency). Nothing cancels: the matrix is triangular. A test of the
        // remaining entry against the largest of its column called it singular.
        let pattern = |entries: &[(usize, usize)]| {
            let mut p = Pattern::new(2);
            for &(r, c) in entries {
                p.slot(r, c);
            }
            p
        };
        let p = pattern(&[(0, 0), (0, 1), (1, 1)]);
        let v = [1.0, 1e6, 1e-9];
        let mut s = solver(&p, &v, Method::Program);
        s.factor().unwrap();
        let mut x = vec![3.0, 2e-9];
        s.solve(&mut x);
        assert!((x[1] - 2.0).abs() < 1e-12 && (x[0] - (3.0 - 2e6)).abs() < 1e-6, "{x:?}");
        // a difference that has cancelled is still one: (1 + 1e6 * 1e-6) - 2 leaves nothing in the last equation
        let p = pattern(&[(0, 0), (0, 1), (1, 0), (1, 1)]);
        let e = solver(&p, &[1.0, 1e6, 1e-6, 1.0], Method::Program).factor().unwrap_err().to_string();
        assert!(e.contains("singular matrix"), "{e}");
    }

    #[test]
    fn a_pivot_with_few_digits_is_one_and_rounding_is_not() {
        // x0 + x1 = b0 and x0 + (1 + d) x1 = b1: the second pivot is what is left of 1 + d - 1. With
        // d = 1e-14 it has two digits left, and they are the matrix's own: the system has the solution
        // x1 = (b1 - b0) / d. With d of one unit of rounding, or none, nothing is left to divide by.
        let mut p = Pattern::new(2);
        for (r, c) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            p.slot(r, c);
        }
        let corner = 1.0 + 1e-14;
        let d = corner - 1.0;
        let mut s = solver(&p, &[1.0, 1.0, 1.0, corner], Method::Program);
        s.factor().unwrap();
        let mut x = vec![0.0, d];
        s.solve(&mut x);
        assert!((x[1] - 1.0).abs() < 1e-12 && (x[0] + 1.0).abs() < 1e-12, "{x:?}");
        for corner in [1.0, 1.0 + f64::EPSILON] {
            let e = solver(&p, &[1.0, 1.0, 1.0, corner], Method::Program).factor().unwrap_err().to_string();
            assert!(e.contains("singular matrix") && e.contains("cannot be determined"), "{corner:e}: {e}");
        }
        // The same answers from a strict solver when the matrix follows another one through the recorded
        // program, whatever that one was: what is singular does not depend on the matrices solved before.
        for before in [3.0, corner] {
            let mut sol = Solver::<f64>::new(p.clone(), vec!["x0".into(), "x1".into()]);
            sol.strict = true;
            let fill = |sol: &mut Solver<f64>, corner: f64| {
                sol.clear();
                for (k, x) in [1.0, 1.0, 1.0, corner].iter().enumerate() {
                    sol.add(k, *x);
                }
            };
            fill(&mut sol, before);
            sol.factor().unwrap();
            fill(&mut sol, corner);
            sol.factor().unwrap();
            let mut x = vec![0.0, d];
            sol.solve(&mut x);
            assert!((x[1] - 1.0).abs() < 1e-12 && (x[0] + 1.0).abs() < 1e-12, "after {before}: {x:?}");
            fill(&mut sol, 1.0);
            let e = sol.factor().unwrap_err().to_string();
            assert!(e.contains("singular matrix"), "after {before}: {e}");
        }
        // Without `strict` a replayed pivot of one unit of rounding is taken, as in a time step that leaves
        // two plates of a capacitor floating: what the equations do determine, x0 + x1 = 1, is right.
        let mut sol = solver(&p, &[1.0, 1.0, 1.0, 3.0], Method::Program);
        sol.factor().unwrap();
        sol.clear();
        for (k, x) in [1.0, 1.0, 1.0, 1.0 + f64::EPSILON].iter().enumerate() {
            sol.add(k, *x);
        }
        sol.factor().unwrap();
        let mut x = vec![1.0, 1.0];
        sol.solve(&mut x);
        assert!((x[0] + x[1] - 1.0).abs() < 1e-12, "{x:?}");
    }

    #[test]
    fn the_general_factorisation_reports_a_singular_matrix() {
        // an unknown that appears in no equation: its column is empty of numbers
        let (p, mut v) = mesh(6, |_| 1.0);
        for (x, &(_, c)) in v.iter_mut().zip(&p.entries) {
            if c == 7 {
                *x = 0.0;
            }
        }
        for method in [Method::Program, Method::General, Method::Supernodal] {
            let e = solver(&p, &v, method).factor().unwrap_err().to_string();
            assert!(e.contains("singular matrix") && e.contains("x7 cannot be determined"), "{method:?}: {e}");
        }
        // two equal equations and no empty line: the equation of node 1 is replaced by that of the source (v0 = ...)
        let (p, mut v) = mesh(6, |_| 1.0);
        for (x, &(r, c)) in v.iter_mut().zip(&p.entries) {
            if r == 1 {
                *x = if c == 0 { 1.0 } else { 0.0 };
            }
        }
        for method in [Method::Program, Method::General, Method::Supernodal] {
            let e = solver(&p, &v, method).factor().unwrap_err().to_string();
            assert!(e.contains("singular matrix") && e.contains("cannot be determined"), "{method:?}: {e}");
        }
    }

    fn residual(a: &[f64], n: usize, x: &[f64], b: &[f64], transposed: bool) -> f64 {
        (0..n).map(|r| ((0..n).map(|c| if transposed { a[c * n + r] } else { a[r * n + c] } * x[c]).sum::<f64>() - b[r]).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn solves_a_sparse_system_with_zero_diagonals() {
        // an MNA-like matrix: conductances, plus a voltage-source row and column with a zero diagonal
        let n = 7;
        let f = |r: usize, c: usize| -> f64 {
            if r == 6 && c == 6 {
                0.0
            } else if (r == 6 && c == 0) || (r == 0 && c == 6) {
                1.0
            } else if r == 6 || c == 6 {
                0.0
            } else if r == c {
                3.0 + r as f64
            } else if r.abs_diff(c) == 1 {
                -1.0
            } else if r.abs_diff(c) == 3 {
                -0.5
            } else {
                0.0
            }
        };
        let (p, v, a) = dense(n, f);
        let (lu, fv) = Lu::analyze(&p, &v, &|i| format!("x{i}")).unwrap();
        let b: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
        let mut x = b.clone();
        lu.solve(&fv, &mut x);
        assert!(residual(&a, n, &x, &b, false) < 1e-12);
        let mut y = b.clone();
        lu.solve_transposed(&fv, &mut y);
        assert!(residual(&a, n, &y, &b, true) < 1e-12);
        // refactor with perturbed values through the recorded program
        let v2: Vec<f64> = v.iter().enumerate().map(|(i, x)| x * (1.0 + 0.01 * (i % 5) as f64)).collect();
        let mut a2 = vec![0.0; n * n];
        for (s, &(r, c)) in p.entries.iter().enumerate() {
            a2[r as usize * n + c as usize] = v2[s];
        }
        let mut f2 = v2.clone();
        f2.resize(lu.nslots, 0.0);
        lu.factor(&mut f2).unwrap();
        let mut x2 = b.clone();
        lu.solve(&f2, &mut x2);
        assert!(residual(&a2, n, &x2, &b, false) < 1e-12);
    }

    #[test]
    fn singular_matrices_name_the_unknown() {
        let (p, v, _) = dense(3, |r, c| if r < 2 && c < 2 { if r == c { 2.0 } else { -1.0 } } else { 0.0 });
        let e = Lu::analyze(&p, &v, &|i| format!("node n{i}")).unwrap_err();
        assert!(format!("{e}").contains("node n2"), "{e}");
    }

    #[test]
    fn solver_reanalyses_when_a_pivot_vanishes() {
        let mut p = Pattern::new(2);
        let s: Vec<usize> = [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|(r, c)| p.slot(*r, *c)).collect();
        let mut sol = Solver::<f64>::new(p, vec!["a".into(), "b".into()]);
        for (i, x) in [4.0, 1.0, 1.0, 3.0].iter().enumerate() {
            sol.add(s[i], *x);
        }
        sol.factor().unwrap();
        let mut b = [1.0, 2.0];
        sol.solve(&mut b);
        assert!((4.0 * b[0] + b[1] - 1.0).abs() < 1e-14 && (b[0] + 3.0 * b[1] - 2.0).abs() < 1e-14);
        // now the old pivots vanish: the solver must find new ones
        sol.clear();
        for (i, x) in [0.0, 1.0, 1.0, 0.0].iter().enumerate() {
            sol.add(s[i], *x);
        }
        sol.factor().unwrap();
        let mut b = [5.0, 7.0];
        sol.solve(&mut b);
        assert!((b[0] - 7.0).abs() < 1e-14 && (b[1] - 5.0).abs() < 1e-14);
        assert_eq!(sol.analyses, 2);
    }

    #[test]
    fn complex_systems() {
        let n = 4;
        let mut p = Pattern::new(n);
        let mut v = vec![];
        for r in 0..n {
            for c in 0..n {
                if r.abs_diff(c) <= 1 {
                    p.slot(r, c);
                    v.push(if r == c { Complex64::new(2.0, 0.5 * (r as f64 + 1.0)) } else { Complex64::new(-1.0, 0.1) });
                }
            }
        }
        let (lu, fv) = Lu::analyze(&p, &v, &|i| format!("x{i}")).unwrap();
        let b: Vec<Complex64> = (0..n).map(|i| Complex64::new(1.0, i as f64)).collect();
        let mut x = b.clone();
        lu.solve(&fv, &mut x);
        for r in 0..n {
            let mut s = Complex64::new(0.0, 0.0);
            for (q, &(rr, cc)) in p.entries.iter().enumerate() {
                if rr as usize == r {
                    s += v[q] * x[cc as usize];
                }
            }
            assert!((s - b[r]).norm() < 1e-13);
        }
    }
}
