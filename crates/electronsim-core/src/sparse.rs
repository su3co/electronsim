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

use anyhow::{Result, bail};
use num_complex::Complex64;
use std::collections::{BTreeMap, HashMap};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

pub trait Num: Copy + Default + Send + Sync + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self> + AddAssign + SubAssign {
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
    pub entries: Vec<(u32, u32)>,
}

impl Pattern {
    pub fn new(n: usize) -> Pattern {
        Pattern { n, slots: HashMap::new(), entries: vec![] }
    }
    /// The slot of entry `(r, c)`, created on first use.
    pub fn slot(&mut self, r: usize, c: usize) -> usize {
        debug_assert!(r < self.n && c < self.n);
        let next = self.entries.len() as u32;
        let s = *self.slots.entry((r as u32, c as u32)).or_insert(next);
        if s == next {
            self.entries.push((r as u32, c as u32));
        }
        s as usize
    }
    pub fn find(&self, r: usize, c: usize) -> Option<usize> {
        self.slots.get(&(r as u32, c as u32)).map(|s| *s as usize)
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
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
}

/// A pivot fell below the tolerance during [`Lu::factor`]: analyse again
/// with the current values.
#[derive(Debug, Clone, Copy)]
pub struct SmallPivot {
    pub step: usize,
}

/// Relative pivot threshold of the analysis.
const THRESHOLD: f64 = 1e-3;
/// A pivot this far below its row is a failed refactorisation.
const REFACTOR_TOL: f64 = 1e-11;

impl Lu {
    /// Factorise `values` (one per pattern slot) and record the program.
    /// Returns the program and the factorised values (fill-in included).
    /// `names` labels the unknowns for the error of a singular matrix.
    pub fn analyze<T: Num>(pattern: &Pattern, values: &[T], names: &dyn Fn(usize) -> String) -> Result<(Lu, Vec<T>)> {
        let n = pattern.n;
        let mut v: Vec<T> = values.to_vec();
        let mut rows: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); n];
        let mut cols: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); n];
        for (s, &(r, c)) in pattern.entries.iter().enumerate() {
            rows[r as usize].insert(c, s as u32);
            cols[c as usize].insert(r, s as u32);
        }
        let mut lu = Lu { n, nslots: 0, prow: vec![], pcol: vec![], pslot: vec![], lstart: vec![0], lslot: vec![], lrow: vec![], ustart: vec![0], uslot: vec![], ucol: vec![], tstart: vec![0], tslot: vec![] };
        let mut row_done = vec![false; n];
        let mut col_done = vec![false; n];
        // a column whose remaining entries have all cancelled to rounding is singular
        let mut colscale = vec![0.0f64; n];
        for (s, &(_, c)) in pattern.entries.iter().enumerate() {
            colscale[c as usize] = colscale[c as usize].max(v[s].mag());
        }
        for step in 0..n {
            // Markowitz: the entry that creates the least fill-in among those
            // large enough in their column; the diagonal, then the larger
            // entry, win ties
            let mut best: Option<(usize, usize, u32)> = None;
            let (mut best_cost, mut best_diag, mut best_mag) = (usize::MAX, false, 0.0f64);
            for c in 0..n {
                if col_done[c] {
                    continue;
                }
                let cmax = cols[c].values().map(|s| v[*s as usize].mag()).fold(0.0f64, f64::max);
                if !(cmax > 1e-13 * colscale[c]) {
                    continue;
                }
                let nc = cols[c].len();
                for (&r, &s) in &cols[c] {
                    let m = v[s as usize].mag();
                    if m < THRESHOLD * cmax {
                        continue;
                    }
                    let cost = (rows[r as usize].len() - 1) * (nc - 1);
                    let diag = r as usize == c;
                    if cost < best_cost || (cost == best_cost && ((diag && !best_diag) || (diag == best_diag && m > best_mag))) {
                        best = Some((r as usize, c, s));
                        (best_cost, best_diag, best_mag) = (cost, diag, m);
                    }
                }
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
                            rows[*rr as usize].insert(*cc, t);
                            cols[*cc as usize].insert(*rr, t);
                            t
                        }
                    };
                    let upd = m * v[*us as usize];
                    v[t as usize] -= upd;
                    lu.tslot.push(t);
                }
            }
            lu.lstart.push(lu.lslot.len() as u32);
            lu.ustart.push(lu.uslot.len() as u32);
            lu.tstart.push(lu.tslot.len() as u32);
        }
        lu.nslots = v.len();
        Ok((lu, v))
    }

    /// Factorise new values in place with the recorded program. `values`
    /// holds the matrix entries in the first slots; the fill-in slots must be
    /// zero.
    pub fn factor<T: Num>(&self, v: &mut [T]) -> Result<(), SmallPivot> {
        debug_assert_eq!(v.len(), self.nslots);
        for k in 0..self.n {
            let piv = v[self.pslot[k] as usize];
            let (u0, u1) = (self.ustart[k] as usize, self.ustart[k + 1] as usize);
            let (l0, l1) = (self.lstart[k] as usize, self.lstart[k + 1] as usize);
            let mut big = 0.0f64;
            for u in u0..u1 {
                big = big.max(v[self.uslot[u] as usize].mag());
            }
            for l in l0..l1 {
                big = big.max(v[self.lslot[l] as usize].mag());
            }
            if !(piv.mag() > REFACTOR_TOL * big) || piv.mag() == 0.0 {
                return Err(SmallPivot { step: k });
            }
            let nu = u1 - u0;
            let mut t = self.tstart[k] as usize;
            for l in l0..l1 {
                let m = v[self.lslot[l] as usize] / piv;
                v[self.lslot[l] as usize] = m;
                for u in 0..nu {
                    let upd = m * v[self.uslot[u0 + u] as usize];
                    v[self.tslot[t + u] as usize] -= upd;
                }
                t += nu;
            }
        }
        Ok(())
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
}

/// A matrix with its factorisation: stamp, factor, solve; the analysis is
/// redone when a recorded pivot becomes too small.
pub struct Solver<T: Num> {
    pub pattern: Pattern,
    /// Matrix values (pattern slots, then fill-in).
    pub values: Vec<T>,
    lu: Option<Lu>,
    factored: Vec<T>,
    names: Vec<String>,
    /// Number of full analyses done (pivot searches).
    pub analyses: usize,
}

impl<T: Num> Solver<T> {
    pub fn new(pattern: Pattern, names: Vec<String>) -> Solver<T> {
        let len = pattern.len();
        Solver { pattern, values: vec![T::default(); len], lu: None, factored: vec![], names, analyses: 0 }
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
    /// The recorded program of the last analysis.
    pub fn program(&self) -> Option<&Lu> {
        self.lu.as_ref()
    }
    /// Factorise the current values.
    pub fn factor(&mut self) -> Result<()> {
        if let Some(lu) = &self.lu {
            self.factored.clear();
            self.factored.extend_from_slice(&self.values);
            self.factored.resize(lu.nslots, T::default());
            if lu.factor(&mut self.factored).is_ok() {
                return Ok(());
            }
        }
        let names = &self.names;
        let (lu, f) = Lu::analyze(&self.pattern, &self.values, &|i| names.get(i).cloned().unwrap_or_else(|| format!("unknown {i}")))?;
        self.analyses += 1;
        self.lu = Some(lu);
        self.factored = f;
        Ok(())
    }
    /// Solve with the last factorisation.
    pub fn solve(&self, rhs: &mut [T]) {
        self.lu.as_ref().expect("factor before solve").solve(&self.factored, rhs);
    }
    pub fn solve_transposed(&self, rhs: &mut [T]) {
        self.lu.as_ref().expect("factor before solve").solve_transposed(&self.factored, rhs);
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
