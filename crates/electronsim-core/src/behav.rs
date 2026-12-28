//! Behavioural expressions: the right-hand sides of `B` sources, of `E` and
//! `G` sources given by a formula (`value = {...}`, `vol = '...'`,
//! `cur = '...'`), and of polynomial (`POLY`) and tabulated sources.
//!
//! An expression of node voltages `v(a)`, `v(a, b)`, branch currents
//! `i(vname)`, `time`, `temper` and `hertz` is compiled once into a short
//! program of operations. Evaluating the program gives the value and, by one
//! backward sweep over the same operations (reverse mode), its exact
//! derivative with respect to every variable: what the Newton iteration and
//! the small-signal analyses stamp.
//!
//! `ddt(x)` is one more variable of the program: the current of an element
//! that solves `i = dx/dt` with the circuit
//! ([`crate::circuit::BMode::Derivative`]), whose own program is `x`.
//!
//! Conventions, as in SPICE: `log` and `ln` are the natural logarithm,
//! `log10` the decimal one; `sqrt`, `ln` and `log10` of a negative argument
//! use its absolute value; `pwr(x, y)` is `|x|^y` and `pwrs(x, y)` keeps the
//! sign of `x`; `x ** y` and `x ^ y` are `x^y` for an integer `y` and `|x|^y`
//! otherwise. `exp` continues linearly above an argument of 100, so that an
//! iterate far from the solution cannot overflow.

use crate::circuit::Node;
use crate::expr::{Scope, Tok, tokenize, unwrapped};
use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A variable of a behavioural expression.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BVar {
    /// The voltage between two nodes.
    V(Node, Node),
    /// The current through a voltage source or an inductor, by device name.
    I(String),
}

/// A variable as written in the netlist, before the nodes of the
/// subcircuit instance are known.
#[derive(Clone, Debug, PartialEq)]
pub enum VarText {
    V(String, Option<String>),
    I(String),
}

/// User functions of `.func` lines: name -> (argument names, body).
pub type Funcs = crate::expr::Funcs;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    /// `x^y` for an integer `y`, `|x|^y` otherwise
    Pow,
    /// `|x|^y`
    Pwr,
    /// `sign(x) |x|^y`
    Pwrs,
    Mod,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    Min,
    Max,
    Atan2,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum Un {
    Neg,
    Not,
    Abs,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Floor,
    Ceil,
    Trunc,
    Sgn,
    /// 1 for a positive argument, else 0
    Step,
    /// the argument when positive, else 0
    Ramp,
    Db,
    /// the nearest whole number, a half to the even one
    Nint,
    Asinh,
    Acosh,
    Atanh,
    /// `u(x)` of ngspice: 1 for a positive argument, 0 for a negative one, a half at zero
    Unit,
    /// `u2(x)` of ngspice: the argument kept between 0 and 1
    Unit2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Op {
    Const(f64),
    Var(u32),
    Time,
    Temp,
    Hertz,
    Un(Un, u32),
    Bin(Bin, u32, u32),
    /// `c != 0 ? a : b`
    Select(u32, u32, u32),
    /// `x` kept between two bounds
    Limit(u32, u32, u32),
    /// Piecewise-linear table of `x`, constant outside its range.
    Table(u32, Vec<(f64, f64)>),
    /// Piecewise-linear function of `x`: its first and last segments go on outside its range.
    Pwl(u32, Vec<(f64, f64)>),
    /// The integral of a function of one variable from zero to `x`.
    Integral(u32, Box<Program>),
}

/// A compiled expression.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Program {
    ops: Vec<Op>,
    /// The variables, in the order of the values given to [`Program::eval`].
    pub vars: Vec<BVar>,
    /// The expression as written (for messages).
    pub source: String,
}

/// Largest argument `exp` is evaluated at; above it the function continues
/// with its tangent.
const EXP_MAX: f64 = 100.0;
/// Smallest magnitude a divisor or the argument of a logarithm is given.
const TINY: f64 = 1e-300;

fn nonzero(x: f64) -> f64 {
    if x.abs() < TINY { if x < 0.0 { -TINY } else { TINY } } else { x }
}

fn is_int(y: f64) -> bool {
    y.fract() == 0.0 && y.abs() < 1e9
}

impl Program {
    /// A constant.
    pub fn constant(v: f64) -> Program {
        Program { ops: vec![Op::Const(v)], vars: vec![], source: format!("{v}") }
    }

    /// Whether the value depends on the time.
    pub fn uses_time(&self) -> bool {
        self.ops.iter().any(|o| matches!(o, Op::Time))
    }

    /// Whether the value depends on the frequency of a small-signal analysis.
    pub fn uses_hertz(&self) -> bool {
        self.ops.iter().any(|o| matches!(o, Op::Hertz))
    }

    /// The value at the variable values `x` (one per entry of `vars`);
    /// `grad[k]` receives the derivative with respect to `x[k]`. `work` is
    /// scratch space kept by the caller between evaluations.
    pub fn eval(&self, x: &[f64], time: f64, temp: f64, work: &mut Vec<f64>, grad: &mut [f64]) -> f64 {
        self.eval_at(x, time, temp, 0.0, work, grad)
    }

    /// [`Program::eval`] at the frequency `hertz` of a small-signal analysis.
    pub fn eval_at(&self, x: &[f64], time: f64, temp: f64, hertz: f64, work: &mut Vec<f64>, grad: &mut [f64]) -> f64 {
        let n = self.ops.len();
        work.clear();
        work.resize(2 * n, 0.0);
        let (val, adj) = work.split_at_mut(n);
        for i in 0..n {
            val[i] = match &self.ops[i] {
                Op::Const(c) => *c,
                Op::Var(k) => x[*k as usize],
                Op::Time => time,
                Op::Temp => temp,
                Op::Hertz => hertz,
                Op::Un(u, a) => un_value(*u, val[*a as usize]),
                Op::Bin(b, l, r) => bin_value(*b, val[*l as usize], val[*r as usize]),
                Op::Select(c, a, b) => {
                    if val[*c as usize] != 0.0 {
                        val[*a as usize]
                    } else {
                        val[*b as usize]
                    }
                }
                Op::Limit(a, lo, hi) => {
                    let (l, h) = (val[*lo as usize].min(val[*hi as usize]), val[*lo as usize].max(val[*hi as usize]));
                    val[*a as usize].clamp(l, h)
                }
                Op::Table(a, pts) => table(pts, val[*a as usize]).0,
                Op::Pwl(a, pts) => pwl(pts, val[*a as usize]).0,
                Op::Integral(a, f) => integral(&|u| f.value(&[u], time, temp), val[*a as usize]),
            };
        }
        grad.iter_mut().for_each(|g| *g = 0.0);
        adj[n - 1] = 1.0;
        for i in (0..n).rev() {
            let a = adj[i];
            if a == 0.0 {
                continue;
            }
            match &self.ops[i] {
                Op::Const(_) | Op::Time | Op::Temp | Op::Hertz => {}
                Op::Var(k) => grad[*k as usize] += a,
                Op::Un(u, j) => adj[*j as usize] += a * un_slope(*u, val[*j as usize], val[i]),
                Op::Bin(b, l, r) => {
                    let (dl, dr) = bin_slopes(*b, val[*l as usize], val[*r as usize], val[i]);
                    adj[*l as usize] += a * dl;
                    adj[*r as usize] += a * dr;
                }
                Op::Select(c, t, f) => {
                    let j = if val[*c as usize] != 0.0 { *t } else { *f };
                    adj[j as usize] += a;
                }
                Op::Limit(v, lo, hi) => {
                    let (vl, vh) = (val[*lo as usize], val[*hi as usize]);
                    let (jl, jh) = if vl <= vh { (*lo, *hi) } else { (*hi, *lo) };
                    let xv = val[*v as usize];
                    let j = if xv < vl.min(vh) {
                        jl
                    } else if xv > vl.max(vh) {
                        jh
                    } else {
                        *v
                    };
                    adj[j as usize] += a;
                }
                Op::Table(v, pts) => adj[*v as usize] += a * table(pts, val[*v as usize]).1,
                Op::Pwl(v, pts) => adj[*v as usize] += a * pwl(pts, val[*v as usize]).1,
                Op::Integral(v, f) => adj[*v as usize] += a * f.value(&[val[*v as usize]], time, temp),
            }
        }
        val[n - 1]
    }

    /// The value only.
    pub fn value(&self, x: &[f64], time: f64, temp: f64) -> f64 {
        let mut work = vec![];
        let mut grad = vec![0.0; self.vars.len()];
        self.eval(x, time, temp, &mut work, &mut grad)
    }

    /// `k` times the integral of this function of one variable from zero to
    /// the variable: the charge of a capacitance that is a function of its
    /// own voltage, the flux of an inductance that is one of its own
    /// current. It is a function of the variable, so that what a cycle puts
    /// into the element comes out again.
    pub(crate) fn integral(self, k: f64) -> Program {
        let source = self.source.clone();
        Program { vars: self.vars.clone(), ops: vec![Op::Var(0), Op::Integral(0, Box::new(self)), Op::Const(k), Op::Bin(Bin::Mul, 1, 2)], source }
    }

    /// The value times a variable.
    pub(crate) fn times(mut self, var: BVar) -> Program {
        self.vars.push(var);
        self.ops.push(Op::Var(self.vars.len() as u32 - 1));
        let n = self.ops.len() as u32;
        self.ops.push(Op::Bin(Bin::Mul, n - 2, n - 1));
        self
    }

    /// The same function with `k` times the variable wherever the variable stands.
    pub(crate) fn scaled(mut self, var: &BVar, k: f64) -> Program {
        let Some(at) = self.vars.iter().position(|v| v == var) else { return self };
        if k == 1.0 {
            return self;
        }
        // (the product comes first, the other operations after it)
        let place: Vec<u32> = (0..self.ops.len() as u32).map(|i| i + 3).collect();
        let mut ops = vec![Op::Var(at as u32), Op::Const(k), Op::Bin(Bin::Mul, 0, 1)];
        for mut op in self.ops {
            op.renumber(&place);
            ops.push(if matches!(op, Op::Var(i) if i as usize == at) { Op::Bin(Bin::Mul, 0, 1) } else { op });
        }
        self.ops = ops;
        self
    }

    /// The same function with `v(a) - v(b)` read as the one voltage `v(a, b)`.
    pub(crate) fn differences(mut self) -> Program {
        for i in 0..self.ops.len() {
            let Op::Bin(Bin::Sub, p, n) = self.ops[i] else { continue };
            let of = |j: u32| if let Op::Var(k) = self.ops[j as usize] { Some(&self.vars[k as usize]) } else { None };
            if let (Some(BVar::V(a, 0)), Some(BVar::V(b, 0))) = (of(p), of(n)) {
                self.vars.push(BVar::V(*a, *b));
                self.ops[i] = Op::Var(self.vars.len() as u32 - 1);
            }
        }
        self.part(self.ops.len() as u32 - 1)
    }

    /// Whether it is a function of the variable `var` alone, without a pole
    /// where the variable is zero (its integral starts there).
    pub(crate) fn only_of(&self, var: &BVar) -> bool {
        let at = |x: f64| self.value(&[x], 0.0, 27.0).abs();
        // (a division by zero gives a large number, not an infinite one)
        matches!(self.vars.as_slice(), [v] if v == var) && !self.uses_time() && !self.uses_hertz() && at(0.0).is_finite() && at(0.0) <= 1e3 * at(1e-9).max(at(-1e-9))
    }

    /// `k` times the variable.
    pub(crate) fn proportional(var: BVar, k: f64, source: &str) -> Program {
        Program { ops: vec![Op::Var(0), Op::Const(k), Op::Bin(Bin::Mul, 0, 1)], vars: vec![var], source: source.into() }
    }

    /// The program of the operation `root` alone, with the variables it uses.
    fn part(&self, root: u32) -> Program {
        let mut used = vec![false; self.ops.len()];
        used[root as usize] = true;
        // (an operation stands after those it uses: one pass from the end finds them all)
        for i in (0..=root as usize).rev() {
            if used[i] {
                self.ops[i].uses().for_each(|j| used[j as usize] = true);
            }
        }
        let mut place = vec![0u32; self.ops.len()];
        let (mut ops, mut vars): (Vec<Op>, Vec<BVar>) = (vec![], vec![]);
        for i in (0..=root as usize).filter(|i| used[*i]) {
            place[i] = ops.len() as u32;
            let mut op = self.ops[i].clone();
            if let Op::Var(k) = &mut op {
                let var = &self.vars[*k as usize];
                *k = vars.iter().position(|v| v == var).unwrap_or_else(|| {
                    vars.push(var.clone());
                    vars.len() - 1
                }) as u32;
            } else {
                op.renumber(&place);
            }
            ops.push(op);
        }
        Program { ops, vars, source: self.source.clone() }
    }
}

impl Op {
    /// The operations whose values it uses.
    fn uses(&self) -> impl Iterator<Item = u32> {
        let (a, b, c) = match self {
            Op::Const(_) | Op::Var(_) | Op::Time | Op::Temp | Op::Hertz => (None, None, None),
            Op::Un(_, a) | Op::Table(a, _) | Op::Pwl(a, _) | Op::Integral(a, _) => (Some(*a), None, None),
            Op::Bin(_, a, b) => (Some(*a), Some(*b), None),
            Op::Select(a, b, c) | Op::Limit(a, b, c) => (Some(*a), Some(*b), Some(*c)),
        };
        a.into_iter().chain(b).chain(c)
    }

    /// The same operation on the values at their new places.
    fn renumber(&mut self, place: &[u32]) {
        let to = |j: &mut u32| *j = place[*j as usize];
        match self {
            Op::Const(_) | Op::Var(_) | Op::Time | Op::Temp | Op::Hertz => {}
            Op::Un(_, a) | Op::Table(a, _) | Op::Pwl(a, _) | Op::Integral(a, _) => to(a),
            Op::Bin(_, a, b) => [a, b].into_iter().for_each(to),
            Op::Select(a, b, c) | Op::Limit(a, b, c) => [a, b, c].into_iter().for_each(to),
        }
    }
}

/// The integral of `f` from zero to `x`: the seven-point Kronrod extension
/// of the four-point Lobatto rule on intervals that are halved until the two
/// rules differ by a part in 1e10 of the whole (Gander and Gautschi, BIT 40
/// (2000) 84). Both have the ends of the interval among their points, so a
/// jump of `f` is seen wherever it lies, and the halving closes in on it: the
/// integral stays a continuous function of `x`.
fn integral(f: &dyn Fn(f64) -> f64, x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let (outer, inner) = ((2.0f64 / 3.0).sqrt(), 0.2f64.sqrt());
    // the integral over an interval with the values at its ends, and how far the two rules differ
    let rule = |a: f64, fa: f64, b: f64, fb: f64| {
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        let pair = |at: f64| f(mid - at * half) + f(mid + at * half);
        let (ends, near) = (fa + fb, pair(inner));
        let kronrod = 11.0 / 210.0 * ends + 72.0 / 245.0 * pair(outer) + 125.0 / 294.0 * near + 16.0 / 35.0 * f(mid);
        (kronrod * half, ((kronrod - (ends + 5.0 * near) / 6.0) * half).abs())
    };
    let (f0, fx) = (f(0.0), f(x));
    let (whole, error) = rule(0.0, f0, x, fx);
    if !whole.is_finite() || error <= 1e-10 * whole.abs() {
        return whole;
    }
    let (mut sum, mut scale) = (0.0f64, whole.abs());
    let mut left = vec![(0.0, f0, x, fx, 0)];
    while let Some((a, fa, b, fb, depth)) = left.pop() {
        let (part, error) = rule(a, fa, b, fb);
        if error <= 1e-10 * scale || depth == 50 || !part.is_finite() {
            sum += part;
            scale = scale.max(sum.abs());
        } else {
            let mid = 0.5 * (a + b);
            let fm = f(mid);
            left.extend([(mid, fm, b, fb, depth + 1), (a, fa, mid, fm, depth + 1)]);
        }
    }
    sum
}

fn un_value(u: Un, x: f64) -> f64 {
    match u {
        Un::Neg => -x,
        Un::Not => (x == 0.0) as u8 as f64,
        Un::Abs => x.abs(),
        Un::Sqrt => x.abs().sqrt(),
        Un::Exp => {
            if x > EXP_MAX {
                EXP_MAX.exp() * (1.0 + x - EXP_MAX)
            } else {
                x.exp()
            }
        }
        Un::Ln => x.abs().max(TINY).ln(),
        Un::Log10 => x.abs().max(TINY).log10(),
        Un::Sin => x.sin(),
        Un::Cos => x.cos(),
        Un::Tan => x.tan(),
        Un::Asin => x.clamp(-1.0, 1.0).asin(),
        Un::Acos => x.clamp(-1.0, 1.0).acos(),
        Un::Atan => x.atan(),
        Un::Sinh => x.sinh(),
        Un::Cosh => x.cosh(),
        Un::Tanh => x.tanh(),
        Un::Floor => x.floor(),
        Un::Ceil => x.ceil(),
        Un::Trunc => x.trunc(),
        Un::Sgn => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Un::Step => (x > 0.0) as u8 as f64,
        Un::Ramp => x.max(0.0),
        // (with the sign of the argument, as HSPICE defines it)
        Un::Db => 20.0 * x.abs().max(TINY).log10() * if x < 0.0 { -1.0 } else { 1.0 },
        Un::Nint => x.round_ties_even(),
        Un::Asinh => x.asinh(),
        Un::Acosh => x.max(1.0).acosh(),
        Un::Atanh => x.clamp(-ATANH_MAX, ATANH_MAX).atanh(),
        Un::Unit => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                0.0
            } else {
                0.5
            }
        }
        Un::Unit2 => x.clamp(0.0, 1.0),
    }
}

/// The largest argument of `atanh` (the function has no value at 1).
const ATANH_MAX: f64 = 1.0 - 1e-15;

/// Derivative of a unary operation at `x`, whose value is `y`.
fn un_slope(u: Un, x: f64, y: f64) -> f64 {
    match u {
        Un::Neg => -1.0,
        Un::Abs => {
            if x < 0.0 {
                -1.0
            } else {
                1.0
            }
        }
        Un::Sqrt => 0.5 / y.max(1e-150) * if x < 0.0 { -1.0 } else { 1.0 },
        Un::Exp => {
            if x > EXP_MAX {
                EXP_MAX.exp()
            } else {
                y
            }
        }
        Un::Ln => 1.0 / nonzero(x),
        Un::Log10 => 1.0 / (nonzero(x) * std::f64::consts::LN_10),
        Un::Sin => x.cos(),
        Un::Cos => -x.sin(),
        Un::Tan => 1.0 + y * y,
        Un::Asin => {
            if x.abs() < 1.0 {
                1.0 / (1.0 - x * x).sqrt()
            } else {
                0.0
            }
        }
        Un::Acos => {
            if x.abs() < 1.0 {
                -1.0 / (1.0 - x * x).sqrt()
            } else {
                0.0
            }
        }
        Un::Atan => 1.0 / (1.0 + x * x),
        Un::Sinh => x.cosh(),
        Un::Cosh => x.sinh(),
        Un::Tanh => 1.0 - y * y,
        Un::Ramp => (x > 0.0) as u8 as f64,
        Un::Db => 20.0 / (nonzero(x).abs() * std::f64::consts::LN_10),
        Un::Asinh => 1.0 / (1.0 + x * x).sqrt(),
        Un::Acosh => {
            if x > 1.0 {
                1.0 / (x * x - 1.0).sqrt()
            } else {
                0.0
            }
        }
        Un::Atanh => {
            if x.abs() < ATANH_MAX {
                1.0 / (1.0 - x * x)
            } else {
                0.0
            }
        }
        Un::Unit2 => (x > 0.0 && x < 1.0) as u8 as f64,
        Un::Not | Un::Floor | Un::Ceil | Un::Trunc | Un::Sgn | Un::Step | Un::Nint | Un::Unit => 0.0,
    }
}

fn bin_value(b: Bin, l: f64, r: f64) -> f64 {
    let t = |c: bool| c as u8 as f64;
    match b {
        Bin::Add => l + r,
        Bin::Sub => l - r,
        Bin::Mul => l * r,
        Bin::Div => l / nonzero(r),
        Bin::Pow => {
            if is_int(r) {
                l.powi(r as i32)
            } else {
                l.abs().powf(r)
            }
        }
        Bin::Pwr => l.abs().powf(r),
        Bin::Pwrs => l.abs().powf(r) * if l < 0.0 { -1.0 } else { 1.0 },
        Bin::Mod => l % nonzero(r),
        Bin::Lt => t(l < r),
        Bin::Le => t(l <= r),
        Bin::Gt => t(l > r),
        Bin::Ge => t(l >= r),
        Bin::Eq => t(l == r),
        Bin::Ne => t(l != r),
        Bin::And => t(l != 0.0 && r != 0.0),
        Bin::Or => t(l != 0.0 || r != 0.0),
        Bin::Min => l.min(r),
        Bin::Max => l.max(r),
        Bin::Atan2 => l.atan2(r),
    }
}

/// Derivatives of a binary operation with respect to its two arguments.
fn bin_slopes(b: Bin, l: f64, r: f64, y: f64) -> (f64, f64) {
    match b {
        Bin::Add => (1.0, 1.0),
        Bin::Sub => (1.0, -1.0),
        Bin::Mul => (r, l),
        Bin::Div => {
            let d = nonzero(r);
            (1.0 / d, -l / (d * d))
        }
        Bin::Pow | Bin::Pwr | Bin::Pwrs => {
            // d/dl = r y / l, d/dr = y ln|l|, with the limits at l = 0
            let dl = if l != 0.0 {
                let even_abs = match b {
                    Bin::Pow => !is_int(r),
                    Bin::Pwr => true,
                    _ => false,
                };
                // |l|^r has the slope r |l|^(r-1) sign(l); l^r (integer r) and sign(l)|l|^r the slope r y / l
                if even_abs { r * l.abs().powf(r - 1.0) * if l < 0.0 { -1.0 } else { 1.0 } } else { r * y / l }
            } else if r == 1.0 {
                1.0
            } else {
                0.0
            };
            let dr = if l != 0.0 { y * l.abs().ln() } else { 0.0 };
            (dl, dr)
        }
        Bin::Mod => (1.0, 0.0),
        Bin::Min => {
            if l <= r {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            }
        }
        Bin::Max => {
            if l >= r {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            }
        }
        Bin::Atan2 => {
            let d = nonzero(l * l + r * r);
            (r / d, -l / d)
        }
        Bin::Lt | Bin::Le | Bin::Gt | Bin::Ge | Bin::Eq | Bin::Ne | Bin::And | Bin::Or => (0.0, 0.0),
    }
}

/// Value and slope of a piecewise-linear table (constant outside its range).
fn table(pts: &[(f64, f64)], x: f64) -> (f64, f64) {
    if pts.is_empty() {
        return (0.0, 0.0);
    }
    if x <= pts[0].0 {
        return (pts[0].1, 0.0);
    }
    for w in pts.windows(2) {
        if x <= w[1].0 {
            let s = (w[1].1 - w[0].1) / (w[1].0 - w[0].0);
            return (w[0].1 + s * (x - w[0].0), s);
        }
    }
    (pts[pts.len() - 1].1, 0.0)
}

/// A piecewise-linear function and its slope: as [`table`] between the first and the last point, and
/// the first and the last segment continued outside.
fn pwl(pts: &[(f64, f64)], x: f64) -> (f64, f64) {
    if pts.len() < 2 {
        return table(pts, x);
    }
    let (a, b) = if x <= pts[0].0 {
        (pts[0], pts[1])
    } else if x >= pts[pts.len() - 1].0 {
        (pts[pts.len() - 2], pts[pts.len() - 1])
    } else {
        return table(pts, x);
    };
    let s = (b.1 - a.1) / (b.0 - a.0);
    (a.1 + s * (x - a.0), s)
}

/// Replace every `v(...)` and `i(...)` of `src` by a placeholder name and
/// return the references in order. Node names may hold characters an
/// expression cannot (`+`, `-`, `:`), so they are taken out before the
/// expression is tokenised.
fn take_refs(src: &str) -> Result<(String, Vec<VarText>)> {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut refs = vec![];
    let mut i = 0;
    while i < b.len() {
        let c = b[i].to_ascii_lowercase();
        let starts_name = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == '_' || b[i - 1] == '.');
        if (c == 'v' || c == 'i') && starts_name {
            let mut j = i + 1;
            while j < b.len() && b[j].is_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == '(' {
                let close = (j..b.len()).find(|k| b[*k] == ')').ok_or_else(|| anyhow!("missing ')' in expression {src:?}"))?;
                let inner: String = b[j + 1..close].iter().collect();
                let parts: Vec<String> = inner.split(',').map(|s| s.trim().to_ascii_lowercase()).collect();
                if parts.iter().any(|p| p.is_empty()) || parts.len() > 2 || (c == 'i' && parts.len() != 1) {
                    bail!("cannot read {:?} in expression {src:?}", b[i..=close].iter().collect::<String>());
                }
                refs.push(if c == 'v' { VarText::V(parts[0].clone(), parts.get(1).cloned()) } else { VarText::I(parts[0].clone()) });
                out.push_str(&format!(" __ref{} ", refs.len() - 1));
                i = close + 1;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    Ok((out, refs))
}

struct Compiler<'a> {
    ops: Vec<Op>,
    vars: Vec<BVar>,
    /// What the formula differentiates with `ddt()`, when the caller takes that.
    derivatives: Option<Vec<u32>>,
    scope: &'a Scope,
    funcs: &'a Funcs,
    resolve: &'a mut dyn FnMut(&VarText) -> Result<BVar>,
}

/// The tokens of one expression text being compiled, with the references
/// taken out of it and the arguments of the user function it is the body of.
struct Frame<'s> {
    t: Vec<Tok>,
    i: usize,
    refs: Vec<VarText>,
    locals: HashMap<String, u32>,
    src: &'s str,
    depth: usize,
}

impl Compiler<'_> {
    fn push(&mut self, op: Op) -> u32 {
        // constants are folded as they are met
        let folded = match &op {
            Op::Un(u, a) => match self.ops[*a as usize] {
                Op::Const(x) => Some(un_value(*u, x)),
                _ => None,
            },
            Op::Bin(b, l, r) => match (&self.ops[*l as usize], &self.ops[*r as usize]) {
                (Op::Const(x), Op::Const(y)) => Some(bin_value(*b, *x, *y)),
                _ => None,
            },
            _ => None,
        };
        self.ops.push(match folded {
            Some(v) => Op::Const(v),
            None => op,
        });
        self.ops.len() as u32 - 1
    }

    fn var(&mut self, v: &VarText) -> Result<u32> {
        let bv = (self.resolve)(v)?;
        let k = match self.vars.iter().position(|x| *x == bv) {
            Some(k) => k,
            None => {
                self.vars.push(bv);
                self.vars.len() - 1
            }
        };
        Ok(self.push(Op::Var(k as u32)))
    }

    fn text(&mut self, src: &str, locals: HashMap<String, u32>, depth: usize) -> Result<u32> {
        if depth > 40 {
            bail!("functions nested deeper than 40 levels in {src:?}: one calls itself");
        }
        let (clean, refs) = take_refs(src)?;
        let mut f = Frame { t: tokenize(&clean, &self.scope.notes)?, i: 0, refs, locals, src, depth };
        let r = self.ternary(&mut f)?;
        if f.i != f.t.len() {
            bail!("trailing text in expression {src:?}");
        }
        Ok(r)
    }

    fn eat(f: &mut Frame, op: &str) -> bool {
        if matches!(f.t.get(f.i), Some(Tok::Op(o)) if *o == op) {
            f.i += 1;
            true
        } else {
            false
        }
    }

    fn expect(f: &mut Frame, op: &str) -> Result<()> {
        if Self::eat(f, op) { Ok(()) } else { bail!("expected {op:?} in expression {:?}", f.src) }
    }

    fn ternary(&mut self, f: &mut Frame) -> Result<u32> {
        let c = self.or(f)?;
        if Self::eat(f, "?") {
            let a = self.ternary(f)?;
            Self::expect(f, ":")?;
            let b = self.ternary(f)?;
            return Ok(self.select(c, a, b));
        }
        Ok(c)
    }

    fn select(&mut self, c: u32, a: u32, b: u32) -> u32 {
        if let Op::Const(v) = self.ops[c as usize] {
            return if v != 0.0 { a } else { b };
        }
        self.push(Op::Select(c, a, b))
    }

    fn or(&mut self, f: &mut Frame) -> Result<u32> {
        let mut a = self.and(f)?;
        while Self::eat(f, "||") {
            let b = self.and(f)?;
            a = self.push(Op::Bin(Bin::Or, a, b));
        }
        Ok(a)
    }

    fn and(&mut self, f: &mut Frame) -> Result<u32> {
        let mut a = self.cmp(f)?;
        while Self::eat(f, "&&") {
            let b = self.cmp(f)?;
            a = self.push(Op::Bin(Bin::And, a, b));
        }
        Ok(a)
    }

    fn cmp(&mut self, f: &mut Frame) -> Result<u32> {
        let a = self.sum(f)?;
        for (op, b) in [("<=", Bin::Le), (">=", Bin::Ge), ("==", Bin::Eq), ("!=", Bin::Ne), ("<", Bin::Lt), (">", Bin::Gt)] {
            if Self::eat(f, op) {
                let r = self.sum(f)?;
                return Ok(self.push(Op::Bin(b, a, r)));
            }
        }
        Ok(a)
    }

    fn sum(&mut self, f: &mut Frame) -> Result<u32> {
        let mut a = self.term(f)?;
        loop {
            if Self::eat(f, "+") {
                let b = self.term(f)?;
                a = self.push(Op::Bin(Bin::Add, a, b));
            } else if Self::eat(f, "-") {
                let b = self.term(f)?;
                a = self.push(Op::Bin(Bin::Sub, a, b));
            } else {
                return Ok(a);
            }
        }
    }

    fn term(&mut self, f: &mut Frame) -> Result<u32> {
        let mut a = self.unary(f)?;
        loop {
            if Self::eat(f, "*") {
                let b = self.unary(f)?;
                a = self.push(Op::Bin(Bin::Mul, a, b));
            } else if Self::eat(f, "/") {
                let b = self.unary(f)?;
                a = self.push(Op::Bin(Bin::Div, a, b));
            } else if Self::eat(f, "\\") {
                // the integer division of ngspice: the whole part of the quotient
                let b = self.unary(f)?;
                let q = self.push(Op::Bin(Bin::Div, a, b));
                a = self.push(Op::Un(Un::Trunc, q));
            } else if Self::eat(f, "%") {
                let b = self.unary(f)?;
                a = self.push(Op::Bin(Bin::Mod, a, b));
            } else {
                return Ok(a);
            }
        }
    }

    fn unary(&mut self, f: &mut Frame) -> Result<u32> {
        if Self::eat(f, "-") {
            let a = self.unary(f)?;
            return Ok(self.push(Op::Un(Un::Neg, a)));
        }
        if Self::eat(f, "+") {
            return self.unary(f);
        }
        if Self::eat(f, "!") {
            let a = self.unary(f)?;
            return Ok(self.push(Op::Un(Un::Not, a)));
        }
        self.power(f)
    }

    /// Powers, from the left as in ngspice: `2**3**2` is `(2**3)**2`.
    fn power(&mut self, f: &mut Frame) -> Result<u32> {
        let mut a = self.atom(f)?;
        while Self::eat(f, "**") || Self::eat(f, "^") {
            let b = self.exponent(f)?;
            a = self.push(Op::Bin(Bin::Pow, a, b));
        }
        Ok(a)
    }

    /// The exponent of a power, which may carry a sign: `2**-1`.
    fn exponent(&mut self, f: &mut Frame) -> Result<u32> {
        if Self::eat(f, "-") {
            let a = self.exponent(f)?;
            return Ok(self.push(Op::Un(Un::Neg, a)));
        }
        if Self::eat(f, "+") {
            return self.exponent(f);
        }
        if Self::eat(f, "!") {
            let a = self.exponent(f)?;
            return Ok(self.push(Op::Un(Un::Not, a)));
        }
        self.atom(f)
    }

    fn args(&mut self, f: &mut Frame) -> Result<Vec<u32>> {
        let mut a = vec![];
        if Self::eat(f, ")") {
            return Ok(a);
        }
        loop {
            a.push(self.ternary(f)?);
            if Self::eat(f, ")") {
                return Ok(a);
            }
            Self::expect(f, ",")?;
        }
    }

    fn atom(&mut self, f: &mut Frame) -> Result<u32> {
        match f.t.get(f.i).cloned() {
            Some(Tok::Num(v)) => {
                f.i += 1;
                Ok(self.push(Op::Const(v)))
            }
            Some(Tok::Op("(")) => {
                f.i += 1;
                let v = self.ternary(f)?;
                Self::expect(f, ")")?;
                Ok(v)
            }
            Some(Tok::Ident(name)) => {
                f.i += 1;
                if let Some(k) = name.strip_prefix("__ref").and_then(|k| k.parse::<usize>().ok()) {
                    let r = f.refs[k].clone();
                    return self.var(&r);
                }
                if matches!(f.t.get(f.i), Some(Tok::Op("("))) {
                    // def(name): whether a parameter of that name is defined (HSPICE)
                    if (name == "def" || name == "defined") && !self.funcs.contains_key(&name) {
                        if let (Some(Tok::Ident(p)), Some(Tok::Op(")"))) = (f.t.get(f.i + 1), f.t.get(f.i + 2)) {
                            let known = f.locals.contains_key(p) || self.scope.get(p).is_some();
                            f.i += 3;
                            return Ok(self.push(Op::Const(known as u8 as f64)));
                        }
                        bail!("{name}() takes the name of a parameter in expression {:?}", f.src);
                    }
                    f.i += 1;
                    let a = self.args(f)?;
                    return self.call(&name, &a, f);
                }
                if let Some(op) = f.locals.get(&name) {
                    return Ok(*op);
                }
                if let Some(v) = self.scope.get(&name) {
                    return Ok(self.push(Op::Const(v)));
                }
                Ok(match name.as_str() {
                    "time" => self.push(Op::Time),
                    "temper" | "temp" => self.push(Op::Temp),
                    "hertz" => self.push(Op::Hertz),
                    "pi" => self.push(Op::Const(std::f64::consts::PI)),
                    "e" => self.push(Op::Const(std::f64::consts::E)),
                    "boltz" => self.push(Op::Const(1.380649e-23)),
                    "echarge" => self.push(Op::Const(1.602176634e-19)),
                    "kelvin" => self.push(Op::Const(273.15)),
                    "true" => self.push(Op::Const(1.0)),
                    "false" => self.push(Op::Const(0.0)),
                    _ => bail!("unknown name {name:?} in expression {:?} (a node voltage is written v({name}))", f.src),
                })
            }
            _ => bail!("unexpected end of expression {:?}", f.src),
        }
    }

    fn constant(&self, op: u32, what: &str, src: &str) -> Result<f64> {
        match self.ops[op as usize] {
            Op::Const(v) => Ok(v),
            _ => bail!("{what} must be a number in expression {src:?}"),
        }
    }

    fn call(&mut self, name: &str, a: &[u32], f: &Frame) -> Result<u32> {
        let src = f.src;
        // a function of the netlist stands before a built-in one of the same name, as in ngspice
        if let Some((params, body)) = self.funcs.get(name).cloned() {
            if params.len() != a.len() {
                bail!("{name}() takes {} argument(s), got {} in {src:?}", params.len(), a.len());
            }
            let locals: HashMap<String, u32> = params.into_iter().zip(a.iter().copied()).collect();
            return self.text(&body, locals, f.depth + 1);
        }
        let need = |n: usize| -> Result<()> {
            if a.len() == n { Ok(()) } else { bail!("{name}() takes {n} argument(s), got {} in {src:?}", a.len()) }
        };
        if name == "sign" && a.len() == 2 {
            // |x| with the sign of y (HSPICE)
            let (x, s) = (self.push(Op::Un(Un::Abs, a[0])), self.push(Op::Un(Un::Sgn, a[1])));
            return Ok(self.push(Op::Bin(Bin::Mul, x, s)));
        }
        let un = |u: Un| -> Option<Un> { Some(u) };
        let one = match name {
            "abs" => un(Un::Abs),
            "sqrt" => un(Un::Sqrt),
            "exp" => un(Un::Exp),
            "ln" | "log" => un(Un::Ln),
            "log10" => un(Un::Log10),
            "sin" => un(Un::Sin),
            "cos" => un(Un::Cos),
            "tan" => un(Un::Tan),
            "asin" | "arcsin" => un(Un::Asin),
            "acos" | "arccos" => un(Un::Acos),
            "atan" | "arctan" => un(Un::Atan),
            "sinh" => un(Un::Sinh),
            "cosh" => un(Un::Cosh),
            "tanh" => un(Un::Tanh),
            "floor" => un(Un::Floor),
            "ceil" => un(Un::Ceil),
            "int" => un(Un::Trunc),
            "nint" => un(Un::Nint),
            "sgn" | "sign" => un(Un::Sgn),
            "stp" => un(Un::Step),
            "u" => un(Un::Unit),
            "u2" => un(Un::Unit2),
            "uramp" => un(Un::Ramp),
            "asinh" => un(Un::Asinh),
            "acosh" => un(Un::Acosh),
            "atanh" => un(Un::Atanh),
            "db" => un(Un::Db),
            _ => None,
        };
        if let Some(u) = one {
            need(1)?;
            return Ok(self.push(Op::Un(u, a[0])));
        }
        // (of ngspice: the comparisons with zero as functions)
        let zero = match name {
            "eq0" => Some(Bin::Eq),
            "ne0" => Some(Bin::Ne),
            "gt0" => Some(Bin::Gt),
            "lt0" => Some(Bin::Lt),
            "ge0" => Some(Bin::Ge),
            "le0" => Some(Bin::Le),
            _ => None,
        };
        if let Some(b) = zero {
            need(1)?;
            let z = self.push(Op::Const(0.0));
            return Ok(self.push(Op::Bin(b, a[0], z)));
        }
        let two = match name {
            "pow" => Some(Bin::Pow),
            // (of ngspice in a formula: the power of the magnitude with the sign of the base)
            "pwr" | "pwrs" => Some(Bin::Pwrs),
            "atan2" => Some(Bin::Atan2),
            _ => None,
        };
        if let Some(b) = two {
            need(2)?;
            return Ok(self.push(Op::Bin(b, a[0], a[1])));
        }
        match name {
            "min" | "max" => {
                if a.is_empty() {
                    bail!("{name}() needs arguments in {src:?}");
                }
                let b = if name == "min" { Bin::Min } else { Bin::Max };
                let mut r = a[0];
                for x in &a[1..] {
                    r = self.push(Op::Bin(b, r, *x));
                }
                Ok(r)
            }
            "limit" => {
                need(3)?;
                Ok(self.push(Op::Limit(a[0], a[1], a[2])))
            }
            "if" | "ternary_fcn" => {
                need(3)?;
                Ok(self.select(a[0], a[1], a[2]))
            }
            "table" | "pwl" => {
                if a.len() < 5 || a.len() % 2 == 0 {
                    bail!("{name}(x, x1, y1, x2, y2, ...) needs at least two points in {src:?}");
                }
                let mut pts = vec![];
                for p in a[1..].chunks(2) {
                    pts.push((self.constant(p[0], "a table abscissa", src)?, self.constant(p[1], "a table value", src)?));
                }
                if pts.windows(2).any(|w| w[1].0 <= w[0].0) {
                    bail!("the abscissae of {name}() must increase in {src:?}");
                }
                // (`pwl` of ngspice is not limited outside its points; `table` is)
                Ok(self.push(if name == "pwl" { Op::Pwl(a[0], pts) } else { Op::Table(a[0], pts) }))
            }
            "ddt" if self.derivatives.is_some() => {
                need(1)?;
                if let Op::Const(_) = self.ops[a[0] as usize] {
                    return Ok(self.push(Op::Const(0.0)));
                }
                let all = self.derivatives.as_mut().expect("asked above");
                let k = all.iter().position(|op| *op == a[0]).unwrap_or_else(|| {
                    all.push(a[0]);
                    all.len() - 1
                });
                self.vars.push(derivative_name(k));
                Ok(self.push(Op::Var(self.vars.len() as u32 - 1)))
            }
            "ddt" => bail!("ddt() has no value here: it is the derivative in time of the formula of a source or an element ({src:?})"),
            "idt" | "sdt" => bail!("{name}() is not supported in a formula: the integral over time is the voltage of a capacitor of 1 F fed by a source with I = ... ({src:?})"),
            _ => bail!("unknown function {name}() in expression {src:?}"),
        }
    }
}

/// Compile an expression. `scope` gives the values of the parameters,
/// `funcs` the user functions, and `resolve` turns a voltage or current
/// reference into a variable (it knows the node names of the place the
/// expression is written in).
pub fn compile(src: &str, scope: &Scope, funcs: &Funcs, resolve: &mut dyn FnMut(&VarText) -> Result<BVar>) -> Result<Program> {
    let c = Compiler { ops: vec![], vars: vec![], derivatives: None, scope, funcs, resolve };
    program(src, c).map(|(p, _)| p)
}

/// [`compile`] for a formula that may take derivatives in time, `ddt(x)`:
/// each is a variable of the program, [`derivative_name`], and what it
/// differentiates is a program of the second list (whose own variables may
/// be derivatives that stand before it there).
pub(crate) fn compile_with_derivatives(src: &str, scope: &Scope, funcs: &Funcs, resolve: &mut dyn FnMut(&VarText) -> Result<BVar>) -> Result<(Program, Vec<Program>)> {
    let c = Compiler { ops: vec![], vars: vec![], derivatives: Some(vec![]), scope, funcs, resolve };
    program(src, c)
}

/// The variable that stands for the derivative `k` of a formula.
pub(crate) fn derivative_name(k: usize) -> BVar {
    BVar::I(format!("#ddt{k}"))
}

/// The first group in braces or quotes of a formula whose value would change if they were left out: it adds,
/// compares or chooses, and an operator that binds more tightly (or a minus) stands beside it.
fn lower_group(text: &str) -> Option<String> {
    let b: Vec<char> = text.chars().collect();
    let mut open: Vec<usize> = vec![];
    for (i, &c) in b.iter().enumerate() {
        let quoted = open.last().is_some_and(|k| b[*k] == '\'');
        if c == '{' || c == '\'' && !quoted {
            open.push(i);
        } else if c == '}' || c == '\'' {
            let start = open.pop()?;
            let before = b[..start].iter().rev().find(|c| !c.is_whitespace());
            let after = b[i + 1..].iter().find(|c| !c.is_whitespace());
            let mut depth = 0i32;
            let lower = b[start + 1..i].iter().enumerate().any(|(k, &c)| {
                depth += i32::from(matches!(c, '(' | '{')) - i32::from(matches!(c, ')' | '}'));
                // (not the sign at the start, nor that of an exponent as in 1e-3)
                let sign = matches!(c, '+' | '-') && (k == 0 || k >= 2 && matches!(b[start + k], 'e' | 'E') && matches!(b[start + k - 1], '0'..='9' | '.'));
                depth == 0 && !sign && matches!(c, '+' | '-' | '<' | '>' | '=' | '?' | '&' | '|')
            });
            if lower && (before.is_some_and(|c| matches!(c, '*' | '/' | '^' | '-' | '%')) || after.is_some_and(|c| matches!(c, '*' | '/' | '^' | '%'))) {
                return Some(b[start..=i].iter().collect());
            }
        }
    }
    None
}

fn program(src: &str, mut c: Compiler) -> Result<(Program, Vec<Program>)> {
    let text = unwrapped(src);
    if let Some(group) = lower_group(text) {
        c.scope.notes.add("braces", || format!("{group} inside a formula is computed first, as in parentheses; ngspice 45 leaves out the braces there, so v(1)*{{k+1}} is v(1)*k+1 in it (parentheses are read the same way by both)"));
    }
    let root = c.text(text, HashMap::new(), 0)?;
    // the value of a program is its last operation
    if root as usize != c.ops.len() - 1 {
        let zero = c.push(Op::Const(0.0));
        c.ops.push(Op::Bin(Bin::Add, root, zero));
    }
    let whole = Program { ops: c.ops, vars: c.vars, source: text.to_string() };
    let derivatives = c.derivatives.unwrap_or_default();
    if derivatives.is_empty() {
        return Ok((whole, vec![]));
    }
    // (what is only differentiated is not part of the formula itself)
    Ok((whole.part(whole.ops.len() as u32 - 1), derivatives.iter().map(|op| whole.part(*op)).collect()))
}

/// The polynomial of a `POLY(n)` source in SPICE's coefficient order: the
/// constant, the `n` linear terms, then the products of two variables
/// (`x1 x1, x1 x2, ..., x1 xn, x2 x2, ...`), of three, and so on.
pub fn poly(vars: Vec<BVar>, coeffs: &[f64]) -> Program {
    let n = vars.len();
    let mut ops: Vec<Op> = (0..n).map(|k| Op::Var(k as u32)).collect();
    ops.push(Op::Const(coeffs.first().copied().unwrap_or(0.0)));
    let mut acc = ops.len() as u32 - 1;
    let mut k = 1;
    let mut degree = 1;
    'all: while k < coeffs.len() && n > 0 {
        // index sequences i1 <= i2 <= ... <= i_degree in lexicographic order
        let mut idx = vec![0usize; degree];
        loop {
            if k >= coeffs.len() {
                break 'all;
            }
            if coeffs[k] != 0.0 {
                ops.push(Op::Const(coeffs[k]));
                let mut term = ops.len() as u32 - 1;
                for i in &idx {
                    ops.push(Op::Bin(Bin::Mul, term, *i as u32));
                    term = ops.len() as u32 - 1;
                }
                ops.push(Op::Bin(Bin::Add, acc, term));
                acc = ops.len() as u32 - 1;
            }
            k += 1;
            // next sequence
            let mut p = degree;
            while p > 0 && idx[p - 1] == n - 1 {
                p -= 1;
            }
            if p == 0 {
                break;
            }
            let v = idx[p - 1] + 1;
            for q in idx.iter_mut().skip(p - 1) {
                *q = v;
            }
        }
        degree += 1;
    }
    if acc as usize != ops.len() - 1 {
        ops.push(Op::Const(0.0));
        let z = ops.len() as u32 - 1;
        ops.push(Op::Bin(Bin::Add, acc, z));
    }
    Program { ops, vars, source: format!("poly({n}) {coeffs:?}") }
}

/// A piecewise-linear table of one variable (`TABLE {expr} = (x1, y1) ...`).
pub fn table_of(input: Program, pts: Vec<(f64, f64)>) -> Program {
    let mut p = input;
    let last = p.ops.len() as u32 - 1;
    p.ops.push(Op::Table(last, pts));
    p.source = format!("table({})", p.source);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(v: &VarText) -> Result<BVar> {
        // nodes a, b, c -> 1, 2, 3
        let n = |s: &str| -> Node { (s.as_bytes()[0] - b'a') as usize + 1 };
        Ok(match v {
            VarText::V(p, q) => BVar::V(n(p), q.as_deref().map(n).unwrap_or(0)),
            VarText::I(d) => BVar::I(d.clone()),
        })
    }

    fn prog(src: &str) -> Program {
        let mut scope = Scope::default();
        scope.params.insert("k".into(), 2.5);
        let mut funcs = Funcs::new();
        funcs.insert("sq".into(), (vec!["x".into()], "x*x".into()));
        funcs.insert("hyp".into(), (vec!["x".into(), "y".into()], "sqrt(sq(x) + sq(y))".into()));
        compile(src, &scope, &funcs, &mut names).unwrap()
    }

    /// The gradient of the backward sweep against central differences.
    fn check(src: &str, x: &[f64]) -> f64 {
        let p = prog(src);
        assert_eq!(p.vars.len(), x.len(), "{src}: {:?}", p.vars);
        let (mut work, mut g) = (vec![], vec![0.0; x.len()]);
        let v = p.eval(x, 0.3, 27.0, &mut work, &mut g);
        for k in 0..x.len() {
            let h = 1e-6 * x[k].abs().max(1.0);
            let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
            xp[k] += h;
            xm[k] -= h;
            let fd = (p.value(&xp, 0.3, 27.0) - p.value(&xm, 0.3, 27.0)) / (2.0 * h);
            assert!((g[k] - fd).abs() <= 1e-6 * fd.abs().max(1.0), "{src}: d/dx{k} = {} against the difference quotient {fd}", g[k]);
        }
        v
    }

    #[test]
    fn values_and_gradients() {
        assert!((check("k*v(a)*v(a,b) + i(vs)", &[2.0, 3.0, 0.5]) - (2.5 * 2.0 * 3.0 + 0.5)).abs() < 1e-12);
        assert!((check("v(a)**2 + v(b)^3", &[-1.5, 2.0]) - (2.25 + 8.0)).abs() < 1e-12);
        assert!((check("exp(v(a)) / (1 + exp(v(a)))", &[0.3]) - 1.0 / (1.0 + (-0.3f64).exp())).abs() < 1e-12);
        assert!((check("hyp(v(a), v(b))", &[3.0, 4.0]) - 5.0).abs() < 1e-12);
        assert!((check("v(a) > 1 ? v(a)*v(a) : 2*v(a) - 1", &[1.5]) - 2.25).abs() < 1e-12);
        assert!((check("limit(v(a), -1, 1) + min(v(b), 3) + max(v(b), v(a))", &[0.4, 2.0]) - (0.4 + 2.0 + 2.0)).abs() < 1e-12);
        assert!((check("table(v(a), 0, 0, 1, 2, 3, 3)", &[2.0]) - 2.5).abs() < 1e-12);
        assert!((check("pwr(v(a), 1.5) + pwrs(v(a), 2) + sqrt(v(b)) + ln(v(b)) + atan2(v(a), v(b))", &[-2.0, 4.0]) - (-(2f64.powf(1.5)) - 4.0 + 2.0 + 4f64.ln() + (-2f64).atan2(4.0))).abs() < 1e-12);
        assert!((check("sin(6.283185307179586*1k*time)*v(a)", &[2.0]) - (6.283185307179586e3 * 0.3f64).sin() * 2.0).abs() < 1e-9);
        // the inverse hyperbolic functions, u2 inside its ramp, and pwl inside and beyond its points
        let expected = 0.4f64.asinh() + 2.4f64.acosh() + 0.4f64.atanh() + 0.4 + 0.8 + (3.0 + 0.5 * (5.0 - 3.0)) + (0.0 + 2.0 * (-1.5));
        assert!((check("asinh(v(a)) + acosh(2 + v(a)) + atanh(v(a)) + u2(v(a)) + pwl(v(a), 0, 0, 1, 2, 3, 3) + pwl(v(b), 0, 0, 1, 2, 3, 3) + pwl(v(c), 0, 0, 1, 2, 3, 3)", &[0.4, 5.0, -1.5]) - expected).abs() < 1e-12);
        check("tanh(v(a)) + cosh(v(a)) - sinh(v(a)) + tan(v(a)) + asin(v(a)) + acos(v(a)) + atan(v(a)) + abs(v(a)) + uramp(v(a)) + db(v(a))", &[0.4]);
    }

    #[test]
    fn constants_fold_and_exp_does_not_overflow() {
        let p = prog("2*k + pi");
        assert_eq!(p.ops.len(), 1 + 4, "{:?}", p.ops); // the operands and the folded results; the last is the value
        assert!((p.value(&[], 0.0, 27.0) - (5.0 + std::f64::consts::PI)).abs() < 1e-15);
        let big = prog("exp(v(a))");
        let (mut w, mut g) = (vec![], vec![0.0]);
        let v = big.eval(&[1000.0], 0.0, 27.0, &mut w, &mut g);
        assert!(v.is_finite() && g[0].is_finite() && g[0] > 0.0);
        assert!(!prog("v(a)").uses_time() && prog("time*v(a)").uses_time());
    }

    #[test]
    fn references_with_awkward_node_names() {
        let (clean, refs) = take_refs("2*V(out+, in-) + i(Vsense) - v( 3 )").unwrap();
        assert_eq!(refs, vec![VarText::V("out+".into(), Some("in-".into())), VarText::I("vsense".into()), VarText::V("3".into(), None)]);
        assert!(clean.contains("__ref0") && clean.contains("__ref2") && !clean.contains("out+"));
        // an identifier that only ends in v or i is not a reference
        assert!(take_refs("div(2)").unwrap().1.is_empty());
    }

    #[test]
    fn polynomial_order() {
        // two variables: p0 + p1 x + p2 y + p3 x^2 + p4 x y + p5 y^2 + p6 x^3 + p7 x^2 y
        let p = poly(vec![BVar::V(1, 0), BVar::V(2, 0)], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let (x, y) = (0.5, -2.0);
        let want = 1.0 + 2.0 * x + 3.0 * y + 4.0 * x * x + 5.0 * x * y + 6.0 * y * y + 7.0 * x * x * x + 8.0 * x * x * y;
        let (mut w, mut g) = (vec![], vec![0.0; 2]);
        assert!((p.eval(&[x, y], 0.0, 27.0, &mut w, &mut g) - want).abs() < 1e-12);
        assert!((g[0] - (2.0 + 8.0 * x + 5.0 * y + 21.0 * x * x + 16.0 * x * y)).abs() < 1e-12);
        assert!((g[1] - (3.0 + 5.0 * x + 12.0 * y + 8.0 * x * x)).abs() < 1e-12);
        // one variable: a plain polynomial
        let q = poly(vec![BVar::V(1, 0)], &[0.0, 0.0, 0.0, 2.0]);
        assert!((q.value(&[3.0], 0.0, 27.0) - 54.0).abs() < 1e-12);
    }

    #[test]
    fn errors_say_what_is_wrong() {
        let scope = Scope::default();
        let funcs = Funcs::new();
        let e = compile("2*out", &scope, &funcs, &mut names).unwrap_err().to_string();
        assert!(e.contains("v(out)"), "{e}");
        let e = compile("ddt(v(a))", &scope, &funcs, &mut names).unwrap_err().to_string();
        assert!(e.contains("derivative in time"), "{e}");
        for name in ["idt", "sdt"] {
            let e = compile(&format!("{name}(v(a))"), &scope, &funcs, &mut names).unwrap_err().to_string();
            assert!(e.contains("the voltage of a capacitor of 1 F"), "{e}");
        }
    }

    #[test]
    fn the_integral_of_a_function_of_one_variable() {
        let at = |src: &str, x: f64| {
            let p = prog(src).integral(2.0);
            let (mut work, mut g) = (vec![], vec![0.0]);
            let q = p.eval(&[x], 0.0, 27.0, &mut work, &mut g);
            assert!((g[0] - 2.0 * prog(src).value(&[x], 0.0, 27.0)).abs() <= 1e-15 * g[0].abs(), "{src}: the slope is the function");
            q / 2.0
        };
        let close = |src: &str, x: f64, want: f64| assert!((at(src, x) - want).abs() <= 1e-10 * want.abs(), "{src} from 0 to {x}: {} instead of {want}", at(src, x));
        for x in [-3.0, -1e-9, 1e-6, 0.4, 0.9999, 17.0] {
            close("1 + 0.5*v(a)*v(a)", x, x + x.powi(3) / 6.0);
            close("1 + tanh(v(a))", x, x + (2.0 * (0.5 * x).sinh().powi(2)).ln_1p());
            close("1 + abs(v(a) - 0.3)", x, if x < 0.3 { 1.3 * x - 0.5 * x * x } else { 0.7 * x + 0.5 * x * x + 0.09 });
            // a step of the function: exact on both sides of it
            close("v(a) > 0.25 ? 3 : 1", x, x + 2.0 * (x - 0.25f64).max(0.0));
        }
        assert_eq!(at("1 + v(a)", 0.0), 0.0);
        // the depletion capacitance of a junction, up to its pole
        for x in [-20.0f64, 0.5, 0.999999] {
            close("1/sqrt(1 - v(a))", x, 2.0 * (1.0 - (1.0 - x).sqrt()));
        }
    }

    #[test]
    fn programs_are_rewritten() {
        let ab = BVar::V(1, 2);
        // the difference of two voltages is one voltage
        let p = prog("1 + sq(v(a) - v(b))").differences();
        assert!(p.only_of(&ab), "{:?}", p.vars);
        assert_eq!(p.value(&[3.0], 0.0, 27.0), 10.0);
        // (not where the voltages have another use beside it, and not without a value at zero, or with the time)
        assert!(!prog("v(a)*sq(v(a) - v(b))").differences().only_of(&ab), "v(a)");
        assert!(!prog("1/v(a,b)").only_of(&ab) && !prog("time*v(a,b)").only_of(&ab) && !prog("v(b)").only_of(&ab));
        // half of a variable wherever it stands, and a factor behind
        let i = BVar::I("l1".into());
        let p = prog("k + i(l1)*i(l1) + v(a)").scaled(&i, 0.5).times(BVar::I("x".into()));
        let k = |v: &BVar| p.vars.iter().position(|w| w == v).unwrap();
        let mut x = [0.0; 3];
        (x[k(&i)], x[k(&BVar::V(1, 0))], x[k(&BVar::I("x".into()))]) = (6.0, 1.0, 10.0);
        assert_eq!(p.value(&x, 0.0, 27.0), (2.5 + 9.0 + 1.0) * 10.0);
    }

    /// The tables of a netlist, and the value of a signal of one of them.
    fn run(netlist: &str) -> Vec<crate::run::Table> {
        let (tables, warnings) = crate::run::simulate(netlist, &[], &Default::default()).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        tables
    }

    /// The signal at `t`, on the straight line between two points.
    fn at(table: &crate::run::Table, name: &str, t: f64) -> f64 {
        let y = &table.data[table.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} in {:?}", table.names))];
        let k = table.sweep.partition_point(|x| *x < t).clamp(1, table.sweep.len() - 1);
        let (a, b) = (table.sweep[k - 1], table.sweep[k]);
        y[k - 1] + (y[k] - y[k - 1]) * (t - a) / (b - a)
    }

    fn phasor(table: &crate::run::Table, name: &str) -> (f64, f64) {
        let k = table.names.iter().position(|n| n == name).unwrap();
        (table.data[k][0], table.imag.as_ref().unwrap()[k][0])
    }

    fn near(got: f64, want: f64, rel: f64) {
        assert!((got - want).abs() <= rel * want.abs(), "{got} instead of {want}");
    }

    #[test]
    fn capacitances_written_as_formulas() {
        // ngspice 45.2 -b, `.options reltol=1e-5`, `meas tran ... find v(a) at=130u`: 1.488399, 0.6837498, 1.202764;
        // `ac lin 1 10k 10k`: (0.66682282643, -0.4713492809), (0.33348952969, -0.4714597154), (0.71695680, -0.45047724)
        let net = "t
Vin in 0 dc 0.5 ac 1 sin(0.5 1.5 10k)
R1 in a 10k
C1 a 0 c='1n*(1+0.5*v(a)*v(a))'
R2 in b 10k
C2 b 0 c='1n*(1+0.5*v(in)*v(in))' m=2
R3 in c 10k
C3 c 0 c='1n*(1+time*1e4)'
* the same as the first: the other way round, by the difference of the two voltages, and without c =
R4 in d 10k
C4 0 d '1n*(1+0.5*v(d)*v(d))'
R5 in e 10k
V5 f 0 3
C5 e f c = {1n*(1+0.5*(v(e) - v(f) + 3)^2)}
.options reltol=1e-5
.tran 0.1u 200u 0 0.1u
.ac lin 1 10k 10k
.end
";
        let tables = run(net);
        for (name, want) in [("v(a)", 1.488399), ("v(b)", 0.6837498), ("v(c)", 1.202764), ("v(d)", 1.488399), ("v(e)", 1.488399)] {
            near(at(&tables[0], name, 130e-6), want, 5e-6);
        }
        for (name, re, im) in [("v(a)", 0.66682282643, -0.4713492809), ("v(b)", 0.33348952969, -0.4714597154), ("v(c)", 0.71695680, -0.45047724), ("v(d)", 0.66682282643, -0.4713492809), ("v(e)", 0.66682282643, -0.4713492809)] {
            let (x, y) = phasor(&tables[1], name);
            near(x, re, 1e-7);
            near(y, im, 1e-7);
        }
        // A capacitance that is a function of its own voltage has a charge. In the periodic state no charge is left
        // over a period, so no direct current flows through the resistor: the mean of v(a) is that of the source,
        // 0.5 V. (The current C(v) dv/dt that SPICE integrates leaves some: 0.5002445 V in ngspice from 100u to 200u.)
        let t = &run(&net.replace(".tran 0.1u 200u", ".tran 0.1u 300u"))[0];
        let y = &t.data[t.names.iter().position(|n| n == "v(a)").unwrap()];
        let from = t.sweep.iter().position(|x| *x >= 200e-6).unwrap();
        let first = 0.5 * (y[from] + at(t, "v(a)", 200e-6)) * (t.sweep[from] - 200e-6);
        let mean = (first + (from + 1..t.sweep.len()).map(|k| 0.5 * (y[k] + y[k - 1]) * (t.sweep[k] - t.sweep[k - 1])).sum::<f64>()) / 100e-6;
        near(mean, 0.5, 2e-6);
    }

    #[test]
    fn inductances_written_as_formulas() {
        // ngspice 45.2 -b, as above: v(a) = 0.4381801, i(vs) = 1.488399e-3, v(b) = 0.2934775; `ac lin 1 10k 10k`:
        // (0.33317717, 0.47134929), (0.11104172, 0.31418379)
        let net = "t
Vin in 0 dc 0.5 ac 1 sin(0.5 1.5 10k)
R1 in a 1k
Vs a a1 0
L1 a1 0 L='10m*(1+0.5*i(Vs)*i(Vs)*1e6)'
R2 in b 1k
L2 b 0 L='10m*(1+0.5*v(in)*v(in))' m=2
* the first by the inductor's own current
R3 in c 1k
L3 c 0 '10m*(1+0.5*i(L3)*i(L3)*1e6)'
.options reltol=1e-5
.tran 0.1u 200u 0 0.1u
.ac lin 1 10k 10k
.end
";
        let tables = run(net);
        for (name, want) in [("v(a)", 0.4381801), ("i(vs)", 1.488399e-3), ("v(b)", 0.2934775), ("v(c)", 0.4381801), ("i(l3)", 1.488399e-3)] {
            near(at(&tables[0], name, 130e-6), want, 1e-5);
        }
        for (name, re, im) in [("v(a)", 0.33317717, 0.47134929), ("v(b)", 0.11104172, 0.31418379), ("v(c)", 0.33317717, 0.47134929)] {
            let (x, y) = phasor(&tables[1], name);
            near(x, re, 5e-8);
            near(y, im, 5e-8);
        }
    }

    #[test]
    fn formula_elements_take_the_words_of_plain_ones() {
        // with a value that happens to be a formula, the element is the plain one: m, scale, the temperature
        // coefficients, dtemp and temp, the multiplier of a block, and values that depend on the circuit in name only
        let net = |c: &str, l: &str, cf: &str, lf: &str| format!("t
Vin in 0 dc 1 ac 1 pulse(0 1 1u 10n 10n 20u 50u)
* (corners at the times compared below: both runs have a time point there; the steps, which differ, are short enough for 2e-6)
Vt t 0 pwl(0 0 2u 1 5u 0 21.5u 1 30u 0)
X1 in cell m=3
R1 in b 1k
R2 in d 1k
C1 b 0 {c} m=2 scale=1.5 tc1=1m tc2=2u dtemp=20
C2 b in {c} temp=100 tc1=1m
L1 d 0 {l} m=2 scale=1.5 tc1=1m tc2=2u dtemp=20
.subckt cell in
R1 in x 3k
C1 x y {cf}
R2 in y 3k
L1 y 0 {lf}
.ends
.temp 77
.options reltol=1e-7
.tran 0.1u 40u 0 5n
.ac lin 1 50k 50k
.end
");
        let plain = run(&net("1n", "1m", "1n", "1m"));
        let formula = run(&net("c='1n*(1+0*v(b))'", "l='1m*(1+0*v(in))'", "'1n*(1 + 0*v(in))'", "'1m*(1+0*i(l1)*v(x))'"));
        for t in [2e-6, 5e-6, 21.5e-6, 30e-6] {
            for name in ["v(b)", "v(d)", "i(l1)", "i(vin)", "v(x1.x)", "v(x1.y)", "i(x1.l1)"] {
                assert!((at(&plain[0], name, t) - at(&formula[0], name, t)).abs() < 2e-6, "{name} at {t}: {} and {}", at(&plain[0], name, t), at(&formula[0], name, t));
            }
        }
        for name in ["v(b)", "v(d)", "i(l1)", "v(x1.x)", "v(x1.y)", "i(x1.l1)"] {
            let (p, f) = (phasor(&plain[1], name), phasor(&formula[1], name));
            assert!((p.0 - f.0).abs().max((p.1 - f.1).abs()) < 1e-12, "{name}: {p:?} and {f:?}");
        }
        // three inductors in parallel, of an inductance that depends on the current of each: a third of the current
        // in each of them, by m on the line, by m of the block, and by one inductor behind three times the resistance
        let net = "t
Vin in 0 sin(0 3 10k)
R1 in a 1k
L1 a 0 L='10m*(1+4e6*i(L1)^2)' m=3
R2 in b 1k
X2 b cell m=3
R3 in c 3k
X3 c cell
* the same with the voltage of the source beside the current
R4 in d 1k
L4 d 0 L='10m*(1+4e6*i(L4)^2 + 0*v(in))' m=3
.subckt cell x
L1 x 0 L='10m*(1+4e6*i(L1)^2)'
.ends
.options reltol=1e-6
.tran 0.1u 130u 0 0.1u
.end
";
        let t = &run(net)[0];
        for (x, y) in [("v(b)", "v(a)"), ("v(c)", "v(a)"), ("v(d)", "v(a)"), ("i(x2.l1)", "i(l1)")] {
            assert!((at(t, x, 127e-6) - at(t, y, 127e-6)).abs() <= 1e-5 * at(t, y, 127e-6).abs(), "{x} {} and {y} {}", at(t, x, 127e-6), at(t, y, 127e-6));
        }
        near(at(t, "i(x3.l1)", 127e-6), at(t, "i(l1)", 127e-6) / 3.0, 1e-5);
    }

    #[test]
    fn derivatives_in_time_in_formulas() {
        // B1: the slope of 1.5 sin(2 pi 10k t); B2: its second derivative; B3 is a capacitor of 1 nF, C4 one with half
        // of its current from a formula; B5: the derivative of a function of the time
        let w = 2.0 * std::f64::consts::PI * 1e4;
        let net = |b3: &str, b4: &str| format!("t
Vin in 0 dc 0.5 ac 1 sin(0.5 1.5 10k)
B1 a 0 V=ddt(v(in))*1e-5
B2 b 0 V='ddt(ddt(v(in)))*1e-10 + 2*ddt(v(in))*1e-5'
R3 in c 10k
{b3}
R4 in d 10k
C4 d 0 0.5n
{b4}
B5 e 0 V=1e-5*ddt(sin(6.283185307179586*1e4*time))
R5 e 0 1k
.options reltol=1e-6
.tran 0.1u 200u 0 0.1u
.ac lin 1 10k 10k
.end
");
        let tables = run(&net("B3 c 0 I=1n*ddt(v(c))", "G4 d 0 value={ddt(0.5n*v(d))}"));
        let plain = run(&net("C3 c 0 1n", "C5 d 0 0.5n"));
        for t in [30e-6, 81e-6, 130e-6] {
            let phase = w * t;
            assert!((at(&tables[0], "v(a)", t) - 1.5 * w * 1e-5 * phase.cos()).abs() < 1e-4);
            assert!((at(&tables[0], "v(b)", t) - (3.0 * w * 1e-5 * phase.cos() - 1.5 * w * w * 1e-10 * phase.sin())).abs() < 1e-3);
            assert!((at(&tables[0], "v(e)", t) - w * 1e-5 * phase.cos()).abs() < 1e-4);
            for name in ["v(c)", "v(d)"] {
                assert!((at(&tables[0], name, t) - at(&plain[0], name, t)).abs() < 5e-5, "{name} at {t}");
            }
        }
        // before the first step the derivative is zero, and in a small-signal analysis it is j omega
        assert_eq!(tables[0].data[tables[0].names.iter().position(|n| n == "v(a)").unwrap()][0], 0.0);
        let (re, im) = phasor(&tables[1], "v(a)");
        assert!(re.abs() < 1e-15);
        near(im, w * 1e-5, 1e-12);
        let (re, im) = phasor(&tables[1], "v(b)");
        near(re, -w * w * 1e-10, 1e-12);
        near(im, 2.0 * w * 1e-5, 1e-12);
        for name in ["v(c)", "v(d)"] {
            let (p, f) = (phasor(&plain[1], name), phasor(&tables[1], name));
            assert!((p.0 - f.0).abs().max((p.1 - f.1).abs()) < 1e-12, "{name}: {p:?} and {f:?}");
        }
        assert_eq!(phasor(&tables[1], "v(e)"), (0.0, 0.0));
        // a derivative inside a block that stands twice in parallel
        let net = |x: &str| format!("t\nVin in 0 sin(0 1 10k)\nR1 in a 10k\n{x}\n.subckt cell x\nB1 x 0 I='1n*(1+v(x)^2)*ddt(v(x))'\n.ends\n.options reltol=1e-6\n.tran 0.1u 130u 0 0.1u\n.end\n");
        let (one, two) = (run(&net("X1 a cell m=2")), run(&net("X1 a cell\nX2 a cell")));
        assert!((at(&one[0], "v(a)", 117e-6) - at(&two[0], "v(a)", 117e-6)).abs() < 1e-6);
    }

    #[test]
    fn the_time_step_follows_the_charge_and_flux_of_formula_elements() {
        // 1 V behind an RC or RL time constant of 1 us, from a step of 1 ns: v(a) = 1 - exp(-t/tau), smoothed by the
        // ramp, with the element as a number, as a charge or flux, and as C dv/dt or L di/dt. The longest step
        // allowed, 1 us, is far too long: the error of the charge has to choose it.
        let tau = 1e-6;
        let exact = |t: f64| 1.0 - (tau / 1e-9) * ((-(t - 1e-9) / tau).exp() - (-t / tau).exp());
        let error = |element: &str, reltol: f64| {
            let t = &run(&format!("t\nVin in 0 pulse(0 1 0 1n 1n 1 2)\nVc c 0 1\n{element}\n.options reltol={reltol}\n.tran 1u 10u 0 1u\n.end\n"))[0];
            let y = &t.data[t.names.iter().position(|n| n == "v(a)").unwrap()];
            let worst = t.sweep.iter().zip(y).filter(|(t, _)| **t >= 1e-9).map(|(t, y)| (y - exact(*t)).abs()).fold(0.0, f64::max);
            (worst, t.sweep.len())
        };
        for (plain, formulas) in [
            ("R1 in a 1k\nC1 a 0 1n", ["R1 in a 1k\nC1 a 0 c='1n*(1+0*v(a))'", "R1 in a 1k\nC1 a 0 c='1n*v(c)'"]),
            ("L1 in a 1m\nR1 a 0 1k", ["L1 in a l='1m*(1+0*i(l1))'\nR1 a 0 1k", "L1 in a l='1m*v(c)'\nR1 a 0 1k"]),
        ] {
            for reltol in [1e-3, 1e-5] {
                let (worst, points) = error(plain, reltol);
                assert!(worst < 1.6 * reltol.sqrt() * 0.1 && points < 80, "{plain}: {worst:e} with {points} points");
                for formula in formulas {
                    let (w, p) = error(formula, reltol);
                    assert!(w < 1.05 * worst && p < points + 5, "{formula}: {w:e} with {p} points, {plain}: {worst:e} with {points}");
                }
            }
        }
        // What jumps where the slope of a signal does says nothing about the time step: the derivative of a
        // derivative, and a capacitance across the source that is set to one.
        let points = |more: &str| run(&format!("t\nVin in 0 sin(0 3 10k)\nR1 in a 1k\nD1 a 0 dm\nC1 a 0 1n\n{more}\n.model dm d is=1f\n.tran 1u 300u\n.end\n"))[0].sweep.len();
        let (without, with) = (points(""), points("B1 b 0 V='1e-10*ddt(ddt(v(a))) + 1e-5*ddt(v(a))'\nC2 b 0 1n"));
        assert!(with < without + without / 10, "{with} points for {without}");
    }

    #[test]
    fn formulas_with_derivatives_in_the_periodic_analyses() {
        // the periodic state of three elements given by formulas, from the shooting method, from harmonic balance and
        // from a transient of ten periods; the derivative of the source is 1.5 w cos(w t) * 1e-5
        let net = |an: &str| format!("t
Vin in 0 dc 0.5 sin(0.5 1.5 10k)
R1 in a 10k
C1 a 0 c='1n*(1+0.5*v(a)*v(a))'
R2 in b 10k
C2 b 0 c='1n*(1+0.5*v(in)*v(in))' m=2
B3 c 0 V=ddt(v(in))*1e-5
RL in l 1k
L1 l 0 L='10m*(1+0.5*i(L1)*i(L1)*1e6)'
.options reltol=1e-6
{an}
.end
");
        let tran = &run(&net(".tran 0.1u 1m 0 0.1u"))[0];
        let pss = &run(&net(".pss 100u steps=1000 tstab=200u"))[0];
        let hb = &run(&net(".hb 10k 15 tstab=200u"))[0];
        let e = format!("{:#}", crate::run::simulate(&net(".pss 100u method=trap"), &[], &Default::default()).unwrap_err());
        assert!(e.contains("ddt() in the formula of b3"), "{e}");
        for name in ["v(a)", "v(b)", "v(c)", "v(l)"] {
            let want = at(tran, name, 930e-6);
            assert!((at(pss, name, pss.sweep[0] + 30e-6) - want).abs() < 1e-4, "{name}: {} by shooting, {want} by the transient", at(pss, name, pss.sweep[0] + 30e-6));
            let k = hb.names.iter().position(|n| n == name).unwrap();
            let sum: f64 = hb.sweep.iter().enumerate().map(|(q, f)| {
                let (s, c) = (2.0 * std::f64::consts::PI * f * 30e-6).sin_cos();
                hb.data[k][q] * c - hb.imag.as_ref().unwrap()[k][q] * s
            }).sum();
            assert!((sum - want).abs() < 1e-4, "{name}: {sum} by harmonic balance, {want} by the transient");
        }
        let w = 2.0 * std::f64::consts::PI * 1e4;
        assert!((at(tran, "v(c)", 930e-6) - 1.5 * w * 1e-5 * (w * 30e-6).cos()).abs() < 1e-4);
    }

    #[test]
    fn what_a_formula_element_cannot_do_is_said() {
        let warnings = |net: &str| crate::parse::parse(net).unwrap().warnings;
        let w = warnings("t\nV1 in 0 1\nR1 in a 1k\nC1 a 0 c='1n*(1+v(a))' ic=1\n.end\n");
        assert!(w.len() == 1 && w[0].contains("ic = is not used"), "{w:?}");
        let error = |net: &str| format!("{:#}", crate::parse::parse(net).unwrap_err());
        let e = error("t\nV1 a 0 1\nL1 a 0 l='1m*(1+i(l1))'\nL2 b 0 1m\nK1 l1 l2 0.5\nR1 b 0 1\n.end\n");
        assert!(e.contains("the inductance of l1 is a formula"), "{e}");
        // the current of an element inside a block that stands twice is that of both
        let e = error("t\nV1 in 0 1\nX1 in b m=2\n.subckt b x\nVs x y 0\nC1 y 0 c='1n*(1+i(vs))'\n.ends\n.end\n");
        assert!(e.contains("i(x1.vs)") && e.contains("2 times in parallel"), "{e}");
        let e = error("t\nV1 in 0 1\nX1 in b m=2\n.subckt b x\nVs x y 0\nB1 y 0 I=1n*ddt(i(vs))\n.ends\n.end\n");
        assert!(e.contains("i(x1.vs)") && e.contains("2 times in parallel"), "{e}");
        let e = error("t\nV1 in 0 1\n.param x='ddt(1)'\nR1 in 0 x\n.end\n");
        assert!(e.contains("ddt"), "{e}");
    }
}
