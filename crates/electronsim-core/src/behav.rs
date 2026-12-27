//! Behavioural expressions: the right-hand sides of `B` sources, of `E` and
//! `G` sources given by a formula (`value = {...}`, `vol = '...'`,
//! `cur = '...'`), and of polynomial (`POLY`) and tabulated sources.
//!
//! An expression of node voltages `v(a)`, `v(a, b)`, branch currents
//! `i(vname)`, `time` and `temper` is compiled once into a short program of
//! operations. Evaluating the program gives the value and, by one backward
//! sweep over the same operations (reverse mode), its exact derivative with
//! respect to every variable: what the Newton iteration and the small-signal
//! analyses stamp.
//!
//! Conventions, as in SPICE: `log` and `ln` are the natural logarithm,
//! `log10` the decimal one; `sqrt`, `ln` and `log10` of a negative argument
//! use its absolute value; `pwr(x, y)` is `|x|^y` and `pwrs(x, y)` keeps the
//! sign of `x`; `x ** y` and `x ^ y` are `x^y` for an integer `y` and `|x|^y`
//! otherwise. `exp` continues linearly above an argument of 100, so that an
//! iterate far from the solution cannot overflow.

use crate::circuit::Node;
use crate::expr::{Scope, Tok, tokenize};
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

    /// The value at the variable values `x` (one per entry of `vars`);
    /// `grad[k]` receives the derivative with respect to `x[k]`. `work` is
    /// scratch space kept by the caller between evaluations.
    pub fn eval(&self, x: &[f64], time: f64, temp: f64, work: &mut Vec<f64>, grad: &mut [f64]) -> f64 {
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
                Op::Const(_) | Op::Time | Op::Temp => {}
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
                    "hertz" => {
                        self.scope.notes.add("hertz", || "hertz is read as 0 in a formula: the frequency of an AC analysis is not given to formulas, which have their value of the operating point at every frequency".into());
                        self.push(Op::Const(0.0))
                    }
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
            "ddt" | "idt" | "sdt" => bail!("{name}() is not supported in a formula: a charge is written `Q = ...` on a B source and integrated by the simulator ({src:?})"),
            _ => bail!("unknown function {name}() in expression {src:?}"),
        }
    }
}

/// Compile an expression. `scope` gives the values of the parameters,
/// `funcs` the user functions, and `resolve` turns a voltage or current
/// reference into a variable (it knows the node names of the place the
/// expression is written in).
pub fn compile(src: &str, scope: &Scope, funcs: &Funcs, resolve: &mut dyn FnMut(&VarText) -> Result<BVar>) -> Result<Program> {
    let text = src.trim();
    let text = text.strip_prefix('{').and_then(|s| s.strip_suffix('}')).or_else(|| text.strip_prefix('\'').and_then(|s| s.strip_suffix('\''))).unwrap_or(text);
    let mut c = Compiler { ops: vec![], vars: vec![], scope, funcs, resolve };
    let root = c.text(text, HashMap::new(), 0)?;
    // the value of a program is its last operation
    if root as usize != c.ops.len() - 1 {
        let zero = c.push(Op::Const(0.0));
        c.ops.push(Op::Bin(Bin::Add, root, zero));
    }
    Ok(Program { ops: c.ops, vars: c.vars, source: text.to_string() })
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
        assert!(e.contains("Q ="), "{e}");
    }
}
