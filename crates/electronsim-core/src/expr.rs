//! Numbers and expressions of a netlist: SPICE magnitude suffixes
//! (`2.2u`, `1meg`, `10mil`), parameters, arithmetic, the usual functions,
//! the functions of `.func` lines, and the statistical functions of Monte
//! Carlo runs (`gauss`, `agauss`, `unif`, `aunif`, `limit`).

use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A deterministic random generator (xoshiro256++): the statistical
/// functions of one Monte Carlo sample draw from it.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        // splitmix64 to fill the state
        let mut z = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Rng { s: [next(), next(), next(), next()], spare: None }
    }
    pub fn next_u64(&mut self) -> u64 {
        let r = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        r
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let (u1, u2) = (self.uniform().max(1e-300), self.uniform());
        let r = (-2.0 * u1.ln()).sqrt();
        let t = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * t.sin());
        r * t.cos()
    }
}


/// The user functions of a netlist (`.func name(a, b) = ...`): the names of
/// the arguments and the body, by name.
pub type Funcs = HashMap<String, (Vec<String>, String)>;

/// Remarks about numbers that another SPICE dialect reads with another
/// value (`1.5x`, `20amps`). The reader of the netlist turns them into
/// warnings; the first remark of each kind is kept. The scopes made from a
/// scope share its remarks.
#[derive(Clone, Debug, Default)]
pub struct Notes(Arc<Mutex<NotesKept>>);

#[derive(Debug, Default)]
struct NotesKept {
    kinds: Vec<&'static str>,
    /// the remarks not taken yet, each with the line it is about once that is known
    new: Vec<(Option<(u32, u32)>, String)>,
}

impl Notes {
    pub(crate) fn add(&self, kind: &'static str, text: impl FnOnce() -> String) {
        let mut n = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if !n.kinds.contains(&kind) {
            n.kinds.push(kind);
            n.new.push((None, text()));
        }
    }
    /// Say that the remarks made since the last call are about line `no` of the file number `file`.
    pub fn stamp(&self, file: u32, no: u32) {
        for n in &mut self.0.lock().unwrap_or_else(|e| e.into_inner()).new {
            n.0.get_or_insert((file, no));
        }
    }
    /// The remarks made since the last call, each with its file number and line when they were given.
    pub fn take(&self) -> Vec<(Option<(u32, u32)>, String)> {
        std::mem::take(&mut self.0.lock().unwrap_or_else(|e| e.into_inner()).new)
    }
}

/// Parameter values, user functions and, in a Monte Carlo sample, the
/// random generator.
#[derive(Clone, Debug, Default)]
pub struct Scope {
    pub params: HashMap<String, f64>,
    pub rng: Option<Rng>,
    /// the functions of `.func` lines
    pub funcs: Arc<Funcs>,
    pub notes: Notes,
    /// The netlist defines a parameter `temp`: the name then never stands
    /// for the circuit temperature `temper`, also before it has its value.
    pub own_temp: bool,
    /// Whether an expression has used the circuit temperature: its value is
    /// then another one at another temperature. Shared by the scopes that
    /// are made from this one.
    pub used_temper: Arc<std::sync::atomic::AtomicBool>,
}

impl Scope {
    pub fn get(&self, name: &str) -> Option<f64> {
        self.params.get(name).copied()
    }
    /// A scope with the same parameters and functions (the random generator stays with `self`).
    pub fn inner(&self) -> Scope {
        Scope { params: self.params.clone(), rng: None, funcs: self.funcs.clone(), notes: self.notes.clone(), own_temp: self.own_temp, used_temper: self.used_temper.clone() }
    }
}

/// A name in an expression that is not a parameter: the expression may be
/// evaluated again once the parameter is defined.
#[derive(Debug)]
pub struct UnknownName {
    pub name: String,
    pub expr: String,
}

impl std::fmt::Display for UnknownName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown parameter {:?} in expression {:?}", self.name, self.expr)
    }
}

impl std::error::Error for UnknownName {}

/// Letters after a number that HSPICE reads otherwise than ngspice.
#[derive(Clone, Copy, PartialEq)]
enum Letters {
    Plain,
    /// `x`: mega in HSPICE, a unit letter in ngspice
    Mega,
    /// `amps`: a unit in HSPICE, atto and unit letters in ngspice
    Amps,
    /// `a` alone: atto in ngspice and HSPICE, the unit ampere in Xyce
    Atto,
}

/// A SPICE number: a float followed by an optional magnitude suffix and
/// unit letters (`10k`, `2.2uF`, `1meg`, `5mil`, `3e-9`). The exponent may
/// be written with `d` (`1d3`), and the micro sign stands for `u`. Of the
/// HSPICE forms, `x` is mega and `amps` is a unit (ngspice reads `1.5x` as
/// 1.5 and `20amps` as 20 atto).
pub fn parse_number(s: &str) -> Option<f64> {
    read_number(s).map(|(v, _)| v)
}

fn read_number(s: &str) -> Option<(f64, Letters)> {
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let digits_start = i;
    while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
        i += 1;
    }
    if i == digits_start || !b[digits_start..i].iter().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let mantissa = i;
    if i < b.len() && matches!(b[i], b'e' | b'E' | b'd' | b'D') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        if j < b.len() && b[j].is_ascii_digit() {
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }
    let base: f64 = if i > mantissa && matches!(b[mantissa], b'd' | b'D') {
        format!("{}e{}", &s[..mantissa], &s[mantissa + 1..i]).parse().ok()?
    } else {
        s[..i].parse().ok()?
    };
    let rest = s[i..].to_ascii_lowercase();
    if !rest.chars().all(|c| c.is_ascii_alphabetic() || is_micro(c)) {
        return None;
    }
    let mut letters = Letters::Plain;
    let scale = if rest.starts_with("meg") {
        1e6
    } else if rest.starts_with("mil") {
        25.4e-6
    } else if rest.starts_with("amp") {
        letters = Letters::Amps;
        1.0
    } else {
        match rest.chars().next() {
            None => 1.0,
            Some('t') => 1e12,
            Some('g') => 1e9,
            Some('x') => {
                letters = Letters::Mega;
                1e6
            }
            Some('k') => 1e3,
            Some('m') => 1e-3,
            Some('u') => 1e-6,
            Some(c) if is_micro(c) => 1e-6,
            Some('n') => 1e-9,
            Some('p') => 1e-12,
            Some('f') => 1e-15,
            Some('a') => {
                if rest == "a" {
                    letters = Letters::Atto;
                }
                1e-18
            }
            // unit letters without a magnitude (v, s, h, ohm, ...)
            Some(_) => 1.0,
        }
    };
    Some((base * scale, letters))
}

/// The micro sign and the Greek letter mu (`1µ`, as LTspice writes it).
fn is_micro(c: char) -> bool {
    c == '\u{b5}' || c == '\u{3bc}'
}

/// A number of a netlist, with a remark when HSPICE and ngspice read its letters differently.
fn number(text: &str, notes: &Notes) -> Option<f64> {
    let (v, letters) = read_number(text)?;
    match letters {
        Letters::Plain => {}
        Letters::Mega => notes.add("x", || format!("{text} is read as {v}: the letter x is mega, as in HSPICE (ngspice takes it for a unit letter and reads {}); meg is mega in both", v / 1e6)),
        Letters::Amps => notes.add("amps", || format!("{text} is read as {v}: the letters are the unit ampere, as in HSPICE (ngspice reads the a as atto: {:e})", v * 1e-18)),
        Letters::Atto => notes.add("a", || format!("{text} is read as {v:e}: the letter a is atto, as in ngspice and HSPICE (Xyce takes it for the unit ampere and reads {})", v * 1e18)),
    }
    Some(v)
}

/// `x ** y`: the power of mathematics when `y` is a whole number, else
/// `|x| ** y` (which is what ngspice computes for every `y`).
pub(crate) fn power(x: f64, y: f64) -> f64 {
    if y.fract() == 0.0 && y.abs() < 1e9 { x.powi(y as i32) } else { x.abs().powf(y) }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tok {
    Num(f64),
    Ident(String),
    Op(&'static str),
}

/// `text` without the braces or the quotes around all of it: `{a*{b}}` is `a*{b}`, and `{a}*{b}` stays.
pub(crate) fn unwrapped(text: &str) -> &str {
    let t = text.trim();
    if let Some(inner) = t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')).filter(|s| !s.contains('\'')) {
        return inner;
    }
    let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else { return t };
    let mut depth = 0i32;
    for c in inner.chars() {
        depth += i32::from(c == '{') - i32::from(c == '}');
        if depth < 0 {
            return t; // (the first brace closes before the end)
        }
    }
    inner
}

/// The tokens of an expression. Braces and quotes inside it group as parentheses do: `v(1)*{k + 1}`.
pub(crate) fn tokenize(s: &str, notes: &Notes) -> Result<Vec<Tok>> {
    let b: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut quoted = false;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == '.') {
                i += 1;
            }
            if i < b.len() && matches!(b[i], 'e' | 'E' | 'd' | 'D') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == '+' || b[j] == '-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    while j < b.len() && b[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            while i < b.len() && (b[i].is_ascii_alphabetic() || is_micro(b[i])) {
                i += 1;
            }
            let text: String = b[start..i].iter().collect();
            out.push(Tok::Num(number(&text, notes).ok_or_else(|| anyhow!("bad number {text:?}"))?));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            // (`vdd!` is a name, and `k!=4` compares k)
            while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], '_' | '.' | '#') || b[i] == '!' && b.get(i + 1) != Some(&'=')) {
                i += 1;
            }
            out.push(Tok::Ident(b[start..i].iter().collect::<String>().to_ascii_lowercase()));
        } else {
            let two: String = b[i..(i + 2).min(b.len())].iter().collect();
            let op = match two.as_str() {
                "**" => Some("**"),
                "<=" => Some("<="),
                ">=" => Some(">="),
                "==" => Some("=="),
                "!=" | "<>" => Some("!="),
                "&&" => Some("&&"),
                "||" => Some("||"),
                _ => None,
            };
            if let Some(op) = op {
                out.push(Tok::Op(op));
                i += 2;
            } else {
                let op = match c {
                    '+' => "+",
                    '-' => "-",
                    '*' => "*",
                    '/' => "/",
                    '\\' => "\\",
                    '^' => "^",
                    '(' | '{' => "(",
                    ')' | '}' => ")",
                    '\'' => {
                        quoted = !quoted;
                        if quoted { "(" } else { ")" }
                    }
                    ',' => ",",
                    '<' => "<",
                    '>' => ">",
                    '?' => "?",
                    ':' => ":",
                    '!' => "!",
                    '%' => "%",
                    _ => bail!("unexpected character {c:?} in expression {s:?}"),
                };
                out.push(Tok::Op(op));
                i += 1;
            }
        }
    }
    Ok(out)
}

struct Parser<'a> {
    t: Vec<Tok>,
    i: usize,
    scope: &'a mut Scope,
    src: &'a str,
    /// the arguments of the user function being evaluated
    locals: HashMap<String, f64>,
    /// how deep in user functions
    depth: usize,
    /// the first operation that gave no number (the square root of a
    /// negative number, a division by zero): named if the whole expression
    /// has no value
    cause: Option<String>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.i)
    }
    fn eat(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, op: &str) -> Result<()> {
        if self.eat(op) { Ok(()) } else { bail!("expected {op:?} in expression {:?}", self.src) }
    }
    /// Keep `v`; if it is the first result that is not a number, remember what gave it.
    fn checked(&mut self, v: f64, what: impl FnOnce() -> String) -> f64 {
        if !v.is_finite() && self.cause.is_none() {
            self.cause = Some(what());
        }
        v
    }
    fn ternary(&mut self) -> Result<f64> {
        let c = self.or()?;
        if self.eat("?") {
            // (the branch that is not taken may have no value: `x > 0 ? sqrt(x) : 0`)
            let cause = self.cause.take();
            let a = self.ternary()?;
            let cause_a = self.cause.take();
            self.expect(":")?;
            let b = self.ternary()?;
            let cause_b = self.cause.take();
            self.cause = cause.or(if c != 0.0 { cause_a } else { cause_b });
            return Ok(if c != 0.0 { a } else { b });
        }
        Ok(c)
    }
    fn or(&mut self) -> Result<f64> {
        let mut v = self.and()?;
        while self.eat("||") {
            let r = self.and()?;
            v = ((v != 0.0) || (r != 0.0)) as u8 as f64;
        }
        Ok(v)
    }
    fn and(&mut self) -> Result<f64> {
        let mut v = self.cmp()?;
        while self.eat("&&") {
            let r = self.cmp()?;
            v = ((v != 0.0) && (r != 0.0)) as u8 as f64;
        }
        Ok(v)
    }
    fn cmp(&mut self) -> Result<f64> {
        let v = self.sum()?;
        for op in ["<=", ">=", "==", "!=", "<", ">"] {
            if self.eat(op) {
                let r = self.sum()?;
                let b = match op {
                    "<=" => v <= r,
                    ">=" => v >= r,
                    "==" => v == r,
                    "!=" => v != r,
                    "<" => v < r,
                    _ => v > r,
                };
                return Ok(b as u8 as f64);
            }
        }
        Ok(v)
    }
    fn sum(&mut self) -> Result<f64> {
        let mut v = self.term()?;
        loop {
            if self.eat("+") {
                v += self.term()?;
            } else if self.eat("-") {
                v -= self.term()?;
            } else {
                return Ok(v);
            }
        }
    }
    fn term(&mut self) -> Result<f64> {
        let mut v = self.unary()?;
        loop {
            if self.eat("*") {
                v *= self.unary()?;
            } else if self.eat("/") {
                let r = self.unary()?;
                v = self.checked(v / r, || format!("the division {v} / {r} gives {}", v / r));
            } else if self.eat("\\") {
                // the integer division of ngspice: the whole part of the quotient
                let r = self.unary()?;
                v = self.checked((v / r).trunc(), || format!("the division {v} \\ {r} gives {}", v / r));
            } else if self.eat("%") {
                let r = self.unary()?;
                v = self.checked(v % r, || format!("the remainder {v} % {r} gives {}", v % r));
            } else {
                return Ok(v);
            }
        }
    }
    fn unary(&mut self) -> Result<f64> {
        if self.eat("-") {
            return Ok(-self.unary()?);
        }
        if self.eat("+") {
            return self.unary();
        }
        if self.eat("!") {
            return Ok((self.unary()? == 0.0) as u8 as f64);
        }
        self.power()
    }
    /// Powers, from the left as in ngspice: `2**3**2` is `(2**3)**2`.
    fn power(&mut self) -> Result<f64> {
        let mut v = self.atom()?;
        while self.eat("**") || self.eat("^") {
            let e = self.exponent()?;
            v = self.checked(power(v, e), || format!("the power {v} ** {e} gives {}", power(v, e)));
        }
        Ok(v)
    }
    /// The exponent of a power, which may carry a sign: `2**-1`.
    fn exponent(&mut self) -> Result<f64> {
        if self.eat("-") {
            return Ok(-self.exponent()?);
        }
        if self.eat("+") {
            return self.exponent();
        }
        if self.eat("!") {
            return Ok((self.exponent()? == 0.0) as u8 as f64);
        }
        self.atom()
    }
    fn args(&mut self) -> Result<Vec<f64>> {
        let mut a = vec![];
        if self.eat(")") {
            return Ok(a);
        }
        loop {
            a.push(self.ternary()?);
            if self.eat(")") {
                return Ok(a);
            }
            self.expect(",")?;
        }
    }
    fn atom(&mut self) -> Result<f64> {
        match self.t.get(self.i).cloned() {
            Some(Tok::Num(v)) => {
                self.i += 1;
                Ok(v)
            }
            Some(Tok::Op("(")) => {
                self.i += 1;
                let v = self.ternary()?;
                self.expect(")")?;
                Ok(v)
            }
            Some(Tok::Ident(name)) => {
                self.i += 1;
                if matches!(self.peek(), Some(Tok::Op("("))) {
                    // def(name): whether a parameter of that name is defined (HSPICE)
                    if (name == "def" || name == "defined") && !self.scope.funcs.contains_key(&name) {
                        if let (Some(Tok::Ident(p)), Some(Tok::Op(")"))) = (self.t.get(self.i + 1), self.t.get(self.i + 2)) {
                            let known = self.locals.contains_key(p) || self.scope.get(p).is_some();
                            self.i += 3;
                            return Ok(known as u8 as f64);
                        }
                        bail!("{name}() takes the name of a parameter in expression {:?}", self.src);
                    }
                    self.i += 1;
                    let a = self.args()?;
                    return self.call(&name, &a);
                }
                if name == "temper" || name == "temp" && !self.scope.own_temp {
                    self.scope.used_temper.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                if let Some(v) = self.locals.get(&name).copied().or_else(|| self.scope.get(&name)) {
                    return Ok(self.checked(v, || format!("the parameter {name} is {v}")));
                }
                // the circuit temperature is `temper` in ngspice and HSPICE, `temp` in Xyce and LTspice
                if name == "temp" && !self.scope.own_temp && let Some(t) = self.scope.get("temper") {
                    return Ok(t);
                }
                Ok(match name.as_str() {
                    "pi" => std::f64::consts::PI,
                    "e" => std::f64::consts::E,
                    "boltz" => 1.380649e-23,
                    "echarge" => 1.602176634e-19,
                    "kelvin" => 273.15,
                    "true" => 1.0,
                    "false" => 0.0,
                    _ => return Err(anyhow::Error::new(UnknownName { name, expr: self.src.to_string() })),
                })
            }
            _ => bail!("unexpected end of expression {:?}", self.src),
        }
    }
    fn call(&mut self, name: &str, a: &[f64]) -> Result<f64> {
        // a function of the netlist stands before a built-in one of the same name, as in ngspice
        if let Some((params, body)) = self.scope.funcs.get(name).cloned() {
            if params.len() != a.len() {
                bail!("{name}() takes {} argument(s), got {} in expression {:?}", params.len(), a.len(), self.src);
            }
            if self.depth >= 100 {
                bail!("the function {name}() calls itself without end in expression {:?}", self.src);
            }
            let t = tokenize(&body, &self.scope.notes).with_context(|| format!("in the function {name}()"))?;
            let mut p = Parser { t, i: 0, scope: &mut *self.scope, src: &body, locals: params.into_iter().zip(a.iter().copied()).collect(), depth: self.depth + 1, cause: None };
            let v = p.ternary().with_context(|| format!("in the function {name}()"))?;
            if p.i != p.t.len() {
                bail!("trailing text in the function {name}(): {body:?}");
            }
            let cause = p.cause.take();
            if self.cause.is_none() && !v.is_finite() {
                self.cause = cause.or_else(|| Some(format!("{name}({}) gives {v}", list(a))));
            }
            return Ok(v);
        }
        let need = |n: usize| -> Result<()> {
            if a.len() == n { Ok(()) } else { bail!("{name}() takes {n} argument(s), got {} in {:?}", a.len(), self.src) }
        };
        let one = |f: fn(f64) -> f64| -> Result<f64> {
            need(1)?;
            Ok(f(a[0]))
        };
        let v = match name {
            "abs" => one(f64::abs)?,
            "sqrt" => one(f64::sqrt)?,
            "sqr" => one(|x| x * x)?,
            "exp" => one(f64::exp)?,
            "ln" | "log" => one(f64::ln)?,
            "log10" => one(f64::log10)?,
            "sin" => one(f64::sin)?,
            "cos" => one(f64::cos)?,
            "tan" => one(f64::tan)?,
            "asin" | "arcsin" => one(f64::asin)?,
            "acos" | "arccos" => one(f64::acos)?,
            "atan" | "arctan" => one(f64::atan)?,
            "sinh" => one(f64::sinh)?,
            "cosh" => one(f64::cosh)?,
            "tanh" => one(f64::tanh)?,
            "asinh" => one(f64::asinh)?,
            "acosh" => one(f64::acosh)?,
            "atanh" => one(f64::atanh)?,
            "floor" => one(f64::floor)?,
            "ceil" => one(f64::ceil)?,
            "int" => one(f64::trunc)?,
            // the nearest whole number, a half to the even one (as ngspice rounds)
            "nint" => one(f64::round_ties_even)?,
            "sgn" => one(sgn)?,
            // sign(x): the sign of x; sign(x, y): |x| with the sign of y (HSPICE)
            "sign" if a.len() == 2 => a[0].abs() * sgn(a[1]),
            "sign" => one(sgn)?,
            "u" | "stp" => one(|x| if x > 0.0 { 1.0 } else { 0.0 })?,
            "uramp" => one(|x| x.max(0.0))?,
            // decibels, with the sign of x (HSPICE)
            "db" => one(|x| sgn(x) * 20.0 * x.abs().log10())?,
            "pow" => {
                need(2)?;
                a[0].powf(a[1])
            }
            "pwr" => {
                need(2)?;
                a[0].abs().powf(a[1])
            }
            "pwrs" => {
                need(2)?;
                sgn(a[0]) * a[0].abs().powf(a[1])
            }
            "atan2" => {
                need(2)?;
                a[0].atan2(a[1])
            }
            "min" => a.iter().copied().fold(f64::INFINITY, f64::min),
            "max" => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            // limit(nominal, variation): one of the two ends, nominal - variation or nominal + variation,
            // in a Monte Carlo sample (ngspice)
            "limit" if a.len() == 2 => match self.scope.rng.as_mut() {
                None => a[0],
                Some(rng) => a[0] + if rng.uniform() < 0.5 { -a[1] } else { a[1] },
            },
            "limit" => {
                need(3)?;
                a[0].clamp(a[1].min(a[2]), a[1].max(a[2]))
            }
            "if" | "ternary_fcn" => {
                need(3)?;
                if a[0] != 0.0 { a[1] } else { a[2] }
            }
            // statistical functions: the nominal value outside a Monte Carlo sample
            "gauss" | "agauss" | "unif" | "aunif" => {
                if a.len() != 2 && a.len() != 3 {
                    bail!("{name}() takes (nominal, variation[, sigma])");
                }
                let (nom, var) = (a[0], a[1]);
                let sigma = if a.len() == 3 { a[2] } else { 1.0 };
                match self.scope.rng.as_mut() {
                    None => nom,
                    Some(rng) => match name {
                        "gauss" => nom * (1.0 + var / sigma * rng.normal()),
                        "agauss" => nom + var / sigma * rng.normal(),
                        "unif" => nom * (1.0 + var * (2.0 * rng.uniform() - 1.0)),
                        _ => nom + var * (2.0 * rng.uniform() - 1.0),
                    },
                }
            }
            _ => bail!("unknown function {name}() in expression {:?}", self.src),
        };
        Ok(self.checked(v, || format!("{name}({}) gives {v}", list(a))))
    }
}

fn sgn(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

fn list(a: &[f64]) -> String {
    a.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
}

/// What is said of an expression whose result is not a finite number.
fn no_value(expr: &str, v: f64, cause: Option<String>) -> anyhow::Error {
    match cause {
        Some(c) => anyhow!("the expression {expr:?} has no value: {c}"),
        None => anyhow!("the expression {expr:?} has no value: it gives {v}"),
    }
}

/// Evaluate an expression whose result may be no number: the value, and
/// when it is not finite what made it so.
fn eval_any(expr: &str, scope: &mut Scope) -> Result<(f64, Option<String>)> {
    let t = tokenize(expr, &scope.notes)?;
    let mut p = Parser { t, i: 0, scope, src: expr, locals: HashMap::new(), depth: 0, cause: None };
    let v = p.ternary()?;
    if p.i != p.t.len() {
        bail!("trailing text in expression {expr:?}");
    }
    Ok((v, p.cause.take()))
}

/// Evaluate an expression. A result that is not a number (the square root
/// of a negative number, a division by zero) is an error that names the
/// operation that gave it.
pub fn eval(expr: &str, scope: &mut Scope) -> Result<f64> {
    let (v, cause) = eval_any(expr, scope)?;
    if v.is_finite() { Ok(v) } else { Err(no_value(expr, v, cause)) }
}

/// The value of a netlist token that may be no number (a parameter that
/// nothing uses may be the square root of a negative number).
pub(crate) fn value_any(token: &str, scope: &mut Scope) -> Result<(f64, Option<String>)> {
    let t = token.trim();
    let inner = unwrapped(t);
    if inner.len() < t.len() {
        return eval_any(inner, scope);
    }
    if let Some(v) = number(t, &scope.notes) {
        return Ok((v, None));
    }
    eval_any(t, scope)
}

/// The value of a netlist token: a number, a parameter name, or an
/// expression in braces or quotes.
pub fn value(token: &str, scope: &mut Scope) -> Result<f64> {
    let (v, cause) = value_any(token, scope)?;
    if v.is_finite() { Ok(v) } else { Err(no_value(token.trim(), v, cause)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_with_suffixes() {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
        assert!(close(parse_number("10k").unwrap(), 1e4));
        assert!(close(parse_number("2.2uF").unwrap(), 2.2e-6));
        assert!(close(parse_number("1meg").unwrap(), 1e6));
        assert!(close(parse_number("1MEG").unwrap(), 1e6));
        assert!(close(parse_number("3m").unwrap(), 3e-3));
        assert!(close(parse_number("5mil").unwrap(), 127e-6));
        assert!(close(parse_number("1e-9").unwrap(), 1e-9));
        assert!(close(parse_number("-4.7n").unwrap(), -4.7e-9));
        assert!(close(parse_number("100f").unwrap(), 1e-13));
        assert!(close(parse_number("5v").unwrap(), 5.0));
        assert!(close(parse_number(".5").unwrap(), 0.5));
        assert_eq!(parse_number("vdd"), None);
        assert_eq!(parse_number("1k2"), None);
    }

    #[test]
    fn expressions() {
        let mut s = Scope::default();
        s.params.insert("w".into(), 2e-6);
        s.params.insert("n".into(), 3.0);
        let mut ev = |e: &str| eval(e, &mut s).unwrap();
        assert_eq!(ev("1+2*3"), 7.0);
        assert_eq!(ev("(1+2)*3"), 9.0);
        assert_eq!(ev("2**3**2"), 64.0);
        assert_eq!(ev("-2^2"), -4.0);
        assert!((ev("w*n/1u") - 6.0).abs() < 1e-12);
        assert_eq!(ev("max(1, 5, 3) + min(4, 2)"), 7.0);
        assert_eq!(ev("n > 2 ? 10 : 20"), 10.0);
        assert_eq!(ev("if(n < 2, 10, 20)"), 20.0);
        assert!((ev("sqrt(16) + abs(-1.5) + exp(0)") - 6.5).abs() < 1e-12);
        assert_eq!(ev("gauss(100, 0.1, 3)"), 100.0);
        assert!(eval("nope + 1", &mut s).is_err());
        assert_eq!(value("{2*n}", &mut s).unwrap(), 6.0);
        assert_eq!(value("'n+1'", &mut s).unwrap(), 4.0);
        assert_eq!(value("4.7k", &mut s).unwrap(), 4700.0);
        assert_eq!(value("n", &mut s).unwrap(), 3.0);
    }

    #[test]
    fn numbers_of_other_dialects() {
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
        // HSPICE user guide, "Numbers": the exponent may be written with D or E
        assert_eq!(parse_number("1d3").unwrap(), 1000.0);
        assert_eq!(parse_number("2.5D-1").unwrap(), 0.25);
        // a `d` that no digits follow is a unit letter
        assert_eq!(parse_number("5d").unwrap(), 5.0);
        // the micro sign, as LTspice writes it (ngspice 45.2 reads 1.5e-6)
        assert!(close(parse_number("1.5\u{b5}").unwrap(), 1.5e-6));
        assert!(close(parse_number("1.5\u{3bc}F").unwrap(), 1.5e-6));
        // HSPICE user guide, table of scale factors: X is 1e6, and "20amps" is 20 amperes; `a` alone is atto
        assert!(close(parse_number("1.5x").unwrap(), 1.5e6));
        assert!(close(parse_number("20amps").unwrap(), 20.0));
        assert!(close(parse_number("3a").unwrap(), 3e-18));
        // the reader is told about the two that ngspice reads otherwise, once each
        let mut s = Scope::default();
        assert!(close(value("1.5x", &mut s).unwrap(), 1.5e6));
        assert!(close(eval("2x + 20amps", &mut s).unwrap(), 2e6 + 20.0));
        let notes = s.notes.take();
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert!(notes[0].1.starts_with("1.5x is read as 1500000") && notes[1].1.starts_with("20amps is read as 20"), "{notes:?}");
        assert!(value("1.5meg", &mut s).is_ok() && s.notes.take().is_empty());
        // ngspice 45.2 and the HSPICE table: A is 1e-18. Xyce reads `5A` as 5 (the gold files of IPULSE/ipulse.cir
        // and GLOBALNODE/global3.cir of its regression suite). With more unit letters (`5aF`) there is no remark
        assert!(close(value("5a", &mut s).unwrap(), 5e-18) && close(value("5aF", &mut s).unwrap(), 5e-18));
        let notes = s.notes.take();
        assert!(notes.len() == 1 && notes[0].1.starts_with("5a is read as 5e-18: the letter a is atto"), "{notes:?}");
    }

    #[test]
    fn operators_as_ngspice_evaluates_them() {
        // ngspice 45.2, `ngspice -b` on a netlist with `v1 n 0 {expression}` and `print v(n)`; its manual,
        // 2.11.5: operators of equal precedence are evaluated from the left, `\` is the integer division
        let mut s = Scope::default();
        s.params.insert("mtwo".into(), -2.0);
        let mut ev = |e: &str| eval(e, &mut s).unwrap();
        assert_eq!(ev("2**3**2"), 64.0);
        assert_eq!(ev("2^3^2"), 64.0);
        assert_eq!(ev("-2**2"), -4.0);
        assert_eq!(ev("-mtwo**2"), -4.0);
        assert_eq!(ev("2**-1"), 0.5);
        assert_eq!(ev("2^-1"), 0.5);
        assert_eq!(ev("7\\2"), 3.0);
        assert_eq!(ev("7.9\\1.9"), 4.0);
        assert_eq!(ev("-7\\2"), -3.0);
        assert_eq!(ev("7%3"), 1.0);
        assert_eq!(ev("7.5%2"), 1.5);
        assert_eq!(ev("1 <> 2"), 1.0);
        assert_eq!(ev("!0 + !3"), 1.0);
        assert_eq!(ev("1 ? 2 : 3 ? 4 : 5"), 2.0);
        assert_eq!(ev("0**0"), 1.0);
        // a negative number to a power that is not whole: |x| ** y
        assert!((ev("mtwo^0.5") - 2f64.sqrt()).abs() < 1e-15);
        // to a whole power, the power of mathematics (ngspice gives 8, HSPICE -8)
        assert_eq!(ev("mtwo**3"), -8.0);
        assert_eq!(ev("mtwo**2"), 4.0);
    }

    #[test]
    fn functions_of_ngspice_and_hspice() {
        // ngspice 45.2, as above
        let mut s = Scope::default();
        s.params.insert("pv".into(), 1e3);
        let mut ev = |e: &str| eval(e, &mut s).unwrap();
        assert_eq!(ev("nint(2.5)"), 2.0);
        assert_eq!(ev("nint(3.5)"), 4.0);
        assert_eq!(ev("nint(-2.7)"), -3.0);
        assert_eq!(ev("sqr(-3)"), 9.0);
        // braces and quotes inside an expression group as parentheses do
        assert_eq!(ev("2*{1+2}"), 6.0);
        assert_eq!(ev("{1+2}*{3}"), 9.0);
        assert_eq!(ev("2*'1+2' - '4'"), 2.0);
        assert_eq!(ev("pi!=3"), 1.0);
        assert_eq!(ev("int(-2.7)"), -2.0);
        assert_eq!(ev("pwr(-8, 3)"), 512.0);
        assert!((ev("pwr(-8, 1/3)") - 2.0).abs() < 1e-15);
        assert_eq!(ev("pow(-8, 3)"), -512.0);
        assert_eq!(ev("ternary_fcn(0, 5, 6)"), 6.0);
        assert_eq!(ev("sgn(-3) + sgn(0)"), -1.0);
        assert_eq!(ev("floor(-2.5) + ceil(-2.5)*10"), -23.0);
        assert!((ev("abs(-3) + asinh(1)") - 3.881374).abs() < 1e-6);
        assert!((ev("log(100)") - 4.60517).abs() < 1e-5);
        assert_eq!(ev("limit(5, 2)"), 5.0);
        // HSPICE user guide, table of built-in functions: sign(x, y) is |x| with the sign of y, db(x) is
        // 20 log10 |x| with the sign of x, def(name) says whether the parameter is defined
        assert_eq!(ev("sign(3, -1)"), -3.0);
        assert_eq!(ev("sign(-3, 2)"), 3.0);
        assert!((ev("db(-10)") + 20.0).abs() < 1e-12);
        assert!((ev("db(10)") - 20.0).abs() < 1e-12);
        assert_eq!(ev("def(pv) + 10*def(nosuch)"), 1.0);
    }

    #[test]
    fn functions_of_the_netlist() {
        let mut s = Scope::default();
        let f = Arc::make_mut(&mut s.funcs);
        f.insert("twice".into(), (vec!["x".into()], "2*x".into()));
        f.insert("par".into(), (vec!["x".into(), "y".into()], "x*y/(x+y)".into()));
        f.insert("quad".into(), (vec!["x".into()], "twice(twice(x))".into()));
        f.insert("abs".into(), (vec!["x".into()], "x+100".into()));
        f.insert("loop".into(), (vec!["x".into()], "loop(x)".into()));
        s.params.insert("x".into(), 7.0);
        assert_eq!(eval("twice(210)", &mut s).unwrap(), 420.0);
        assert_eq!(eval("par(1k, 3k)", &mut s).unwrap(), 750.0);
        assert_eq!(eval("quad(x) + x", &mut s).unwrap(), 35.0);
        // a function of the netlist stands before the built-in one of its name (ngspice 45.2: 97)
        assert_eq!(eval("abs(-3)", &mut s).unwrap(), 97.0);
        assert!(eval("twice(1, 2)", &mut s).unwrap_err().to_string().contains("twice() takes 1 argument"));
        assert!(format!("{:#}", eval("loop(1)", &mut s).unwrap_err()).contains("calls itself"));
    }

    #[test]
    fn an_expression_without_a_value_is_an_error() {
        let mut s = Scope::default();
        s.params.insert("m4".into(), -4.0);
        s.params.insert("bad".into(), f64::NAN);
        let mut err = |e: &str| eval(e, &mut s).unwrap_err().to_string();
        assert_eq!(err("100+sqrt(m4)"), "the expression \"100+sqrt(m4)\" has no value: sqrt(-4) gives NaN");
        assert_eq!(err("log(-10)"), "the expression \"log(-10)\" has no value: log(-10) gives NaN");
        assert_eq!(err("1/0"), "the expression \"1/0\" has no value: the division 1 / 0 gives inf");
        assert_eq!(err("pow(m4, 0.5)"), "the expression \"pow(m4, 0.5)\" has no value: pow(-4, 0.5) gives NaN");
        assert_eq!(err("2*bad"), "the expression \"2*bad\" has no value: the parameter bad is NaN");
        assert!(value("1e999", &mut s).is_err());
        // the branch that is not taken may have no value (ngspice 45.2: `2 > 1 ? sqrt(4) : sqrt(-4)` is 2)
        assert_eq!(eval("m4 > 0 ? sqrt(m4) : 0", &mut s).unwrap(), 0.0);
        assert_eq!(eval("2 > 1 ? sqrt(4) : sqrt(-4)", &mut s).unwrap(), 2.0);
        assert_eq!(eval("if(m4 > 0, 1/0, 3)", &mut s).unwrap(), 3.0);
    }

    #[test]
    fn statistics_draw_from_the_generator() {
        let mut s = Scope { rng: Some(Rng::new(7)), ..Default::default() };
        let v: Vec<f64> = (0..4000).map(|_| eval("agauss(10, 3, 3)", &mut s).unwrap()).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        assert!((mean - 10.0).abs() < 0.06 && (sd - 1.0).abs() < 0.05, "{mean} {sd}");
        let u: Vec<f64> = (0..2000).map(|_| eval("unif(1, 0.2)", &mut s).unwrap()).collect();
        assert!(u.iter().all(|x| *x >= 0.8 && *x <= 1.2));
        // the same seed gives the same sample
        let mut a = Scope { rng: Some(Rng::new(1)), ..Default::default() };
        let mut b = Scope { rng: Some(Rng::new(1)), ..Default::default() };
        assert_eq!(eval("gauss(1, 0.1)", &mut a).unwrap(), eval("gauss(1, 0.1)", &mut b).unwrap());
    }
}
