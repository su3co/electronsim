//! Numbers and expressions of a netlist: SPICE magnitude suffixes
//! (`2.2u`, `1meg`, `10mil`), parameters, arithmetic, the usual functions,
//! and the statistical functions of Monte Carlo runs (`gauss`, `agauss`,
//! `unif`, `aunif`).

use anyhow::{Result, anyhow, bail};
use std::collections::HashMap;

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

/// Parameter values and, in a Monte Carlo sample, the random generator.
#[derive(Clone, Debug, Default)]
pub struct Scope {
    pub params: HashMap<String, f64>,
    pub rng: Option<Rng>,
}

impl Scope {
    pub fn get(&self, name: &str) -> Option<f64> {
        self.params.get(name).copied()
    }
}

/// A SPICE number: a float followed by an optional magnitude suffix and
/// unit letters (`10k`, `2.2uF`, `1meg`, `5mil`, `3e-9`).
pub fn parse_number(s: &str) -> Option<f64> {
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
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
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
    let base: f64 = s[..i].parse().ok()?;
    let rest = s[i..].to_ascii_lowercase();
    if !rest.chars().all(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let scale = if rest.starts_with("meg") {
        1e6
    } else if rest.starts_with("mil") {
        25.4e-6
    } else {
        match rest.chars().next() {
            None => 1.0,
            Some('t') => 1e12,
            Some('g') => 1e9,
            Some('k') => 1e3,
            Some('m') => 1e-3,
            Some('u') => 1e-6,
            Some('n') => 1e-9,
            Some('p') => 1e-12,
            Some('f') => 1e-15,
            Some('a') => 1e-18,
            // unit letters without a magnitude (v, s, h, ohm, ...)
            Some(_) => 1.0,
        }
    };
    Some(base * scale)
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Tok {
    Num(f64),
    Ident(String),
    Op(&'static str),
}

pub(crate) fn tokenize(s: &str) -> Result<Vec<Tok>> {
    let b: Vec<char> = s.chars().collect();
    let mut out = vec![];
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
            if i < b.len() && (b[i] == 'e' || b[i] == 'E') {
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
            while i < b.len() && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            let text: String = b[start..i].iter().collect();
            out.push(Tok::Num(parse_number(&text).ok_or_else(|| anyhow!("bad number {text:?}"))?));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == '_' || b[i] == '.' || b[i] == '#' || b[i] == '!') {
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
                "!=" => Some("!="),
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
                    '^' => "^",
                    '(' => "(",
                    ')' => ")",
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
    fn ternary(&mut self) -> Result<f64> {
        let c = self.or()?;
        if self.eat("?") {
            let a = self.ternary()?;
            self.expect(":")?;
            let b = self.ternary()?;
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
                v /= self.unary()?;
            } else if self.eat("%") {
                v %= self.unary()?;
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
    fn power(&mut self) -> Result<f64> {
        let base = self.atom()?;
        if self.eat("**") || self.eat("^") {
            let e = self.unary()?;
            return Ok(base.powf(e));
        }
        Ok(base)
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
                if self.eat("(") {
                    let a = self.args()?;
                    return self.call(&name, &a);
                }
                if let Some(v) = self.scope.get(&name) {
                    return Ok(v);
                }
                Ok(match name.as_str() {
                    "pi" => std::f64::consts::PI,
                    "e" => std::f64::consts::E,
                    "boltz" => 1.380649e-23,
                    "echarge" => 1.602176634e-19,
                    "kelvin" => 273.15,
                    "true" => 1.0,
                    "false" => 0.0,
                    _ => bail!("unknown parameter {name:?} in expression {:?}", self.src),
                })
            }
            _ => bail!("unexpected end of expression {:?}", self.src),
        }
    }
    fn call(&mut self, name: &str, a: &[f64]) -> Result<f64> {
        let need = |n: usize| -> Result<()> {
            if a.len() == n { Ok(()) } else { bail!("{name}() takes {n} argument(s), got {} in {:?}", a.len(), self.src) }
        };
        let one = |f: fn(f64) -> f64| -> Result<f64> {
            need(1)?;
            Ok(f(a[0]))
        };
        Ok(match name {
            "abs" => one(f64::abs)?,
            "sqrt" => one(f64::sqrt)?,
            "exp" => one(f64::exp)?,
            "ln" | "log" => one(f64::ln)?,
            "log10" => one(f64::log10)?,
            "sin" => one(f64::sin)?,
            "cos" => one(f64::cos)?,
            "tan" => one(f64::tan)?,
            "asin" => one(f64::asin)?,
            "acos" => one(f64::acos)?,
            "atan" => one(f64::atan)?,
            "sinh" => one(f64::sinh)?,
            "cosh" => one(f64::cosh)?,
            "tanh" => one(f64::tanh)?,
            "floor" => one(f64::floor)?,
            "ceil" => one(f64::ceil)?,
            "int" => one(f64::trunc)?,
            "sgn" => one(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 })?,
            "u" => one(|x| if x > 0.0 { 1.0 } else { 0.0 })?,
            "db" => one(|x| 20.0 * x.abs().log10())?,
            "pow" | "pwr" => {
                need(2)?;
                a[0].powf(a[1])
            }
            "atan2" => {
                need(2)?;
                a[0].atan2(a[1])
            }
            "min" => a.iter().copied().fold(f64::INFINITY, f64::min),
            "max" => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            "limit" => {
                need(3)?;
                a[0].clamp(a[1].min(a[2]), a[1].max(a[2]))
            }
            "if" => {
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
        })
    }
}

/// Evaluate an expression.
pub fn eval(expr: &str, scope: &mut Scope) -> Result<f64> {
    let t = tokenize(expr)?;
    let mut p = Parser { t, i: 0, scope, src: expr };
    let v = p.ternary()?;
    if p.i != p.t.len() {
        bail!("trailing text in expression {expr:?}");
    }
    Ok(v)
}

/// The value of a netlist token: a number, a parameter name, or an
/// expression in braces or quotes.
pub fn value(token: &str, scope: &mut Scope) -> Result<f64> {
    let t = token.trim();
    if let Some(inner) = t.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
        return eval(inner, scope);
    }
    if let Some(inner) = t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return eval(inner, scope);
    }
    if let Some(v) = parse_number(t) {
        return Ok(v);
    }
    eval(t, scope)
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
        assert_eq!(ev("2**3**2"), 512.0);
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
    fn statistics_draw_from_the_generator() {
        let mut s = Scope { params: HashMap::new(), rng: Some(Rng::new(7)) };
        let v: Vec<f64> = (0..4000).map(|_| eval("agauss(10, 3, 3)", &mut s).unwrap()).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        assert!((mean - 10.0).abs() < 0.06 && (sd - 1.0).abs() < 0.05, "{mean} {sd}");
        let u: Vec<f64> = (0..2000).map(|_| eval("unif(1, 0.2)", &mut s).unwrap()).collect();
        assert!(u.iter().all(|x| *x >= 0.8 && *x <= 1.2));
        // the same seed gives the same sample
        let mut a = Scope { params: HashMap::new(), rng: Some(Rng::new(1)) };
        let mut b = Scope { params: HashMap::new(), rng: Some(Rng::new(1)) };
        assert_eq!(eval("gauss(1, 0.1)", &mut a).unwrap(), eval("gauss(1, 0.1)", &mut b).unwrap());
    }
}
