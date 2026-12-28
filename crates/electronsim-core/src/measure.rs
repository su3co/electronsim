//! The statements of a netlist that are evaluated on the results of its
//! analyses: `.measure` (`.meas`) and `.four`.
//!
//! The forms and their meaning are those of the ngspice manual ("Measurements
//! after AC, DC and Transient Analysis", ".FOUR: Fourier Analysis of
//! Transient Analysis Output"), with the ones the manual lists and ngspice
//! 45 does not have (`DERIV`), and the shorter writing of LTspice (`TRIG
//! v(a)=0.5 RISE=1`, an expression without `par()`, no name of an analysis).
//!
//! A signal is taken as the straight lines between the points of the
//! analysis. A window (`FROM`, `TO`, `TD`) is cut at its ends exactly, by
//! interpolation. A measurement that finds nothing to measure has no value:
//! it is reported as failed, with the reason, and never as a number.

use crate::behav::{self, BVar, VarText};
use crate::expr::{Scope, UnknownName, value};
use crate::run::Table;
use serde_json::{Value, json};
use std::ops::Range;

/// The measurements and Fourier analyses of a netlist, in its order.
#[derive(Clone, Debug, Default)]
pub struct Statements {
    measures: Vec<Measure>,
    fours: Vec<Four>,
    /// The parameters and functions of the netlist.
    scope: Scope,
}

#[derive(Clone, Debug)]
struct Measure {
    name: String,
    /// The analysis it is for; without one (LTspice) every analysis that is swept.
    analysis: Option<String>,
    /// Where the statement stands, for messages.
    place: String,
    /// What to measure, or `None` for a statement that could not be read (said when it was).
    form: Option<Form>,
}

#[derive(Clone, Debug)]
struct Four {
    place: String,
    fundamental: Text,
    /// The name of each output and the output.
    outputs: Vec<(String, Signal)>,
}

#[derive(Clone, Debug)]
enum Form {
    Param(Text),
    Delay(Point, Point),
    When(Event),
    Find(Signal, Point),
    Derivative(Signal, Point),
    Over(Over, Signal, Window),
}

/// What is taken over a window.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Over {
    Avg,
    Rms,
    Integral,
    Min,
    Max,
    MinAt,
    MaxAt,
    PeakToPeak,
}

/// A place on the axis of the sweep: given, or where a signal crosses.
#[derive(Clone, Debug)]
enum Point {
    At(Text),
    Event(Box<Event>),
}

#[derive(Clone, Debug)]
struct Event {
    signal: Signal,
    /// The value or signal it is to cross.
    target: Signal,
    edge: Edge,
    /// Which one; `None`: the last.
    count: Option<Text>,
    window: Window,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Edge {
    Rise,
    Fall,
    Cross,
}

#[derive(Clone, Debug, Default)]
struct Window {
    from: Option<Text>,
    to: Option<Text>,
    td: Option<Text>,
}

/// A number, a parameter or an expression of parameters and measurements.
#[derive(Clone, Debug)]
struct Text(String);

/// A signal of the analysis or an expression of signals.
#[derive(Clone, Debug)]
struct Signal {
    /// As written.
    text: String,
    /// With every `v(...)`, `i(...)`, `s(...)` replaced by `i(__mK)`.
    code: String,
    probes: Vec<Probe>,
}

#[derive(Clone, Debug)]
struct Probe {
    text: String,
    of: Of,
    part: Part,
}

#[derive(Clone, Debug)]
enum Of {
    V(String, Option<String>),
    /// A signal by the name it has in the result.
    Name(String),
}

/// The part of a complex signal that is meant.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// None was named.
    Plain,
    Real,
    Imag,
    Magnitude,
    /// Radians, as in ngspice.
    Phase,
    Db,
}

const ANALYSES: [&str; 5] = ["tran", "ac", "dc", "sp", "noise"];
const KEYS: [&str; 8] = ["val", "rise", "fall", "cross", "from", "to", "td", "at"];
/// Keys that belong to the optimiser and the printer of HSPICE.
const UNUSED: [&str; 4] = ["goal", "minval", "weight", "print"];
/// Points of the grid of `.four` over one period, and the number of harmonics with the mean (ngspice's defaults).
const FOUR_GRID: usize = 200;
const FOUR_HARMONICS: usize = 10;

impl Statements {
    pub fn is_empty(&self) -> bool {
        self.measures.is_empty() && self.fours.is_empty()
    }

    /// Take in one `.measure` or `.four` line of the netlist, which stands at
    /// `place`; `scope` has its parameters. What cannot be read is a
    /// warning: the measurement then has no value.
    pub fn read(&mut self, line: &str, place: String, scope: &Scope) -> Option<String> {
        if self.is_empty() {
            self.scope = scope.inner();
        }
        let words = words(line);
        if words[0] == ".four" {
            return match four(&words[1..]) {
                Ok((fundamental, outputs)) => {
                    self.fours.push(Four { place, fundamental, outputs });
                    None
                }
                Err(e) => Some(format!("{place}: {e}, and is skipped: {line}")),
            };
        }
        let (analysis, rest) = match words.get(1) {
            Some(a) if ANALYSES.contains(&a.as_str()) => (Some(a.clone()), &words[2..]),
            _ => (None, words.get(1..).unwrap_or(&[])),
        };
        let (name, rest) = match rest.split_first() {
            Some((n, rest)) if !rest.is_empty() => (n.trim_matches(['\'', '"']).to_string(), rest),
            _ => return Some(format!("{place}: a measurement takes an analysis ({}), a name and what to measure, and this line is skipped: {line}", ANALYSES.join(", "))),
        };
        let mut unused = vec![];
        let form = form(rest, &mut unused);
        let twice = self.measures.iter().any(|m| m.name == name && m.analysis == analysis);
        let said = match &form {
            Err(e) => Some(format!("{place}: the measurement {name} has no value: {e}: {line}")),
            Ok(_) if twice => Some(format!("{place}: a second measurement has the name {name}; the later one is kept under it")),
            Ok(_) if !unused.is_empty() => Some(format!("{place}: {} of the measurement {name} is not used", unused.join(", "))),
            Ok(_) => None,
        };
        self.measures.push(Measure { name, analysis, place, form: form.ok() });
        said
    }

    /// Whether a measurement is for the analysis `kind`.
    fn for_kind(m: &Measure, kind: &str) -> bool {
        match &m.analysis {
            Some(a) => a == kind,
            None => ANALYSES.contains(&kind),
        }
    }

    /// Warnings about measurements of analyses that are not among `kinds`.
    pub fn without_analysis(&self, kinds: &[&str]) -> Vec<String> {
        let of = |a: &str| if matches!(a, "ac") { "an" } else { "a" };
        let mut out: Vec<String> = self.measures.iter().filter_map(|m| m.analysis.as_deref().filter(|a| !kinds.contains(a)).map(|a| format!("{}: the measurement {} is for {} {a} analysis, and the netlist has none", m.place, m.name, of(a)))).collect();
        if !kinds.contains(&"tran") {
            out.extend(self.fours.iter().map(|f| format!("{}: .four is for a tran analysis, and the netlist has none", f.place)));
        }
        out
    }

    /// The signals of the analysis `kind` that the statements for it name, as
    /// the results name them. (Among them may be names that turn out to be
    /// parameters or measurements.)
    pub(crate) fn signals(&self, kind: &str) -> Vec<String> {
        let mut used: Vec<&Signal> = self.measures.iter().filter(|m| Self::for_kind(m, kind)).filter_map(|m| m.form.as_ref()).flat_map(Form::signals).collect();
        if kind == "tran" {
            used.extend(self.fours.iter().flat_map(|f| f.outputs.iter().map(|(_, signal)| signal)));
        }
        let mut out = vec![];
        for signal in used {
            for probe in &signal.probes {
                match &probe.of {
                    Of::V(a, b) => out.extend([Some(a), b.as_ref()].into_iter().flatten().map(|n| format!("v({n})"))),
                    Of::Name(name) => out.push(name.clone()),
                }
            }
            for name in names(&signal.code) {
                out.push(name.strip_suffix("#branch").map_or_else(|| format!("v({name})"), |d| format!("i({d})")));
            }
        }
        out
    }

    /// Evaluate the statements on the results they belong to: `measures` and
    /// `four` are added to the `meta` of each table. A measurement may use
    /// the ones of the same analysis and of the analyses before it by name.
    pub fn apply(&self, tables: &mut [Table], warnings: &mut Vec<String>) {
        if self.is_empty() {
            return;
        }
        let mut scope = self.scope.inner();
        for t in tables {
            let mut plain = vec![];
            let mut found = vec![];
            let mut fours = vec![];
            {
                let view = View::new(t);
                let mine: Vec<&Measure> = self.measures.iter().filter(|m| Self::for_kind(m, &t.kind)).collect();
                let mut results: Vec<Option<Result<f64, String>>> = vec![None; mine.len()];
                // those that name another one wait for it
                loop {
                    let mut changed = false;
                    for i in 0..mine.len() {
                        if results[i].is_some() {
                            continue;
                        }
                        let Some(form) = &mine[i].form else {
                            results[i] = Some(Err(String::new()));
                            changed = true;
                            continue;
                        };
                        let named = form.names();
                        let other = |k: usize| k != i && mine[k].name != mine[i].name && named.contains(&mine[k].name);
                        if (0..mine.len()).any(|k| results[k].is_none() && other(k)) {
                            continue;
                        }
                        let r = match (0..mine.len()).find(|k| other(*k) && matches!(results[*k], Some(Err(_)))) {
                            Some(k) => Err(format!("it uses the measurement {}, which has no value", mine[k].name)),
                            None => form.evaluate(&view, &mut scope, &mut plain).and_then(|v| if v.is_finite() { Ok(v) } else { Err(format!("the result is {v}")) }),
                        };
                        if let Ok(v) = &r {
                            scope.params.insert(mine[i].name.clone(), *v);
                        }
                        results[i] = Some(r);
                        changed = true;
                    }
                    if !changed {
                        break;
                    }
                }
                for (m, r) in mine.iter().zip(results) {
                    let r = r.unwrap_or_else(|| Err("the measurements it uses need each other".into()));
                    if let Err(e) = r.as_ref()
                        && !e.is_empty()
                    {
                        warnings.push(format!("{}: the measurement {} failed: {e}", m.place, m.name));
                    }
                    // (a second measurement of the same name stands in place of the first)
                    found.retain(|f: &Value| f["name"] != m.name.as_str());
                    found.push(json!({"name": m.name, "value": r.ok()}));
                }
                if t.kind == "tran" {
                    for f in &self.fours {
                        for (name, signal) in &f.outputs {
                            let r = f.fundamental.number(&mut scope).and_then(|f0| fourier(&view, signal, f0, &mut scope));
                            fours.push(match r {
                                Ok(mut v) => {
                                    v["name"] = json!(name);
                                    v
                                }
                                Err(e) => {
                                    warnings.push(format!("{}: .four of {name} failed: {e}", f.place));
                                    json!({"name": name, "frequency": [], "magnitude": [], "phase": [], "normalized_magnitude": [], "normalized_phase": [], "thd": null})
                                }
                            });
                        }
                    }
                }
            }
            if !plain.is_empty() {
                let w = format!("measured in the {} analysis as their real parts, as in ngspice: {} (vm() is the magnitude, vdb() the magnitude in decibels, vp() the phase in radians)", t.kind, plain.join(", "));
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
            if let Value::Object(meta) = &mut t.meta {
                if !found.is_empty() {
                    meta.insert("measures".into(), found.into());
                }
                if !fours.is_empty() {
                    meta.insert("four".into(), fours.into());
                }
            }
        }
    }
}

/// The words of a statement: split at blanks, with `=` a word of its own;
/// what stands in quotes, braces or parentheses is not split.
fn words(line: &str) -> Vec<String> {
    let c: Vec<char> = line.chars().collect();
    let (mut out, mut cur) = (vec![], String::new());
    let mut open: Vec<char> = vec![];
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if let Some(close) = open.last().copied() {
            cur.push(ch);
            if ch == close {
                open.pop();
            } else if !matches!(close, '\'' | '"') {
                open_with(ch, &mut open);
            }
        } else if ch.is_whitespace() || (ch == '=' && !comparison(&c, i)) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if ch == '=' {
                out.push("=".into());
            }
        } else {
            cur.push(ch);
            open_with(ch, &mut open);
        }
        i += 1;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn open_with(c: char, open: &mut Vec<char>) {
    match c {
        '(' => open.push(')'),
        '{' => open.push('}'),
        '\'' | '"' => open.push(c),
        _ => {}
    }
}

/// Whether the `=` at `i` belongs to `==`, `<=`, `>=` or `!=`.
fn comparison(c: &[char], i: usize) -> bool {
    c.get(i + 1) == Some(&'=') || (i > 0 && matches!(c[i - 1], '=' | '<' | '>' | '!'))
}

/// The words of a statement, read from the left.
struct Reader<'a> {
    w: &'a [String],
    i: usize,
    unused: &'a mut Vec<String>,
}

impl Reader<'_> {
    fn word(&self) -> &str {
        self.w.get(self.i).map_or("", |w| w.as_str())
    }
    fn next_is(&self, k: usize, word: &str) -> bool {
        self.w.get(self.i + k).is_some_and(|w| w == word)
    }
    fn is_clause(word: &str) -> bool {
        matches!(word, "trig" | "targ" | "when")
    }
    /// The key whose value follows, `rise = 1`, or nothing.
    fn key(&self) -> Option<&str> {
        (self.next_is(1, "=") && (KEYS.contains(&self.word()) || UNUSED.contains(&self.word()))).then(|| self.word())
    }
    fn expression(&mut self) -> Result<String, String> {
        let from = self.i;
        while self.i < self.w.len() && !Self::is_clause(self.word()) && self.word() != "=" && self.key().is_none() {
            self.i += 1;
        }
        if self.i == from {
            return Err(match self.word() {
                "" => "the line ends where a signal is expected".into(),
                w => format!("a signal is expected before {w:?}"),
            });
        }
        Ok(self.w[from..self.i].join(" "))
    }
    fn signal(&mut self) -> Result<Signal, String> {
        Signal::read(&self.expression()?)
    }
    /// `val=`, `rise=`, `from=` ... up to the next clause.
    fn keys(&mut self) -> Result<Vec<(String, String)>, String> {
        let mut out = vec![];
        while self.i < self.w.len() && !Self::is_clause(self.word()) {
            // `LAST` alone, as ngspice takes it, is `CROSS=LAST`
            if self.word() == "last" {
                out.push(("cross".into(), "last".into()));
                self.i += 1;
                continue;
            }
            let Some(key) = self.key().map(String::from) else {
                return Err(format!("{:?} is not known here", self.word()));
            };
            let Some(v) = self.w.get(self.i + 2) else {
                return Err(format!("{key} has no value"));
            };
            if UNUSED.contains(&key.as_str()) {
                self.unused.push(format!("{key}={v}"));
            } else {
                out.push((key, v.clone()));
            }
            self.i += 3;
        }
        Ok(out)
    }
    /// A crossing: `signal=target` or `signal val=target`, and its keys.
    fn event(&mut self) -> Result<Event, String> {
        let signal = self.signal()?;
        let mut target = None;
        if self.word() == "=" {
            self.i += 1;
            target = Some(self.signal()?);
        }
        let (mut edge, mut count, mut window) = (Edge::Cross, Some(Text("1".into())), Window::default());
        for (k, v) in self.keys()? {
            match k.as_str() {
                "val" => target = Some(Signal::read(&v)?),
                "rise" | "fall" | "cross" => {
                    edge = match k.as_str() {
                        "rise" => Edge::Rise,
                        "fall" => Edge::Fall,
                        _ => Edge::Cross,
                    };
                    count = (v != "last").then_some(Text(v));
                }
                k => window.set(k, v)?,
            }
        }
        Ok(Event { target: target.ok_or_else(|| format!("the value that {} is to cross is missing", signal.text))?, signal, edge, count, window })
    }
    /// The clause after TRIG and TARG: `at=...` or a crossing.
    fn point(&mut self) -> Result<Point, String> {
        if self.key() != Some("at") {
            return Ok(Point::Event(Box::new(self.event()?)));
        }
        let keys = self.keys()?;
        match keys.as_slice() {
            [(_, v)] => Ok(Point::At(Text(v.clone()))),
            _ => Err("at= stands alone".into()),
        }
    }
    fn end(&self) -> Result<(), String> {
        if self.i < self.w.len() { Err(format!("{:?} is not expected", self.word())) } else { Ok(()) }
    }
}

impl Window {
    fn set(&mut self, key: &str, v: String) -> Result<(), String> {
        let at = match key {
            "from" => &mut self.from,
            "to" => &mut self.to,
            "td" => &mut self.td,
            _ => return Err(format!("{key}= is not known here")),
        };
        *at = Some(Text(v));
        Ok(())
    }
}

/// Read what a measurement measures.
fn form(w: &[String], unused: &mut Vec<String>) -> Result<Form, String> {
    let what = w[0].as_str();
    // `param='a+b'`, `param a+b` (LTspice) and `param('a+b')`
    if let Some(inner) = what.strip_prefix("param").or_else(|| what.strip_prefix("expr")).filter(|r| r.is_empty() || r.starts_with('(')) {
        let text = if inner.is_empty() { w[1..].iter().skip_while(|x| *x == "=").cloned().collect::<Vec<_>>().join(" ") } else { inner.to_string() };
        return if text.is_empty() { Err("param= has no expression".into()) } else { Ok(Form::Param(Text(text))) };
    }
    let mut r = Reader { w, i: 1, unused };
    let over = match what {
        "avg" => Some(Over::Avg),
        "rms" => Some(Over::Rms),
        "integ" | "integral" => Some(Over::Integral),
        "min" => Some(Over::Min),
        "max" => Some(Over::Max),
        "min_at" => Some(Over::MinAt),
        "max_at" => Some(Over::MaxAt),
        "pp" => Some(Over::PeakToPeak),
        _ => None,
    };
    let form = match what {
        _ if over.is_some() => {
            let signal = r.signal()?;
            let mut window = Window::default();
            for (k, v) in r.keys()? {
                window.set(&k, v)?;
            }
            Form::Over(over.unwrap_or(Over::Avg), signal, window)
        }
        "trig" => {
            let trig = r.point()?;
            if r.word() != "targ" {
                return Err("TARG is missing".into());
            }
            r.i += 1;
            Form::Delay(trig, r.point()?)
        }
        "when" => Form::When(r.event()?),
        "find" | "deriv" | "derivative" => {
            let signal = r.signal()?;
            let point = if r.word() == "when" {
                r.i += 1;
                Point::Event(Box::new(r.event()?))
            } else if r.key() == Some("at") {
                r.point()?
            } else {
                return Err(format!("{what} takes at= or WHEN after the signal"));
            };
            if what == "find" { Form::Find(signal, point) } else { Form::Derivative(signal, point) }
        }
        _ => return Err(format!("{what:?} is not a measurement (trig, when, find, deriv, avg, rms, integ, min, max, min_at, max_at, pp, param)")),
    };
    r.end()?;
    Ok(form)
}

/// Read a `.four` line: `freq out1 out2 ...`, an output also as `name=par('expression')`.
fn four(w: &[String]) -> Result<(Text, Vec<(String, Signal)>), String> {
    let (f, mut rest) = w.split_first().ok_or(".four takes a frequency and signals")?;
    let mut outputs = vec![];
    while let Some(word) = rest.first() {
        let (name, text, used) = if rest.get(1).is_some_and(|x| x == "=") { (word, rest.get(2).ok_or("the last output of .four is incomplete")?, 3) } else { (word, word, 1) };
        outputs.push((name.clone(), Signal::read(text)?));
        rest = &rest[used..];
    }
    if outputs.is_empty() {
        return Err(".four names no signal".into());
    }
    Ok((Text(f.clone()), outputs))
}

/// Without the quotes or braces around it.
fn bare(text: &str) -> &str {
    let t = text.trim();
    for (a, b) in [('\'', '\''), ('{', '}'), ('"', '"')] {
        if let Some(inner) = t.strip_prefix(a).and_then(|s| s.strip_suffix(b)) {
            return inner.trim();
        }
    }
    t
}

/// The names in an expression that are not functions.
fn names(code: &str) -> Vec<String> {
    let mut out = vec![];
    replace_names(code, |n| {
        out.push(n.to_string());
        None
    });
    out
}

/// Replace the names of an expression that `by` has a text for.
fn replace_names(code: &str, mut by: impl FnMut(&str) -> Option<String>) -> String {
    let c: Vec<char> = code.chars().collect();
    let word = |x: char| x.is_ascii_alphanumeric() || matches!(x, '_' | '.' | '#' | '!');
    let mut out = String::with_capacity(code.len());
    let mut i = 0;
    while i < c.len() {
        if !word(c[i]) {
            out.push(c[i]);
            i += 1;
            continue;
        }
        let end = (i..c.len()).find(|k| !word(c[*k])).unwrap_or(c.len());
        let name: String = c[i..end].iter().collect();
        let call = c[end..].iter().find(|x| !x.is_whitespace()) == Some(&'(');
        let new = if c[i].is_ascii_digit() || c[i] == '.' || call { None } else { by(&name) };
        out.push_str(new.as_deref().unwrap_or(&name));
        i = end;
    }
    out
}

/// The part that the letters after `v`, `i` or `s` name (`vd` is the
/// decibels of ngspice; `id` belongs to transistors).
fn part(kind: char, letters: &str) -> Option<Part> {
    Some(match letters {
        "" => Part::Plain,
        "r" => Part::Real,
        "i" => Part::Imag,
        "m" => Part::Magnitude,
        "p" => Part::Phase,
        "db" => Part::Db,
        "d" if kind == 'v' => Part::Db,
        _ => return None,
    })
}

impl Signal {
    fn read(text: &str) -> Result<Signal, String> {
        let mut t = bare(text);
        // `par('...')` says that an expression follows
        for f in ["par", "param"] {
            if let Some(inner) = t.strip_prefix(f).map(str::trim_start).and_then(|r| r.strip_prefix('(')).and_then(|r| r.strip_suffix(')')) {
                t = bare(inner);
            }
        }
        let c: Vec<char> = t.chars().collect();
        let (mut code, mut probes) = (String::new(), vec![]);
        let mut i = 0;
        while i < c.len() {
            let starts = i == 0 || !(c[i - 1].is_ascii_alphanumeric() || matches!(c[i - 1], '_' | '.'));
            if starts && c[i].is_ascii_alphabetic() {
                let end = (i..c.len()).find(|k| !c[*k].is_ascii_alphanumeric()).unwrap_or(c.len());
                let head: String = c[i..end].iter().collect::<String>().to_ascii_lowercase();
                let open = (end..c.len()).find(|k| !c[*k].is_whitespace()).filter(|k| c[*k] == '(');
                if let (Some(open), Some(kind @ ('v' | 'i' | 's'))) = (open, head.chars().next())
                    && let Some(part) = part(kind, &head[1..])
                {
                    let close = (open..c.len()).find(|k| c[*k] == ')').ok_or_else(|| format!("missing ')' in {text}"))?;
                    let inner: String = c[open + 1..close].iter().collect::<String>().to_ascii_lowercase();
                    let args: Vec<&str> = inner.split(',').map(str::trim).collect();
                    let of = match (kind, args.as_slice()) {
                        ('v', [a]) if !a.is_empty() => Of::V(a.to_string(), None),
                        ('v', [a, b]) if !a.is_empty() && !b.is_empty() => Of::V(a.to_string(), Some(b.to_string())),
                        ('i', [a]) if !a.is_empty() => Of::Name(format!("i({a})")),
                        ('s', [a, b]) if !a.is_empty() && !b.is_empty() => Of::Name(format!("s({a},{b})")),
                        _ => return Err(format!("{:?} is not a signal", c[i..=close].iter().collect::<String>())),
                    };
                    code.push_str(&format!(" i(__m{}) ", probes.len()));
                    probes.push(Probe { text: c[i..=close].iter().collect(), of, part });
                    i = close + 1;
                    continue;
                }
                // the contribution of one device to the noise: `onoise(r1:thermal)`
                if let (Some(open), "onoise") = (open, head.as_str()) {
                    let close = (open..c.len()).find(|k| c[*k] == ')').ok_or_else(|| format!("missing ')' in {text}"))?;
                    let name: String = c[i..=close].iter().filter(|x| !x.is_whitespace()).collect();
                    code.push_str(&format!(" i(__m{}) ", probes.len()));
                    probes.push(Probe { text: name.clone(), of: Of::Name(name), part: Part::Plain });
                    i = close + 1;
                    continue;
                }
                code.extend(&c[i..end]);
                i = end;
                continue;
            }
            code.push(c[i]);
            i += 1;
        }
        if code.trim().is_empty() {
            return Err("a signal is missing".into());
        }
        Ok(Signal { text: text.to_string(), code, probes })
    }

    /// Its values at every point of the analysis; a constant is one value.
    fn values(&self, view: &View, scope: &mut Scope, plain: &mut Vec<String>) -> Result<Values, String> {
        // names without parentheses: the variable of the sweep, a signal of the result, a node
        let mut probes = self.probes.clone();
        let code = replace_names(&self.code, |n| {
            let of = if n == view.t.sweep_name || (n == "hertz" && view.t.sweep_name == "frequency") {
                Of::Name(view.t.sweep_name.clone())
            } else if n.starts_with("__m") || scope.params.contains_key(n) {
                return None;
            } else if view.row(n).is_some() {
                Of::Name(n.into())
            } else if let Some(d) = n.strip_suffix("#branch") {
                Of::Name(format!("i({d})"))
            } else if view.row(&format!("v({n})")).is_some() {
                Of::V(n.into(), None)
            } else {
                return None;
            };
            probes.push(Probe { text: n.into(), of, part: Part::Plain });
            Some(format!(" i(__m{}) ", probes.len() - 1))
        });
        let mut used = vec![];
        let program = behav::compile(&code, scope, &scope.funcs, &mut |v: &VarText| match v {
            VarText::I(name) => {
                used.push(name.clone());
                Ok(BVar::I(name.clone()))
            }
            VarText::V(..) => anyhow::bail!("a voltage is not expected here"),
        })
        .map_err(|e| no_value(&e, &self.text))?;
        let temp = scope.get("temper").unwrap_or(27.0);
        if program.vars.is_empty() {
            return Ok(Values::Constant(program.value(&[], 0.0, temp)));
        }
        let mut columns = vec![];
        for v in &program.vars {
            let BVar::I(name) = v else { continue };
            let k: usize = name.trim_start_matches("__m").parse().unwrap_or(0);
            let probe = &probes[k];
            let complex = view.t.imag.is_some() && !matches!(&probe.of, Of::Name(n) if *n == view.t.sweep_name);
            if complex && probe.part == Part::Plain {
                // one signal alone is its real part, as in ngspice; what an expression of complex signals means is not guessed
                if program.vars.len() > 1 || code.trim() != name_of(k) {
                    return Err(format!("{} is complex in the {} analysis: write in an expression which part is meant, vm(), vdb(), vp(), vr() or vi()", probe.text, view.t.kind));
                }
                if !plain.contains(&probe.text) {
                    plain.push(probe.text.clone());
                }
            }
            columns.push(view.probe(probe)?);
        }
        let mut x = vec![0.0; columns.len()];
        let (mut work, mut grad) = (vec![], vec![0.0; columns.len()]);
        let y = (0..view.t.sweep.len())
            .map(|p| {
                for (a, c) in x.iter_mut().zip(&columns) {
                    *a = c[p];
                }
                program.eval(&x, view.t.sweep[p], temp, &mut work, &mut grad)
            })
            .collect();
        Ok(Values::Signal(y))
    }
}

fn name_of(k: usize) -> String {
    format!("i(__m{k})")
}

fn no_value(e: &anyhow::Error, text: &str) -> String {
    match e.downcast_ref::<UnknownName>() {
        Some(u) => format!("{:?} is neither a parameter, a measurement nor a signal ({text})", u.name),
        None => format!("{e:#}"),
    }
}

enum Values {
    Constant(f64),
    Signal(Vec<f64>),
}

impl Values {
    fn at(&self, p: usize) -> f64 {
        match self {
            Values::Constant(c) => *c,
            Values::Signal(y) => y[p],
        }
    }
}

impl Text {
    fn number(&self, scope: &mut Scope) -> Result<f64, String> {
        value(self.expression(), scope).map_err(|e| no_value(&e, &self.0))
    }
    fn expression(&self) -> &str {
        // (`value` takes quotes and braces; the parentheses of `param('...')` go)
        let t = self.0.trim();
        t.strip_prefix('(').and_then(|r| r.strip_suffix(')')).filter(|r| bare(r) != *r).unwrap_or(t)
    }
}

/// The result a statement is evaluated on.
struct View<'a> {
    t: &'a Table,
    /// The points of each sweep: one, or with a second swept source one for each of its values.
    runs: Vec<Range<usize>>,
}

/// Part of a signal over one sweep.
#[derive(Clone, Default)]
struct Trace {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl View<'_> {
    fn new(t: &Table) -> View<'_> {
        let n = t.sweep.len();
        let mut runs = vec![];
        let mut start = 0;
        if let Some(outer) = t.meta["outer"]["values"].as_array().filter(|o| o.len() == n) {
            for i in 1..n {
                if outer[i] != outer[i - 1] {
                    runs.push(start..i);
                    start = i;
                }
            }
        }
        runs.push(start..n);
        View { t, runs }
    }
    fn row(&self, name: &str) -> Option<usize> {
        self.t.names.iter().position(|n| n.eq_ignore_ascii_case(name))
    }
    fn probe(&self, p: &Probe) -> Result<Vec<f64>, String> {
        let n = self.t.sweep.len();
        let missing = |name: &str| format!("the {} analysis has no signal {name}", self.t.kind);
        // the real and imaginary parts of the signal, or of the difference of two
        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];
        let mut add = |name: &str, k: f64| -> Result<(), String> {
            let i = self.row(name).ok_or_else(|| missing(name))?;
            for (a, b) in re.iter_mut().zip(&self.t.data[i]) {
                *a += k * b;
            }
            if let Some(m) = &self.t.imag {
                for (a, b) in im.iter_mut().zip(&m[i]) {
                    *a += k * b;
                }
            }
            Ok(())
        };
        match &p.of {
            Of::Name(name) if *name == self.t.sweep_name => return Ok(self.t.sweep.clone()),
            Of::Name(name) if name.starts_with("s(") => {
                // an entry has the name `s21`, and `s(10,2)` beyond nine ports
                let short: String = name.chars().filter(|c| c.is_ascii_digit()).collect();
                let short = format!("s{short}");
                add(if self.row(name).is_none() { &short } else { name }, 1.0)?;
            }
            Of::Name(name) => add(name, 1.0)?,
            Of::V(a, b) => {
                for (node, k) in [(Some(a), 1.0), (b.as_ref(), -1.0)] {
                    match node {
                        Some(n) if !matches!(n.as_str(), "0" | "gnd" | "gnd!") => add(&format!("v({n})"), k)?,
                        _ => {}
                    }
                }
            }
        }
        Ok((0..n)
            .map(|k| match p.part {
                Part::Plain | Part::Real => re[k],
                Part::Imag => im[k],
                Part::Magnitude => re[k].hypot(im[k]),
                Part::Phase => im[k].atan2(re[k]),
                Part::Db => 20.0 * re[k].hypot(im[k]).log10(),
            })
            .collect())
    }
    /// The values between `lo` and `hi` of one sweep, interpolated at the ends.
    fn cut(&self, run: &Range<usize>, y: &Values, (lo, hi): (f64, f64)) -> Trace {
        let x = &self.t.sweep;
        let mut out = Trace::default();
        for i in run.clone() {
            if i > run.start && x[i] != x[i - 1] {
                let (a, b) = (x[i - 1], x[i]);
                let (first, second) = if b > a { (lo, hi) } else { (hi, lo) };
                for cut in [first, second] {
                    if (cut - a) * (cut - b) < 0.0 {
                        out.x.push(cut);
                        out.y.push(y.at(i - 1) + (y.at(i) - y.at(i - 1)) * ((cut - a) / (b - a)));
                    }
                }
            }
            if (lo..=hi).contains(&x[i]) {
                out.x.push(x[i]);
                out.y.push(y.at(i));
            }
        }
        out
    }
}

impl Window {
    /// The two ends on the axis of the sweep.
    fn ends(&self, view: &View, scope: &mut Scope) -> Result<(f64, f64), String> {
        let mut get = |t: &Option<Text>, default: f64| t.as_ref().map_or(Ok(default), |t| t.number(scope));
        let (mut lo, mut hi) = (get(&self.from, f64::NEG_INFINITY)?, get(&self.to, f64::INFINITY)?);
        // the delay is a time: it has no meaning in the other analyses (ngspice)
        if view.t.sweep_name == "time" {
            lo = lo.max(get(&self.td, f64::NEG_INFINITY)?);
        }
        if view.t.kind == "dc" && lo > hi {
            std::mem::swap(&mut lo, &mut hi);
        }
        if lo > hi {
            return Err(format!("the window ends at {hi:e}, before it begins at {lo:e}"));
        }
        Ok((lo, hi))
    }
}

/// Where `d`, the distance to the value to cross, changes its sign by a
/// rise, a fall or either, in order. A signal that starts at the value
/// counts as above it, as in ngspice; one that stays at the value crosses it
/// once.
fn crossings(t: &Trace, edge: Edge) -> Vec<f64> {
    let (x, d) = (&t.x, &t.y);
    let mut above = d.first().is_some_and(|d| *d >= 0.0);
    let mut out = vec![];
    for i in 1..d.len() {
        let (a, b) = (d[i - 1], d[i]);
        let rise = !above && b >= 0.0 && (a < 0.0 || b > 0.0);
        let fall = above && b <= 0.0 && (a > 0.0 || b < 0.0);
        if !rise && !fall {
            continue;
        }
        above = rise;
        if (rise && edge == Edge::Fall) || (fall && edge == Edge::Rise) {
            continue;
        }
        out.push(x[i - 1] + (x[i] - x[i - 1]) * (a / (a - b)));
    }
    out
}

/// The integral over the points: Simpson's rules over neighbouring steps of
/// one width, the trapezoidal rule elsewhere (as ngspice).
fn integral(x: &[f64], y: impl Fn(usize) -> f64) -> f64 {
    let n = x.len();
    let w = |i: usize| x[i + 1] - x[i];
    let same = |i: usize, j: usize| j + 1 < n && (w(i) - w(j)).abs() <= 1e-9 * w(i).abs();
    let (mut sum, mut i) = (0.0, 0);
    while i + 1 < n {
        if same(i, i + 1) && same(i, i + 2) {
            sum += 3.0 * w(i) * (y(i) + 3.0 * (y(i + 1) + y(i + 2)) + y(i + 3)) / 8.0;
            i += 3;
        } else if same(i, i + 1) {
            sum += w(i) * (y(i) + 4.0 * y(i + 1) + y(i + 2)) / 3.0;
            i += 2;
        } else {
            sum += 0.5 * w(i) * (y(i) + y(i + 1));
            i += 1;
        }
    }
    sum
}

impl Event {
    /// Where it happens: the sweep (an index into the runs) and the place on its axis.
    fn find(&self, view: &View, scope: &mut Scope, plain: &mut Vec<String>) -> Result<(usize, f64), String> {
        let ends = self.window.ends(view, scope)?;
        let count = self.count.as_ref().map(|c| c.number(scope)).transpose()?;
        if let Some(c) = count.filter(|c| c.round() < 1.0) {
            return Err(format!("the number of a crossing is 1 or more, not {c}"));
        }
        let count = count.map(|c| c.round() as usize);
        let a = self.signal.values(view, scope, plain)?;
        let b = self.target.values(view, scope, plain)?;
        // (a signal that rests at the value is at it, whatever the rounding of the solution)
        let distance = |a: f64, b: f64| if (a - b).abs() <= 1e-12 * a.abs().max(b.abs()) { 0.0 } else { a - b };
        let d = Values::Signal((0..view.t.sweep.len()).map(|p| distance(a.at(p), b.at(p))).collect());
        // (counted on from one sweep to the next when two sources are swept, as in ngspice)
        let mut all = view.runs.iter().enumerate().flat_map(|(k, run)| crossings(&view.cut(run, &d, ends), self.edge).into_iter().map(move |x| (k, x)));
        let found = match count {
            Some(n) => all.nth(n - 1),
            None => all.last(),
        };
        found.ok_or_else(|| {
            let how = match self.edge {
                Edge::Rise => "rise through",
                Edge::Fall => "fall through",
                Edge::Cross => "cross",
            };
            let which = match count {
                None | Some(1) => String::new(),
                Some(n) => format!(" {n} times"),
            };
            format!("{} does not {how} {}{which}{}", self.signal.text, self.target.text, said(ends))
        })
    }
}

/// The window in a message.
fn said((lo, hi): (f64, f64)) -> String {
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => format!(" between {lo:e} and {hi:e}"),
        (true, false) => format!(" from {lo:e} on"),
        (false, true) => format!(" up to {hi:e}"),
        _ => String::new(),
    }
}

impl Point {
    fn find(&self, view: &View, scope: &mut Scope, plain: &mut Vec<String>) -> Result<(Option<usize>, f64), String> {
        match self {
            Point::At(t) => Ok((None, t.number(scope)?)),
            Point::Event(e) => e.find(view, scope, plain).map(|(k, x)| (Some(k), x)),
        }
    }
    /// The first of its sweeps that has the place, and the step of the sweep
    /// around it: the indices of its two points and the place between them.
    fn step(&self, view: &View, scope: &mut Scope, plain: &mut Vec<String>) -> Result<(Range<usize>, usize, f64), String> {
        let (run, at) = self.find(view, scope, plain)?;
        let x = &view.t.sweep;
        for (k, r) in view.runs.iter().enumerate().filter(|(k, _)| run.is_none_or(|r| r == *k)) {
            if r.is_empty() {
                continue;
            }
            // (a place at the end of the sweep is in it, whatever the rounding of its last point)
            let (a, b) = (x[r.start], x[r.end - 1]);
            let slack = 1e-9 * (b - a).abs();
            if at < a.min(b) - slack || at > a.max(b) + slack {
                continue;
            }
            let at = at.clamp(a.min(b), a.max(b));
            if r.len() == 1 {
                return Ok((view.runs[k].clone(), r.start, at));
            }
            let i = (r.start..r.end - 1).find(|i| (at - x[*i]) * (at - x[i + 1]) <= 0.0).unwrap_or(r.end - 2);
            return Ok((view.runs[k].clone(), i, at));
        }
        Err(format!("{at:e} is outside the sweep"))
    }
}

impl Form {
    /// The signals it looks at.
    fn signals(&self) -> Vec<&Signal> {
        fn point(p: &Point) -> Vec<&Signal> {
            match p {
                Point::At(_) => vec![],
                Point::Event(e) => vec![&e.signal, &e.target],
            }
        }
        match self {
            Form::Param(_) => vec![],
            Form::Delay(a, b) => [point(a), point(b)].concat(),
            Form::When(e) => vec![&e.signal, &e.target],
            Form::Find(s, p) | Form::Derivative(s, p) => [vec![s], point(p)].concat(),
            Form::Over(_, s, _) => vec![s],
        }
    }

    /// The names its expressions use.
    fn names(&self) -> Vec<String> {
        fn text(t: &Text, out: &mut Vec<String>) {
            out.extend(names(bare(t.expression())));
        }
        fn window(w: &Window, out: &mut Vec<String>) {
            [&w.from, &w.to, &w.td].into_iter().flatten().for_each(|t| text(t, out));
        }
        fn point(p: &Point, out: &mut Vec<String>) {
            match p {
                Point::At(t) => text(t, out),
                Point::Event(e) => event(e, out),
            }
        }
        fn event(e: &Event, out: &mut Vec<String>) {
            out.extend(names(&e.signal.code));
            out.extend(names(&e.target.code));
            e.count.iter().for_each(|t| text(t, out));
            window(&e.window, out);
        }
        let mut out = vec![];
        match self {
            Form::Param(t) => text(t, &mut out),
            Form::Delay(a, b) => {
                point(a, &mut out);
                point(b, &mut out);
            }
            Form::When(e) => event(e, &mut out),
            Form::Find(s, p) | Form::Derivative(s, p) => {
                out.extend(names(&s.code));
                point(p, &mut out);
            }
            Form::Over(_, s, w) => {
                out.extend(names(&s.code));
                window(w, &mut out);
            }
        }
        out
    }

    fn evaluate(&self, view: &View, scope: &mut Scope, plain: &mut Vec<String>) -> Result<f64, String> {
        match self {
            Form::Param(t) => t.number(scope),
            Form::Delay(trig, targ) => {
                // a window given for one of the two is that of both (ngspice)
                let (mut trig, mut targ) = (trig.clone(), targ.clone());
                if let (Point::Event(a), Point::Event(b)) = (&mut trig, &mut targ) {
                    if b.window.from.is_none() {
                        b.window.from = a.window.from.clone();
                    } else if a.window.from.is_none() {
                        a.window.from = b.window.from.clone();
                    }
                }
                let from = trig.find(view, scope, plain).map_err(|e| format!("TRIG: {e}"))?.1;
                let to = targ.find(view, scope, plain).map_err(|e| format!("TARG: {e}"))?.1;
                Ok(to - from)
            }
            Form::When(e) => e.find(view, scope, plain).map(|(_, x)| x),
            Form::Find(s, p) => {
                let y = s.values(view, scope, plain)?;
                let (_, i, at) = p.step(view, scope, plain)?;
                let x = &view.t.sweep;
                let j = (i + 1).min(x.len() - 1);
                Ok(if at == x[i] || x[j] == x[i] { y.at(i) } else { y.at(i) + (y.at(j) - y.at(i)) * ((at - x[i]) / (x[j] - x[i])) })
            }
            Form::Derivative(s, p) => {
                let y = s.values(view, scope, plain)?;
                let (run, i, at) = p.step(view, scope, plain)?;
                if run.len() < 2 {
                    return Err("the sweep has one point".into());
                }
                let x = &view.t.sweep;
                // the slope of the parabola through the two points around the place and the next one
                let before = i > run.start && ((at - x[i]).abs() <= (x[i + 1] - at).abs() || i + 2 >= run.end);
                let points: Vec<usize> = if before { (i - 1..i + 2).collect() } else { (i..(i + 3).min(run.end)).collect() };
                Ok(slope(&points.iter().map(|k| (x[*k], y.at(*k))).collect::<Vec<_>>(), at))
            }
            Form::Over(over, s, w) => {
                let ends = w.ends(view, scope)?;
                let y = s.values(view, scope, plain)?;
                let traces: Vec<Trace> = view.runs.iter().map(|r| view.cut(r, &y, ends)).filter(|t| !t.x.is_empty()).collect();
                if traces.is_empty() {
                    return Err(format!("the sweep has no point{}", said(ends)));
                }
                let width: f64 = traces.iter().map(|t| t.x[t.x.len() - 1] - t.x[0]).sum();
                let mean = |sum: f64| if width == 0.0 { Err("the window has no width".to_string()) } else { Ok(sum / width) };
                // the lowest or the highest point, the last one of equals (ngspice)
                let extreme = |sign: f64| {
                    let all = traces.iter().flat_map(|t| t.x.iter().copied().zip(t.y.iter().copied()));
                    all.fold((f64::NAN, f64::NAN), |m, p| if m.1.is_nan() || sign * p.1 >= sign * m.1 { p } else { m })
                };
                match over {
                    Over::Avg => mean(traces.iter().map(|t| (1..t.x.len()).map(|i| 0.5 * (t.y[i] + t.y[i - 1]) * (t.x[i] - t.x[i - 1])).sum::<f64>()).sum()),
                    Over::Integral => Ok(traces.iter().map(|t| integral(&t.x, |i| t.y[i])).sum()),
                    Over::Rms => mean(traces.iter().map(|t| integral(&t.x, |i| t.y[i] * t.y[i])).sum()).map(f64::sqrt),
                    Over::Min => Ok(extreme(-1.0).1),
                    Over::Max => Ok(extreme(1.0).1),
                    Over::MinAt => Ok(extreme(-1.0).0),
                    Over::MaxAt => Ok(extreme(1.0).0),
                    Over::PeakToPeak => Ok(extreme(1.0).1 - extreme(-1.0).1),
                }
            }
        }
    }
}

/// The slope at `at` of the polynomial through two or three points.
fn slope(p: &[(f64, f64)], at: f64) -> f64 {
    let first = (p[1].1 - p[0].1) / (p[1].0 - p[0].0);
    match p.get(2) {
        None => first,
        Some(c) => {
            let second = ((c.1 - p[1].1) / (c.0 - p[1].0) - first) / (c.0 - p[0].0);
            first + second * ((at - p[0].0) + (at - p[1].0))
        }
    }
}

/// The harmonics of the last period of a transient: the signal interpolated
/// onto a grid of 200 points, the mean and nine harmonics (ngspice's
/// `.four`, whose phases are those of a sine, in degrees).
fn fourier(view: &View, signal: &Signal, f0: f64, scope: &mut Scope) -> Result<Value, String> {
    let t = &view.t.sweep;
    if f0.is_nan() || f0 <= 0.0 {
        return Err(format!("the frequency {f0} is not positive"));
    }
    let y = signal.values(view, scope, &mut vec![])?;
    let (first, last) = (t.first().copied().unwrap_or(0.0), t.last().copied().unwrap_or(0.0));
    let period = 1.0 / f0;
    if period > (last - first) * (1.0 + 1e-9) {
        return Err(format!("the transient is shorter than one period of {f0:e} Hz"));
    }
    let (mut sine, mut cosine) = ([0.0; FOUR_HARMONICS], [0.0; FOUR_HARMONICS]);
    let mut k = 0;
    for i in 0..FOUR_GRID {
        let at = (last - period + i as f64 * (period / FOUR_GRID as f64)).max(first);
        while k + 2 < t.len() && t[k + 1] < at {
            k += 1;
        }
        let v = y.at(k) + (y.at(k + 1) - y.at(k)) * ((at - t[k]) / (t[k + 1] - t[k]));
        for h in 0..FOUR_HARMONICS {
            let (s, c) = (2.0 * std::f64::consts::PI * ((h * i) % FOUR_GRID) as f64 / FOUR_GRID as f64).sin_cos();
            sine[h] += v * s * 2.0 / FOUR_GRID as f64;
            cosine[h] += v * c * 2.0 / FOUR_GRID as f64;
        }
    }
    let magnitude: Vec<f64> = (0..FOUR_HARMONICS).map(|h| if h == 0 { 0.5 * cosine[0] } else { sine[h].hypot(cosine[h]) }).collect();
    let phase: Vec<f64> = (0..FOUR_HARMONICS).map(|h| if h == 0 { 0.0 } else { cosine[h].atan2(sine[h]).to_degrees() }).collect();
    let relative = |h: usize| if h == 0 { 0.0 } else { magnitude[h] / magnitude[1] };
    Ok(json!({
        "frequency": (0..FOUR_HARMONICS).map(|h| h as f64 * f0).collect::<Vec<_>>(),
        "magnitude": magnitude,
        "phase": phase,
        "normalized_magnitude": (0..FOUR_HARMONICS).map(relative).collect::<Vec<_>>(),
        "normalized_phase": (0..FOUR_HARMONICS).map(|h| if h == 0 { 0.0 } else { phase[h] - phase[1] }).collect::<Vec<_>>(),
        "thd": 100.0 * (2..FOUR_HARMONICS).map(|h| relative(h) * relative(h)).sum::<f64>().sqrt(),
    }))
}

/// One statement a line, as the command line prints them.
pub fn report(t: &Table) -> String {
    let mut out = String::new();
    let number = |v: &Value| v.as_f64().map_or("failed".to_string(), |v| format!("{v:.6e}"));
    for m in t.meta["measures"].as_array().into_iter().flatten() {
        out.push_str(&format!("  {:<24} {:>14}\n", m["name"].as_str().unwrap_or(""), number(&m["value"])));
    }
    for f in t.meta["four"].as_array().into_iter().flatten() {
        let name = f["name"].as_str().unwrap_or("");
        let Some(thd) = f["thd"].as_f64() else {
            out.push_str(&format!("  Fourier analysis of {name}: failed\n"));
            continue;
        };
        out.push_str(&format!("  Fourier analysis of {name}: total harmonic distortion {thd:.6} %\n"));
        out.push_str(&format!("  {:>8} {:>14} {:>14} {:>14} {:>14} {:>14}\n", "harmonic", "frequency", "magnitude", "phase", "norm. mag.", "norm. phase"));
        for h in 0..f["frequency"].as_array().map_or(0, |a| a.len()) {
            let x = |k: &str| number(&f[k][h]);
            out.push_str(&format!("  {h:>8} {:>14} {:>14} {:>14} {:>14} {:>14}\n", x("frequency"), x("magnitude"), x("phase"), x("normalized_magnitude"), x("normalized_phase")));
        }
    }
    out
}

/// The measurements of a table as `name,value` lines, and its Fourier
/// analyses as one line per signal and harmonic, for files; `None` where
/// there are none. A value that could not be measured is `nan`.
pub fn csv(t: &Table) -> (Option<String>, Option<String>) {
    let number = |v: &Value| v.as_f64().map_or("nan".to_string(), |v| format!("{v:e}"));
    let quoted = |s: &str| if s.contains(',') { format!("\"{s}\"") } else { s.to_string() };
    let measures = t.meta["measures"].as_array().map(|all| {
        let rows: String = all.iter().map(|m| format!("{},{}\n", quoted(m["name"].as_str().unwrap_or("")), number(&m["value"]))).collect();
        format!("name,value\n{rows}")
    });
    let four = t.meta["four"].as_array().map(|all| {
        let mut out = String::from("signal,harmonic,frequency,magnitude,phase,normalized_magnitude,normalized_phase,thd\n");
        for f in all {
            for h in 0..f["frequency"].as_array().map_or(0, |a| a.len()) {
                let x = |k: &str| number(&f[k][h]);
                out.push_str(&format!("{},{h},{},{},{},{},{},{}\n", quoted(f["name"].as_str().unwrap_or("")), x("frequency"), x("magnitude"), x("phase"), x("normalized_magnitude"), x("normalized_phase"), number(&f["thd"])));
            }
        }
        out
    });
    (measures, four)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::ParseOptions;
    use crate::run::{Request, simulate};

    /// The measurements of the analyses of a netlist and the warnings.
    fn run(net: &str) -> (Vec<Table>, Vec<String>) {
        simulate(net, &[], &ParseOptions::default()).unwrap()
    }
    /// A measurement by its name (NaN: it failed).
    fn of(t: &Table, name: &str) -> f64 {
        let all = t.meta["measures"].as_array().unwrap_or_else(|| panic!("no measurements: {}", t.meta));
        all.iter().find(|m| m["name"] == name).unwrap_or_else(|| panic!("{name} is missing: {all:?}"))["value"].as_f64().unwrap_or(f64::NAN)
    }
    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs()
    }

    // the two sines of the ngspice manual ("simple-meas-tran.sp") with a step of 1 us
    const SINES: &str = "two sines\nvac1 1 0 dc 0 sin(0 1 1k 0 0)\nvac2 2 0 dc 0 sin(0 1.2 0.9k 0 0)\n.param fval=5 vp=1\n.tran 1u 5m 0 1u\n";

    #[test]
    fn crossings_delays_and_windows_agree_with_ngspice() {
        let net = format!(
            "{SINES}{}",
            ".measure tran tdiff TRIG v(1) VAL=0.5 RISE=1 TARG v(1) VAL=0.5 RISE=2\n\
             .measure tran thigh TRIG v(1) VAL=0.5 RISE=1 TARG v(1) VAL=0.5 FALL=1\n\
             .measure tran tzero TRIG v(1) VAL=0 FALL=3 TARG v(2) VAL=0 FALL=3\n\
             .measure tran tcross TRIG v(1) VAL=-0.6 CROSS=1 TARG v(2) VAL=-0.8 CROSS=1\n\
             .measure tran tat TRIG AT=1m TARG v(2) VAL=-0.8 CROSS=3\n\
             .measure tran twhen WHEN v(2)=0.7 CROSS=LAST\n\
             .measure tran tequal WHEN v(2)=v(1) RISE=LAST\n\
             .measure tran tequal1 WHEN v(2)=v(1) RISE=1\n\
             .measure tran yfall FIND v(2) WHEN v(1)=-0.4 FALL=LAST\n\
             .measure tran yat FIND v(2) AT=2.1m\n\
             .measure tran ymax MAX v(2) from=2m to=3m\n\
             .measure tran ypp PP v(1) from=2m to=4m\n\
             .measure tran yrms RMS v(1) from=2m to=4m\n\
             .measure tran yint INTEG v(2) from=2m to=3m\n\
             .measure tran ttd WHEN v(1)=0.5 td=1.5m rise=1\n\
             .measure tran tfrom WHEN v(1)=0.5 from=1.05m to=2m\n\
             .meas tran tval trig v(1) val='vp/2' td=1.02m fall = 1 targ v(2) val='-vp/2' rise=1\n\
             .measure tran vtest find par('(v(2)*v(1))') AT=2.3m\n"
        );
        let (t, w) = run(&net);
        assert!(w.is_empty(), "{w:?}");
        // `ngspice -b` 45.2 on this netlist (with `.print tran v(1)`)
        for (name, v) in [
            ("tdiff", 1.000000e-3),
            ("thigh", 3.333328e-4),
            ("tzero", 2.777778e-4),
            ("tcross", 8.218363e-5),
            ("tat", 7.957115e-4),
            ("twhen", 4.88986e-3),
            ("tequal", 4.47113e-3),
            ("tequal1", 1.28053e-3),
            ("yfall", 7.587647e-1),
            ("yat", -7.649063e-1),
            ("ymax", 1.199998),
            ("ypp", 1.999997),
            ("yrms", 7.07107e-1),
            ("yint", 1.31151e-4),
            ("ttd", 2.08333e-3),
            ("tfrom", 1.08333e-3),
            ("tval", -3.815563e-4),
        ] {
            assert!(close(of(&t[0], name), v, 1e-5), "{name}: {} against {v}", of(&t[0], name));
        }
        // (its step ends beside 2.3 ms, 5e-5 off the product of the sines)
        let exact = 1.2 * (2.0 * std::f64::consts::PI * 0.9e3 * 2.3e-3).sin() * (2.0 * std::f64::consts::PI * 1e3 * 2.3e-3).sin();
        assert!(close(of(&t[0], "vtest"), exact, 3e-5), "{} {exact}", of(&t[0], "vtest"));
    }

    #[test]
    fn windows_are_cut_at_their_ends() {
        // the mean of a sine over its half period is 2/pi; its extremes lie in the window, not at the
        // next point (ngspice 45.2 averages to the first point after the end: 0.637890)
        let net = format!(
            "{}{}",
            SINES.replace(".tran 1u 5m 0 1u", ".tran 7u 5m 0 7u"),
            ".meas tran yavg AVG v(1) from=2m to=2.5m\n.meas tran delayed avg v(1) td=2m to=2.5m\n.meas tran low MIN v(1) from=2.6m to=2.7m\n.meas tran tlow MIN_AT v(1) from=2.6m to=2.7m\n.meas tran high max v(1) from=2.6m to=2.7m\n.meas tran thigh max_at v(1) from=2.6m to=2.7m\n"
        );
        let (t, w) = run(&net);
        assert!(w.is_empty(), "{w:?}");
        let sine = |t: f64| (2.0 * std::f64::consts::PI * 1e3 * t).sin();
        assert!(close(of(&t[0], "yavg"), 2.0 / std::f64::consts::PI, 5e-4), "{}", of(&t[0], "yavg"));
        assert_eq!(of(&t[0], "yavg"), of(&t[0], "delayed"));
        assert!(close(of(&t[0], "low"), sine(2.7e-3), 5e-4) && close(of(&t[0], "tlow"), 2.7e-3, 1e-12));
        assert!(close(of(&t[0], "high"), sine(2.6e-3), 5e-4) && close(of(&t[0], "thigh"), 2.6e-3, 1e-12));
        // d/dt sin(w t) = w cos(w t)
        let (t, _) = run(&format!("{SINES}.meas tran s1 deriv v(1) at=1m\n.meas tran s2 derivative v(1) when v(1)=0.5 rise=1\n"));
        let w = 2.0 * std::f64::consts::PI * 1e3;
        assert!(close(of(&t[0], "s1"), w, 1e-4) && close(of(&t[0], "s2"), w * 0.75f64.sqrt(), 1e-4), "{} {}", of(&t[0], "s1"), of(&t[0], "s2"));
    }

    #[test]
    fn a_measurement_without_a_result_has_no_value_and_says_why() {
        let net = format!(
            "{SINES}{}",
            ".meas tran none WHEN v(2)=5\n.meas tran fourth WHEN v(1)=0.5 RISE=9\n.meas tran delay TRIG v(1) VAL=0.5 RISE=1 TARG v(2) VAL=7 RISE=1\n\
             .meas tran late FIND v(1) AT=6m\n.meas tran empty MAX v(1) FROM=6m TO=7m\n.meas tran nonode MAX v(9)\n.meas tran uses param='2*none'\n\
             .meas tran a param='b'\n.meas tran b param='a'\n.meas tran err1 v(1) v(2)\n.meas tran untyped trig v(1) rise=1 targ v(1) val=0.5 fall=1\n.meas ac fc when vdb(1)=-3\n"
        );
        let (t, w) = run(&net);
        for (name, why) in [
            ("none", "v(2) does not cross 5"),
            ("fourth", "v(1) does not rise through 0.5 9 times"),
            ("delay", "TARG: v(2) does not rise through 7"),
            ("late", "outside the sweep"),
            ("empty", "no point between"),
            ("nonode", "no signal v(9)"),
            ("uses", "the measurement none, which has no value"),
            ("a", "need each other"),
            ("err1", "\"err1\" is not a measurement"),
            ("untyped", "the value that v(1) is to cross is missing"),
        ] {
            if name == "err1" {
                // the analysis was given, the kind of measurement is not one: the name stands where the function is expected
                assert!(w.iter().any(|w| w.contains("\"v(1)\" is not a measurement")), "{w:?}");
            } else {
                assert!(w.iter().any(|w| w.contains(&format!("measurement {name} ")) && w.contains(why)), "{name}: {w:?}");
            }
            assert!(of(&t[0], name).is_nan(), "{name}");
        }
        // one for an analysis that is not there is no failure of the transient
        assert!(w.iter().any(|w| w.contains("fc is for an ac analysis")), "{w:?}");
        assert!(!t[0].meta["measures"].as_array().unwrap().iter().any(|m| m["name"] == "fc"));
    }

    #[test]
    fn expressions_parameters_and_other_measurements() {
        let net = format!(
            "{SINES}{}",
            ".func twice(x)={2*x}\n.meas tran ratio param='t2/t1'\n.meas tran t2 TRIG v(1) VAL=0.5 RISE=1 TARG v(1) VAL=0.5 RISE=3\n\
             .meas tran t1 TRIG v(1)=0.5 RISE=1 TARG v(1)=0.5 RISE=2\n.meas tran yadd param='fval + 7'\n.meas tran ok param='(t1 < 2m) ? 1 : 0'\n\
             .meas tran half WHEN v(1)='0.5*top' RISE=1\n.meas tran top MAX v(1)\n.meas tran square MAX v(1)*v(1)\n.meas tran difference MAX v(1,2) FROM=0 TO=0.1m\n\
             .meas tran quoted MAX 'twice(v(1))'\n.meas tran when0 FIND time WHEN v(1)=0.5\n.meas allof MAX v(1)\n"
        );
        let (t, w) = run(&net);
        assert!(w.is_empty(), "{w:?}");
        let at = |n: &str| of(&t[0], n);
        assert!(close(at("ratio"), 2.0, 1e-6) && at("yadd") == 12.0 && at("ok") == 1.0);
        assert!(close(at("half"), 1e-3 / 12.0, 1e-5) && close(at("square"), 1.0, 1e-4) && close(at("quoted"), 2.0, 1e-4));
        let d = |t: f64| (2e3 * std::f64::consts::PI * t).sin() - 1.2 * (1.8e3 * std::f64::consts::PI * t).sin();
        assert!((at("difference") - d(0.0).max(d(0.1e-3))).abs() < 1e-4, "{}", at("difference"));
        assert!(close(at("when0"), 1e-3 / 12.0, 1e-5) && at("allof") == at("top"));
        // a goal of the optimiser is passed over, a name given twice keeps the later one: both are said
        let (t, w) = run(&format!("{SINES}.meas tran m MAX v(1) goal=2\n.meas tran m MIN v(1)\n"));
        assert!(w.iter().any(|w| w.contains("goal=2")) && w.iter().any(|w| w.contains("a second measurement has the name m")), "{w:?}");
        assert!(close(of(&t[0], "m"), -1.0, 1e-4) && t[0].meta["measures"].as_array().unwrap().len() == 1);
    }

    #[test]
    fn a_signal_that_rests_at_the_value_crosses_it_once() {
        // a pulse of 1 V from 1 ms to 2.001 ms, again at 5 ms; the plateaus lie on the values
        let net = "plateau\nv1 a 0 pulse(0 1 1m 1u 1u 1m 4m)\nv2 b 0 sin(0 -1 1k)\nr1 a 0 1k\nr2 b 0 1k\n.tran 10u 6m 0 10u\n\
             .meas tran up when v(a)=1 rise=1\n.meas tran down when v(a)=1 fall=1\n.meas tran zero when v(a)=0 cross=1\n.meas tran again when v(a)=0 rise=1\n\
             .meas tran f1 when v(b)=0 fall=1\n.meas tran f2 when v(b)=0 fall=2\n";
        let (t, w) = run(net);
        assert!(w.is_empty(), "{w:?}");
        for (name, v) in [("up", 1.001e-3), ("down", 2.001e-3), ("zero", 2.002e-3), ("again", 5e-3), ("f2", 1e-3)] {
            assert!(close(of(&t[0], name), v, 1e-9), "{name}: {}", of(&t[0], name));
        }
        // a signal that starts at the value counts as above it (ngspice 45.2: f1 = -3.9e-14, f2 = 1.00000e-03)
        assert_eq!(of(&t[0], "f1"), 0.0);
    }

    #[test]
    fn frequency_sweeps() {
        // a low-pass with its corner at 1 kHz
        let net = "corner\nvin in 0 dc 1 ac 1\nr1 in out 1k\nc1 out 0 159.15494309189535n\n.ac dec 20 10 100k\n\
             .meas ac atfc find vp(out) at=1k\n.meas ac vmm find vm(out) at=1k\n.meas ac vint integ vm(out) from=100 to=10k\n.meas ac vrms rms vm(out) from=100 to=10k\n\
             .meas ac fdiff trig vm(out) val=0.9 fall=1 targ vm(out) val=0.1 fall=1\n.meas ac fc when vdb(out)=-3.0103 fall=1\n.meas ac gain param='vmm*2'\n.meas ac imag find vi(out) at=1k\n\
             .meas ac loss max par('vdb(in)-vdb(out)') to=1k\n";
        let (t, w) = run(net);
        assert!(w.is_empty(), "{w:?}");
        // ngspice 45.2 on the same netlist; the closed forms at the corner
        for (name, v) in [("atfc", -7.853982e-1), ("vmm", 7.071068e-1), ("vint", 2.90173e3), ("vrms", 3.72580e-1), ("fdiff", 9.470993e3), ("fc", 1e3), ("gain", 2f64.sqrt()), ("imag", -0.5), ("loss", 3.0103)] {
            assert!(close(of(&t[0], name), v, 2e-6), "{name}: {}", of(&t[0], name));
        }
        // no part named: the real part, as ngspice takes it, and a warning; in an expression that is refused
        let (t, w) = run("corner\nvin in 0 dc 1 ac 1\nr1 in out 1k\nc1 out 0 159.15494309189535n\n.ac dec 20 10 100k\n.meas ac vre find v(out) at=1k\n.meas ac bad max par('v(in)-v(out)')\n");
        assert!(close(of(&t[0], "vre"), 0.5, 1e-6) && of(&t[0], "bad").is_nan());
        assert!(w.iter().any(|w| w.contains("real parts") && w.contains("v(out)")) && w.iter().any(|w| w.contains("which part is meant")), "{w:?}");
        // S-parameters, by either way of asking: 6 dB between 50 ohm ports; and the noise of 1 kohm
        let pad = "pad\nV1 a 0 dc 0 portnum 1\nR1 a m 16.6667\nR2 m 0 66.6667\nR3 m b 16.6667\nV2 b 0 dc 0 portnum 2\n.meas sp loss max sdb(2,1)\n.meas sp raw find s21 at=1.5meg\n";
        let (t, _) = run(&format!("{pad}.sp lin 2 1meg 2meg\n"));
        assert!((of(&t[0], "loss") + 6.0206).abs() < 1e-3 && (of(&t[0], "raw") - 0.5).abs() < 1e-4, "{}", t[0].meta["measures"]);
        let sp = Request::Sp { ports: vec![], z0: 50.0, sweep: "lin".into(), points: 2, fstart: 1e6, fstop: 2e6, noise: false };
        let (t, _) = simulate(pad, &[sp], &ParseOptions::default()).unwrap();
        assert!((of(&t[0], "loss") + 6.0206).abs() < 1e-3);
        let (t, _) = run("noise\nV1 a 0 dc 0 ac 1\nR1 a b 1k\nR2 b 0 1k\n.noise v(b) v1 lin 11 1k 2k\n.meas noise total integ onoise\n.meas noise n max onoise(r1:thermal)\n");
        let sv = 4.0 * 1.380649e-23 * 300.15;
        assert!(close(of(&t[0], "total"), sv * 500.0 * 1e3, 1e-6) && close(of(&t[0], "n"), sv * 250.0, 1e-6), "{}", t[0].meta["measures"]);
    }

    #[test]
    fn swept_sources() {
        let bridge = "dc\nv1 a 0 0\nv2 b 0 1\nr1 a c 1k\nr2 b c 1k\nr3 c 0 1meg\n";
        // two sources: the crossings are counted on from one sweep to the next (ngspice 45.2: 1.40120, 0.401200, 2.498751, 0.9995002)
        let (t, w) = run(&format!("{bridge}.dc v1 0 2 0.1 v2 1 3 1\n.meas dc x1 when v(c)=1.2 rise=1\n.meas dc x2 when v(c)=1.2 rise=2\n.meas dc m1 max v(c)\n.meas dc a1 find v(c) at=1\n.meas dc av avg v(c)\n"));
        assert!(w.is_empty(), "{w:?}");
        for (name, v) in [("x1", 1.40120), ("x2", 0.401200), ("m1", 2.498751), ("a1", 0.9995002), ("av", 1.499250)] {
            assert!(close(of(&t[0], name), v, 1e-6), "{name}: {}", of(&t[0], name));
        }
        // a falling sweep (ngspice 45.2: 1.40120, -1.99900, 1.04031), and a window written from its end
        let (t, w) = run(&format!("{bridge}.dc v1 2 0 -0.1\n.meas dc x1 when v(c)=1.2 fall=1\n.meas dc i1 integ v(c)\n.meas dc r1 rms v(c)\n.meas dc a2 avg v(c) from=1.5 to=0.5\n"));
        assert!(w.is_empty(), "{w:?}");
        for (name, v) in [("x1", 1.40120), ("i1", -1.99900), ("r1", 1.04031), ("a2", 0.9995002)] {
            assert!(close(of(&t[0], name), v, 1e-5), "{name}: {}", of(&t[0], name));
        }
    }

    #[test]
    fn four_is_the_last_period_on_a_grid_of_200_points() {
        let (t, w) = run(&format!("{SINES}.four 1k v(1) v(2) sum=par('v(1)+v(2)')\n"));
        assert!(w.is_empty(), "{w:?}");
        let four = |k: usize| &t[0].meta["four"][k];
        assert_eq!((four(0)["name"].as_str(), four(1)["name"].as_str(), four(2)["name"].as_str()), (Some("v(1)"), Some("v(2)"), Some("sum")));
        assert!(close(four(0)["magnitude"][1].as_f64().unwrap(), 0.999996, 2e-6) && four(0)["thd"].as_f64().unwrap() < 1e-3);
        // `ngspice -b` 45.2 on this netlist: harmonics of v(2), a sine of 0.9 kHz seen over 1 ms
        let (magnitude, phase) = ([0.0387617, 1.23213, 0.142777, 0.0829926, 0.0595684, 0.0467339, 0.0385497, 0.0328502, 0.0286435, 0.0254072], [0.0, -163.54, -170.28, -172.0, -172.42, -172.32, -171.95, -171.43, -170.82, -170.14]);
        for h in 0..10 {
            let (m, p) = (four(1)["magnitude"][h].as_f64().unwrap(), four(1)["phase"][h].as_f64().unwrap());
            assert!((m - magnitude[h]).abs() < 1e-5 && (p - phase[h]).abs() < 0.02, "harmonic {h}: {m} {p}");
            assert_eq!(four(1)["frequency"][h].as_f64().unwrap(), 1e3 * h as f64);
        }
        assert!((four(1)["thd"].as_f64().unwrap() - 15.6192).abs() < 2e-3);
        assert!((four(1)["normalized_magnitude"][9].as_f64().unwrap() - 0.0206205).abs() < 1e-5 && (four(1)["normalized_phase"][9].as_f64().unwrap() + 6.598).abs() < 0.02);
        // shorter than a period: nothing is computed
        let (t, w) = run(&format!("{SINES}.four 100 v(1)\n"));
        assert!(t[0].meta["four"][0]["thd"].is_null() && w.iter().any(|w| w.contains("shorter than one period")), "{w:?}");
    }

    #[test]
    fn the_analysis_of_a_call_is_measured_too() {
        let net = "step\nV1 in 0 pulse(0 1 0.1m 1n 1n 1.5m 4m)\nR1 in out 1k\nC1 out 0 100n\n.tran 1u 3m 0 1u\n.measure tran trise TRIG v(out) VAL=0.1 RISE=1 TARG v(out) VAL=0.9 RISE=1\n.meas dc top max v(out)\n";
        let request = Request::Tran { tstep: 1e-6, tstop: 3e-3, tstart: 0.0, tmax: Some(1e-6), uic: false };
        let (t, w) = simulate(net, &[request], &ParseOptions::default()).unwrap();
        // RC ln 9
        assert!(w.is_empty() && close(of(&t[0], "trise"), 1e-4 * 9f64.ln(), 1e-4), "{} {w:?}", of(&t[0], "trise"));
        let (t, w) = simulate(net, &[Request::Op], &ParseOptions::default()).unwrap();
        assert!(w.is_empty() && t[0].meta.get("measures").is_none());
    }
}
