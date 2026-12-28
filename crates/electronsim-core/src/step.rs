//! `.step` lines and lists of temperatures: the analyses of a netlist run
//! once for every value of a parameter, of the temperature, of an element or
//! of a model.
//!
//! The forms are those of LTspice, PSpice and Xyce (ngspice has no `.step`):
//!
//! ```text
//! .step [param] name start stop increment
//! .step dec|oct [param] name start stop points
//! .step [param] name list value ...
//! ```
//!
//! where `name` is a parameter, `temp`, an element (`v1`, `r1`), a parameter
//! of an element (`m1:w`) or one of a model (`dmod:is`, or `d dmod(is)` with
//! the type of the model before it). `.temp a b c` is `.step temp list a b c`
//! (HSPICE). Several lines give every combination, the first line running
//! fastest, as in Xyce.
//!
//! The netlist is read again for every step, so that everything that depends
//! on the value follows it: other parameters, `.if` blocks, the measurements.

use crate::circuit::Circuit;
use crate::kept::on_own_threads;
use crate::parse::ParseOptions;
use crate::run::Table;
use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// What takes another value at every step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Target {
    Parameter(String),
    Temperature,
    /// The value of an element, or the parameter of an element or a model.
    Of { name: String, parameter: Option<String> },
}

impl Target {
    /// The name that the values have in the results: that of the parameter,
    /// `temp`, `r1`, `m1:w`.
    pub fn name(&self) -> String {
        match self {
            Target::Parameter(p) => p.clone(),
            Target::Temperature => "temp".into(),
            Target::Of { name, parameter: None } => name.clone(),
            Target::Of { name, parameter: Some(p) } => format!("{name}:{p}"),
        }
    }
}

/// One `.step` line, or a `.temp` line with several temperatures.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub target: Target,
    pub values: Vec<f64>,
}

/// A value that stands in place of the one in the netlist: that of an
/// element (`parameter` is `None`), or a parameter of an element or a model.
#[derive(Clone, Debug, PartialEq)]
pub struct Given {
    pub name: String,
    pub parameter: Option<String>,
    pub value: f64,
}

/// More steps than this are a mistake in the line, not a wish.
const MOST: f64 = 1e6;

/// The values of a `.step` line after the name: `start stop increment`, with
/// `per` the points per decade or octave in place of the increment.
fn range(start: f64, stop: f64, last: f64, per: Option<f64>) -> Result<Vec<f64>, String> {
    if !(start.is_finite() && stop.is_finite() && last.is_finite()) {
        return Err("a start, a stop or an increment without a value".into());
    }
    let count = |n: f64| if n < MOST { Ok(n as usize) } else { Err(format!("{n:.0} steps are asked for")) };
    match per {
        // (rounding must not lose the last value: a part in 1e9 of an increment counts as none)
        None => {
            if start == stop {
                return Ok(vec![start]);
            }
            if last == 0.0 {
                return Err("an increment of zero".into());
            }
            // (PSpice writes the increment without a sign when the values go down)
            let by = last.abs().copysign(stop - start);
            Ok((0..=count(((stop - start) / by + 1e-9).floor())?).map(|i| start + by * i as f64).collect())
        }
        Some(base) => {
            if !(start > 0.0 && stop > 0.0) {
                return Err("a start or a stop that is not positive in a logarithmic step".into());
            }
            if !(last >= 1.0 && last.fract() == 0.0) {
                return Err(format!("{last} points per decade or octave where a whole number from 1 is needed"));
            }
            let up = if stop < start { -1.0 } else { 1.0 };
            Ok((0..=count(((stop / start).log(base).abs() * last + 1e-9).floor())?).map(|i| start * base.powf(up * i as f64 / last)).collect())
        }
    }
}

/// What a name of a `.step` line is in the netlist.
pub(crate) enum Known {
    Element,
    Model,
    Parameter,
    Nothing,
}

/// The words of a `.step` line: how the values are spaced, whether `param`
/// stands before the name, the name, and the words after it.
struct Words {
    base: Option<f64>,
    param: bool,
    name: String,
    values: Vec<String>,
}

/// `2n2222(vaf)` as one word, `2n2222:vaf`.
fn joined(line: &str) -> String {
    let c: Vec<char> = line.chars().collect();
    let name = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | ':');
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < c.len() {
        if c[i] == '(' && i > 0 && name(c[i - 1])
            && let Some(close) = (i..c.len()).find(|k| c[*k] == ')')
            && close > i + 1
            && c[i + 1..close].iter().all(|x| name(*x))
        {
            out.push(':');
            out.extend(&c[i + 1..close]);
            i = close + 1;
            continue;
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

fn words(line: &str, tokens: fn(&str) -> Vec<String>) -> Option<Words> {
    let mut w: std::collections::VecDeque<String> = tokens(&joined(line)).into_iter().skip(1).collect();
    let (mut base, mut param) = (None, false);
    while w.len() > 2 {
        match w[0].as_str() {
            // (a name that is one of these words: its values follow)
            "lin" | "dec" | "oct" | "param" if w[1] == "list" || crate::expr::parse_number(&w[1]).is_some() => break,
            "lin" => {}
            "dec" => base = Some(10.0),
            "oct" => base = Some(2.0),
            "param" => param = true,
            // the type of a model before the name of the model and its parameter
            _ if !w[0].contains(':') && w[1].contains(':') => {}
            _ => break,
        }
        w.pop_front();
    }
    let name = w.pop_front()?;
    Some(Words { base, param, name, values: w.into() })
}

/// The parameter that a line `.step param name ...` steps, and the first of
/// its values: LTspice needs no `.param` line beside it.
pub(crate) fn parameter(line: &str, tokens: fn(&str) -> Vec<String>) -> Option<(String, String)> {
    let w = words(line, tokens).filter(|w| w.param)?;
    let first = w.values.iter().find(|v| *v != "list")?.clone();
    Some((w.name, first))
}

/// Read a `.step` line. `known` says what a name is in the netlist, `value`
/// evaluates a number or an expression. The second kind of error is a form
/// that is not supported: the line is skipped with a warning.
pub(crate) fn read(line: &str, tokens: fn(&str) -> Vec<String>, known: &dyn Fn(&str) -> Known, value: &mut dyn FnMut(&str) -> Result<f64>) -> Result<Result<Step, String>> {
    if tokens(line).get(1).is_some_and(|w| w == "data") {
        return Ok(Err("a step over the rows of a .data table is not supported".into()));
    }
    let form = ".step takes [param] name start stop increment, dec|oct [param] name start stop points, or [param] name list value ...";
    let w = words(line, tokens).ok_or_else(|| anyhow!("{line}: {form}"))?;
    let is_parameter = matches!(known(&w.name), Known::Parameter);
    let target = if matches!(w.name.as_str(), "temp" | "temper") && !(w.param && is_parameter) {
        Target::Temperature
    } else if w.param {
        Target::Parameter(w.name)
    } else {
        // `x1:r1:r` is the parameter r of the element r1 in x1, whose name is x1.r1
        let whole = w.name.replace(':', ".");
        let split = w.name.rsplit_once(':').map(|(a, p)| (a.replace(':', "."), p.to_string()));
        match (known(&whole), split) {
            (Known::Element, _) => Target::Of { name: whole, parameter: None },
            (Known::Parameter, _) => Target::Parameter(whole),
            (_, Some((name, p))) if matches!(known(&name), Known::Element | Known::Model) => Target::Of { name, parameter: Some(p) },
            (Known::Model, _) => bail!("{line}: {} is a model: name its parameter too, as in {}(is)", w.name, w.name),
            _ => bail!("{line}: {:?} is neither a parameter, an element nor the parameter of a model of this netlist", w.name),
        }
    };
    // the value of an element, by its first letter
    let target = match target {
        Target::Of { name, parameter } if matches!(known(&name), Known::Element) => {
            let kind = name.rsplit('.').next().and_then(|n| n.chars().next()).unwrap_or(' ');
            let own = parameter.as_deref().is_none_or(|p| match kind {
                'r' | 'c' | 'l' => p == "value" || p.chars().eq([kind]),
                'v' => matches!(p, "dc" | "dcv0"),
                'i' => matches!(p, "dc" | "dci0"),
                _ => false,
            });
            match kind {
                'r' | 'c' | 'l' | 'v' | 'i' if own => Target::Of { name, parameter: None },
                'v' | 'i' => return Ok(Err(format!("of a source, only the DC value can be stepped, not {:?}", parameter.unwrap_or_default()))),
                'b' | 'e' | 'f' | 'g' | 'h' | 'k' => return Ok(Err(format!("{name} cannot be stepped itself (write its value with a parameter and step that)"))),
                _ if parameter.is_none() => bail!("{line}: {name} has no value of its own: name the parameter, as in {name}:w"),
                _ => Target::Of { name, parameter },
            }
        }
        other => other,
    };
    let values = if w.values.first().is_some_and(|x| x == "list") {
        w.values[1..].iter().map(|x| value(x)).collect::<Result<Vec<f64>>>()?
    } else {
        let [a, b, c] = w.values.as_slice() else { bail!("{line}: {form}") };
        range(value(a)?, value(b)?, value(c)?, w.base).map_err(|e| anyhow!("{line}: {e}"))?
    };
    if values.is_empty() {
        bail!("{line}: {form}");
    }
    checked(line, Step { target, values }).map(Ok)
}

/// The step without temperatures below absolute zero or values that are none.
pub(crate) fn checked(line: &str, step: Step) -> Result<Step> {
    for v in &step.values {
        if !v.is_finite() {
            bail!("{line}: one of the values is {v}");
        }
        if step.target == Target::Temperature && *v <= -273.15 {
            bail!("{line}: the temperature {v} C is not above absolute zero (-273.15 C)");
        }
    }
    Ok(step)
}

/// Every combination of the values of the steps, the first step running
/// fastest.
fn combinations(steps: &[Step]) -> Result<Vec<Vec<f64>>> {
    let all = steps.iter().map(|s| s.values.len() as f64).product::<f64>();
    if all >= MOST {
        bail!("the .step lines ask for {all:.0} runs of the netlist");
    }
    Ok((0..all as usize)
        .map(|k| {
            let mut left = k;
            steps
                .iter()
                .map(|s| {
                    let v = s.values[left % s.values.len()];
                    left /= s.values.len();
                    v
                })
                .collect()
        })
        .collect())
}

/// The options that read the netlist with the values of one step.
fn at(opts: &ParseOptions, steps: &[Step], values: &[f64]) -> ParseOptions {
    let mut o = opts.clone();
    for (s, v) in steps.iter().zip(values) {
        match &s.target {
            Target::Parameter(p) => {
                o.overrides.insert(p.clone(), *v);
            }
            Target::Temperature => o.temp = Some(*v),
            Target::Of { name, parameter } => o.given.push(Given { name: name.clone(), parameter: parameter.clone(), value: *v }),
        }
    }
    o
}

/// The values of one step, for a message: `r = 2000, temp = 125`.
pub fn text(names: &[String], values: &[f64]) -> String {
    let number = |v: f64| if v == 0.0 || (1e-3..1e6).contains(&v.abs()) { format!("{v}") } else { format!("{v:e}") };
    names.iter().zip(values).map(|(n, v)| format!("{n} = {}", number(*v))).collect::<Vec<_>>().join(", ")
}

/// The values that a table belongs to (`meta["step"]`), empty when the
/// netlist has no step.
pub fn of(t: &Table) -> Vec<(String, f64)> {
    t.meta["step"].as_array().map(|a| a.iter().filter_map(|x| Some((x["name"].as_str()?.to_string(), x["value"].as_f64()?))).collect()).unwrap_or_default()
}

/// The tables of a run of the netlist and its warnings.
type Ran = Result<(Vec<Table>, Vec<String>)>;

/// Run `one` for every step of the circuit, on the threads of the machine
/// unless `serial`. The tables come in the order of the steps, each with its
/// values under `meta["step"]`; a warning of some of the steps only says of
/// which.
pub(crate) fn run(ckt: &Circuit, opts: &ParseOptions, serial: bool, one: &(dyn Fn(&ParseOptions) -> Ran + Sync)) -> Ran {
    let steps = &ckt.steps;
    let all = combinations(steps)?;
    let names: Vec<String> = steps.iter().map(|s| s.target.name()).collect();
    let run = |values: &Vec<f64>| one(&at(opts, steps, values)).map_err(|e| anyhow!("at the step {}: {e:#}", text(&names, values)));
    let done: Vec<Ran> = if serial { all.iter().map(run).collect() } else { on_own_threads(|| all.par_iter().map(run).collect()) };
    let mut tables = vec![];
    // each warning once, with the steps that gave it
    let mut said: Vec<(String, Vec<usize>)> = vec![];
    for (k, (result, values)) in done.into_iter().zip(&all).enumerate() {
        let (mut t, warnings) = result?;
        let step: Vec<Value> = names.iter().zip(values).map(|(n, v)| json!({"name": n, "value": v})).collect();
        for t in &mut t {
            t.meta["step"] = Value::Array(step.clone());
        }
        tables.extend(t);
        for w in warnings {
            match said.iter_mut().find(|(text, _)| *text == w) {
                Some((_, at)) if at.last() == Some(&k) => {}
                Some((_, at)) => at.push(k),
                None => said.push((w, vec![k])),
            }
        }
    }
    let warnings = said
        .into_iter()
        .map(|(w, at)| {
            if at.len() == all.len() {
                return w;
            }
            let first = text(&names, &all[at[0]]);
            match at.len() {
                1 => format!("at the step {first}: {w}"),
                n => format!("at {n} of the {} steps, the first {first}: {w}", all.len()),
            }
        })
        .collect();
    Ok((tables, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::{parse, parse_with};
    use crate::run::{Request, simulate};

    fn run(net: &str) -> (Vec<Table>, Vec<String>) {
        simulate(net, &[], &ParseOptions::default()).unwrap_or_else(|e| panic!("{net}: {e:#}"))
    }
    /// A signal at the first point of every table.
    fn first(tables: &[Table], name: &str) -> Vec<f64> {
        tables.iter().map(|t| t.signal(name).unwrap()[0]).collect()
    }
    fn close(a: &[f64], b: &[f64], rel: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= rel * b.abs())
    }
    fn values(line: &str) -> Vec<f64> {
        let c = parse(&format!("t\n.param x=7\nV1 a 0 1\nR1 a 0 1k\n{line}\n")).unwrap_or_else(|e| panic!("{line}: {e:#}"));
        assert_eq!((c.steps.len(), c.warnings.len()), (1, 0), "{line}: {:?} {:?}", c.steps, c.warnings);
        c.steps[0].values.clone()
    }

    #[test]
    fn the_values_of_a_step_line() {
        for (line, want) in [
            // LTspice and PSpice, with `param`; Xyce, without
            (".step param x 1 5 1", vec![1.0, 2.0, 3.0, 4.0, 5.0]),
            (".step x 1 5 1.5", vec![1.0, 2.5, 4.0]),
            (".STEP LIN x 0 1 0.1", (0..11).map(|i| 0.1 * i as f64).collect()),
            (".step param x list 1k 5 {2*3}", vec![1e3, 5.0, 6.0]),
            (".step x list 4", vec![4.0]),
            (".step dec param x 1 100 2", vec![1.0, 10f64.sqrt(), 10.0, 1000f64.sqrt(), 100.0]),
            (".step param dec x 1 100 1", vec![1.0, 10.0, 100.0]),
            (".step oct x 1 5 1", vec![1.0, 2.0, 4.0]),
            // down, the increment with and without its sign
            (".step x 5 1 -2", vec![5.0, 3.0, 1.0]),
            (".step x 5 1 2", vec![5.0, 3.0, 1.0]),
            (".step temp 37 37 1", vec![37.0]),
            (".step v1 0 1 0.5", vec![0.0, 0.5, 1.0]),
            (".temp -40 25 125", vec![-40.0, 25.0, 125.0]),
        ] {
            let got = values(line);
            assert!(got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-12 * b.abs().max(1.0)), "{line}: {got:?}");
        }
        // one temperature is no step
        assert!(parse("t\nV1 a 0 1\nR1 a 0 1k\n.temp 50\n").unwrap().steps.is_empty());
    }

    #[test]
    fn a_line_that_is_wrong_is_an_error_and_one_that_is_not_supported_a_warning() {
        let read = |line: &str| parse(&format!("t\n.param x=7\nV1 a 0 1\nR1 a 0 1k\nE1 b 0 a 0 2\nD1 b 0 dm\n.model dm d is=1e-14\n{line}\n"));
        for (line, what) in [
            (".step param x 1 5", "start stop increment"),
            (".step param x 1 5 0", "increment of zero"),
            (".step param x list", "start stop increment"),
            (".step nosuch 1 2 1", "neither a parameter"),
            (".step dec x 0 10 5", "not positive"),
            (".step dm 1 2 1", "name its parameter"),
            (".step d1 1 2 1", "name the parameter"),
            (".step x 0 1 1e-9", "steps are asked for"),
            (".step temp -300 0 100", "absolute zero"),
            (".temp 25 -300", "absolute zero"),
        ] {
            let e = read(line).unwrap_err().to_string();
            assert!(e.starts_with("line 8: ") && e.contains(what), "{line}: {e}");
        }
        for line in [".step data=table", ".step v1:freq 1 2 1", ".step e1 1 2 1"] {
            let c = read(line).unwrap();
            assert!(c.steps.is_empty() && c.warnings.len() == 1 && c.warnings[0].starts_with("line 8: ") && c.warnings[0].contains("skipped"), "{line}: {:?}", c.warnings);
        }
        // a second line for the same quantity
        let c = read(".step x 1 2 1\n.step param x 4 5 1").unwrap();
        assert!(c.steps.len() == 1 && c.warnings.len() == 1 && c.warnings[0].contains("already steps x"), "{:?}", c.warnings);
        // a run that fails says at which step
        let e = simulate("t\nV1 a 0 1\nR1 a 0 {r}\n.step param r 2 0 1\n", &[], &ParseOptions::default()).unwrap_err().to_string();
        assert!(e.contains("at the step r = 0: ") && e.contains("0 ohm"), "{e}");
    }

    /// The analyses once per value, each with the value it belongs to: the
    /// time constant and the divider of an RC circuit against its solution.
    #[test]
    fn the_analyses_are_run_for_every_value() {
        let net = "rc\n.param r=1k c=100n\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in out {r}\nC1 out 0 {c}\nR2 out 0 1meg\n.op\n.tran 1u 2m\n.measure tran t50 when v(out)=0.5\n.step param r list 1k 2k 4k\n";
        let (t, w) = run(net);
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(t.iter().map(|t| t.kind.as_str()).collect::<Vec<_>>(), ["op", "tran", "op", "tran", "op", "tran"]);
        assert_eq!(t.iter().map(of).collect::<Vec<_>>(), [1e3, 1e3, 2e3, 2e3, 4e3, 4e3].map(|r| vec![("r".to_string(), r)]));
        for t in t.iter().filter(|t| t.kind == "tran") {
            let r = of(t)[0].1;
            // v = v0 (1 - exp(-t / tau)), v0 = R2 / (R1 + R2), tau = C (R1 || R2)
            let (v0, tau) = (1e6 / (1e6 + r), 1e-7 * r * 1e6 / (r + 1e6));
            let want = -tau * (1.0f64 - 0.5 / v0).ln();
            let got = t.meta["measures"][0]["value"].as_f64().unwrap();
            assert!((got / want - 1.0).abs() < 2e-3, "r = {r}: {got} against {want}");
        }
        // one analysis on its own has the values outside the steps
        let (one, _) = simulate(net, &[Request::Op], &ParseOptions::default()).unwrap();
        assert!(one.len() == 1 && of(&one[0]).is_empty());
        // without an analysis, the operating point
        let (t, _) = run("t\nV1 a 0 6\nR1 a b 1k\nR2 b 0 {r}\n.step param r 1k 2k 1k\n");
        assert!(t.iter().all(|t| t.kind == "op") && close(&first(&t, "v(b)"), &[3.0, 4.0], 1e-9));
        // that netlist defines no parameter r: outside the steps it has the first value (LTspice needs no .param line)
        let (one, w) = simulate("t\nV1 a 0 6\nR1 a b 1k\nR2 b 0 {r}\n.step param r 2k 5k 1k\n", &[Request::Op], &ParseOptions::default()).unwrap();
        assert!(w.is_empty() && close(&first(&one, "v(b)"), &[4.0], 1e-9), "{w:?}");
    }

    /// Several lines: every combination, the first line running fastest (the
    /// order of Xyce).
    #[test]
    fn several_steps_give_every_combination() {
        let (t, _) = run("t\n.param g=1\nI1 0 a {i}\nR1 a 0 1k tc1=0.01\n.op\n.step param i list 1m 2m 3m\n.temp 27 127\n");
        assert_eq!(t.iter().map(of).collect::<Vec<_>>(), [(1e-3, 27.0), (2e-3, 27.0), (3e-3, 27.0), (1e-3, 127.0), (2e-3, 127.0), (3e-3, 127.0)].map(|(i, t)| vec![("i".to_string(), i), ("temp".to_string(), t)]));
        assert!(close(&first(&t, "v(a)"), &[1.0, 2.0, 3.0, 2.0, 4.0, 6.0], 1e-9), "{:?}", first(&t, "v(a)"));
    }

    /// The temperature reaches the devices, the expressions with `temper`
    /// and the measurements.
    #[test]
    fn the_temperature_is_stepped() {
        for line in [".temp 27 77 127", ".step temp 27 127 50", ".step temp list 27 77 127", ".step param temp 27 127 50"] {
            let (t, w) = run(&format!("t\n.param r={{1k*(1+0.02*(temper-27))}} hot={{temper>100}}\nI1 0 a 1m\nR1 a 0 {{r}}\nI2 0 b 1m\n.if (hot)\nR2 b 0 5k\n.else\nR2 b 0 1k tc1=0.01\n.endif\n.dc I1 1m 1m 1m\n.measure dc top max par('v(a)*temper')\n{line}\n"));
            assert!(w.is_empty(), "{line}: {w:?}");
            assert!(close(&first(&t, "v(a)"), &[1.0, 2.0, 3.0], 1e-9) && close(&first(&t, "v(b)"), &[1.0, 1.5, 5.0], 1e-9), "{line}: {:?} {:?}", first(&t, "v(a)"), first(&t, "v(b)"));
            let top: Vec<f64> = t.iter().map(|t| t.meta["measures"][0]["value"].as_f64().unwrap()).collect();
            assert!(close(&top, &[27.0, 154.0, 381.0], 1e-9), "{line}: {top:?}");
        }
        // the temperature that the caller asks for stands before that of the netlist
        for line in ["", ".temp 50", ".options temp=50", ".temp 1 2 3"] {
            let c = parse_with(&format!("t\nV1 a 0 1\nR1 a 0 {{temper}}\n{line}\n"), &ParseOptions { temp: Some(80.0), ..Default::default() }).unwrap();
            assert!(c.options.temp == 80.0 && matches!(c.devices[1].kind, crate::circuit::Kind::Resistor { r: 80.0, .. }), "{line}");
        }
    }

    /// The value of an element, a parameter of an element, one of a model
    /// (in the forms of LTspice, PSpice and Xyce), against closed forms.
    #[test]
    fn elements_and_models_are_stepped() {
        let divider = |line: &str| {
            let (t, w) = run(&format!("t\nV1 a 0 dc 6 ac 1\nR1 a b 1k\nR2 b 0 1k m=2\nI1 0 b 0 m=2\nXs b s sub\n.subckt sub p n\nR1 p n 1k\nR2 n 0 1k\n.ends\n.model rm r (rsh=100)\nR3 a c rm l=10u w=1u\nR4 c 0 1k\n{line}\n"));
            assert!(w.is_empty(), "{line}: {w:?}");
            t
        };
        let parallel = |r: &[f64]| 1.0 / r.iter().map(|r| 1.0 / r).sum::<f64>();
        for line in [".step V1 3 6 3", ".step V1:DCV0 3 6 3"] {
            let load = parallel(&[500.0, 2e3]);
            assert!(close(&first(&divider(line), "v(b)"), &[3.0 * load / (1e3 + load), 6.0 * load / (1e3 + load)], 1e-9), "{line}");
        }
        // (two current sources in parallel, two resistors in parallel: the value is that of one)
        let b = parallel(&[1e3, 500.0, 2e3]);
        assert!(close(&first(&divider(".step I1 0 1m 1m"), "v(b)"), &[6e-3 * b, 8e-3 * b], 1e-9));
        for line in [".step R2 1k 2k 1k", ".step R2:R list 1k 2k"] {
            let v = |r: f64| 6.0 * parallel(&[r / 2.0, 2e3]) / (1e3 + parallel(&[r / 2.0, 2e3]));
            assert!(close(&first(&divider(line), "v(b)"), &[v(1e3), v(2e3)], 1e-9), "{line}");
        }
        // an element inside a subcircuit, by its name here and as Xyce writes it
        for line in [".step xs.r2 1k 3k 2k", ".step XS:R2 1k 3k 2k", ".step XS:R2:R 1k 3k 2k"] {
            let t = divider(line);
            let ratio: Vec<f64> = t.iter().map(|t| t.signal("v(s)").unwrap()[0] / t.signal("v(b)").unwrap()[0]).collect();
            assert!(close(&ratio, &[0.5, 0.75], 1e-9) && of(&t[0])[0].0 == "xs.r2", "{line}: {ratio:?}");
        }
        // the sheet resistance of a model: 10 squares; the length of the resistor on its line
        for line in [".step res rm(rsh) 100 300 200", ".step rm:rsh 100 300 200", ".step r rm(rsh) list 100 300"] {
            assert!(close(&first(&divider(line), "v(c)"), &[3.0, 1.5], 1e-9), "{line}");
        }
        assert!(close(&first(&divider(".step r3:l 10u 30u 20u"), "v(c)"), &[3.0, 1.5], 1e-9));
        assert!(close(&first(&divider(".step r4:tc1 list 0 1m"), "v(c)"), &[3.0, 3.0], 1e-9));
        // a forward diode: the saturation current of its model, and its area with and without a name
        let vt = crate::models::thermal_voltage(27.0);
        for (device, line) in [("D1 a 0 dm", ".step d dm(is) 1e-15 1e-14 9e-15"), ("D1 a 0 dm 2", ".step d1:area 1 10 9"), ("D1 a 0 dm area=2", ".step d1:area 1 10 9"), ("D1 a 0 dm", ".step d1:area 1 10 9")] {
            let (t, w) = run(&format!("t\nV1 a 0 0.6\n{device}\n.model dm d (is=1e-15)\n.options gmin=1e-20\n{line}\n"));
            let i = 1e-15 * ((0.6 / vt).exp() - 1.0);
            assert!(w.is_empty() && close(&first(&t, "i(v1)"), &[-i, -10.0 * i], 1e-6), "{device}, {line}: {:?} {w:?}", first(&t, "i(v1)"));
        }
        // a source with a waveform keeps it
        let (_, w) = run("t\nV1 a 0 dc 1 pulse(0 1 0 1n 1n 1u 2u)\nR1 a 0 1k\n.op\n.step v1 1 2 1\n");
        assert!(w.len() == 1 && w[0].contains("has a waveform"), "{w:?}");
    }

    /// A warning that every step gives comes once; one of some steps says of which.
    #[test]
    fn a_warning_names_its_steps() {
        let (_, w) = run("t\nV1 a 0 1\nR1 a 0 1k\n.option acct\n.dc v1 0 {x} 1\n.measure dc at2 find i(v1) at=2\n.step param x list 1 2 3 1.5\n");
        assert_eq!(w.len(), 2, "{w:?}");
        assert_eq!(w[0], "line 4: option acct is not used");
        assert!(w[1].starts_with("at 2 of the 4 steps, the first x = 1: ") && w[1].contains("at2"), "{w:?}");
    }
}
