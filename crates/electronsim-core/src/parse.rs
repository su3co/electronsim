//! The netlist reader: SPICE syntax to a [`Circuit`].
//!
//! Elements `R C L K V I E G F H B T D Q M S X`, `.model`, `.subckt`
//! (nested, with parameters), `.param`, `.func`, `.include`, `.lib`,
//! `.if/.elseif/.else/.endif`, `.global`, `.temp`, `.options`, `.ic`,
//! `.nodeset`, the analyses `.op .dc .ac .tran .noise .tf .pz .sp`, and
//! `.print/.plot/.save/.probe`, `.measure` and `.four` (see
//! [`crate::measure`]), and `.step` (see [`crate::step`]). The first line is the title, as in every SPICE.
//! Expressions go in braces or quotes.
//!
//! Compact models compiled from Verilog-A: `.osdi FILE` (or `pre_osdi FILE`
//! in a `.control` block, as ngspice takes it) loads an OSDI library, a
//! `.model` names one of its modules as its type, and an `N` element is a
//! device of such a model. A `.model` card of a transistor type and of a
//! level that is not built in (`nmos level=54`) on an `M` or `Q` element
//! is a model of the loaded module that the table of levels names for it
//! (`.osdi_level` adds rows); a model given in bins (`name.1`, `name.2`,
//! ... with `lmin lmax wmin wmax`) is taken by the length and width of
//! the device.
//!
//! Sources given by a formula: `B` elements (`V = ...`, `I = ...`, and
//! `Q = ...` for a nonlinear charge), `E` and `G` sources with
//! `value = {...}` (`vol =`, `cur =`), with `POLY(n)` and with
//! `TABLE {...} = (x, y) ...`, and `F` and `H` sources with `POLY(n)`.

use crate::behav::{self, BVar, Funcs, Program, VarText};
use crate::circuit::*;
use crate::expr::{Rng, Scope, UnknownName, unwrapped, value, value_any};
use crate::osdi;
use crate::models::cryo_ekv::Card;
use crate::step::{Given, Known, Step, Target};
use anyhow::{Context, Result, anyhow, bail};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// How a netlist is read.
#[derive(Clone, Debug, Default)]
pub struct ParseOptions {
    /// Folder that `.include` and `.lib` paths are relative to.
    pub base_dir: Option<PathBuf>,
    /// Parameter values that replace those of `.param` lines.
    pub overrides: HashMap<String, f64>,
    /// Seed of the statistical functions (`gauss`, `agauss`, `unif`,
    /// `aunif`); without it they return their nominal values.
    pub seed: Option<u64>,
    /// OSDI libraries (compact models compiled from Verilog-A) to load
    /// besides those the netlist names with `.osdi`.
    pub osdi: Vec<PathBuf>,
    /// The first line of the text is a title the caller put in front of a
    /// text that has none: the line numbers of messages count the lines
    /// after it.
    pub added_title: bool,
    /// The circuit temperature (degrees C) in place of the one that `.temp`
    /// or `.options temp=` asks for.
    pub temp: Option<f64>,
    /// Values in place of those of elements and models of the netlist.
    pub given: Vec<crate::step::Given>,
}

/// A logical line of a netlist (comments removed, continuation lines
/// joined, lower case) and where it is written.
#[derive(Clone, Debug)]
struct Line {
    text: String,
    /// The file: an index into the files of the [`Deck`] (0: the netlist itself).
    file: u32,
    /// Its first line in that file, counted from 1.
    no: u32,
}

impl std::ops::Deref for Line {
    type Target = str;
    fn deref(&self) -> &str {
        &self.text
    }
}

impl std::fmt::Display for Line {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

#[derive(Clone, Debug)]
struct Subckt {
    ports: Vec<String>,
    /// default parameters, in order (name, raw value)
    params: Vec<(String, String)>,
    lines: Vec<Line>,
    /// where the `.subckt` line is: (file, line number)
    at: (u32, u32),
}

#[derive(Clone, Debug)]
struct RawModel {
    card: Option<std::sync::Arc<Card>>,
    kind: String,
    params: Vec<(String, String)>,
    /// what is wrong with the parameters of a card that no built-in model reads: said when a compiled model
    /// would take the card, while an element without one is refused for the type or the level of the card
    flaw: Option<String>,
    /// where the `.model` line is: (file, line number)
    at: (u32, u32),
}

/// The definitions of one block: the netlist itself, or the body of one
/// subcircuit instance. A name is looked up in the block being read, then
/// in the block that holds the definition of its subcircuit, and so on
/// outwards: a model or a subcircuit defined inside a subcircuit is local
/// to it.
#[derive(Default)]
struct Block {
    models: HashMap<String, RawModel>,
    subckts: HashMap<String, std::rc::Rc<Subckt>>,
    /// The block that holds the definition of this block's subcircuit.
    outer: Option<usize>,
    /// The functions (`.func`) the block sees: its own and those around it.
    funcs: std::sync::Arc<Funcs>,
    /// The parameters of the block, kept when it places subcircuits: the
    /// expressions of its models are evaluated with them wherever the
    /// models are used.
    params: Option<HashMap<String, f64>>,
}

struct Ctx {
    circuit: Circuit,
    /// The blocks being read, innermost last; the first is the netlist itself.
    blocks: Vec<Block>,
    /// The block being read.
    block: usize,
    globals: HashSet<String>,
    /// controlled sources and couplings to resolve by name at the end:
    /// (device index, referenced name, prefix it was used under, how many
    /// times the block of the device stands in parallel)
    pending: Vec<(usize, String, String, f64)>,
    rng: Option<Rng>,
    /// currents named in formulas: (name under the instance's prefix, name as written)
    pending_cur: Vec<(String, String)>,
    /// folder that file names are relative to
    base: PathBuf,
    /// modules of the loaded OSDI libraries, by lower-case name
    osdi: HashMap<String, osdi::Module>,
    /// the compiled modules that stand for model cards of levels that are not built in
    levels: Vec<osdi::Level>,
    /// `.options wnflag=1`: the bin of a model is chosen by the width of one finger, `w / nf`
    wnflag: bool,
    /// the files of the netlist, for messages (the first is the netlist itself)
    files: Vec<String>,
    /// the line being read: (file, line number)
    here: (u32, u32),
    /// the elements and subcircuit instances read so far, by their full name, with their line
    names: HashMap<String, (u32, u32)>,
    /// `.options scale`: the unit of the lengths written on element lines
    scale: f64,
    /// parameters and words that an element does not take: (first letter of the element, the word, the
    /// warning about its first line, how many more lines have it)
    unused: Vec<(char, String, usize, usize)>,
    /// how many times the block being read stands in parallel: the product
    /// of the `m` of the subcircuit instances around it
    mult: f64,
    /// formula sources placed in a block that stands several times in
    /// parallel: (device index, that number)
    multiplied: Vec<(usize, f64)>,
    /// the circuit temperature that stands in place of the one of the netlist
    temp: Option<f64>,
    /// values that stand in place of those of elements and models, and whether each has found its place
    given: Vec<(Given, bool)>,
}

impl Ctx {
    /// Where the line being read stands: `line 12`, or `models.lib, line 12`.
    fn place(&self) -> String {
        place(&self.files, self.here.0, self.here.1)
    }
    /// The value that the element of that full name is given in place of the one on its line.
    fn value_given(&mut self, name: &str) -> Option<f64> {
        self.given.iter_mut().find(|(g, _)| g.parameter.is_none() && g.name == name).map(|(g, used)| {
            *used = true;
            g.value
        })
    }
    /// The parameters that an element line, or a model of the netlist, is given in place of its own.
    fn parameters_given(&mut self, name: &str) -> Vec<(String, f64)> {
        self.given.iter_mut().filter(|(g, _)| g.name == name).filter_map(|(g, used)| {
            let p = g.parameter.clone()?;
            *used = true;
            Some((p, g.value))
        }).collect()
    }
    /// The model `name` as the block being read sees it, and the block that defines it.
    fn find_model(&self, name: &str) -> Option<(usize, &RawModel)> {
        let mut at = Some(self.block);
        while let Some(b) = at {
            if let Some(m) = self.blocks[b].models.get(name) {
                return Some((b, m));
            }
            at = self.blocks[b].outer;
        }
        None
    }
    /// The subcircuit `name` as the block being read sees it, and the block that defines it.
    fn find_subckt(&self, name: &str) -> Option<(usize, std::rc::Rc<Subckt>)> {
        let mut at = Some(self.block);
        while let Some(b) = at {
            if let Some(s) = self.blocks[b].subckts.get(name) {
                return Some((b, s.clone()));
            }
            at = self.blocks[b].outer;
        }
        None
    }
    /// A warning about the line being read, once.
    fn warn(&mut self, message: impl std::fmt::Display) {
        let w = format!("{}: {message}", self.place());
        if !self.circuit.warnings.contains(&w) {
            self.circuit.warnings.push(w);
        }
    }
    /// Keep the subcircuit `name` in the block `block`. Of two definitions
    /// of one name in a block the first stands, as in ngspice, and a warning says so.
    fn add_subckt(&mut self, block: usize, name: String, sub: Subckt) {
        match self.blocks[block].subckts.get(&name) {
            Some(first) => {
                let (first, second) = (place(&self.files, first.at.0, first.at.1), place(&self.files, sub.at.0, sub.at.1));
                let w = format!("{second}: the subcircuit {name} is defined a second time; this definition is not used, the first one is ({first}), as in ngspice");
                if !self.circuit.warnings.contains(&w) {
                    self.circuit.warnings.push(w);
                }
            }
            None => {
                self.blocks[block].subckts.insert(name, std::rc::Rc::new(sub));
            }
        }
    }
    /// A parameter (`is_pair`) or a word of the line of the element `name`
    /// that this kind of element does not take: a warning at the first line
    /// that has it, which says at the end how many more lines have it.
    fn not_used(&mut self, kind: char, word: &str, name: &str, is_pair: bool) {
        if let Some(u) = self.unused.iter_mut().find(|u| u.0 == kind && u.1 == word) {
            u.3 += 1;
            return;
        }
        let element = match kind {
            'r' => "a resistor",
            'c' => "a capacitor",
            'l' => "an inductor",
            't' => "a transmission line",
            'o' => "a lossy line",
            'p' => "coupled lines",
            'd' => "a diode",
            'q' => "a bipolar transistor",
            'm' => "a MOSFET",
            's' | 'w' => "a switch",
            'j' => "a JFET",
            'z' => "a MESFET",
            'e' | 'g' | 'f' | 'h' => "a controlled source",
            'y' => "an S-parameter block",
            _ => "this element",
        };
        let what = if is_pair { format!("the parameter {word}") } else { format!("the word {word:?}") };
        self.circuit.warnings.push(format!("{}: {name}: {what} is not known for {element} and is not used", self.place()));
        self.unused.push((kind, word.to_string(), self.circuit.warnings.len() - 1, 0));
    }
    /// The remarks of the expression evaluator (a number that another
    /// dialect reads otherwise) as warnings; those without a place are about
    /// the line being read.
    fn take_notes(&mut self, scope: &Scope) {
        scope.notes.stamp(self.here.0, self.here.1);
        for ((file, no), note) in scope.notes.take().into_iter().filter_map(|(at, n)| at.map(|at| (at, n))) {
            self.circuit.warnings.push(format!("{}: {note}", place(&self.files, file, no)));
        }
    }
    /// Load an OSDI library and make its modules known as model types.
    fn load_osdi(&mut self, file: &str) -> Result<()> {
        let file = file.trim().trim_matches(|c| c == '"' || c == '\'');
        let path = if Path::new(file).is_absolute() { PathBuf::from(file) } else { self.base.join(file) };
        for m in osdi::load(&path)?.modules() {
            self.osdi.insert(m.name().to_ascii_lowercase(), m);
        }
        Ok(())
    }
}

/// The text of a condition with every single `=` written as `==`: `.if (a = 2)` compares, as in ngspice.
fn compared(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 1);
    for (i, &x) in c.iter().enumerate() {
        out.push(x);
        if x == '=' && c.get(i + 1) != Some(&'=') && (i == 0 || !matches!(c[i - 1], '=' | '!' | '<' | '>')) {
            out.push('=');
        }
    }
    out
}

/// The lines of a block that its conditions keep: `.if (expr)`,
/// `.elseif (expr)`, `.else`, `.endif`, nested. The parameters defined
/// outside the conditions are resolved first (`overrides` replace them),
/// then those inside the branches that are kept.
///
/// `here` is left at the line that was being read when an error is returned
/// (its file number and line).
fn active_lines(lines: &[Line], scope: &mut Scope, overrides: &HashMap<String, f64>, here: &mut (u32, u32)) -> Result<Vec<Line>> {
    let cond = |l: &str| l.starts_with(".if") || l.starts_with(".elseif") || l.starts_with(".else") || l.starts_with(".endif");
    if !lines.iter().any(|l| cond(l)) {
        resolve_params(lines, scope, overrides, here)?;
        return Ok(lines.to_vec());
    }
    // parameters outside every condition, and outside nested subcircuits
    let (mut depth, mut sub) = (0usize, 0usize);
    let mut outer = vec![];
    for l in lines {
        *here = (l.file, l.no);
        if l.starts_with(".subckt") {
            sub += 1;
        } else if l.starts_with(".ends") {
            sub = sub.saturating_sub(1);
        } else if sub == 0 && l.starts_with(".if") {
            depth += 1;
        } else if sub == 0 && l.starts_with(".endif") {
            depth = depth.checked_sub(1).ok_or_else(|| anyhow!(".endif without .if"))?;
        } else if sub == 0 && depth == 0 && l.starts_with(".param") {
            outer.push(l.clone());
        }
    }
    if depth != 0 {
        bail!(".if without .endif");
    }
    resolve_params(&outer, scope, overrides, here)?;
    // one entry per open .if: (this branch is kept, a branch was already kept, the enclosing block is kept)
    let mut stack: Vec<(bool, bool, bool)> = vec![];
    let mut out = vec![];
    let mut sub = 0usize;
    for l in lines {
        let live = stack.last().map(|s| s.0).unwrap_or(true);
        if l.starts_with(".subckt") {
            sub += 1;
        } else if l.starts_with(".ends") {
            sub = sub.saturating_sub(1);
        } else if sub == 0 && cond(l) {
            *here = (l.file, l.no);
            let test = |text: &str, scope: &mut Scope| -> Result<bool> {
                let v = value(&format!("{{{}}}", compared(text.trim())), scope).with_context(|| l.to_string());
                scope.notes.stamp(l.file, l.no);
                Ok(v? != 0.0)
            };
            if let Some(rest) = l.strip_prefix(".if") {
                let on = live && test(rest, scope)?;
                stack.push((on, on, live));
            } else if let Some(rest) = l.strip_prefix(".elseif") {
                let top = stack.last_mut().ok_or_else(|| anyhow!(".elseif without .if"))?;
                let on = top.2 && !top.1 && test(rest, scope)?;
                *top = (on, top.1 || on, top.2);
            } else if l.starts_with(".else") {
                let top = stack.last_mut().ok_or_else(|| anyhow!(".else without .if"))?;
                *top = (top.2 && !top.1, true, top.2);
            } else {
                stack.pop();
            }
            continue;
        }
        if live {
            if sub == 0 && !stack.is_empty() && l.starts_with(".param") {
                // a parameter of a kept branch: it may decide a later condition
                resolve_params(std::slice::from_ref(l), scope, overrides, here)?;
            }
            out.push(l.clone());
        }
    }
    Ok(out)
}

/// The directives that have several spellings, in the one the reader
/// knows: `.parameter` and `.parameters` (and any `.para...`) are `.param`,
/// and `.opt`, `.opts`, `.optio` and `.option` are `.options`, as in ngspice.
/// `.global_param` of Xyce, a parameter that may depend on the temperature
/// and may be stepped, is a `.param`: every parameter may.
fn full_directive(line: &mut String) {
    if !line.starts_with(".para") && !line.starts_with(".opt") && !line.starts_with(".global_param") {
        return;
    }
    let end = line.find(|c: char| c.is_whitespace()).unwrap_or(line.len());
    let head = &line[..end];
    let full = if head != ".param" && (".parameters".starts_with(head) || matches!(head, ".params" | ".global_param" | ".global_params")) {
        ".param"
    } else if head != ".options" && (".options".starts_with(head) || head == ".opts") {
        ".options"
    } else {
        return;
    };
    *line = format!("{full}{}", &line[end..]);
}

/// Lower case, except inside double quotes (file names keep their case).
fn lower_outside_quotes(line: &str) -> String {
    // the file of an OSDI library keeps its case, quoted or not
    let head = line.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    if matches!(head.as_str(), ".osdi" | "pre_osdi" | "osdi") {
        return format!("{head} {}", line.trim_start()[head.len()..].trim());
    }
    let mut out = String::with_capacity(line.len());
    let mut quoted = false;
    for c in line.chars() {
        if c == '"' {
            quoted = !quoted;
        }
        out.push(if quoted { c } else { c.to_ascii_lowercase() });
    }
    out
}

/// What follows the first `n` fields of a line.
fn rest_after(line: &str, n: usize) -> &str {
    let mut r = line.trim_start();
    for _ in 0..n {
        r = match r.find(char::is_whitespace) {
            Some(k) => r[k..].trim_start(),
            None => "",
        };
    }
    r
}

/// The formula `text` times `k` (a current or a charge of a block that
/// stands `k` times in parallel).
fn times_formula(k: f64, text: &str) -> String {
    format!("({k:e})*({})", unwrapped(text))
}

/// Compile a formula written inside the subcircuit instance `prefix`. What
/// it takes the derivative of with `ddt()` becomes an element of its own (see
/// [`derivative`]).
fn formula(text: &str, scope: &Scope, prefix: &str, map: &HashMap<String, String>, ctx: &mut Ctx, line: &str) -> Result<Program> {
    let mut cur = vec![];
    let r = {
        let mut resolve = |v: &VarText| -> Result<BVar> {
            Ok(match v {
                VarText::V(p, n) => BVar::V(node(ctx, p, prefix, map), n.as_deref().map(|n| node(ctx, n, prefix, map)).unwrap_or(0)),
                VarText::I(d) => {
                    cur.push((format!("{prefix}{d}"), d.clone()));
                    BVar::I(format!("{prefix}{d}"))
                }
            })
        };
        behav::compile_with_derivatives(text, scope, &scope.funcs, &mut resolve).with_context(|| line.to_string())
    };
    ctx.pending_cur.extend(cur);
    let (mut prog, inner) = r?;
    let own = format!("{prefix}{}", line.split_whitespace().next().unwrap_or_default());
    let mut names: Vec<BVar> = vec![];
    let settle = |prog: &mut Program, names: &[BVar]| {
        for v in &mut prog.vars {
            if let Some(k) = (0..names.len()).find(|k| *v == behav::derivative_name(*k)) {
                *v = names[k].clone();
            }
        }
    };
    for mut part in inner {
        settle(&mut part, &names);
        names.push(derivative(&own, part, true, ctx));
    }
    settle(&mut prog, &names);
    Ok(prog)
}

/// The derivative in time of `prog` for a formula of the element `own`: the
/// current of an element of its own, `own#ddt`, whose equation the integrator
/// solves with those of the circuit (see [`BMode::Derivative`] for `backward`).
fn derivative(own: &str, prog: Program, backward: bool, ctx: &mut Ctx) -> BVar {
    let mut name = format!("{own}#ddt");
    for k in 2.. {
        if ctx.circuit.find_device(&name).is_none() {
            break;
        }
        name = format!("{own}#ddt{k}");
    }
    let d = ctx.circuit.add(&name, Kind::Behav { p: 0, n: 0, mode: BMode::Derivative { backward }, prog });
    if ctx.mult != 1.0 {
        ctx.multiplied.push((d, ctx.mult));
    }
    BVar::I(name)
}

/// Whether the value of an element is a formula that the circuit has to be
/// solved for: with a voltage, a current, a derivative, or the time in it.
fn of_the_circuit(text: &str, scope: &Scope) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.');
    let mut rest = text;
    while let Some(at) = rest.find(word) {
        let end = rest[at..].find(|c| !word(c)).map_or(rest.len(), |k| at + k);
        let called = rest[end..].trim_start().starts_with('(');
        match &rest[at..end] {
            "v" | "i" | "ddt" if called => return true,
            name @ ("time" | "hertz") if !called && scope.get(name).is_none() => return true,
            _ => {}
        }
        rest = &rest[end..];
    }
    false
}

/// A function of the netlist: its name, the names of its arguments and its body.
type Func = (String, (Vec<String>, String));

/// Read `.func name(a, b) = expr` (or with the body in braces): the name,
/// the arguments and the body.
fn read_func(line: &str) -> Result<Func> {
    let r = rest_after(line, 1);
    let open = r.find('(').ok_or_else(|| anyhow!("{line}: .func takes name(arguments) = expression"))?;
    let close = r.find(')').ok_or_else(|| anyhow!("{line}: missing ')'"))?;
    let name = r[..open].trim().to_string();
    let args: Vec<String> = r[open + 1..close].split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect();
    let body = r[close + 1..].trim().trim_start_matches('=').trim();
    let body = unwrapped(unwrapped(body));
    if name.is_empty() || body.is_empty() {
        bail!("{line}: .func takes name(arguments) = expression");
    }
    Ok((name, (args, body.to_string())))
}

/// A `.param` line without the functions it defines, and those functions:
/// HSPICE writes a function as a parameter with arguments,
/// `.param f(a, b) = 'a*b' g(d) = sqrt(d)`. The body is a group in quotes or
/// braces, or runs to the next blank or comma outside parentheses.
fn param_functions(line: &str) -> (String, Vec<Func>) {
    let c: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len());
    let mut funcs = vec![];
    // the end of the group that starts at `i` with a brace or a quote
    let group_end = |i: usize| -> usize {
        match c[i] {
            '{' => {
                let (mut depth, mut k) = (0i32, i);
                while k < c.len() {
                    match c[k] {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        _ => {}
                    }
                    k += 1;
                    if depth == 0 {
                        break;
                    }
                }
                k
            }
            q => (i + 1..c.len()).find(|k| c[*k] == q).map(|k| k + 1).unwrap_or(c.len()),
        }
    };
    let blank = |mut i: usize| -> usize {
        while i < c.len() && c[i].is_whitespace() {
            i += 1;
        }
        i
    };
    let mut i = 0;
    while i < c.len() {
        if matches!(c[i], '{' | '\'' | '"') {
            let end = group_end(i);
            out.extend(c[i..end].iter());
            i = end;
            continue;
        }
        let word = c[i].is_ascii_alphabetic() || c[i] == '_';
        let start = i;
        while i < c.len() && (c[i].is_ascii_alphanumeric() || matches!(c[i], '_' | '.' | '#' | '!')) {
            i += 1;
        }
        // name ( arguments ) = , not `==`
        let open = blank(i);
        let close = if word && i > start && open < c.len() && c[open] == '(' { (open..c.len()).find(|k| c[*k] == ')') } else { None };
        let eq = close.map(|k| blank(k + 1)).filter(|k| *k < c.len() && c[*k] == '=' && c.get(*k + 1) != Some(&'='));
        if let (Some(close), Some(eq)) = (close, eq) {
            let from = blank(eq + 1);
            let (body, end): (String, usize) = if from < c.len() && matches!(c[from], '{' | '\'' | '"') {
                let end = group_end(from);
                (c[from + 1..end.saturating_sub(1).max(from + 1)].iter().collect(), end)
            } else {
                let (mut k, mut depth) = (from, 0i32);
                while k < c.len() {
                    match c[k] {
                        '(' => depth += 1,
                        ')' => depth -= 1,
                        x if depth <= 0 && (x.is_whitespace() || x == ',') => break,
                        _ => {}
                    }
                    k += 1;
                }
                (c[from..k].iter().collect(), k)
            };
            let name: String = c[start..i].iter().collect();
            let args: Vec<String> = c[open + 1..close].iter().collect::<String>().split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect();
            funcs.push((name, (args, body)));
            i = end;
            continue;
        }
        if i == start {
            i += 1;
        }
        out.extend(c[start..i].iter());
    }
    (out, funcs)
}

/// Put the functions that a block defines into the scope: its `.func`
/// lines and the functions of its `.param` lines. They are known in the
/// whole block, above their definition too.
fn block_funcs(lines: &[Line], scope: &mut Scope, here: &mut (u32, u32)) -> Result<()> {
    for l in lines {
        if l.starts_with(".func") {
            *here = (l.file, l.no);
            let (name, f) = read_func(l)?;
            std::sync::Arc::make_mut(&mut scope.funcs).insert(name, f);
        } else if l.starts_with(".param") && l.contains('(') {
            for (name, f) in param_functions(l).1 {
                std::sync::Arc::make_mut(&mut scope.funcs).insert(name, f);
            }
        }
    }
    Ok(())
}

/// Split a line into tokens: whitespace, commas and parentheses separate,
/// `=` is its own token, and `{...}` / `'...'` groups stay whole.
fn tokens(line: &str) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut cur = String::new();
    let mut chars = line.chars().peekable();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(std::mem::take(cur));
        }
    };
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                flush(&mut cur, &mut out);
                let mut depth = 1;
                let mut g = String::from("{");
                for d in chars.by_ref() {
                    g.push(d);
                    if d == '{' {
                        depth += 1;
                    } else if d == '}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                }
                out.push(g);
            }
            '\'' => {
                flush(&mut cur, &mut out);
                let mut g = String::from("'");
                for d in chars.by_ref() {
                    g.push(d);
                    if d == '\'' {
                        break;
                    }
                }
                out.push(g);
            }
            '"' => {
                // a quoted string (a file name): one token, without the quotes
                flush(&mut cur, &mut out);
                let mut g = String::new();
                for d in chars.by_ref() {
                    if d == '"' {
                        break;
                    }
                    g.push(d);
                }
                out.push(g);
            }
            '=' => {
                flush(&mut cur, &mut out);
                out.push("=".into());
            }
            c if c.is_whitespace() || c == ',' || c == '(' || c == ')' => flush(&mut cur, &mut out),
            c => cur.push(c),
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// A line of assignments (`.param`, the header of a subcircuit, `.model`)
/// with every value that is an expression in parentheses, without quotes or
/// braces, put in braces: `a=(b>0)*max(c,d)` becomes `a={(b>0)*max(c,d)}`.
/// Such a value runs to the next blank or comma outside its parentheses (the
/// resistor models of the IHP kit are written this way). [`tokens`], which
/// takes parentheses for separators, then keeps it whole.
fn whole_values(line: &str) -> String {
    let c: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len() + 8);
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            // groups pass as they are
            '{' => {
                let mut depth = 0;
                while i < c.len() {
                    out.push(c[i]);
                    i += 1;
                    match c[i - 1] {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                }
            }
            q @ ('\'' | '"') => {
                out.push(q);
                i += 1;
                while i < c.len() {
                    out.push(c[i]);
                    i += 1;
                    if c[i - 1] == q {
                        break;
                    }
                }
            }
            '=' => {
                out.push('=');
                i += 1;
                let mut j = i;
                while j < c.len() && c[j].is_whitespace() {
                    j += 1;
                }
                if j >= c.len() || matches!(c[j], '{' | '\'' | '"') {
                    continue;
                }
                // the value: to a blank or comma outside parentheses, or to a parenthesis that closes one opened before it
                let (mut k, mut depth, mut paren) = (j, 0i32, false);
                while k < c.len() {
                    match c[k] {
                        '(' => {
                            depth += 1;
                            paren = true;
                        }
                        ')' if depth == 0 => break,
                        ')' => depth -= 1,
                        x if depth == 0 && (x.is_whitespace() || x == ',') => break,
                        _ => {}
                    }
                    k += 1;
                }
                let v: String = c[j..k].iter().collect();
                out.extend(c[i..j].iter());
                if paren && depth == 0 {
                    out.push('{');
                    out.push_str(&v);
                    out.push('}');
                } else {
                    out.push_str(&v);
                }
                i = k;
            }
            x => {
                out.push(x);
                i += 1;
            }
        }
    }
    out
}

/// Positional tokens and `key = value` pairs of a token list.
fn split_pairs(toks: &[String]) -> (Vec<String>, Vec<(String, String)>) {
    let mut pos = vec![];
    let mut pairs = vec![];
    let mut i = 0;
    while i < toks.len() {
        if i + 2 < toks.len() && toks[i + 1] == "=" {
            pairs.push((toks[i].clone(), toks[i + 2].clone()));
            i += 3;
        } else {
            if toks[i] != "=" {
                pos.push(toks[i].clone());
            }
            i += 1;
        }
    }
    (pos, pairs)
}

/// A physical line without its comment. `*` in the first column makes the
/// whole line a comment, and so does `$` there (HSPICE). A comment at the
/// end of a line starts with `;`, with `//`, with `$` after a blank or a
/// comma, or with `$` directly after a number (`1k$comment`, as HSPICE has
/// it). Nothing inside double quotes (a file name) starts a comment.
fn without_comment(raw: &str) -> &str {
    let line = raw.trim();
    if line.starts_with('*') || line.starts_with('$') {
        return "";
    }
    // (a file name may hold `//`)
    let head = line.get(..4).unwrap_or("").to_ascii_lowercase();
    let file_line = head == ".inc" || head == ".lib";
    let b = line.as_bytes();
    let mut quoted = false;
    let mut end = b.len();
    for i in 0..b.len() {
        match b[i] {
            b'"' => quoted = !quoted,
            _ if quoted => {}
            b';' => {
                end = i;
                break;
            }
            b'/' if b.get(i + 1) == Some(&b'/') && !file_line => {
                end = i;
                break;
            }
            b'$' => {
                let start = b[..i].iter().rposition(|c| c.is_ascii_whitespace() || matches!(c, b'=' | b',' | b'(' | b')' | b'\'' | b'{')).map_or(0, |k| k + 1);
                if matches!(b[i - 1], b' ' | b'\t' | b',') || crate::expr::parse_number(&line[start..i]).is_some() {
                    end = i;
                    break;
                }
            }
            _ => {}
        }
    }
    line[..end].trim_end()
}

/// The first argument of a line (a file name), which may be in quotes and
/// then hold blanks, and what follows it.
fn file_argument(rest: &str) -> (&str, &str) {
    let rest = rest.trim_start();
    for q in ['"', '\''] {
        if let Some(r) = rest.strip_prefix(q) {
            return match r.find(q) {
                Some(k) => (&r[..k], &r[k + 1..]),
                None => (r, ""),
            };
        }
    }
    match rest.find(char::is_whitespace) {
        Some(k) => (&rest[..k], &rest[k..]),
        None => (rest, ""),
    }
}

/// A place in the files of a netlist, for messages: `line 12`, or
/// `models.lib, line 12` in an included file.
fn place(files: &[String], file: u32, no: u32) -> String {
    match file {
        0 => format!("line {no}"),
        f => format!("{}, line {no}", files[f as usize]),
    }
}

/// The logical lines of a netlist: the lines of included files in the place
/// of the `.include` or `.lib` line that names them, comments removed,
/// continuation lines joined.
struct Deck {
    /// The first line of the netlist.
    title: String,
    /// The files, for messages; the first is the netlist itself.
    files: Vec<String>,
    lines: Vec<Line>,
    /// The `.end` line of the netlist was met: nothing after it is read.
    ended: bool,
    /// The line before ended with `\\`: the next one goes on from there.
    open: bool,
}

impl Deck {
    /// Read `text`, which is the file `file` (0: the netlist itself, whose
    /// first line is its title when `title` says so). Of a library only the
    /// lines of `section` are kept (between `.lib section` and `.endl`).
    /// A line that starts with `+` continues the line before it, also when
    /// that line stands in another file: an included file may hold the rest
    /// of a statement.
    #[allow(clippy::too_many_arguments)]
    fn read(&mut self, text: &str, file: u32, base: &Path, depth: usize, section: Option<&str>, title: bool, offset: u32) -> Result<()> {
        if depth > 20 {
            bail!(".include nesting is deeper than 20 files: a file includes itself");
        }
        // (a byte-order mark in front; Ctrl-Z, the end of a text file in DOS, behind)
        let text = text.strip_prefix('\u{feff}').unwrap_or(text).trim_end_matches('\u{1a}');
        let mut inside = section.is_none();
        let mut sections: Vec<String> = vec![];
        for (i, raw) in text.lines().enumerate() {
            if i == 0 && title {
                self.title = raw.trim().to_string();
                continue;
            }
            if self.ended {
                break;
            }
            let no = (i as u32 + 1).saturating_sub(offset);
            let line = without_comment(raw);
            if line.is_empty() {
                continue;
            }
            let head = line.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
            let rest = line[head.len()..].trim_start();
            if let Some(wanted) = section {
                if head == ".lib" && rest.split_whitespace().count() == 1 {
                    let name = file_argument(rest).0.to_ascii_lowercase();
                    inside = name == wanted;
                    sections.push(name);
                    continue;
                }
                if head == ".endl" {
                    inside = false;
                    continue;
                }
                if !inside {
                    continue;
                }
            }
            // a line that ends with two backslashes goes on in the next one
            let (body, more) = match line.strip_suffix("\\\\") {
                Some(b) => (b, true),
                None => (line, false),
            };
            if std::mem::replace(&mut self.open, more)
                && let Some(last) = self.lines.last_mut()
            {
                last.text.push_str(body);
                continue;
            }
            if let Some(cont) = body.strip_prefix('+') {
                let last = self.lines.last_mut().ok_or_else(|| anyhow!("{}: {line}: a continuation line (+) with no line before it", place(&self.files, file, no)))?;
                last.text.push(' ');
                last.text.push_str(if more { cont.trim_start() } else { cont.trim() });
                continue;
            }
            if head == ".end" {
                // the end of the netlist; in an included file (a model file that was written as a whole
                // netlist) it ends nothing
                if file == 0 {
                    self.ended = true;
                }
                self.open = false;
                continue;
            }
            // `.include file` (also `.inc`, `.incl`) and `.lib file section`
            let include = head.len() >= 4 && ".include".starts_with(&head);
            if include || head == ".lib" {
                let (name, tail) = file_argument(rest);
                let wanted = tail.split_whitespace().next().map(|s| s.trim_matches(|c| c == '"' || c == '\'').to_ascii_lowercase());
                if include || wanted.is_some() {
                    let here = place(&self.files, file, no);
                    if name.is_empty() {
                        bail!("{here}: {line}: a file name is missing");
                    }
                    let path = if Path::new(name).is_absolute() { PathBuf::from(name) } else { base.join(name) };
                    let inner = read_text(&path).map_err(|e| anyhow!("{here}: {line}: reading {}: {e}", path.display()))?;
                    let shown = path.display().to_string();
                    let index = match self.files.iter().position(|f| *f == shown) {
                        Some(k) => k,
                        None => {
                            self.files.push(shown);
                            self.files.len() - 1
                        }
                    };
                    let wanted = if include { None } else { wanted };
                    self.open = false;
                    self.read(&inner, index as u32, path.parent().unwrap_or(base), depth + 1, wanted.as_deref(), false, 0).map_err(|e| anyhow!("{here}: {line}: {e:#}"))?;
                    continue;
                }
            }
            self.lines.push(Line { text: body.to_string(), file, no });
        }
        if let Some(wanted) = section
            && !sections.iter().any(|s| s == wanted)
        {
            bail!("{} has no section {wanted:?} ({})", self.files[file as usize], if sections.is_empty() { "it has no sections: no `.lib name` lines".to_string() } else { format!("its sections: {}", sections.join(", ")) });
        }
        Ok(())
    }
}

/// The text of a netlist file. Model files of process kits are not always
/// UTF-8 (a micro sign or a degree sign of Latin-1 in a comment): bytes that
/// are not UTF-8 are read as Latin-1.
pub fn read_text(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(e) => e.into_bytes().iter().map(|b| *b as char).collect(),
    })
}

/// Read a netlist from a file.
pub fn parse_file(path: &Path, opts: &ParseOptions) -> Result<Circuit> {
    let text = read_text(path).with_context(|| format!("reading {}", path.display()))?;
    let mut o = opts.clone();
    if o.base_dir.is_none() {
        o.base_dir = path.parent().map(|p| p.to_path_buf());
    }
    parse_with(&text, &o)
}

/// Read a netlist from text.
pub fn parse(text: &str) -> Result<Circuit> {
    parse_with(text, &ParseOptions::default())
}

pub fn parse_with(text: &str, opts: &ParseOptions) -> Result<Circuit> {
    let base = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let mut deck = Deck { title: String::new(), files: vec![String::new()], lines: vec![], ended: false, open: false };
    deck.read(text, 0, &base, 0, None, true, opts.added_title as u32)?;
    let Deck { title, files, mut lines, .. } = deck;
    for l in &mut lines {
        l.text = lower_outside_quotes(&l.text);
        full_directive(&mut l.text);
    }
    let mut ctx = Ctx { circuit: Circuit::new(&title), blocks: vec![Block::default()], block: 0, globals: HashSet::new(), pending: vec![], rng: opts.seed.map(Rng::new), pending_cur: vec![], base: base.clone(), osdi: HashMap::new(), levels: osdi::levels(), wnflag: false, files, here: (0, 0), names: HashMap::new(), scale: 1.0, unused: vec![], mult: 1.0, multiplied: vec![], temp: opts.temp, given: opts.given.iter().map(|g| (g.clone(), false)).collect() };
    for lib in &opts.osdi {
        ctx.load_osdi(&lib.to_string_lossy())?;
    }
    // subcircuit definitions (nested ones are kept inside their parent's lines)
    let mut top = vec![];
    let mut i = 0;
    while i < lines.len() {
        let l = &lines[i];
        if l.starts_with(".subckt") {
            let (name, sub, next) = read_subckt(&lines, i)?;
            ctx.add_subckt(0, name, sub);
            i = next;
        } else if l.starts_with(".control") {
            // of a control block, only the loading of OSDI libraries is done
            let mut other = false;
            i += 1;
            while i < lines.len() && !lines[i].starts_with(".endc") {
                let words: Vec<&str> = lines[i].split_whitespace().collect();
                match words.as_slice() {
                    ["pre_osdi" | "osdi", file] => ctx.load_osdi(file)?,
                    _ => other = true,
                }
                i += 1;
            }
            if other {
                ctx.circuit.warnings.push(".control blocks are not executed (besides pre_osdi): use the command line or the Python API".into());
            }
            i += 1;
        } else {
            top.push(l.clone());
            i += 1;
        }
    }
    // global functions, parameters, models and globals first: they may be used above their definition.
    // `temper` in an expression is the circuit temperature of `.temp` or `.options temp=`, wherever the
    // file sets it: the parameters are read with it, and read again when the temperature that the file
    // asks for is itself an expression of them and comes out as another one.
    let top = with_stepped_parameters(top);
    let rng = ctx.rng.take();
    if let Some(t) = opts.temp {
        ctx.circuit.options.temp = t;
    }
    let default = ctx.circuit.options.temp;
    let mut temper = opts.temp.or_else(|| asked_temperature(&top, &Scope::default())).unwrap_or(default);
    let mut passes = 0;
    let (mut scope, top) = loop {
        let mut scope = Scope { rng: rng.clone(), ..Default::default() };
        scope.params.insert("temper".into(), temper);
        let kept = match block_funcs(&top, &mut scope, &mut ctx.here).and_then(|_| active_lines(&top, &mut scope, &opts.overrides, &mut ctx.here)) {
            Ok(kept) => kept,
            Err(e) => bail!("{}: {e:#}", ctx.place()),
        };
        let asked = opts.temp.or_else(|| asked_temperature(&kept, &scope)).unwrap_or(default);
        if asked == temper {
            break (scope, kept);
        }
        passes += 1;
        if passes > 3 {
            bail!("the circuit temperature (.temp, .options temp=) is written as an expression of temper, the circuit temperature");
        }
        temper = asked;
    };
    ctx.blocks[0].funcs = scope.funcs.clone();
    ctx.take_notes(&scope);
    if let Some(l) = top.iter().find(|l| l.starts_with(".param") && l.contains("temper") && split_pairs(&tokens(&whole_values(&param_functions(l).0))).1.iter().any(|(k, _)| k == "temper")) {
        ctx.circuit.warnings.push(format!("{}: .param temper is not used: temper is the circuit temperature ({temper} degrees C; set it with .temp)", place(&ctx.files, l.file, l.no)));
    }
    for l in &top {
        if let Some(file) = l.strip_prefix(".osdi ") {
            ctx.load_osdi(file)?;
        } else if l.starts_with(".osdi_level") {
            read_level(l, &mut scope, &mut ctx)?;
        } else if l.starts_with(".option") && let Some((_, v)) = split_pairs(&tokens(l)).1.iter().find(|(k, _)| k == "wnflag") {
            // (the transistors that need it are read before the other options are)
            ctx.wnflag = value(v, &mut scope).with_context(|| l.to_string())? == 1.0;
        }
    }
    for l in &top {
        if l.starts_with(".model") {
            ctx.here = (l.file, l.no);
            if let Err(e) = read_model(l, &mut ctx) {
                bail!("{}: {e:#}", ctx.place());
            }
        } else if l.starts_with(".global") {
            for n in tokens(l).into_iter().skip(1) {
                ctx.globals.insert(n);
            }
        }
    }
    if let Err(e) = instantiate(&top, &mut scope, "", &HashMap::new(), &mut ctx, 0) {
        // (one message, the place first: callers that print only the outermost message see all of it)
        bail!("{}: {e:#}", ctx.place());
    }
    // references by name
    for (dev, name, prefix, mult) in std::mem::take(&mut ctx.pending) {
        let inside = ctx.circuit.find_device(&format!("{prefix}{name}"));
        let target = inside.or_else(|| ctx.circuit.find_device(&name)).ok_or_else(|| anyhow!("{} refers to {name:?}, which does not exist", ctx.circuit.devices[dev].name))?;
        // in a block that stands `mult` times in parallel, a source of the block carries the current of all
        // of them, a source outside it that of one
        let shared = inside.is_some() && !prefix.is_empty();
        let is_v = matches!(ctx.circuit.devices[target].kind, Kind::Vsource { .. });
        let is_l = matches!(ctx.circuit.devices[target].kind, Kind::Inductor { .. });
        let dname = ctx.circuit.devices[dev].name.clone();
        match &mut ctx.circuit.devices[dev].kind {
            // (a current-controlled switch inside the block carries `mult` currents, and so does its source)
            Kind::CSwitch { ctrl, model, .. } => {
                if !is_v {
                    bail!("{dname}: the controlling element {name:?} must be a voltage source");
                }
                *ctrl = target;
                if shared {
                    model.vt *= mult;
                    model.vh *= mult;
                }
            }
            Kind::Cccs { ctrl, gain, .. } => {
                if !is_v {
                    bail!("{dname}: the controlling element {name:?} must be a voltage source");
                }
                *ctrl = target;
                if !shared {
                    *gain *= mult;
                }
            }
            Kind::Ccvs { ctrl, r, .. } => {
                if !is_v {
                    bail!("{dname}: the controlling element {name:?} must be a voltage source");
                }
                *ctrl = target;
                if shared {
                    *r /= mult;
                }
            }
            Kind::Mutual { l1, l2, .. } => {
                if !is_l {
                    if name.starts_with('l') && matches!(ctx.circuit.devices[target].kind, Kind::Behav { .. }) {
                        bail!("{dname}: the inductance of {name} is a formula: a coupling takes inductors with a number for their value");
                    }
                    bail!("{dname}: {name:?} is not an inductor");
                }
                if *l1 == usize::MAX {
                    *l1 = target;
                } else {
                    *l2 = target;
                }
            }
            _ => {}
        }
    }
    // currents named in formulas: the element of the same subcircuit
    // instance if there is one, else the top-level element of that name
    for di in 0..ctx.circuit.devices.len() {
        let mut fixes = vec![];
        if let Kind::Behav { prog, .. } = &ctx.circuit.devices[di].kind {
            for (k, v) in prog.vars.iter().enumerate() {
                if let BVar::I(name) = v {
                    // (a derivative in the formula is one of the element itself; the formula of an inductance has its
                    // own current as that of one of them)
                    let own = ctx.circuit.devices[di].name.split('#').next().unwrap_or_default();
                    let known = name.contains('#') || name == own && own.rsplit('.').next().is_some_and(|n| n.starts_with('l'));
                    if !known
                        && ctx.circuit.find_device(name).is_some()
                        && let Some((_, mult)) = ctx.multiplied.iter().find(|(d, _)| *d == di)
                    {
                        bail!("{}: the formula uses i({name}), a current inside a subcircuit instance that stands {mult} times in parallel (m = {mult}): that current is the sum of all of them, which a formula cannot be given yet; write the multiplier into the subcircuit", ctx.circuit.devices[di].name);
                    }
                    if ctx.circuit.find_device(name).is_none() {
                        let bare = ctx.pending_cur.iter().find(|(full, _)| full == name).map(|(_, b)| b.clone());
                        match bare.filter(|b| ctx.circuit.find_device(b).is_some()) {
                            Some(b) => fixes.push((k, b)),
                            None => bail!("{}: i({name}) refers to an element that does not exist", ctx.circuit.devices[di].name),
                        }
                    }
                }
            }
        }
        if let Kind::Behav { prog, .. } = &mut ctx.circuit.devices[di].kind {
            for (k, b) in fixes {
                prog.vars[k] = BVar::I(b);
            }
        }
    }
    if ctx.circuit.devices.is_empty() {
        bail!("the netlist has no element (the first line of a netlist is its title)");
    }
    for (_, _, warning, more) in &ctx.unused {
        if *more > 0 {
            ctx.circuit.warnings[*warning].push_str(&format!(" (the same on {more} more line{})", if *more == 1 { "" } else { "s" }));
        }
    }
    // (as ngspice: the flag of `.sp` gives a circuit of one port, or of three, its S-parameters alone)
    let ports = ctx.circuit.ports.len();
    for a in &mut ctx.circuit.analyses {
        if let Analysis::Sp { noise, .. } = a && *noise && ports != 2 {
            *noise = false;
            ctx.circuit.warnings.push(format!(".sp: noise parameters are those of a two-port, and this circuit has {ports} port{}: the S-parameters come without them", if ports == 1 { "" } else { "s" }));
        }
    }
    if let Some((g, _)) = ctx.given.iter().find(|(_, used)| !used) {
        bail!("the netlist has no {} {:?} to give a value to", if g.parameter.is_some() { "element or model" } else { "element" }, g.name);
    }
    ctx.circuit.uses_temper = scope.used_temper.load(std::sync::atomic::Ordering::Relaxed);
    Ok(ctx.circuit)
}

/// The lines of the netlist with a `.param` line for every parameter that a
/// `.step param` line steps and no line defines (LTspice needs none): its
/// value outside the steps is the first of them.
fn with_stepped_parameters(mut top: Vec<Line>) -> Vec<Line> {
    let mut added = vec![];
    for l in top.iter().filter(|l| l.starts_with(".step")) {
        let Some((name, first)) = crate::step::parameter(l, tokens) else { continue };
        let defines = |l: &Line| l.starts_with(".param") && split_pairs(&tokens(&whole_values(&param_functions(l).0))).1.iter().any(|(k, _)| *k == name);
        if !matches!(name.as_str(), "temp" | "temper") && !top.iter().any(defines) {
            added.push(Line { text: format!(".param {name}={first}"), file: l.file, no: l.no });
        }
    }
    top.extend(added);
    top
}

fn read_subckt(lines: &[Line], start: usize) -> Result<(String, Subckt, usize)> {
    let toks = tokens(&whole_values(&lines[start]));
    let (pos, pairs) = split_pairs(&toks);
    if pos.len() < 2 {
        bail!("{}: a subcircuit needs a name", lines[start]);
    }
    let name = pos[1].clone();
    let ports: Vec<String> = pos[2..].iter().filter(|p| *p != "params:").cloned().collect();
    let mut body = vec![];
    let mut depth = 1;
    let mut i = start + 1;
    while i < lines.len() {
        if lines[i].starts_with(".subckt") {
            depth += 1;
        } else if lines[i].starts_with(".ends") {
            depth -= 1;
            if depth == 0 {
                return Ok((name, Subckt { ports, params: pairs, lines: body, at: (lines[start].file, lines[start].no) }, i + 1));
            }
        }
        body.push(lines[i].clone());
        i += 1;
    }
    bail!("subcircuit {name} has no .ends")
}

/// Evaluate the `.param` lines of a block into the scope. Parameters may
/// refer to each other in any order.
///
/// A parameter may have no value (the square root of a negative number) as
/// long as nothing uses it. `here` is left at the line of the parameter
/// that an error is about.
fn resolve_params(lines: &[Line], scope: &mut Scope, overrides: &HashMap<String, f64>, here: &mut (u32, u32)) -> Result<()> {
    // (name, expression, line, the parameter it waits for)
    let mut todo: Vec<(String, String, &Line, String)> = vec![];
    for l in lines {
        if l.starts_with(".param") {
            let (_, pairs) = split_pairs(&tokens(&whole_values(&param_functions(l).0)));
            todo.extend(pairs.into_iter().map(|(k, v)| (k, v, l, String::new())));
        }
    }
    for (k, v) in overrides {
        scope.params.insert(k.to_ascii_lowercase(), *v);
    }
    // (`temper` is the circuit temperature: a parameter of that name does not replace it)
    todo.retain(|(k, ..)| !overrides.contains_key(k) && !(k == "temper" && scope.params.contains_key("temper")));
    scope.own_temp |= todo.iter().any(|(k, ..)| k == "temp");
    while !todo.is_empty() {
        let before = todo.len();
        let mut rest = vec![];
        for (k, v, l, _) in todo {
            let x = value_any(&v, scope);
            scope.notes.stamp(l.file, l.no);
            match x {
                Ok((x, _)) => {
                    scope.params.insert(k, x);
                }
                Err(e) => match e.downcast_ref::<UnknownName>() {
                    // a parameter that is defined further down, or not at all
                    Some(u) => {
                        let waits = u.name.clone();
                        rest.push((k, v, l, waits));
                    }
                    // any other error is the error of this line
                    None => {
                        *here = (l.file, l.no);
                        bail!(".param {k}: {e:#}");
                    }
                },
            }
        }
        if rest.len() == before {
            // no parameter could be evaluated: one of them uses a name that nothing defines, or they are
            // defined by each other
            if let Some((k, v, l, waits)) = rest.iter().find(|(_, _, _, w)| !rest.iter().any(|(k, ..)| k == w)) {
                *here = (l.file, l.no);
                bail!(".param {k}: unknown parameter {waits:?} in expression {:?}", v.trim_matches(|c| matches!(c, '{' | '}' | '\'')));
            }
            let mut chain = vec![rest[0].0.clone()];
            loop {
                let next = &rest.iter().find(|(k, ..)| k == chain.last().unwrap()).unwrap().3;
                if chain.contains(next) {
                    chain.drain(..chain.iter().position(|k| k == next).unwrap());
                    chain.push(next.clone());
                    break;
                }
                chain.push(next.clone());
            }
            let l = rest.iter().find(|(k, ..)| *k == chain[0]).unwrap().2;
            *here = (l.file, l.no);
            bail!(".param {}: a circular definition, the parameters are defined by each other ({})", chain[0], chain.join(" needs "));
        }
        todo = rest;
    }
    Ok(())
}

/// The parameters of a model card: `key = value`, or `key value` as SPICE2
/// wrote them (`.model q1 npn bf 20 rb 100`), in any mixture. The second
/// value is the first thing on the card that is neither.
fn model_pairs(toks: &[String]) -> (Vec<(String, String)>, Option<String>) {
    let (mut params, mut flaw) = (vec![], None);
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "=" {
            flaw.get_or_insert("an '=' without a parameter name before it".to_string());
            i += 1;
            continue;
        }
        let given = toks.get(i + 1).is_some_and(|t| t == "=");
        let at = if given { i + 2 } else { i + 1 };
        // (a word before `key =` stands alone: that key is not its value)
        match toks.get(at).filter(|v| *v != "=" && (given || toks.get(at + 1).is_none_or(|t| t != "="))) {
            Some(v) => {
                params.push((toks[i].clone(), v.clone()));
                i = at + 1;
            }
            None => {
                flaw.get_or_insert(format!("the model parameter {:?} has no value", toks[i]));
                i = at;
            }
        }
    }
    (params, flaw)
}

/// Whether the built-in models read a card of this type with these parameters: only then is a mistake on
/// the card the first thing to say about it. (A level that is an expression counts as a built-in one.)
fn read_by_a_built_in_model(kind: &str, params: &[(String, String)]) -> bool {
    let level = params.iter().find(|(k, _)| k == "level").and_then(|(_, v)| crate::expr::parse_number(v)).unwrap_or(1.0);
    match kind {
        "nmos" | "pmos" => [1.0, 2.0, 3.0].contains(&level),
        "d" | "npn" | "pnp" | "njf" | "pjf" | "nmf" | "pmf" => level == 1.0,
        "r" | "res" | "c" | "cap" | "l" | "sw" | "csw" | "vswitch" | "iswitch" | "ltra" | "txl" | "cpl" | "lin" | "sp" | "cryoekv" => true,
        _ => false,
    }
}

/// The refusal of a model of another type than the element takes; `wanted` says what it takes.
fn other_type(line: &str, name: &str, kind: &str, wanted: &str) -> anyhow::Error {
    if matches!(kind, "numd" | "numd2" | "nbjt" | "nbjt2" | "numos") {
        return anyhow!("{line}: model {name:?} is of the type {kind}, a numerical device of CIDER (the device simulator inside ngspice), which is not built in");
    }
    anyhow!("{line}: model {name:?} is not {wanted}, it is of the type {kind}")
}

/// The parameters of a model card whose values may be lists: `key = value value ...`, each as one text.
fn model_lists(toks: &[String], line: &str) -> Result<Vec<(String, String)>> {
    let mut params: Vec<(String, String)> = vec![];
    for (i, t) in toks.iter().enumerate().filter(|(_, t)| *t != "=") {
        if toks.get(i + 1).is_some_and(|t| t == "=") {
            params.push((t.clone(), String::new()));
        } else {
            let Some((_, v)) = params.last_mut() else { bail!("{line}: {t:?} stands before the first parameter") };
            if !v.is_empty() {
                v.push(' ');
            }
            v.push_str(t);
        }
    }
    if let Some((k, _)) = params.iter().find(|(_, v)| v.is_empty()) {
        bail!("{line}: the model parameter {k:?} has no value");
    }
    Ok(params)
}

/// Words on a model card of a lossy line (`ltra`) that steer how SPICE computes the convolution and the time step.
const LTRA_CONTROL: [&str; 10] = ["ltra", "nocontrol", "noprint", "steplimit", "nosteplimit", "lininterp", "quadinterp", "mixedinterp", "truncnr", "truncdontcut"];

/// The circuit temperature that the lines ask for (`.temp`, `.options temp=`; the last one counts).
/// (One that cannot be evaluated is reported when the line itself is read.)
fn asked_temperature(lines: &[Line], scope: &Scope) -> Option<f64> {
    let mut asked = None;
    for l in lines {
        let text = if l.starts_with(".temp") {
            let toks = tokens(l);
            if toks[0] == ".temp" { toks.get(1).cloned() } else { None }
        } else if l.starts_with(".option") {
            split_pairs(&tokens(l)).1.into_iter().find(|(k, _)| k == "temp").map(|(_, v)| v)
        } else {
            None
        };
        if let Some(text) = text {
            // (remarks on the numbers are made when the line is read)
            let mut own = Scope { notes: Default::default(), ..scope.inner() };
            asked = value(&text, &mut own).ok();
        }
    }
    asked
}

fn read_model(line: &str, ctx: &mut Ctx) -> Result<()> {
    let toks = tokens(&whole_values(line));
    if toks.len() < 3 || toks[..3].iter().any(|t| t == "=") {
        bail!("{line}: .model needs a name and a type");
    }
    let pos = &toks[..3];
    let mut toks = toks[3..].to_vec();
    if pos[2] == "ltra" {
        toks.retain(|t| !LTRA_CONTROL.contains(&t.as_str()));
    }
    // (the matrices of coupled lines have several values for a name)
    let (mut params, flaw) = if pos[2] == "cpl" { (model_lists(&toks, line)?, None) } else { model_pairs(&toks) };
    let flaw = flaw.map(|f| format!("{line}: {f}"));
    if let Some(f) = flaw.as_ref().filter(|_| read_by_a_built_in_model(&pos[2], &params)) {
        bail!("{f}");
    }
    let card = if pos[2]=="cryoekv" {
        let mut card = Card::default();
        if let Some(i) = params.iter().position(|(k,_)| k=="file") {
            let path = ctx.base.join(params.remove(i).1);
            let bytes = std::fs::read(&path).with_context(|| format!("reading EKV card {}",path.display()))?;
            card = serde_json::from_slice(&bytes).with_context(|| format!("invalid EKV card {}",path.display()))?;
        }
        Some(std::sync::Arc::new(card))
    } else { None };
    if ctx.block == 0 {
        for (k, x) in ctx.parameters_given(&pos[1]) {
            params.retain(|(own, _)| *own != k);
            params.push((k, format!("{x:e}")));
        }
    }
    // of two cards of one name in a block the first stands, as in ngspice
    if let Some(first) = ctx.blocks[ctx.block].models.get(&pos[1]) {
        let first = place(&ctx.files, first.at.0, first.at.1);
        ctx.warn(format!("the model {} is defined a second time; this card is not used, the first one is ({first}), as in ngspice", pos[1]));
        return Ok(());
    }
    ctx.blocks[ctx.block].models.insert(pos[1].clone(), RawModel { kind: pos[2].clone(), params, flaw, card, at: ctx.here });
    Ok(())
}

/// The model `name` as the block being read sees it. The expressions of its
/// parameters belong to the block that defines the model: when that is not
/// the block being read, they are evaluated with the parameters of their
/// own block (a parameter of the same name further inside does not change
/// a model of the netlist).
fn model(ctx: &mut Ctx, name: &str, scope: &mut Scope) -> Option<RawModel> {
    let (home, m) = ctx.find_model(name)?;
    let mut m = m.clone();
    if home != ctx.block {
        // (the values that are text stay as they are: file names, and the text parameters of a compiled model)
        let module = ctx.osdi.get(&m.kind).cloned();
        if let Some(own) = ctx.blocks[home].params.as_mut() {
            std::mem::swap(&mut scope.params, own);
            for (k, v) in m.params.iter_mut() {
                let text = matches!(k.as_str(), "file" | "tstonefile" | "polarity") || module.as_ref().and_then(|md| md.param(k)).is_some_and(|p| matches!(p.ty, osdi::Type::Text));
                if text || crate::expr::parse_number(v).is_some() {
                    continue;
                }
                if m.kind == "cpl" {
                    let each = tokens(v).into_iter().map(|t| value(&t, scope).map_or(t, |x| format!("{x:e}")));
                    *v = each.collect::<Vec<_>>().join(" ");
                    continue;
                }
                if let Ok(x) = value(v, scope)
                    && x.is_finite()
                {
                    *v = format!("{x:e}");
                }
            }
            std::mem::swap(&mut scope.params, own);
        }
    }
    Some(m)
}

/// The card of a model that is given in bins (`name.1`, `name.2`, ..., each
/// with `lmin`, `lmax`, `wmin` and `wmax`): the first whose ranges hold the
/// length and the width of the instance, by the rule of ngspice,
/// min <= value < max. `None` when the netlist has no card `name.N`.
fn binned_model(ctx: &mut Ctx, name: &str, l: f64, w: f64, scope: &mut Scope) -> Result<Option<(String, RawModel)>> {
    let family = format!("{name}.");
    let number = |card: &str| card.strip_prefix(&family).and_then(|n| n.parse::<u64>().ok());
    // the cards of the nearest block that has any, with the texts of their four limits
    let mut cards: Vec<(String, [Option<String>; 4])> = vec![];
    let mut at = Some(ctx.block);
    while let Some(b) = at {
        for (card, m) in ctx.blocks[b].models.iter().filter(|(card, _)| number(card).is_some()) {
            let text = |k: &str| m.params.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone());
            cards.push((card.clone(), [text("lmin"), text("lmax"), text("wmin"), text("wmax")]));
        }
        if !cards.is_empty() {
            // (the limits are expressions of the block that holds the cards)
            if b != ctx.block
                && let Some(own) = ctx.blocks[b].params.as_mut()
            {
                std::mem::swap(&mut scope.params, own);
            }
            let mut limits = vec![];
            for (card, texts) in &cards {
                let mut x = [f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY];
                for (x, text) in x.iter_mut().zip(texts) {
                    if let Some(v) = text.as_ref().and_then(|t| value(t, scope).ok()) {
                        *x = v;
                    }
                }
                limits.push((card.clone(), x));
            }
            if b != ctx.block
                && let Some(own) = ctx.blocks[b].params.as_mut()
            {
                std::mem::swap(&mut scope.params, own);
            }
            limits.sort_by_key(|(card, _)| number(card));
            let hit = [(false, false), (true, false), (false, true), (true, true)].into_iter().find_map(|loose| limits.iter().find(|(_, x)| in_bin(l, x[0], x[1], loose.0) && in_bin(w, x[2], x[3], loose.1)));
            return match hit {
                Some((card, _)) => Ok(model(ctx, card, scope).map(|m| (card.clone(), m))),
                None => bail!("model {name} is given in {} bins ({} to {}), each for a range of lengths and widths (lmin, lmax, wmin, wmax): none of them holds l = {l:e} and w = {w:e}", limits.len(), limits[0].0, limits[limits.len() - 1].0),
            };
        }
        at = ctx.blocks[b].outer;
    }
    Ok(None)
}

/// `.osdi_level TYPE LEVEL MODULE [parameter=value ...]`: a row of the
/// table of levels ([`osdi::Level`]), before the rows that are there.
fn read_level(line: &str, scope: &mut Scope, ctx: &mut Ctx) -> Result<()> {
    let toks = tokens(&whole_values(line));
    let (pos, pairs) = split_pairs(&toks);
    let form = "the form is .osdi_level TYPE LEVEL MODULE [parameter=value ...], as in `.osdi_level nmos 54 bsim4va type=1`";
    if pos.len() != 4 {
        bail!("{line}: {form}");
    }
    if !osdi::LEVEL_KINDS.contains(&pos[1].as_str()) {
        bail!("{line}: the type {:?} is not one of {}; {form}", pos[1], osdi::LEVEL_KINDS.join(", "));
    }
    let level = value(&pos[2], scope).with_context(|| format!("{line}: the level"))?;
    if level.fract() != 0.0 {
        bail!("{line}: the level is a whole number; {form}");
    }
    if level == 1.0 || matches!(pos[1].as_str(), "nmos" | "pmos") && (level == 2.0 || level == 3.0) {
        bail!("{line}: level {level} of {} is a built-in model, which a compiled module does not replace (a module can be used under its own name, as an N device); {form}", pos[1]);
    }
    let mut params = vec![];
    for (k, v) in pairs {
        let x = value(&v, scope).with_context(|| format!("{line}: parameter {k}"))?;
        params.push((k, x));
    }
    ctx.levels.insert(0, osdi::Level { kind: pos[1].clone(), level: level as i64, module: pos[3].clone(), params });
    Ok(())
}

/// Two numbers that are the same but for rounding: at most three
/// representable numbers apart (a width of 0.42 in units of 1e-6 m is one
/// step below 4.2e-7).
fn same_but_for_rounding(a: f64, b: f64) -> bool {
    a == b || (a.is_finite() && b.is_finite() && (a < 0.0) == (b < 0.0) && (a.to_bits() as i64 - b.to_bits() as i64).abs() <= 3)
}

/// Whether a length or width is in the range of a bin, by the rule of
/// HSPICE and ngspice: min <= value < max. `loose` also takes a value up
/// to 1 nm outside, the margin ngspice 45.2 gives the limits.
fn in_bin(value: f64, min: f64, max: f64, loose: bool) -> bool {
    if loose {
        return min - 1e-9 < value && value < max + 1e-9;
    }
    !same_but_for_rounding(value, max) && (same_but_for_rounding(value, min) || (min < value && value < max))
}

/// What a device line asks of a compiled module beyond its model card.
struct DeviceLine<'a> {
    /// the line, for messages
    text: &'a str,
    /// Parameters set before those of the card (the row of the table of
    /// levels) ...
    first: &'a [(String, f64)],
    /// ... and parameters of the card that the reader itself has used and
    /// that the module need not have.
    used: &'a [&'a str],
    /// `name=value` of the line
    pairs: &'a [(String, String)],
    nodes: Vec<Node>,
    /// The unit of the lengths on the line (`.options scale`): these
    /// parameters are multiplied by it, ...
    lengths: &'a [&'a str],
    /// ... and these by its square.
    areas: &'a [&'a str],
    unit: f64,
    /// devices in parallel beyond `m` of the line (an area factor, the
    /// multiplier of the subcircuit around the device)
    parallel: f64,
    /// The line was written for the module (an `N` element): a parameter
    /// the module does not have, or has for its model only, is an error. A
    /// line written for a built-in model of another simulator (`M`, `Q`)
    /// may hold parameters that this module of the same model lacks, as its
    /// card may: those are named in a warning and left out. One that the
    /// module has for its model only (`geomod` of BSIM4) is given to the
    /// model of this device alone, over the value of the card.
    strict: bool,
}

/// What a row of the table of levels sets before the parameters of the card,
/// and the nominal temperature: a card that gives no `tnom` was extracted at
/// that of the circuit (`.options tnom`, 27 C), as for every built-in model
/// of a SPICE. Verilog-A sources have defaults of their own (25 C in the
/// public BSIM4).
fn row_params(ctx: &Ctx, row: &osdi::Level, module: &osdi::Module) -> Vec<(String, f64)> {
    let mut params = row.params.clone();
    if module.param("tnom").is_some_and(|p| !p.instance) && !params.iter().any(|(k, _)| k == "tnom") {
        params.push(("tnom".into(), ctx.circuit.options.tnom));
    }
    params
}

/// `version = 4.8.0`: the cards of the BSIM models write the version of their
/// equations in three parts, which Verilog-A sources take as a number whose
/// decimals are the last two (4.8.0 is 4.80, 4.6.5 is 4.65).
fn version_in_parts(raw: &str) -> Option<f64> {
    let text = raw.trim_matches(|c| matches!(c, '"' | '\'' | '{' | '}' | ' '));
    let parts: Vec<&str> = text.split('.').collect();
    let digits = |s: &&str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let [major, minor, patch] = parts[..] else { return None };
    if ![major, minor, patch].iter().all(digits) {
        return None;
    }
    format!("{major}.{minor}{patch}").parse().ok()
}

/// A device of a compiled module: the parameters of its model card and of
/// its line go to the module by name.
fn compiled_device(ctx: &mut Ctx, scope: &mut Scope, module: osdi::Module, model_name: &str, m: &RawModel, line: DeviceLine) -> Result<Kind> {
    if line.nodes.len() > module.terminals() {
        bail!("{}: {} has {} terminals, {} nodes are given", line.text, module.name(), module.terminals(), line.nodes.len());
    }
    if let Some(f) = &m.flaw {
        bail!("{f}");
    }
    // a parameter value: a text for a text parameter, else an expression
    let read = |p: &osdi::Param, raw: &str, scope: &mut Scope| -> Result<osdi::Value> {
        Ok(match p.ty {
            osdi::Type::Text => osdi::Value::Text(raw.trim_matches(|c| c == '"' || c == '\'').to_string()),
            _ if p.names.iter().any(|n| n.eq_ignore_ascii_case("version")) && let Some(x) = version_in_parts(raw) => osdi::Value::Real(x),
            _ => osdi::Value::Real(value(raw, scope).with_context(|| format!("parameter {}", p.names[0]))?),
        })
    };
    let absent = |k: &str, ctx: &mut Ctx| {
        let w = format!(".model {model_name}: {} has no parameter {k}; it is ignored", module.name());
        if !ctx.circuit.warnings.contains(&w) {
            ctx.circuit.warnings.push(w);
        }
    };
    let mut model_params = vec![];
    for (k, x) in line.first.iter().filter(|(k, _)| !m.params.iter().any(|(own, _)| own == k)) {
        match module.param(k) {
            Some(p) => model_params.push((p.id, osdi::Value::Real(*x))),
            None => absent(k, ctx),
        }
    }
    for (k, v) in &m.params {
        match module.param(k) {
            Some(p) => model_params.push((p.id, read(&p, v, scope).with_context(|| format!(".model {model_name}"))?)),
            None if line.used.contains(&k.as_str()) => {}
            None => absent(k, ctx),
        }
    }
    let mut inst_params = vec![];
    for (k, v) in line.pairs {
        // `m` is the number of devices in parallel, whatever the module calls its own parameters
        let Some(p) = (if k == "m" { module.multiplier() } else { module.param(k) }) else {
            if line.strict {
                bail!("{}: {} has no parameter {k}", line.text, module.name());
            }
            let w = format!(".model {model_name}: {} has no parameter {k}, which the lines of its devices give; it is ignored", module.name());
            if !ctx.circuit.warnings.contains(&w) {
                ctx.circuit.warnings.push(w);
            }
            continue;
        };
        if k == "m" && let Some(own) = module.param(k).filter(|own| own.id != p.id) {
            let w = format!("{}: m on a device line is the number of devices in parallel; the module's own parameter {} is not set by it (it is a parameter of the .model line)", module.name(), own.names[0]);
            if !ctx.circuit.warnings.contains(&w) {
                ctx.circuit.warnings.push(w);
            }
        }
        if !p.instance && line.strict {
            bail!("{}: {k} is a parameter of the model {model_name}, not of its instances: give it on the .model line", line.text);
        }
        let mut x = read(&p, v, scope).with_context(|| line.text.to_string())?;
        if let osdi::Value::Real(x) = &mut x {
            if line.lengths.contains(&k.as_str()) {
                *x *= line.unit;
            } else if line.areas.contains(&k.as_str()) {
                *x *= line.unit * line.unit;
            }
        }
        // (every device has the memory of its model to itself)
        if p.instance { &mut inst_params } else { &mut model_params }.push((p.id, x));
    }
    if line.parallel != 1.0 {
        // the compiler's own multiplier, also where a parameter `m` of the module has taken the name on the line
        let p = module.param("$mfactor").or_else(|| module.multiplier()).ok_or_else(|| anyhow!("{}: {} has no multiplier ($mfactor) for {} devices in parallel", line.text, module.name(), line.parallel))?;
        match inst_params.iter_mut().find(|(id, _)| *id == p.id) {
            Some((_, osdi::Value::Real(x))) => *x *= line.parallel,
            Some(_) => bail!("{}: the multiplier of {} is not a number", line.text, module.name()),
            None => inst_params.push((p.id, osdi::Value::Real(line.parallel))),
        }
    }
    Ok(Kind::Osdi(osdi::Device { module, nodes: line.nodes, model_params, inst_params }))
}

/// The row of the table of levels for a model card of this type and level
/// and a device line of `nodes` nodes: the first whose module is loaded
/// and has that many terminals.
fn level_row(ctx: &Ctx, kind: &str, level: f64, nodes: usize) -> Option<(osdi::Level, osdi::Module)> {
    ctx.levels.iter().filter(|r| r.kind == kind && r.level as f64 == level).find_map(|r| {
        let module = ctx.osdi.get(&r.module.to_ascii_lowercase())?;
        (module.terminals() >= nodes).then(|| (r.clone(), module.clone()))
    })
}

/// What would let a model card of a level that is not built in be
/// simulated: the end of the message that refuses it.
fn level_hint(ctx: &Ctx, kind: &str, level: f64, nodes: usize) -> String {
    let mut modules: Vec<String> = vec![];
    for r in ctx.levels.iter().filter(|r| r.kind == kind && r.level as f64 == level) {
        if !modules.contains(&r.module) {
            modules.push(r.module.clone());
        }
    }
    let ty = if matches!(kind, "pmos" | "pnp") { -1 } else { 1 };
    let row = format!("`.osdi_level {kind} {level} MODULE type={ty}`");
    if modules.is_empty() {
        return format!(" A model that is published as Verilog-A can be compiled to an OSDI library: .osdi FILE loads it, and {row} names its module as the one that stands for cards of this level");
    }
    let mut loaded: Vec<&str> = ctx.osdi.keys().map(|k| k.as_str()).collect();
    loaded.sort_unstable();
    let short: Vec<String> = modules.iter().filter(|m| ctx.osdi.get(&m.to_ascii_lowercase()).is_some_and(|md| md.terminals() < nodes)).map(|m| format!("{m} has fewer than the {nodes} terminals of this line")).collect();
    let state = if !short.is_empty() {
        format!("; of those loaded, {}", short.join(" and "))
    } else if loaded.is_empty() {
        ", which is not loaded (no library is loaded)".to_string()
    } else {
        format!(", which is not loaded (loaded: {})", loaded.join(", "))
    };
    format!(" A compiled model stands for a card of this level: the module {} of an OSDI library{state}. Compile the model's Verilog-A source and load the library with .osdi FILE; {row} names another module for this level", modules.join(" or "))
}

fn cryo_instance(model:&RawModel, base:&Card, pairs:&[(String,String)], scope:&mut Scope, nodes:[Node;4]) -> Result<Kind> {
    let mut fields=serde_json::to_value(base)?;
    for (k,v) in &model.params {
        if let Some((group,axis))=k.split_once('_').filter(|(g,_)| matches!(*g,"noise"|"shot")) {
            let values=v.split(':').map(|x| value(x,scope)).collect::<Result<Vec<_>>>()?;
            fields[group][axis]=serde_json::json!(values);
            continue;
        }
        fields[k]=if k=="polarity" { serde_json::Value::String(v.clone()) } else {
            let x=value(v,scope)?;
            anyhow::ensure!(x.is_finite(),"non-finite EKV parameter {k}");
            serde_json::json!(x)
        };
    }
    let mut card:Card=serde_json::from_value(fields)?;
    let mut width=card.width_um*1e-6;
    let mut mult=1.;
    for (k,v) in pairs {
        let x=value(v,scope)?;
        anyhow::ensure!(x.is_finite(),"EKV {k} must be finite");
        match k.as_str() {
            // delvto shifts the magnitude of threshold for either polarity.
            // factuo scales the current factor without scaling gate charge.
            "delvto" => card.vth0+=x,
            "factuo" if x>0. => card.beta0*=x,
            "w" if x>0. => width=x,
            "m" if x>0. => mult=x,
            "l" if x>0. => {
                let length=card.length_um.ok_or_else(|| anyhow!("EKV card has no reference length for instance L"))?*1e-6;
                anyhow::ensure!((x-length).abs()<=1e-12*length,"EKV instance length differs from extracted length {length} m");
            }
            "w"|"m"|"l"|"factuo" => bail!("EKV {k} must be finite and positive"),
            _ => bail!("unsupported EKV instance parameter {k}"),
        }
    }
    card.validate()?;
    let scale=mult*(width/(card.width_um*1e-6));
    Ok(Kind::CryoEkv { nodes,card:Box::new(card),scale })
}

// Like compact-card vectors, diode table entries are separated by colons.
fn diode_model(raw:&mut RawModel,scope:&mut Scope,wavelength:Option<f64>,name:&str,warnings:&mut Vec<String>) -> Result<DiodeModel> {
    // the built-in diode is the junction diode of SPICE (level 1): a card of another level would be read as one
    let mut number=|key:&str,default:f64| -> Result<f64> {
        raw.params.iter().find(|(k,_)| k==key).map_or(Ok(default),|(_,v)| value(v,scope).with_context(|| format!(".model {name}, parameter {key}")))
    };
    let level=number("level",1.)?;
    if level!=1. {
        let which=match level as i64 {
            3 => " (the diode with geometry scaling of ngspice and HSPICE)",
            200 => " (JUNCAP200)",
            2002 => " (diode_cmc)",
            _ => "",
        };
        bail!("model {name} is a diode model of level {level}{which}, which is not built in: the built-in diode is the junction diode of SPICE (level 1). A model that is published as Verilog-A can be compiled to OSDI and used as an N device");
    }
    anyhow::ensure!(matches!(number("tlev",0.)?,0.|1.|2.),"model {name}: tlev must be 0, 1 or 2");
    anyhow::ensure!(matches!(number("tlevc",0.)?,0.|1.),"model {name}: tlevc must be 0 (capacitances follow the energy gap) or 1 (linear coefficients cta, ctp, tpb, tphp)");
    let mut take=|key:&str| -> Result<Vec<f64>> {
        let Some(i)=raw.params.iter().position(|(k,_)| k==key) else {return Ok(vec![])};
        let entries=raw.params.remove(i).1.split(':').map(|s| value(s,scope)).collect::<Result<Vec<_>>>()?;
        anyhow::ensure!(!entries.is_empty() && entries.iter().all(|x| x.is_finite()),"{name}: invalid {key} table");
        Ok(entries)
    };
    let bias=take("bias_v")?;
    let waves=take("wavelength_nm")?;
    let dark=take("idark")?;
    let cap=take("capacitance")?;
    let response=take("responsivity")?;
    anyhow::ensure!([&bias,&waves].iter().all(|a| a.windows(2).all(|w| w[1]>w[0])) && waves.iter().all(|w| *w>0.),
        "{name}: diode axes must increase and wavelengths must be positive");
    let curve=|values:Vec<f64>| -> Result<Vec<[f64;2]>> {
        anyhow::ensure!(values.is_empty() || !bias.is_empty() && values.len()==bias.len(),"{name}: diode curve needs one value per bias_v");
        Ok(bias.iter().zip(values).map(|(&v,y)| [v,y]).collect())
    };
    anyhow::ensure!(cap.iter().chain(&response).all(|v| *v>=0.),"{name}: negative capacitance or responsivity");
    let mut model=DiodeModel::from_params(&model_params(raw,scope,DIODE_KEYS,&[],name,warnings)?);
    model.dark_curve=curve(dark)?;
    model.capacitance_curve=curve(cap)?;
    let cols=waves.len().max(1);
    if !response.is_empty() {
        anyhow::ensure!(response.len()==cols || response.len()==cols*bias.len(),"{name}: invalid responsivity table shape");
        let mut values=vec![];
        for row in response.chunks(cols) {
            let r=if cols==1 {row[0]} else {
                let w=wavelength.ok_or_else(|| anyhow!("{name}: a spectral diode needs instance wavelength_nm"))?;
                anyhow::ensure!(w>=waves[0] && w<=waves[cols-1],"{name}: wavelength outside responsivity table");
                let points:Vec<_>=waves.iter().zip(row).map(|(&x,&y)| [x,y]).collect();
                crate::models::curve_value(&points,w).0
            };
            values.push(r);
        }
        model.responsivity=if values.len()==1 {vec![[0.,values[0]]]} else {curve(values)?};
    } else {anyhow::ensure!(waves.is_empty(),"{name}: wavelength_nm needs responsivity");}
    Ok(model)
}

fn model_params(m: &RawModel, scope: &mut Scope, known: &[&str], ignored: &[&str], name: &str, warnings: &mut Vec<String>) -> Result<HashMap<String, f64>> {
    let mut p = HashMap::new();
    for (k, v) in &m.params {
        let x = value(v, scope).with_context(|| format!(".model {name}, parameter {k}"))?;
        if known.contains(&k.as_str()) {
            p.insert(k.clone(), x);
        } else if ignored.contains(&k.as_str()) {
            warnings.push(format!(".model {name}: parameter {k} is read but not modelled"));
        } else {
            warnings.push(format!(".model {name}: unknown parameter {k} ignored"));
        }
    }
    Ok(p)
}

/// The values per length of a model card for uniform lines and its length: `ltra` (`len`), or `txl` (`length`).
fn line_card(ctx: &mut Ctx, line: &str, name: &str, kinds: &[&str], scope: &mut Scope) -> Result<([f64; 4], Option<f64>)> {
    let m = model(ctx, name, scope).ok_or_else(|| anyhow!("{line}: model {name:?} is not defined"))?;
    if !kinds.contains(&m.kind.as_str()) {
        bail!("{line}: model {name:?} is of the type {}; this element takes {}", m.kind, kinds.join(" or "));
    }
    // (`rel`, `abs`, `compactrel` and `compactabs` set how SPICE steps in time and shortens its convolution)
    let known = ["r", "l", "g", "c", "len", "length", "rel", "abs", "compactrel", "compactabs"];
    let known = if m.kind == "ltra" { &known[..] } else { &known[..6] };
    let mut warnings = vec![];
    let p = model_params(&m, scope, known, &[], name, &mut warnings)?;
    ctx.circuit.warnings.extend(warnings);
    Ok((["r", "l", "g", "c"].map(|k| p.get(k).copied().unwrap_or(0.0)), p.get("len").or(p.get("length")).copied()))
}

/// The matrices of a `cpl` model for `n` conductors (r, l, g and c per length, row-major) and its length.
fn coupled_card(ctx: &mut Ctx, line: &str, name: &str, n: usize, scope: &mut Scope) -> Result<([Vec<f64>; 4], Option<f64>)> {
    let m = model(ctx, name, scope).ok_or_else(|| anyhow!("{line}: model {name:?} is not defined"))?;
    if m.kind != "cpl" {
        bail!("{line}: model {name:?} is of the type {}; this element takes cpl", m.kind);
    }
    let mut lists: HashMap<&str, Vec<f64>> = HashMap::new();
    for (k, v) in &m.params {
        if !["r", "l", "g", "c", "length", "len"].contains(&k.as_str()) {
            ctx.circuit.warnings.push(format!(".model {name}: unknown parameter {k} ignored"));
            continue;
        }
        let list = tokens(v).iter().map(|t| value(t, scope)).collect::<Result<Vec<f64>>>().with_context(|| format!(".model {name}, parameter {k}"))?;
        lists.insert(k, list);
    }
    let mut full = |k: &str| -> Result<Vec<f64>> {
        let v = lists.get(k).ok_or_else(|| anyhow!("{line}: the model {name} has no {k} (the upper triangle of its matrix, row by row)"))?;
        if v.len() != n * (n + 1) / 2 {
            bail!("{line}: the {k} of the model {name} has {} values; the upper triangle of the matrix of {n} conductors has {}", v.len(), n * (n + 1) / 2);
        }
        let entry = |i: usize, j: usize| v[i * n + j - i * (i + 1) / 2];
        // (of l the coupling adds to the flux; of c and g the terms beside the diagonal are minus what lies between
        // two conductors)
        if matches!(k, "c" | "g") && (0..n).any(|i| (i + 1..n).any(|j| entry(i, j) > 0.0)) {
            ctx.circuit.warnings.push(format!(".model {name}: a value of {k} beside the diagonal is positive; the matrix is that of Maxwell, with minus the {} between two conductors there and the sum of all at a conductor on the diagonal", if k == "c" { "capacitance" } else { "conductance" }));
        }
        Ok((0..n * n).map(|e| entry((e / n).min(e % n), (e / n).max(e % n))).collect())
    };
    let matrices = [full("r")?, full("l")?, full("g")?, full("c")?];
    Ok((matrices, lists.get("length").or(lists.get("len")).map(|v| v[0])))
}

fn node(ctx: &mut Ctx, name: &str, prefix: &str, map: &HashMap<String, String>) -> Node {
    if let Some(actual) = map.get(name) {
        return ctx.circuit.node(actual);
    }
    if name == "0" || name == "gnd" || name == "gnd!" || ctx.globals.contains(name) {
        return ctx.circuit.node(name);
    }
    ctx.circuit.node(&format!("{prefix}{name}"))
}

/// The actual (top-level) name of a node used inside a subcircuit.
fn node_name(ctx: &Ctx, name: &str, prefix: &str, map: &HashMap<String, String>) -> String {
    if let Some(actual) = map.get(name) {
        return actual.clone();
    }
    if name == "0" || name == "gnd" || name == "gnd!" || ctx.globals.contains(name) {
        return name.to_string();
    }
    format!("{prefix}{name}")
}

/// Waveforms of SPICE that are not read.
const UNREAD_WAVES: &[&str] = &["trnoise", "trrandom", "external"];
/// The inputs of the distortion analysis (`distof1 [mag [phase]]`), which only `.disto` uses.
const DISTORTION: &[&str] = &["distof1", "distof2"];

/// The waveform that a word of a source line names. HSPICE shortens PULSE
/// to PU and writes PL for a piecewise-linear source with the value before
/// the time; these short words, and AM, stand back when the netlist has a
/// parameter of that name.
fn waveform(word: &str, scope: &Scope) -> Option<&'static str> {
    Some(match word {
        "pulse" => "pulse",
        "sin" => "sin",
        "exp" => "exp",
        "pwl" => "pwl",
        "sffm" => "sffm",
        "pu" | "pul" | "puls" if scope.get(word).is_none() => "pulse",
        "pl" if scope.get(word).is_none() => "pl",
        "am" if scope.get(word).is_none() => "am",
        _ => return None,
    })
}

fn read_source(toks: &[String], scope: &mut Scope, line: &str) -> Result<Source> {
    let mut s = Source::default();
    let mut i = 0;
    let is_key = |t: &str, scope: &Scope| t == "dc" || t == "ac" || waveform(t, scope).is_some() || UNREAD_WAVES.contains(&t) || DISTORTION.contains(&t);
    while i < toks.len() {
        let t = toks[i].as_str();
        if t == "dc" {
            s.dc = value(toks.get(i + 1).ok_or_else(|| anyhow!("{line}: DC value missing"))?, scope)?;
            i += 2;
        } else if t == "ac" {
            i += 1;
            s.ac_mag = 1.0;
            if i < toks.len() && !is_key(&toks[i], scope) {
                s.ac_mag = value(&toks[i], scope)?;
                i += 1;
                if i < toks.len() && !is_key(&toks[i], scope) {
                    s.ac_phase = value(&toks[i], scope)?;
                    i += 1;
                }
            }
        } else if let Some(w) = waveform(t, scope) {
            let pwl = matches!(w, "pwl" | "pl");
            // the numbers of the waveform; after those of a PWL its options `r =` and `td =` may follow
            let ends = |t: &str, scope: &Scope| is_key(t, scope) || (pwl && matches!(t, "r" | "td"));
            let mut a = vec![];
            i += 1;
            while i < toks.len() && !ends(&toks[i], scope) {
                a.push(value(&toks[i], scope).with_context(|| line.to_string())?);
                i += 1;
            }
            // (a parameter that is left out is zero here: it takes its default when the waveform is evaluated)
            let g = |k: usize| a.get(k).copied().unwrap_or(0.0);
            let most = |n: usize| -> Result<()> {
                if a.len() > n { bail!("{line}: {} takes at most {n} numbers, {} are given", w.to_ascii_uppercase(), a.len()) } else { Ok(()) }
            };
            s.wave = Some(match w {
                "pulse" => {
                    most(8)?;
                    if g(7) < 0.0 || g(7).fract() != 0.0 {
                        bail!("{line}: the eighth number of PULSE is the number of pulses, a whole number (0: without end), not {}", g(7));
                    }
                    Waveform::Pulse { v1: g(0), v2: g(1), td: g(2), tr: g(3), tf: g(4), pw: g(5), per: g(6), np: g(7) }
                }
                "sin" => {
                    most(6)?;
                    Waveform::Sin { vo: g(0), va: g(1), freq: g(2), td: g(3), theta: g(4), phase: g(5) }
                }
                "exp" => {
                    most(6)?;
                    Waveform::Exp { v1: g(0), v2: g(1), td1: g(2), tau1: g(3), td2: g(4), tau2: g(5) }
                }
                "sffm" => {
                    most(8)?;
                    Waveform::Sffm { vo: g(0), va: g(1), fm: g(2), mdi: a.get(3).copied().unwrap_or(90.0), fc: g(4), td: g(5), phasem: g(6), phasec: g(7) }
                }
                "am" => {
                    most(8)?;
                    Waveform::Am { vo: g(0), vmo: g(1), vma: a.get(2).copied().unwrap_or(1.0), fm: g(3), fc: g(4), td: g(5), phasem: g(6), phasec: g(7) }
                }
                _ => {
                    if a.is_empty() || a.len() % 2 != 0 {
                        bail!("{line}: {} needs pairs of time and value", w.to_ascii_uppercase());
                    }
                    // (PL: the value stands before its time)
                    let mut points: Vec<(f64, f64)> = a.chunks(2).map(|c| if w == "pl" { (c[1], c[0]) } else { (c[0], c[1]) }).collect();
                    let (mut repeat, mut delay) = (None, 0.0);
                    while i < toks.len() && matches!(toks[i].as_str(), "r" | "td") {
                        let key = toks[i].as_str();
                        i += 1;
                        let x = match toks.get(i).filter(|t| !ends(t, scope)) {
                            Some(t) => {
                                i += 1;
                                Some(value(t, scope).with_context(|| line.to_string())?)
                            }
                            None => None,
                        };
                        match (key, x) {
                            // (r without a value: the whole sequence, as HSPICE has it)
                            ("r", x) => repeat = Some(x.unwrap_or(points[0].0)),
                            (_, Some(x)) => delay = x,
                            _ => bail!("{line}: td needs a value"),
                        }
                    }
                    let last = points[points.len() - 1].0;
                    // r = -1: no repetition
                    if let Some(r) = repeat.filter(|r| *r >= 0.0)
                        && (r >= last || (r != 0.0 && !points.iter().any(|p| (p.0 - r).abs() <= 1e-9 * last.abs())))
                    {
                        bail!("{line}: r = {r} is not one of the time points before the last one (the part from r to the last point is repeated; r = 0 repeats all of it)");
                    }
                    for p in &mut points {
                        p.0 += delay;
                    }
                    match repeat.filter(|r| *r >= 0.0) {
                        Some(r) => Waveform::PwlRepeat { points, from: r + delay },
                        None => Waveform::Pwl { points },
                    }
                }
            });
        } else if DISTORTION.contains(&t) {
            i += 1;
            for _ in 0..2 {
                if i < toks.len() && !is_key(&toks[i], scope) {
                    value(&toks[i], scope).with_context(|| line.to_string())?;
                    i += 1;
                }
            }
        } else if UNREAD_WAVES.contains(&t) {
            bail!("{line}: the waveform {t} is not supported (the waveforms are pulse, sin, exp, pwl, sffm and am){}", if t == "trnoise" { "; noise in the time domain is the analysis .trannoise" } else { "" });
        } else {
            s.dc = match value(t, scope) {
                Ok(v) => v,
                // a bare word that is no parameter
                Err(e) if e.downcast_ref::<UnknownName>().is_some_and(|u| u.name == t) => bail!("{line}: {t:?} is not a value, a parameter or a waveform (the waveforms are pulse, sin, exp, pwl, sffm and am)"),
                Err(e) => return Err(e.context(line.to_string())),
            };
            i += 1;
        }
    }
    Ok(s)
}

/// `v(a)` and `v(a,b)` references in a raw line: (node, reference node or "0").
fn voltage_refs(line: &str) -> Vec<(String, String)> {
    let mut out = vec![];
    let mut rest = line;
    while let Some(p) = rest.find("v(") {
        let after = &rest[p + 2..];
        let Some(q) = after.find(')') else { break };
        let inner: Vec<&str> = after[..q].split(',').map(|s| s.trim()).collect();
        out.push((inner[0].to_string(), inner.get(1).unwrap_or(&"0").to_string()));
        rest = &after[q + 1..];
    }
    out
}

fn sweep_kind(s: &str) -> Result<SweepKind> {
    Ok(match s {
        "dec" => SweepKind::Dec,
        "oct" => SweepKind::Oct,
        "lin" => SweepKind::Lin,
        _ => bail!("sweep type {s:?}: use dec, oct or lin"),
    })
}

/// What shows that a line is written in the Spectre netlist language, if something does.
fn spectre(line: &str) -> Option<String> {
    const STATEMENTS: [&str; 18] = ["simulator", "parameters", "subckt", "ends", "model", "include", "ahdl_include", "global", "save", "ic", "nodeset", "library", "endlibrary", "section", "endsection", "statistics", "inline", "real"];
    const ANALYSES: [&str; 20] = ["dc", "ac", "tran", "noise", "sp", "xf", "stb", "pz", "pss", "pac", "pnoise", "pxf", "hb", "envlp", "sweep", "montecarlo", "options", "info", "alter", "altergroup"];
    let words: Vec<&str> = line.split_whitespace().collect();
    let first = *words.first()?;
    if STATEMENTS.contains(&first) {
        return Some(format!("the statement `{first}`"));
    }
    // an instance: name (nodes) master
    if let Some(open) = line.find('(')
        && line[..open].split_whitespace().count() == 1
        && let Some(close) = line[open..].find(')')
        && let Some(master) = line[open + close + 1..].split_whitespace().next()
        && master.starts_with(|c: char| c.is_ascii_alphabetic())
        && !master.contains('=')
    {
        return Some(format!("an instance with its nodes in parentheses and the master `{master}`"));
    }
    // an analysis or a control statement: name kind [parameter=value ...]
    if words.len() >= 2 && ANALYSES.contains(&words[1]) && words[2..].iter().all(|w| w.contains('=')) {
        return Some(format!("the statement `{}`, named {first}", words[1]));
    }
    None
}

/// Put the elements of a block of lines into the circuit and read its directives.
fn instantiate(lines: &[Line], scope: &mut Scope, prefix: &str, map: &HashMap<String, String>, ctx: &mut Ctx, depth: usize) -> Result<()> {
    let done = block(lines, scope, prefix, map, ctx, depth);
    // a line that cannot be read and has the form of another netlist language: say so
    if let Err(e) = &done
        && let Some(line) = lines.iter().find(|l| (l.file, l.no) == ctx.here)
        && let Some(what) = spectre(line)
        && !format!("{e:#}").contains("Spectre netlist language")
    {
        bail!("{line}: this looks like the Spectre netlist language ({what}), which is not read: a netlist is written in SPICE. Read as SPICE, the line gives: {e:#}");
    }
    done
}

fn block(lines: &[Line], scope: &mut Scope, prefix: &str, map: &HashMap<String, String>, ctx: &mut Ctx, depth: usize) -> Result<()> {
    if depth > 30 {
        bail!("subcircuits are nested deeper than 30 levels: one contains itself");
    }
    // The lines of a netlist stand in any order. The options and the temperature are read first (the
    // elements use them), the other directives after the elements, whose nodes and sources they name.
    let early = |head: &str| matches!(head, ".options" | ".option" | ".temp");
    if depth == 0 {
        for line in lines.iter().filter(|l| l.starts_with('.')) {
            let toks = tokens(line);
            if toks.first().is_some_and(|h| early(h)) {
                ctx.here = (line.file, line.no);
                directive(line, &toks, scope, ctx)?;
                ctx.take_notes(scope);
            }
        }
    }
    for line in lines {
        ctx.take_notes(scope);
        ctx.here = (line.file, line.no);
        let toks = tokens(line);
        if toks.is_empty() {
            continue;
        }
        let head = toks[0].as_str();
        if head.starts_with('.') {
            continue;
        }
        // `simulator lang=spice` heads the SPICE part of a file written for Spectre: nothing to do
        if head == "simulator" {
            let compact: String = line.split_whitespace().collect();
            if compact.starts_with("simulatorlang=spice") {
                continue;
            }
            if compact.starts_with("simulatorlang=") {
                bail!("{line}: the Spectre netlist language is not read: a netlist is written in SPICE (`simulator lang=spice` and the SPICE lines after it are read)");
            }
        }
        let name = format!("{prefix}{head}");
        let toks = if ctx.given.is_empty() { toks.clone() } else { with_given_parameters(toks.clone(), &name, ctx) };
        let (pos, pairs) = split_pairs(&toks);
        if let Some((file, no)) = ctx.names.insert(name.clone(), ctx.here) {
            bail!("{line}: the name {name} is used a second time; the first element of that name is at {} (the names of elements are their identity: give one of them another name)", place(&ctx.files, file, no));
        }
        // the block stands `mult` times in parallel: every element of it does
        let mult = ctx.mult;
        // the `name = value` pairs that the element asks for; the others are reported below
        let asked = std::cell::RefCell::new(vec![false; pairs.len()]);
        let pair = |k: &str| {
            pairs.iter().position(|(a, _)| a == k).map(|i| {
                asked.borrow_mut()[i] = true;
                pairs[i].1.clone()
            })
        };
        // words after the last one the element takes
        let mut ignored: Vec<String> = vec![];
        let need = |n: usize| -> Result<()> {
            if pos.len() < n { bail!("{line}: too few fields") } else { Ok(()) }
        };
        let kind = head.chars().next().unwrap();
        // (what the element is called where a word on its line is not used)
        let mut called = kind;
        'element: {
        match kind {
            'r' | 'c' | 'l' => {
                need(3)?;
                let (a, b) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let key = kind.to_string();
                // a capacitor given by its charge (`C1 a b q = '1n * v(a, b)'`): the charge of a behavioural source
                let given = ctx.value_given(&name).map(|x| format!("{x:e}"));
                if let Some(q) = pair("q").filter(|_| kind == 'c' && pos.len() == 3 && given.is_none()) {
                    let m = mult * match pair("m") {
                        Some(x) => value(&x, scope).with_context(|| line.to_string())?,
                        None => 1.0,
                    };
                    let prog = formula(&times_formula(m, &q), scope, prefix, map, ctx, line)?;
                    let d = ctx.circuit.add(&name, Kind::Behav { p: a, n: b, mode: BMode::Charge, prog });
                    if mult != 1.0 {
                        ctx.multiplied.push((d, mult));
                    }
                    break 'element;
                }
                // `tc = first, second` of a resistor: the second coefficient is a field of its own after the comma
                let mut words = toks.clone();
                let second = words.windows(2).position(|w| w[0] == "tc" && w[1] == "=").map(|at| at + 3).filter(|at| kind == 'r' && *at < words.len() && words.get(at + 1).is_none_or(|t| t != "=") && ctx.find_model(&words[*at]).is_none());
                let tc_second = second.map(|at| words.remove(at));
                let pos = split_pairs(&words).0;
                let num = |k: &str, scope: &mut Scope| -> Result<Option<f64>> { pair(k).map(|x| value(&x, scope).with_context(|| line.to_string())).transpose() };
                // what the line may say, whether or not it has a use here (a length beside a value); anything
                // else is reported, not dropped
                let known: &[&str] = match kind {
                    'r' => &["r", "value", "tc1", "tc2", "tc", "tce", "m", "scale", "temp", "dtemp", "noisy", "noise", "ac", "l", "w"],
                    'c' => &["c", "value", "ic", "tc1", "tc2", "m", "scale", "temp", "dtemp", "l", "w"],
                    _ => &["l", "value", "ic", "tc1", "tc2", "m", "scale", "temp", "dtemp"],
                };
                for k in known {
                    pair(k);
                }
                // a model of the material, before or after a value: a capacitor by its geometry and its dielectric
                // (`C1 a b cmim l=7u w=7u`), the semiconductor resistor of SPICE (`R1 a b rpoly l=20u w=2u`)
                // (PSpice writes the types in full)
                let long = if kind == 'r' { "res" } else { "cap" };
                let model_at = (3..pos.len().min(5)).find(|i| kind != 'l' && ctx.find_model(&pos[*i]).is_some_and(|(_, m)| m.kind == key || m.kind == long));
                let value_at = (3..pos.len().min(5)).find(|i| Some(*i) != model_at);
                ignored.extend(pos.iter().enumerate().skip(3).filter(|(i, _)| Some(*i) != model_at && Some(*i) != value_at).map(|(_, field)| field.clone()));
                let card = model_at.and_then(|i| model(ctx, &pos[i], scope).map(|m| (i, m)));
                let model = match card {
                    Some((i, m)) => {
                        let (keys, unmodelled): (&[&str], &[&str]) = if kind == 'r' { (RESISTOR_KEYS, RESISTOR_UNMODELLED) } else { (CAPACITOR_KEYS, &[]) };
                        Some(model_params(&m, scope, keys, unmodelled, &pos[i], &mut ctx.circuit.warnings)?)
                    }
                    None => None,
                };
                let of = |k: &str| model.as_ref().and_then(|p| p.get(k).copied());
                let raw = value_at.map(|i| pos[i].clone()).or_else(|| pair(&key)).or_else(|| pair("value"));
                let raw = given.or(raw);
                let (m, scale) = (num("m", scope)?.unwrap_or(1.0) * mult, num("scale", scope)?.unwrap_or(1.0));
                // (`.options scale`: the lengths on the line are in that unit)
                let unit = ctx.scale;
                // the coefficients of the line before those of the model; `tc` is a resistor's other way to write them
                let (mut tc1, mut tc2) = (num("tc1", scope)?, num("tc2", scope)?);
                if kind == 'r' {
                    tc1 = tc1.or(num("tc", scope)?);
                    if let Some(x) = &tc_second {
                        tc2 = tc2.or(Some(value(x, scope).with_context(|| line.to_string())?));
                    }
                }
                let (tc1, tc2) = (tc1.or(of("tc1")).unwrap_or(0.0), tc2.or(of("tc2")).unwrap_or(0.0));
                let mut own = Passive { temp: num("temp", scope)?, dtemp: num("dtemp", scope)?.unwrap_or(0.0), tnom: of("tnom"), ..Default::default() };
                // a value that is a formula of voltages or currents of the circuit
                let inner = raw.as_ref().map(|raw| unwrapped(raw));
                let inner = inner.filter(|t| of_the_circuit(t, scope));
                // a capacitance or an inductance written as a formula
                if let Some(inner) = inner.filter(|_| kind != 'r') {
                    if num("ic", scope)?.is_some() {
                        ctx.circuit.warnings.push(format!("{name}: ic = is not used by a capacitor or an inductor that is a formula (`.ic` gives a node its voltage)"));
                    }
                    let mut text = format!("({scale:e})*({inner})");
                    if tc1 != 0.0 || tc2 != 0.0 {
                        let t = own.temp.map_or(format!("(temper+({:e}))", own.dtemp), |t| format!("({t:e})"));
                        let dt = format!("({t}-({:e}))", own.tnom.unwrap_or(ctx.circuit.options.tnom));
                        text.push_str(&format!("*(1+({tc1:e})*{dt}+({tc2:e})*{dt}*{dt})"));
                    }
                    let prog = formula(&text, scope, prefix, map, ctx, line)?.differences();
                    let (mode, prog) = if kind == 'c' {
                        // I = m C dv/dt. A capacitance that is a function of its own voltage has a charge, its integral,
                        // and the current is the derivative of that one: no charge is lost over a cycle
                        if prog.only_of(&BVar::V(a, b)) {
                            (BMode::Charge, prog.integral(m))
                        } else if prog.only_of(&BVar::V(b, a)) {
                            (BMode::Charge, prog.integral(-m))
                        } else {
                            let dv = derivative(&name, Program::proportional(BVar::V(a, b), m, &format!("v({},{})", pos[1], pos[2])), false, ctx);
                            (BMode::Current, prog.times(dv))
                        }
                    } else {
                        // V = L di/dt with the current of one of the m inductors, and in the same way the flux of an
                        // inductance that is a function of its own current
                        let i = BVar::I(name.clone());
                        let prog = prog.scaled(&i, 1.0 / m);
                        if prog.only_of(&i) {
                            let dflux = derivative(&name, prog.integral(1.0 / m), false, ctx);
                            (BMode::Voltage, Program::proportional(dflux, 1.0, inner))
                        } else {
                            let di = derivative(&name, Program::proportional(i, 1.0 / m, &format!("i({head})")), false, ctx);
                            (BMode::Voltage, prog.times(di))
                        }
                    };
                    let d = ctx.circuit.add(&name, Kind::Behav { p: a, n: b, mode, prog });
                    if mult != 1.0 {
                        ctx.multiplied.push((d, mult));
                    }
                    break 'element;
                }
                let made = match kind {
                    'r' => {
                        own.tce = num("tce", scope)?.or(of("tce"));
                        own.noiseless = num("noisy", scope)?.or(num("noise", scope)?).is_some_and(|x| x == 0.0);
                        own.ac = num("ac", scope)?.map(|r| r * scale / m);
                        own.share = Some(scale / m).filter(|k| *k != 1.0);
                        // the formula of a resistor: the current v / r of a behavioural source
                        if let Some(inner) = inner {
                            if own.ac.take().is_some() {
                                ctx.circuit.warnings.push(format!("{name}: ac = is not used by a resistor that is a formula"));
                            }
                            let text = format!("({:e})*v({},{})/({inner})", m / scale, pos[1], pos[2]);
                            let prog = formula(&text, scope, prefix, map, ctx, line)?;
                            (own.tc1, own.tc2) = (tc1, tc2);
                            let d = ctx.circuit.add(&name, Kind::Behav { p: a, n: b, mode: BMode::Current, prog });
                            ctx.circuit.devices[d].passive = Some(own);
                            if mult != 1.0 {
                                ctx.multiplied.push((d, mult));
                            }
                            break 'element;
                        }
                        let r = match (&raw, model_at) {
                            (Some(raw), _) => value(raw, scope).with_context(|| line.to_string())?,
                            // sheet resistance times the squares that are left of the length and the width
                            (None, Some(i)) => {
                                let (rsh, l, w) = (of("rsh").unwrap_or(0.0), num("l", scope)?.map(|l| l * unit).unwrap_or(0.0), num("w", scope)?.map(|w| w * unit).or(of("defw")).unwrap_or(10e-6));
                                let (narrow, short) = (of("narrow").or(of("dw")).unwrap_or(0.0), of("short").or(of("dlr")).unwrap_or(0.0));
                                let r = if rsh * l * w > 0.0 { Some(rsh * (l - 2.0 * short) / (w - 2.0 * narrow)) } else { of("r").or(of("res")).or(of("resistance")) };
                                match r {
                                    Some(r) if r > 0.0 => r,
                                    Some(r) => bail!("{line}: the model {} gives this resistor {r} ohm", pos[i]),
                                    None => bail!("{line}: the model {} gives this resistor no resistance (a length l = with the sheet resistance rsh of the model, or r = in the model)", pos[i]),
                                }
                            }
                            (None, None) => bail!("{line}: value missing"),
                        };
                        if r == 0.0 {
                            bail!("{line}: a resistor of 0 ohm (use a 0 V source to measure a current)");
                        }
                        Kind::Resistor { a, b, r: r * scale / m, tc1, tc2 }
                    }
                    'c' => {
                        let c = match (&raw, model_at) {
                            (Some(raw), _) => value(raw, scope).with_context(|| line.to_string())?,
                            // the area times `cj` and the perimeter times `cjsw`
                            (None, Some(i)) => {
                                let (w, l) = (num("w", scope)?.map(|w| w * unit).or(of("defw")).unwrap_or(10e-6) - of("narrow").unwrap_or(0.0), num("l", scope)?.map(|l| l * unit).or(of("defl")).unwrap_or(0.0) - of("short").unwrap_or(0.0));
                                let c = of("cap").unwrap_or(of("cj").unwrap_or(0.0) * w * l + 2.0 * of("cjsw").unwrap_or(0.0) * (w + l));
                                if !(c * scale * m > 0.0) {
                                    bail!("{line}: the model {} gives this capacitor {} F (a length l = and a width w = are needed)", pos[i], c * scale * m);
                                }
                                c
                            }
                            (None, None) => bail!("{line}: value missing"),
                        };
                        Kind::Capacitor { a, b, c: c * scale * m, ic: num("ic", scope)?, tc1, tc2 }
                    }
                    _ => {
                        let l = value(raw.as_ref().ok_or_else(|| anyhow!("{line}: value missing"))?, scope).with_context(|| line.to_string())?;
                        (own.tc1, own.tc2) = (tc1, tc2);
                        Kind::Inductor { a, b, l: l * scale / m, ic: num("ic", scope)? }
                    }
                };
                let d = ctx.circuit.add(&name, made);
                if own != Passive::default() {
                    ctx.circuit.devices[d].passive = Some(own);
                }
            }
            'k' => {
                need(4)?;
                // (the coefficient is the first word after the inductors)
                if pos[3].starts_with('l') && scope.get(&pos[3]).is_none() && crate::expr::parse_number(&pos[3]).is_none() {
                    bail!("{line}: a coupling of more than two inductors is not supported: write one K line for each pair");
                }
                if let Some(core) = pos.get(4) {
                    bail!("{line}: the coupling names {core:?} after its coefficient, in other simulators the model of a magnetic core (saturation and hysteresis), which is not supported; without that word the coupling is linear");
                }
                let k = value(&pos[3], scope)?;
                if !(k.abs() <= 1.0) {
                    bail!("{line}: the coupling coefficient must lie between -1 and 1");
                }
                let d = ctx.circuit.add(&name, Kind::Mutual { l1: usize::MAX, l2: usize::MAX, k });
                ctx.pending.push((d, pos[1].clone(), prefix.to_string(), mult));
                ctx.pending.push((d, pos[2].clone(), prefix.to_string(), mult));
            }
            'v' | 'i' => {
                need(3)?;
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                // sources keep their token order: re-tokenise without pairing
                let mut words: Vec<String> = toks[3..].iter().filter(|t| *t != "=").cloned().collect();
                // an RF port: `portnum N [z0 R]` (the reference resistance is 50 ohm when not given)
                let mut port = None;
                if let Some(at) = words.iter().position(|w| w == "portnum") {
                    if kind != 'v' {
                        bail!("{line}: only a voltage source can be an RF port");
                    }
                    let num = value(words.get(at + 1).ok_or_else(|| anyhow!("{line}: portnum needs a number"))?, scope).with_context(|| line.to_string())?;
                    if num < 1.0 || num.fract() != 0.0 {
                        bail!("{line}: the number of a port is a whole number from 1");
                    }
                    words.drain(at..at + 2);
                    let mut z0 = 50.0;
                    if let Some(z) = words.iter().position(|w| w == "z0") {
                        z0 = value(words.get(z + 1).ok_or_else(|| anyhow!("{line}: z0 needs a value"))?, scope).with_context(|| line.to_string())?;
                        words.drain(z..z + 2);
                    }
                    if !(z0 > 0.0) {
                        bail!("{line}: the reference resistance of a port must be positive");
                    }
                    port = Some((num as usize, z0));
                }
                // `m = `: that many current sources in parallel
                let mut times = mult;
                if kind == 'i'
                    && let (Some(x), Some(at)) = (pair("m"), words.iter().position(|w| w == "m"))
                {
                    times *= value(&x, scope).with_context(|| line.to_string())?;
                    words.drain(at..(at + 2).min(words.len()));
                }
                asked.borrow_mut().fill(true);
                let mut src = read_source(&words, scope, line)?;
                if let Some(Waveform::Sffm { fm, fc, .. }) = src.wave
                    && fc > 0.0
                    && fm > fc
                {
                    ctx.warn(format!("{name}: sffm is read as sffm(vo va fm mdi fc), a carrier of {fc} Hz modulated at {fm} Hz, as in ngspice; SPICE3, HSPICE, PSpice and Xyce write the carrier third and the modulation fifth"));
                }
                if let Some(x) = ctx.value_given(&name) {
                    src.dc = x;
                }
                if kind == 'i' {
                    src.scale(times);
                }
                match port {
                    Some((num, z0)) => {
                        // the source behind its reference resistance
                        if ctx.circuit.ports.iter().any(|q| q.num == num) {
                            bail!("{line}: port {num} is defined twice");
                        }
                        let inner = ctx.circuit.node(&format!("{name}#port"));
                        ctx.circuit.add(&format!("{name}#z0"), Kind::Resistor { a: p, b: inner, r: z0, tc1: 0.0, tc2: 0.0 });
                        ctx.circuit.add(&name, Kind::Vsource { p: inner, n, src });
                        ctx.circuit.ports.push(Port { num, p, n, z0, source: name.clone() });
                    }
                    None => {
                        ctx.circuit.add(&name, if kind == 'v' { Kind::Vsource { p, n, src } } else { Kind::Isource { p, n, src } });
                    }
                }
            }
            'b' => {
                need(3)?;
                asked.borrow_mut().fill(true);
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let rest = rest_after(line, 3);
                let (key, text) = rest.split_once('=').ok_or_else(|| anyhow!("{line}: a B source takes V = ..., I = ... or Q = ..."))?;
                let mode = match key.trim() {
                    "v" => BMode::Voltage,
                    "i" => BMode::Current,
                    "q" => BMode::Charge,
                    other => bail!("{line}: a B source takes V = ..., I = ... or Q = ..., not {other:?} = ..."),
                };
                // `tc1 = ` and `tc2 = ` after the formula: its value times 1 + tc1 (T - Tnom) + tc2 (T - Tnom)^2
                let mut text = text.trim().to_string();
                let mut tc = [None, None];
                while let Some(eq) = text.rfind('=') {
                    let before = text[..eq].trim_end();
                    let at = before.rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map_or(0, |k| k + 1);
                    let which = match &before[at..] {
                        "tc1" => 0,
                        "tc2" => 1,
                        _ => break,
                    };
                    tc[which] = Some(value(text[eq + 1..].trim(), scope).with_context(|| line.to_string())?);
                    text.truncate(at);
                }
                if tc.iter().any(|t| t.is_some()) {
                    let (tc1, tc2, tnom) = (tc[0].unwrap_or(0.0), tc[1].unwrap_or(0.0), ctx.circuit.options.tnom);
                    text = format!("({text})*(1+({tc1:e})*(temper-({tnom:e}))+({tc2:e})*(temper-({tnom:e}))*(temper-({tnom:e})))");
                }
                let text = text.as_str();
                // (a current or a charge is taken as many times as the block stands in parallel)
                let prog = match mode {
                    BMode::Voltage => formula(text, scope, prefix, map, ctx, line)?,
                    _ if mult == 1.0 => formula(text, scope, prefix, map, ctx, line)?,
                    _ => formula(&times_formula(mult, text), scope, prefix, map, ctx, line)?,
                };
                let d = ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog });
                if mult != 1.0 {
                    ctx.multiplied.push((d, mult));
                }
            }
            't' => {
                need(5)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                let mut num = |k: &str| -> Result<Option<f64>> {
                    match pair(k) {
                        Some(x) => Ok(Some(value(&x, scope).with_context(|| line.to_string())?)),
                        None => Ok(None),
                    }
                };
                let z0 = num("z0")?.or(num("zo")?).ok_or_else(|| anyhow!("{line}: a transmission line needs z0 = (its characteristic impedance)"))?;
                let td = match num("td")? {
                    Some(td) => td,
                    None => {
                        // an electrical length at a frequency: nl wavelengths (a quarter by default) at f
                        let f = num("f")?.ok_or_else(|| anyhow!("{line}: a transmission line needs td = (its delay), or f = with nl ="))?;
                        num("nl")?.unwrap_or(0.25) / f
                    }
                };
                if !(z0 > 0.0) || !(td > 0.0) {
                    bail!("{line}: z0 and the delay of a transmission line must be positive");
                }
                ctx.circuit.add(&name, Kind::Tline { p1: n[0], n1: n[1], p2: n[2], n2: n[3], z0: z0 / mult, td });
                ignored.extend(pos.iter().skip(5).cloned());
            }
            // Oname p1+ p1- p2+ p2- model     with  .model model ltra r= l= g= c= len=
            // Yname p1 ref1 p2 ref2 model     with  .model model txl r= l= g= c= length=
            'o' | 'y' if kind == 'o' || pos.get(5).and_then(|m| ctx.find_model(m)).is_some_and(|(_, m)| m.kind == "txl") => {
                called = 'o';
                need(6)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                let (par, mut len) = line_card(ctx, line, &pos[5], if kind == 'o' { &["ltra"] } else { &["txl"] }, scope)?;
                if let Some(own) = if kind == 'y' { pair("len").or_else(|| pair("length")) } else { None } {
                    len = Some(value(&own, scope)?);
                }
                let len = len.ok_or_else(|| anyhow!("{line}: the model {} has no length ({} = )", pos[5], if kind == 'o' { "len" } else { "length" }))?;
                if len.is_nan() || len <= 0.0 || par.iter().any(|x| x.is_nan() || *x < 0.0) {
                    bail!("{line}: the length of a line must be positive, and r, l, g and c not negative");
                }
                // (m lines side by side)
                let [r, l, g, c] = [par[0] / mult, par[1] / mult, par[2] * mult, par[3] * mult].map(|x| vec![x]);
                crate::line::Line::new(1, &[r[0] * len], &[l[0] * len], &[g[0] * len], &[c[0] * len]).with_context(|| line.to_string())?;
                ctx.circuit.add(&name, Kind::Line { ports: vec![(n[0], n[1]), (n[2], n[3])], r, l, g, c, len });
                // (the numbers of ic= after the first are words of the line)
                ignored.extend(pos.iter().skip(6).filter(|_| !pairs.iter().any(|(k, _)| k == "ic")).cloned());
            }
            // Pname in1 ... inN ref1 out1 ... outN ref2 model [length=]     with  .model model cpl r= l= g= c= length=
            'p' => {
                need(6)?;
                let n = (pos.len() - 4) / 2;
                if pos.len() != 2 * n + 4 {
                    bail!("{line}: P takes the nodes of the conductors at one end and their reference, as many at the other end and theirs, then a cpl model");
                }
                let mut nodes = vec![];
                for name in &pos[1..pos.len() - 1] {
                    nodes.push(node(ctx, name, prefix, map));
                }
                let ports = [0, n + 1].into_iter().flat_map(|end| (0..n).map(move |k| (end + k, end + n))).map(|(p, r)| (nodes[p], nodes[r])).collect();
                let (matrices, mut len) = coupled_card(ctx, line, &pos[pos.len() - 1], n, scope)?;
                if let Some(own) = pair("length").or_else(|| pair("len")) {
                    len = Some(value(&own, scope)?);
                }
                let len = len.ok_or_else(|| anyhow!("{line}: the model {} has no length", pos[pos.len() - 1]))?;
                if len.is_nan() || len <= 0.0 {
                    bail!("{line}: the length of the lines must be positive");
                }
                // (m of them side by side)
                let [r, l, g, c] = matrices;
                let times = |m: Vec<f64>, factor: f64| m.into_iter().map(|x| x * factor).collect::<Vec<f64>>();
                let (r, l, g, c) = (times(r, 1.0 / mult), times(l, 1.0 / mult), times(g, mult), times(c, mult));
                let whole = [&r, &l, &g, &c].map(|m| m.iter().map(|x| x * len).collect::<Vec<f64>>());
                crate::line::Line::new(n, &whole[0], &whole[1], &whole[2], &whole[3]).with_context(|| line.to_string())?;
                ctx.circuit.add(&name, Kind::Line { ports, r, l, g, c, len });
            }
            'y' => {
                // YLIN name p1 n1 p2 n2 ... model      with  .model model LIN TSTONEFILE="file.s2p"
                // YLIN name p1 n1 p2 n2 ... file="file.s2p"
                if !head.starts_with("ylin") {
                    bail!("{line}: of the Y elements, YLIN (a linear N-port given by a Touchstone file) and a line with a txl model are supported");
                }
                if mult != 1.0 {
                    bail!("{line}: an S-parameter block inside a subcircuit instance with m = {mult} is not supported (the instance cannot be taken {mult} times in parallel)");
                }
                let mut nodes = pos[1..].to_vec();
                let (mut file, mut tol, mut order) = (pair("file").or_else(|| pair("tstonefile")), 1e-3, None);
                if file.is_none() {
                    let mname = nodes.pop().ok_or_else(|| anyhow!("{line}: YLIN takes the port nodes, then a model name or file = \"...\""))?;
                    let m = model(ctx, &mname, scope).ok_or_else(|| anyhow!("{line}: model {mname:?} is not defined"))?;
                    if m.kind != "lin" {
                        bail!("{line}: model {mname:?} is not a LIN model");
                    }
                    for (k, v) in &m.params {
                        match k.as_str() {
                            "tstonefile" | "file" => file = Some(v.clone()),
                            "tol" => tol = value(v, scope)?,
                            "order" => order = Some(value(v, scope)?),
                            other => ctx.circuit.warnings.push(format!("model {mname}: parameter {other} is not used")),
                        }
                    }
                }
                if let Some(v) = pair("tol") {
                    tol = value(&v, scope)?;
                }
                if let Some(v) = pair("order") {
                    order = Some(value(&v, scope)?);
                }
                if tol.is_nan() || tol <= 0.0 || order.is_some_and(|n| n.is_nan() || n < 1.0) {
                    bail!("{line}: tol must be positive and order at least one");
                }
                let file = file.ok_or_else(|| anyhow!("{line}: no Touchstone file is given (file = \"...\", or TSTONEFILE in the model)"))?;
                if nodes.is_empty() || nodes.len() % 2 != 0 {
                    bail!("{line}: YLIN takes two nodes per port");
                }
                let ports: Vec<(Node, Node)> = nodes.chunks(2).map(|c| (node(ctx, &c[0], prefix, map), node(ctx, &c[1], prefix, map))).collect();
                let path = ctx.base.join(file.trim_matches('"'));
                let net = crate::touchstone::Network::read(&path).with_context(|| line.to_string())?;
                if net.n != ports.len() {
                    bail!("{line}: {} holds a {}-port, {} ports are connected", path.display(), net.n, ports.len());
                }
                if net.freqs.len() < 4 {
                    bail!("{line}: {} has {} frequencies; at least four are needed to model the network between and beyond them", path.display(), net.freqs.len());
                }
                // the model of the operating point and of the transient analysis
                let model = crate::delayed::fit_cached(&net, tol, order.map(|n| n as usize)).with_context(|| line.to_string())?;
                if model.max_error > tol {
                    let (_, (i, j), f) = model.deviation(&net);
                    ctx.circuit.warnings.push(format!("{name}: the rational model of {} (order {}) deviates from the file by up to {:.2e}; the largest deviation is that of S{}{}{} at {f:.4e} Hz, the root-mean-square {:.2e}, tol = {tol:e} was asked for; the operating point and transient analyses use the model, the small-signal analyses the file", path.display(), model.order(), model.max_error, i + 1, if net.n > 9 { "," } else { "" }, j + 1, model.rms_error));
                }
                let excess = net.passivity_excess();
                if excess > crate::delayed::ACTIVE {
                    ctx.circuit.warnings.push(format!("{name}: the S-parameters of {} are not passive (largest singular value {:.4}): a transient analysis may be unstable", path.display(), 1.0 + excess));
                }
                if let Some(p) = net.unphysical_noise() {
                    ctx.circuit.warnings.push(format!("{name}: no two-port has the noise parameters of {} at {:e} Hz (a minimum noise factor above 1 + 4 Rn Gopt): the noise of the block may come out too small", path.display(), p.f));
                }
                ctx.circuit.add(&name, Kind::Nport { ports, net, model });
            }
            'e' | 'g' => {
                need(3)?;
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let mode = if kind == 'e' { BMode::Voltage } else { BMode::Current };
                let rest = rest_after(line, 3);
                // (`value = {...}`, or as PSpice writes it `value {...}`)
                let keyword = |k: &str| -> Option<&str> { rest.strip_prefix(k).map(str::trim_start).and_then(|r| r.strip_prefix('=').or_else(|| r.starts_with('{').then_some(r))) };
                if pos.get(3).map(String::as_str) == Some("poly") {
                    // POLY(n) c1+ c1- ... cn+ cn- p0 p1 ...
                    need(5)?;
                    asked.borrow_mut().fill(true);
                    let nd = value(&pos[4], scope)? as usize;
                    if nd == 0 || pos.len() < 5 + 2 * nd + 1 {
                        bail!("{line}: POLY(n) takes n pairs of controlling nodes, then the coefficients");
                    }
                    let vars: Vec<BVar> = (0..nd).map(|k| BVar::V(node(ctx, &pos[5 + 2 * k], prefix, map), node(ctx, &pos[6 + 2 * k], prefix, map))).collect();
                    // (a current is taken as many times as the block stands in parallel)
                    let times = if kind == 'g' { mult } else { 1.0 };
                    let mut coeffs = vec![];
                    for c in &pos[5 + 2 * nd..] {
                        coeffs.push(times * value(c, scope).with_context(|| line.to_string())?);
                    }
                    ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::poly(vars, &coeffs) });
                } else if let Some(text) = keyword("value").or_else(|| keyword("vol")).or_else(|| keyword("cur")) {
                    asked.borrow_mut().fill(true);
                    let prog = if kind == 'g' && mult != 1.0 { formula(&times_formula(mult, text), scope, prefix, map, ctx, line)? } else { formula(text, scope, prefix, map, ctx, line)? };
                    let d = ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog });
                    if mult != 1.0 {
                        ctx.multiplied.push((d, mult));
                    }
                } else if let Some(r) = rest.strip_prefix("table") {
                    // TABLE {expression} = (x1, y1) (x2, y2) ...
                    asked.borrow_mut().fill(true);
                    let r = r.trim_start();
                    let close = r.find('}').filter(|_| r.starts_with('{')).ok_or_else(|| anyhow!("{line}: TABLE takes {{expression}} = (x1, y1) (x2, y2) ..."))?;
                    let input = formula(&r[..=close], scope, prefix, map, ctx, line)?;
                    let mut nums = vec![];
                    for t in tokens(&r[close + 1..]).iter().filter(|t| *t != "=") {
                        nums.push(value(t, scope).with_context(|| line.to_string())?);
                    }
                    if nums.len() < 4 || nums.len() % 2 != 0 {
                        bail!("{line}: TABLE needs at least two (x, y) points");
                    }
                    let times = if kind == 'g' { mult } else { 1.0 };
                    let pts: Vec<(f64, f64)> = nums.chunks(2).map(|c| (c[0], times * c[1])).collect();
                    if pts.windows(2).any(|w| w[1].0 <= w[0].0) {
                        bail!("{line}: the abscissae of a TABLE must increase");
                    }
                    let d = ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::table_of(input, pts) });
                    if mult != 1.0 {
                        ctx.multiplied.push((d, mult));
                    }
                } else {
                    // HSPICE may name the kind of the source before the controlling nodes: `E1 out 0 VCVS in 0 3`
                    let at = if pos.get(3).map(String::as_str) == Some(if kind == 'e' { "vcvs" } else { "vccs" }) { 4 } else { 3 };
                    need(at + 3)?;
                    let v = value(&pos[at + 2], scope).with_context(|| line.to_string())?;
                    ignored.extend(pos.iter().skip(at + 3).cloned());
                    // `min =` and `max =` keep the output between two values (HSPICE)
                    let mut bound = |k: &str| -> Result<Option<f64>> {
                        match pair(k) {
                            Some(x) => Ok(Some(value(&x, scope).with_context(|| line.to_string())?)),
                            None => Ok(None),
                        }
                    };
                    let (lo, hi) = (bound("min")?, bound("max")?);
                    if lo.is_some() || hi.is_some() {
                        let mut text = format!("({v:e})*v({},{})", pos[at], pos[at + 1]);
                        if let Some(hi) = hi {
                            text = format!("min({text}, {hi:e})");
                        }
                        if let Some(lo) = lo {
                            text = format!("max({text}, {lo:e})");
                        }
                        if kind == 'g' && mult != 1.0 {
                            text = times_formula(mult, &text);
                        }
                        let prog = formula(&text, scope, prefix, map, ctx, line)?;
                        let d = ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog });
                        if mult != 1.0 {
                            ctx.multiplied.push((d, mult));
                        }
                    } else {
                        let (cp, cn) = (node(ctx, &pos[at], prefix, map), node(ctx, &pos[at + 1], prefix, map));
                        ctx.circuit.add(&name, if kind == 'e' { Kind::Vcvs { p, n, cp, cn, gain: v } } else { Kind::Vccs { p, n, cp, cn, gm: v * mult } });
                    }
                }
            }
            'f' | 'h' => {
                need(5)?;
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                if pos[3] == "poly" {
                    // POLY(n) v1 ... vn p0 p1 ...: the currents of n voltage sources
                    asked.borrow_mut().fill(true);
                    let nd = value(&pos[4], scope)? as usize;
                    if nd == 0 || pos.len() < 5 + nd + 1 {
                        bail!("{line}: POLY(n) takes n controlling voltage sources, then the coefficients");
                    }
                    let mut vars = vec![];
                    for k in 0..nd {
                        ctx.pending_cur.push((format!("{prefix}{}", pos[5 + k]), pos[5 + k].clone()));
                        vars.push(BVar::I(format!("{prefix}{}", pos[5 + k])));
                    }
                    let times = if kind == 'f' { mult } else { 1.0 };
                    let mut coeffs = vec![];
                    for c in &pos[5 + nd..] {
                        coeffs.push(times * value(c, scope).with_context(|| line.to_string())?);
                    }
                    let mode = if kind == 'f' { BMode::Current } else { BMode::Voltage };
                    let d = ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::poly(vars, &coeffs) });
                    if mult != 1.0 {
                        ctx.multiplied.push((d, mult));
                    }
                } else {
                    let v = value(&pos[4], scope)?;
                    ignored.extend(pos.iter().skip(5).cloned());
                    let d = ctx.circuit.add(&name, if kind == 'f' { Kind::Cccs { p, n, ctrl: usize::MAX, gain: v } } else { Kind::Ccvs { p, n, ctrl: usize::MAX, r: v } });
                    ctx.pending.push((d, pos[3].clone(), prefix.to_string(), mult));
                }
            }
            'd' => {
                need(4)?;
                let (a, k) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let mut m = model(ctx, &pos[3], scope).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[3]))?;
                if m.kind != "d" {
                    return Err(other_type(line, &pos[3], &m.kind, "a diode model"));
                }
                let wavelength=pair("wavelength_nm").map(|s| value(&s,scope)).transpose()?;
                let optical=pair("optical").map(|s| node(ctx,&s,prefix,map));
                let mut model=diode_model(&mut m,scope,wavelength,&pos[3],&mut ctx.circuit.warnings)?;
                anyhow::ensure!(optical.is_none() || !model.responsivity.is_empty(),"{name}: optical input requires responsivity");
                // (`off` only says where the search for the operating point starts)
                let area = match pos.get(4).filter(|x| x.as_str() != "off").cloned().or_else(|| pair("area")) {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                let mult = mult * match pair("m") {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                if let Some(x) = pair("pj") {
                    model.pj = value(&x, scope)? * mult;
                }
                model.off = pos.iter().skip(4).any(|x| x == "off");
                model.mult = mult;
                ctx.circuit.add(&name, Kind::Diode { a, k, model, optical, area: area * mult });
            }
            'q' => {
                need(5)?;
                // q c b e [s [t]] model [area]: the model is the first name after the three nodes that a .model line defines
                let model_at = (4..pos.len().min(7)).find(|i| ctx.find_model(&pos[*i]).is_some()).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[4]))?;
                let has_sub = model_at >= 5;
                let m = model(ctx, &pos[model_at], scope).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[model_at]))?;
                if m.kind != "npn" && m.kind != "pnp" {
                    return Err(other_type(line, &pos[model_at], &m.kind, "a bipolar transistor model"));
                }
                // the built-in transistor is the Gummel-Poon model: a model card of another level would be read as one
                let level = match m.params.iter().find(|(k, _)| k == "level") {
                    Some((_, v)) => value(v, scope).unwrap_or(1.0),
                    None => 1.0,
                };
                if level != 1.0 {
                    // a compiled module stands for the card: the nodes in the order of the line, the substrate at ground when the line has none
                    if let Some((row, module)) = level_row(ctx, &m.kind, level, model_at - 1) {
                        asked.borrow_mut().fill(true);
                        let mut nodes: Vec<Node> = pos[1..model_at].iter().map(|t| node(ctx, t, prefix, map)).collect();
                        if nodes.len() == 3 && module.terminals() > 3 {
                            nodes.push(0);
                        }
                        // the area factor is a number of devices in parallel (a module with a parameter `area` takes it itself)
                        let area = match pos.get(model_at + 1).filter(|x| x.as_str() != "off").cloned().or_else(|| pair("area")) {
                            Some(x) => value(&x, scope)?,
                            None => 1.0,
                        };
                        let own = module.param("area").is_some_and(|p| p.instance);
                        let mut pairs: Vec<(String, String)> = pairs.iter().filter(|(k, _)| k != "area").cloned().collect();
                        if own && area != 1.0 {
                            pairs.push(("area".into(), format!("{area:e}")));
                        }
                        let first = row_params(ctx, &row, &module);
                        let kind = compiled_device(ctx, scope, module, &pos[model_at], &m, DeviceLine { text: line, first: &first, used: &["level"], pairs: &pairs, nodes, lengths: &[], areas: &[], unit: 1.0, parallel: mult * if own { 1.0 } else { area }, strict: false })?;
                        ctx.circuit.add(&name, kind);
                        break 'element;
                    }
                }
                if level != 1.0 || model_at > 5 {
                    let which = match level as i64 {
                        4 | 9 => " (VBIC)",
                        8 => " (HICUM)",
                        6 => " (MEXTRAM)",
                        _ => "",
                    };
                    bail!("{line}: model {} is a bipolar transistor model of level {level}{which}, which is not built in: the built-in transistor is the Gummel-Poon model (level 1).{}", pos[model_at], level_hint(ctx, &m.kind, level, model_at - 1));
                }
                let (c, b, e) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map), node(ctx, &pos[3], prefix, map));
                let s = if has_sub { node(ctx, &pos[4], prefix, map) } else { 0 };
                let p = model_params(&m, scope, BJT_KEYS, &[], &pos[model_at], &mut ctx.circuit.warnings)?;
                // (`off` only says where the search for the operating point starts)
                let area = match pos.get(model_at + 1).filter(|x| x.as_str() != "off").cloned().or_else(|| pair("area")) {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                let mult = mult * match pair("m") {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                let mut model = BjtModel::from_params(&p, m.kind == "npn");
                model.off = pos.iter().skip(model_at + 1).any(|x| x == "off");
                if model.ptf != 0.0 && model.tf != 0.0 {
                    ctx.circuit.warnings.push(format!(".model {}: ptf, the excess phase, acts in the analyses over frequency (ac, sp, noise, stability, sens); those in time, the periodic ones and pz run without it", pos[model_at]));
                }
                ctx.circuit.add(&name, Kind::Bjt { c, b, e, s, model, area: area * mult });
            }
            'j' | 'z' => {
                need(5)?;
                // j d g s model [area] [off]: the JFET; z: the MESFET
                let (what, kinds, law) = if kind == 'j' { ("JFET", ["njf", "pjf"], "Shichman and Hodges with the doping-tail parameter b") } else { ("MESFET", ["nmf", "pmf"], "Statz et al.") };
                let m = model(ctx, &pos[4], scope).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[4]))?;
                if !kinds.contains(&m.kind.as_str()) {
                    bail!("{line}: model {:?} is not a {what} model (.model name {} or {})", pos[4], kinds[0], kinds[1]);
                }
                // one level of each is built in: a card of another level would be read as that one
                let level = match m.params.iter().find(|(k, _)| k == "level") {
                    Some((_, v)) => value(v, scope).unwrap_or(1.0),
                    None => 1.0,
                };
                if level != 1.0 {
                    bail!("{line}: model {} is a {what} model of level {level}, which is not built in: the built-in {what} is level 1 ({law}). A model that is published as Verilog-A can be compiled to OSDI and used as an N device", pos[4]);
                }
                let (d, g, s) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map), node(ctx, &pos[3], prefix, map));
                let p = model_params(&m, scope, if kind == 'j' { JFET_KEYS } else { MESFET_KEYS }, &[], &pos[4], &mut ctx.circuit.warnings)?;
                anyhow::ensure!(p.get("nlev").is_none_or(|n| matches!(*n, 0. | 1. | 2. | 3.)), "{line}: JFET nlev must be 0, 1, 2 or 3");
                anyhow::ensure!(p.get("pb").is_none_or(|pb| *pb > if kind == 'z' { 0.5 } else { 0.0 }), "{line}: model {}: the gate potential pb must be {}", pos[4], if kind == 'z' { "above 0.5 V" } else { "positive" });
                let area = match pos.get(5).filter(|x| x.as_str() != "off").cloned().or_else(|| pair("area")) {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                let mult = mult * match pair("m") {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                ctx.circuit.add(&name, Kind::Fet { d, g, s, model: FetModel::from_params(&p, &m.kind), area: area * mult });
            }
            'm' => {
                need(5)?;
                // (a VDMOS has three terminals: its model stands one word earlier)
                if let Some(v) = pos[4..pos.len().min(6)].iter().find(|w| ctx.find_model(w).is_some_and(|(_, m)| m.kind == "vdmos")) {
                    bail!("{line}: model {v} is a VDMOS model (a power MOSFET), which is not built in: the built-in MOSFETs are levels 1, 2 and 3");
                }
                need(6)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                // the card of that name, or of a model given in bins the card for this length and width
                let (card_name, m) = match model(ctx, &pos[5], scope) {
                    Some(m) => (pos[5].clone(), m),
                    None => {
                        let mut size = |k: &str| -> Result<f64> {
                            match pairs.iter().find(|(a, _)| a == k) {
                                Some((_, x)) => Ok(value(x, scope).with_context(|| line.to_string())? * ctx.scale),
                                None => Ok(1e-4),
                            }
                        };
                        let (l, mut w) = (size("l")?, size("w")?);
                        if ctx.wnflag && let Some((_, nf)) = pairs.iter().find(|(k, _)| k == "nf") {
                            w /= value(nf, scope).with_context(|| line.to_string())?;
                        }
                        binned_model(ctx, &pos[5], l, w, scope).with_context(|| line.to_string())?.ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[5]))?
                    }
                };
                if let Some(card)=&m.card {
                    asked.borrow_mut().fill(true);
                    anyhow::ensure!(pos.len()==6,"{line}: unexpected EKV instance fields");
                    let mut kind=cryo_instance(&m,card,&pairs,scope,[n[0],n[1],n[2],n[3]]).map_err(|e| anyhow!("{line}: {e:#}"))?;
                    if let Kind::CryoEkv { scale, .. } = &mut kind {
                        *scale *= mult;
                    }
                    ctx.circuit.add(&name,kind);
                    break 'element;
                }
                if m.kind != "nmos" && m.kind != "pmos" {
                    return Err(other_type(line, &card_name, &m.kind, "a MOSFET model"));
                }
                // (the level decides which parameters the card may have)
                let level = match m.params.iter().find(|(k, _)| k == "level") {
                    Some((_, v)) => value(v, scope).with_context(|| format!("{line}: the level of model {card_name}"))?,
                    None => 1.0,
                };
                if level != 1.0 && level != 2.0 && level != 3.0 {
                    let family = match level as i64 {
                        6 | 9 => "",
                        4 | 5 => " (BSIM1, BSIM2)",
                        8 | 49 => " (BSIM3)",
                        14 | 54 => " (BSIM4)",
                        10 | 55..=58 => " (BSIM-SOI)",
                        44 => " (EKV)",
                        45 => " (PSP)",
                        60 | 68 => " (HiSIM2)",
                        61 | 62 | 73 => " (HiSIM-HV)",
                        72 => " (BSIM-CMG)",
                        _ => "",
                    };
                    // a compiled module stands for the card: the lengths of the line are in the unit of `.options scale`
                    if let Some((row, module)) = level_row(ctx, &m.kind, level, 4) {
                        asked.borrow_mut().fill(true);
                        let first = row_params(ctx, &row, &module);
                        let kind = compiled_device(ctx, scope, module, &card_name, &m, DeviceLine { text: line, first: &first, used: &["level", "lmin", "lmax", "wmin", "wmax"], pairs: &pairs, nodes: n, lengths: &["l", "w", "pd", "ps", "sa", "sb", "sd", "sc"], areas: &["ad", "as"], unit: ctx.scale, parallel: mult, strict: false })?;
                        ctx.circuit.add(&name, kind);
                        break 'element;
                    }
                    let card = if card_name == pos[5] { format!("model {card_name}") } else { format!("model {card_name}, the bin of {} for this length and width,", pos[5]) };
                    bail!("{line}: MOSFET level {level}{family} is not implemented (levels 1, 2 and 3 are): {card} cannot be used.{}", level_hint(ctx, &m.kind, level, 4));
                }
                let (keys, unmodelled): (Vec<&str>, _) = match level as i64 {
                    1 => (MOS_KEYS.to_vec(), MOS_UNMODELLED),
                    2 => ([MOS_KEYS, MOS2_KEYS].concat(), MOS2_UNMODELLED),
                    _ => (MOS_KEYS.iter().filter(|k| **k != "lambda").chain(MOS3_KEYS).copied().collect(), MOS3_UNMODELLED),
                };
                let p = model_params(&m, scope, &keys, unmodelled, &card_name, &mut ctx.circuit.warnings)?;
                // (squares that a card without a sheet resistance has no use for)
                pair("nrd");
                pair("nrs");
                // (as SPICE: a substrate lighter than intrinsic silicon has no surface potential)
                anyhow::ensure!(p.get("nsub").is_none_or(|n| n * 1e6 > 1.45e16) || level == 1.0 && !p.contains_key("tox"), "{line}: model {card_name}: nsub is below the intrinsic concentration of silicon (1.45e10 /cm^3)");
                anyhow::ensure!(matches!(p.get("capmod").copied().unwrap_or(0.),0. | 1.),"{line}: level 1 capmod must be 0 (Meyer) or 1 (terminal charges)");
                anyhow::ensure!(level == 1.0 || p.get("capmod").copied().unwrap_or(0.) == 0., "{line}: model {card_name}: the terminal charges of capmod=1 are those of level 1 (level {level} has Meyer's capacitances)");
                anyhow::ensure!(level == 1.0 || p.get("tox").is_none_or(|t| *t > 0.0), "{line}: model {card_name}: tox must be positive");
                anyhow::ensure!(matches!(p.get("nlev").copied().unwrap_or(3.),0.|1.|2.|3.),"{line}: MOS nlev must be 0, 1, 2 or 3");
                // (`.options scale`: the lengths on the line are in that unit, the areas in its square)
                let unit = ctx.scale;
                let mut geom = |k: &str, d: f64, power: i32| -> Result<f64> {
                    match pair(k) {
                        Some(x) => Ok(value(&x, scope)? * unit.powi(power)),
                        None => Ok(d),
                    }
                };
                // (a size on the card stands for the one missing on the line, in metres whatever the scale, as in ngspice)
                let (w, l) = (geom("w", p.get("w").copied().unwrap_or(1e-4), 1)?, geom("l", p.get("l").copied().unwrap_or(1e-4), 1)?);
                let mut model = MosModel::from_params(&p, m.kind == "nmos");
                // squares of the sheet resistance in series with drain and source
                if let Some(rsh) = p.get("rsh") {
                    if !p.contains_key("rd") {
                        model.rd = rsh * geom("nrd", 1.0, 0)?;
                    }
                    if !p.contains_key("rs") {
                        model.rs = rsh * geom("nrs", 1.0, 0)?;
                    }
                }
                let kind = Kind::Mosfet { d: n[0], g: n[1], s: n[2], b: n[3], model, w, l, ad: geom("ad", 0.0, 2)?, as_: geom("as", 0.0, 2)?, pd: geom("pd", 0.0, 1)?, ps: geom("ps", 0.0, 1)?, m: geom("m", 1.0, 0)? * mult };
                ctx.circuit.add(&name, kind);
            }
            's' => {
                need(6)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                let m = model(ctx, &pos[5], scope).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[5]))?;
                if m.kind != "sw" && m.kind != "vswitch" {
                    bail!("{line}: model {:?} is not a switch model", pos[5]);
                }
                let p = model_params(&m, scope, SWITCH_KEYS, &[], &pos[5], &mut ctx.circuit.warnings)?;
                let mut model = SwitchModel::from_params(&p);
                model.ron /= mult;
                model.roff /= mult;
                ctx.circuit.add(&name, Kind::Switch { p: n[0], n: n[1], cp: n[2], cn: n[3], initially_on: pos.get(6).is_some_and(|s| s=="on"), model });
            }
            // a switch controlled by the current through a voltage source: `W1 n+ n- Vname model [on|off]`
            'w' => {
                // HSPICE gives the letter to its lossy line
                if let Some((k, _)) = pairs.iter().find(|(k, _)| matches!(k.as_str(), "rlgcmodel" | "rlgcfile" | "tabularmodel" | "umodel" | "fsmodel" | "smodel")) {
                    bail!("{line}: a lossy transmission line (element type 'w' with {k} =) is not supported; `Wname n+ n- Vname model` is a current-controlled switch");
                }
                need(5)?;
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let m = model(ctx, &pos[4], scope).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[4]))?;
                if m.kind != "csw" && m.kind != "iswitch" {
                    bail!("{line}: model {:?} is not a model of a current-controlled switch (csw)", pos[4]);
                }
                let mut model = SwitchModel::from_current_params(&model_params(&m, scope, CSWITCH_KEYS, &[], &pos[4], &mut ctx.circuit.warnings)?);
                model.ron /= mult;
                model.roff /= mult;
                let d = ctx.circuit.add(&name, Kind::CSwitch { p, n, ctrl: usize::MAX, initially_on: pos.get(5).is_some_and(|s| s == "on"), model });
                ctx.pending.push((d, pos[3].clone(), prefix.to_string(), mult));
            }
            'x' => {
                need(2)?;
                asked.borrow_mut().fill(true);
                let pos: Vec<String> = pos.into_iter().filter(|p| p != "params:").collect();
                let sub_name = pos.last().unwrap().clone();
                let (home, sub) = ctx.find_subckt(&sub_name).ok_or_else(|| anyhow!("{line}: subcircuit {sub_name:?} is not defined"))?;
                let actual = &pos[1..pos.len() - 1];
                if actual.len() != sub.ports.len() {
                    bail!("{line}: subcircuit {sub_name} has {} terminals, {} given", sub.ports.len(), actual.len());
                }
                let mut inner_map = HashMap::new();
                for (formal, act) in sub.ports.iter().zip(actual) {
                    inner_map.insert(formal.clone(), node_name(ctx, act, prefix, map));
                }
                // parameters: instance values (evaluated here) over the defaults (evaluated inside); the
                // functions inside are those of the place the subcircuit is defined in
                let mut inner = scope.inner();
                inner.rng = scope.rng.take();
                inner.funcs = ctx.blocks[home].funcs.clone();
                let mut given = HashMap::new();
                for (k, v) in &pairs {
                    let mut outer = scope.inner();
                    outer.rng = inner.rng.take();
                    given.insert(k.clone(), value(v, &mut outer).with_context(|| line.to_string())?);
                    inner.rng = outer.rng.take();
                }
                let own_temp = inner.own_temp || given.contains_key("temp") || sub.params.iter().any(|(k, _)| k == "temp");
                for (k, v) in &sub.params {
                    // (the default of a parameter `temp` may be the circuit temperature, `temp={temp}`)
                    inner.own_temp |= own_temp && k != "temp";
                    let x = match given.get(k) {
                        Some(x) => *x,
                        None => value(v, &mut inner).with_context(|| format!("subcircuit {sub_name}, parameter {k}"))?,
                    };
                    inner.params.insert(k.clone(), x);
                }
                for (k, x) in &given {
                    inner.params.insert(k.clone(), *x);
                }
                inner.own_temp = own_temp;
                // the block of this instance: what the subcircuit defines is seen inside it only, and around
                // it stands what the block of the subcircuit's definition sees
                if ctx.blocks[ctx.block].params.is_none() && !ctx.blocks[ctx.block].models.is_empty() {
                    ctx.blocks[ctx.block].params = Some(scope.params.clone());
                }
                let block = ctx.blocks.len();
                ctx.blocks.push(Block { outer: Some(home), ..Default::default() });
                // nested definitions and local parameters
                let mut body = vec![];
                let mut i = 0;
                while i < sub.lines.len() {
                    if sub.lines[i].starts_with(".subckt") {
                        let (n, s, next) = read_subckt(&sub.lines, i)?;
                        ctx.add_subckt(block, n, s);
                        i = next;
                    } else {
                        body.push(sub.lines[i].clone());
                        i += 1;
                    }
                }
                // (a value given on the instance line also stands over a `.param` of that name inside the
                // subcircuit: kits declare the parameters of a device there instead of on the `.subckt` line)
                block_funcs(&body, &mut inner, &mut ctx.here)?;
                ctx.blocks[block].funcs = inner.funcs.clone();
                let body = active_lines(&body, &mut inner, &given, &mut ctx.here).with_context(|| format!("in the subcircuit instance {name}"))?;
                ctx.here = (line.file, line.no);
                // the models of the block may be used above their definition
                let around = std::mem::replace(&mut ctx.block, block);
                for l in &body {
                    if l.starts_with(".model") {
                        ctx.here = (l.file, l.no);
                        read_model(l, ctx)?;
                    }
                }
                // `m = ` on the instance line: that many instances in parallel (ngspice manual 3.2.1), unless
                // the subcircuit has a parameter `m` of its own, which it then uses as it is written to
                let own = sub.params.iter().any(|(k, _)| k == "m") || (given.contains_key("m") && body.iter().any(|l| l.starts_with(".param") && split_pairs(&tokens(&whole_values(l))).1.iter().any(|(k, _)| k == "m")));
                let outer_mult = ctx.mult;
                if let Some(m) = given.get("m").filter(|_| !own) {
                    if m.is_nan() || *m <= 0.0 {
                        bail!("{line}: the multiplier m of a subcircuit instance must be positive, not {m}");
                    }
                    ctx.mult *= m;
                }
                instantiate(&body, &mut inner, &format!("{name}."), &inner_map, ctx, depth + 1)?;
                ctx.mult = outer_mult;
                ctx.block = around;
                ctx.blocks.truncate(block);
                scope.rng = inner.rng.take();
            }
            'n' => {
                need(3)?;
                asked.borrow_mut().fill(true);
                let model_name = pos.last().unwrap().clone();
                let m = model(ctx, &model_name, scope).ok_or_else(|| anyhow!("{line}: model {model_name:?} is not defined"))?;
                let module = ctx.osdi.get(&m.kind).cloned().ok_or_else(|| {
                    let known: Vec<&str> = ctx.osdi.keys().map(|k| k.as_str()).collect();
                    anyhow!("{line}: model {model_name:?} has the type {:?}, which is not a module of a loaded OSDI library ({}); load the library with .osdi FILE", m.kind, if known.is_empty() { "none is loaded".to_string() } else { format!("loaded: {}", known.join(", ")) })
                })?;
                let terminals = &pos[1..pos.len() - 1];
                if terminals.len() > module.terminals() {
                    bail!("{line}: {} has {} terminals, {} nodes are given", module.name(), module.terminals(), terminals.len());
                }
                let nodes: Vec<Node> = terminals.iter().map(|t| node(ctx, t, prefix, map)).collect();
                let kind = compiled_device(ctx, scope, module, &model_name, &m, DeviceLine { text: line, first: &[], used: &[], pairs: &pairs, nodes, lengths: &[], areas: &[], unit: 1.0, parallel: mult, strict: true })?;
                ctx.circuit.add(&name, kind);
            }
            other => bail!("{line}: element type {other:?} is not supported (supported: R C L K V I E G F H B T O P Y D Q J Z M S W X, and N for a model of an OSDI library)"),
        }
        }
        // what the line holds and the element does not take
        for ((k, _), _) in pairs.iter().zip(asked.borrow().iter()).filter(|(_, asked)| !**asked) {
            ctx.not_used(called, k, &name, true);
        }
        for word in &ignored {
            ctx.not_used(called, word, &name, false);
        }
    }
    ctx.take_notes(scope);
    if depth == 0 {
        for line in lines.iter().filter(|l| l.starts_with('.')) {
            let toks = tokens(line);
            if toks.first().is_some_and(|h| !early(h)) {
                ctx.here = (line.file, line.no);
                directive(line, &toks, scope, ctx)?;
                ctx.take_notes(scope);
            } else if toks.first().is_some_and(|h| h == ".temp") {
                ctx.here = (line.file, line.no);
                temperatures(line, &toks, scope, ctx)?;
            }
        }
    }
    Ok(())
}

fn directive(line: &str, toks: &[String], scope: &mut Scope, ctx: &mut Ctx) -> Result<()> {
    let head = toks[0].as_str();
    let num = |i: usize, scope: &mut Scope| -> Result<f64> { value(toks.get(i).ok_or_else(|| anyhow!("{line}: a value is missing"))?, scope).with_context(|| line.to_string()) };
    match head {
        ".param" | ".model" | ".func" | ".global" | ".title" | ".end" | ".endc" | ".osdi" | ".osdi_level" => {}
        ".phasenoise" => {
            let opts = ctx.circuit.analyses.iter().rev().find_map(|a| match a {Analysis::Pss(o) => Some(o.clone()), _ => None})
                .ok_or_else(|| anyhow!(".phasenoise needs a preceding oscillator .pss"))?;
            if !opts.oscillator { bail!(".phasenoise needs a free-running orbit"); }
            use crate::periodic::PhaseMethod;
            let (offsets,method)=match toks.last().map(String::as_str) {
                Some("dense") => (&toks[1..toks.len()-1],PhaseMethod::Dense),
                Some("iterative") => (&toks[1..toks.len()-1],PhaseMethod::Iterative),
                _ => (&toks[1..],PhaseMethod::Auto),
            };
            ctx.circuit.analyses.push(Analysis::PhaseNoise(opts,offsets.iter().map(|v| value(v,scope)).collect::<Result<_>>()?,method));
        }
        ".pac" | ".ptf" | ".pnoise" => {
            use crate::conversion::{Conversion,Probe};
            let card = toks[0].as_str();
            let opts = ctx.circuit.analyses.iter().rev().find_map(|a| match a {
                Analysis::Pss(o) => Some(o.clone()), _ => None,
            }).ok_or_else(|| anyhow!("{card} needs a preceding .pss card"))?;
            if opts.oscillator { bail!("{card} requires a driven PSS"); }
            let (mut args,out,reference) = if card==".pac" { (toks[1..].to_vec(),0,0) } else {
                let (a,b) = voltage_refs(line).into_iter().next().ok_or_else(|| anyhow!("{card} needs v(out[,ref])"))?;
                let node = |name:&str| ctx.circuit.find_node(name).ok_or_else(|| anyhow!("unknown node {name}"));
                (tokens(&line[line.find(')').unwrap()+1..]),node(&a)?,node(&b)?)
            };
            let mut method = crate::conversion::NoiseMethod::Time;
            if card==".pnoise" && args.last().is_some_and(|a| matches!(a.as_str(),"fourier"|"time"|"dense"|"gmres")) {
                method=match args.pop().unwrap().as_str() {
                    "fourier"=>crate::conversion::NoiseMethod::Fourier, "dense"=>crate::conversion::NoiseMethod::Dense,
                    "gmres"=>crate::conversion::NoiseMethod::Gmres, _=>crate::conversion::NoiseMethod::Time,
                };
            } else if card==".pnoise" && args.len()>=6 {
                // Existing netlists explicitly requesting a sideband truncation.
                method=crate::conversion::NoiseMethod::Fourier;
            }
            let probe = if card==".ptf" { Probe::Transfer {out,reference} } else {
                if args.is_empty() { bail!("{card} needs an input source"); }
                let input = args.remove(0);
                if card==".pac" { Probe::Ac(input) } else { Probe::Noise {out,reference,input,method,sample:None,flicker_band:None} }
            };
            if !(5..=6).contains(&args.len()) && !(card==".pnoise" && method!=crate::conversion::NoiseMethod::Fourier && args.len()==4) { bail!("{card} takes a sweep, points, fstart, fstop, sideband count and optional output band"); }
            let integer = |n:f64| -> Result<isize> { if !n.is_finite() || n.fract()!=0. { bail!("expected an integer, got {n}"); } Ok(n as isize) };
            let spec = Conversion {probe,kind:sweep_kind(&args[0])?,points:usize::try_from(integer(value(&args[1],scope)?)?)?,fstart:value(&args[2],scope)?,
                fstop:value(&args[3],scope)?,sidebands:args.get(4).map(|v| -> Result<usize> { Ok(usize::try_from(integer(value(v,scope)?)?)?) }).transpose()?.unwrap_or(0),output_band:args.get(5).map(|v| integer(value(v,scope)?)).transpose()?.unwrap_or(0)};
            ctx.circuit.analyses.push(Analysis::Conversion(opts,spec));
        }
        ".hb" => {
            let (pos,pairs)=split_pairs(toks);
            let tones=&pos[1..];
            let count=|n:f64| -> Result<usize> {
                anyhow::ensure!(n>=0. && n<usize::MAX as f64 && n.fract()==0.,"HB orders must be nonnegative integers");
                Ok(n as usize)
            };
            let (mut guard,mut tstab)=(0,0.);
            for (key,v) in pairs {
                match key.as_str() {
                    "guard" => guard=count(value(&v,scope)?)?,
                    "tstab" => tstab=value(&v,scope)?,
                    _ => anyhow::bail!("unknown HB option {key}"),
                }
            }
            anyhow::ensure!(matches!(tones.len(),2|4), ".hb frequency harmonics [frequency2 harmonics2] [guard=N] [tstab=T]");
            let mut frequencies=vec![]; let mut harmonics=vec![];
            for tone in tones.chunks_exact(2) {
                frequencies.push(value(&tone[0],scope)?);
                harmonics.push(count(value(&tone[1],scope)?)?);
            }
            ctx.circuit.analyses.push(Analysis::Hb(crate::harmonic::HbOptions {frequencies,harmonics,guard,tstab}));
        }
        ".pss" => {
            let (pos,pairs) = split_pairs(toks);
            let mut opts = crate::periodic::PssOptions::default();
            for token in &pos[1..] {
                match token.as_str() {
                    "osc" => opts.oscillator = true,
                    "auto" => {}
                    _ if opts.period.is_none() => opts.period = Some(value(token,scope)?),
                    _ => bail!("{line}: expected .pss [period|auto] [osc] [steps=N] [tstab=T] [phase=node] [method=gear|trap]"),
                }
            }
            for (k,v) in pairs {
                match k.as_str() {
                    "phase" => opts.phase = Some(v),
                    "steps" => {
                        let n = value(&v,scope)?;
                        if !(n >= 8.0 && n.fract() == 0.0 && n < usize::MAX as f64) { bail!("PSS steps must be an integer of at least eight"); }
                        opts.steps = n as usize;
                    }
                    "tstab" => opts.tstab = value(&v,scope)?,
                    "method" => opts.method = match v.to_ascii_lowercase().as_str() {
                        "gear" => crate::periodic::PssMethod::Gear,
                        "trap" => crate::periodic::PssMethod::Trap,
                        _ => bail!("PSS method must be gear or trap"),
                    },
                    _ => bail!("unknown PSS option {k}"),
                }
            }
            ctx.circuit.analyses.push(Analysis::Pss(opts));
        }
        ".op" => ctx.circuit.analyses.push(Analysis::Op),
        ".dc" => {
            let mut sweeps = vec![];
            let mut i = 1;
            while i + 3 < toks.len() {
                sweeps.push(DcSweep { source: toks[i].clone(), start: num(i + 1, scope)?, stop: num(i + 2, scope)?, step: num(i + 3, scope)? });
                i += 4;
            }
            if sweeps.is_empty() || i != toks.len() {
                bail!("{line}: .dc takes source start stop step (once or twice)");
            }
            ctx.circuit.analyses.push(Analysis::Dc { sweeps });
        }
        ".ac" => {
            if toks.len() < 5 {
                bail!("{line}: .ac takes dec|oct|lin points fstart fstop");
            }
            ctx.circuit.analyses.push(Analysis::Ac { kind: sweep_kind(&toks[1])?, points: num(2, scope)? as usize, fstart: num(3, scope)?, fstop: num(4, scope)? });
        }
        ".trannoise" => {
            let (pos,pairs)=split_pairs(toks);
            let uic=pos.last().is_some_and(|s| s=="uic");
            anyhow::ensure!(pos.len()==3+usize::from(uic),".trannoise step stop [uic] [seed=N] [fmin=Hz] [fmax=Hz] [tstart=s]");
            let mut o=crate::transient_noise::TransientNoise {tstep:value(&pos[1],scope)?,tstop:value(&pos[2],scope)?,
                tstart:0.,uic,seed:1,fmin:None,fmax:None,source:None,common_draws:false,antithetic:false};
            for (k,v) in pairs {
                match k.as_str() {
                    "source" => o.source=Some(v),
                    "common_draws" => o.common_draws=match v.as_str() {"1"|"true"=>true,"0"|"false"=>false,_=>bail!("common_draws must be true or false")},
                    "antithetic" => o.antithetic=match v.as_str() {"1"|"true"=>true,"0"|"false"=>false,_=>bail!("antithetic must be true or false")},
                    "seed" => o.seed=v.parse().context("noise seed must be an unsigned integer")?,
                    "fmin" => o.fmin=Some(value(&v,scope)?), "fmax" => o.fmax=Some(value(&v,scope)?),
                    "tstart" => o.tstart=value(&v,scope)?, _ => bail!("unknown transient-noise option {k}"),
                }
            }
            ctx.circuit.analyses.push(Analysis::TranNoise(o));
        }
        ".tran" => {
            let uic = toks.iter().any(|t| t == "uic");
            let nums: Vec<f64> = toks[1..].iter().filter(|t| *t != "uic").map(|t| value(t, scope)).collect::<Result<_>>().with_context(|| line.to_string())?;
            if nums.len() < 2 {
                bail!("{line}: .tran takes tstep tstop [tstart [tmax]] [uic]");
            }
            ctx.circuit.analyses.push(Analysis::Tran { tstep: nums[0], tstop: nums[1], tstart: nums.get(2).copied().unwrap_or(0.0), tmax: nums.get(3).copied(), uic });
        }
        ".sp" => {
            let noise = match toks.get(5) {
                None => Some(0.0),
                Some(_) => num(5, scope).ok(),
            };
            let (5 | 6, Some(noise)) = (toks.len(), noise.filter(|x| *x == 0.0 || *x == 1.0)) else {
                bail!("{line}: .sp takes dec|oct|lin points fstart fstop, and 1 after them for the noise parameters");
            };
            ctx.circuit.analyses.push(Analysis::Sp { kind: sweep_kind(&toks[1])?, points: num(2, scope)? as usize, fstart: num(3, scope)?, fstop: num(4, scope)?, noise: noise == 1.0 });
        }
        ".noise" => {
            let refs = voltage_refs(line);
            let (o, r) = refs.first().cloned().ok_or_else(|| anyhow!("{line}: .noise takes v(out[,ref]) source dec|oct|lin points fstart fstop"))?;
            let after = &line[line.find(')').unwrap() + 1..];
            let t = tokens(after);
            if t.len() < 5 {
                bail!("{line}: .noise takes v(out[,ref]) source dec|oct|lin points fstart fstop");
            }
            let (out, reference) = (ctx.circuit.find_node(&o).ok_or_else(|| anyhow!("{line}: node {o:?} does not exist"))?, ctx.circuit.find_node(&r).ok_or_else(|| anyhow!("{line}: node {r:?} does not exist"))?);
            ctx.circuit.analyses.push(Analysis::Noise { out, reference, input: t[0].clone(), kind: sweep_kind(&t[1])?, points: value(&t[2], scope)? as usize, fstart: value(&t[3], scope)?, fstop: value(&t[4], scope)? });
        }
        ".tf" if line[3..].trim_start().starts_with("i(") => {
            // the current of an element: `.tf i(vsense) source`
            let body = line[3..].trim_start();
            let end = body.find(')').ok_or_else(|| anyhow!("{line}: unbalanced parenthesis"))?;
            let branch = body[2..end].trim().to_string();
            if ctx.circuit.find_device(&branch).is_none() {
                bail!("{line}: element {branch:?} does not exist");
            }
            let input = tokens(&body[end + 1..]).first().cloned().ok_or_else(|| anyhow!("{line}: the input source is missing"))?;
            ctx.circuit.analyses.push(Analysis::TfCurrent { branch, input });
        }
        ".tf" => {
            let refs = voltage_refs(line);
            let (o, r) = refs.first().cloned().ok_or_else(|| anyhow!("{line}: .tf takes v(out[,ref]) or i(element), and a source"))?;
            let after = &line[line.find(')').unwrap() + 1..];
            let t = tokens(after);
            let (out, reference) = (ctx.circuit.find_node(&o).ok_or_else(|| anyhow!("{line}: node {o:?} does not exist"))?, ctx.circuit.find_node(&r).ok_or_else(|| anyhow!("{line}: node {r:?} does not exist"))?);
            ctx.circuit.analyses.push(Analysis::Tf { out, reference, input: t.first().cloned().ok_or_else(|| anyhow!("{line}: the input source is missing"))? });
        }
        // the form of Xyce, `.sens objfunc={...} param=...`, belongs to the analyses beside it
        ".sens" if split_pairs(toks).1.iter().any(|(k, _)| k == "objfunc" || k == "param") => {
            ctx.circuit.warnings.push(format!(".sens with objfunc= and param= is not supported and was skipped (.sens v(out) gives the sensitivities at the operating point): {line}"));
        }
        ".sens" => {
            // `.sens v(out[,ref]) | i(element) [dc | ac dec|oct|lin points fstart fstop]`
            let usage = ".sens takes v(out[,ref]) or i(element), and for the small-signal response ac dec|oct|lin points fstart fstop";
            let body = line[5..].trim_start();
            let end = body.find(')').ok_or_else(|| anyhow!("{line}: {usage}"))?;
            let output = if let Some(branch) = body[..end].strip_prefix("i(") {
                if ctx.circuit.find_device(branch.trim()).is_none() {
                    bail!("{line}: element {:?} does not exist", branch.trim());
                }
                vec![(format!("i({})", branch.trim()), 1.0)]
            } else {
                let (o, r) = voltage_refs(&body[..=end]).first().cloned().ok_or_else(|| anyhow!("{line}: {usage}"))?;
                let node = |n: &str| ctx.circuit.find_node(n).ok_or_else(|| anyhow!("{line}: node {n:?} does not exist"));
                crate::run::voltage(&ctx.circuit, node(&o)?, node(&r)?)
            };
            let t = tokens(&body[end + 1..]);
            let ac = match t.first().map(String::as_str) {
                None | Some("dc") if t.len() < 2 => None,
                Some("ac") if t.len() == 5 => Some((sweep_kind(&t[1])?, value(&t[2], scope)? as usize, value(&t[3], scope)?, value(&t[4], scope)?)),
                _ => bail!("{line}: {usage}"),
            };
            ctx.circuit.analyses.push(Analysis::Sens { output, ac });
        }
        ".pz" => {
            let refs = voltage_refs(line);
            let (o, r) = refs.first().cloned().ok_or_else(|| anyhow!("{line}: .pz takes v(out[,ref]) source"))?;
            let after = &line[line.find(')').unwrap() + 1..];
            let t = tokens(after);
            let (out, reference) = (ctx.circuit.find_node(&o).ok_or_else(|| anyhow!("{line}: node {o:?} does not exist"))?, ctx.circuit.find_node(&r).ok_or_else(|| anyhow!("{line}: node {r:?} does not exist"))?);
            ctx.circuit.analyses.push(Analysis::Pz { out, reference, input: t.first().cloned().ok_or_else(|| anyhow!("{line}: the input source is missing"))? });
        }
        ".temp" => {
            let t = num(1, scope)?;
            if t.is_nan() || t <= -273.15 {
                bail!("{line}: the temperature {t} C is not above absolute zero (-273.15 C)");
            }
            ctx.circuit.options.temp = ctx.temp.unwrap_or(t);
        }
        ".options" | ".option" => {
            let (pos, pairs) = split_pairs(toks);
            for (k, v) in pairs {
                let x = value(&v, scope).unwrap_or(f64::NAN);
                if k == "scale" {
                    // the unit of the lengths on element lines (HSPICE, ngspice): `w=10 l=1` with scale=1u
                    if x.is_nan() || x <= 0.0 {
                        bail!("{line}: scale must be a positive number");
                    }
                    ctx.scale = x;
                    continue;
                }
                if matches!(k.as_str(), "temp" | "tnom") && (x.is_nan() || x <= -273.15) {
                    bail!("{line}: {k} = {v} is not a temperature above absolute zero (-273.15 C)");
                }
                let o = &mut ctx.circuit.options;
                match k.as_str() {
                    "temp" => o.temp = ctx.temp.unwrap_or(x),
                    "tnom" => o.tnom = x,
                    "gmin" => o.gmin = x,
                    "reltol" => o.reltol = x,
                    "abstol" => o.abstol = x,
                    "vntol" => o.vntol = x,
                    "chgtol" => o.chgtol = x,
                    "trtol" => o.trtol = x,
                    "itl1" => o.itl1 = x as usize,
                    "itl2" => o.itl2 = x as usize,
                    "gminsteps" => o.gminsteps = x as usize,
                    "srcsteps" => o.srcsteps = x as usize,
                    "itl4" => o.itl4 = x as usize,
                    "method" => o.method = v.clone(),
                    "solver" => {
                        o.solver = match v.as_str() {
                            "auto" => crate::sparse::Method::Auto,
                            "program" => crate::sparse::Method::Program,
                            "general" => crate::sparse::Method::General,
                            "supernodal" => crate::sparse::Method::Supernodal,
                            _ => bail!("{line}: solver is auto, program, general or supernodal"),
                        }
                    }
                    // read before the elements
                    "wnflag" => {}
                    _ => ctx.warn(format!("option {k} is not used")),
                }
            }
            for p in pos.iter().skip(1) {
                ctx.warn(format!("option {p} is not used"));
            }
        }
        ".ic" | ".nodeset" => {
            let mut rest = line;
            while let Some(p) = rest.find("v(") {
                let after = &rest[p + 2..];
                let q = after.find(')').ok_or_else(|| anyhow!("{line}: unbalanced parenthesis"))?;
                let name = after[..q].trim();
                let tail = after[q + 1..].trim_start().strip_prefix('=').ok_or_else(|| anyhow!("{line}: expected v(node)=value"))?.trim_start();
                let end = tail.find(char::is_whitespace).unwrap_or(tail.len());
                let x = value(&tail[..end], scope).with_context(|| line.to_string())?;
                let n = ctx.circuit.find_node(name).ok_or_else(|| anyhow!("{line}: node {name:?} does not exist"))?;
                if head == ".ic" {
                    ctx.circuit.ics.push((n, x));
                } else {
                    ctx.circuit.nodesets.push((n, x));
                }
                rest = &tail[end..];
            }
        }
        ".print" | ".plot" | ".save" | ".probe" => {
            let body = line[head.len()..].trim();
            for item in body.split_whitespace() {
                if !["dc", "ac", "tran", "noise", "op", "all"].contains(&item) {
                    ctx.circuit.outputs.push(item.to_string());
                }
            }
            if head == ".save" {
                // (`v(a, b)` is one signal, whatever stands between its parentheses)
                let mut open = 0;
                let items = body.split(|c: char| {
                    open += (c == '(') as i32 - (c == ')') as i32;
                    open <= 0 && c.is_whitespace()
                });
                let analysis = |i: &String| ["dc", "ac", "tran", "noise", "op"].contains(&i.as_str());
                ctx.circuit.saves.extend(items.map(|i| i.split_whitespace().collect::<String>().to_ascii_lowercase()).filter(|i| !i.is_empty() && !analysis(i)));
            }
        }
        ".measure" | ".meas" | ".four" => {
            let place = ctx.place();
            let said = std::sync::Arc::make_mut(&mut ctx.circuit.statements).read(line, place, scope);
            ctx.circuit.warnings.extend(said);
        }
        ".step" => {
            let read = {
                let (names, models) = (&ctx.names, &ctx.blocks[0].models);
                let params = scope.params.clone();
                let known = |name: &str| {
                    if names.contains_key(name) {
                        Known::Element
                    } else if params.contains_key(name) && name != "temper" {
                        Known::Parameter
                    } else if models.contains_key(name) {
                        Known::Model
                    } else {
                        Known::Nothing
                    }
                };
                crate::step::read(line, tokens, &known, &mut |x| value(x, scope).with_context(|| line.to_string()))?
            };
            match read {
                Ok(step) => add_step(step, line, ctx),
                Err(why) => ctx.warn(format!("{why}, and the line is skipped: {line}")),
            }
        }
        ".width" | ".csparam" => ctx.circuit.warnings.push(format!("{head} is not supported and was skipped: {line}")),
        _ => ctx.circuit.warnings.push(format!("unknown directive skipped: {line}")),
    }
    Ok(())
}

/// The step that a `.temp` line with several temperatures asks for: the
/// analyses at each of them (HSPICE, LTspice).
fn temperatures(line: &str, toks: &[String], scope: &mut Scope, ctx: &mut Ctx) -> Result<()> {
    if toks.len() > 2 {
        let values = toks[1..].iter().map(|x| value(x, scope)).collect::<Result<_>>().with_context(|| line.to_string())?;
        add_step(crate::step::checked(line, Step { target: Target::Temperature, values })?, line, ctx);
    }
    Ok(())
}

/// Take a step of the analyses into the circuit.
fn add_step(step: Step, line: &str, ctx: &mut Ctx) {
    if ctx.circuit.steps.iter().any(|s| s.target == step.target) {
        return ctx.warn(format!("another line already steps {}, and this one is skipped: {line}", step.target.name()));
    }
    if let Target::Of { name, parameter: None } = &step.target
        && let Some(Kind::Vsource { src, .. } | Kind::Isource { src, .. }) = ctx.circuit.find_device(name).map(|d| &ctx.circuit.devices[d].kind)
        && src.wave.is_some()
    {
        ctx.warn(format!("{name} has a waveform, and the step changes only its DC value, which a transient analysis does not use: {line}"));
    }
    ctx.circuit.steps.push(step);
}

/// The words of an element line with the parameters that the element is
/// given in place of its own.
fn with_given_parameters(mut toks: Vec<String>, name: &str, ctx: &mut Ctx) -> Vec<String> {
    for (k, x) in ctx.parameters_given(name) {
        let x = format!("{x:e}");
        // (the area of a diode or a transistor may stand behind the model without a name)
        let area = (k == "area" && matches!(toks[0].as_bytes()[0], b'd' | b'q' | b'j' | b'z'))
            .then(|| (3..toks.len()).find(|i| ctx.find_model(&toks[*i]).is_some()).map(|i| i + 1))
            .flatten()
            .filter(|i| toks.get(*i).is_some_and(|t| t != "off") && toks.get(i + 1).is_none_or(|t| t != "="));
        if let Some(at) = (1..toks.len().saturating_sub(2)).find(|i| toks[*i] == k && toks[i + 1] == "=") {
            toks[at + 2] = x;
        } else if let Some(at) = area {
            toks[at] = x;
        } else {
            toks.extend([k, "=".into(), x]);
        }
    }
    toks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dos_end_of_file_is_no_element() {
        let c = parse("t\r\nV1 a 0 1\r\nR1 a 0 1k\r\n.end\r\n\u{1a}").unwrap();
        assert_eq!(c.devices.len(), 2);
        assert_eq!(parse("t\nV1 a 0 1\nR1 a 0 1k\n\u{1a}").unwrap().devices.len(), 2);
    }

    /// The length and the width of a MOSFET card stand for those missing on the line, whatever `scale` is
    /// (currents of ngspice 45.2 for the same netlist).
    #[test]
    fn a_mosfet_takes_its_size_from_the_card() {
        for (level, options, want) in [(1, "", [2.1e-4, 1.05e-4, 4.2e-4, 1e-5]), (1, ".options scale=0.5", [2.1e-4, 1.05e-4, 4.2e-4, 1e-5]), (3, "", [2.05231e-4, 9.55816e-5, 4.10463e-4, 8.54097e-6])] {
            let k = if options.is_empty() { 1.0 } else { 2.0 };
            let (tables, warnings) = crate::run::simulate(
                &format!(
                    "t\n{options}\nVg g 0 1\nV1 d1 0 1\nV2 d2 0 1\nV3 d3 0 1\nV4 d4 0 1\nM1 d1 g 0 0 nm\nM2 d2 g 0 0 nm l={}u\nM3 d3 g 0 0 nm w={}u\nM4 d4 g 0 0 nn\n.model nm nmos(level={level} l=2u w=42u kp=20u vto=0 nsub=1e15 tox=1e-7)\n.model nn nmos(level={level} kp=20u vto=0 nsub=1e15 tox=1e-7)",
                    4.0 * k,
                    84.0 * k
                ),
                &[crate::run::Request::Op],
                &ParseOptions::default(),
            )
            .unwrap();
            assert!(warnings.is_empty(), "{warnings:?}");
            for (n, want) in want.iter().enumerate() {
                let i = -tables[0].signal(&format!("i(v{})", n + 1)).unwrap()[0];
                assert!((i / want - 1.0).abs() < 1e-5, "level {level} {options}: transistor {}: {i} A, not {want} A", n + 1);
            }
        }
    }

    #[test]
    fn reads_elements_sources_and_analyses() {
        let c = parse(
            "divider with a diode
* a comment
.param rtop=1k ratio={rtop/2}
V1 in 0 DC 5 AC 1 SIN(0 1 1k)
R1 in mid {rtop}
R2 mid 0 'ratio'  ; half
C1 mid 0 1n ic=0.5
L1 mid out 1u
D1 out 0 dmod 2
.model dmod D (is=1e-14 n=1.05
+ cjo=2p)
.op
.dc V1 0 5 0.1
.ac dec 10 1 1meg
.tran 1n 1u uic
.ic v(mid)=0.5
.print tran v(out) i(v1)
.end
",
        )
        .unwrap();
        assert_eq!(c.title, "divider with a diode");
        assert_eq!(c.nodes, vec!["0", "in", "mid", "out"]);
        assert_eq!(c.devices.len(), 6);
        match &c.devices[0].kind {
            Kind::Vsource { src, .. } => {
                assert_eq!((src.dc, src.ac_mag), (5.0, 1.0));
                assert!(matches!(src.wave, Some(Waveform::Sin { freq, .. }) if freq == 1e3));
            }
            _ => panic!(),
        }
        assert!(matches!(c.devices[1].kind, Kind::Resistor { r, .. } if r == 1e3));
        assert!(matches!(c.devices[2].kind, Kind::Resistor { r, .. } if r == 500.0));
        assert!(matches!(c.devices[3].kind, Kind::Capacitor { c, ic: Some(v), .. } if c == 1e-9 && v == 0.5));
        match &c.devices[5].kind {
            Kind::Diode { model, area, .. } => {
                assert_eq!((model.is, model.n, model.cjo, *area), (1e-14, 1.05, 2e-12, 2.0));
            }
            _ => panic!(),
        }
        assert_eq!(c.analyses.len(), 4);
        assert!(matches!(c.analyses[3], Analysis::Tran { tstop, uic: true, .. } if tstop == 1e-6));
        assert_eq!(c.ics, vec![(2, 0.5)]);
        assert_eq!(c.outputs, vec!["v(out)", "i(v1)"]);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    #[test]
    fn expands_subcircuits_with_parameters() {
        let c = parse(
            "two stages
.subckt stage in out vdd params: rl=10k w=1u
M1 out in 0 0 nch w={w} l=0.5u
R1 vdd out {rl}
.ends
.model nch nmos (vto=0.5 kp=200u)
Vdd vdd 0 3
X1 a b vdd stage rl=5k
X2 b c vdd stage w=4u
Vin a 0 1
.op
",
        )
        .unwrap();
        let names: Vec<&str> = c.devices.iter().map(|d| d.name.as_str()).collect();
        assert_eq!(names, vec!["vdd", "x1.m1", "x1.r1", "x2.m1", "x2.r1", "vin"]);
        assert!(matches!(c.devices[2].kind, Kind::Resistor { r, .. } if r == 5e3));
        assert!(matches!(c.devices[4].kind, Kind::Resistor { r, .. } if r == 1e4));
        assert!(matches!(&c.devices[3].kind, Kind::Mosfet { w, model, .. } if *w == 4e-6 && model.vto == 0.5));
        // x1.m1: drain b, gate a
        let (a, b) = (c.find_node("a").unwrap(), c.find_node("b").unwrap());
        assert!(matches!(c.devices[1].kind, Kind::Mosfet { d, g, .. } if d == b && g == a));
    }

    #[test]
    fn controlled_sources_and_coupling() {
        let c = parse(
            "transformer and current mirror
V1 p 0 ac 1
L1 p 0 1m
L2 s 0 4m
K1 L1 L2 0.99
Vs s x 0
F1 0 y Vs 2
H1 z 0 Vs 50
E1 e 0 p 0 10
G1 0 g p 0 1m
R1 x 0 1k
R2 y 0 1k
R3 z 0 1k
R4 e 0 1k
R5 g 0 1k
",
        )
        .unwrap();
        let vs = c.find_device("vs").unwrap();
        assert!(matches!(c.devices[c.find_device("f1").unwrap()].kind, Kind::Cccs { ctrl, gain, .. } if ctrl == vs && gain == 2.0));
        assert!(matches!(c.devices[c.find_device("k1").unwrap()].kind, Kind::Mutual { l1, l2, k } if l1 == 1 && l2 == 2 && k == 0.99));
    }

    #[test]
    fn errors_name_the_line() {
        let e = parse("t\nR1 a 0 1k\nD1 a 0 nomodel\n").unwrap_err();
        assert!(format!("{e:#}").contains("nomodel"));
        let e = parse("t\nR1 a 0 {undefined_param}\n").unwrap_err();
        assert!(format!("{e:#}").contains("undefined_param"));
        let e = parse("t\nX1 a b missing\n").unwrap_err();
        assert!(format!("{e:#}").contains("missing"));
        assert!(parse("R1 a 0 1k\n").is_err());
    }

    #[test]
    fn monte_carlo_parameters() {
        let text = "mc\n.param r0={gauss(1k, 0.05, 1)}\nR1 a 0 {r0}\nV1 a 0 1\n";
        let nominal = parse(text).unwrap();
        assert!(matches!(nominal.devices[0].kind, Kind::Resistor { r, .. } if r == 1e3));
        let s1 = parse_with(text, &ParseOptions { seed: Some(1), ..Default::default() }).unwrap();
        let s2 = parse_with(text, &ParseOptions { seed: Some(2), ..Default::default() }).unwrap();
        let r = |c: &Circuit| if let Kind::Resistor { r, .. } = c.devices[0].kind { r } else { 0.0 };
        assert!(r(&s1) != 1e3 && r(&s1) != r(&s2) && (r(&s1) - 1e3).abs() < 300.0);
        let o = parse_with(text, &ParseOptions { overrides: [("r0".to_string(), 2e3)].into_iter().collect(), ..Default::default() }).unwrap();
        assert_eq!(r(&o), 2e3);
    }

    #[test]
    fn expressions_in_parentheses_without_quotes() {
        // the parameter block of a resistor of the IHP kit: values are expressions with parentheses,
        // comparisons and function calls, written without quotes or braces, one per continuation line
        let text = "resistor\n.subckt rsil 1 2 w=0.5e-6 l=(2*0.25e-6)\n.param postsim=0 rzspec=4.5e-6\n+rqrc=4.5e-6\n+weff=max(w,0.4e-6)+0.01e-6\n+a0=0.5*(l+0.86e-6)*w-(postsim>0)*w*1e-6\n+a=(a0>0)*a0\n+rz=rzspec/w-(postsim>0)*rqrc/w\nR1 1 2 {7*l/weff+2*rz}\n.ends\nX1 a 0 rsil w=1e-6\nX2 a 0 rsil postsim=1\nV1 a 0 1\n.model dm d (is=1e-14 n=(1+0.1))\nD1 a 0 dm\n";
        let c = parse(text).unwrap();
        let r = |k: usize| if let Kind::Resistor { r, .. } = c.devices[k].kind { r } else { f64::NAN };
        // X1: w = 1 um, l = 0.5 um: weff = 1.01 um, rz = 4.5
        assert!((r(0) - (7.0 * 0.5e-6 / 1.01e-6 + 9.0)).abs() < 1e-9, "{}", r(0));
        // X2: w = 0.5 um, after layout: rz = 4.5e-6 / w - 4.5e-6 / w = 0
        assert!((r(1) - 7.0 * 0.5e-6 / 0.51e-6).abs() < 1e-9, "{}", r(1));
        // (X2 above gave `postsim`, a parameter the subcircuit declares in a `.param` line of its body)
        assert_eq!(whole_values(".param a=(b>0)*max(c,d) e = 'x(1)' f={g(2)} h=3"), ".param a={(b>0)*max(c,d)} e = 'x(1)' f={g(2)} h=3");
        // a parenthesis that closes a list is not part of a value
        assert_eq!(whole_values(".model m d (is=1e-14 n=1)"), ".model m d (is=1e-14 n=1)");
    }

    /// The operating point of a netlist: the value of one signal.
    fn op_value(netlist: &str, signal: &str) -> f64 {
        let (tables, _) = crate::run::simulate(netlist, &[], &ParseOptions::default()).unwrap();
        tables[0].signal(signal).unwrap_or_else(|| panic!("no signal {signal}"))[0]
    }

    /// A folder of files for a test, removed at the end.
    struct Folder(PathBuf);

    impl Folder {
        fn new(tag: &str, files: &[(&str, &str)]) -> Folder {
            let dir = std::env::temp_dir().join(format!("electronsim-parse-{tag}-{}", std::process::id()));
            for (name, text) in files {
                let path = dir.join(name);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, text).unwrap();
            }
            Folder(dir)
        }
        fn parse(&self, text: &str) -> Result<Circuit> {
            parse_with(text, &ParseOptions { base_dir: Some(self.0.clone()), ..Default::default() })
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn names(c: &Circuit) -> Vec<&str> {
        c.devices.iter().map(|d| d.name.as_str()).collect()
    }

    fn resistance(c: &Circuit, name: &str) -> f64 {
        match c.devices[c.find_device(name).unwrap()].kind {
            Kind::Resistor { r, .. } => r,
            _ => panic!("{name} is not a resistor"),
        }
    }

    #[test]
    fn an_end_line_in_an_included_file_ends_nothing() {
        // a model file written as a whole netlist ends with .end; its lines stand in the place of the
        // .include line (ngspice manual 2.8) and the netlist goes on
        let f = Folder::new("end", &[("vendor.lib", ".model dvendor d (is=1e-14)\n.END\n")]);
        let c = f.parse("an included model file that ends with .end\nV1 n 0 1\nR1 n 0 1k\n.include vendor.lib\nI1 0 a 1m\nD1 a 0 dvendor\nR2 n 0 1k\n.end\nR3 n 0 1k\n").unwrap();
        // (R3 stands after the .end of the netlist itself: it is not read)
        assert_eq!(names(&c), ["v1", "r1", "i1", "d1", "r2"]);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        // the include first: the elements after it are in the circuit
        let c = f.parse("t\n.include vendor.lib\nV1 n 0 1\nD1 n 0 dvendor\n").unwrap();
        assert_eq!(names(&c), ["v1", "d1"]);
    }

    #[test]
    fn continuation_lines_go_on_across_an_include() {
        // the lines of an included file are put in place before continuation lines are joined: a file of
        // `+` lines continues the statement written before the .include (HiSIM's default cards are such files)
        let f = Folder::new("cont", &[("card.txt", "* parameters of the diode\n+ is=1e-14 n=1.5\n"), ("value.inc", "+ 600\n"), ("inst.txt", "+ tc1=0.001\n")]);
        let c = f.parse("t\nv1 a 0 0.6\n.model dd d\n.include card.txt\n+ rs=2\nd1 a 0 dd\nR1 a 0\n.include value.inc\n.INCLUDE inst.txt\n+ tc2=1e-5\n").unwrap();
        match &c.devices[c.find_device("d1").unwrap()].kind {
            Kind::Diode { model, .. } => assert_eq!((model.is, model.n, model.rs), (1e-14, 1.5, 2.0)),
            _ => panic!(),
        }
        assert!(matches!(c.devices[c.find_device("r1").unwrap()].kind, Kind::Resistor { r, tc1, tc2, .. } if r == 600.0 && tc1 == 1e-3 && tc2 == 1e-5));
        // a continuation line with nothing before it is an error that says so
        let e = f.parse("t\n.include value.inc\nR1 a 0 1k\n").unwrap_err();
        assert!(format!("{e:#}").contains("continuation line") && format!("{e:#}").contains("value.inc, line 1"), "{e:#}");
    }

    #[test]
    fn file_names_in_quotes_and_short_forms_of_include() {
        let f = Folder::new("names", &[("dir with space/spaced.inc", ".param rs=800\n"), ("a b.lib", ".lib tt\n.param rt=300\n.endl\n.lib ff\n.param rt=200\n.endl\n"), ("one.inc", "R1 n 0 1k\n"), ("two.inc", "R2 n 0 2k\n"), ("three.inc", "R3 n 0 3k\n")]);
        // a quoted name is read whole, blanks included (ngspice manual 2.8), with either kind of quote
        for line in [".INCLUDE \"dir with space/spaced.inc\"", ".include 'dir with space/spaced.inc'"] {
            let c = f.parse(&format!("t\n{line}\n.lib \"a b.lib\" FF\nV1 n 0 1\nR1 n 0 {{rs}}\nR2 n 0 {{rt}}\n")).unwrap();
            assert_eq!((resistance(&c, "r1"), resistance(&c, "r2")), (800.0, 200.0));
        }
        // .inc, .incl and .include are one directive (ngspice and Xyce read all three)
        let c = f.parse("t\nV1 n 0 1\n.INC one.inc\n.INCL two.inc\n.INCLUDE three.inc\n").unwrap();
        assert_eq!(names(&c), ["v1", "r1", "r2", "r3"]);
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        // a file that does not exist: the message names it and the line
        let e = f.parse("t\nV1 n 0 1\n.include nothere.inc\n").unwrap_err();
        assert!(format!("{e:#}").contains("nothere.inc") && format!("{e:#}").contains("line 3"), "{e:#}");
    }

    #[test]
    fn a_library_section_that_does_not_exist_is_an_error() {
        let f = Folder::new("lib", &[("corners.lib", ".lib tt\n.param rd=400\n.endl\n.lib ff\n.param rd=350\n.endl tt\n.lib common\n.param rc=1\n.endl\n")]);
        let net = |section: &str| format!("t\n.param rd=400\n.lib corners.lib {section}\nI1 0 n4 1m\nR4 n4 0 {{rd}}\n");
        assert_eq!(resistance(&f.parse(&net("ff")).unwrap(), "r4"), 350.0);
        assert_eq!(resistance(&f.parse(&net("TT")).unwrap(), "r4"), 400.0);
        // ngspice stops with "section definition fff not found"; the defaults of the netlist are not a corner
        let e = format!("{:#}", f.parse(&net("fff")).unwrap_err());
        assert!(e.contains("corners.lib") && e.contains("no section \"fff\"") && e.contains("tt, ff, common") && e.contains("line 3"), "{e}");
    }

    #[test]
    fn comments_and_continuations() {
        // ngspice manual 2.4.4: a comment at the end of a line begins with `;`, `$ ` or `//` (and ngspice
        // accepts the single `$`); 2.4.5: a line that ends with two backslashes goes on in the next one
        let value = |line: &str| -> f64 {
            let c = parse(&format!("t\n{line}\nR1 n 0 1k\n")).unwrap_or_else(|e| panic!("{line}: {e:#}"));
            assert!(c.warnings.is_empty(), "{line}: {:?}", c.warnings);
            match &c.devices[c.find_device("v1").unwrap()].kind {
                Kind::Vsource { src, .. } => src.dc,
                _ => panic!(),
            }
        };
        assert_eq!(value("V1 n 0 3.3 // comment"), 3.3);
        assert_eq!(value("V1 n 0 4.4 $comment"), 4.4);
        assert_eq!(value("V1 n 0 1.4\t$ comment"), 1.4);
        assert_eq!(value("V1 n 0 1.2 $"), 1.2);
        assert_eq!(value("V1 n 0 2.2 ; comment"), 2.2);
        assert_eq!(value("V1 n 0 \\\\\n4.5"), 4.5);
        assert_eq!(value("V1 n 0 '1 + \\\\\n2'"), 3.0);
        assert_eq!(value("V1 n 0\n* a comment line between\n+ 5.5 $ and one at the end"), 5.5);
        // HSPICE: `$` in the first column is a comment line, and `$` directly after a number a comment
        assert_eq!(value("$ V1 n 0 9\nV1 n 0 7"), 7.0);
        assert_eq!(value("V1 n 0 1k$comment"), 1e3);
        assert_eq!(value(".PARAM pa=1w$comment\nV1 n 0 'pa*2'"), 2.0);
        // the annotations a layout extractor writes after an element: comments, not parameters
        let c = parse("t\nV1 a 0 1\nr1 a 0 10.3626 $w=1.39091e-08 $l=4.95e-08 $layer=M1 $X=0.027\n+ $Y=0.234 $X2=0.027\nd1 a 0 dm area=2 $X=0.071 $Y=0.027\n.model dm d is=1e-14 $is=1e-10\n").unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(resistance(&c, "r1"), 10.3626);
        assert!(matches!(&c.devices[2].kind, Kind::Diode { model, area, .. } if model.is == 1e-14 && *area == 2.0));
        // a `$` inside a name is part of the name
        let c = parse("t\nV1 a$1 0 1\nR1 a$1 0 1k\n").unwrap();
        assert_eq!(c.nodes, ["0", "a$1"]);
    }

    #[test]
    fn messages_name_the_line_and_the_file() {
        let f = Folder::new("where", &[("sub.inc", "* a comment\n\nR9 a 0 {nosuch}\n")]);
        let e = format!("{:#}", f.parse("t\nV1 a 0 1\n\n* comment\nR1 a 0 0\n").unwrap_err());
        assert!(e.starts_with("line 5: r1 a 0 0:"), "{e}");
        let e = format!("{:#}", f.parse("t\nV1 a 0 1\n.include sub.inc\n").unwrap_err());
        assert!(e.contains("sub.inc, line 3: r9 a 0 {nosuch}") && e.contains("nosuch"), "{e}");
        // text that was given a title by the caller counts its own lines
        let e = format!("{:#}", parse_with("* added\nV1 a 0 1\nR1 a 0 0\n", &ParseOptions { added_title: true, ..Default::default() }).unwrap_err());
        assert!(e.starts_with("line 2: r1 a 0 0:"), "{e}");
    }

    #[test]
    fn a_multiplier_on_a_subcircuit_instance() {
        // ngspice manual 3.2.1: `m` on an X line is that many instances in parallel; the elements inside get
        // the multiplier, times their own, and nested instances multiply
        let c = parse(
            "m on a subcircuit instance
.subckt cell a k
R1 a k 1k
C1 a k 1p m=2
L1 a k 1m
I1 a k 1m
G1 a k a k 1m
D1 a k dm 2
M1 a a k k nm w=1u l=1u m=3
S1 a k a k sw1
T1 a k a k z0=50 td=1n
.ends
.subckt outer a k
X1 a k cell m=2
.ends
.subckt own a k params: m=1
R1 a k {1k/m}
.ends
.model dm d is=1e-14
.model nm nmos vto=0.5
.model sw1 sw ron=10 roff=1e6
.param mm = 2
I1 0 m1 1m
X1 m1 0 cell
X2 m1 0 cell m=4
X3 m1 0 cell m={mm*5}
X4 m1 0 outer m=5
X5 m1 0 own m=4
",
        )
        .unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let kind = |name: &str| &c.devices[c.find_device(name).unwrap()].kind;
        for (x, m) in [("x1", 1.0), ("x2", 4.0), ("x3", 10.0), ("x4.x1", 10.0)] {
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
            assert!(close(resistance(&c, &format!("{x}.r1")), 1e3 / m), "{x}");
            assert!(matches!(kind(&format!("{x}.c1")), Kind::Capacitor { c, .. } if close(*c, 2e-12 * m)), "{x}");
            assert!(matches!(kind(&format!("{x}.l1")), Kind::Inductor { l, .. } if close(*l, 1e-3 / m)), "{x}");
            assert!(matches!(kind(&format!("{x}.i1")), Kind::Isource { src, .. } if close(src.dc, 1e-3 * m)), "{x}");
            assert!(matches!(kind(&format!("{x}.g1")), Kind::Vccs { gm, .. } if close(*gm, 1e-3 * m)), "{x}");
            assert!(matches!(kind(&format!("{x}.d1")), Kind::Diode { area, .. } if close(*area, 2.0 * m)), "{x}");
            assert!(matches!(kind(&format!("{x}.m1")), Kind::Mosfet { m: mm, .. } if close(*mm, 3.0 * m)), "{x}");
            assert!(matches!(kind(&format!("{x}.s1")), Kind::Switch { model, .. } if close(model.ron, 10.0 / m) && close(model.roff, 1e6 / m)), "{x}");
            assert!(matches!(kind(&format!("{x}.t1")), Kind::Tline { z0, td, .. } if close(*z0, 50.0 / m) && *td == 1e-9), "{x}");
        }
        // a subcircuit with a parameter `m` of its own uses it as it is written to: no second multiplication
        assert_eq!(resistance(&c, "x5.r1"), 250.0);
        // `m` on a current source
        let c = parse("t\nI1 0 a 2m m=3\nI2 0 a pulse(0 1m 0 1n 1n 1u 2u) m=2\nR1 a 0 1k\n").unwrap();
        assert!(matches!(&c.devices[0].kind, Kind::Isource { src, .. } if (src.dc - 6e-3).abs() < 1e-18));
        assert!(matches!(&c.devices[1].kind, Kind::Isource { src, .. } if matches!(src.wave, Some(Waveform::Pulse { v2, .. }) if (v2 - 2e-3).abs() < 1e-18)));
    }

    #[test]
    fn a_multiplied_instance_equals_that_many_instances_in_parallel() {
        // a cell with an internal node, a diode, a current-controlled source on its own sense source, one on
        // a sense source outside, and sources by formula: `m=3` against three instances side by side
        let cell = ".subckt cell a k
R1 a mid 1k
Vs mid n2 0
D1 n2 k dm
F1 a k Vs 0.5
F2 a k Vtop 2
H1 h k Vs 100
Rh h k 1k
G1 a k mid k 2m
B1 a k I = 1m*tanh(v(a, k))
E1 e k a k 2
Re e k 500
.ends
.model dm d is=1e-12 n=1.5
Vtop t 0 1
Rtop t 0 1k
.options reltol=1e-10 vntol=1e-12 abstol=1e-15
";
        let one = op_value(&format!("m\n{cell}I1 0 a 30m\nX1 a 0 cell m=3\n"), "v(a)");
        let three = op_value(&format!("m\n{cell}I1 0 a 30m\nXa a 0 cell\nXb a 0 cell\nXc a 0 cell\n"), "v(a)");
        assert!(one > 0.1 && (one - three).abs() < 1e-9 * three.abs(), "{one} {three}");
        // what cannot be multiplied is refused with the reason
        let e = parse("m\n.subckt cell a k\nVs a mid 0\nR1 mid k 1k\nB1 a k I = 2*i(vs)\n.ends\nI1 0 a 1m\nX1 a 0 cell m=2\n").unwrap_err();
        assert!(format!("{e:#}").contains("i(x1.vs)") && format!("{e:#}").contains("m = 2"), "{e:#}");
    }

    #[test]
    fn definitions_inside_a_subcircuit_are_local() {
        // ngspice manual 2.6.1: "any device models or subcircuit definitions included as part of a
        // subcircuit definition are strictly local"
        let c = parse(
            "scope
Vc ctl 0 5
.model swx sw (ron=100 roff=1e9 vt=0.5)
.subckt s a k c
S1 a k c 0 swx
.model swx sw (ron=700 roff=1e9 vt=0.5)
.ends
S1 a1 0 ctl 0 swx
X2 a2 0 ctl s
S3 a3 0 ctl 0 swx
.subckt child p n
R1 p n 100
.ends
.subckt par p n
.subckt child p n
R1 p n 700
.ends
X1 p n child
.ends
X4 b1 0 child
X5 b2 0 par
X6 b3 0 child
.param ronx = 100
.model swg sw (ron={ronx} roff=1e9 vt=0.5)
.subckt t a k c
.param ronx = 700
S1 a k c 0 swg
.ends
S7 c1 0 ctl 0 swg
X8 c2 0 ctl t
.subckt deep a k c
S1 a k c 0 swx
X1 a k c s
S2 a k c 0 swx
.model swx sw (ron=300 roff=1e9 vt=0.5)
.ends
X9 d1 0 ctl deep
S10 d2 0 ctl 0 swx
",
        )
        .unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        let ron = |name: &str| match &c.devices[c.find_device(name).unwrap()].kind {
            Kind::Switch { model, .. } => model.ron,
            _ => panic!(),
        };
        // the model of the netlist before and after an instance of a subcircuit with its own model of that name
        assert_eq!((ron("s1"), ron("x2.s1"), ron("s3")), (100.0, 700.0, 100.0));
        // the same for a subcircuit defined inside another one
        assert_eq!((resistance(&c, "x4.r1"), resistance(&c, "x5.x1.r1"), resistance(&c, "x6.r1")), (100.0, 700.0, 100.0));
        // the expression of a model is evaluated where the model is defined
        assert_eq!((ron("s7"), ron("x8.s1")), (100.0, 100.0));
        // inside a subcircuit: its model, an inner subcircuit's own, its model again; then the netlist's
        assert_eq!((ron("x9.s1"), ron("x9.x1.s1"), ron("x9.s2"), ron("s10")), (300.0, 700.0, 300.0, 100.0));
        // a model of a subcircuit is not known outside it
        let e = parse("t\n.subckt s a k\nD1 a k dloc\n.model dloc d\n.ends\nX1 a 0 s\nD2 a 0 dloc\nV1 a 0 1\n").unwrap_err();
        assert!(format!("{e:#}").contains("model \"dloc\" is not defined"), "{e:#}");
    }

    #[test]
    fn functions_in_values_and_parameters() {
        // ngspice 45.2 (`ngspice -b`, `print v(f1) v(f2) v(f3) v(f4) v(f5)` after `op`): 0.5, 0.75, 0.42, 0.3, 0.4
        let net = "functions\n.param rbase = 1k\n.func twice(x) = {2*x}\n.func par(x,y) = {x*y/(x+y)}\n.param viaf = {twice(210)}\n\
                   I1 0 f1 1m\nR1 f1 0 {twice(rbase)/4}\nI2 0 f2 1m\nR2 f2 0 {par(1k, 3k)}\nI3 0 f3 1m\nR3 f3 0 {viaf}\n\
                   .subckt loc p n\n.func f(x) = {3*x}\nR1 p n {f(100)}\n.ends\nI4 0 f4 1m\nX4 f4 0 loc\n\
                   Va a 0 0.2\nB5 f5 0 v = twice(v(a))\nR5 f5 0 1k\n";
        for (signal, v) in [("v(f1)", 0.5), ("v(f2)", 0.75), ("v(f3)", 0.42), ("v(f4)", 0.3), ("v(f5)", 0.4)] {
            assert!((op_value(net, signal) - v).abs() < 1e-9, "{signal}");
        }
        // the three ways of writing the body
        for body in ["= {2*x}", "= 2*x", "{2*x}", "= '2*x'"] {
            let c = parse(&format!("t\n.func twice(x) {body}\nI1 0 a 1\nR1 a 0 {{twice(21)}}\n")).unwrap();
            assert_eq!(resistance(&c, "r1"), 42.0, "{body}");
        }
        // a function of a subcircuit is not known outside it
        let e = parse("t\n.subckt loc p n\n.func f(x) = {3*x}\nR1 p n {f(100)}\n.ends\nX1 a 0 loc\nI1 0 a 1\nR2 a 0 {f(1)}\n").unwrap_err().to_string();
        assert!(e.starts_with("line 8:") && e.contains("unknown function f()"), "{e}");
        // HSPICE user guide, "Using Algebraic Expressions / user-defined functions":
        // .PARAM f(a,b)=POW(a,2)+a*b g(d)=SQRT(d); f(10,20) + g(9) = 100 + 200 + 3
        let c = parse("t\n.PARAM f(a,b)=POW(a,2)+a*b g(d)=SQRT(d) k=2\nI1 0 b 1\nRx b 0 'f(10,20)+g(9)'\nRy b 0 'k*g(16)'\n").unwrap();
        assert_eq!(resistance(&c, "rx"), 303.0);
        assert_eq!(resistance(&c, "ry"), 8.0);
    }

    #[test]
    fn a_value_that_is_not_a_number_is_refused() {
        for (line, what) in [("R1 b 0 'sqrt(-4)'", "sqrt(-4) gives NaN"), ("R1 b 0 {log(-10)}", "log(-10) gives NaN"), ("R1 b 0 '1/(2-2)'", "the division 1 / 0 gives inf"), ("C1 b 0 {acosh(0.5)}", "acosh(0.5) gives NaN")] {
            let e = parse(&format!("t\nI1 0 b 1\n{line}\n")).unwrap_err().to_string();
            assert!(e.starts_with("line 3: ") && e.contains(&line.to_ascii_lowercase()) && e.ends_with(what), "{e}");
        }
        let e = parse("t\n.param q='sqrt(-4)'\nV1 b 0 q\nR1 b 0 1k\n").unwrap_err().to_string();
        assert!(e.starts_with("line 3: ") && e.ends_with("the parameter q is NaN"), "{e}");
        // a parameter without a value that nothing uses does no harm (ngspice 45.2 runs such a netlist)
        assert!(parse("t\n.param unused='sqrt(-4)'\nV1 b 0 1\nR1 b 0 1k\n").is_ok());
        // ngspice 45.2: pwr(-8, 1) is 8 in a value or a parameter (|x| ** y) and -8 in the formula of a B source
        // (the power of the magnitude with the sign of x: `B1 c 0 v=100+pwr(v(a),1)` gives 92)
        let c = parse("t\n.param m8=-8\nI1 0 b 1\nR1 b 0 '100+pwr(m8,1)'\n").unwrap();
        assert_eq!(resistance(&c, "r1"), 108.0);
        assert!((op_value("t\nV1 a 0 -8\nB1 c 0 v=100+pwr(v(a),1)\nR1 c 0 1k\n", "v(c)") - 92.0).abs() < 1e-9);
    }

    #[test]
    fn the_error_of_a_parameter_is_reported_at_that_parameter() {
        let msg = |net: &str| parse(net).unwrap_err().to_string();
        // a parameter whose expression does not parse, used by another one, in either order
        let e = msg("t\n.param ns=1\n.param bad='gauss(1, 0.1  ns)'\n.param user=bad*2\nV1 1 0 {user}\nR1 1 0 1k\n");
        assert!(e.starts_with("line 3: .param bad: expected \",\""), "{e}");
        let e = msg("t\n.param ns=1\n.param user=bad*2\n.param bad='gauss(1, 0.1  ns)'\nV1 1 0 {user}\nR1 1 0 1k\n");
        assert!(e.starts_with("line 4: .param bad: expected \",\""), "{e}");
        let e = msg("t\n.param bad='(1+'\n.param user=bad*2\nV1 1 0 1\nR1 1 0 1k\n");
        assert!(e.starts_with("line 2: .param bad: unexpected end of expression"), "{e}");
        // a name that nothing defines: the parameter that uses it, not one that waits for that parameter
        let e = msg("t\n.param a=b+1\n.param b=nosuch*2\nV1 1 0 {a}\nR1 1 0 1k\n");
        assert!(e.starts_with("line 3: .param b: unknown parameter \"nosuch\""), "{e}");
        // parameters defined by each other
        let e = msg("t\n.param a=b+1\n.param b=c*2\n.param c=a\nV1 1 0 {a}\nR1 1 0 1k\n");
        assert!(e.starts_with("line 2: .param a: a circular definition, the parameters are defined by each other (a needs b needs c needs a)"), "{e}");
        // in an included file
        let f = Folder::new("param-error", &[("p.inc", "* parameters\n.param ok=1\n.param bad='2*(ok'\n")]);
        let e = f.parse("t\n.include p.inc\nV1 1 0 {ok}\nR1 1 0 1k\n").unwrap_err().to_string();
        assert!(e.contains("p.inc, line 3: .param bad: expected \")\""), "{e}");
    }

    #[test]
    fn a_netlist_in_the_language_of_spectre_is_named_as_such() {
        // Spectre user guide, "Spectre netlists": `simulator lang=`, `parameters`, instances `name (nodes) master`,
        // analyses `name kind ...`. None is SPICE; the message says which language it is
        let divider = "V1 in 0 1\nR1 in out 1k\nR2 out 0 3k\n";
        for (line, shown) in [
            ("simulator lang=spectre", "the Spectre netlist language is not read"),
            ("parameters rpar=3k", "the statement `parameters`"),
            ("R3 (out 0) resistor r=3k", "the master `resistor`"),
            ("opPoint dc", "the statement `dc`, named oppoint"),
            ("ac1 ac start=1k stop=1G dec=10", "the statement `ac`, named ac1"),
            ("tran1 tran stop=10n", "the statement `tran`, named tran1"),
            ("subckt half (a b)", "the statement `subckt`"),
            ("model dd diode is=1e-14", "the statement `model`"),
            ("include \"mylib.scs\" section=tt", "the statement `include`"),
            ("global 0 vdd", "the statement `global`"),
        ] {
            let e = parse(&format!("t\n{line}\n{divider}")).err().unwrap_or_else(|| panic!("{line} was read")).to_string();
            assert!(e.starts_with("line 2: ") && e.contains("Spectre netlist language") && e.contains(shown), "{line}: {e}");
        }
        // `simulator lang=spice` heads the SPICE part of such a file: the lines after it are read; a line
        // that starts with // is a comment there and in ngspice
        let c = parse(&format!("t\n// a comment line\nsimulator lang=spice\n{divider}")).unwrap();
        assert_eq!((c.devices.len(), c.warnings.len()), (3, 0));
        // a SPICE line that fails for its own reason and is not of that form keeps its message
        let e = parse("t\nV1 in 0 1\nR1 in out\n").unwrap_err().to_string();
        assert!(!e.contains("Spectre"), "{e}");
        // a source named like a statement of Spectre is a source
        assert!((op_value("t\nIc 0 c 1m\nR1 c 0 1k\n", "v(c)") - 1.0).abs() < 1e-9);
    }

    /// `temp` in an expression is the circuit temperature, as `temper` is (Xyce, HSPICE and LTspice call it so),
    /// unless the netlist has a parameter of that name.
    #[test]
    fn temp_is_the_circuit_temperature_in_expressions() {
        // 1k (1 + 0.01 (T - 27)) at the element's temperature, T + 10: 1100 and 1680 ohm
        let i = |head: &str, r: &str| {
            let (t, w) = crate::run::simulate(&format!("t\n{head}\nv1 a 0 1\n{r}\n"), &[crate::run::Request::Op], &ParseOptions::default()).unwrap();
            assert!(w.is_empty(), "{w:?}");
            -1.0 / t[0].signal("i(v1)").unwrap()[0]
        };
        for (t, ohm) in [(27.0, 1100.0), (85.0, 1680.0)] {
            let head = format!(".param ptemp=10\n.func shift(x)={{x+ptemp}}\n.temp {t}");
            let near = |x: f64| assert!((x / ohm - 1.0).abs() < 1e-9, "{x} {ohm}");
            near(i(&head, "r1 a 0 1k tc1=0.01 dtemp=10"));
            near(i(&head, "r1 a 0 1k tc1=0.01 temp={temp+ptemp}"));
            near(i(&head, "r1 a 0 1k tc1=0.01 temp='shift(temp)'"));
            // a global parameter of Xyce
            near(i(&format!("{head}\n.global_param atemp={{temp+10}} dt=10"), "r1 a 0 1k tc1=0.01 temp=atemp"));
            near(i(&format!("{head}\n.global_param atemp={{temp+10}} dt=10"), "r1 a 0 1k tc1=0.01 dtemp={dt}"));
            // in a formula and in the default of a subcircuit's parameter
            near(i(&head, "b1 a 0 i=v(a)/(1k*(1+0.01*(temp+10-27)))"));
            near(i(&head, ".subckt s a b temp={temp} rise=10\nr1 a b 1k tc1=0.01 temp={temp+rise}\n.ends\nx1 a 0 s"));
        }
        // a parameter of the netlist wins, also where it is used before its line, and in a subcircuit
        let near = |x: f64, ohm: f64| assert!((x / ohm - 1.0).abs() < 1e-9, "{x} {ohm}");
        near(i(".temp 85\n.param r={10*temp}\n.param temp=5", "r1 a 0 {r}"), 50.0);
        near(i(".temp 85\n.param temp=5", "b1 a 0 i=v(a)/temp"), 5.0);
        near(i(".temp 85", ".subckt s a b\n.param r={10*temp}\n.param temp=5\nr1 a b {r}\n.ends\nx1 a 0 s"), 50.0);
        near(i(".temp 85", ".subckt s a b temp=5 r={10*temp}\nr1 a b {r}\n.ends\nx1 a 0 s temp=6"), 60.0);
    }

    #[test]
    fn a_temperature_at_or_below_absolute_zero_is_refused() {
        // 0 K is -273.15 C; `.temp -300` is a typing error
        for net in ["t\nI1 0 a 1m\nR1 a 0 1k tc1=1e-3\n.temp -300\n", "t\nI1 0 a 1m\nR1 a 0 1k\n.temp -273.15\n", "t\nI1 0 a 1m\nR1 a 0 1k\n.options temp=-280\n", "t\nI1 0 a 1m\nR1 a 0 1k\n.options tnom=-273.15\n"] {
            let e = parse(net).unwrap_err().to_string();
            assert!(e.starts_with("line 4: ") && e.contains("absolute zero (-273.15 C)"), "{e}");
        }
        assert_eq!(parse("t\nI1 0 a 1m\nR1 a 0 1k\n.temp -272.15\n").unwrap().options.temp, -272.15);
    }

    #[test]
    fn formulas_of_behavioural_sources_as_ngspice_evaluates_them() {
        // ngspice 45.2 (`ngspice -b`, `op`, `print v(n)`) at 127 C with Vin = 1.975 V, Vm = -1.975 V, Vz = 0 V.
        // Its manual: 5.1.4, pwl has "no limits outside of the tabulated x values"; 5.1.1, pwr(x, y) is
        // -pow(-x, y) for x < 0, u(0) is 0.5, u2 is x between 0 and 1; 5.1, tc1 and tc2 scale the value
        let head = "t\nVin in 0 1.975\nVm m 0 -1.975\nVz z 0 0\nR1 n 0 1k\n.options temp=127\n";
        for (formula, ngspice) in [
            ("pwl(v(in), -1,-1, 0,0, 0.5,1, 1,3)", 6.9),
            ("pwl(v(m), -1,-1, 0,0, 0.5,1, 1,3)", -1.975),
            ("pwl(v(in)/4, -1,-1, 0,0, 0.5,1, 1,3)", 0.9875),
            ("pwr(v(m), 1.5)", -2.77556),
            ("pwr(v(in), 1.5)", 2.77556),
            ("u2(v(in)) + 10*u2(v(m)) + 100*u2(v(in)/4)", 50.375),
            ("asinh(v(in)) + atanh(v(in)/3) + acosh(2 + v(in)*v(in))", 4.683212),
            ("u(v(z)) + 10*u(v(in)) + 100*u(v(m))", 10.5),
            ("eq0(v(z)) + 2*ne0(v(z)) + 4*gt0(v(in)) + 8*lt0(v(in)) + 16*ge0(v(z)) + 32*le0(v(m)) + 64*eq0(v(in)) + 128*lt0(v(m))", 181.0),
            ("v(in) tc1=0.01 tc2=1e-4", 5.925),
            ("v(in) tc2=1e-4", 3.95),
        ] {
            let v = op_value(&format!("{head}B1 n 0 v = {formula}\n"), "v(n)");
            assert!((v - ngspice).abs() <= 5e-6 * ngspice.abs(), "{formula}: {v}, ngspice {ngspice}");
        }
        // braces and quotes inside a formula group as parentheses do; ngspice 45 leaves them out, so the value is
        // its own only where that changes nothing, and a warning says where it does
        for (formula, value, warned) in [
            ("v(in)*{2*k}", 12.0, false),
            ("{v(in)*{k}+{k/2}}", 7.5, false),
            ("'v(in)*{k}'", 6.0, false),
            ("-v(in)*'k'+{-k}", -9.0, false),
            ("{k}*v(in)**{k-1}", 12.0, true),
            ("v(in)*{k+1}", 8.0, true),
            ("10-'k+1'", 6.0, true),
            ("{2.5e-1}*{1e+1*k}*v(in)", 15.0, false),
        ] {
            let c = parse(&format!("t\n.param k=3\nVin in 0 2\nB1 n 0 v = {formula}\n")).unwrap();
            assert_eq!(c.warnings.iter().any(|w| w.contains("leaves out the braces")), warned, "{formula}: {:?}", c.warnings);
            let v = op_value(&format!("t\n.param k=3\nVin in 0 2\nB1 n 0 v = {formula}\n"), "v(n)");
            assert!((v - value).abs() < 1e-9, "{formula}: {v}");
        }
        // `table` keeps its end values outside its points (the TABLE of PSpice and of an E source)
        assert_eq!(op_value(&format!("{head}B1 n 0 v = table(v(in), -1,-1, 0,0, 0.5,1, 1,3)\n"), "v(n)"), 3.0);
        // `hertz` is the frequency of an AC analysis, and zero here
        let c = parse(&format!("{head}B1 n 0 v = v(in)*hertz/1k\n")).unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(op_value(&format!("{head}B1 n 0 v = v(in)*hertz/1k\n"), "v(n)"), 0.0);
    }

    #[test]
    fn a_capacitor_given_by_its_charge() {
        // ngspice manual 3.3.9: `Cxxx n+ n- q = 'expression'`. With q = C v it is the capacitor C: 1 kOhm and
        // 1 uF charge to 1 - exp(-t / 1 ms) of a 1 V step
        let net = |c: &str| format!("t\nV1 in 0 pulse(0 1 0 1n 1n 1 2)\nR1 in x 1k\n{c}\n.tran 10u 3m\n");
        let at = [0.5e-3, 1e-3, 2e-3];
        let v = tran_values(&net("C1 x 0 q='1u*v(x)'"), "v(x)", &at);
        for (v, t) in v.iter().zip(at) {
            assert!((v - (1.0 - (-t / 1e-3f64).exp())).abs() < 2e-3, "{v} at {t}");
        }
        // two in parallel by `m`
        let v2 = tran_values(&net("C1 x 0 q='0.5u*v(x)' m=2"), "v(x)", &at);
        assert!(v.iter().zip(&v2).all(|(a, b)| (a - b).abs() < 1e-9), "{v:?} {v2:?}");
    }

    #[test]
    fn a_single_equals_sign_compares_in_a_condition() {
        // as in ngspice (its tests/regression/misc/if-elseif.cir has `.elseif (select2 = 3)`)
        for (k, ohm) in [(1, 100.0), (2, 200.0), (3, 300.0), (4, 400.0)] {
            let c = parse(&format!("t\n.param k={k}\nV1 1 0 1\n.if (k == 1)\nR1 1 0 100\n.elseif (k = 2)\nR1 1 0 200\n.elseif ((k=3) && (k<=3) && (k!=4))\nR1 1 0 300\n.else\nR1 1 0 400\n.endif\n")).unwrap();
            assert_eq!(resistance(&c, "r1"), ohm, "k = {k}");
        }
        // elsewhere it stays an error: a parameter of an element whose braces close too late
        assert!(parse("t\nV1 1 0 1\nR1 1 0 {1k tc1=0}\n").is_err());
        // a resistor model may give the resistance under its name on the element
        assert_eq!(resistance(&parse("t\nV1 1 0 1\nR1 1 0 rm\n.model rm r(resistance=2k)\n").unwrap(), "r1"), 2e3);
        // PSpice's order of the model and the value, and its name of the type
        assert_eq!(resistance(&parse("t\nV1 1 0 1\nR1 1 0 rexp 210k\n.model rexp res tce= 9\n").unwrap(), "r1"), 210e3);
    }

    #[test]
    fn directives_written_in_full_or_short() {
        // ngspice 45.2 reads .parameter as .param and .opt, .opts and .optio as .options
        for word in [".param", ".parameter", ".parameters", ".PARAMETER"] {
            let c = parse(&format!("t\n{word} rr=2k\nV1 1 0 1\nR1 1 0 {{rr}}\n")).unwrap();
            assert_eq!(resistance(&c, "r1"), 2e3, "{word}");
            assert!(c.warnings.is_empty(), "{word}: {:?}", c.warnings);
        }
        for word in [".options", ".option", ".opt", ".opts", ".optio", ".OPT"] {
            let c = parse(&format!("t\nV1 1 0 1\nR1 1 0 1k\n{word} temp=127 reltol=0.003\n")).unwrap();
            assert_eq!((c.options.temp, c.options.reltol), (127.0, 0.003), "{word}");
            assert!(c.warnings.is_empty(), "{word}: {:?}", c.warnings);
        }
    }

    #[test]
    fn numbers_that_dialects_read_differently_give_a_warning() {
        // HSPICE user guide, scale factors: X is 1e6, "20amps" is 20 A; ngspice 45.2 reads 1.5 and 20e-18
        let c = parse("t\nI1 0 b 1\nRx b 0 1.5X\nRy b 0 2x\nRz b 0 '10+20amps'\nRm b 0 1.5meg\n").unwrap();
        assert_eq!((resistance(&c, "rx"), resistance(&c, "ry"), resistance(&c, "rz"), resistance(&c, "rm")), (1.5e6, 2e6, 30.0, 1.5e6));
        assert_eq!(c.warnings.len(), 2, "{:?}", c.warnings);
        assert!(c.warnings[0].starts_with("line 3: 1.5x is read as 1500000: the letter x is mega, as in HSPICE"), "{:?}", c.warnings);
        assert!(c.warnings[1].starts_with("line 5: 20amps is read as 20: "), "{:?}", c.warnings);
        // in a parameter line
        let c = parse("t\n.param big=3x\nI1 0 b 1\nRx b 0 big\n").unwrap();
        assert!(c.warnings[0].starts_with("line 2: 3x is read as 3000000"), "{:?}", c.warnings);
        // the D exponent and the micro sign
        let c = parse("t\nI1 0 b 1\nRa b 0 1d3\nRb b 0 2.5D-1\nRc b 0 1.5\u{b5}\n").unwrap();
        assert_eq!((resistance(&c, "ra"), resistance(&c, "rb")), (1000.0, 0.25));
        assert!((resistance(&c, "rc") - 1.5e-6).abs() < 1e-20 && c.warnings.is_empty());
        // `5A` is 5e-18 in ngspice 45.2 (`I1 0 b 5A` into 1 ohm: v(b) = 5e-18) and 5 A in Xyce: read as ngspice, with a warning
        let c = parse("t\nI1 0 b pulse(1A 5A 1 1 1 1 9)\nR1 b 0 1\n").unwrap();
        assert_eq!(c.warnings.len(), 1, "{:?}", c.warnings);
        assert!(c.warnings[0].starts_with("line 2: 1a is read as 1e-18: the letter a is atto, as in ngspice and HSPICE (Xyce takes it for the unit ampere and reads 1)"), "{:?}", c.warnings);
    }

    #[test]
    fn powers_in_formulas_go_from_the_left() {
        // ngspice 45.2: 64 for each (its manual, 2.11.5: equal precedence is evaluated from the left)
        for net in ["t\nB1 n 0 V=2**3**2\nR1 n 0 1k\n", "t\nB1 n 0 V=2^3^2\nR1 n 0 1k\n", "t\nVa a 0 2\nB1 n 0 V=v(a)**3**2\nR1 n 0 1k\n", "t\nV1 n 0 {2**3**2}\nR1 n 0 1k\n", "t\n.param p=2**3**2\nV1 n 0 p\nR1 n 0 1k\n"] {
            assert!((op_value(net, "v(n)") - 64.0).abs() < 1e-9, "{net}");
        }
        // the integer division and the rounding of ngspice in a formula: 7 \ 2 = 3, nint(3.5) = 4
        assert!((op_value("t\nVa a 0 7\nB1 n 0 V=v(a)\\2 + nint(v(a)/2)\nR1 n 0 1k\n", "v(n)") - 7.0).abs() < 1e-9);
    }

    /// The source `name` of a netlist, in a transient analysis with the print step and the end `tran`.
    fn source(c: &Circuit, name: &str, tran: (f64, f64)) -> Source {
        match &c.devices[c.find_device(name).unwrap()].kind {
            Kind::Vsource { src, .. } | Kind::Isource { src, .. } => Source { tran: Some(tran), ..src.clone() },
            _ => panic!("{name} is not a source"),
        }
    }

    /// The transient analysis of a netlist: the value of one signal at the times `at` (linear interpolation).
    fn tran_values(netlist: &str, signal: &str, at: &[f64]) -> Vec<f64> {
        let (tables, _) = crate::run::simulate(netlist, &[], &ParseOptions::default()).unwrap();
        let (t, v) = (&tables[0].sweep, tables[0].signal(signal).unwrap());
        at.iter()
            .map(|x| {
                let k = t.partition_point(|y| y < x).clamp(1, t.len() - 1);
                v[k - 1] + (v[k] - v[k - 1]) * (x - t[k - 1]) / (t[k] - t[k - 1])
            })
            .collect()
    }

    #[test]
    fn waveform_parameters_left_out_take_the_defaults_of_spice() {
        // ngspice manual 4.1: a parameter that is left out or zero takes its default, TR = TF = TSTEP,
        // PW = PER = TSTOP, FREQ = 1/TSTOP, TAU1 = TAU2 = TSTEP, TD2 = TD1 + TSTEP. The numbers are those of
        // ngspice 45.2 for `.tran 10u 4m 0 0.5u` (`meas tran x find v(n) at=T`).
        let c = parse("t\nV7 g 0 pulse(0 1 1m 0 0 1m 2m)\nV8 h 0 sin(0 1)\nV9 i 0 exp(0 1 1m)\nV10 j 0 pulse(0 1)\nRg g 0 1k\nRh h 0 1k\nRi i 0 1k\nRj j 0 1k\n").unwrap();
        let tran = (10e-6, 4e-3);
        let at = |name: &str, t: f64| source(&c, name, tran).at(t);
        for (t, v) in [(0.93e-3, 0.0), (1.005e-3, 0.5), (1.02e-3, 1.0), (2.25e-3, 0.0), (3.1e-3, 1.0)] {
            assert!((at("v7", t) - v).abs() < 1e-9, "pulse with zero edges at {t}");
        }
        for (t, v) in [(0.3e-3, 4.539905e-1), (0.93e-3, 9.939609e-1), (2.25e-3, -3.826834e-1), (3.7e-3, -4.539905e-1)] {
            assert!((at("v8", t) - v).abs() < 1e-6, "sin(0 1) at {t}");
        }
        // (equation 4.2 of the manual with TAU1 = TAU2 = 10 us and TD2 = 1.01 ms; ngspice, which interpolates
        // between its time points, gives 0.3932798 and 0.2326168)
        for (t, v, ngspice) in [(0.93e-3, 0.0, 0.0), (1.005e-3, 1.0 - (-0.5f64).exp(), 3.932798e-1), (1.02e-3, (-1f64).exp() - (-2f64).exp(), 2.326168e-1), (1.3e-3, 0.0, 0.0)] {
            assert!((at("v9", t) - v).abs() < 1e-9 && (at("v9", t) - ngspice).abs() < 3e-4, "exp(0 1 1m) at {t}: {}", at("v9", t));
        }
        for (t, v) in [(5e-6, 0.5), (0.3e-3, 1.0), (3.7e-3, 1.0)] {
            assert!((at("v10", t) - v).abs() < 1e-9, "pulse(0 1) at {t}");
        }
        // the transient analysis itself: ngspice 45.2 with `.tran 0.1n 3n` gives 0.2, 0.5 and 0.8 V
        let v = tran_values("t\nV1 in 0 pulse(0 1 1n 0 0 5n 10n)\nR1 in 0 1k\n.tran 0.1n 3n\n", "v(in)", &[1.02e-9, 1.05e-9, 1.08e-9, 2e-9]);
        for (got, want) in v.iter().zip([0.2, 0.5, 0.8, 1.0]) {
            assert!((got - want).abs() < 1e-9, "{v:?}");
        }
        // an edge that is written is kept as it is written, however short
        let c = parse("t\nV1 a 0 pulse(0 1 0 1e-18 1e-18 1 2)\nR1 a 0 1\n").unwrap();
        assert!((source(&c, "v1", (1e-16, 1e-14)).at(0.5e-18) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn pulse_count_and_the_other_waveforms() {
        // the order of the two frequencies is ngspice's (`I1 0 1 sffm(0 5 10k 3 1k)` into 1 ohm: ngspice 45.2 gives
        // 1.545083 V at 50 us, 5 sin(2 pi 1k t + 3 sin(2 pi 10k t)); SPICE3 and Xyce give -3.999267 V): said where
        // the modulation is the faster one
        let c = parse("t\nI1 0 b sffm(0 5 10khz 3 1khz)\nR1 b 0 1\n").unwrap();
        assert!((source(&c, "i1", (5e-6, 1e-3)).at(50e-6) - 1.545083).abs() < 1e-5);
        assert!(c.warnings.len() == 1 && c.warnings[0].starts_with("line 2: i1: sffm is read as sffm(vo va fm mdi fc), a carrier of 1000 Hz modulated at 10000 Hz"), "{:?}", c.warnings);
        assert!(parse("t\nI1 0 b sffm(0 5 1k 3 10k)\nR1 b 0 1\n").unwrap().warnings.is_empty());
        // ngspice 45.2, `.tran 10u 4m 0 0.5u` and `meas tran x find v(n) at=T` (manual 4.1.1, 4.1.4 to 4.1.6)
        let c = parse("t\nV1 a 0 sffm(0.2 1 500 4 5k 0.5m 45 30)\nV2 b 0 am(0.1 1 0.5 500 5k 0.5m 45 30)\n\
                       V3 c 0 pwl(0 0 0.2m 1 0.5m 1 0.6m 0) r=0\nV4 d 0 pwl(0 0 0.2m 1 0.5m 1 0.6m 0 0.8m 1) r=0.2m\n\
                       V5 e 0 pwl(0 0 0.2m 1 0.5m 1 0.6m 0) td=1m\nV6 f 0 pulse(0 1 0 0.1m 0.1m 0.3m 1m 2)\n\
                       I7 0 g PWL 0 0 1m 2m R\nV8 h 0 PL 0 0 5V 5NS\nV9 i 0 PU 0 1 1n 1n 1n 5n 20n\n\
                       Ra a 0 1k\nRb b 0 1k\nRc c 0 1k\nRd d 0 1k\nRe e 0 1k\nRf f 0 1k\nRg g 0 1k\nRh h 0 1k\nRi i 0 1k\n").unwrap();
        let at = |name: &str, t: f64| source(&c, name, (10e-6, 4e-3)).at(t);
        let check = |name: &str, tol: f64, points: &[(f64, f64)]| {
            for (t, v) in points {
                assert!((at(name, *t) - v).abs() < tol, "{name} at {t}: {} for {v}", at(name, *t));
            }
        };
        // (ngspice interpolates between its time points: three digits for the two carriers)
        check("v1", 1e-3, &[(0.3e-3, 0.0), (0.62e-3, 1.193855), (0.7e-3, -0.7717686), (1.3e-3, 0.09803976), (3.1e-3, 0.9187614)]);
        check("v2", 1e-3, &[(0.3e-3, 0.0), (0.62e-3, -1.232710), (0.93e-3, 1.514329), (2.25e-3, -0.7659972), (3.7e-3, 0.3530698)]);
        check("v3", 1e-9, &[(0.3e-3, 1.0), (0.62e-3, 0.1), (0.7e-3, 0.5), (1.3e-3, 0.5), (3.1e-3, 0.5)]);
        check("v4", 1e-9, &[(0.62e-3, 0.1), (0.93e-3, 1.0), (1.3e-3, 0.5), (1.55e-3, 1.0), (3.7e-3, 0.5)]);
        check("v5", 1e-9, &[(0.93e-3, 0.0), (1.005e-3, 0.025), (1.02e-3, 0.1), (1.3e-3, 1.0), (1.55e-3, 0.5), (2.25e-3, 0.0)]);
        check("v6", 1e-9, &[(0.3e-3, 1.0), (0.62e-3, 0.0), (1.005e-3, 0.05), (1.02e-3, 0.2), (1.3e-3, 1.0), (2.25e-3, 0.0), (3.1e-3, 0.0)]);
        // HSPICE: R without a value repeats the whole sequence, PL takes the value before the time
        // (VIN 1 0 PL 0 0 5V 5NS), and PU is PULSE
        check("i7", 1e-12, &[(0.5e-3, 1e-3), (1.5e-3, 1e-3), (3.25e-3, 0.5e-3)]);
        check("v8", 1e-9, &[(2.5e-9, 2.5), (1.0, 5.0)]);
        check("v9", 1e-9, &[(4e-9, 1.0), (1.5e-9, 0.5)]);
        // the corners of a repeated sequence and of a counted pulse are time points of the analysis
        let b = source(&c, "v3", (10e-6, 4e-3)).breakpoints(2e-3);
        assert!([0.8e-3, 1.1e-3, 1.2e-3, 1.8e-3].iter().all(|t| b.iter().any(|x| (x - t).abs() < 1e-15)), "{b:?}");
        let b = source(&c, "v6", (10e-6, 4e-3)).breakpoints(4e-3);
        assert!(b.iter().any(|x| (x - 1.5e-3).abs() < 1e-15) && !b.iter().any(|x| *x > 1.5e-3 + 1e-12), "{b:?}");
        // what is not read says so
        for (line, what) in [("V1 x 0 trnoise(1m 1u 0 0)", "the waveform trnoise is not supported"), ("V1 x 0 trrandom(1 1u 0 1)", "the waveform trrandom is not supported"), ("V1 x 0 nosuch", "\"nosuch\" is not a value, a parameter or a waveform"), ("V1 x 0 pulse(0 1 0 1n 1n 5n 10n 2 7)", "PULSE takes at most 8 numbers, 9 are given"), ("V1 x 0 pwl(0 0 1m 1 2m 0) r=0.5m", "r = 0.0005 is not one of the time points"), ("V1 x 0 pwl(0 0 1m)", "PWL needs pairs of time and value")] {
            let e = parse(&format!("t\n{line}\nR1 x 0 1k\n")).unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
        }
        // a parameter named like a short waveform word is a value
        let c = parse("t\n.param am=3 pl=4\nV1 a 0 am\nV2 b 0 dc pl\nR1 a b 1k\n").unwrap();
        assert_eq!((source(&c, "v1", (1.0, 1.0)).dc, source(&c, "v2", (1.0, 1.0)).dc), (3.0, 4.0));
    }

    #[test]
    fn what_an_element_does_not_take_is_reported() {
        // a loss written onto the ideal line, a misspelt parameter, a parameter of another simulator
        let c = parse("t\nV1 a 0 1\nR1 a b 50\nT1 b 0 c 0 z0=50 td=1n r=5\nR2 c 0 50 foo=3\nC1 c 0 4u AGE=87600\nC2 c 0 1p ix=0\nR3 c 0 50 foo=4\nR4 c 0 50 foo=5 tc1=1m\nL1 c d 1n extra\nR5 d 0 1\n").unwrap();
        assert_eq!(
            c.warnings,
            [
                "line 4: t1: the parameter r is not known for a transmission line and is not used",
                "line 5: r2: the parameter foo is not known for a resistor and is not used (the same on 2 more lines)",
                "line 6: c1: the parameter age is not known for a capacitor and is not used",
                "line 7: c2: the parameter ix is not known for a capacitor and is not used",
                "line 10: l1: the word \"extra\" is not known for an inductor and is not used",
            ]
        );
        // what the elements take gives no warning
        let c = parse("t\nV1 a 0 dc 1 ac 1\nR1 a b r=50 tc1=1m tc2=1u m=2\nC1 b 0 1p ic=0.5 m=2\nL1 b c 1n ic=1m\nT1 c 0 d 0 zo=50 td=1n\nD1 d 0 dm area=2 m=3 off\n\
                       M1 d a 0 0 nm w=1u l=1u ad=1p as=1p pd=4u ps=4u m=2\nQ1 d a 0 qm area=2 m=2\nS1 d 0 a 0 sm on\nE1 e 0 a 0 2\nG1 0 e a 0 1m\nR2 e 0 1k\n\
                       .model dm d\n.model nm nmos\n.model qm npn\n.model sm sw\n").unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    }

    #[test]
    fn a_coupling_that_names_a_core_is_refused() {
        // (the coupling of a magnetic core in Xyce and PSpice: the inductors would saturate)
        let e = parse("t\nV1 1 0 sin(0 1 60)\nR1 1 2 1k\nL1 2 0 200\nL2 3 0 100\nR2 3 0 1k\nK1 L1 L2 1 nlcore\n.model nlcore core\n").unwrap_err().to_string();
        assert!(e.starts_with("line 7: k1 l1 l2 1 nlcore: the coupling names \"nlcore\"") && e.contains("magnetic core"), "{e}");
        let e = parse("t\nV1 1 0 1\nL1 1 0 1\nL2 2 0 1\nL3 3 0 1\nK1 L1 L2 L3 0.9\n").unwrap_err().to_string();
        assert!(e.contains("more than two inductors"), "{e}");
        assert!(parse("t\nV1 1 0 1\nR1 1 2 1\nL1 2 0 1\nL2 3 0 1\nR2 3 0 1\nK1 L1 L2 0.9\n").is_ok());
    }

    #[test]
    fn controlled_sources_as_hspice_writes_them() {
        // HSPICE user guide, E and G elements: Exxx n+ n- [VCVS] in+ in- gain [MAX=val] [MIN=val],
        // Gxxx n+ n- [VCCS] in+ in- transconductance; the output is kept between MIN and MAX
        assert!((op_value("t\nVa a 0 1\nE1 c 0 VCVS a 0 3\nR1 c 0 1k\n", "v(c)") - 3.0).abs() < 1e-9);
        assert!((op_value("t\nVa a 0 1\nG1 0 c VCCS a 0 2m\nRl c 0 1k\n", "v(c)") - 2.0).abs() < 1e-9);
        assert!((op_value("t\nVa a 0 1\nE1 c 0 a 0 2 MAX=1.5\nR1 c 0 1k\n", "v(c)") - 1.5).abs() < 1e-9);
        assert!((op_value("t\nVa a 0 1\nE1 c 0 a 0 2 MAX=2.5\nR1 c 0 1k\n", "v(c)") - 2.0).abs() < 1e-9);
        assert!((op_value("t\nVa a 0 1\nE1 c 0 a 0 2 MIN=2.5 MAX=4\nR1 c 0 1k\n", "v(c)") - 2.5).abs() < 1e-9);
        assert!((op_value("t\nVa a 0 -1\nG1 0 c a 0 2m MIN=-1m\nRl c 0 1k\n", "v(c)") + 1.0).abs() < 1e-9);
        // inside a subcircuit the controlling nodes are those of the instance
        assert!((op_value("t\n.subckt amp i o\nE1 o 0 VCVS i 0 4 MAX=3\n.ends\nVa a 0 0.5\nX1 a c amp\nR1 c 0 1k\n", "v(c)") - 2.0).abs() < 1e-9);
    }

    #[test]
    fn directives_may_stand_before_the_elements_they_name() {
        // ngspice manual 2.1.1: the order of the lines is arbitrary
        let rc = "V1 in 0 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n";
        for first in [".nodeset v(out)=0.5", ".noise v(out) v1 dec 10 1 1k", ".tf v(out) v1", ".pz v(out) v1", ".ic v(out)=1"] {
            let c = parse(&format!("t\n{first}\n{rc}")).unwrap_or_else(|e| panic!("{first}: {e}"));
            assert!(c.warnings.is_empty(), "{first}: {:?}", c.warnings);
        }
        let c = parse(&format!("t\n.nodeset v(out)=0.5\n.ic v(out)=1\n.noise v(out) v1 dec 10 1 1k\n.op\n{rc}")).unwrap();
        assert_eq!((c.nodesets.len(), c.ics.len(), c.analyses.len()), (1, 1, 2));
        assert!(matches!(c.analyses[0], Analysis::Noise { .. }) && matches!(c.analyses[1], Analysis::Op));
        // the capacitor discharges from the initial condition written at the top: exp(-t / RC) with RC = 1 ms
        let v = tran_values(&format!("t\n.ic v(out)=1\n.tran 10u 3m uic\n{rc}"), "v(out)", &[1e-3, 2e-3]);
        assert!((v[0] - (-1f64).exp()).abs() < 2e-3 && (v[1] - (-2f64).exp()).abs() < 2e-3, "{v:?}");
        // a node that no element makes is still an error, at the line of the directive
        let e = parse(&format!("t\n.ic v(nosuch)=1\n{rc}")).unwrap_err().to_string();
        assert!(e.starts_with("line 2: ") && e.contains("node \"nosuch\" does not exist"), "{e}");
    }

    #[test]
    fn option_scale_is_the_unit_of_lengths() {
        // level 1 in saturation: id = kp/2 w/(l - 2 ld) (vgs - vto)^2 = 50u * 10u/0.8u = 0.625 mA; ngspice 45.2
        // gives 0.625000 mA for both ways of writing the transistor
        let deck = |scale: &str, size: &str| format!("t\n{scale}\n.model nm nmos level=1 vto=0.5 kp=100u ld=0.1u tox=10n\nM1 d g 0 0 nm {size}\nVg g 0 1.5\nVd d 0 1.5\n");
        for net in [deck("", "w=10u l=1u"), deck(".option scale=1u", "w=10 l=1"), deck(".OPTIONS SCALE=1u", "w=10 l=1 ad=20 pd=24")] {
            assert!((op_value(&net, "i(vd)") + 0.625e-3).abs() < 1e-9, "{net}");
        }
        // the option may stand below the elements
        let net = "t\n.model nm nmos level=1 vto=0.5 kp=100u ld=0.1u\nM1 d g 0 0 nm w=10 l=1 ad=20 as=20 pd=24 ps=24\nVg g 0 1.5\nVd d 0 1.5\n.option scale=1u\n";
        assert!((op_value(net, "i(vd)") + 0.625e-3).abs() < 1e-9);
        let c = parse(net).unwrap();
        let Kind::Mosfet { w, l, ad, pd, .. } = &c.devices[c.find_device("m1").unwrap()].kind else { panic!() };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9 * b;
        assert!(close(*w, 10e-6) && close(*l, 1e-6) && close(*ad, 20e-12) && close(*pd, 24e-6) && c.warnings.is_empty(), "{:?}", c.warnings);
        // an option that is not used says where it stands
        let c = parse("t\nV1 a 0 1\nR1 a 0 1\n.opt acct reltol=0.003\n").unwrap();
        assert_eq!((c.options.reltol, c.warnings.as_slice()), (0.003, &["line 4: option acct is not used".to_string()][..]));
    }

    #[test]
    fn a_version_in_three_parts_is_a_number() {
        for (text, x) in [("4.8.0", Some(4.8)), ("4.6.5", Some(4.65)), ("'3.3.0'", Some(3.3)), ("111.2.1", Some(111.21)), ("4.5", None), ("4.8.x", None), ("4..0", None), ("4.8.0.1", None), ("ver", None)] {
            assert_eq!(version_in_parts(text), x, "{text}");
        }
    }

    #[test]
    fn models_given_in_bins_and_models_that_are_not_built_in() {
        // a model in bins: the card whose ranges hold l and w, min <= value < max (the rule of ngspice):
        // id = kp/2 w/l (vgs - vto)^2 = 0.5 mA with kp = 100u at l = 1u, 0.75 mA with kp = 300u at l = 2u
        let bins = ".model nch.1 nmos level=1 vto=0.5 kp=100u lmin=0.1u lmax=2u wmin=0.1u wmax=20u\n.model nch.2 nmos level=1 vto=0.5 kp=300u lmin=2u lmax=3u wmin=0.1u wmax=20u\n";
        let net = format!("t\nVg g 0 1.5\nV1 d1 0 1.5\nV2 d2 0 1.5\nM1 d1 g 0 0 nch l=1u w=10u\nM2 d2 g 0 0 nch l=2u w=10u\n{bins}");
        assert!((op_value(&net, "i(v1)") + 0.5e-3).abs() < 1e-9 && (op_value(&net, "i(v2)") + 0.75e-3).abs() < 1e-9);
        let msg = |net: &str| parse(net).unwrap_err().to_string();
        let e = msg(&format!("t\nVd d 0 1\nM1 d d 0 0 nch l=4u w=10u\n{bins}"));
        assert!(e.contains("model nch is given in 2 bins (nch.1 to nch.2)") && e.contains("none of them holds l = 4e-6"), "{e}");
        // the level is said before anything about the other parameters of the card
        let e = msg("t\nVd d 0 1\nM1 d d 0 0 n1 w=1u l=1u\n.model n1 nmos level=8 version=3.3.0\n");
        assert!(e.contains("MOSFET level 8 (BSIM3) is not implemented") && e.contains("OSDI"), "{e}");
        let e = msg("t\nVd d 0 1\nM1 d d 0 0 n1 w=1u l=1u\n.model n1 nmos level=10 capmod=3\n");
        assert!(e.contains("MOSFET level 10 (BSIM-SOI) is not implemented"), "{e}");
        let e = msg("t\nVd d 0 1\nM1 d d 0 0 nch l=1u w=1u\n.model nch.0 nmos level=54 capmod=2 lmin=0.1u lmax=20u wmin=0.1u wmax=10u\n");
        assert!(e.contains("MOSFET level 54 (BSIM4) is not implemented") && e.contains("model nch.0, the bin of nch for this length and width"), "{e}");
        // a VDMOS model, with three or four terminals
        for line in ["M1 d d 0 irf", "M1 d d 0 0 irf"] {
            let e = msg(&format!("t\nVd d 0 1\n{line}\n.model irf vdmos(kp=2.9 vto=3)\n"));
            assert!(e.contains("model irf is a VDMOS model"), "{e}");
        }
        assert!(msg("t\nVd d 0 1\nM1 d d 0 0 nosuch\n").contains("model \"nosuch\" is not defined"));
        // the PSpice form of a source by formula, without `=`
        assert!((op_value("t\nV1 1 0 1\nE1 2 0 value { v(1)*2 }\nR2 2 0 1k\n", "v(2)") - 2.0).abs() < 1e-9);
    }

    #[test]
    fn a_name_defined_twice() {
        // two elements of one name: an error, as in ngspice 45.2 ("Error on line 4", no run)
        let e = parse("t\nV1 a 0 1\nR1 a 0 1k\nR1 a 0 2k\n").unwrap_err().to_string();
        assert!(e.starts_with("line 4: r1 a 0 2k: the name r1 is used a second time") && e.contains("at line 3"), "{e}");
        let e = parse("t\n.subckt s p q\nR1 p q 1k\nR1 p q 1k\n.ends\nV1 a 0 1\nX1 a 0 s\n").unwrap_err().to_string();
        assert!(e.starts_with("line 4: r1 p q 1k: the name x1.r1 is used a second time"), "{e}");
        let e = parse("t\n.subckt s p q\nR1 p q 1k\n.ends\nV1 a 0 1\nX1 a 0 s\nX1 a 0 s\n").unwrap_err().to_string();
        assert!(e.starts_with("line 7: x1 a 0 s: the name x1 is used a second time"), "{e}");
        // the same name in two instances is two elements
        assert!(parse("t\n.subckt s p q\nR1 p q 1k\n.ends\nV1 a 0 1\nX1 a 0 s\nX2 a 0 s\nR1 a 0 1k\n").is_ok());
        // two model cards of one name: the first is used, as in ngspice 45.2 (v(b) = 0.62944 V there, which
        // is the diode with is = 1e-14), and a warning names both lines
        let c = parse("t\nV1 a 0 1\nR1 a b 1k\nD1 b 0 dm\n.model dm d is=1e-14\n.model dm d is=1e-12\n").unwrap();
        let Kind::Diode { model, .. } = &c.devices[c.find_device("d1").unwrap()].kind else { panic!() };
        assert_eq!(model.is, 1e-14);
        assert_eq!(c.warnings, ["line 6: the model dm is defined a second time; this card is not used, the first one is (line 5), as in ngspice"]);
        // two subcircuits of one name: the first is used (ngspice 45.2: "redefinition of .subckt s, ignored")
        let c = parse("t\n.subckt s p q\nR1 p q 1k\n.ends\n.subckt s p q\nR1 p q 2k\n.ends\nV1 a 0 1\nX1 a 0 s\n").unwrap();
        assert_eq!(resistance(&c, "x1.r1"), 1e3);
        assert_eq!(c.warnings, ["line 5: the subcircuit s is defined a second time; this definition is not used, the first one is (line 2), as in ngspice"]);
    }

    #[test]
    fn model_parameters_without_equals() {
        // SPICE2 wrote a model card as `name value` pairs; the values are those of the card
        let c = parse("rtl inverter\nVCC 4 0 5\nRB 1 2 10K\nQ1 3 2 0 Q1\nRC 3 4 1K\nV1 1 0 0\n.MODEL Q1 NPN BF 20 RB 100 TF .1NS CJC 2PF\n").unwrap();
        match &c.devices[c.find_device("q1").unwrap()].kind {
            Kind::Bjt { model, .. } => {
                assert_eq!((model.bf, model.rb, model.cjc), (20.0, 100.0, 2e-12));
                assert!((model.tf - 1e-10).abs() < 1e-22, "{}", model.tf);
            }
            _ => panic!(),
        }
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        // with and without parentheses, with and without '=', and mixed: a level 1 MOSFET in saturation
        // carries kp/2 W/L (vgs - vto)^2 = 2e-5/2 * 5 * (3 - 1)^2 = 0.2 mA
        for card in ["nmos(vto=1 kp=2e-5)", "nmos(vto 1 kp 2e-5)", "nmos vto 1 kp 2e-5", "nmos(vto=1 kp 2e-5)", "nmos (vto 1 kp=2e-5)"] {
            let i = op_value(&format!("m\nvd d 0 5\nvg g 0 3\nm1 d g 0 0 nm w=10u l=2u\n.model nm {card}\n"), "i(vd)");
            assert!((i + 2e-4).abs() < 1e-9, "{card}: {i}");
        }
        // a diode at 1 mA: n vt ln(i / is + 1) = 2 * 25.8520 mV * ln(1e9 + 1) = 1.0715 V at 27 C (plus gmin: 1e-12 S)
        let v = op_value("d\ni1 0 a 1m\nd1 a 0 dm\n.model dm d(is 1e-12 n 2)\n", "v(a)");
        let vt = K_OVER_Q * 300.15;
        assert!((v - 2.0 * vt * (1e9f64 + 1.0).ln()).abs() < 1e-6, "{v}");
        // the level of a card is read in this form too: a level the simulator does not have is refused
        let e = parse("m\nvd d 0 5\nm1 d d 0 0 nm w=10u l=2u\n.model nm nmos(vto 1 kp 2e-5 level 6)\n").unwrap_err();
        assert!(format!("{e:#}").contains("level 6"), "{e:#}");
        // a name without a value is an error that names it
        let e = parse("m\nvd d 0 5\nm1 d d 0 0 nm\n.model nm nmos(vto 1 kp)\n").unwrap_err();
        assert!(format!("{e:#}").contains("\"kp\" has no value"), "{e:#}");
        // also where another parameter follows: that one's name is not the value
        let e = parse("m\nvd d 0 5\nm1 d d 0 0 nm\n.model nm nmos(kp vto=1)\n").unwrap_err();
        assert!(format!("{e:#}").contains("\"kp\" has no value"), "{e:#}");
        let e = parse("m\nvd d 0 5\nm1 d d 0 0 nm\n.model nm nmos(kp 2e-5 = 1)\n").unwrap_err();
        assert!(format!("{e:#}").contains("has no value"), "{e:#}");
    }

    /// `off` on the line of a bipolar transistor picks the state of a circuit that has two: the values of
    /// ngspice 45.2. The words of the distortion analysis on a source say nothing to the others.
    #[test]
    fn off_on_a_transistor_picks_the_state_of_a_flip_flop() {
        let v = |q1: &str, q2: &str, node: &str| {
            op_value(&format!("ff\nvcc 5 0 5\nr1 5 1 1k\nr2 5 2 1k\nr3 1 4 10k\nr4 2 3 10k\nq1 1 3 0 qm {q1}\nq2 2 4 0 qm {q2}\n.model qm npn(bf=100 is=1e-16)\n"), node)
        };
        for (q1, q2, v1, v2) in [("off", "", 4.619879, 7.356493e-2), ("", "off", 7.356493e-2, 4.619879), ("1 off", "1", 4.619879, 7.356493e-2)] {
            let (a, b) = (v(q1, q2, "v(1)"), v(q1, q2, "v(2)"));
            assert!((a - v1).abs() < 2e-4 && (b - v2).abs() < 2e-4, "{q1:?} {q2:?}: {a} {b}");
        }
        let v = op_value("d\nv1 1 0 dc 2 ac 1 sin(2 1 1k) distof1 0 distof2 0.5 30\nr1 1 0 1k\n", "v(1)");
        assert_eq!(v, 2.0);
        let c = parse("d\nv1 1 0 sin 0 1 1k 0 0 distof1 0 distof2 0\nr1 1 0 1k\n").unwrap();
        assert!((source(&c, "v1", (1e-6, 1e-3)).at(0.25e-3) - 1.0).abs() < 1e-12);
    }

    /// Cards that no built-in model reads may hold words without a value (`vdmos nchan`, `noprint`): the
    /// message names the model that is missing, not the way its card is written.
    #[test]
    fn a_card_of_a_missing_model_is_refused_for_the_model() {
        let refusal = |text: &str| format!("{:#}", parse(&format!("t\nvd d 0 1\n{text}\n")).unwrap_err());
        for (text, says) in [
            ("m1 d d 0 irf\n.model irf vdmos nchan vto=3 kp=2.9", "model irf is a VDMOS model"),
            ("q1 d d 0 qn l=1\n.model qn nbjt level=1\n+ options defa=1p\n+ x.mesh width=1 number=10", "a numerical device of CIDER"),
            ("d1 d 0 dn\n.model dn numd level=1\n+ options defa=1p", "a numerical device of CIDER"),
            ("m1 d d 0 0 nn\n.model nn numos level=2\n+ output stat", "a numerical device of CIDER"),
            ("m1 d d 0 0 nn\n.model nn nmos(level=55 rth0 94 = .006)", "MOSFET level 55 (BSIM-SOI)"),
            ("d1 d 0 dn\n.model dn npn", "is not a diode model, it is of the type npn"),
            ("a1 d 0 g\n.model g gain(in_offset=0 x_array=[1 2 3] y_array=[0 1 4])", "element type 'a' is not supported"),
        ] {
            let e = refusal(text);
            assert!(e.contains(says), "{text}: {e}");
        }
        // a card that nothing uses does not stop the netlist, and `noprint` on a lossy line says nothing about the line
        parse("t\nvd d 0 1\nr1 d 0 1k\n.model irf vdmos nchan vto=3\n").unwrap();
        parse("t\nvd d 0 1\no1 d 0 b 0 line\nrl b 0 50\n.model line ltra nocontrol noprint rel=10 r=0 g=0 l=9.13n c=3.65p len=2.54\n").unwrap();
    }

    /// Elements with a model of their own in the places where a model, a multiplier, the unit of length and
    /// `temper` can come from: a local card, an instance with `m=`, `.options scale=`, a `.func`. Against
    /// ngspice 45.2 (the operating point of each deck, or of the deck with the instances written out).
    #[test]
    fn elements_with_models_inside_multiplied_and_scaled_blocks() {
        // a resistor by its geometry, its card inside the subcircuit, three instances in parallel: 100 * 18 / (3 * 1.8)
        let r = |options: &str, l: &str, w: &str| op_value(&format!("r\nv1 a 0 1\nx1 a 0 s m=3\n.subckt s p n\nr1 p n rm l={l} w={w}\n.model rm r(rsh=100 narrow=0.1u short=1u)\n.ends\n{options}\n"), "i(v1)");
        assert!((r("", "20u", "2u") + 3.0 / 1000.0).abs() < 1e-12, "{}", r("", "20u", "2u"));
        assert!((r(".options scale=1u", "20", "2") + 3.0 / 1000.0).abs() < 1e-12);
        // a resistor that is a formula, a JFET and a MESFET: four in parallel carry four times the current of one
        // (but for `gmin`, 1e-12 S at each junction, which is not multiplied)
        for one in ["r1 p n r='1k*(1+v(p,n))'", "j1 p n n jm 2\n.model jm njf(vto=-2 beta=1m rd=20)", "z1 p n n zm\n.model zm nmf(vto=-1 beta=2m)"] {
            let i = |m: u32| op_value(&format!("m\nv1 a 0 1.5\nx1 a 0 s m={m}\n.subckt s p n\n{one}\n.ends\n"), "i(v1)");
            assert!((i(4) / i(1) - 4.0).abs() < 1e-7 && i(1) < -1e-4, "{one}: {} {}", i(1), i(4));
        }
        // a current-controlled switch in a block that stands four times: each copy sees its own 1.5 mA and is on
        // (its threshold is 1 mA), though the source of the four carries 6 mA; at 0.75 mA each copy is off
        let w = |i: f64| op_value(&format!("w\ni1 0 a {}\nx1 a b s m=4\nv2 c 0 1\nr2 c b 1k\n.subckt s p q\nv1 p 0 0\nw1 q 0 v1 wm\n.model wm csw(it=1m ih=0.1m ron=4 roff=4g)\n.ends\n", 4.0 * i), "v(b)");
        assert!((w(1.5e-3) - 1.0 / 1001.0).abs() < 1e-9 && w(0.75e-3) > 0.999, "{} {}", w(1.5e-3), w(0.75e-3));
        // the circuit temperature in a function, a condition and a parameter, set after them
        let deck = "t\n.func k(x) {x*(temper+273.15)/300.15}\n.param r={k(1k)}\n.if (temper > 100)\nr1 a 0 {r}\n.else\nr1 a 0 1\n.endif\nv1 a 0 1\n.temp 127\n";
        assert!((op_value(deck, "i(v1)") + 300.15 / 400.15 / 1e3).abs() < 1e-12, "{}", op_value(deck, "i(v1)"));
        // one remark on a line is made once, however often the parameters are read for the temperature
        let c = parse("t\n.param t0={temper*0+85} c=5a\nr1 a 0 1k\nv1 a 0 1\n.temp {t0}\n.param temper=3\n").unwrap();
        assert_eq!((c.options.temp, c.warnings.len()), (85.0, 2), "{:?}", c.warnings);
    }
}
