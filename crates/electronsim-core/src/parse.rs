//! The netlist reader: SPICE syntax to a [`Circuit`].
//!
//! Elements `R C L K V I E G F H B T D Q M S X`, `.model`, `.subckt`
//! (nested, with parameters), `.param`, `.func`, `.include`, `.lib`,
//! `.if/.elseif/.else/.endif`, `.global`, `.temp`, `.options`, `.ic`,
//! `.nodeset`, the analyses `.op .dc .ac .tran .noise .tf .pz .sp`, and
//! `.print/.plot/.save/.probe`. The first line is the title, as in every
//! SPICE. Expressions go in braces or quotes.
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
use crate::expr::{Rng, Scope, value};
use crate::osdi;
use crate::models::cryo_ekv::Card;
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
}

#[derive(Clone, Debug)]
struct Subckt {
    ports: Vec<String>,
    /// default parameters, in order (name, raw value)
    params: Vec<(String, String)>,
    lines: Vec<String>,
}

#[derive(Clone, Debug)]
struct RawModel {
    card: Option<std::sync::Arc<Card>>,
    kind: String,
    params: Vec<(String, String)>,
}

struct Ctx {
    circuit: Circuit,
    subckts: HashMap<String, Subckt>,
    models: HashMap<String, RawModel>,
    globals: HashSet<String>,
    /// controlled sources and couplings to resolve by name at the end:
    /// (device index, referenced name, prefix it was used under)
    pending: Vec<(usize, String, String)>,
    rng: Option<Rng>,
    /// user functions (`.func`)
    funcs: Funcs,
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
}

impl Ctx {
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

/// The lines of a block that its conditions keep: `.if (expr)`,
/// `.elseif (expr)`, `.else`, `.endif`, nested. The parameters defined
/// outside the conditions are resolved first (`overrides` replace them),
/// then those inside the branches that are kept.
fn active_lines(lines: &[String], scope: &mut Scope, overrides: &HashMap<String, f64>) -> Result<Vec<String>> {
    let cond = |l: &str| l.starts_with(".if") || l.starts_with(".elseif") || l.starts_with(".else") || l.starts_with(".endif");
    if !lines.iter().any(|l| cond(l)) {
        resolve_params(lines, scope, overrides)?;
        return Ok(lines.to_vec());
    }
    // parameters outside every condition, and outside nested subcircuits
    let (mut depth, mut sub) = (0usize, 0usize);
    let mut outer = vec![];
    for l in lines {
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
    resolve_params(&outer, scope, overrides)?;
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
            let test = |text: &str, scope: &mut Scope| -> Result<bool> { Ok(value(&format!("{{{}}}", text.trim()), scope).with_context(|| l.to_string())? != 0.0) };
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
                resolve_params(std::slice::from_ref(l), scope, overrides)?;
            }
            out.push(l.clone());
        }
    }
    Ok(out)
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

/// Compile a formula written inside the subcircuit instance `prefix`.
fn formula(text: &str, scope: &Scope, prefix: &str, map: &HashMap<String, String>, ctx: &mut Ctx, line: &str) -> Result<Program> {
    let funcs = std::mem::take(&mut ctx.funcs);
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
        behav::compile(text, scope, &funcs, &mut resolve).with_context(|| line.to_string())
    };
    ctx.funcs = funcs;
    ctx.pending_cur.extend(cur);
    r
}

/// Read `.func name(a, b) = expr` (or with the body in braces).
fn read_func(line: &str, ctx: &mut Ctx) -> Result<()> {
    let r = rest_after(line, 1);
    let open = r.find('(').ok_or_else(|| anyhow!("{line}: .func takes name(arguments) = expression"))?;
    let close = r.find(')').ok_or_else(|| anyhow!("{line}: missing ')'"))?;
    let name = r[..open].trim().to_string();
    let args: Vec<String> = r[open + 1..close].split(',').map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect();
    let body = r[close + 1..].trim().trim_start_matches('=').trim();
    let body = body.strip_prefix('{').and_then(|b| b.strip_suffix('}')).unwrap_or(body);
    if name.is_empty() || body.is_empty() {
        bail!("{line}: .func takes name(arguments) = expression");
    }
    ctx.funcs.insert(name, (args, body.to_string()));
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

/// Logical lines of a netlist text: comments removed, continuations joined,
/// lower case. The first line (the title) is returned apart.
fn logical_lines(text: &str, with_title: bool) -> (String, Vec<String>) {
    let mut title = String::new();
    let mut out: Vec<String> = vec![];
    for (i, raw) in text.lines().enumerate() {
        if i == 0 && with_title {
            title = raw.trim().to_string();
            continue;
        }
        let mut line = raw.trim().to_string();
        if line.is_empty() || line.starts_with('*') {
            continue;
        }
        if let Some(p) = line.find(';') {
            line.truncate(p);
        }
        if let Some(p) = line.find(" $ ") {
            line.truncate(p);
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('+') {
            if let Some(last) = out.last_mut() {
                last.push(' ');
                last.push_str(rest.trim());
                continue;
            }
        }
        out.push(line.to_string());
    }
    (title, out)
}

/// Expand `.include` and `.lib` into the lines they stand for.
fn expand_includes(lines: Vec<String>, base: &Path, depth: usize) -> Result<Vec<String>> {
    if depth > 20 {
        bail!(".include nesting is deeper than 20 files: a file includes itself");
    }
    let mut out = vec![];
    for line in lines {
        let low = line.to_ascii_lowercase();
        if low.starts_with(".include") || low.starts_with(".inc ") || (low.starts_with(".lib") && line.split_whitespace().count() >= 3) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let file = parts.get(1).ok_or_else(|| anyhow!("{line}: a file name is missing"))?.trim_matches(|c| c == '"' || c == '\'');
            let path = if Path::new(file).is_absolute() { PathBuf::from(file) } else { base.join(file) };
            let text = read_text(&path).with_context(|| format!("reading {} (from {line:?})", path.display()))?;
            let (_, mut inner) = logical_lines(&text, false);
            if low.starts_with(".lib") {
                // the section between `.lib name` and `.endl`
                let section = parts[2].to_ascii_lowercase();
                let mut keep = vec![];
                let mut inside = false;
                for l in inner {
                    let ll = l.to_ascii_lowercase();
                    let w: Vec<&str> = ll.split_whitespace().collect();
                    if w.first() == Some(&".lib") && w.len() == 2 {
                        inside = w[1] == section;
                    } else if w.first() == Some(&".endl") {
                        inside = false;
                    } else if inside {
                        keep.push(l);
                    }
                }
                inner = keep;
            }
            out.extend(expand_includes(inner, path.parent().unwrap_or(base), depth + 1)?);
        } else {
            out.push(line);
        }
    }
    Ok(out)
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
    let (title, lines) = logical_lines(text, true);
    let base = opts.base_dir.clone().unwrap_or_else(|| PathBuf::from("."));
    let lines: Vec<String> = expand_includes(lines, &base, 0)?.into_iter().map(|l| lower_outside_quotes(&l)).collect();
    let mut ctx = Ctx { circuit: Circuit::new(&title), subckts: HashMap::new(), models: HashMap::new(), globals: HashSet::new(), pending: vec![], rng: opts.seed.map(Rng::new), funcs: Funcs::new(), pending_cur: vec![], base: base.clone(), osdi: HashMap::new(), levels: osdi::levels(), wnflag: false };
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
            ctx.subckts.insert(name, sub);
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
        } else if l == ".end" {
            break;
        } else {
            top.push(l.clone());
            i += 1;
        }
    }
    // global parameters, models and globals first: they may be used above their definition
    let mut scope = Scope { params: HashMap::new(), rng: ctx.rng.take() };
    let top = active_lines(&top, &mut scope, &opts.overrides)?;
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
            read_model(l, &mut ctx)?;
        } else if l.starts_with(".func") {
            read_func(l, &mut ctx)?;
        } else if l.starts_with(".global") {
            for n in tokens(l).into_iter().skip(1) {
                ctx.globals.insert(n);
            }
        }
    }
    instantiate(&top, &mut scope, "", &HashMap::new(), &mut ctx, 0)?;
    // references by name
    for (dev, name, prefix) in std::mem::take(&mut ctx.pending) {
        let target = ctx.circuit.find_device(&format!("{prefix}{name}")).or_else(|| ctx.circuit.find_device(&name)).ok_or_else(|| anyhow!("{} refers to {name:?}, which does not exist", ctx.circuit.devices[dev].name))?;
        let is_v = matches!(ctx.circuit.devices[target].kind, Kind::Vsource { .. });
        let is_l = matches!(ctx.circuit.devices[target].kind, Kind::Inductor { .. });
        let dname = ctx.circuit.devices[dev].name.clone();
        match &mut ctx.circuit.devices[dev].kind {
            Kind::Cccs { ctrl, .. } | Kind::Ccvs { ctrl, .. } => {
                if !is_v {
                    bail!("{dname}: the controlling element {name:?} must be a voltage source");
                }
                *ctrl = target;
            }
            Kind::Mutual { l1, l2, .. } => {
                if !is_l {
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
    // (as ngspice: the flag of `.sp` gives a circuit of one port, or of three, its S-parameters alone)
    let ports = ctx.circuit.ports.len();
    for a in &mut ctx.circuit.analyses {
        if let Analysis::Sp { noise, .. } = a && *noise && ports != 2 {
            *noise = false;
            ctx.circuit.warnings.push(format!(".sp: noise parameters are those of a two-port, and this circuit has {ports} port{}: the S-parameters come without them", if ports == 1 { "" } else { "s" }));
        }
    }
    Ok(ctx.circuit)
}

fn read_subckt(lines: &[String], start: usize) -> Result<(String, Subckt, usize)> {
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
                return Ok((name, Subckt { ports, params: pairs, lines: body }, i + 1));
            }
        }
        body.push(lines[i].clone());
        i += 1;
    }
    bail!("subcircuit {name} has no .ends")
}

/// Evaluate the `.param` lines of a block into the scope. Parameters may
/// refer to each other in any order.
fn resolve_params(lines: &[String], scope: &mut Scope, overrides: &HashMap<String, f64>) -> Result<()> {
    let mut todo: Vec<(String, String)> = vec![];
    for l in lines {
        if l.starts_with(".param") {
            let (_, pairs) = split_pairs(&tokens(&whole_values(l)));
            todo.extend(pairs);
        }
    }
    for (k, v) in overrides {
        scope.params.insert(k.to_ascii_lowercase(), *v);
    }
    todo.retain(|(k, _)| !overrides.contains_key(k));
    while !todo.is_empty() {
        let before = todo.len();
        let mut rest = vec![];
        let mut last_err = None;
        for (k, v) in todo {
            match value(&v, scope) {
                Ok(x) => {
                    scope.params.insert(k, x);
                }
                Err(e) => {
                    last_err = Some(format!("{e}"));
                    rest.push((k, v));
                }
            }
        }
        if rest.len() == before {
            bail!(".param {}: {}", rest[0].0, last_err.unwrap_or_default());
        }
        todo = rest;
    }
    Ok(())
}

fn read_model(line: &str, ctx: &mut Ctx) -> Result<()> {
    let toks = tokens(&whole_values(line));
    let (pos, pairs) = split_pairs(&toks);
    if pos.len() < 3 {
        bail!("{line}: .model needs a name and a type");
    }
    let mut params = pairs;
    let card = if pos[2]=="cryoekv" {
        let mut card = Card::default();
        if let Some(i) = params.iter().position(|(k,_)| k=="file") {
            let path = ctx.base.join(params.remove(i).1);
            let bytes = std::fs::read(&path).with_context(|| format!("reading EKV card {}",path.display()))?;
            card = serde_json::from_slice(&bytes).with_context(|| format!("invalid EKV card {}",path.display()))?;
        }
        Some(std::sync::Arc::new(card))
    } else { None };
    ctx.models.insert(pos[1].clone(), RawModel { kind: pos[2].clone(), params, card });
    Ok(())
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
    if level.fract() != 0.0 || level == 1.0 {
        bail!("{line}: the level is a whole number other than 1 (level 1 is the built-in model); {form}");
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

/// The card of a model that is given in bins (`name.1`, `name.2`, ..., each
/// with `lmin`, `lmax`, `wmin` and `wmax`): the first whose ranges hold the
/// length and the width of the instance, by the rule of ngspice,
/// min <= value < max. A device that this leaves without a card and that is
/// within 1 nm of a bin, as one at the upper limit of the last bin is,
/// takes that bin, as in ngspice. `None` when the netlist has no card
/// `name.N`.
fn binned_model(ctx: &mut Ctx, name: &str, l: f64, w: f64, scope: &mut Scope) -> Result<Option<(String, RawModel)>> {
    let family = format!("{name}.");
    let number = |card: &str| card.strip_prefix(&family).and_then(|n| n.parse::<u64>().ok());
    let mut cards: Vec<(&String, &RawModel)> = ctx.models.iter().filter(|(card, _)| number(card).is_some()).collect();
    if cards.is_empty() {
        return Ok(None);
    }
    cards.sort_by_key(|(card, _)| number(card));
    let mut limits = vec![];
    for (card, m) in &cards {
        let mut x = [f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY];
        for (x, k) in x.iter_mut().zip(["lmin", "lmax", "wmin", "wmax"]) {
            if let Some((_, v)) = m.params.iter().find(|(a, _)| a == k) {
                *x = value(v, scope).with_context(|| format!(".model {card}, parameter {k}"))?;
            }
        }
        limits.push(x);
    }
    for loose in [(false, false), (true, false), (false, true), (true, true)] {
        if let Some(i) = limits.iter().position(|x| in_bin(l, x[0], x[1], loose.0) && in_bin(w, x[2], x[3], loose.1)) {
            return Ok(Some((cards[i].0.clone(), cards[i].1.clone())));
        }
    }
    bail!("model {name} is given in {} bins ({} to {}), each for a range of lengths and widths (lmin, lmax, wmin, wmax): none of them holds l = {l:e} and w = {w:e}", cards.len(), cards[0].0, cards[cards.len() - 1].0)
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

/// A device of a compiled module: the parameters of its model card and of
/// its line go to the module by name.
fn compiled_device(ctx: &mut Ctx, scope: &mut Scope, module: osdi::Module, model_name: &str, m: &RawModel, line: DeviceLine) -> Result<Kind> {
    if line.nodes.len() > module.terminals() {
        bail!("{}: {} has {} terminals, {} nodes are given", line.text, module.name(), module.terminals(), line.nodes.len());
    }
    // a parameter value: a text for a text parameter, else an expression
    let read = |p: &osdi::Param, raw: &str, scope: &mut Scope| -> Result<osdi::Value> {
        Ok(match p.ty {
            osdi::Type::Text => osdi::Value::Text(raw.trim_matches(|c| c == '"' || c == '\'').to_string()),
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

const WAVES: [&str; 4] = ["pulse", "sin", "pwl", "exp"];

fn read_source(toks: &[String], scope: &mut Scope, line: &str) -> Result<Source> {
    let mut s = Source::default();
    let mut i = 0;
    let is_key = |t: &str| t == "dc" || t == "ac" || WAVES.contains(&t);
    while i < toks.len() {
        let t = toks[i].as_str();
        if t == "dc" {
            s.dc = value(toks.get(i + 1).ok_or_else(|| anyhow!("{line}: DC value missing"))?, scope)?;
            i += 2;
        } else if t == "ac" {
            i += 1;
            s.ac_mag = 1.0;
            if i < toks.len() && !is_key(&toks[i]) {
                s.ac_mag = value(&toks[i], scope)?;
                i += 1;
                if i < toks.len() && !is_key(&toks[i]) {
                    s.ac_phase = value(&toks[i], scope)?;
                    i += 1;
                }
            }
        } else if WAVES.contains(&t) {
            let mut a = vec![];
            i += 1;
            while i < toks.len() && !is_key(&toks[i]) {
                a.push(value(&toks[i], scope).with_context(|| line.to_string())?);
                i += 1;
            }
            let g = |k: usize, d: f64| a.get(k).copied().unwrap_or(d);
            s.wave = Some(match t {
                "pulse" => Waveform::Pulse { v1: g(0, 0.0), v2: g(1, 0.0), td: g(2, 0.0), tr: g(3, 0.0).max(1e-15), tf: g(4, 0.0).max(1e-15), pw: g(5, f64::INFINITY), per: g(6, 0.0) },
                "sin" => Waveform::Sin { vo: g(0, 0.0), va: g(1, 0.0), freq: g(2, 0.0), td: g(3, 0.0), theta: g(4, 0.0), phase: g(5, 0.0) },
                "pwl" => {
                    if a.len() % 2 != 0 {
                        bail!("{line}: PWL needs pairs of time and value");
                    }
                    Waveform::Pwl { points: a.chunks(2).map(|c| (c[0], c[1])).collect() }
                }
                _ => Waveform::Exp { v1: g(0, 0.0), v2: g(1, 0.0), td1: g(2, 0.0), tau1: g(3, 1e-9).max(1e-18), td2: g(4, f64::INFINITY), tau2: g(5, 1e-9).max(1e-18) },
            });
        } else {
            s.dc = value(t, scope).with_context(|| line.to_string())?;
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

fn instantiate(lines: &[String], scope: &mut Scope, prefix: &str, map: &HashMap<String, String>, ctx: &mut Ctx, depth: usize) -> Result<()> {
    if depth > 30 {
        bail!("subcircuits are nested deeper than 30 levels: one contains itself");
    }
    for line in lines {
        let toks = tokens(line);
        if toks.is_empty() {
            continue;
        }
        let head = toks[0].as_str();
        if head.starts_with('.') {
            if depth == 0 {
                directive(line, &toks, scope, ctx)?;
            } else if head == ".model" {
                read_model(line, ctx)?;
            } else if head == ".func" {
                read_func(line, ctx)?;
            }
            continue;
        }
        let (pos, pairs) = split_pairs(&toks);
        let name = format!("{prefix}{head}");
        let pair = |k: &str| pairs.iter().find(|(a, _)| a == k).map(|(_, v)| v.clone());
        let need = |n: usize| -> Result<()> {
            if pos.len() < n { bail!("{line}: too few fields") } else { Ok(()) }
        };
        let kind = head.chars().next().unwrap();
        match kind {
            'r' | 'c' | 'l' => {
                need(3)?;
                let (a, b) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let key = kind.to_string();
                // a capacitor given by its geometry and a model of its dielectric (`C1 a b cmim l=7u w=7u`):
                // the area times `cj` and the perimeter times `cjsw`
                if let Some(cm) = pos.get(3).filter(|_| kind == 'c').and_then(|n| ctx.models.get(n)).filter(|m| m.kind == "c").cloned() {
                    let p = model_params(&cm, scope, CAPACITOR_KEYS, &[], &pos[3], &mut ctx.circuit.warnings)?;
                    let of = |k: &str, default: f64| p.get(k).copied().unwrap_or(default);
                    let mut num = |k: &str| -> Result<Option<f64>> {
                        match pair(k) {
                            Some(x) => Ok(Some(value(&x, scope).with_context(|| line.to_string())?)),
                            None => Ok(None),
                        }
                    };
                    let (w, l) = (num("w")?.unwrap_or(of("defw", 10e-6)) - of("narrow", 0.0), num("l")?.unwrap_or(of("defl", 0.0)) - of("short", 0.0));
                    let c = match p.get("cap") {
                        Some(c) => *c,
                        None => of("cj", 0.0) * w * l + 2.0 * of("cjsw", 0.0) * (w + l),
                    };
                    let c = c * num("scale")?.unwrap_or(1.0) * num("m")?.unwrap_or(1.0);
                    if !(c > 0.0) {
                        bail!("{line}: the model {} gives this capacitor {c} F (a length l = and a width w = are needed)", pos[3]);
                    }
                    let ic = num("ic")?;
                    ctx.circuit.add(&name, Kind::Capacitor { a, b, c, ic, tc1: of("tc1", 0.0), tc2: of("tc2", 0.0) });
                    continue;
                }
                let raw = pos.get(3).cloned().or_else(|| pair(&key)).or_else(|| pair("value")).ok_or_else(|| anyhow!("{line}: value missing"))?;
                // a resistance that is a formula of voltages or currents of the circuit (`r = '1k * (1 + v(a, b))'`):
                // the current v / r of a behavioural source
                let inner = raw.strip_prefix('\'').and_then(|t| t.strip_suffix('\'')).or_else(|| raw.strip_prefix('{').and_then(|t| t.strip_suffix('}'))).unwrap_or(&raw);
                let probes = |t: &str| {
                    let t = t.replace(' ', "");
                    ["v(", "i("].iter().any(|f| t.match_indices(f).any(|(at, _)| at == 0 || !t.as_bytes()[at - 1].is_ascii_alphanumeric() && t.as_bytes()[at - 1] != b'_'))
                };
                if kind == 'r' && probes(inner) {
                    let m = match pair("m") {
                        Some(x) => value(&x, scope).with_context(|| line.to_string())?,
                        None => 1.0,
                    };
                    let text = format!("({m:e})*v({},{})/({inner})", pos[1], pos[2]);
                    let prog = formula(&text, scope, prefix, map, ctx, line)?;
                    ctx.circuit.add(&name, Kind::Behav { p: a, n: b, mode: BMode::Current, prog });
                    continue;
                }
                let v = value(&raw, scope).with_context(|| line.to_string())?;
                let opt = |k: &str, scope: &mut Scope| -> Result<Option<f64>> {
                    match pair(k) {
                        Some(x) => Ok(Some(value(&x, scope)?)),
                        None => Ok(None),
                    }
                };
                let m = opt("m", scope)?.unwrap_or(1.0);
                match kind {
                    'r' => {
                        if v == 0.0 {
                            bail!("{line}: a resistor of 0 ohm (use a 0 V source to measure a current)");
                        }
                        ctx.circuit.add(&name, Kind::Resistor { a, b, r: v / m, tc1: opt("tc1", scope)?.unwrap_or(0.0), tc2: opt("tc2", scope)?.unwrap_or(0.0) });
                    }
                    'c' => {
                        ctx.circuit.add(&name, Kind::Capacitor { a, b, c: v * m, ic: opt("ic", scope)?, tc1: opt("tc1", scope)?.unwrap_or(0.0), tc2: opt("tc2", scope)?.unwrap_or(0.0) });
                    }
                    _ => {
                        ctx.circuit.add(&name, Kind::Inductor { a, b, l: v / m, ic: opt("ic", scope)? });
                    }
                }
            }
            'k' => {
                need(4)?;
                let k = value(&pos[3], scope)?;
                if !(k.abs() <= 1.0) {
                    bail!("{line}: the coupling coefficient must lie between -1 and 1");
                }
                let d = ctx.circuit.add(&name, Kind::Mutual { l1: usize::MAX, l2: usize::MAX, k });
                ctx.pending.push((d, pos[1].clone(), prefix.to_string()));
                ctx.pending.push((d, pos[2].clone(), prefix.to_string()));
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
                let src = read_source(&words, scope, line)?;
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
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let rest = rest_after(line, 3);
                let (key, text) = rest.split_once('=').ok_or_else(|| anyhow!("{line}: a B source takes V = ..., I = ... or Q = ..."))?;
                let mode = match key.trim() {
                    "v" => BMode::Voltage,
                    "i" => BMode::Current,
                    "q" => BMode::Charge,
                    other => bail!("{line}: a B source takes V = ..., I = ... or Q = ..., not {other:?} = ..."),
                };
                let prog = formula(text, scope, prefix, map, ctx, line)?;
                ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog });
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
                ctx.circuit.add(&name, Kind::Tline { p1: n[0], n1: n[1], p2: n[2], n2: n[3], z0, td });
            }
            'y' => {
                // YLIN name p1 n1 p2 n2 ... model      with  .model model LIN TSTONEFILE="file.s2p"
                // YLIN name p1 n1 p2 n2 ... file="file.s2p"
                if !head.starts_with("ylin") {
                    bail!("{line}: of the Y elements, YLIN (a linear N-port given by a Touchstone file) is supported");
                }
                let mut nodes = pos[1..].to_vec();
                let (mut file, mut tol, mut order) = (pair("file").or_else(|| pair("tstonefile")), 1e-3, 40.0);
                if file.is_none() {
                    let mname = nodes.pop().ok_or_else(|| anyhow!("{line}: YLIN takes the port nodes, then a model name or file = \"...\""))?;
                    let m = ctx.models.get(&mname).cloned().ok_or_else(|| anyhow!("{line}: model {mname:?} is not defined"))?;
                    if m.kind != "lin" {
                        bail!("{line}: model {mname:?} is not a LIN model");
                    }
                    for (k, v) in &m.params {
                        match k.as_str() {
                            "tstonefile" | "file" => file = Some(v.clone()),
                            "tol" => tol = value(v, scope)?,
                            "order" => order = value(v, scope)?,
                            other => ctx.circuit.warnings.push(format!("model {mname}: parameter {other} is not used")),
                        }
                    }
                }
                if let Some(v) = pair("tol") {
                    tol = value(&v, scope)?;
                }
                if let Some(v) = pair("order") {
                    order = value(&v, scope)?;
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
                // the rational model of the operating point and of the transient analysis
                let entries: Vec<Vec<num_complex::Complex64>> = (0..net.n * net.n).map(|e| net.s.iter().map(|m| m[e]).collect()).collect();
                let model = crate::rational::fit(&net.freqs, &entries, tol, order as usize).with_context(|| line.to_string())?;
                if model.max_error > tol {
                    ctx.circuit.warnings.push(format!("{name}: the rational model of {} (order {}) deviates from the file by up to {:.2e}; the operating point and transient analyses use the model, the small-signal analyses the file", path.display(), model.order(), model.max_error));
                }
                let excess = net.passivity_excess();
                if excess > 1e-3 {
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
                let keyword = |k: &str| -> Option<&str> { rest.strip_prefix(k).map(str::trim_start).and_then(|r| r.strip_prefix('=')) };
                if pos.get(3).map(String::as_str) == Some("poly") {
                    // POLY(n) c1+ c1- ... cn+ cn- p0 p1 ...
                    need(5)?;
                    let nd = value(&pos[4], scope)? as usize;
                    if nd == 0 || pos.len() < 5 + 2 * nd + 1 {
                        bail!("{line}: POLY(n) takes n pairs of controlling nodes, then the coefficients");
                    }
                    let vars: Vec<BVar> = (0..nd).map(|k| BVar::V(node(ctx, &pos[5 + 2 * k], prefix, map), node(ctx, &pos[6 + 2 * k], prefix, map))).collect();
                    let mut coeffs = vec![];
                    for c in &pos[5 + 2 * nd..] {
                        coeffs.push(value(c, scope).with_context(|| line.to_string())?);
                    }
                    ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::poly(vars, &coeffs) });
                } else if let Some(text) = keyword("value").or_else(|| keyword("vol")).or_else(|| keyword("cur")) {
                    let prog = formula(text, scope, prefix, map, ctx, line)?;
                    ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog });
                } else if let Some(r) = rest.strip_prefix("table") {
                    // TABLE {expression} = (x1, y1) (x2, y2) ...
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
                    let pts: Vec<(f64, f64)> = nums.chunks(2).map(|c| (c[0], c[1])).collect();
                    if pts.windows(2).any(|w| w[1].0 <= w[0].0) {
                        bail!("{line}: the abscissae of a TABLE must increase");
                    }
                    ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::table_of(input, pts) });
                } else {
                    need(6)?;
                    let (cp, cn) = (node(ctx, &pos[3], prefix, map), node(ctx, &pos[4], prefix, map));
                    let v = value(&pos[5], scope).with_context(|| line.to_string())?;
                    ctx.circuit.add(&name, if kind == 'e' { Kind::Vcvs { p, n, cp, cn, gain: v } } else { Kind::Vccs { p, n, cp, cn, gm: v } });
                }
            }
            'f' | 'h' => {
                need(5)?;
                let (p, n) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                if pos[3] == "poly" {
                    // POLY(n) v1 ... vn p0 p1 ...: the currents of n voltage sources
                    let nd = value(&pos[4], scope)? as usize;
                    if nd == 0 || pos.len() < 5 + nd + 1 {
                        bail!("{line}: POLY(n) takes n controlling voltage sources, then the coefficients");
                    }
                    let mut vars = vec![];
                    for k in 0..nd {
                        ctx.pending_cur.push((format!("{prefix}{}", pos[5 + k]), pos[5 + k].clone()));
                        vars.push(BVar::I(format!("{prefix}{}", pos[5 + k])));
                    }
                    let mut coeffs = vec![];
                    for c in &pos[5 + nd..] {
                        coeffs.push(value(c, scope).with_context(|| line.to_string())?);
                    }
                    let mode = if kind == 'f' { BMode::Current } else { BMode::Voltage };
                    ctx.circuit.add(&name, Kind::Behav { p, n, mode, prog: behav::poly(vars, &coeffs) });
                } else {
                    let v = value(&pos[4], scope)?;
                    let d = ctx.circuit.add(&name, if kind == 'f' { Kind::Cccs { p, n, ctrl: usize::MAX, gain: v } } else { Kind::Ccvs { p, n, ctrl: usize::MAX, r: v } });
                    ctx.pending.push((d, pos[3].clone(), prefix.to_string()));
                }
            }
            'd' => {
                need(4)?;
                let (a, k) = (node(ctx, &pos[1], prefix, map), node(ctx, &pos[2], prefix, map));
                let mut m = ctx.models.get(&pos[3]).cloned().ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[3]))?;
                if m.kind != "d" {
                    bail!("{line}: model {:?} is not a diode model", pos[3]);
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
                let mult = match pair("m") {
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
                let model_at = (4..pos.len().min(7)).find(|i| ctx.models.contains_key(&pos[*i])).ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[4]))?;
                let has_sub = model_at >= 5;
                let m = ctx.models[&pos[model_at]].clone();
                if m.kind != "npn" && m.kind != "pnp" {
                    bail!("{line}: model {:?} is not a bipolar transistor model", pos[model_at]);
                }
                // the built-in transistor is the Gummel-Poon model: a model card of another level would be read as one
                let level = match m.params.iter().find(|(k, _)| k == "level") {
                    Some((_, v)) => value(v, scope).unwrap_or(1.0),
                    None => 1.0,
                };
                if level != 1.0 {
                    // a compiled module stands for the card: the nodes in the order of the line, the substrate at ground when the line has none
                    if let Some((row, module)) = level_row(ctx, &m.kind, level, model_at - 1) {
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
                        let kind = compiled_device(ctx, scope, module, &pos[model_at], &m, DeviceLine { text: line, first: &row.params, used: &["level"], pairs: &pairs, nodes, lengths: &[], areas: &[], unit: 1.0, parallel: if own { 1.0 } else { area }, strict: false })?;
                        ctx.circuit.add(&name, kind);
                        continue;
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
                let p = model_params(&m, scope, BJT_KEYS, BJT_UNMODELLED, &pos[model_at], &mut ctx.circuit.warnings)?;
                let area = match pos.get(model_at + 1).cloned().or_else(|| pair("area")) {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                let mult = match pair("m") {
                    Some(x) => value(&x, scope)?,
                    None => 1.0,
                };
                ctx.circuit.add(&name, Kind::Bjt { c, b, e, s, model: BjtModel::from_params(&p, m.kind == "npn"), area: area * mult });
            }
            'm' => {
                need(6)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                // the card of that name, or of a model given in bins the card for this length and width
                let (card_name, m) = match ctx.models.get(&pos[5]).cloned() {
                    Some(m) => (pos[5].clone(), m),
                    None => {
                        let mut size = |k: &str| -> Result<f64> {
                            match pairs.iter().find(|(a, _)| a == k) {
                                Some((_, x)) => value(x, scope).with_context(|| line.to_string()),
                                None => Ok(1e-4),
                            }
                        };
                        let (l, mut w) = (size("l")?, size("w")?);
                        if ctx.wnflag && pairs.iter().any(|(k, _)| k == "nf") {
                            w /= size("nf")?;
                        }
                        binned_model(ctx, &pos[5], l, w, scope).with_context(|| line.to_string())?.ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[5]))?
                    }
                };
                if let Some(card)=&m.card {
                    anyhow::ensure!(pos.len()==6,"{line}: unexpected EKV instance fields");
                    let kind=cryo_instance(&m,card,&pairs,scope,[n[0],n[1],n[2],n[3]]).map_err(|e| anyhow!("{line}: {e:#}"))?;
                    ctx.circuit.add(&name,kind);
                    continue;
                }
                if m.kind != "nmos" && m.kind != "pmos" {
                    bail!("{line}: model {card_name:?} is not a MOSFET model");
                }
                // the level decides what the other parameters of the card mean: it is looked at before them
                let level = match m.params.iter().find(|(k, _)| k == "level") {
                    Some((_, v)) => value(v, scope).with_context(|| format!("{line}: the level of model {card_name}"))?,
                    None => 1.0,
                };
                if level != 1.0 {
                    // a compiled module stands for the card: the lengths of the line are in the unit of `.options scale`
                    if let Some((row, module)) = level_row(ctx, &m.kind, level, 4) {
                        let kind = compiled_device(ctx, scope, module, &card_name, &m, DeviceLine { text: line, first: &row.params, used: &["level", "lmin", "lmax", "wmin", "wmax"], pairs: &pairs, nodes: n, lengths: &["l", "w", "pd", "ps", "sa", "sb", "sd", "sc"], areas: &["ad", "as"], unit: 1.0, parallel: 1.0, strict: false })?;
                        ctx.circuit.add(&name, kind);
                        continue;
                    }
                    let card = if card_name == pos[5] { format!("model {card_name}") } else { format!("model {card_name}, the bin of {} for this length and width,", pos[5]) };
                    bail!("{line}: MOSFET level {level} is not implemented (level 1 is): {card} cannot be used.{}", level_hint(ctx, &m.kind, level, 4));
                }
                let p = model_params(&m, scope, MOS_KEYS, &[], &card_name, &mut ctx.circuit.warnings)?;
                anyhow::ensure!(matches!(p.get("capmod").copied().unwrap_or(0.),0. | 1.),"{line}: level 1 capmod must be 0 (Meyer) or 1 (terminal charges)");
                anyhow::ensure!(matches!(p.get("nlev").copied().unwrap_or(3.),0.|1.|2.|3.),"{line}: MOS nlev must be 0, 1, 2 or 3");
                let mut geom = |k: &str, d: f64| -> Result<f64> {
                    match pair(k) {
                        Some(x) => value(&x, scope),
                        None => Ok(d),
                    }
                };
                let (w, l) = (geom("w", 1e-4)?, geom("l", 1e-4)?);
                let kind = Kind::Mosfet { d: n[0], g: n[1], s: n[2], b: n[3], model: MosModel::from_params(&p, m.kind == "nmos"), w, l, ad: geom("ad", 0.0)?, as_: geom("as", 0.0)?, pd: geom("pd", 0.0)?, ps: geom("ps", 0.0)?, m: geom("m", 1.0)? };
                ctx.circuit.add(&name, kind);
            }
            's' => {
                need(6)?;
                let n: Vec<Node> = (1..5).map(|i| node(ctx, &pos[i], prefix, map)).collect();
                let m = ctx.models.get(&pos[5]).cloned().ok_or_else(|| anyhow!("{line}: model {:?} is not defined", pos[5]))?;
                if m.kind != "sw" && m.kind != "vswitch" {
                    bail!("{line}: model {:?} is not a switch model", pos[5]);
                }
                let p = model_params(&m, scope, SWITCH_KEYS, &[], &pos[5], &mut ctx.circuit.warnings)?;
                ctx.circuit.add(&name, Kind::Switch { p: n[0], n: n[1], cp: n[2], cn: n[3], initially_on: pos.get(6).is_some_and(|s| s=="on"), model: SwitchModel::from_params(&p) });
            }
            'x' => {
                need(2)?;
                let pos: Vec<String> = pos.into_iter().filter(|p| p != "params:").collect();
                let sub_name = pos.last().unwrap().clone();
                let sub = ctx.subckts.get(&sub_name).cloned().ok_or_else(|| anyhow!("{line}: subcircuit {sub_name:?} is not defined"))?;
                let actual = &pos[1..pos.len() - 1];
                if actual.len() != sub.ports.len() {
                    bail!("{line}: subcircuit {sub_name} has {} terminals, {} given", sub.ports.len(), actual.len());
                }
                let mut inner_map = HashMap::new();
                for (formal, act) in sub.ports.iter().zip(actual) {
                    inner_map.insert(formal.clone(), node_name(ctx, act, prefix, map));
                }
                // parameters: instance values (evaluated here) over the defaults (evaluated inside)
                let mut inner = Scope { params: scope.params.clone(), rng: scope.rng.take() };
                let mut given = HashMap::new();
                for (k, v) in &pairs {
                    let mut outer = Scope { params: scope.params.clone(), rng: inner.rng.take() };
                    given.insert(k.clone(), value(v, &mut outer).with_context(|| line.to_string())?);
                    inner.rng = outer.rng.take();
                }
                for (k, v) in &sub.params {
                    let x = match given.get(k) {
                        Some(x) => *x,
                        None => value(v, &mut inner).with_context(|| format!("subcircuit {sub_name}, parameter {k}"))?,
                    };
                    inner.params.insert(k.clone(), x);
                }
                for (k, x) in &given {
                    inner.params.insert(k.clone(), *x);
                }
                // nested definitions and local parameters
                let mut body = vec![];
                let mut i = 0;
                while i < sub.lines.len() {
                    if sub.lines[i].starts_with(".subckt") {
                        let (n, s, next) = read_subckt(&sub.lines, i)?;
                        ctx.subckts.insert(n, s);
                        i = next;
                    } else {
                        body.push(sub.lines[i].clone());
                        i += 1;
                    }
                }
                // (a value given on the instance line also stands over a `.param` of that name inside the
                // subcircuit: kits declare the parameters of a device there instead of on the `.subckt` line)
                let body = active_lines(&body, &mut inner, &given)?;
                // the models of the block may be used above their definition
                for l in &body {
                    if l.starts_with(".model") {
                        read_model(l, ctx)?;
                    }
                }
                instantiate(&body, &mut inner, &format!("{name}."), &inner_map, ctx, depth + 1)?;
                scope.rng = inner.rng.take();
            }
            'n' => {
                need(3)?;
                let model_name = pos.last().unwrap().clone();
                let m = ctx.models.get(&model_name).cloned().ok_or_else(|| anyhow!("{line}: model {model_name:?} is not defined"))?;
                let module = ctx.osdi.get(&m.kind).cloned().ok_or_else(|| {
                    let known: Vec<&str> = ctx.osdi.keys().map(|k| k.as_str()).collect();
                    anyhow!("{line}: model {model_name:?} has the type {:?}, which is not a module of a loaded OSDI library ({}); load the library with .osdi FILE", m.kind, if known.is_empty() { "none is loaded".to_string() } else { format!("loaded: {}", known.join(", ")) })
                })?;
                let terminals = &pos[1..pos.len() - 1];
                if terminals.len() > module.terminals() {
                    bail!("{line}: {} has {} terminals, {} nodes are given", module.name(), module.terminals(), terminals.len());
                }
                let nodes: Vec<Node> = terminals.iter().map(|t| node(ctx, t, prefix, map)).collect();
                let kind = compiled_device(ctx, scope, module, &model_name, &m, DeviceLine { text: line, first: &[], used: &[], pairs: &pairs, nodes, lengths: &[], areas: &[], unit: 1.0, parallel: 1.0, strict: true })?;
                ctx.circuit.add(&name, kind);
            }
            other => bail!("{line}: element type {other:?} is not supported (supported: R C L K V I E G F H B T YLIN D Q M S X, and N for a model of an OSDI library)"),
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
            let mut guard=0;
            for (key,v) in pairs {
                anyhow::ensure!(key=="guard","unknown HB option {key}");
                guard=count(value(&v,scope)?)?;
            }
            anyhow::ensure!(matches!(tones.len(),2|4), ".hb frequency harmonics [frequency2 harmonics2] [guard=N]");
            let mut frequencies=vec![]; let mut harmonics=vec![];
            for tone in tones.chunks_exact(2) {
                frequencies.push(value(&tone[0],scope)?);
                harmonics.push(count(value(&tone[1],scope)?)?);
            }
            ctx.circuit.analyses.push(Analysis::Hb(crate::harmonic::HbOptions {frequencies,harmonics,guard}));
        }
        ".pss" => {
            let (pos,pairs) = split_pairs(toks);
            let mut opts = crate::periodic::PssOptions::default();
            for token in &pos[1..] {
                match token.as_str() {
                    "osc" => opts.oscillator = true,
                    "auto" => {}
                    _ if opts.period.is_none() => opts.period = Some(value(token,scope)?),
                    _ => bail!("{line}: expected .pss [period|auto] [osc] [steps=N] [tstab=T] [phase=node]"),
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
        ".temp" => ctx.circuit.options.temp = num(1, scope)?,
        ".options" | ".option" => {
            let (pos, pairs) = split_pairs(toks);
            for (k, v) in pairs {
                let x = value(&v, scope).unwrap_or(f64::NAN);
                let o = &mut ctx.circuit.options;
                match k.as_str() {
                    "temp" => o.temp = x,
                    "tnom" => o.tnom = x,
                    "gmin" => o.gmin = x,
                    "reltol" => o.reltol = x,
                    "abstol" => o.abstol = x,
                    "vntol" => o.vntol = x,
                    "chgtol" => o.chgtol = x,
                    "trtol" => o.trtol = x,
                    "itl1" => o.itl1 = x as usize,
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
                    _ => ctx.circuit.warnings.push(format!("option {k} is not used")),
                }
            }
            for p in pos.iter().skip(1) {
                ctx.circuit.warnings.push(format!("option {p} is not used"));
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
        }
        ".measure" | ".meas" | ".four" | ".step" | ".width" | ".csparam" => ctx.circuit.warnings.push(format!("{head} is not supported and was skipped: {line}")),
        _ => ctx.circuit.warnings.push(format!("unknown directive skipped: {line}")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
