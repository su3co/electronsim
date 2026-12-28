//! The `electronsim` command-line interface, as a library: the program
//! `electronsim` (`src/main.rs`) and the console script of the Python
//! package call [`run_command`].
//!
//! ```text
//! electronsim NETLIST.cir [--out DIR] [--json FILE] [--param NAME=VALUE ...] [--seed N] [--osdi LIBRARY.osdi ...] [--device DEVICE]
//! electronsim mc NETLIST.cir --runs N [--seed N] [--param NAME=VALUE ...] [--signal NAME ...] [--osdi LIBRARY.osdi ...] [--out DIR] [--device DEVICE]
//! electronsim models LIBRARY.osdi [--json]
//! electronsim info
//! electronsim --help | --version
//! ```
//!
//! The first form runs the analyses of the netlist (`.op` when it has
//! none), prints the operating point and writes one CSV file per analysis
//! into `--out`; `--json` writes every table (signal names, sweep, values,
//! scalars) and the warnings as one JSON document, for programs. `mc` runs the first analysis of the netlist for `N` samples
//! of its statistical parameters and writes the batch as CSV. `DEVICE` is
//! `cpu`, `cuda:N`, `vulkan:N` or `metal:N` ([`devices`]; `electronsim info`
//! lists those of the machine).

pub mod devices;

use anyhow::{Context, Result, anyhow, bail};
use devices::batch_device;
use electronsim_core::parse::{ParseOptions, parse_file};
use electronsim_core::run::{Request, Table};
use std::io::Write;
use std::path::{Path, PathBuf};

const USAGE: &str = "usage:
  electronsim NETLIST.cir [--out DIR] [--json FILE] [--param NAME=VALUE ...] [--seed N] [--osdi LIBRARY.osdi ...] [--device DEVICE]
  electronsim mc NETLIST.cir --runs N [--seed N] [--param NAME=VALUE ...] [--signal NAME ...] [--osdi LIBRARY.osdi ...] [--out DIR] [--device DEVICE]
  electronsim models LIBRARY.osdi [--json]
  electronsim info
  electronsim --help | --version
DEVICE: cpu, cuda:N, vulkan:N or metal:N (electronsim info lists those of this machine)";

/// What a command takes after its name (a netlist is its own command): how
/// many words, its options with a value, and its options without one.
fn takes(command: &str) -> (usize, &'static [&'static str], &'static [&'static str]) {
    match command {
        "info" => (0, &[], &[]),
        "models" => (1, &[], &["--json"]),
        "mc" => (1, &["--runs", "--seed", "--param", "--signal", "--osdi", "--out", "--device"], &[]),
        _ => (1, &["--out", "--json", "--param", "--seed", "--osdi", "--device"], &[]),
    }
}

/// What is wrong with the arguments of a command, if anything: an option it
/// does not have, an option without its value, a word too many. (Passed
/// over, a misspelt `--param` ran the netlist with the value it has, and
/// `-o` for `--out` wrote no file.)
fn wrong_use(command: &str, args: &[String]) -> Option<String> {
    let (words, valued, flags) = takes(command);
    let what = if matches!(command, "info" | "models" | "mc") { format!("electronsim {command}") } else { "electronsim".to_string() };
    let (mut seen, mut i) = (0, 0);
    while i < args.len() {
        let a = args[i].as_str();
        if valued.contains(&a) {
            if i + 1 == args.len() {
                return Some(format!("{a} needs a value"));
            }
            i += 2;
        } else if flags.contains(&a) {
            i += 1;
        } else if a.len() > 1 && a.starts_with('-') {
            return Some(format!("{what} has no option {a}"));
        } else {
            seen += 1;
            if seen > words {
                return Some(format!("{what} does not take {a:?}"));
            }
            i += 1;
        }
    }
    None
}

fn opt<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}
fn opts_all<'a>(args: &'a [String], name: &str) -> Vec<&'a str> {
    args.iter().enumerate().filter(|(_, a)| *a == name).filter_map(|(i, _)| args.get(i + 1)).map(|s| s.as_str()).collect()
}

fn parse_options(path: &Path, args: &[String]) -> Result<ParseOptions> {
    let mut o = ParseOptions { base_dir: path.parent().map(|p| p.to_path_buf()), ..Default::default() };
    for p in opts_all(args, "--param") {
        let (k, v) = p.split_once('=').ok_or_else(|| anyhow!("--param takes NAME=VALUE"))?;
        o.overrides.insert(k.to_ascii_lowercase(), electronsim_core::expr::parse_number(v).ok_or_else(|| anyhow!("--param {k}: {v:?} is not a number"))?);
    }
    if let Some(s) = opt(args, "--seed") {
        o.seed = Some(s.parse().context("--seed takes an integer")?);
    }
    o.osdi = opts_all(args, "--osdi").into_iter().map(PathBuf::from).collect();
    Ok(o)
}

fn write_csv(path: &Path, t: &Table) -> Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?);
    let mut head = vec![if t.sweep_name.is_empty() { "point".to_string() } else { t.sweep_name.clone() }];
    for n in &t.names {
        if t.imag.is_some() {
            head.push(format!("re({n})"));
            head.push(format!("im({n})"));
        } else {
            head.push(n.clone());
        }
    }
    writeln!(f, "{}", head.join(","))?;
    for p in 0..t.sweep.len() {
        let mut row = vec![format!("{:e}", t.sweep[p])];
        for s in 0..t.names.len() {
            row.push(format!("{:e}", t.data[s][p]));
            if let Some(im) = &t.imag {
                row.push(format!("{:e}", im[s][p]));
            }
        }
        writeln!(f, "{}", row.join(","))?;
    }
    Ok(())
}

fn print_op(t: &Table) {
    println!("operating point ({} iterations, {}):", t.meta["iterations"], t.meta["method"].as_str().unwrap_or(""));
    for (n, v) in t.names.iter().zip(&t.data) {
        println!("  {n:<24} {:>14.6e}", v[0]);
    }
    if let Some(devs) = t.meta["devices"].as_object() {
        for (name, vals) in devs {
            let items: Vec<String> = vals.as_object().map(|o| o.iter().map(|(k, v)| format!("{k}={:.4e}", v.as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
            println!("  {name}: {}", items.join(" "));
        }
    }
}

/// The name of the files of a table: its analysis, with a number when there are several of its kind.
fn stem(tables: &[Table], i: usize) -> String {
    let kind = &tables[i].kind;
    if tables.iter().filter(|x| x.kind == *kind).count() > 1 { format!("{kind}{i}") } else { kind.clone() }
}

/// One line per table of a netlist with steps: its file, the values it belongs to and its measurements.
fn steps_csv(tables: &[Table]) -> Option<String> {
    let names: Vec<String> = electronsim_core::step::of(tables.first()?).into_iter().map(|(n, _)| n).collect();
    if names.is_empty() {
        return None;
    }
    let measures = |t: &Table| -> Vec<(String, Option<f64>)> { t.meta["measures"].as_array().into_iter().flatten().filter_map(|m| Some((m["name"].as_str()?.to_string(), m["value"].as_f64()))).collect() };
    let mut measured: Vec<String> = vec![];
    for (name, _) in tables.iter().flat_map(measures) {
        if !measured.contains(&name) {
            measured.push(name);
        }
    }
    let mut text = [vec!["file".to_string()], names, measured.clone()].concat().join(",") + "\n";
    for (i, t) in tables.iter().enumerate() {
        let mut row = vec![format!("{}.csv", stem(tables, i))];
        row.extend(electronsim_core::step::of(t).iter().map(|(_, v)| format!("{v:e}")));
        let own = measures(t);
        row.extend(measured.iter().map(|n| own.iter().find(|(m, _)| m == n).map_or(String::new(), |(_, v)| v.map_or("nan".into(), |v| format!("{v:e}")))));
        text.push_str(&(row.join(",") + "\n"));
    }
    Some(text)
}

fn run(args: &[String]) -> Result<()> {
    let path = PathBuf::from(&args[0]);
    let text = electronsim_core::parse::read_text(&path).with_context(|| format!("reading {}", path.display()))?;
    let o = parse_options(&path, args)?;
    let t0 = std::time::Instant::now();
    let device = batch_device(opt(args, "--device"))?;
    let (tables, warnings) = electronsim_core::run::simulate_on(&text, &[], &o, device)?;
    for w in &warnings {
        eprintln!("warning: {w}");
    }
    let out = opt(args, "--out").map(PathBuf::from);
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir)?;
    }
    let mut step = vec![];
    for (i, t) in tables.iter().enumerate() {
        // the analyses of a `.step` line come one step after the other
        let of = electronsim_core::step::of(t);
        if of != step {
            let (names, values): (Vec<_>, Vec<_>) = of.iter().cloned().unzip();
            println!("step {}:", electronsim_core::step::text(&names, &values));
            step = of;
        }
        match t.kind.as_str() {
            "op" => print_op(t),
            "tf" => println!("transfer function: gain {:.6e}, input resistance {:.6e}, output resistance {:.6e}", t.data[0][0], t.data[1][0], t.data[2][0]),
            "noise" => println!("noise: {} points, integrated output {:.4e} V^2, input-referred {:.4e}", t.sweep.len(), t.meta["total_output"].as_f64().unwrap_or(0.0), t.meta["total_input"].as_f64().unwrap_or(0.0)),
            "pz" => {
                println!("poles and zeros (gain at zero frequency: {}):", t.meta["gain"].as_f64().map(|g| format!("{g:.6e}")).unwrap_or_else(|| "infinite".into()));
                if let (Some(k), true) = (t.meta["leading"].as_f64(), t.meta["gain"].as_f64() == Some(0.0)) {
                    println!("  the response at low frequency is {k:.6e} times s to the number of zeros at the origin");
                }
                for (i, n) in t.names.iter().enumerate() {
                    let (re, im) = (t.data[i][0], t.imag.as_ref().map(|m| m[i][0]).unwrap_or(0.0));
                    println!("  {n:<8} {re:>14.6e} {im:>+14.6e}j rad/s   ({:.6e} Hz)", (re * re + im * im).sqrt() / (2.0 * std::f64::consts::PI));
                }
            }
            "sens" if t.imag.is_none() => {
                println!("sensitivities of the output, {:.6e}: per unit of the parameter, and for a change of it by 1 %:", t.meta["output"][0].as_f64().unwrap_or(f64::NAN));
                for (n, d) in t.names.iter().zip(&t.data) {
                    println!("  {n:<24} {:>14.6e} {:>14.6e}", d[0], 0.01 * d[0] * t.meta["values"][n].as_f64().unwrap_or(f64::NAN));
                }
            }
            k => println!("{k}: {} points of {} signals", t.sweep.len(), t.names.len()),
        }
        print!("{}", electronsim_core::measure::report(t));
        if let Some(dir) = &out {
            let stem = stem(&tables, i);
            let p = dir.join(format!("{stem}.csv"));
            write_csv(&p, t)?;
            println!("  wrote {}", p.display());
            // what .measure and .four gave, beside the signals they were taken from
            let (measures, four) = electronsim_core::measure::csv(t);
            for (what, text) in [("measure", measures), ("four", four)] {
                let Some(text) = text else { continue };
                let p = dir.join(format!("{stem}.{what}.csv"));
                std::fs::write(&p, text).with_context(|| format!("writing {}", p.display()))?;
                println!("  wrote {}", p.display());
            }
            // the S-parameters as a Touchstone file too, when the ports share a reference resistance
            if let (true, Some(text)) = (t.kind == "sp", t.meta["touchstone"].as_str()) {
                let mut name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("sp").to_string();
                if stem != "sp" {
                    name = format!("{name}.{stem}");
                }
                let ts = dir.join(format!("{name}.s{}p", t.meta["ports"].as_u64().unwrap_or(1)));
                std::fs::write(&ts, text).with_context(|| format!("writing {}", ts.display()))?;
                println!("  wrote {}", ts.display());
            }
        }
    }
    if let (Some(dir), Some(text)) = (&out, steps_csv(&tables)) {
        let p = dir.join("steps.csv");
        std::fs::write(&p, text).with_context(|| format!("writing {}", p.display()))?;
        println!("wrote {}", p.display());
    }
    if let Some(file) = opt(args, "--json") {
        // the signals the netlist asks for (.print, .plot, .save, .probe): every signal is in the tables, these are the ones to show
        let outputs = electronsim_core::parse::parse_with(&text, &o).map(|c| c.outputs).unwrap_or_default();
        let doc = serde_json::json!({"format": "electronsim/1", "version": electronsim_core::VERSION, "netlist": path.display().to_string(), "seconds": t0.elapsed().as_secs_f64(), "warnings": warnings, "outputs": outputs, "tables": tables});
        std::fs::write(file, serde_json::to_string(&doc)?).with_context(|| format!("writing {file}"))?;
        println!("wrote {file}");
    }
    eprintln!("{:.3} s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn mc(args: &[String]) -> Result<()> {
    let path = PathBuf::from(args.first().ok_or_else(|| anyhow!("usage: electronsim mc NETLIST --runs N"))?);
    let text = electronsim_core::parse::read_text(&path).with_context(|| format!("reading {}", path.display()))?;
    let o = parse_options(&path, args)?;
    let runs: usize = opt(args, "--runs").ok_or_else(|| anyhow!("--runs N is needed"))?.parse()?;
    let seed = o.seed.unwrap_or(1);
    let ckt = parse_file(&path, &o)?;
    if !ckt.steps.is_empty() {
        eprintln!("warning: the steps of the netlist (.step, .temp with several temperatures) are not run: the batch has the values outside them");
    }
    let request = match ckt.analyses.first() {
        None | Some(electronsim_core::circuit::Analysis::Op) => Request::Op,
        Some(electronsim_core::circuit::Analysis::TranNoise(o)) => Request::TranNoise {options:o.clone()},
        Some(electronsim_core::circuit::Analysis::Tran { tstep, tstop, tstart, tmax, uic }) => Request::Tran { tstep: *tstep, tstop: *tstop, tstart: *tstart, tmax: *tmax, uic: *uic },
        Some(electronsim_core::circuit::Analysis::Dc { sweeps }) => Request::Dc { source: sweeps[0].source.clone(), start: sweeps[0].start, stop: sweeps[0].stop, step: sweeps[0].step, source2: None },
        Some(electronsim_core::circuit::Analysis::Ac { kind, points, fstart, fstop }) => Request::Ac { sweep: format!("{kind:?}").to_ascii_lowercase(), points: *points, fstart: *fstart, fstop: *fstop },
        _ => bail!("mc supports .op, .dc, .ac and .tran as the first analysis of the netlist"),
    };
    let signals: Vec<String> = opts_all(args, "--signal").into_iter().map(|s| s.to_string()).collect();
    let t0 = std::time::Instant::now();
    let device = batch_device(opt(args, "--device"))?;
    let b = electronsim_core::run::monte_carlo_on(&text, &request, runs, seed, &signals, &ParseOptions { seed: None, ..o }, device)?;
    let dt = t0.elapsed().as_secs_f64();
    for w in &b.warnings {
        eprintln!("warning: {w}");
    }
    println!("{runs} runs of {} in {dt:.3} s ({:.0} runs/s), {} failed", b.kind, runs as f64 / dt, b.failed.len());
    for (s, name) in b.names.iter().enumerate() {
        // statistics of the last point of each run
        let v: Vec<f64> = b.data[s].iter().filter_map(|r| r.last().copied()).filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            continue;
        }
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        println!("  {name:<24} mean {mean:>13.6e}  sigma {sd:>12.5e}  (last point)");
    }
    if let Some(dir) = opt(args, "--out") {
        std::fs::create_dir_all(dir)?;
        for (s, name) in b.names.iter().enumerate() {
            let p = Path::new(dir).join(format!("{}.csv", name.replace(['(', ')', '#', '.'], "_")));
            let mut f = std::io::BufWriter::new(std::fs::File::create(&p)?);
            writeln!(f, "{},{}", if b.sweep_name.is_empty() { "point" } else { &b.sweep_name }, (0..runs).map(|r| format!("run{r}")).collect::<Vec<_>>().join(","))?;
            for pt in 0..b.sweep.len() {
                writeln!(f, "{:e},{}", b.sweep[pt], (0..runs).map(|r| format!("{:e}", b.data[s][r][pt])).collect::<Vec<_>>().join(","))?;
            }
            println!("  wrote {}", p.display());
        }
    }
    Ok(())
}

/// What an OSDI library holds: its modules, their terminals and parameters.
fn models(args: &[String]) -> Result<()> {
    let path = args.first().ok_or_else(|| anyhow!("usage: electronsim models LIBRARY.osdi [--json]"))?;
    let lib = electronsim_core::osdi::load(Path::new(path))?;
    let d = electronsim_core::osdi::describe(&lib);
    if args.iter().any(|a| a == "--json") {
        println!("{}", serde_json::to_string_pretty(&d)?);
        return Ok(());
    }
    println!("{} (OSDI {})", lib.path.display(), d["osdi"].as_str().unwrap_or(""));
    for m in d["modules"].as_array().into_iter().flatten() {
        let list = |k: &str| m[k].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
        println!("\nmodule {}: terminals {}{}", m["name"].as_str().unwrap_or(""), list("terminals"), if list("internal_nodes").is_empty() { String::new() } else { format!("; internal nodes {}", list("internal_nodes")) });
        for of in ["instance", "model"] {
            let ps: Vec<&serde_json::Value> = m["parameters"].as_array().into_iter().flatten().filter(|p| p["of"] == of).collect();
            println!("  parameters of the {of} ({}):", ps.len());
            for p in ps {
                let units = p["units"].as_str().filter(|u| !u.is_empty()).map(|u| format!(" [{u}]")).unwrap_or_default();
                println!("    {:<14} {:<8} {}{units}", p["name"].as_str().unwrap_or(""), p["type"].as_str().unwrap_or(""), p["description"].as_str().unwrap_or(""));
            }
        }
        let ops = m["operating_point"].as_array().map(|a| a.iter().filter_map(|x| x["name"].as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
        if !ops.is_empty() {
            println!("  operating point: {ops}");
        }
    }
    Ok(())
}

/// The devices of this machine: the CPU, and the GPUs this build can use
/// (one that cannot be used is listed with a note that says why: it is
/// refused).
fn device_list() -> Vec<String> {
    let mut d = vec![format!("cpu ({} threads)", std::thread::available_parallelism().map_or(1, |n| n.get()))];
    d.extend(devices::gpu_list());
    d
}

/// The `electronsim` command with these arguments (without the program's
/// name). Returns the exit status: 0, 1 for an error (reported on standard
/// error), 2 for a wrong use. The program `electronsim` and the Python
/// package's console script of the same name both call this.
pub fn run_command(args: &[String]) -> i32 {
    let status = command_status(args);
    // (inside Python nothing flushes Rust's standard output when the process ends)
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    status
}

fn command_status(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("electronsim {}: SPICE circuit simulator\n\n{USAGE}", electronsim_core::VERSION);
        return 0;
    }
    let wrong = match args.first().map(|s| s.as_str()) {
        Some(c @ ("info" | "models" | "mc")) => wrong_use(c, &args[1..]),
        Some(p) if !p.starts_with('-') => wrong_use("", args),
        _ => None,
    };
    if let Some(what) = wrong {
        // (the reason last: a program that runs electronsim shows the last line of what it said)
        eprintln!("{USAGE}\n\nerror: {what}");
        return 2;
    }
    let r = match args.first().map(|s| s.as_str()) {
        Some("--version") | Some("-V") => {
            println!("electronsim {}", electronsim_core::VERSION);
            Ok(())
        }
        Some("info") => {
            println!("electronsim {}", electronsim_core::VERSION);
            println!("elements: R C L K V I E G F H B T O P Y D Q M S X; analyses: .op .dc .ac .tran .noise .tf .pz .sp");
            println!("sources and blocks: formulas (B, value=, POLY, TABLE, .func), ideal, lossy and coupled transmission lines, S-parameter blocks from Touchstone files");
            println!("device models: diode, bipolar (Gummel-Poon), MOSFET level 1, voltage-controlled switch; compact models from OSDI libraries (N elements)");
            println!("devices (--device, for frequency sweeps and Monte Carlo batches of them):");
            for d in device_list() {
                println!("  {d}");
            }
            Ok(())
        }
        Some("mc") => mc(&args[1..]),
        Some("models") => models(&args[1..]),
        Some(p) if !p.starts_with('-') => run(&args),
        _ => {
            eprintln!("electronsim {}: SPICE circuit simulator\n\n{USAGE}", electronsim_core::VERSION);
            return 2;
        }
    };
    if let Err(e) = r {
        eprintln!("error: {e:#}");
        return 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn arguments_a_command_does_not_take_are_a_wrong_use() {
        // what the commands take
        for (command, line) in [
            ("", "amp.cir"),
            ("", "amp.cir --out results --json results.json --param rl=2k --param vdd=-1.2 --seed 7 --osdi lib.osdi --device vulkan:0"),
            ("mc", "amp.cir --runs 100 --seed 3 --signal v(out) --signal i(v1) --param rl=2k --out mc --device cpu"),
            ("models", "lib.osdi --json"),
            ("info", ""),
        ] {
            assert_eq!(wrong_use(command, &args(line)), None, "{command} {line}");
        }
        // and what they do not: each ends with status 2 before anything is read
        for (line, what) in [
            ("amp.cir -o results", "no option -o"),
            ("amp.cir --parm rl=2k", "no option --parm"),
            ("amp.cir --param", "--param needs a value"),
            ("amp.cir other.cir", "does not take \"other.cir\""),
            ("amp.cir --runs 10", "no option --runs"),
            ("mc amp.cir --runs 10 --json out.json", "electronsim mc has no option --json"),
            ("models lib.osdi --out x", "no option --out"),
            ("info --device cpu", "no option --device"),
        ] {
            assert_eq!(command_status(&args(line)), 2, "{line}");
            let a = args(line);
            let found = match a[0].as_str() {
                c @ ("info" | "models" | "mc") => wrong_use(c, &a[1..]),
                _ => wrong_use("", &a),
            };
            assert!(found.as_deref().is_some_and(|f| f.contains(what)), "{line}: {found:?}");
        }
        // help is no error, wherever it stands; an option in the place of the netlist is one
        assert_eq!(command_status(&args("--help")), 0);
        assert_eq!(command_status(&args("mc --help")), 0);
        assert_eq!(command_status(&args("--out results amp.cir")), 2);
        assert_eq!(command_status(&[]), 2);
    }
}
