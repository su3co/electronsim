//! Running netlists: the analyses of a netlist (or a requested one) as
//! tables of named signals, and Monte Carlo batches of a netlist with
//! statistical parameters.

use crate::analysis::{Outcome, TranResult};
use crate::circuit::{Analysis, DcSweep, SweepKind};
use crate::engine::Engine;
use crate::parse::{ParseOptions, parse_with};
use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The result of one analysis: signals over a sweep variable.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Table {
    /// `op`, `dc`, `ac`, `tran`, `noise` or `tf`.
    pub kind: String,
    /// Name of the sweep variable (`time`, `frequency`, a source).
    pub sweep_name: String,
    pub sweep: Vec<f64>,
    /// Signal names: `v(node)`, `i(device)`.
    pub names: Vec<String>,
    /// One row per signal (real part).
    pub data: Vec<Vec<f64>>,
    /// Imaginary parts (AC analysis).
    pub imag: Option<Vec<Vec<f64>>>,
    /// Scalars and small tables: iterations, device operating points, noise totals.
    pub meta: Value,
}

impl Table {
    pub fn signal(&self, name: &str) -> Option<&[f64]> {
        let n = name.to_ascii_lowercase();
        self.names.iter().position(|x| *x == n).map(|i| self.data[i].as_slice())
    }
}

/// An analysis requested from outside the netlist.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Request {
    Op,
    Dc { source: String, start: f64, stop: f64, step: f64, #[serde(default)] source2: Option<(String, f64, f64, f64)> },
    Ac { sweep: String, points: usize, fstart: f64, fstop: f64 },
    Tran { tstep: f64, tstop: f64, #[serde(default)] tstart: f64, #[serde(default)] tmax: Option<f64>, #[serde(default)] uic: bool },
    Noise { output: String, #[serde(default)] reference: Option<String>, input: String, sweep: String, points: usize, fstart: f64, fstop: f64 },
    Tf { output: String, #[serde(default)] reference: Option<String>, input: String },
}

fn kind_of(s: &str) -> Result<SweepKind> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "dec" => SweepKind::Dec,
        "oct" => SweepKind::Oct,
        "lin" => SweepKind::Lin,
        other => bail!("sweep {other:?}: use dec, oct or lin"),
    })
}

fn node_of(e: &Engine, name: &str) -> Result<usize> {
    let n = name.trim().trim_start_matches("v(").trim_end_matches(')');
    e.ckt.find_node(n).ok_or_else(|| anyhow!("node {n:?} does not exist"))
}

impl Request {
    fn to_analysis(&self, e: &Engine) -> Result<Analysis> {
        Ok(match self {
            Request::Op => Analysis::Op,
            Request::Dc { source, start, stop, step, source2 } => {
                let mut sweeps = vec![DcSweep { source: source.to_ascii_lowercase(), start: *start, stop: *stop, step: *step }];
                if let Some((s, a, b, c)) = source2 {
                    sweeps.push(DcSweep { source: s.to_ascii_lowercase(), start: *a, stop: *b, step: *c });
                }
                Analysis::Dc { sweeps }
            }
            Request::Ac { sweep, points, fstart, fstop } => Analysis::Ac { kind: kind_of(sweep)?, points: *points, fstart: *fstart, fstop: *fstop },
            Request::Tran { tstep, tstop, tstart, tmax, uic } => Analysis::Tran { tstep: *tstep, tstop: *tstop, tstart: *tstart, tmax: *tmax, uic: *uic },
            Request::Noise { output, reference, input, sweep, points, fstart, fstop } => Analysis::Noise { out: node_of(e, output)?, reference: match reference {
                Some(r) => node_of(e, r)?,
                None => 0,
            }, input: input.to_ascii_lowercase(), kind: kind_of(sweep)?, points: *points, fstart: *fstart, fstop: *fstop },
            Request::Tf { output, reference, input } => Analysis::Tf { out: node_of(e, output)?, reference: match reference {
                Some(r) => node_of(e, r)?,
                None => 0,
            }, input: input.to_ascii_lowercase() },
        })
    }
}

/// Resample a transient result onto the uniform grid `0, tstep, ...`
/// by linear interpolation.
pub fn resample(r: &TranResult, tstep: f64, tstop: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = (tstop / tstep + 1e-9).floor() as usize;
    let grid: Vec<f64> = (0..=n).map(|i| i as f64 * tstep).collect();
    let nsig = r.x.first().map_or(0, |x| x.len());
    let mut out = vec![vec![0.0; grid.len()]; nsig];
    let mut k = 0;
    for (gi, t) in grid.iter().enumerate() {
        while k + 1 < r.time.len() && r.time[k + 1] < *t {
            k += 1;
        }
        let (t0, t1) = (r.time[k], r.time[(k + 1).min(r.time.len() - 1)]);
        let f = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
        for s in 0..nsig {
            let (a, b) = (r.x[k][s], r.x[(k + 1).min(r.x.len() - 1)][s]);
            out[s][gi] = a + f * (b - a);
        }
    }
    (grid, out)
}

fn columns(x: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    (0..n).map(|s| x.iter().map(|row| row[s]).collect()).collect()
}

/// Turn the outcome of an analysis into a table.
pub fn table(e: &Engine, o: &Outcome) -> Table {
    let names = e.names.clone();
    let n = e.n;
    match o {
        Outcome::Op(op) => {
            let devices: Value = e.op_info(&op.x).into_iter().map(|(name, vals)| (name, vals.into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>().into())).collect::<serde_json::Map<String, Value>>().into();
            Table { kind: "op".into(), sweep_name: String::new(), sweep: vec![0.0], names, data: op.x.iter().map(|v| vec![*v]).collect(), imag: None, meta: json!({"iterations": op.iterations, "method": op.method, "devices": devices}) }
        }
        Outcome::Dc(r) => Table { kind: "dc".into(), sweep_name: r.sweep.clone(), sweep: r.values.clone(), names, data: columns(&r.x, n), imag: None, meta: json!({"outer": r.outer.as_ref().map(|(name, vals)| json!({"name": name, "values": vals}))}) },
        Outcome::Ac(r) => Table {
            kind: "ac".into(),
            sweep_name: "frequency".into(),
            sweep: r.freqs.clone(),
            names,
            data: (0..n).map(|s| r.x.iter().map(|row| row[s].re).collect()).collect(),
            imag: Some((0..n).map(|s| r.x.iter().map(|row| row[s].im).collect()).collect()),
            meta: json!({}),
        },
        Outcome::Tran(r) => Table { kind: "tran".into(), sweep_name: "time".into(), sweep: r.time.clone(), names, data: columns(&r.x, n), imag: None, meta: json!({"accepted": r.accepted, "rejected": r.rejected, "iterations": r.iterations}) },
        Outcome::Noise(r) => {
            let mut names = vec!["onoise".to_string(), "inoise".to_string(), "gain2".to_string()];
            let mut data = vec![r.output.clone(), r.input.clone(), r.gain2.clone()];
            for (d, k, v) in &r.contributions {
                names.push(format!("onoise({d}:{k})"));
                data.push(v.clone());
            }
            Table { kind: "noise".into(), sweep_name: "frequency".into(), sweep: r.freqs.clone(), names, data, imag: None, meta: json!({"total_output": r.total_output, "total_input": r.total_input}) }
        }
        Outcome::Tf(r) => Table { kind: "tf".into(), sweep_name: String::new(), sweep: vec![0.0], names: vec!["gain".into(), "input_resistance".into(), "output_resistance".into()], data: vec![vec![r.gain], vec![r.input_resistance], vec![r.output_resistance]], imag: None, meta: json!({}) },
    }
}

/// Parse a netlist and run its analyses, or the requested ones when given.
/// Returns the tables and the warnings of the parser.
pub fn simulate(netlist: &str, requests: &[Request], opts: &ParseOptions) -> Result<(Vec<Table>, Vec<String>)> {
    let ckt = parse_with(netlist, opts)?;
    let warnings = ckt.warnings.clone();
    let mut e = Engine::new(ckt)?;
    if !requests.is_empty() {
        e.ckt.analyses = requests.iter().map(|r| r.to_analysis(&e)).collect::<Result<_>>()?;
    }
    if e.ckt.analyses.is_empty() {
        e.ckt.analyses.push(Analysis::Op);
    }
    let outcomes = e.run_all()?;
    Ok((outcomes.iter().map(|o| table(&e, o)).collect(), warnings))
}

/// The signals of a Monte Carlo batch.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Batch {
    pub kind: String,
    pub sweep_name: String,
    /// Common sweep of all runs (transient results are resampled onto the
    /// uniform grid of `tstep`).
    pub sweep: Vec<f64>,
    pub names: Vec<String>,
    /// `data[signal][run][point]`
    pub data: Vec<Vec<Vec<f64>>>,
    /// Imaginary parts for AC batches.
    pub imag: Option<Vec<Vec<Vec<f64>>>>,
    /// Runs that failed (seed and message); their rows are NaN.
    pub failed: Vec<(u64, String)>,
}

/// Run one analysis for `runs` samples of the statistical parameters of a
/// netlist (seeds `seed, seed + 1, ...`), in parallel on the CPU. `signals`
/// selects what is kept (all signals when empty).
pub fn monte_carlo(netlist: &str, request: &Request, runs: usize, seed: u64, signals: &[String], opts: &ParseOptions) -> Result<Batch> {
    // the nominal run fixes the signal list and the sweep
    let (nominal, _) = simulate(netlist, std::slice::from_ref(request), opts)?;
    let nom = &nominal[0];
    let wanted: Vec<String> = if signals.is_empty() { nom.names.clone() } else { signals.iter().map(|s| s.to_ascii_lowercase()).collect() };
    for w in &wanted {
        if !nom.names.contains(w) {
            bail!("signal {w:?} does not exist; the signals are {:?}", nom.names);
        }
    }
    let grid = |t: &Table| -> (Vec<f64>, Vec<Vec<f64>>, Option<Vec<Vec<f64>>>) {
        let idx: Vec<usize> = wanted.iter().map(|w| t.names.iter().position(|n| n == w).unwrap()).collect();
        if let (Request::Tran { tstep, tstop, .. }, "tran") = (request, t.kind.as_str()) {
            let r = TranResult { time: t.sweep.clone(), x: (0..t.sweep.len()).map(|p| idx.iter().map(|s| t.data[*s][p]).collect()).collect(), accepted: 0, rejected: 0, iterations: 0 };
            let (g, d) = resample(&r, *tstep, *tstop);
            (g, d, None)
        } else {
            (t.sweep.clone(), idx.iter().map(|s| t.data[*s].clone()).collect(), t.imag.as_ref().map(|im| idx.iter().map(|s| im[*s].clone()).collect()))
        }
    };
    let (sweep, _, _) = grid(nom);
    let results: Vec<Result<(Vec<Vec<f64>>, Option<Vec<Vec<f64>>>), String>> = (0..runs as u64)
        .into_par_iter()
        .map(|i| {
            let o = ParseOptions { seed: Some(seed + i), ..opts.clone() };
            match simulate(netlist, std::slice::from_ref(request), &o) {
                Ok((t, _)) => {
                    let (s, d, im) = grid(&t[0]);
                    if s.len() != sweep.len() {
                        return Err("the sweep of this sample differs from the nominal one".to_string());
                    }
                    Ok((d, im))
                }
                Err(e) => Err(format!("{e:#}")),
            }
        })
        .collect();
    let np = sweep.len();
    let has_imag = nom.imag.is_some();
    let mut data = vec![Vec::with_capacity(runs); wanted.len()];
    let mut imag = vec![Vec::with_capacity(runs); wanted.len()];
    let mut failed = vec![];
    for (i, r) in results.into_iter().enumerate() {
        match r {
            Ok((d, im)) => {
                for s in 0..wanted.len() {
                    data[s].push(d[s].clone());
                    if let Some(im) = &im {
                        imag[s].push(im[s].clone());
                    }
                }
            }
            Err(msg) => {
                failed.push((seed + i as u64, msg));
                for s in 0..wanted.len() {
                    data[s].push(vec![f64::NAN; np]);
                    if has_imag {
                        imag[s].push(vec![f64::NAN; np]);
                    }
                }
            }
        }
    }
    Ok(Batch { kind: nom.kind.clone(), sweep_name: nom.sweep_name.clone(), sweep, names: wanted, data, imag: if has_imag { Some(imag) } else { None }, failed })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn netlist_analyses_become_tables() {
        let (t, w) = simulate("rc\nV1 in 0 dc 1 ac 1 pulse(0 1 0 1n)\nR1 in out 1k\nC1 out 0 1n\n.op\n.ac dec 2 1k 1meg\n.tran 0.1u 5u\n", &[], &ParseOptions::default()).unwrap();
        assert!(w.is_empty());
        assert_eq!(t.iter().map(|x| x.kind.as_str()).collect::<Vec<_>>(), vec!["op", "ac", "tran"]);
        assert!((t[0].signal("v(out)").unwrap()[0] - 1.0).abs() < 1e-12);
        let ac = &t[1];
        let k = ac.names.iter().position(|n| n == "v(out)").unwrap();
        let f3 = 1.0 / (2.0 * std::f64::consts::PI * 1e-6);
        for (i, f) in ac.sweep.iter().enumerate() {
            let mag = (ac.data[k][i].powi(2) + ac.imag.as_ref().unwrap()[k][i].powi(2)).sqrt();
            assert!((mag - 1.0 / (1.0 + (f / f3).powi(2)).sqrt()).abs() < 1e-9);
        }
        let tr = &t[2];
        assert!((tr.signal("v(out)").unwrap().last().unwrap() - (1.0 - (-5.0f64).exp())).abs() < 3e-3);
    }

    #[test]
    fn requested_analysis_and_monte_carlo() {
        let net = "divider\n.param r1={gauss(1k, 0.05, 1)} r2={gauss(1k, 0.05, 1)}\nV1 in 0 1\nR1 in out {r1}\nR2 out 0 {r2}\n";
        let (t, _) = simulate(net, &[Request::Op], &ParseOptions::default()).unwrap();
        assert!((t[0].signal("v(out)").unwrap()[0] - 0.5).abs() < 1e-12);
        let b = monte_carlo(net, &Request::Op, 4000, 1, &["v(out)".into()], &ParseOptions::default()).unwrap();
        assert!(b.failed.is_empty());
        let v: Vec<f64> = b.data[0].iter().map(|r| r[0]).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        // v = r2 / (r1 + r2): sigma = 0.5 * 0.05 / sqrt(2)
        assert!((mean - 0.5).abs() < 2e-3 && (sd - 0.5 * 0.05 / 2f64.sqrt()).abs() < 1.5e-3, "{mean} {sd}");
        // the same seed gives the same batch
        let b2 = monte_carlo(net, &Request::Op, 10, 1, &["v(out)".into()], &ParseOptions::default()).unwrap();
        assert_eq!(b2.data[0][3], b.data[0][3]);
        // transient batches share the uniform grid
        let net = "rc\n.param c={agauss(1n, 0.1n, 1)}\nV1 in 0 pulse(0 1 0 1n)\nR1 in out 1k\nC1 out 0 {c}\n";
        let b = monte_carlo(net, &Request::Tran { tstep: 0.1e-6, tstop: 3e-6, tstart: 0.0, tmax: None, uic: false }, 16, 5, &["v(out)".into()], &ParseOptions::default()).unwrap();
        assert_eq!(b.sweep.len(), 31);
        assert!(b.data[0].iter().all(|r| r.len() == 31 && r[30] > 0.85));
    }
}
