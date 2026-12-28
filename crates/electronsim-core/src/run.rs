//! Running netlists: the analyses of a netlist (or a requested one) as
//! tables of named signals, and Monte Carlo batches of a netlist with
//! statistical parameters.

use crate::analysis::{Outcome, SpResult, TranResult, sparams, sparams_with_noise};
use crate::circuit::{Analysis, DcSweep, SweepKind};
use crate::engine::Engine;
use crate::kept::on_own_threads;
use crate::parse::{ParseOptions, parse_with};
use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The result of one analysis: signals over a sweep variable.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Table {
    /// `op`, `dc`, `ac`, `tran`, `noise`, `tf`, `sens`, ...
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
    TranNoiseMoment { tstep:f64, tstop:f64, fmin:f64, fmax:f64, output:String, reference:Option<String>, #[serde(default)] seeds:Vec<u64>, source:Option<String>, #[serde(default)] common_draws:bool },
    TranNoise { #[serde(flatten)] options:crate::transient_noise::TransientNoise },
    Phasenoise { orbit:Option<crate::periodic::PssOptions>, offsets:Vec<f64>, #[serde(default)] method:crate::periodic::PhaseMethod },
    Pac { #[serde(flatten)] rf: RfSweep, input: String },
    Ptf { #[serde(flatten)] rf: RfSweep, output:String, reference:Option<String> },
    Pnoise { #[serde(flatten)] rf: RfSweep, #[serde(default)] method:crate::conversion::NoiseMethod, sample:Option<crate::conversion::Sample>, flicker_band:Option<[f64;2]>, input:String, output:String, reference:Option<String> },
    Hb { #[serde(flatten)] options:crate::harmonic::HbOptions },
    Pss { #[serde(flatten)] options: crate::periodic::PssOptions },
    Op,
    Dc { source: String, start: f64, stop: f64, step: f64, #[serde(default)] source2: Option<(String, f64, f64, f64)> },
    Ac { sweep: String, points: usize, fstart: f64, fstop: f64 },
    Tran { tstep: f64, tstop: f64, #[serde(default)] tstart: f64, #[serde(default)] tmax: Option<f64>, #[serde(default)] uic: bool },
    Noise { output: String, #[serde(default)] reference: Option<String>, input: String, sweep: String, points: usize, fstart: f64, fstop: f64 },
    Tf { output: String, #[serde(default)] reference: Option<String>, input: String },
    /// Sensitivities of `output` (a node, or `i(name)`) to the parameters
    /// of the elements: at the operating point, or with `sweep` over
    /// frequency.
    Sens { output: String, #[serde(default)] reference: Option<String>, #[serde(default)] sweep: Option<String>, #[serde(default)] points: usize, #[serde(default)] fstart: f64, #[serde(default)] fstop: f64 },
    /// Poles and zeros of the transfer function from `input` to `output`.
    Pz { output: String, #[serde(default)] reference: Option<String>, input: String },
    /// S-parameters seen from `ports` (pairs of node names, the second one
    /// often `0`), every port with the reference resistance `z0`; with
    /// `noise` also the noise parameters of a two-port.
    Sp { ports: Vec<(String, String)>, #[serde(default = "fifty")] z0: f64, sweep: String, points: usize, fstart: f64, fstop: f64, #[serde(default)] noise: bool },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RfSweep {
    pub orbit: Option<crate::periodic::PssOptions>,
    pub sweep:String, pub points:usize, pub fstart:f64, pub fstop:f64,
    #[serde(default)] pub sidebands:usize, #[serde(default)] pub output_band:isize,
}

impl RfSweep {
    fn analysis(&self,e:&Engine,probe:crate::conversion::Probe) -> Result<Analysis> {
        let opts = self.orbit.clone().or_else(|| e.ckt.analyses.iter().rev().find_map(|a| match a {
            Analysis::Pss(opts) => Some(opts.clone()), _ => None,
        })).unwrap_or_default();
        Ok(Analysis::Conversion(opts,crate::conversion::Conversion { probe, sidebands:self.sidebands,output_band:self.output_band,
            kind:kind_of(&self.sweep)?,points:self.points,fstart:self.fstart,fstop:self.fstop }))
    }
}

fn fifty() -> f64 {
    50.0
}

/// The table of an S-parameter analysis: signals `s11`, `s21`, ...
/// (`s(i,j)` beyond nine ports), with a noise analysis `nf`, `nfmin` (dB),
/// `rn` (ohm) and `sopt`, and the Touchstone text under `meta`.
pub fn sp_table(r: &SpResult) -> Table {
    let n = r.n;
    let name = |i: usize, j: usize| if n <= 9 { format!("s{}{}", i + 1, j + 1) } else { format!("s({},{})", i + 1, j + 1) };
    let (mut names, mut re, mut im) = (vec![], vec![], vec![]);
    for i in 0..n {
        for j in 0..n {
            names.push(name(i, j));
            re.push(r.s.iter().map(|m| m[i * n + j].re).collect());
            im.push(r.s.iter().map(|m| m[i * n + j].im).collect());
        }
    }
    if let Some(noise) = &r.noise {
        for (name, of) in [("nf", (|p| p.nf.into()) as fn(&crate::analysis::NoiseParameters) -> num_complex::Complex64), ("nfmin", |p| p.nfmin.into()), ("rn", |p| p.rn.into()), ("sopt", |p| p.sopt)] {
            names.push(name.into());
            re.push(noise.iter().map(|p| of(p).re).collect());
            im.push(noise.iter().map(|p| of(p).im).collect());
        }
    }
    // a Touchstone file has one reference resistance: written when the ports share theirs
    let same = r.z0s.iter().all(|z| *z == r.z0);
    // (its noise parameters are for a source at 290 K, those of the analysis for one at the temperature of the circuit)
    let noise = r.noise.iter().flatten().zip(&r.freqs).map(|(p, f)| {
        let k = r.kelvin / crate::touchstone::NoisePoint::T0;
        crate::touchstone::NoisePoint { f: *f, nfmin: 10.0 * (1.0 + (10f64.powf(p.nfmin / 10.0) - 1.0) * k).log10(), sopt: p.sopt, rn: p.rn * k }
    }).collect();
    let touchstone = same.then(|| crate::touchstone::Network { n, z0: r.z0, freqs: r.freqs.clone(), s: r.s.clone(), noise }.to_text("written by electronsim"));
    Table { kind: "sp".into(), sweep_name: "frequency".into(), sweep: r.freqs.clone(), names, data: re, imag: Some(im), meta: json!({"ports": n, "z0": r.z0, "z0s": r.z0s, "touchstone": touchstone, "noise_temperature": r.noise.as_ref().map(|_| r.kelvin)}) }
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

/// The voltage between two nodes as a sum of unknowns.
pub(crate) fn voltage(ckt: &crate::circuit::Circuit, out: usize, reference: usize) -> Vec<(String, f64)> {
    [(out, 1.0), (reference, -1.0)].into_iter().filter(|(n, _)| *n > 0).map(|(n, k)| (format!("v({})", ckt.nodes[n]), k)).collect()
}

impl Request {
    fn to_analysis(&self, e: &Engine) -> Result<Analysis> {
        Ok(match self {
            Request::Phasenoise { orbit,offsets,method } => {
                let opts=orbit.clone().or_else(|| e.ckt.analyses.iter().rev().find_map(|a| match a {
                    Analysis::Pss(o) => Some(o.clone()), _ => None })).ok_or_else(|| anyhow!("phase noise needs oscillator PSS options"))?;
                Analysis::PhaseNoise(opts,offsets.clone(),*method)
            }
            Request::Pac { rf,input } => rf.analysis(e,crate::conversion::Probe::Ac(input.clone()))?,
            Request::Ptf { rf,output,reference } => rf.analysis(e,crate::conversion::Probe::Transfer {
                out:node_of(e,output)?,reference:node_of(e,reference.as_deref().unwrap_or("0"))? })?,
            Request::Pnoise { rf,input,output,reference,method,sample,flicker_band } => rf.analysis(e,crate::conversion::Probe::Noise {
                sample:*sample,flicker_band:*flicker_band,method:*method,input:input.clone(),out:node_of(e,output)?,reference:node_of(e,reference.as_deref().unwrap_or("0"))? })?,
            Request::TranNoiseMoment { tstep,tstop,fmin,fmax,output,reference,seeds,source,common_draws } => Analysis::TranNoiseMoment {
                step:*tstep,stop:*tstop,low:*fmin,high:*fmax,common_draws:*common_draws,seeds:seeds.clone(),source:source.clone(),out:node_of(e,output)?,reference:node_of(e,reference.as_deref().unwrap_or("0"))? },
            Request::TranNoise { options } => Analysis::TranNoise(options.clone()),
            Request::Hb { options } => Analysis::Hb(options.clone()),
            Request::Pss { options } => Analysis::Pss(options.clone()),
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
            // the output of a transfer function is a voltage, or the current of an element: `i(name)`
            Request::Tf { output, reference, input } if output.trim().to_ascii_lowercase().starts_with("i(") => {
                if reference.is_some() {
                    bail!("tf: the output {output:?} is a current, which has no reference node");
                }
                Analysis::TfCurrent { branch: output.trim()[2..].trim_end_matches(')').trim().to_ascii_lowercase(), input: input.to_ascii_lowercase() }
            }
            Request::Tf { output, reference, input } => Analysis::Tf { out: node_of(e, output)?, reference: match reference {
                Some(r) => node_of(e, r)?,
                None => 0,
            }, input: input.to_ascii_lowercase() },
            Request::Sens { output, reference, sweep, points, fstart, fstop } => {
                let ac = sweep.as_deref().map(|s| Ok::<_, anyhow::Error>((kind_of(s)?, *points, *fstart, *fstop))).transpose()?;
                let name = output.trim().to_ascii_lowercase();
                let output = if name.starts_with("i(") {
                    if reference.is_some() {
                        bail!("sens: the output {output:?} is a current, which has no reference node");
                    }
                    vec![(name, 1.0)]
                } else {
                    voltage(&e.ckt, node_of(e, &name)?, reference.as_ref().map_or(Ok(0), |r| node_of(e, r))?)
                };
                Analysis::Sens { output, ac }
            }
            Request::Pz { output, reference, input } => Analysis::Pz { out: node_of(e, output)?, reference: match reference {
                Some(r) => node_of(e, r)?,
                None => 0,
            }, input: input.to_ascii_lowercase() },
            Request::Sp { .. } => bail!("an S-parameter analysis is run on its own, not with the analyses of the netlist"),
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
        Outcome::Harmonic(t) | Outcome::Conversion(t) => t.clone(),
        Outcome::Pss(r) => Table { kind: "pss".into(), sweep_name: "time".into(), sweep: r.time.clone(),
            names, data: columns(&r.x,n), imag: None, meta: json!({"period": r.period, "frequency": 1.0/r.period, "start_time":r.start_time,
            "harmonics": r.harmonics, "iterations": r.iterations, "mismatch": r.mismatch, "matrix_free": r.matrix_free, "points": r.points}) },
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
        Outcome::Tran(r) => Table { kind: "tran".into(), sweep_name: "time".into(), sweep: r.time.clone(), names: r.kept.as_ref().map_or(names, |kept| kept.iter().map(|i| e.names[*i].clone()).collect()), data: columns(&r.x, r.kept.as_ref().map_or(n, Vec::len)), imag: None, meta: json!({"accepted": r.accepted, "rejected": r.rejected, "iterations": r.iterations}) },
        Outcome::Noise(r) => {
            let mut names = vec!["onoise".to_string(), "inoise".to_string(), "gain2".to_string()];
            let mut data = vec![r.output.clone(), r.input.clone(), r.gain2.clone()];
            for (d, k, v) in &r.contributions {
                names.push(format!("onoise({d}:{k})"));
                data.push(v.clone());
            }
            Table { kind: "noise".into(), sweep_name: "frequency".into(), sweep: r.freqs.clone(), names, data, imag: None, meta: json!({"total_output": r.total_output, "total_input": r.total_input}) }
        }
        Outcome::Sp(r) => sp_table(r),
        // one row per pole, then per zero: real and imaginary part in rad/s
        Outcome::Pz(r) => {
            let all: Vec<(String, num_complex::Complex64)> = r.poles.iter().enumerate().map(|(i, p)| (format!("pole{}", i + 1), *p)).chain(r.zeros.iter().enumerate().map(|(i, z)| (format!("zero{}", i + 1), *z))).collect();
            Table {
                kind: "pz".into(),
                sweep_name: String::new(),
                sweep: vec![0.0],
                names: all.iter().map(|(n, _)| n.clone()).collect(),
                data: all.iter().map(|(_, s)| vec![s.re]).collect(),
                imag: Some(all.iter().map(|(_, s)| vec![s.im]).collect()),
                meta: json!({"poles": r.poles.len(), "zeros": r.zeros.len(), "gain": if r.gain.is_finite() { json!(r.gain) } else { Value::Null }, "leading": if r.leading.is_finite() { json!(r.leading) } else { Value::Null }, "unit": "rad/s"}),
            }
        }
        // one signal per parameter; the output and the values of the parameters under `meta`
        Outcome::Sens(r) => {
            let part = |of: fn(&num_complex::Complex64) -> f64| r.parameters.iter().map(|(_, _, d)| d.iter().map(of).collect()).collect::<Vec<Vec<f64>>>();
            let ac = !r.freqs.is_empty();
            let values: Value = r.parameters.iter().map(|(name, p, _)| (name.clone(), json!(p))).collect::<serde_json::Map<_, _>>().into();
            Table {
                kind: "sens".into(),
                sweep_name: if ac { "frequency".into() } else { String::new() },
                sweep: if ac { r.freqs.clone() } else { vec![0.0] },
                names: r.parameters.iter().map(|(name, ..)| name.clone()).collect(),
                data: part(|d| d.re),
                imag: ac.then(|| part(|d| d.im)),
                meta: json!({"values": values, "output": r.output.iter().map(|y| y.re).collect::<Vec<_>>(), "output_imag": r.output.iter().map(|y| y.im).collect::<Vec<_>>()}),
            }
        }
        Outcome::Tf(r) => Table { kind: "tf".into(), sweep_name: String::new(), sweep: vec![0.0], names: vec!["gain".into(), "input_resistance".into(), "output_resistance".into()], data: vec![vec![r.gain], vec![r.input_resistance], vec![r.output_resistance]], imag: None, meta: json!({}) },
    }
}

/// Parse a netlist and run its analyses, or the requested ones when given.
/// Returns the tables and the warnings: those of the parser, then those of
/// the analyses.
pub fn simulate(netlist: &str, requests: &[Request], opts: &ParseOptions) -> Result<(Vec<Table>, Vec<String>)> {
    simulate_on(netlist, requests, opts, None)
}

/// [`simulate`] with a batch device (a GPU) for the frequency sweeps. What
/// the CPU did in place of the device is said in the last warning.
pub fn simulate_on(netlist: &str, requests: &[Request], opts: &ParseOptions, device: Option<std::sync::Arc<dyn crate::batch::Device>>) -> Result<(Vec<Table>, Vec<String>)> {
    let (tables, mut warnings, note) = simulate_noting(netlist, requests, opts, device)?;
    warnings.extend(note);
    Ok((tables, warnings))
}

/// [`simulate_on`] with what the CPU did in place of the device apart from
/// the warnings of the netlist and its analyses.
pub fn simulate_noting(netlist: &str, requests: &[Request], opts: &ParseOptions, device: Option<std::sync::Arc<dyn crate::batch::Device>>) -> Result<(Vec<Table>, Vec<String>, Option<String>)> {
    let ckt = parse_with(netlist, opts)?;
    let device = device.map(crate::batch::Watched::new);
    // the analyses of the netlist for every value of its `.step` lines
    if requests.is_empty() && !ckt.steps.is_empty() {
        let one = |o: &ParseOptions| analyses(netlist, parse_with(netlist, o)?, &[], o, device.clone());
        let (tables, warnings) = crate::step::run(&ckt, opts, device.is_some(), &one)?;
        return Ok((tables, warnings, device.and_then(|d| d.note())));
    }
    let (tables, warnings) = analyses(netlist, ckt, requests, opts, device.clone())?;
    Ok((tables, warnings, device.and_then(|d| d.note())))
}

/// The requested analyses of a circuit, or its own, as tables, and the
/// warnings of the parser and of the analyses.
fn analyses(netlist: &str, ckt: crate::circuit::Circuit, requests: &[Request], opts: &ParseOptions, device: Option<std::sync::Arc<crate::batch::Watched>>) -> Result<(Vec<Table>, Vec<String>)> {
    let mut warnings = ckt.warnings.clone();
    // S-parameters are measured on the circuit with its ports terminated: a circuit of their own
    if requests.iter().any(|r| matches!(r, Request::Sp { .. })) {
        let mut tables = vec![];
        for r in requests {
            let Request::Sp { ports, z0, sweep, points, fstart, fstop, noise } = r else {
                bail!("an S-parameter analysis cannot be combined with other analyses in one call");
            };
            if ports.is_empty() {
                // the RF ports of the netlist (voltage sources with `portnum`), each with its own reference
                let mut e = Engine::new(ckt.clone())?;
                let sp = if *noise { Engine::sp_with_noise } else { Engine::sp };
                tables.push(sp_table(&sp(&mut e, kind_of(sweep)?, *points, *fstart, *fstop)?));
                continue;
            }
            let node = |name: &String| ckt.find_node(name.trim()).ok_or_else(|| anyhow!("node {name:?} does not exist"));
            let pn = ports.iter().map(|(p, n)| Ok((node(p)?, node(n)?))).collect::<Result<Vec<_>>>()?;
            let sp = if *noise { sparams_with_noise } else { sparams };
            tables.push(sp_table(&sp(&ckt, &pn, *z0, kind_of(sweep)?, *points, *fstart, *fstop)?));
        }
        ckt.statements.apply(&mut tables, &mut warnings);
        return Ok((tables, warnings));
    }
    let mut e = Engine::new(ckt)?;
    e.batch = device.map(|d| d as _);
    if e.ckt.uses_temper {
        let (netlist, opts) = (netlist.to_string(), opts.clone());
        e.reread = Some(std::sync::Arc::new(move |t| parse_with(&netlist, &ParseOptions { temp: Some(t), ..opts.clone() })));
    }
    if !requests.is_empty() {
        e.ckt.analyses = requests.iter().map(|r| r.to_analysis(&e)).collect::<Result<_>>()?;
    }
    if e.ckt.analyses.is_empty() {
        e.ckt.analyses.push(Analysis::Op);
    }
    let outcomes = e.run_all()?;
    warnings.extend(e.warnings.iter().cloned());
    let mut tables: Vec<Table> = outcomes.iter().map(|o| table(&e, o)).collect();
    if requests.is_empty() {
        let kinds: Vec<&str> = tables.iter().map(|t| t.kind.as_str()).collect();
        warnings.extend(e.ckt.statements.without_analysis(&kinds));
    }
    e.ckt.statements.apply(&mut tables, &mut warnings);
    // what a transient has kept for the statements alone is not part of its result
    if let (Some(saved), _) = e.saved() {
        for (t, o) in tables.iter_mut().zip(&outcomes) {
            let Outcome::Tran(TranResult { kept: Some(kept), .. }) = o else { continue };
            let is_own = |k: usize| saved.binary_search(&kept[k]).is_ok();
            (t.names, t.data) = std::mem::take(&mut t.names).into_iter().zip(std::mem::take(&mut t.data)).enumerate().filter(|(k, _)| is_own(*k)).map(|(_, signal)| signal).unzip();
        }
    }
    Ok((tables, warnings))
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
    /// What the CPU did in place of the device the batch was given.
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Run one analysis for `runs` samples of the statistical parameters of a
/// netlist (seeds `seed, seed + 1, ...`), in parallel on the CPU. `signals`
/// selects what is kept (all signals when empty).
pub fn monte_carlo(netlist: &str, request: &Request, runs: usize, seed: u64, signals: &[String], opts: &ParseOptions) -> Result<Batch> {
    monte_carlo_on(netlist, request, runs, seed, signals, opts, None)
}

/// The frequency sweeps of a Monte Carlo batch as one batch of systems on a
/// device: the samples are read and brought to their operating points on
/// the CPU, in parallel, and every (sample, frequency) is then a system of
/// one pattern. `None` when the batch does not have that shape (an element
/// with another dependence on frequency, a mesh, a signal that is not an
/// unknown): the caller runs the samples one by one.
#[allow(clippy::too_many_arguments)]
fn monte_carlo_ac(netlist: &str, request: &Request, runs: usize, seed: u64, wanted: &[String], nom: &Table, opts: &ParseOptions, dev: &dyn crate::batch::Device) -> Result<Option<Batch>> {
    let Request::Ac { .. } = request else { return Ok(None) };
    type Sample = (crate::batch::SmallSignal, crate::sparse::Pattern, Vec<Option<usize>>);
    let per: Vec<std::result::Result<Option<Sample>, String>> = on_own_threads(|| (0..runs as u64)
        .into_par_iter()
        .map(|i| {
            let run = || -> Result<Option<Sample>> {
                let mut e = Engine::new(parse_with(netlist, &ParseOptions { seed: Some(seed.wrapping_add(i)), ..opts.clone() })?)?;
                let op = e.op()?;
                if e.solver.pattern.long == Some(true) {
                    return Ok(None);
                }
                let select = wanted.iter().map(|w| e.unknown(w)).collect();
                Ok(e.small_signal(&op.x).map(|ss| (ss, e.solver.pattern.clone(), select)))
            };
            run().map_err(|e| format!("{e:#}"))
        })
        .collect());
    // one pattern and the same unknowns for all, or this is not a batch
    let Some((first, pattern, select)) = per.iter().find_map(|p| p.as_ref().ok().and_then(|s| s.clone())) else { return Ok(None) };
    let Some(select): Option<Vec<usize>> = select.iter().copied().collect() else { return Ok(None) };
    let differs = |p: &std::result::Result<Option<Sample>, String>| match p {
        Ok(None) => true,
        Ok(Some((_, pat, sel))) => pat.entries != pattern.entries || sel.iter().copied().collect::<Option<Vec<usize>>>().as_ref() != Some(&select),
        Err(_) => false,
    };
    if per.iter().any(differs) {
        return Ok(None);
    }
    let omegas: Vec<f64> = nom.sweep.iter().map(|f| 2.0 * std::f64::consts::PI * f).collect();
    let (lu, _) = crate::sparse::Lu::analyze(&pattern, &first.values(omegas[omegas.len() / 2]), &|i| format!("unknown {i}"))?;
    let good: Vec<crate::batch::SmallSignal> = per.iter().filter_map(|p| p.as_ref().ok().and_then(|s| s.as_ref()).map(|s| s.0.clone())).collect();
    let solved = crate::batch::solve(dev, &lu, &pattern, &good, &omegas, &select)?;
    let np = omegas.len();
    let (mut data, mut imag, mut failed) = (vec![Vec::with_capacity(runs); wanted.len()], vec![Vec::with_capacity(runs); wanted.len()], vec![]);
    let mut next = solved.into_iter();
    for (i, p) in per.iter().enumerate() {
        match p {
            Ok(_) => {
                let x = next.next().expect("one solution per good sample");
                for s in 0..wanted.len() {
                    data[s].push((0..np).map(|k| x[k][s].re).collect());
                    imag[s].push((0..np).map(|k| x[k][s].im).collect());
                }
            }
            Err(msg) => {
                failed.push((seed.wrapping_add(i as u64), msg.clone()));
                for s in 0..wanted.len() {
                    data[s].push(vec![f64::NAN; np]);
                    imag[s].push(vec![f64::NAN; np]);
                }
            }
        }
    }
    Ok(Some(Batch { kind: nom.kind.clone(), sweep_name: nom.sweep_name.clone(), sweep: nom.sweep.clone(), names: wanted.to_vec(), data, imag: Some(imag), failed, warnings: vec![] }))
}

/// [`monte_carlo`] with a batch device (a GPU) for the frequency sweeps of
/// the samples.
pub fn monte_carlo_on(netlist: &str, request: &Request, runs: usize, seed: u64, signals: &[String], opts: &ParseOptions, device: Option<std::sync::Arc<dyn crate::batch::Device>>) -> Result<Batch> {
    // the nominal run fixes the signal list and the sweep
    let (nominal, _) = simulate(netlist, std::slice::from_ref(request), opts)?;
    let nom = &nominal[0];
    let wanted: Vec<String> = if signals.is_empty() { nom.names.clone() } else { signals.iter().map(|s| s.to_ascii_lowercase()).collect() };
    for w in &wanted {
        if !nom.names.contains(w) {
            bail!("signal {w:?} does not exist; the signals are {:?}", nom.names);
        }
    }
    let device = device.map(crate::batch::Watched::new);
    if let Some(dev) = &device
        && let Some(mut batch) = monte_carlo_ac(netlist, request, runs, seed, &wanted, nom, opts, dev.as_ref())?
    {
        batch.warnings.extend(dev.note());
        return Ok(batch);
    }
    // (a sample may have another structure than the nominal circuit, an `.if` on a statistical
    // parameter: a wanted signal that it does not have is NaN in that sample, which keeps its other
    // signals and is listed with the name of the missing one)
    type Grid = (Vec<f64>, Vec<Vec<f64>>, Option<Vec<Vec<f64>>>, Vec<String>);
    let grid = |t: &Table| -> Grid {
        let idx: Vec<Option<usize>> = wanted.iter().map(|w| t.names.iter().position(|n| n == w)).collect();
        let missing: Vec<String> = wanted.iter().zip(&idx).filter(|(_, i)| i.is_none()).map(|(w, _)| w.clone()).collect();
        let pick = |rows: &[Vec<f64>], n: usize| -> Vec<Vec<f64>> { idx.iter().map(|s| s.map_or_else(|| vec![f64::NAN; n], |s| rows[s].clone())).collect() };
        if let (Request::Tran { tstep, tstop, .. }, "tran") = (request, t.kind.as_str()) {
            let r = TranResult { time: t.sweep.clone(), x: (0..t.sweep.len()).map(|p| idx.iter().map(|s| s.map_or(f64::NAN, |s| t.data[s][p])).collect()).collect(), kept: None, accepted: 0, rejected: 0, iterations: 0 };
            let (g, d) = resample(&r, *tstep, *tstop);
            (g, d, None, missing)
        } else {
            let n = t.sweep.len();
            (t.sweep.clone(), pick(&t.data, n), t.imag.as_ref().map(|im| pick(im, n)), missing)
        }
    };
    let (sweep, _, _, _) = grid(nom);
    type Sample = (Vec<Vec<f64>>, Option<Vec<Vec<f64>>>, Vec<String>);
    let results: Vec<Result<Sample, String>> = on_own_threads(|| (0..runs as u64)
        .into_par_iter()
        .map(|i| {
            let o = ParseOptions { seed: Some(seed.wrapping_add(i)), ..opts.clone() };
            // Noise ensembles vary the generator seed at a fixed circuit.
            let sample;
            let (req,parse)=if let Request::TranNoise {options}=request {
                let mut t=options.clone();
                t.seed=seed.wrapping_add(i);
                sample=Request::TranNoise {options:t};
                (&sample,opts)
            } else {(request,&o)};
            match simulate(netlist, std::slice::from_ref(req), parse) {
                Ok((t, _)) => {
                    let (s, d, im, missing) = grid(&t[0]);
                    if s.len() != sweep.len() {
                        return Err("the sweep of this sample differs from the nominal one".to_string());
                    }
                    Ok((d, im, missing))
                }
                Err(e) => Err(format!("{e:#}")),
            }
        })
        .collect());
    let np = sweep.len();
    let has_imag = nom.imag.is_some();
    let mut data = vec![Vec::with_capacity(runs); wanted.len()];
    let mut imag = vec![Vec::with_capacity(runs); wanted.len()];
    let mut failed = vec![];
    for (i, r) in results.into_iter().enumerate() {
        match r {
            Ok((d, im, missing)) => {
                for s in 0..wanted.len() {
                    data[s].push(d[s].clone());
                    if let Some(im) = &im {
                        imag[s].push(im[s].clone());
                    }
                }
                if !missing.is_empty() {
                    let names = missing.iter().map(|w| format!("{w:?}")).collect::<Vec<_>>().join(", ");
                    failed.push((seed.wrapping_add(i as u64), format!("signal {names} of the nominal circuit does not exist in this sample")));
                }
            }
            Err(msg) => {
                failed.push((seed.wrapping_add(i as u64), msg));
                for s in 0..wanted.len() {
                    data[s].push(vec![f64::NAN; np]);
                    if has_imag {
                        imag[s].push(vec![f64::NAN; np]);
                    }
                }
            }
        }
    }
    Ok(Batch { kind: nom.kind.clone(), sweep_name: nom.sweep_name.clone(), sweep, names: wanted, data, imag: if has_imag { Some(imag) } else { None }, failed, warnings: device.and_then(|d| d.note()).into_iter().collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_foundry_kit_writes() {
        let o = ParseOptions::default();
        let op = |net: &str| simulate(net, &[Request::Op], &o).unwrap().0.remove(0);
        // a resistor whose value follows a voltage of the circuit: 1k (1 + 0.5) above 1k, and in a
        // subcircuit 500 (1 + 2 * 0.5) twice in parallel
        let t = op("divider\nV1 a 0 2\nVc c 0 0.5\nR1 a b r = '1k*(1+v(c))'\nR2 b 0 1k\n.subckt cell p n ctl\nrdummy ctl 2 0.0001\nrx p n r='500*(1+2*v(2,n))' m=2\n.ends\nX1 a 0 c cell\n");
        assert!((t.signal("v(b)").unwrap()[0] - 0.8).abs() < 1e-9);
        assert!((t.signal("i(v1)").unwrap()[0] + 4.8e-3).abs() < 1e-11);
        // a junction with a side wall: the current of both exponentials, each with its emission coefficient
        let model = ".model dw d is=2e-17 n=4 jsw=6e-10 ns=1.03 cjo=1.4e-3 vj=0.6 m=0.4 cjp=1.1e-9 php=0.46 mjsw=0.26\n";
        let (area, pj, v) = (2e-11, 1.7e-5, 0.45);
        let vt = crate::models::thermal_voltage(27.0);
        let t = op(&format!("diode\nV1 a 0 {v}\nD1 a 0 dw area={area} pj={pj}\n{model}"));
        // (and the conductance gmin every junction has beside it)
        let want = 2e-17 * area * ((v / (4.0 * vt)).exp() - 1.0) + 6e-10 * pj * ((v / (1.03 * vt)).exp() - 1.0) + 1e-12 * v;
        assert!((-t.signal("i(v1)").unwrap()[0] / want - 1.0).abs() < 1e-9, "{} against {want}", -t.signal("i(v1)").unwrap()[0]);
        // its capacitance in reverse: bottom and side wall, each with its potential and grading
        let ac = Request::Ac { sweep: "lin".into(), points: 1, fstart: 1e6, fstop: 1e6 };
        let (t, _) = simulate(&format!("diode\nV1 a 0 dc -1.5 ac 1\nD1 a 0 dw area={area} pj={pj}\n{model}"), std::slice::from_ref(&ac), &o).unwrap();
        let k = t[0].names.iter().position(|n| n == "i(v1)").unwrap();
        let c = -t[0].imag.as_ref().unwrap()[k][0] / (2.0 * std::f64::consts::PI * 1e6);
        let want = 1.4e-3 * area / (1.0f64 + 1.5 / 0.6).powf(0.4) + 1.1e-9 * pj / (1.0f64 + 1.5 / 0.46).powf(0.26);
        assert!((c / want - 1.0).abs() < 1e-6, "{c} against {want}");
        // breakdown: the current at the breakdown voltage is the breakdown current, with the slope nbv gives
        let zener = |nbv: &str| op(&format!("zener\nV1 a 0 -5.1\nD1 a 0 dz\n.model dz d (is=1e-14 n=1 bv=5.1 ibv=5m{nbv})\n")).signal("i(v1)").unwrap()[0];
        assert!((zener("") / 5e-3 - 1.0).abs() < 2e-3, "{}", zener(""));
        assert!((zener(" nbv=3") / 5e-3 - 1.0).abs() < 2e-3, "{}", zener(" nbv=3"));
        let slope = |nbv: f64| {
            let i = |v: f64| op(&format!("zener\nV1 a 0 {v}\nD1 a 0 dz\n.model dz d (is=1e-14 n=1 bv=5.1 ibv=5m nbv={nbv})\n")).signal("i(v1)").unwrap()[0];
            (i(-5.15) / i(-5.1)).ln() / 0.05
        };
        assert!((slope(1.0) * vt - 1.0).abs() < 1e-3 && (slope(3.0) * 3.0 * vt - 1.0).abs() < 1e-3, "{} {}", slope(1.0), slope(3.0));
        // high injection: i / (1 + sqrt(i / ik)), the knee current scaled with the area and the multiplier
        let i0 = 1e-14 * 6.0 * ((0.8 / vt).exp() - 1.0);
        let t = op("knee\nV1 a 0 0.8\nD1 a 0 dk area=3 m=2\n.model dk d (is=1e-14 n=1 ik=1m)\n");
        assert!((-t.signal("i(v1)").unwrap()[0] / (i0 / (1.0 + (i0 / 6e-3).sqrt())) - 1.0).abs() < 1e-6);
        // recombination in the depletion region: its exponential times the factor of the depletion width
        let (v, isr, vj, m) = (0.3, 1e-11, 0.7, 0.4f64);
        let t = op(&format!("rec\nV1 a 0 {v}\nD1 a 0 dr\n.model dr d (is=1e-15 n=1 isr={isr} nr=2 vj={vj} m={m})\n"));
        let want = 1e-15 * ((v / vt).exp() - 1.0) + isr * ((v / (2.0 * vt)).exp() - 1.0) * ((1.0 - v / vj).powi(2) + 0.005).powf(m / 2.0) + 1e-12 * v;
        assert!((-t.signal("i(v1)").unwrap()[0] / want - 1.0).abs() < 1e-9, "{} against {want}", -t.signal("i(v1)").unwrap()[0]);
        // a capacitor from its geometry and a model: area times cj, perimeter times cjsw
        let (t, _) = simulate("mim\nV1 a 0 dc 0 ac 1\nC1 a 0 cm l=7u w=5u m=2\n.model cm c (cj=1.5e-3 cjsw=40e-18)\n", std::slice::from_ref(&ac), &o).unwrap();
        let k = t[0].names.iter().position(|n| n == "i(v1)").unwrap();
        let c = -t[0].imag.as_ref().unwrap()[k][0] / (2.0 * std::f64::consts::PI * 1e6);
        assert!((c / (2.0 * (1.5e-3 * 35e-12 + 2.0 * 40e-18 * 12e-6)) - 1.0).abs() < 1e-9, "{c}");
        // a bipolar model of another level is not read as a Gummel-Poon transistor
        let e = format!("{:#}", simulate("hbt\nV1 c 0 1\nQ1 c b 0 0 t qv\nR1 c b 1k\n.model qv npn level=9 is=1e-16\n", &[Request::Op], &o).unwrap_err());
        assert!(e.contains("level 9 (VBIC)") && e.contains("not built in"), "{e}");
        // a model file in Latin-1 (a micro sign in a comment) is read
        let dir = std::env::temp_dir().join(format!("electronsim-latin1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("kit.lib"), b"* resistance per \xb5m\n.param rsh=7\n").unwrap();
        let net = format!("latin\n.include \"{}\"\nV1 a 0 1\nR1 a 0 {{rsh}}\n", dir.join("kit.lib").display());
        assert!((op(&net).signal("i(v1)").unwrap()[0] + 1.0 / 7.0).abs() < 1e-12);
        std::fs::remove_dir_all(&dir).unwrap();
        // a well diode behind a resistor, its bottom current next to nothing: the side wall sets where the
        // search starts and how far a step goes (it started at 6 V, where the side wall's exponential overflows)
        for off in ["", "off "] {
            let t = op(&format!("well\nV2 w 0 0.2\nD1 w1 w dw {off}area={area} pj={pj}\nR1 w1 0 173\n{model}"));
            let v1 = t.signal("v(w1)").unwrap()[0];
            assert!(v1 > 0.0 && v1 < 1e-9, "{off:?}: {v1}");
        }
    }

    #[test]
    fn sweeps_through_a_batch_device_equal_the_sweeps() {
        // an amplifier whose load resistor and transistor gain are spread
        let net = "amp\n.param rc={agauss(4.7k, 300, 3)}\n.param bf={aunif(150, 30)}\nVcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b 100k\nR2 b 0 22k\nRc vcc c {rc}\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\nCl c 0 20p\n.model qn npn (is=2e-15 bf={bf} vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)\n";
        let ac = Request::Ac { sweep: "dec".into(), points: 7, fstart: 10.0, fstop: 1e9 };
        let dev: std::sync::Arc<dyn crate::batch::Device> = std::sync::Arc::new(crate::batch::Cpu);
        let o = ParseOptions::default();
        // one circuit: the same table
        let (plain, _) = simulate(net, std::slice::from_ref(&ac), &o).unwrap();
        let (batched, _) = simulate_on(net, std::slice::from_ref(&ac), &o, Some(dev.clone())).unwrap();
        assert_eq!(plain[0].names, batched[0].names);
        let k = plain[0].names.iter().position(|n| n == "v(c)").unwrap();
        for p in 0..plain[0].sweep.len() {
            let (a, b) = ((plain[0].data[k][p], plain[0].imag.as_ref().unwrap()[k][p]), (batched[0].data[k][p], batched[0].imag.as_ref().unwrap()[k][p]));
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-9 * a.0.hypot(a.1), "point {p}: {a:?} {b:?}");
        }
        // a Monte Carlo batch: the same samples, the same numbers
        let signals = vec!["v(c)".to_string(), "i(vin)".to_string()];
        let a = monte_carlo(net, &ac, 24, 5, &signals, &o).unwrap();
        let b = monte_carlo_on(net, &ac, 24, 5, &signals, &o, Some(dev.clone())).unwrap();
        assert_eq!((a.names.clone(), a.sweep.clone(), a.failed.len()), (b.names.clone(), b.sweep.clone(), b.failed.len()));
        let mut spread = 0.0f64;
        for s in 0..2 {
            for r in 0..24 {
                for p in 0..a.sweep.len() {
                    let (x, y) = ((a.data[s][r][p], a.imag.as_ref().unwrap()[s][r][p]), (b.data[s][r][p], b.imag.as_ref().unwrap()[s][r][p]));
                    assert!((x.0 - y.0).hypot(x.1 - y.1) <= 1e-9 * x.0.hypot(x.1), "signal {s}, run {r}, point {p}");
                }
            }
            spread = spread.max((a.data[s][0][3] - a.data[s][1][3]).abs());
        }
        assert!(spread > 0.0, "the samples differ");
        // a circuit with a line is not a batch: the device is passed by, the answer is the same
        let line = "line\nV1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\n";
        let (p, _) = simulate(line, std::slice::from_ref(&ac), &o).unwrap();
        let (q, _) = simulate_on(line, std::slice::from_ref(&ac), &o, Some(dev)).unwrap();
        assert_eq!(p[0].data, q[0].data);
    }

    #[test]
    fn a_transient_keeps_the_saved_signals() {
        let net = "saved\nV1 in 0 pulse(0 1 0 1n)\nR1 in out 1k\nC1 out 0 1n\nL1 out end 1u\nR2 end 0 1k\n";
        let run = |save: &str| {
            let (t, w) = simulate(&format!("{net}{save}.op\n.tran 0.1u 5u\n"), &[], &ParseOptions::default()).unwrap();
            assert_eq!(t[0].names.len(), 5, "the operating point has every signal");
            (t.into_iter().nth(1).unwrap(), w)
        };
        let (all, _) = run("");
        assert_eq!(all.names, ["v(in)", "v(out)", "v(end)", "i(v1)", "i(l1)"]);
        for (save, names) in [
            (".save v(OUT)\n", vec!["v(out)"]),
            (".save tran v(out, 0) i(L1)\n", vec!["v(out)", "i(l1)"]),
            (".save v(end,in)\n.save v1#branch end\n", vec!["v(in)", "v(end)", "i(v1)"]),
            (".save v(out)\n.save all\n", vec!["v(in)", "v(out)", "v(end)", "i(v1)", "i(l1)"]),
            (".print tran v(out)\n", vec!["v(in)", "v(out)", "v(end)", "i(v1)", "i(l1)"]),
        ] {
            let (t, w) = run(save);
            assert!(w.is_empty(), "{save}{w:?}");
            assert_eq!(t.names, names, "{save}");
            assert_eq!(t.sweep, all.sweep, "{save}");
            for (name, column) in t.names.iter().zip(&t.data) {
                assert_eq!(column, &all.data[all.names.iter().position(|n| n == name).unwrap()], "{save}{name}");
            }
        }
        // what is no signal of a transient is said
        let (t, w) = run(".save v(out) @r1[i] v(nowhere)\n");
        assert!(t.names == ["v(out)"] && w.len() == 1 && w[0].contains("@r1[i], v(nowhere) is not among them"), "{w:?}");
        let (t, w) = run(".save i(r1)\n");
        assert!(t.names == all.names && w.len() == 1 && w[0].contains("i(r1)") && w[0].contains("every signal is kept"), "{w:?}");
    }

    /// `.measure` and `.four` look at signals that `.save` leaves out of the result (as in ngspice 45.2: `.save
    /// v(out)` with `.meas tran a max v(in)` gives 1), in every step of `.step` too.
    #[test]
    fn statements_see_what_save_leaves_out() {
        let net = "saved and measured\n.param c=1n\nV1 in 0 sin(0 1 100k)\nR1 in out 1k\nC1 out 0 {c}\nL1 out end 1u\nR2 end 0 1k\n.tran 0.05u 30u 0 0.05u\n.options reltol=1e-5\n";
        let statements = ".meas tran top max v(in)\n.meas tran half when par('v(out)-0.5*v(in)')=0 cross=2\n.meas tran cur avg v1#branch from=10u to=20u\n.meas tran two param='2*top'\n.four 100k v(in) i(l1)\n";
        let run = |text: &str| simulate(&format!("{net}{statements}{text}"), &[], &ParseOptions::default()).unwrap();
        let ((all, w), (few, v)) = (run(""), run(".save v(out)\n"));
        assert!(w.is_empty() && v.is_empty(), "{w:?} {v:?}");
        assert_eq!(few[0].names, ["v(out)"]);
        assert_eq!(few[0].data, [all[0].signal("v(out)").unwrap()]);
        assert_eq!((&few[0].meta, few[0].meta["measures"].as_array().unwrap().len()), (&all[0].meta, 4));
        // the amplitude of the source, and no harmonics of it
        let top = few[0].meta["measures"][0]["value"].as_f64().unwrap();
        let four = few[0].meta["four"][0]["magnitude"][1].as_f64().unwrap();
        assert!((top - 1.0).abs() < 2e-4 && (four - 1.0).abs() < 2e-4, "{top} {four}");
        // two values of the capacitance: the divider with it at 100 kHz, 1 k beside 1 k and C
        let (steps, v) = run(".save v(out)\n.step param c list 1n 2n\n.meas tran low max v(out) from=20u to=30u\n.meas tran end max v(end) from=20u to=30u\n");
        assert!(v.is_empty(), "{v:?}");
        for t in &steps {
            assert_eq!(t.names, ["v(out)"]);
        }
        let values: Vec<f64> = steps.iter().flat_map(|t| t.meta["measures"].as_array().unwrap()).filter(|m| m["name"] == "end").map(|m| m["value"].as_f64().unwrap()).collect();
        assert_eq!(values.len(), 2, "{:?}", steps[0].meta);
        for (value, c) in values.iter().zip([1e-9, 2e-9]) {
            let exact = 0.5 / (1.0 + (std::f64::consts::TAU * 1e5 * 500.0 * c).powi(2)).sqrt();
            assert!((value / exact - 1.0).abs() < 1e-3, "{value} {exact}");
        }
    }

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

    /// A netlist may change its structure with a statistical parameter. The
    /// nominal circuit here has a branch with a node of its own, a quarter of
    /// the samples do not: such a sample keeps the signals it has, holds NaN
    /// for the one it lacks and is listed with that signal's name. A current
    /// of 1 A through a resistor of `sel + 2` ohm tells which samples they
    /// are; the responses are the closed forms of the two circuits.
    #[test]
    fn a_sample_without_a_signal_of_the_nominal_circuit_keeps_the_others() {
        use num_complex::Complex64;
        let net = "optional branch\n.param sel={aunif(0, 1)}\nVin in 0 dc 1 ac 1\nR1 in out 1k\nC1 out 0 1n\nIp 0 ps dc 1 ac 1\nRps ps 0 {sel + 2}\n.if (sel > -0.5)\nR3 out x 1k\nC3 x 0 1n\n.endif\n";
        let o = ParseOptions::default();
        let ac = Request::Ac { sweep: "lin".into(), points: 3, fstart: 1e5, fstop: 3e5 };
        let cpu: std::sync::Arc<dyn crate::batch::Device> = std::sync::Arc::new(crate::batch::Cpu);
        let (runs, seed) = (64usize, 3u64);
        for (request, device) in [(Request::Op, None), (ac.clone(), None), (ac, Some(cpu))] {
            // all signals of the nominal circuit, which has the branch
            let b = monte_carlo_on(net, &request, runs, seed, &[], &o, device).unwrap();
            let at = |name: &str| b.names.iter().position(|n| n == name).unwrap();
            let (out, x, ps) = (at("v(out)"), at("v(x)"), at("v(ps)"));
            let without: Vec<usize> = (0..runs).filter(|r| b.data[ps][*r][0] - 2.0 <= -0.5).collect();
            assert!(without.len() > 4 && without.len() < runs - 4, "{} of {runs} samples have no branch", without.len());
            let listed: Vec<usize> = b.failed.iter().map(|(s, _)| (s - seed) as usize).collect();
            assert_eq!(listed, without);
            assert!(b.failed.iter().all(|(_, message)| message.contains("v(x)")), "{:?}", b.failed.first());
            for r in 0..runs {
                let branch = !without.contains(&r);
                for (p, f) in b.sweep.iter().enumerate() {
                    let value = |k: usize| Complex64::new(b.data[k][r][p], b.imag.as_ref().map_or(0.0, |im| im[k][r][p]));
                    // the operating point is the response at zero frequency
                    let s = Complex64::new(0.0, if b.imag.is_some() { 2.0 * std::f64::consts::PI * f } else { 0.0 });
                    let (g, c) = (1e-3, 1e-9);
                    let h_out = if branch { g / (g + s * c + s * c / (1.0 + s * c / g)) } else { g / (g + s * c) };
                    assert!((value(out) - h_out).norm() < 1e-12, "sample {r}, {f} Hz: v(out) = {} against {h_out}", value(out));
                    if branch {
                        let h_x = h_out / (1.0 + s * c / g);
                        assert!((value(x) - h_x).norm() < 1e-12, "sample {r}, {f} Hz: v(x) = {} against {h_x}", value(x));
                    } else {
                        assert!(b.data[x][r][p].is_nan() && b.imag.as_ref().is_none_or(|im| im[x][r][p].is_nan()));
                    }
                }
            }
        }
    }

    /// A lumped filter, its S-parameters written to a Touchstone file, and
    /// the file used as a block in place of the filter: the same small-signal
    /// response, operating point and step response.
    /// A netlist's tables and warnings, with `file.s2p` written beside it.
    fn with_block(tag: &str, file: &str, netlist: &str) -> (Vec<Table>, Vec<String>) {
        let dir = std::env::temp_dir().join(format!("electronsim-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("file.s2p"), file).unwrap();
        let r = simulate(netlist, &[], &ParseOptions { base_dir: Some(dir.clone()), ..Default::default() });
        std::fs::remove_dir_all(&dir).unwrap();
        r.unwrap()
    }

    /// A channel of 10.5 ns with losses as a table: 0 to 10 GHz.
    const CHANNEL: ([f64; 4], f64) = ([2.0, 30.0, 275e-9, 100e-12], 2.0);

    fn channel_file() -> String {
        let table = crate::delayed::exact::table(|f| crate::delayed::exact::line(CHANNEL.0, CHANNEL.1, 50.0, f), (0..=1000).map(|k| k as f64 * 10e6));
        table.to_text("a line with losses")
    }

    #[test]
    fn a_long_channel_from_a_table_in_every_analysis() {
        // a pulse of 2 ns through the channel between 50 ohm resistors: the far end is S21 times half the source
        let netlist = "channel
V1 s 0 dc 1 ac 1
B1 s2 0 v='time < 2n ? sin(pi*time/2n)**2 : 0'
Rs s a 50
YLIN1 a 0 b 0 file=\"file.s2p\"
Rl b 0 50
Rs2 s2 a2 50
YLIN2 a2 0 b2 0 file=\"file.s2p\"
Rl2 b2 0 50
.op
.ac lin 400 15meg 7.995g
.noise v(b) v1 lin 400 15meg 7.995g
.tran 10p 30n
";
        let (t, warnings) = with_block("channel", &channel_file(), netlist);
        assert!(warnings.is_empty(), "{warnings:?}");
        // 4 ohm in series with 100
        assert!((t[0].signal("v(b)").unwrap()[0] - 50.0 / 104.0).abs() < 1e-5, "{}", t[0].signal("v(b)").unwrap()[0]);
        // half way between the points of the table, where the phase turns by 38 degrees from one to the next
        let i = t[1].names.iter().position(|n| n == "v(b)").unwrap();
        for (k, f) in t[1].sweep.iter().enumerate() {
            let want = 0.5 * crate::delayed::exact::line(CHANNEL.0, CHANNEL.1, 50.0, *f).1;
            let got = num_complex::Complex64::new(t[1].data[i][k], t[1].imag.as_ref().unwrap()[i][k]);
            assert!((got - want).norm() < 5e-4, "{f:e}: {got} {want}");
            let gain2 = t[2].signal("gain2").unwrap()[k];
            assert!((gain2 / got.norm_sqr() - 1.0).abs() < 1e-9, "{f:e}");
        }
        // the pulse at the far end, by the inverse Fourier integral over the spectrum of the source and the
        // telegraph equations
        let (width, df) = (2e-9, 5e6);
        let pi = std::f64::consts::PI;
        let lines: Vec<(f64, num_complex::Complex64)> = (0..1200).map(|k| k as f64 * df).map(|f| {
            let source: num_complex::Complex64 = (0..200).map(|i| (i as f64 + 0.5) / 200.0).map(|x| num_complex::Complex64::from_polar((pi * x).sin().powi(2) * width / 200.0, -2.0 * pi * f * x * width)).sum();
            (f, 0.5 * source * crate::delayed::exact::line(CHANNEL.0, CHANNEL.1, 50.0, f).1 * if f == 0.0 { 0.5 } else { 1.0 })
        }).collect();
        let v = t[3].signal("v(b2)").unwrap();
        let mut peak = 0.0f64;
        for (k, time) in t[3].sweep.iter().enumerate().step_by(7) {
            let want: f64 = lines.iter().map(|(f, a)| 2.0 * df * (a * num_complex::Complex64::from_polar(1.0, 2.0 * pi * f * time)).re).sum();
            peak = peak.max(want);
            assert!((v[k] - want).abs() < 1.5e-3, "{time:e}: {} {want}", v[k]);
        }
        assert!(peak > 0.3, "{peak}");
    }

    #[test]
    fn a_block_between_reflections_comes_to_rest() {
        // 2 ns between a source of 1 ohm and an open end: a hundred round trips
        let line = |f: f64| crate::delayed::exact::line([1.0, 5.0, 300e-9, 100e-12], 0.365, 50.0, f);
        let table = crate::delayed::exact::table(line, (0..=600).map(|k| k as f64 * 20e6));
        let netlist = "ringing\nV1 s 0 pulse(0 1 0 0.2n)\nRs s a 1\nYLIN1 a 0 b 0 file=\"file.s2p\"\nRl b 0 1g\n.options reltol=1e-4\n.tran 0.1n 400n 0 0.1n\n";
        let (t, warnings) = with_block("ringing", &table.to_text(""), netlist);
        assert!(warnings.is_empty(), "{warnings:?}");
        let v = t[0].signal("v(b)").unwrap();
        // the exact waveform: a ramp of 0.2 ns through the source of 1 ohm into the line with its far end open
        let far_end = |s: num_complex::Complex64| {
            let (r, t) = crate::delayed::exact::line_at([1.0, 5.0, 300e-9, 100e-12], 0.365, 50.0, s);
            let source = (1.0 - 50.0) / (1.0 + 50.0);
            // b1 = r a1 + t a2, b2 = t a1 + r a2, a2 = b2, a1 = v 50 / 51 + source b1; v(b) = a2 + b2
            let inside = r + t * t / (1.0 - r);
            let ramp = (1.0 - (-s * 0.2e-9).exp()) / (s * s * 0.2e-9);
            2.0 * ramp * 50.0 / 51.0 * t / (1.0 - r) / (1.0 - source * inside)
        };
        let times: Vec<f64> = (1..800).map(|k| k as f64 * 0.5e-9 + 0.05e-9).collect();
        let truth = crate::delayed::exact::inverse(far_end, &times, 800e-9, 100e9);
        let at = |time: f64| {
            let k = t[0].sweep.partition_point(|x| *x < time);
            v[k - 1] + (v[k] - v[k - 1]) * (time - t[0].sweep[k - 1]) / (t[0].sweep[k] - t[0].sweep[k - 1])
        };
        let off = |from: f64, to: f64| times.iter().zip(&truth).filter(|(t, _)| **t > from && **t < to).map(|(t, v)| (at(*t) - v).abs()).fold(0.0, f64::max);
        let swing = |from: f64, to: f64| times.iter().zip(&truth).filter(|(t, _)| **t > from && **t < to).map(|(_, v)| (v - 1.0).abs()).fold(0.0, f64::max);
        // nothing arrives before 2 ns; a round trip keeps 95 % of the wave, so that what the fit misses (below
        // 1e-3) adds up over some twenty of them, and dies away with the wave
        assert!(off(0.0, 1.95e-9) < 1e-4 && off(0.0, 400e-9) < 2e-2, "{} {}", off(0.0, 1.95e-9), off(0.0, 400e-9));
        assert!(swing(0.0, 20e-9) > 0.9 && swing(380e-9, 400e-9) < 0.01 && off(380e-9, 400e-9) < 1.5e-3, "{}", off(380e-9, 400e-9));
    }

    #[test]
    fn a_block_has_the_noise_its_touchstone_file_gives() {
        // an amplifier: 1, 2, 3, 4 GHz, and noise parameters at 1 and 3 GHz
        let rows = |g: f64| format!("{g} 0.3 {} {} {} 0.05 60 0.4 {}\n", 170.0 - 15.0 * g, 6.0 / g, 110.0 - 20.0 * g, -20.0 - 10.0 * g);
        let file = format!("# GHz S MA R 50\n{}{}{}{}1 0.95 0.35 160 0.12\n3 1.4 0.45 -170 0.1\n", rows(1.0), rows(2.0), rows(3.0), rows(4.0));
        let net = |rs: f64, load: &str| format!("noise of a block\nV1 s 0 dc 0 ac 1\nRs s a {rs}\nYLIN1 a 0 b 0 file=\"file.s2p\"\n{load}\n.noise v(b) v1 lin 1 1g 1g\n.noise v(b) v1 lin 1 3g 3g\n");
        let k = 1.380649e-23;
        // the noise factor from any source: F = Fmin + 4 rn |Gs - Gopt|^2 / ((1 - |Gs|^2) |1 + Gopt|^2) at 290 K,
        // whatever the load
        for (rs, load) in [(50.0, "Rl b 0 50"), (200.0, "Rl b 0 50"), (12.0, "Rl b 0 1k\nCl b 0 1p")] {
            let (t, _) = with_block(&format!("block{rs}"), &file, &net(rs, load));
            for (t, (fmin, mag, angle, rn)) in t.iter().zip([(0.95, 0.35, 160f64, 0.12), (1.4, 0.45, -170.0, 0.1)]) {
                let (gs, gopt) = ((rs - 50.0) / (rs + 50.0), num_complex::Complex64::from_polar(mag, angle.to_radians()));
                let f = 10f64.powf(fmin / 10.0) + 4.0 * rn * (gs - gopt).norm_sqr() / ((1.0 - gs * gs) * (1.0 + gopt).norm_sqr());
                let added = t.signal("onoise(ylin1:noise)").unwrap()[0] / (4.0 * k * 290.0 * rs * t.signal("gain2").unwrap()[0]);
                assert!((added / (f - 1.0) - 1.0).abs() < 1e-9, "{rs}: {added} {}", f - 1.0);
                let sum: f64 = t.names.iter().zip(&t.data).filter(|(n, _)| n.starts_with("onoise(")).map(|(_, d)| d[0]).sum();
                assert!((sum / t.signal("onoise").unwrap()[0] - 1.0).abs() < 1e-12);
            }
        }
        // the analysis between ports gives the parameters of the file back
        let (t, warnings) = with_block("blocksp", &file, "sp\nV1 a 0 portnum 1\nV2 b 0 portnum 2\nYLIN1 a 0 b 0 file=\"file.s2p\"\n.temp 16.85\n.sp lin 2 1g 3g 1\n");
        let i = t[0].names.iter().position(|n| n == "sopt").unwrap();
        let sopt = num_complex::Complex64::new(t[0].data[i][1], t[0].imag.as_ref().unwrap()[i][1]);
        assert!((t[0].signal("nfmin").unwrap()[1] - 1.4).abs() < 1e-9 && (t[0].signal("rn").unwrap()[1] - 5.0).abs() < 1e-9);
        assert!((sopt - num_complex::Complex64::from_polar(0.45, -170f64.to_radians())).norm() < 1e-9, "{sopt}");
        assert!(!warnings.iter().any(|w| w.contains("noise")), "{warnings:?}");
        // a file without them adds nothing; one with impossible ones is named
        let plain: String = file.lines().take(5).map(|l| format!("{l}\n")).collect();
        assert!(with_block("blockplain", &plain, &net(50.0, "Rl b 0 50")).0[0].signal("onoise(ylin1:noise)").is_none());
        let (_, warnings) = with_block("blockbad", &format!("{plain}1 6 0.35 160 0.02\n"), &net(50.0, "Rl b 0 50"));
        assert!(warnings.iter().any(|w| w.contains("noise parameters")), "{warnings:?}");
    }

    #[test]
    fn a_stage_and_its_touchstone_file_have_the_same_noise() {
        // a stage at 85 C, written with its noise parameters; the block in its place, at the same temperature
        let stage = "Vb b0 0 0.7\nRb b0 b 2k\nC1 a b 100p\nQ1 c b 0 0 qn\nVc c0 0 3\nLc c0 c 5n\nRc c0 c 400\nC2 c b2 2p\nR2 b2 0 1k\n.model qn npn is=1e-16 bf=120 rb=20 re=1 cje=0.3p cjc=0.1p tf=5p\n.temp 85\n";
        let (t, _) = simulate(&format!("stage\nV1 a 0 dc 0 portnum 1\nV2 b2 0 dc 0 portnum 2\n{stage}.sp lin 4 1g 4g 1\n"), &[], &ParseOptions::default()).unwrap();
        let file = t[0].meta["touchstone"].as_str().unwrap();
        let around = "V1 s 0 dc 0 ac 1\nRs s x 30\nLs x a 2n\nRl b2 0 200\nCl b2 0 1p\n.noise v(b2) v1 lin 4 1g 4g\n";
        let (whole, _) = simulate(&format!("whole\n{stage}{around}"), &[], &ParseOptions::default()).unwrap();
        let (block, _) = with_block("stage", file, &format!("block\nYLIN1 a 0 b2 0 file=\"file.s2p\"\n.temp 85\n{around}"));
        for k in 0..4 {
            for name in ["onoise", "gain2", "onoise(rs:thermal)"] {
                let (a, b) = (whole[0].signal(name).unwrap()[k], block[0].signal(name).unwrap()[k]);
                assert!((a / b - 1.0).abs() < 1e-8, "{name} {k}: {a} {b}");
            }
        }
    }

    #[test]
    fn s_parameters_round_trip_through_a_touchstone_file() {
        // third-order Butterworth low-pass, 1 GHz, 50 ohm
        let filter = "C1 a 0 3.1831p\nL1 a b 15.9155n\nC2 b 0 3.1831p\n";
        let sp = Request::Sp { ports: vec![("a".into(), "0".into()), ("b".into(), "0".into())], z0: 50.0, sweep: "lin".into(), points: 400, fstart: 10e6, fstop: 6e9, noise: false };
        let (t, _) = simulate(&format!("filter\n{filter}"), &[sp], &ParseOptions::default()).unwrap();
        let t = &t[0];
        assert_eq!(t.names, vec!["s11", "s12", "s21", "s22"]);
        let mag = |name: &str, k: usize| -> f64 {
            let i = t.names.iter().position(|n| n == name).unwrap();
            t.data[i][k].hypot(t.imag.as_ref().unwrap()[i][k])
        };
        // -3 dB at the cut-off, and no loss anywhere
        let k1 = t.sweep.iter().position(|f| (*f - 1e9).abs() < 8e6).unwrap();
        let f = t.sweep[k1] / 1e9;
        assert!((mag("s21", k1) - 1.0 / (1.0 + f.powi(6)).sqrt()).abs() < 2e-4, "{} at {f} GHz", mag("s21", k1));
        for k in [0, 50, 200, 399] {
            assert!((mag("s11", k).powi(2) + mag("s21", k).powi(2) - 1.0).abs() < 1e-9);
            assert!((mag("s21", k) - mag("s12", k)).abs() < 1e-12);
        }
        let dir = std::env::temp_dir().join(format!("electronsim-sp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("Filter.s2p");
        std::fs::write(&file, t.meta["touchstone"].as_str().unwrap()).unwrap();

        let around = |body: &str| format!("bench\nV1 in 0 dc 1 ac 1 pulse(0 1 0.2n 0.2n 0.2n 1 2)\nRs in a 50\n{body}Rl b 0 50\n");
        let lumped = around(filter);
        let block = around(&format!("YLIN1 a 0 b 0 file=\"{}\"\n", file.display()));
        let ac = Request::Ac { sweep: "lin".into(), points: 60, fstart: 50e6, fstop: 5e9 };
        let (ta, _) = simulate(&lumped, &[ac.clone()], &ParseOptions::default()).unwrap();
        let (tb, warn) = simulate(&block, &[ac], &ParseOptions::default()).unwrap();
        assert!(warn.is_empty(), "{warn:?}");
        let col = |t: &Table, name: &str| -> (Vec<f64>, Vec<f64>) {
            let i = t.names.iter().position(|n| n == name).unwrap();
            (t.data[i].clone(), t.imag.as_ref().map(|m| m[i].clone()).unwrap_or_default())
        };
        let ((ar, ai), (br, bi)) = (col(&ta[0], "v(b)"), col(&tb[0], "v(b)"));
        for k in 0..ar.len() {
            assert!((ar[k] - br[k]).hypot(ai[k] - bi[k]) < 2e-4, "AC at {} Hz: {} {} against {} {}", ta[0].sweep[k], br[k], bi[k], ar[k], ai[k]);
        }
        // the operating point comes from the fitted model, below the first frequency of the file
        let (oa, _) = simulate(&lumped, &[Request::Op], &ParseOptions::default()).unwrap();
        let (ob, _) = simulate(&block, &[Request::Op], &ParseOptions::default()).unwrap();
        assert!((oa[0].signal("v(b)").unwrap()[0] - 0.5).abs() < 1e-12);
        assert!((ob[0].signal("v(b)").unwrap()[0] - 0.5).abs() < 1e-3, "{}", ob[0].signal("v(b)").unwrap()[0]);
        // and so does the step response
        let tr = Request::Tran { tstep: 10e-12, tstop: 5e-9, tstart: 0.0, tmax: Some(10e-12), uic: false };
        let (xa, _) = simulate(&lumped, &[tr.clone()], &ParseOptions::default()).unwrap();
        let (xb, _) = simulate(&block, &[tr], &ParseOptions::default()).unwrap();
        let ya = xa[0].signal("v(b)").unwrap();
        let yb = xb[0].signal("v(b)").unwrap();
        let mut worst = 0.0f64;
        for (k, t) in xa[0].sweep.iter().enumerate() {
            let j = xb[0].sweep.partition_point(|x| x < t).clamp(1, xb[0].sweep.len() - 1);
            let f = (t - xb[0].sweep[j - 1]) / (xb[0].sweep[j] - xb[0].sweep[j - 1]);
            worst = worst.max((ya[k] - (yb[j - 1] + f * (yb[j] - yb[j - 1]))).abs());
        }
        assert!(worst < 5e-3, "step responses differ by {worst}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
