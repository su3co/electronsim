//! Python extension module `electronsim._core`.

use electronsim_core::parse::ParseOptions;
use electronsim_core::run::{Request, Table};
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

fn err(e: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{e:#}"))
}

fn options(params: HashMap<String, f64>, seed: Option<u64>, base_dir: Option<String>, osdi: Vec<String>, added_title: bool) -> ParseOptions {
    ParseOptions { base_dir: base_dir.map(std::path::PathBuf::from), overrides: params.into_iter().map(|(k, v)| (k.to_ascii_lowercase(), v)).collect(), seed, osdi: osdi.into_iter().map(std::path::PathBuf::from).collect(), added_title }
}

/// The batch device a string names: none for the CPU, a GPU for `vulkan:N`.
fn batch_device(name: Option<&str>) -> anyhow::Result<Option<std::sync::Arc<dyn electronsim_core::batch::Device>>> {
    match name {
        None | Some("cpu") => Ok(None),
        Some(s) if s.starts_with("vulkan") || s.starts_with("metal") => {
            #[cfg(feature = "vulkan")]
            {
                let (api, index) = electronsim_wgpu::Api::parse(s).ok_or_else(|| anyhow::anyhow!("device {s:?}: expected vulkan:N"))?;
                Ok(Some(std::sync::Arc::new(electronsim_wgpu::Gpu::new(api, index)?)))
            }
            #[cfg(not(feature = "vulkan"))]
            {
                anyhow::bail!("this electronsim build has no GPU support: use the CPU")
            }
        }
        Some(s) => anyhow::bail!("unknown device {s:?}: use cpu or vulkan:N"),
    }
}

/// The devices of this machine: the CPU, and the GPUs this build can use
/// (one without double precision is listed with that note: it is refused).
fn device_list() -> Vec<String> {
    #[allow(unused_mut)]
    let mut d = vec!["cpu".to_string()];
    #[cfg(feature = "vulkan")]
    for g in electronsim_wgpu::all_devices() {
        d.push(format!("{} {}{}", g.id(), g.name, if g.double { "" } else { " (no double precision: not used)" }));
    }
    d
}

fn requests(json: &str) -> PyResult<Vec<Request>> {
    serde_json::from_str(json).map_err(|e| PyValueError::new_err(format!("bad analysis request: {e}")))
}

fn table_to_py<'py>(py: Python<'py>, t: Table) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("kind", &t.kind)?;
    d.set_item("sweep_name", &t.sweep_name)?;
    d.set_item("names", &t.names)?;
    d.set_item("meta", t.meta.to_string())?;
    let (ns, np) = (t.names.len(), t.sweep.len());
    d.set_item("sweep", t.sweep.into_pyarray(py))?;
    d.set_item("data", t.data.into_iter().flatten().collect::<Vec<f64>>().into_pyarray(py).reshape([ns, np])?)?;
    if let Some(im) = t.imag {
        d.set_item("imag", im.into_iter().flatten().collect::<Vec<f64>>().into_pyarray(py).reshape([ns, np])?)?;
    }
    Ok(d)
}

/// Run a netlist: its own analyses, or those of `requests` (JSON list).
/// Returns the tables (dicts) and the warnings of the parser and of the
/// analyses.
/// `added_title`: the first line of the text is a title the caller added
/// (the line numbers of messages then count the lines after it).
#[pyfunction]
#[pyo3(signature = (netlist, requests_json="[]", params=HashMap::new(), seed=None, base_dir=None, osdi=vec![], device=None, added_title=false))]
#[allow(clippy::too_many_arguments)]
fn simulate<'py>(py: Python<'py>, netlist: &str, requests_json: &str, params: HashMap<String, f64>, seed: Option<u64>, base_dir: Option<String>, osdi: Vec<String>, device: Option<&str>, added_title: bool) -> PyResult<(Bound<'py, PyList>, Vec<String>)> {
    let req = requests(requests_json)?;
    let o = options(params, seed, base_dir, osdi, added_title);
    let dev = batch_device(device).map_err(err)?;
    let (tables, warnings) = py.detach(|| electronsim_core::run::simulate_on(netlist, &req, &o, dev)).map_err(err)?;
    let out = PyList::empty(py);
    for t in tables {
        out.append(table_to_py(py, t)?)?;
    }
    Ok((out, warnings))
}

/// Monte Carlo: one analysis for `runs` samples of the statistical
/// parameters. Returns a dict with `data[signal, run, point]`.
#[pyfunction]
#[pyo3(signature = (netlist, request_json, runs, seed=1, signals=vec![], params=HashMap::new(), base_dir=None, osdi=vec![], device=None, added_title=false))]
#[allow(clippy::too_many_arguments)]
fn monte_carlo<'py>(py: Python<'py>, netlist: &str, request_json: &str, runs: usize, seed: u64, signals: Vec<String>, params: HashMap<String, f64>, base_dir: Option<String>, osdi: Vec<String>, device: Option<&str>, added_title: bool) -> PyResult<Bound<'py, PyDict>> {
    let req: Request = serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("bad analysis request: {e}")))?;
    let o = options(params, None, base_dir, osdi, added_title);
    let dev = batch_device(device).map_err(err)?;
    let b = py.detach(|| electronsim_core::run::monte_carlo_on(netlist, &req, runs, seed, &signals, &o, dev)).map_err(err)?;
    let d = PyDict::new(py);
    let (ns, np) = (b.names.len(), b.sweep.len());
    d.set_item("kind", &b.kind)?;
    d.set_item("sweep_name", &b.sweep_name)?;
    d.set_item("names", &b.names)?;
    d.set_item("sweep", b.sweep.into_pyarray(py))?;
    d.set_item("data", b.data.into_iter().flatten().flatten().collect::<Vec<f64>>().into_pyarray(py).reshape([ns, runs, np])?)?;
    if let Some(im) = b.imag {
        d.set_item("imag", im.into_iter().flatten().flatten().collect::<Vec<f64>>().into_pyarray(py).reshape([ns, runs, np])?)?;
    }
    d.set_item("failed", b.failed)?;
    Ok(d)
}

/// The devices of this machine: `cpu`, and the GPUs that can take batches
/// of frequency sweeps (`vulkan:N name`).
#[pyfunction]
fn devices() -> Vec<String> {
    device_list()
}

/// Check a netlist: the nodes, the devices and the warnings of the parser.
#[pyfunction]
#[pyo3(signature = (netlist, params=HashMap::new(), base_dir=None, osdi=vec![], added_title=false))]
fn inspect(netlist: &str, params: HashMap<String, f64>, base_dir: Option<String>, osdi: Vec<String>, added_title: bool) -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let c = electronsim_core::parse::parse_with(netlist, &options(params, None, base_dir, osdi, added_title)).map_err(err)?;
    Ok((c.nodes, c.devices.iter().map(|d| d.name.clone()).collect(), c.warnings))
}

/// The modules of an OSDI library (compact models compiled from Verilog-A),
/// as JSON: name, terminals, nodes, parameters and operating-point variables.
#[pyfunction]
fn osdi_modules(path: &str) -> PyResult<String> {
    let lib = electronsim_core::osdi::load(std::path::Path::new(path)).map_err(err)?;
    Ok(electronsim_core::osdi::describe(&lib).to_string())
}

/// Read a Touchstone file: the frequencies (Hz), the matrices as a flat
/// complex array of shape (frequencies, n, n), the number of ports, the
/// reference resistance and the noise parameters, a tuple `(frequency,
/// minimum noise figure in dB, real and imaginary part of the best source,
/// noise resistance)` per point.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn read_touchstone<'py>(py: Python<'py>, path: &str) -> PyResult<(Bound<'py, numpy::PyArray1<f64>>, Bound<'py, numpy::PyArray3<num_complex::Complex64>>, usize, f64, Vec<[f64; 5]>)> {
    let net = electronsim_core::touchstone::Network::read(std::path::Path::new(path)).map_err(err)?;
    let (nf, n) = (net.freqs.len(), net.n);
    let flat: Vec<num_complex::Complex64> = net.s.into_iter().flatten().collect();
    let noise = net.noise.iter().map(|p| [p.f, p.nfmin, p.sopt.re, p.sopt.im, p.rn]).collect();
    Ok((net.freqs.into_pyarray(py), flat.into_pyarray(py).reshape([nf, n, n])?, n, net.z0, noise))
}

/// The text of a Touchstone file for the matrices `s[frequency, i, j]`,
/// with noise parameters as `read_touchstone` gives them.
#[pyfunction]
#[pyo3(signature = (freqs, s, z0=50.0, comment="", noise=vec![]))]
fn touchstone_text(freqs: Vec<f64>, s: numpy::PyReadonlyArray3<num_complex::Complex64>, z0: f64, comment: &str, noise: Vec<[f64; 5]>) -> PyResult<String> {
    let a = s.as_array();
    let (nf, n, n2) = a.dim();
    if n != n2 || nf != freqs.len() {
        return Err(PyValueError::new_err(format!("the S-parameters have the shape ({nf}, {n}, {n2}); they need one square matrix per frequency ({} frequencies)", freqs.len())));
    }
    let noise = noise.into_iter().map(|[f, nfmin, re, im, rn]| electronsim_core::touchstone::NoisePoint { f, nfmin, sopt: num_complex::Complex64::new(re, im), rn }).collect();
    let mats = (0..nf).map(|k| (0..n * n).map(|e| a[[k, e / n, e % n]]).collect()).collect();
    Ok(electronsim_core::touchstone::Network { n, z0, freqs, s: mats, noise }.to_text(comment))
}

/// The `electronsim` command with these arguments; returns its exit status.
#[pyfunction]
fn command(py: Python<'_>, args: Vec<String>) -> i32 {
    py.detach(|| electronsim_cli::run_command(&args))
}

/// Device simulation (`electronsim.device`): a specification as JSON, the
/// bias points with the current of every contact back as JSON.
#[pyfunction]
fn device_run(py: Python<'_>, spec_json: &str) -> PyResult<String> {
    py.detach(|| electronsim_device::spec::run_json(spec_json)).map_err(err)
}

/// Lowest orbital states of an explicitly supplied conduction band.
#[pyfunction(signature=(axes,band,silicon,bounds,masses,states,interface_valleys=false))]
fn device_confined_states(py:Python<'_>, axes:[Vec<f64>;3], band:Vec<f64>, silicon:Vec<bool>, bounds:[[f64;2];3], masses:[f64;3], states:usize, interface_valleys:bool) -> PyResult<String> {
    py.detach(||{
        use electronsim_device::device::Cell;
        let cells=silicon.into_iter().map(|si|if si {Cell::Silicon} else {Cell::Insulator(3.9)}).collect::<Vec<_>>();
        let mut solution=electronsim_device::orbitals::solve(axes.each_ref().map(Vec::as_slice),&cells,bounds,&band,masses,states)?;
        if interface_valleys {
            electronsim_device::orbitals::ValleyInterface::new(axes[0].len(),&axes[1],bounds[1])?.resolve(&mut solution);
        }
        Ok(serde_json::to_string(&solution)?)
    }).map_err(err)
}

#[cfg(feature="vulkan")]
#[pyfunction]
fn device_volume_bytes(py:Python<'_>, spec_json:&str) -> PyResult<u64> {
    py.detach(||electronsim_device::spec::planned_device_bytes(&serde_json::from_str(spec_json)?)).map_err(err)
}

#[pyfunction]
fn device_figures(samples: &str, threshold: f64, window: [f64;2]) -> PyResult<String> {
    let curve: Vec<electronsim_device::metrics::Sample> = serde_json::from_str(samples).map_err(|e| err(e.into()))?;
    serde_json::to_string(&electronsim_device::metrics::extract(&curve, threshold, window).map_err(|e| err(e.into()))?).map_err(|e| err(e.into()))
}

#[pyfunction]
fn device_temperature_sweep(py: Python<'_>, spec: &str, temperatures: Vec<f64>, threshold: f64, window: [f64;2], high_vds: Option<f64>) -> PyResult<String> {
    let spec = serde_json::from_str(spec).map_err(|e| err(e.into()))?;
    let table = py.detach(|| electronsim_device::metrics::temperature_sweep(&spec,&temperatures,threshold,window,high_vds)).map_err(|e| err(e.into()))?;
    serde_json::to_string(&table).map_err(|e| err(e.into()))
}

#[pyfunction]
fn device_extract_ekv(py:Python<'_>, curves:&str, settings:&str) -> PyResult<String> {
    py.detach(|| -> anyhow::Result<_> {
        let curves:Vec<electronsim_device::extract::Curve> = serde_json::from_str(curves)?;
        let fit = electronsim_device::extract::extract(&curves,&serde_json::from_str(settings)?)?;
        Ok(serde_json::to_string(&fit)?)
    }).map_err(err)
}

#[pyfunction]
fn device_calibrate(py:Python<'_>, data:&str) -> PyResult<String> {
    py.detach(|| -> anyhow::Result<_> {
        Ok(electronsim_device::calibrate::calibrate(&serde_json::from_str(data)?)?.to_string())
    }).map_err(err)
}

#[pyfunction(signature=(section,t,volts,frequencies,noise,fields="false"))]
fn device_grid_spectrum(py:Python<'_>,section:&str,t:f64,volts:Vec<[f64;4]>,frequencies:Vec<f64>,noise:&str,fields:&str) -> PyResult<String> {
    py.detach(|| -> anyhow::Result<_> {
        Ok(serde_json::to_string(&electronsim_device::calibrate::spectra_with_fields(&serde_json::from_str(section)?,t,&volts,&frequencies,serde_json::from_str(noise)?,&serde_json::from_str(fields)?)?)?)
    }).map_err(err)
}

#[pyfunction]
fn device_grid_current(py:Python<'_>, section:&str, temperature:f64, volts:Vec<[f64;4]>) -> PyResult<Vec<f64>> {
    py.detach(|| electronsim_device::calibrate::currents(&serde_json::from_str(section)?,temperature,&volts)).map_err(err)
}

#[pyfunction]
fn device_evaluate_ekv(py:Python<'_>, card:&str, t:f64, volts:Vec<[f64;4]>) -> PyResult<String> {
    py.detach(|| -> anyhow::Result<_> {
        let card:electronsim_core::models::cryo_ekv::Card = serde_json::from_str(card)?;
        card.validate()?;
        let points = volts.into_iter().map(|v| -> anyhow::Result<_> {
            let op=card.evaluate(t,v)?;
            let (white,flicker)=card.drain_noise(t,v,&op);
            let mut point=serde_json::to_value(op)?;
            point["white_drain_noise"]=serde_json::json!(white);
            point["flicker_drain_noise_1hz"]=serde_json::json!(flicker);
            Ok(point)
        }).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(serde_json::to_string(&points)?)
    }).map_err(err)
}

#[pyfunction]
fn characterize_batch(py:Python<'_>, jobs:&str, osdi:Vec<String>, threads:usize) -> PyResult<String> {
    let opts = options(HashMap::new(),None,None,osdi,false);
    py.detach(|| electronsim_core::characterize::run(jobs,&opts,threads)).map_err(err)
}

/// Heat and current in a network of conductors (`electronsim.thermoelectric`):
/// the network as JSON, its steady state, transient and modulated response back.
#[pyfunction]
fn thermoelectric_run(py: Python<'_>, network_json: &str) -> PyResult<String> {
    py.detach(|| electronsim_device::thermoelectric::run_json(network_json)).map_err(err)
}

/// Doped silicon as a thermoelectric material: carrier densities, mobility,
/// conductivity and the diffusive Seebeck coefficient against temperature.
#[pyfunction]
fn thermoelectric_silicon(py: Python<'_>, doped_json: &str) -> PyResult<String> {
    py.detach(|| electronsim_device::thermoelectric::silicon_json(doped_json)).map_err(err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(thermoelectric_run, m)?)?;
    m.add_function(wrap_pyfunction!(thermoelectric_silicon, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(characterize_batch, m)?)?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(devices, m)?)?;
    m.add_function(wrap_pyfunction!(osdi_modules, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(read_touchstone, m)?)?;
    m.add_function(wrap_pyfunction!(touchstone_text, m)?)?;
    m.add_function(wrap_pyfunction!(command, m)?)?;
    m.add_function(wrap_pyfunction!(device_figures, m)?)?;
    m.add_function(wrap_pyfunction!(device_temperature_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(device_extract_ekv, m)?)?;
    m.add_function(wrap_pyfunction!(device_evaluate_ekv, m)?)?;
    m.add_function(wrap_pyfunction!(device_calibrate, m)?)?;
    m.add_function(wrap_pyfunction!(device_grid_current, m)?)?;
    m.add_function(wrap_pyfunction!(device_grid_spectrum,m)?)?;
    #[cfg(feature="vulkan")]
    m.add_function(wrap_pyfunction!(device_volume_bytes,m)?)?;
    m.add_function(wrap_pyfunction!(device_confined_states,m)?)?;
    m.add_function(wrap_pyfunction!(device_run, m)?)?;
    Ok(())
}
