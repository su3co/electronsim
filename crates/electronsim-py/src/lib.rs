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

fn options(params: HashMap<String, f64>, seed: Option<u64>, base_dir: Option<String>) -> ParseOptions {
    ParseOptions { base_dir: base_dir.map(std::path::PathBuf::from), overrides: params.into_iter().map(|(k, v)| (k.to_ascii_lowercase(), v)).collect(), seed }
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
/// Returns the tables (dicts) and the warnings of the parser.
#[pyfunction]
#[pyo3(signature = (netlist, requests_json="[]", params=HashMap::new(), seed=None, base_dir=None))]
fn simulate<'py>(py: Python<'py>, netlist: &str, requests_json: &str, params: HashMap<String, f64>, seed: Option<u64>, base_dir: Option<String>) -> PyResult<(Bound<'py, PyList>, Vec<String>)> {
    let req = requests(requests_json)?;
    let o = options(params, seed, base_dir);
    let (tables, warnings) = py.detach(|| electronsim_core::run::simulate(netlist, &req, &o)).map_err(err)?;
    let out = PyList::empty(py);
    for t in tables {
        out.append(table_to_py(py, t)?)?;
    }
    Ok((out, warnings))
}

/// Monte Carlo: one analysis for `runs` samples of the statistical
/// parameters. Returns a dict with `data[signal, run, point]`.
#[pyfunction]
#[pyo3(signature = (netlist, request_json, runs, seed=1, signals=vec![], params=HashMap::new(), base_dir=None))]
fn monte_carlo<'py>(py: Python<'py>, netlist: &str, request_json: &str, runs: usize, seed: u64, signals: Vec<String>, params: HashMap<String, f64>, base_dir: Option<String>) -> PyResult<Bound<'py, PyDict>> {
    let req: Request = serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(format!("bad analysis request: {e}")))?;
    let o = options(params, None, base_dir);
    let b = py.detach(|| electronsim_core::run::monte_carlo(netlist, &req, runs, seed, &signals, &o)).map_err(err)?;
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

/// Check a netlist: the nodes, the devices and the warnings of the parser.
#[pyfunction]
#[pyo3(signature = (netlist, params=HashMap::new(), base_dir=None))]
fn inspect(netlist: &str, params: HashMap<String, f64>, base_dir: Option<String>) -> PyResult<(Vec<String>, Vec<String>, Vec<String>)> {
    let c = electronsim_core::parse::parse_with(netlist, &options(params, None, base_dir)).map_err(err)?;
    Ok((c.nodes, c.devices.iter().map(|d| d.name.clone()).collect(), c.warnings))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(simulate, m)?)?;
    m.add_function(wrap_pyfunction!(monte_carlo, m)?)?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    Ok(())
}
