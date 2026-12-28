//! Normal effective-mass Schrödinger equation on the silicon box mesh.
//! Bound inversion subbands have a two-dimensional density of states.
//! Electrons fill the subbands of all six valleys, holes those of the heavy band.
//! The unconfined background retains the three-dimensional bulk DOS above
//! the escape edge. A mobile band tail follows each subband, integrated
//! with the same Fermi occupation as the bulk tail.
use crate::device::{Device, Geometry};
use crate::material::{Material, Q};
use crate::mobility::{HBAR, M0};
use crate::solve::State;
use crate::stats::Statistics;
use anyhow::Result;
use faer::{Mat, Scale, Side};
use electronsim_core::kept::on_own_threads;
use rayon::prelude::*;

/// The ladders of subbands on Si(100), lowest first: the mass across the
/// interface, and the degeneracy times the density-of-states mass along it
/// (electron masses). Two conduction valleys have the longitudinal mass
/// across the interface and four the transverse one. The holes have the
/// heavy band alone.
fn ladders(c: usize) -> Vec<(f64, f64)> {
    let (long, trans) = (0.916f64, 0.19f64);
    if c == 0 { vec![(long, 2.0 * trans), (trans, 4.0 * (long * trans).sqrt())] } else { vec![(0.49, 0.49)] }
}

/// States per eV per cm² of the lowest ladder, with both spins.
pub(crate) fn subband_dos(c:usize) -> f64 { sheet_states(ladders(c)[0].1) }

fn sheet_states(mass: f64) -> f64 { mass * M0 * Q * 1e-4 / (std::f64::consts::PI * HBAR.powi(2)) }

pub(crate) struct Line {
    nodes: Vec<usize>,
    c: usize,
    width: Vec<f64>,
    held: Vec<bool>,
    double_wall: bool,
    /// Of the lowest ladder. In the others it is larger by the ratio of the masses.
    kinetic: Mat<f64>,
}

impl Line {
    pub(crate) fn build(device: &Device, geometry: &Geometry) -> Vec<Line> {
        let nx = device.nx();
        let mut silicon_below = vec![false; device.nodes()];
        for e in &geometry.edges {
            if e.b == e.a+nx && e.c_semi > 0.0 { silicon_below[e.a] = true; }
        }
        let mut lines = vec![];
        for surface in 0..device.nodes() {
            let Some((at, _, far, _)) = geometry.normal[surface] else { continue };
            if at != surface { continue; }
            let mut nodes = vec![surface];
            let mut i = surface;
            while let Some(next) = if far > surface { i.checked_add(nx) } else { i.checked_sub(nx) } {
                if next >= device.nodes() || !silicon_below[next.min(i)] { break; }
                nodes.push(next);
                i = next;
                if geometry.normal[next].is_some_and(|(s,_,_,_)| s == next) { break; }
            }
            let double_wall = i != surface && geometry.normal[i].is_some_and(|(s,_,_,_)| s == i);
            if nodes.len() < 3 || (double_wall && surface > i) { continue; }
            // Quantise the minority band of the substrate at this interface.
            let c = usize::from(device.donors[i] > device.acceptors[i]);
            let z: Vec<_> = nodes.iter().map(|n| (device.y[n / nx] - device.y[surface / nx]).abs()).collect();
            let mut faces = vec![0.0];
            faces.extend(z.windows(2).map(|p| (p[0] + p[1]) * 0.5));
            faces.push(*z.last().unwrap());
            let width: Vec<_> = faces.windows(2).map(|f| f[1] - f[0]).collect();
            let centre: Vec<_> = faces.windows(2).map(|f| 0.5 * (f[0] + f[1])).collect();
            let kappa = 1e4 * HBAR.powi(2) / (2.0 * ladders(c)[0].0 * M0 * Q);
            let n = nodes.len();
            let mut kinetic = Mat::zeros(n, n);
            kinetic[(0, 0)] = kappa / (centre[0] * width[0]);
            if double_wall { kinetic[(n-1,n-1)] += kappa / ((z[n-1]-centre[n-1])*width[n-1]); }
            for j in 1..n {
                let link = kappa / (centre[j] - centre[j-1]);
                kinetic[(j,j)] += link / width[j];
                kinetic[(j-1,j-1)] += link / width[j-1];
                kinetic[(j,j-1)] = -link / (width[j] * width[j-1]).sqrt();
            }
            let held = nodes.iter().map(|i| device.contacts.iter().any(|terminal| terminal.nodes.contains(i))).collect();
            lines.push(Line { nodes, c, width, held, double_wall, kinetic });
        }
        lines
    }

    fn shifts(&self, m: &Material, state: &State) -> Result<Vec<f64>> {
        let c = self.c;
        let n = self.nodes.len();
        let sign = if c == 0 { 1.0 } else { -1.0 };
        let offset = if c == 0 { 0.0 } else { m.gap };
        let band: Vec<f64> = self.nodes.iter().map(|&i| offset - sign * state.psi[i]).collect();
        let escape = if self.double_wall { f64::INFINITY } else { band[n - 1] };
        if band[0] >= escape { return Ok(vec![0.0; n]); }
        let st = &m.mobile[c];
        let mobile_tail = m.physics.tail_mobile && m.physics.tail_width > 0.0;
        let log_sum = |a: f64, b: f64| {
            if a == f64::NEG_INFINITY && b == a { a } else { a.max(b) + (-(a - b).abs()).exp().ln_1p() }
        };
        let log_subband = |eta: f64| {
            let free = if eta < -32.0 || m.physics.statistics == "boltzmann" { eta }
                else { (eta.max(0.0) + (-eta.abs()).exp().ln_1p()).ln() };
            if !mobile_tail { return free; }
            // Remove the parabolic-band states to recover the tabulated
            // occupied tail. The default tail count scales as W/kT for a
            // two-dimensional DOS and (W/kT)^(3/2) for the bulk.
            let all = st.eval(eta).0;
            let band = Statistics::fermi().eval(eta).0;
            if band >= all { return free; }
            let tail = all + (-(band - all).exp_m1()).ln() - 0.5 * (m.physics.tail_width / m.vt).ln();
            log_sum(free, tail)
        };
        let mut result = vec![0.0; n];
        // The energy, the states per eV and cm² and the logarithm of the wave function of every bound subband.
        let mut subbands = vec![];
        let ladders = ladders(c);
        for &(across, along) in &ladders {
            let mut h = &self.kinetic * Scale(ladders[0].0 / across);
            for j in 0..n { h[(j,j)] += band[j]; }
            let ev = h.self_adjoint_eigen(Side::Lower).map_err(|e| anyhow::anyhow!("normal eigensolver: {e:?}"))?;
            for k in 0..n {
                let energy = ev.S()[k];
                if energy >= escape { break; }
                let mut log_u: Vec<f64> = (0..n).map(|j| ev.U()[(j,k)].abs().ln()).collect();
                // A dense eigensolver resolves tiny components only to absolute
                // precision. Reconstruct the evanescent tail as log ratios by
                // inward recurrence from the reflecting back boundary.
                let turning = band.iter().rposition(|&v| v <= energy).unwrap_or(0);
                let mut ratio = 0.0;
                for j in (turning+1..n).rev() {
                    let next = if j+1 < n { h[(j+1,j)] * ratio } else { 0.0 };
                    ratio = -h[(j,j-1)] / (h[(j,j)] - energy + next);
                    log_u[j] = ratio.abs().ln();
                }
                for j in turning+1..n { log_u[j] += log_u[j-1]; }
                subbands.push((energy, sheet_states(along), log_u));
            }
        }
        for (j, &i) in self.nodes.iter().enumerate().take(if self.double_wall { n } else { n - 1 }) {
            if self.held[j] { continue; }
            let fermi = -sign * state.phi[c][i];
            let eta = (fermi - band[j]) / m.vt;
            let above = (fermi - escape) / m.vt;
            let mut log_n = if self.double_wall { f64::NEG_INFINITY } else { m.ln_states[c] + st.eval(eta.min(above)).0 };
            for (e, states, log_u) in &subbands {
                let eta2 = (fermi - e) / m.vt;
                // Integral of the 2-D Fermi DOS from e up to the escape
                // edge. In the Boltzmann tail take the difference in logs.
                let width = (escape - e) / m.vt;
                let ln_sheet = if self.double_wall { log_subband(eta2) } else if mobile_tail {
                    let upper = log_subband(eta2);
                    let lower = log_subband(above);
                    if lower >= upper { continue; }
                    upper + (-(lower - upper).exp_m1()).ln()
                } else if eta2 < -32.0 || m.physics.statistics == "boltzmann" {
                    eta2 + (-(-width).exp_m1()).ln()
                } else {
                    let soft = |x: f64| x.max(0.0) + (-x.abs()).exp().ln_1p();
                    (if above > 32.0 { width } else { soft(eta2) - soft(above) }).ln()
                };
                let term = (states * m.vt / self.width[j]).ln() + 2.0 * log_u[j] + ln_sheet;
                log_n = log_sum(log_n, term);
            }
            result[j] = m.vt * (eta - st.inverse(log_n - m.ln_states[c], eta));
        }
        Ok(result)
    }
}

pub(crate) fn correction(lines: &[Line], m: &Material, state: &State) -> Result<Vec<[f64; 2]>> {
    let shifts: Result<Vec<_>> = on_own_threads(|| lines.par_iter().map(|line| line.shifts(m, state)).collect());
    let mut values = vec![[0.0; 2]; state.psi.len()];
    for (line, change) in lines.iter().zip(shifts?) {
        for (&i, v) in line.nodes.iter().zip(change) { values[i][line.c] = v; }
    }
    Ok(values)
}

/// Static derivative of the equivalent shift. The spectral response is
/// dense along a normal line. It is independent between different lines.
pub(crate) struct Gradient {
    pub node: usize,
    pub carrier: usize,
    pub columns: Vec<(usize, f64)>,
}

pub(crate) fn gradients(lines: &[Line], m: &Material, state: &State, columns: &[[usize; 3]]) -> Result<Vec<Gradient>> {
    let h = (0.002 * m.vt).min(2e-6);
    let of_line = |line: &Line| -> Result<Vec<Gradient>> {
        let c = line.c;
        let mut trial = state.clone();
        let mut rows: Vec<_> = line.nodes.iter().map(|&node| Gradient { node, carrier: c, columns: vec![] }).collect();
        // phi affects only its own local subband occupation.
        for &i in &line.nodes { trial.phi[c][i] += h; }
        let plus = line.shifts(m, &trial)?;
        for &i in &line.nodes { trial.phi[c][i] -= 2.0 * h; }
        let minus = line.shifts(m, &trial)?;
        for (j, row) in rows.iter_mut().enumerate() {
            let col = columns[row.node][c + 1];
            row.columns.push((col, (plus[j] - minus[j]) / (2.0 * h)));
            trial.phi[c][row.node] = state.phi[c][row.node];
        }
        for &i in &line.nodes[..line.nodes.len()-1] {
            trial.psi[i] = state.psi[i] + h;
            let plus = line.shifts(m, &trial)?;
            trial.psi[i] = state.psi[i] - h;
            let minus = line.shifts(m, &trial)?;
            trial.psi[i] = state.psi[i];
            for (j, row) in rows.iter_mut().enumerate() { row.columns.push((columns[i][0], (plus[j] - minus[j]) / (2.0 * h))); }
        }
        // Use the escape edge as voltage origin. In this representation the
        // derivative to its absolute voltage is exactly minus all the others.
        let reference = columns[*line.nodes.last().unwrap()][0];
        for row in &mut rows {
            let sum: f64 = row.columns.iter().map(|&(_, v)| v).sum();
            row.columns.push((reference, -sum));
            row.columns.retain(|&(_, v)| v != 0.0);
        }
        rows.retain(|row| !row.columns.is_empty());
        Ok(rows)
    };
    let per_line: Result<Vec<_>> = on_own_threads(|| lines.par_iter().map(of_line).collect());
    Ok(per_line?.into_iter().flatten().collect())
}
