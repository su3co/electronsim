//! Low-field mobility in (100) Si. Mobilities and fields passed to the solver
//! are in cm²/(V s) and V/cm. The scattering calculations below use SI.
use crate::material::{KB, Q};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MobilityModel { Constant, Bulk, #[default] Surface }

pub(crate) const HBAR: f64 = 1.054_571_817e-34;
pub(crate) const M0: f64 = 9.109_383_713_9e-31;

/// Reciprocal mobility of homogeneous doped silicon. Freeze-out transfers
/// scatterers from the Coulomb to the neutral term. The characteristic
/// metallic Fermi energy is evaluated for the neutral doped host.
pub(crate) fn bulk_rate(c: usize, t: f64, eps: f64, ion: f64, neutral: f64, majority: f64) -> f64 {
    let mass = [0.26, 0.39][c] * M0;
    let eps = 100.0 * eps;
    // Low-doping silicon lattice limits of the Philips unified model
    // (Klaassen, 1992, Solid-State Electronics 35, 953 and 961).
    let lattice = (t / 300.0).powf([2.285, 2.247][c]) / [1417.0, 470.5][c];
    let bohr = 4.0 * PI * eps * HBAR.powi(2) / (mass * Q * Q);
    // Erginsoy (1950), Phys. Rev. 79, 1013: 1/tau = 20 N0 a_B hbar / m.
    let neutral_rate = 20.0 * neutral * 1e6 * bohr * HBAR / Q;
    let mut rate = neutral_rate;
    if ion > 0.0 {
        // Conwell & Weisskopf (1950), Phys. Rev. 77, 388: transport cross
        // section of Rutherford scattering cut off at half the impurity spacing.
        // In metallic material evaluate at the Fermi surface. The single-energy interpolation between 3 kT and
        // E_F is an approximation to energy averaging.
        let ef = HBAR.powi(2) * (3.0 * PI * PI * majority * 1e6).powf(2.0 / 3.0) / (2.0 * [1.062, 0.59][c] * M0);
        let energy = (3.0 * KB * Q * t).hypot(ef);
        let impact = Q * Q / (8.0 * PI * eps * energy);
        let cutoff = 0.5 / (ion * 1e6).cbrt();
        let cross = 2.0 * PI * impact * impact * (cutoff / impact).powi(2).ln_1p();
        rate += ion * 1e6 * (2.0 * energy * mass).sqrt() * cross / Q;
    }
    lattice + 1e-4 * rate
}

/// Reciprocal surface acoustic-phonon and roughness mobility. Lombardi et
/// al. (1988), IEEE TCAD 7, 1164–1171, CVT acoustic and roughness equations:
/// mu_ac = B/E + C N^lambda/(T E^(1/3)), mu_sr = delta/E².
/// The low-temperature addition of inverse scattering mobilities follows
/// Arora & Gildenblat (1987), restated by Beall et al. (2026), Eq. (2.1).
/// N is the chemical impurity concentration. The second term in mu_ac
/// grows on cooling, leaving elastic roughness and Coulomb scattering.
pub(crate) fn surface_rate(c: usize, field: f64, acoustic: f64) -> f64 {
    if field <= 0.0 { return 0.0; }
    let b = [4.75e7, 9.93e6][c];
    let delta = [5.82e14, 2.05e14][c];
    field / (b + acoustic * field.cbrt().powi(2)) + field * field / delta
}

pub(crate) fn acoustic_coefficient(c: usize, doping: f64, t: f64) -> f64 {
    [1.74e5, 8.84e5][c] * doping.powf([0.125, 0.0317][c]) / t
}

/// A sheet of singly charged defects at a Si/SiO2 interface. Screened 2-D
/// Born transport integral of Stern & Howard (1967), Phys. Rev. 163, 816.
/// The thermal or Fermi wave vector sets the momentum transfer. Finite-T
/// screening follows dn_s/dE_F of the constant two-dimensional DOS.
pub(crate) fn coulomb_rate(c: usize, t: f64, dielectric: f64, depth: f64, defects: f64, sheet: f64) -> f64 {
    if defects == 0.0 { return 0.0; }
    let mass = [0.19, 0.49][c] * M0;
    let valleys = [2.0, 1.0][c];
    let dos = valleys * mass / (PI * HBAR * HBAR);
    let kt = KB * Q * t;
    let ef = sheet * 1e4 / dos;
    let k = (2.0 * mass * kt.hypot(ef)).sqrt() / HBAR;
    let strength = Q * Q / (200.0 * dielectric);
    let screen = strength * dos * -(-ef / kt).exp_m1();
    let mut sum = 0.0;
    for j in 0..16 {
        let s = (PI * (j as f64 + 0.5) / 32.0).sin();
        let transfer = 2.0 * k * s;
        let potential = strength * (-transfer * depth * 0.01).exp() / (transfer + screen);
        sum += 2.0 * s * s * potential * potential;
    }
    1e-4 * defects * 1e4 * mass * mass * sum / (16.0 * Q * HBAR.powi(3))
}
