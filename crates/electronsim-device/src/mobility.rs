//! Low-field mobility in (100) Si. Mobilities and fields passed to the solver
//! are in cm²/(V s) and V/cm. The scattering calculations below use SI.
use crate::material::{EPS0, KB, Q};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MobilityModel { Constant, Bulk, #[default] Surface }

pub(crate) const HBAR: f64 = 1.054_571_817e-34;
pub(crate) const M0: f64 = 9.109_383_713_9e-31;

/// Reciprocal mobility of a carrier in silicon away from its surfaces: the
/// lattice, ionized dopants and the other carriers by Klaassen (1992),
/// Solid-State Electronics 35, 953 and 961, and neutral dopants by Sclar.
/// Ionized donors and acceptors scatter electrons and holes with different
/// strength, all carriers screen, and electrons scatter holes.
///
/// Klaassen's model holds near and above room temperature and lets the
/// scattering of a metal grow without limit on cooling. Its ratio T/300 K
/// stands for the energy of the carriers. Here it is the ratio of
/// `hypot(3 k T, E_F)`, with the Fermi energy of the density at hand, to the
/// same at 300 K: nothing changes at 300 K, and a degenerate gas keeps its
/// mobility down to zero temperature. Carriers that move in a band tail spread
/// over its width once k T is less, and the width then stands for k T.
#[derive(Clone, Copy, Default)]
pub(crate) struct Scattering {
    c: usize,
    kt: f64,
    room: f64,
    lattice: f64,
    neutral: f64,
}

// Phosphorus for donors, boron for acceptors: largest and smallest mobility,
// reference density, exponent; the exponent of the lattice.
const LARGEST: [f64; 2] = [1414.0, 470.5];
const SMALLEST: [f64; 2] = [68.5, 44.9];
const REFERENCE: [f64; 2] = [9.20e16, 2.23e17];
const EXPONENT: [f64; 2] = [0.711, 0.719];
const LATTICE: [f64; 2] = [2.285, 2.247];
// Masses of the scattering, and those of the density of states when cold.
const MASS: [f64; 2] = [1.0, 1.258];
const STATES: [f64; 2] = [1.062, 0.59];
// Where the ratio of the two strengths is smallest at 300 K, and that value.
// The fit turns negative on cooling, partial waves of a screened centre do
// not: the ratio is held at this value from there on.
const WEAKEST: [(f64, f64); 2] = [(0.3246, 0.0981), (0.2891, 0.0799)];

/// Dopants above 1e20 cm^-3 scatter as clusters of larger charge.
fn clustered(kind: usize, n: f64) -> f64 {
    let (c, reference) = [(0.21, 4e20), (0.5, 7.2e20)][kind];
    n * (1.0 + n * n / (c * n * n + reference * reference))
}

/// The strength of a repelling centre over that of an attracting one.
fn repelling(c: usize, p: f64, e: f64) -> f64 {
    let (least, value) = WEAKEST[c];
    let p = p.max(least);
    let x = e / MASS[c];
    (1.0 - 0.89233 / (0.41372 + p * x.powf(0.28227)).powf(0.19778)
        + 0.005978 / (p * x.powf(-0.72169)).powf(1.80618)).max(value)
}

/// The mobility that carriers of the other kind leave over that the same
/// density of dopants would. The fifth constant is -0.8552: the points of
/// Fig. 5 of Klaassen (1991), SISDEP 4, lie within 4 % of the formula with it
/// and 20 % away with the -0.01552 found in some manuals.
/// `ratio` is the mass of the carrier over that of the others.
fn moving(ratio: f64, p: f64) -> f64 {
    let x = p.powf(0.6478);
    (0.7643 * x + 2.2999 + 6.5502 * ratio) / (x + 2.3670 - 0.8552 * ratio)
}

impl Scattering {
    /// `tail` is the width (eV) of the band tail the carriers move in.
    pub fn new(c: usize, t: f64, eps: f64, tail: f64) -> Self {
        let kt = (KB * t).max(tail);
        let mass = [0.26, 0.39][c];
        // Erginsoy (1950), Phys. Rev. 79, 1013, with the dependence on the
        // energy of Sclar (1956), Phys. Rev. 104, 1559, as Eqs. (2.11)-(2.13)
        // of Li (1977), NBS Special Publication 400-33.
        let bohr = 4.0*PI*(100.0*eps)*HBAR.powi(2)/(mass*M0*Q*Q);
        let bound = 1.136e-19 / Q * mass * (EPS0 / eps).powi(2);
        let x = (kt / bound).sqrt();
        Self {
            c,
            kt,
            room: (KB * 300.0).max(tail),
            lattice: (t / 300.0).powf(LATTICE[c]) / LARGEST[c],
            neutral: 20.0 * 1e2 * bohr * HBAR / Q / (0.82 * (2.0 * x + 1.0 / x) / 3.0),
        }
    }

    /// The energy of carriers of a kind over what it is at 300 K.
    fn energy(&self, c: usize, density: f64) -> f64 {
        let ef = HBAR * HBAR * (3.0 * PI * PI * 1e6 * density).cbrt().powi(2) / (2.0 * STATES[c] * M0 * Q);
        (3.0 * self.kt).hypot(ef) / (3.0 * self.room).hypot(ef)
    }

    /// Among ionized donors and acceptors, `neutral` dopants that hold their
    /// carrier, and free electrons and holes (all per cm^3).
    pub fn rate(&self, ionized: [f64; 2], neutral: f64, free: [f64; 2]) -> f64 {
        let (c, o) = (self.c, 1 - self.c);
        let rate = self.lattice + self.neutral * neutral;
        let dopants = [0, 1].map(|k| clustered(k, ionized[k]));
        let centres = dopants[0] + dopants[1] + free[o];
        if centres <= 0.0 { return rate; }
        let e = self.energy(c, free[c]);
        let screening = 3.828 / 1.36e20 / MASS[c] / e
            * (free[c] / e + if free[o] > 0.0 { free[o] / self.energy(o, free[o]) } else { 0.0 });
        // Between Brooks-Herring and Conwell-Weisskopf.
        let p = 1.0 / (2.459 / 3.97e13 * centres.cbrt().powi(2) / (e * e) + screening);
        let mut effective = dopants[c];
        if dopants[o] > 0.0 { effective += repelling(c, p, e) * dopants[o]; }
        if free[o] > 0.0 { effective += free[o] / moving(MASS[c] / MASS[o], p); }
        let (most, least) = (LARGEST[c], SMALLEST[c]);
        let bare = most * most / (most - least) * e.powf(3.0 * EXPONENT[c] - 1.5);
        let screened = most * least / (most - least) / e.sqrt();
        rate + effective / (bare * centres * (REFERENCE[c] / centres).powf(EXPONENT[c]) + screened * (free[0] + free[1]))
    }
}

/// The dopants of a point whose ionized share varies with bias, and the
/// scattering among them of the carrier an inversion layer holds.
#[derive(Clone, Copy, Default)]
pub(crate) struct Host {
    minority: Scattering,
    dopants: [f64; 2],
    isolated: [f64; 2],
    floor: f64,
}

impl Host {
    /// `isolated`: how much of the level of a lone dopant is left at the
    /// density of each kind, 0 from the metal-insulator transition on.
    pub fn new(among: &[Scattering; 2], dopants: [f64; 2], isolated: [f64; 2], floor: f64) -> Self {
        Self { minority: among[usize::from(dopants[0] > dopants[1])], dopants, isolated, floor }
    }

    /// Ionized donors and acceptors, and the weight of the neutral ones, at
    /// an ionized share of all dopants. The dopants in the minority hold no
    /// carrier as long as others are left to take it.
    fn split(&self, share: f64) -> ([f64; 2], f64) {
        let major = usize::from(self.dopants[1] >= self.dopants[0]);
        let ionized = share * (self.dopants[0] + self.dopants[1]);
        let mut ion = [0.0; 2];
        ion[1 - major] = self.dopants[1 - major].min(ionized);
        ion[major] = (ionized - ion[1 - major]).clamp(0.0, self.dopants[major]);
        (ion, (0..2).map(|k| self.isolated[k] * (self.dopants[k] - ion[k])).sum())
    }

    /// Both carriers where the charge of the dopants is that of the carriers.
    pub fn neutral_rates(&self, among: &[Scattering; 2], share: f64) -> [f64; 2] {
        let (ion, neutral) = self.split(share);
        let free = [(ion[0] - ion[1]).max(0.0), (ion[1] - ion[0]).max(0.0)];
        among.each_ref().map(|s| s.rate(ion, neutral, free).max(self.floor))
    }

    /// The carrier of an inversion layer at its density.
    pub fn inversion_rate(&self, share: f64, density: f64) -> f64 {
        let (ion, neutral) = self.split(share);
        let mut free = [0.0; 2];
        free[self.minority.c] = density;
        self.minority.rate(ion, neutral, free).max(self.floor)
    }
}

/// Reciprocal surface acoustic-phonon and roughness mobility. Lombardi et
/// al. (1988), IEEE TCAD 7, 1164–1171, Eq. (1) adds rates, Eq. (7)
/// gives the acoustic term, and Sec. II.C gives the roughness law:
/// mu_ac = B/E + C N^lambda/(T E^(1/3)), mu_sr = delta/E².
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
/// Born transport integral for a zero-thickness carrier sheet.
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

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 11.7 * EPS0;

    #[test]
    fn an_undoped_host_scatters_only_from_the_lattice() {
        let rate = Scattering::new(0, 300., EPS, 0.).rate([0.; 2], 0., [0.; 2]);
        assert_eq!(rate, 1. / 1414.);
        for (c, mobility) in [(0, 6891.3), (1, 2233.4)] {
            let cooled = 1. / Scattering::new(c, 150., EPS, 0.).rate([0.; 2], 0., [0.; 2]);
            assert!((cooled / mobility - 1.).abs() < 1e-4, "{c}: {cooled}");
        }
        // Carriers of one kind alone do not slow each other down.
        assert_eq!(Scattering::new(0, 300., EPS, 0.).rate([0.; 2], 0., [1e18, 0.]), rate);
    }

    #[test]
    fn the_strengths_of_the_centres_follow_their_calculated_points() {
        // Klaassen (1991), Fig. 5, 300 K, mass ratio one: P, F and P, G.
        for (p, f) in [(0.1, 4.96), (0.3, 4.62), (1., 3.99), (10., 1.98), (100., 1.10), (1000., 0.84)] {
            assert!((moving(1., p) / f - 1.).abs() < 0.10, "F({p}) = {}", moving(1., p));
        }
        for (p, g) in [(0.33, 0.102), (1., 0.156), (8., 0.38), (200., 0.68)] {
            assert!((repelling(0, p, 1.) / g - 1.).abs() < 0.15, "G({p}) = {}", repelling(0, p, 1.));
        }
        // Continuous where it is held, and above zero at every energy.
        for c in 0..2 {
            let least = WEAKEST[c];
            assert!((repelling(c, 1.001 * least.0, 1.) / least.1 - 1.).abs() < 1e-3);
            for e in [1e-3, 0.01, 0.1, 0.5, 1., 2.] {
                for k in -40..=40 {
                    let g = repelling(c, 10f64.powf(0.1 * k as f64), e);
                    assert!((least.1..1.).contains(&g), "G = {g} at 1e{} and {e}", 0.1 * k as f64);
                }
            }
        }
    }

    #[test]
    fn room_temperature_mobilities_are_those_of_the_published_equations() {
        // Klaassen's equations with F as in `moving`, evaluated apart from
        // this code: carrier, donors and acceptors, electrons and holes,
        // mobility. Without screening the fourth is 834.
        for (c, ionized, free, mobility) in [
            (0, [1e18, 0.], [1e18, 0.], 276.961), (0, [0., 1e18], [0., 1e18], 329.782),
            (0, [0., 1e17], [1e19, 0.], 1344.240), (0, [0., 1e18], [1e19, 0.], 993.232),
            (0, [1e17, 3e17], [0., 2e17], 442.088), (1, [0., 1e18], [0., 1e18], 152.879),
            (1, [1e18, 0.], [1e18, 0.], 194.603), (1, [1e18, 0.], [0., 1e19], 386.409),
        ] {
            let found = 1. / Scattering::new(c, 300., EPS, 0.).rate(ionized, 0., free);
            assert!((found / mobility - 1.).abs() < 1e-5, "{c} {ionized:?} {free:?}: {found} {mobility}");
        }
    }

    #[test]
    fn crowded_dopants_scatter_as_charged_clusters() {
        // The charge of Klaassen's clusters: 1 + 1/(c + (N_ref/N)^2).
        for (kind, n, charge) in [(0, 4e20, 1.8264), (1, 7.2e20, 1.6667), (0, 1e19, 1.0006), (1, 1e19, 1.0002)] {
            assert!((clustered(kind, n) / n - charge).abs() < 1e-4, "{kind} {n}: {}", clustered(kind, n) / n);
        }
    }

    #[test]
    fn acceptors_and_holes_scatter_electrons_with_their_own_strength() {
        let s = Scattering::new(0, 300., EPS, 0.);
        let impurity = |ion, free| 1. / (s.rate(ion, 0., free) - s.lattice);
        let (majority, minority) = (impurity([1e18, 0.], [1e18, 0.]), impurity([0., 1e18], [0., 1e18]));
        let (repelled, alone) = (impurity([0., 1e18], [1e18, 0.]), impurity([0., 1e18], [1e10, 0.]));
        assert!(repelled > 2. * majority, "{majority} {repelled}");
        assert!(minority > 1.1 * majority && minority < repelled, "{majority} {minority} {repelled}");
        // More electrons screen the acceptors.
        assert!(repelled > alone);
        assert!(impurity([0., 1e18], [1e19, 0.]) > 2. * impurity([0., 1e18], [1e17, 0.]));
        // Neutral dopants add their own rate.
        assert!(s.rate([0.; 2], 1e18, [0.; 2]) > 1.1 * s.lattice);
    }

    #[test]
    fn a_band_tail_sets_the_energy_of_cold_dilute_carriers() {
        let rate = |t, tail, n| Scattering::new(0, t, EPS, tail).rate([0., 5e17], 0., [n, 0.]);
        // As mobile at 1 K as at 4.2 K, and as in a sharp band at the
        // temperature the width stands for.
        assert!((rate(1., 0.0035, 1e12) / rate(4.2, 0.0035, 1e12) - 1.).abs() < 1e-3);
        let warm = 0.0035 / KB;
        let lattice = |t: f64| (t / 300.).powf(LATTICE[0]) / LARGEST[0];
        assert!(((rate(1., 0.0035, 1e12) - lattice(1.)) / (rate(warm, 0., 1e12) - lattice(warm)) - 1.).abs() < 1e-9);
        // Not in a warm band, nor for a metal.
        assert_eq!(rate(77., 0.0035, 1e12), rate(77., 0., 1e12));
        assert!((rate(4.2, 0.0035, 1e20) / rate(4.2, 0., 1e20) - 1.).abs() < 0.03);
    }

    #[test]
    fn the_ionized_share_goes_to_the_dopants_that_can_hold_a_carrier() {
        let among = [0, 1].map(|c| Scattering::new(c, 300., EPS, 0.));
        let host = Host::new(&among, [1e17, 2e16], [1., 1.], 0.);
        for (share, donors, acceptors, neutral) in [(1., 1e17, 2e16, 0.), (0.5, 4e16, 2e16, 6e16), (0.1, 0., 1.2e16, 1.08e17)] {
            let (ion, rest) = host.split(share);
            for (value, want) in [(ion[0], donors), (ion[1], acceptors), (rest, neutral)] {
                assert!((value - want).abs() < 1e3, "{share}: {value} {want}");
            }
        }
        let direct = among.map(|s| s.rate([4e16, 2e16], 6e16, [2e16, 0.]));
        for (a, b) in host.neutral_rates(&among, 0.5).into_iter().zip(direct) { assert!((a / b - 1.).abs() < 1e-9); }
        // The electrons of a layer under a p-type surface.
        let host = Host::new(&among, [0., 1e17], [1., 1.], 0.);
        assert_eq!(host.inversion_rate(1., 1e18), among[0].rate([0., 1e17], 0., [1e18, 0.]));
    }
}
