//! Silicon as a function of temperature, and the physical models of a run.

use crate::stats::Statistics;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// The elementary charge (C).
pub const Q: f64 = 1.602_176_634e-19;
/// Boltzmann's constant (eV/K).
pub const KB: f64 = 8.617_333_262e-5;
/// The permittivity of vacuum (F/cm).
pub const EPS0: f64 = 8.854_187_812_8e-14;

/// The physical models of a run. Lengths in cm, energies in eV, densities
/// in cm^-3, mobilities in cm^2/(V s), times in s.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Physics {
    /// `fermi` (Fermi-Dirac, the default) or `boltzmann`.
    pub statistics: String,
    /// Dopants hold their carrier when the Fermi level is beyond their
    /// level (freeze-out). Off: every dopant is ionised.
    pub incomplete_ionization: bool,
    /// The level of a lone donor below the conduction band, of a lone
    /// acceptor above the valence band; the level moves to the band edge as
    /// the doping approaches the metallic density (`*_mott`), beyond which
    /// every dopant is ionised.
    pub donor_level: f64,
    pub acceptor_level: f64,
    pub donor_degeneracy: f64,
    pub acceptor_degeneracy: f64,
    pub donor_mott: f64,
    pub acceptor_mott: f64,
    /// The width of the exponential tail of states below each band edge
    /// (zero: no tail) and the number of its states (by default the states
    /// the band itself has within that width of its edge).
    pub tail_width: f64,
    pub tail_states: Option<f64>,
    /// Carriers in the tail conduct like those of the band (the default),
    /// or are held there and only count as charge.
    pub tail_mobile: bool,
    /// Overrides of the gap, the effective densities of states and the
    /// relative permittivity at the temperature of the run.
    pub band_gap: Option<f64>,
    pub nc: Option<f64>,
    pub nv: Option<f64>,
    pub permittivity: Option<f64>,
    pub quantum: bool,
    pub interface_traps: Option<crate::traps::InterfaceTraps>,
    pub mobility_model: crate::mobility::MobilityModel,
    /// Charged surface scatterers per square cm (ideal oxide by default).
    pub surface_scatterers: f64,
    pub electron_mobility: f64,
    pub hole_mobility: f64,
    /// The mobility falls with the electric field along the current so
    /// that the drift velocity saturates (by default at the saturation
    /// velocity of silicon at the temperature of the run).
    pub velocity_saturation: bool,
    /// Process multiplier on the silicon saturation velocities, preserving
    /// their temperature dependence when no absolute override is supplied.
    pub saturation_velocity_scale: f64,
    pub electron_saturation_velocity: Option<f64>,
    pub hole_saturation_velocity: Option<f64>,
    /// Recombination through traps at mid-gap (Shockley-Read-Hall), when
    /// both carriers are solved.
    pub recombination: bool,
    #[serde(skip_serializing_if="Option::is_none")]
    pub generation: Option<crate::generation::Generation>,
    pub electron_lifetime: f64,
    pub hole_lifetime: f64,
}

impl Default for Physics {
    fn default() -> Physics {
        Physics {
            statistics: "fermi".into(),
            incomplete_ionization: true,
            donor_level: 0.045,
            acceptor_level: 0.045,
            donor_degeneracy: 2.0,
            acceptor_degeneracy: 4.0,
            donor_mott: 3.74e18,
            acceptor_mott: 4.06e18,
            tail_width: 0.0,
            tail_states: None,
            tail_mobile: true,
            band_gap: None,
            nc: None,
            nv: None,
            permittivity: None,
            quantum: false,
            interface_traps: None,
            mobility_model: Default::default(),
            surface_scatterers: 0.0,
            electron_mobility: 400.0,
            hole_mobility: 150.0,
            velocity_saturation: true,
            saturation_velocity_scale: 1.,
            electron_saturation_velocity: None,
            hole_saturation_velocity: None,
            recombination: true,
            generation: None,
            electron_lifetime: 1e-7,
            hole_lifetime: 1e-7,
        }
    }
}

/// The gap of silicon (eV) at a temperature (K).
pub fn silicon_gap(t: f64) -> f64 {
    1.17 - 4.73e-4 * t * t / (t + 636.0)
}

/// The effective densities of states of the conduction and valence bands of
/// silicon (cm^-3): `2 (2 pi m k T / h^2)^3/2` with the density-of-states
/// masses, which grow from 1.062 and 0.59 electron masses at 4 K to 1.09
/// and 1.15 at 300 K.
pub fn silicon_states(t: f64) -> (f64, f64) {
    let u = t.min(300.0);
    let mn = 1.062 + 0.028 * u / 300.0;
    let mp = 0.59 + 0.56 * (1.0 - (-u / 120.0).exp()) / (1.0 - (-2.5f64).exp());
    let base = 2.509_4e19 * (t / 300.0).powf(1.5);
    (base * mn.powf(1.5), base * mp.powf(1.5))
}

/// The relative permittivity of silicon: 11.45 at 4 K, 11.7 at 300 K.
pub fn silicon_permittivity(t: f64) -> f64 {
    11.45 + 0.25 * t.min(300.0) / 300.0
}

/// The saturation velocity of electrons in silicon (cm/s).
pub fn silicon_saturation_velocity(t: f64) -> f64 {
    2.4e7 / (1.0 + 0.8 * (t / 600.0).exp())
}

/// Electrons or holes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carrier {
    Electron = 0,
    Hole = 1,
}

/// Silicon at the temperature of a run, with the models resolved.
#[derive(Clone, Debug)]
pub struct Material {
    pub t: f64,
    /// `kT/q` (V).
    pub vt: f64,
    pub gap: f64,
    /// The permittivity (F/cm).
    pub eps: f64,
    /// The logarithms of the effective densities of states, electrons then
    /// holes.
    pub ln_states: [f64; 2],
    /// The statistics of every carrier of a band (the charge), and of those
    /// that conduct.
    pub all: [Arc<Statistics>; 2],
    pub mobile: [Arc<Statistics>; 2],
    pub mobility: [f64; 2],
    /// Saturation velocities (zero: none).
    pub saturation: [f64; 2],
    pub lifetime: [f64; 2],
    pub physics: Physics,
}

impl Material {
    pub fn silicon(t: f64, physics: &Physics) -> Result<Material> {
        Self::at_temperature(t,physics,true)
    }

    pub(crate) fn at_temperature(t:f64, physics:&Physics, tabulate:bool) -> Result<Self> {
        if !(t.is_finite() && t > 0.0) {
            bail!("the temperature is {t} K: it must be above zero");
        }
        if !(physics.surface_scatterers >= 0.0 && physics.surface_scatterers.is_finite()) {
            bail!("surface_scatterers must be finite and nonnegative");
        }
        if let Some(traps) = physics.interface_traps { traps.validate()?; }
        if physics.mobility_model == crate::mobility::MobilityModel::Constant
            && [physics.electron_mobility, physics.hole_mobility].iter().any(|v| !v.is_finite() || *v <= 0.0) {
            bail!("constant mobilities must be finite and positive");
        }
        let kt = KB * t;
        let gap = physics.band_gap.unwrap_or_else(|| silicon_gap(t));
        let (nc, nv) = silicon_states(t);
        let (nc, nv) = (physics.nc.unwrap_or(nc), physics.nv.unwrap_or(nv));
        let band: Arc<Statistics> = match physics.statistics.as_str() {
            "fermi" => {
                static BAND: OnceLock<Arc<Statistics>> = OnceLock::new();
                BAND.get_or_init(|| Arc::new(Statistics::fermi().clone())).clone()
            }
            "boltzmann" => Arc::new(Statistics::boltzmann()),
            other => bail!("statistics {other:?}: use fermi or boltzmann"),
        };
        let mut all = [band.clone(), band.clone()];
        if physics.tail_width > 0.0 {
            if physics.statistics != "fermi" {
                bail!("a band tail needs Fermi-Dirac statistics");
            }
            for (k, states) in [nc, nv].into_iter().enumerate() {
                // by default the states the band has within the width of the tail: its effective density at kT = width
                let tail = physics.tail_states.unwrap_or(states * (physics.tail_width / kt).powf(1.5));
                all[k] = Arc::new(Statistics::tail(tail / states, physics.tail_width / kt, tabulate));
            }
        }
        let mobile = if physics.tail_mobile { all.clone() } else { [band.clone(), band] };
        let vn = physics.electron_saturation_velocity.unwrap_or_else(|| silicon_saturation_velocity(t));
        let vp = physics.hole_saturation_velocity.unwrap_or_else(|| 0.8 * silicon_saturation_velocity(t));
        let scale=physics.saturation_velocity_scale;
        if !(scale.is_finite() && scale>0.) {
            bail!("saturation_velocity_scale must be finite and positive");
        }
        let saturation = if physics.velocity_saturation { [scale*vn, scale*vp] } else { [0.0, 0.0] };
        Ok(Material {
            t,
            vt: kt,
            gap,
            eps: physics.permittivity.unwrap_or_else(|| silicon_permittivity(t)) * EPS0,
            ln_states: [nc.ln(), nv.ln()],
            all,
            mobile,
            mobility: [physics.electron_mobility, physics.hole_mobility],
            saturation,
            lifetime: [physics.electron_lifetime, physics.hole_lifetime],
            physics: physics.clone(),
        })
    }

    /// The level of a dopant in `kT`, at the doping `n` of its kind; `None`
    /// when every such dopant is ionised.
    pub fn level(&self, carrier: Carrier, n: f64) -> Option<f64> {
        let p = &self.physics;
        if !p.incomplete_ionization || n <= 0.0 {
            return None;
        }
        let (lone, mott) = match carrier {
            Carrier::Electron => (p.donor_level, p.donor_mott),
            Carrier::Hole => (p.acceptor_level, p.acceptor_mott),
        };
        let e = lone * (1.0 - (n / mott).cbrt());
        (e > 0.0).then_some(e / self.vt)
    }

    /// How much of the level of a lone dopant is left at the doping `n` of
    /// its kind: 1 for a lone dopant, 0 from the metal-insulator transition on.
    pub fn isolated(&self, carrier: Carrier, n: f64) -> f64 {
        let mott = [self.physics.donor_mott, self.physics.acceptor_mott][carrier as usize];
        (1.0 - (n / mott).cbrt()).max(0.0)
    }

    /// The width (eV) of the band tail the carriers move in, or zero.
    pub fn mobile_tail(&self) -> f64 {
        if self.physics.tail_mobile { self.physics.tail_width } else { 0.0 }
    }

    /// The logarithm of the degeneracy of a dopant level.
    pub fn ln_degeneracy(&self, carrier: Carrier) -> f64 {
        match carrier {
            Carrier::Electron => self.physics.donor_degeneracy.ln(),
            Carrier::Hole => self.physics.acceptor_degeneracy.ln(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silicon_at_room_temperature() {
        let m = Material::silicon(300.0, &Physics::default()).unwrap();
        assert!((m.gap - 1.1245).abs() < 1e-3);
        assert!((m.ln_states[0].exp() / 2.86e19 - 1.0).abs() < 0.01 && (m.ln_states[1].exp() / 3.10e19 - 1.0).abs() < 0.01);
        assert!((m.vt - 0.025852).abs() < 1e-5);
        // a lone donor 45 meV deep; none above the metallic density
        assert!((m.level(Carrier::Electron, 1e14).unwrap() * m.vt - 0.045).abs() < 2e-3);
        assert!(m.level(Carrier::Electron, 1e19).is_none());
    }
}
