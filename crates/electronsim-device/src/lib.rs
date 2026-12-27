//! # electronsim-device
//!
//! Semiconductor device simulation: electrostatics and drift-diffusion
//! transport on the cross-section of a device, from room temperature down
//! to millikelvin in double precision.
//!
//! Cold silicon is where device simulators stop: at 4 K the thermal voltage
//! is 0.36 mV, carrier densities span thousands of decades and the usual
//! arithmetic needs 80 or 128 bit numbers to get anywhere. Here every
//! density is a logarithm ([`stats`]), every flux a logarithm and a factor
//! of order one ([`solve`]), and a transfer curve at 100 mK costs what it
//! costs at 300 K.
//!
//! The physics of the cold: Fermi-Dirac statistics, dopants that freeze out
//! (and do not above the Mott density), band tails (which set the
//! subthreshold swing below about 40 K), velocity saturation,
//! impurity and surface mobility, interface states, optional normal
//! inversion subbands and Shockley-Read-Hall recombination ([`material::Physics`]).
//!
//! A simulation is a structure, a temperature and bias points:
//! [`spec::run`], or [`spec::run_json`] from and to JSON. Lengths are in cm,
//! densities in cm^-3, potentials in volts.

pub mod calibrate;
pub mod device;
pub mod dual;
pub mod extract;
pub mod generation;
pub mod gpu;
pub mod material;
pub mod mobility;
pub mod solve;
pub mod spec;
pub mod stats;
pub mod thermoelectric;
pub mod traps;
mod quantum;
pub mod metrics;
pub mod orbitals;
