//! Compact models written by hand against the OSDI interface.
//!
//! Compact models normally reach a simulator as OSDI libraries compiled
//! from Verilog-A. These are written directly against the interface, so
//! that a simulator's loader can be tested with nothing but a Rust
//! toolchain, and so that the same library can be loaded into ngspice to
//! compare the two simulators on it. The first two keep to equations that
//! SPICE's built-in devices also have, which gives a second reference:
//!
//! * `es_diode`: a junction diode with series resistance (an internal node
//!   that the model collapses when the resistance is zero), diffusion and
//!   junction charge, `pnjlim` limiting, shot, flicker and thermal noise;
//! * `es_mos`: a square-law MOSFET of either polarity (an integer
//!   parameter) with constant gate overlap capacitances and channel noise;
//! * `es_rc` and `es_rc_m`: a resistor beside a capacitor, with what
//!   published models and their compilers do at the edges of the interface
//!   (a parameter of its own named `M` or `m` beside `$mfactor`, a noise
//!   density with a sign, instance parameters given on the model line, a
//!   charge at zero voltage). Their results have closed forms.
//!
//! The library says it is OSDI 0.3, the version every simulator with OSDI
//! reads (the crate `osdi-testmodels-v04` is the same library saying 0.4).
//! The interface is declared here on its own, from the specification, so
//! that it does not depend on the simulator under test.
#![allow(non_upper_case_globals, clippy::missing_safety_doc, clippy::too_many_arguments)]

/// The version of the interface: 0.3.
const MINOR: u32 = 3;
include!("models.rs");
