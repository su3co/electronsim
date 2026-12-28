//! # electronsim-core
//!
//! A SPICE circuit simulator: netlists, device models, the analyses and the
//! batched engine.

pub mod analysis;
pub mod batch;
pub mod behav;
mod block;
mod line;
pub mod circuit;
pub mod characterize;
pub mod dual;
pub mod engine;
pub mod expr;
mod frequency;
pub mod kept;
pub mod measure;
pub mod models;
pub mod osdi;
pub mod parse;
pub mod delayed;
pub mod rational;
pub mod run;
pub mod sparse;
pub mod step;
pub mod touchstone;
pub mod volume;

/// Version of the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod periodic;
mod periodic_grid;
pub mod harmonic;
pub mod conversion;
mod driven_noise;
pub mod transient_noise;
