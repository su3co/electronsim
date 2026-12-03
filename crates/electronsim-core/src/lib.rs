//! # electronsim-core
//!
//! A SPICE circuit simulator: netlists, device models, the analyses and the
//! batched engine.

pub mod analysis;
pub mod behav;
pub mod circuit;
pub mod engine;
pub mod expr;
pub mod models;
pub mod parse;
pub mod run;
pub mod sparse;

/// Version of the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
