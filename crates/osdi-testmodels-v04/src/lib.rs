//! The two models of `osdi-testmodels`, as a library that says it is OSDI
//! 0.4: its descriptors carry the fields that version added (left empty)
//! and the library exports their size, which is how a simulator steps
//! through them.
#![allow(non_upper_case_globals, clippy::missing_safety_doc, clippy::too_many_arguments)]

/// The version of the interface: 0.4.
const MINOR: u32 = 4;
include!("../../osdi-testmodels/src/models.rs");

/// How far apart the descriptors are: a library of version 0.4 says it.
#[unsafe(no_mangle)]
pub static OSDI_DESCRIPTOR_SIZE: u32 = size_of::<Slot<ADDED>>() as u32;

