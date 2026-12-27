//! Planning of the device simulator's volume solves on a GPU, for every
//! back end: the row order, the band and frontal layouts and the topology
//! words the kernels read ([`Layout`], [`front::Fronts`]), the count of a
//! wire's matrices without building them ([`wire`]) and the memory
//! allowance of an automatic run ([`VolumeBudget`]). Nothing here touches a
//! device: the Vulkan device (`electronsim-wgpu`) and the CUDA device
//! (`electronsim-cuda`) run the same plan with kernels of their own.
pub mod budget;
pub mod front;
pub mod pattern;
pub mod wire;
pub use budget::VolumeBudget;
pub use pattern::Layout;

/// Tiles the rows of a dot product are split in.
pub fn tiles(n:u64) -> u32 {n.div_ceil(256).min(512) as u32}
