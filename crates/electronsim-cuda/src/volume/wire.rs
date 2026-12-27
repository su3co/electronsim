//! Bytes of a rectangular wire's DC matrices on this device, from the
//! count of [`electronsim_core::volume::wire`]: the fine-grid matrix is
//! never materialized.
use super::{Counts, VolumeDevice, VolumeMatrix, resident};
use anyhow::Result;
use electronsim_core::volume::wire::wire_matrix;

impl VolumeDevice {
    /// Wire axes tag gate/end and silicon/outside nodes. Only the small
    /// coarse graph and one copy of each distinct fine patch are ordered.
    pub fn wire_dc_bytes(&self, axes: [&[u8]; 3], side: usize) -> Result<u64> {
        let mut persistent = 0;
        for coupled in [false, true] {
            let m = wire_matrix(axes, side, coupled, &|bytes| self.check_factor_bytes(bytes))?;
            persistent += resident(&VolumeMatrix::sizes(self, &Counts { rows: m.rows, fields: m.fields, entries: m.entries, index: m.index, factors: m.factors, front_work: 0, iterative: true })?);
        }
        Ok(persistent)
    }
}
