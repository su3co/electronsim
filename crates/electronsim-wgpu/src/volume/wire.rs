//! Bytes of a rectangular wire's DC matrices on this adapter, from the
//! count of [`electronsim_core::volume::wire`]: the fine-grid matrix is
//! never materialized.
use super::{VolumeDevice,VolumeMatrix,INDIRECT_BYTES};
use anyhow::Result;
use electronsim_core::volume::wire::wire_matrix;

impl VolumeDevice {
    /// Wire axes tag gate/end and silicon/outside nodes. Only the small
    /// coarse graph and one copy of each distinct fine patch are ordered.
    pub fn wire_dc_bytes(&self,axes:[&[u8];3],side:usize) -> Result<u64> {
        let mut persistent=0;
        let mut largest=0;
        for coupled in [false,true] {
            let (buffers,rows)=self.wire_matrix_bytes(axes,side,coupled)?;
            persistent+=buffers;
            largest=largest.max(rows);
        }
        Ok(persistent+8*largest as u64+12)
    }

    fn wire_matrix_bytes(&self,axes:[&[u8];3],side:usize,coupled:bool) -> Result<(u64,usize)> {
        let m=wire_matrix(axes,side,coupled,&|bytes|self.check_factor_bytes(bytes))?;
        let sizes=VolumeMatrix::sizes(self,m.rows,m.patches,m.fields,m.entries,m.index,m.factors,0,true)?;
        let resident=INDIRECT_BYTES+sizes.iter().map(|v|v.max(&16).next_multiple_of(16)).sum::<u64>();
        Ok((resident,m.rows))
    }
}
