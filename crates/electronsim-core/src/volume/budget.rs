//! Automatic selection accounts for every live matrix, including a later
//! Gummel or capacitance solve. Readbacks are synchronous, so only the
//! largest one contributes to the peak.
use anyhow::{Result,ensure};
use std::sync::{Arc,Mutex};

pub struct VolumeBudget {
    total:u64, binding:u64, live:Mutex<Vec<(u64,u64)>>,
}

/// The bytes one live matrix holds of a budget, returned when it is dropped.
pub struct Reservation {budget:Arc<VolumeBudget>,bytes:(u64,u64)}

impl VolumeBudget {
    pub fn new(total:u64,binding:u64) -> Arc<Self> {
        Arc::new(Self {total,binding,live:Mutex::new(vec![])})
    }

    /// Reserve the buffers of one matrix (`sizes`, and `overhead` bytes
    /// besides) and its largest readback.
    pub fn reserve(self:&Arc<Self>,sizes:&[u64],staging:u64,overhead:u64) -> Result<Reservation> {
        let mut resident=overhead;
        for &n in sizes {
            let bytes=n.max(16).next_multiple_of(16);
            ensure!(bytes<=self.binding,"buffer needs {bytes} bytes, binding limit is {}",self.binding);
            resident+=bytes;
        }
        let bytes=(resident,staging);
        let mut live=self.live.lock().unwrap();
        let total=resident+live.iter().map(|b|b.0).sum::<u64>()+live.iter().map(|b|b.1).fold(staging,u64::max);
        ensure!(total<=self.total,"solver buffers need {total} bytes, automatic memory budget is {}",self.total);
        live.push(bytes);
        Ok(Reservation {budget:self.clone(),bytes})
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut live=self.budget.live.lock().unwrap();
        let index=live.iter().position(|b|*b==self.bytes).unwrap();
        live.swap_remove(index);
    }
}
