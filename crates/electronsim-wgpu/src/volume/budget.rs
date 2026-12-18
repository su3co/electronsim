//! Automatic selection accounts for every live matrix, including a later
//! Gummel or capacitance solve. Readbacks are synchronous, so only the
//! largest one contributes to the peak.
use anyhow::{Result,ensure};
use std::sync::{Arc,Mutex};

pub struct VolumeBudget {
    total:u64, binding:u64, live:Mutex<Vec<(u64,u64)>>,
}

pub(super) struct Reservation {budget:Arc<VolumeBudget>,bytes:(u64,u64)}

impl VolumeBudget {
    pub fn new(total:u64,binding:u64) -> Arc<Self> {
        Arc::new(Self {total,binding,live:Mutex::new(vec![])})
    }

    pub(super) fn reserve(self:&Arc<Self>,sizes:&[u64],staging:u64) -> Result<Reservation> {
        let mut resident=super::INDIRECT_BYTES;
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

// These are the native targets on which wgpu's vulkan feature enables
// the Vulkan HAL. Other backends can still build the volume library.
#[cfg(not(any(windows,target_os="linux",target_os="android",target_os="freebsd")))]
pub(super) fn available(_: &wgpu::Adapter) -> Option<u64> {None}

#[cfg(any(windows,target_os="linux",target_os="android",target_os="freebsd"))]
pub(super) fn available(adapter:&wgpu::Adapter) -> Option<u64> {
    use ash::vk;
    // The guard keeps the instance and its physical device alive. These
    // read-only queries use the handles supplied by the same instance.
    unsafe {
        let hal=adapter.as_hal::<wgpu::hal::api::Vulkan>()?;
        let shared=hal.shared_instance();
        let instance=shared.raw_instance();
        let device=hal.raw_physical_device();
        let budgeted=shared.instance_api_version()>=vk::API_VERSION_1_1
            && hal.physical_device_capabilities().supports_extension(ash::ext::memory_budget::NAME);
        let mut budget=vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let memory=if budgeted {
            let mut properties=vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            instance.get_physical_device_memory_properties2(device,&mut properties);
            properties.memory_properties
        } else {instance.get_physical_device_memory_properties(device)};
        memory.memory_heaps_as_slice().iter().enumerate()
            .filter(|(_,h)|h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|(i,h)|if budgeted {
                // Leave headroom for the driver and competing submissions.
                budget.heap_budget[i].min(h.size).saturating_sub(budget.heap_usage[i])/4*3
            } else {h.size/4}).max()
    }
}
