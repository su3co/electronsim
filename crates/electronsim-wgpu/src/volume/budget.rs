//! What an adapter can give an automatic run: the allowance itself is
//! [`electronsim_core::volume::VolumeBudget`].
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
