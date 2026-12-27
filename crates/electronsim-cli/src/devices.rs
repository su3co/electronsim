//! The devices a device string names.
//!
//! ```text
//! cpu           the CPU (the default)
//! cuda:N        an NVIDIA GPU through CUDA
//! vulkan:N      a GPU with double precision through Vulkan (AMD, NVIDIA, Intel)
//! metal:N       an Apple GPU through Metal
//! ```
//!
//! Which of them a build has depends on its features (`cuda`, `vulkan`,
//! `metal`); a string this build or this machine cannot serve is refused
//! with the string and the reason. The `electronsim` command and the Python
//! package both come here.

use anyhow::{Result, bail};
use electronsim_core::batch::Device;
use std::sync::Arc;

/// The device strings this build takes, in words: `cpu, cuda:N or vulkan:N`.
pub fn accepted() -> String {
    let mut forms = vec!["cpu"];
    if cfg!(feature = "cuda") {
        forms.push("cuda:N");
    }
    if cfg!(feature = "vulkan") {
        forms.push("vulkan:N");
    }
    if cfg!(feature = "metal") {
        forms.push("metal:N");
    }
    match forms.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} or {last}", rest.join(", ")),
        _ => "cpu only (it has no GPU support)".into(),
    }
}

/// Whether this build takes `vulkan:N` or `metal:N`. (Off Apple's platforms
/// there is no Metal, whatever the build: a `metal:N` there is answered as
/// a device the machine has not.)
#[cfg(any(feature = "vulkan", feature = "metal"))]
fn takes(api: electronsim_wgpu::Api) -> bool {
    match api {
        electronsim_wgpu::Api::Vulkan => cfg!(feature = "vulkan"),
        electronsim_wgpu::Api::Metal => cfg!(feature = "metal") || !cfg!(target_vendor = "apple"),
    }
}

/// The batch device a string names: none for the CPU, a GPU for `cuda:N`,
/// `vulkan:N` and `metal:N`. A GPU is opened at its first use and kept for
/// the batches that follow ([`release_gpus`] lets it go).
pub fn batch_device(name: Option<&str>) -> Result<Option<Arc<dyn Device>>> {
    let Some(s) = name else { return Ok(None) };
    match s.split(':').next().unwrap_or("") {
        "cpu" if s == "cpu" => Ok(None),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let index = electronsim_cuda::parse(s).ok_or_else(|| anyhow::anyhow!("device {s:?}: expected cuda:N"))?;
                Ok(Some(electronsim_cuda::Cuda::shared(index)?))
            }
            #[cfg(not(feature = "cuda"))]
            bail!("device {s:?}: this build of electronsim has no CUDA support; it takes {}", accepted())
        }
        kind @ ("vulkan" | "metal") => {
            #[cfg(any(feature = "vulkan", feature = "metal"))]
            if takes(if kind == "vulkan" { electronsim_wgpu::Api::Vulkan } else { electronsim_wgpu::Api::Metal }) {
                let (api, index) = electronsim_wgpu::Api::parse(s).ok_or_else(|| anyhow::anyhow!("device {s:?}: expected {kind}:N"))?;
                return Ok(Some(electronsim_wgpu::Gpu::shared(api, index)?));
            }
            bail!("device {s:?}: this build of electronsim has no {} support; it takes {}", if kind == "vulkan" { "Vulkan" } else { "Metal" }, accepted())
        }
        _ => bail!("unknown device {s:?}: use {}", accepted()),
    }
}

/// Let go of the GPUs this process keeps open between batches; the next
/// batch opens its GPU again. Returns how many were let go of.
pub fn release_gpus() -> usize {
    #[allow(unused_mut)]
    let mut n = 0;
    #[cfg(feature = "cuda")]
    {
        n += electronsim_cuda::release_devices();
    }
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    {
        n += electronsim_wgpu::release_devices();
    }
    n
}

/// The GPUs of this machine that this build can list, each as its device
/// string and its name. One that cannot be used says why in a note (a Vulkan
/// driver without double precision, an NVIDIA GPU older than the kernels'
/// target): it is refused when asked for.
pub fn gpu_list() -> Vec<String> {
    #[allow(unused_mut)]
    let mut d = vec![];
    #[cfg(feature = "cuda")]
    for g in electronsim_cuda::devices() {
        d.push(format!("{} {}{}", g.id(), g.name, if g.usable() { String::new() } else { format!(" (compute capability {}.{}: not used)", g.capability.0, g.capability.1) }));
    }
    #[cfg(any(feature = "vulkan", feature = "metal"))]
    for g in electronsim_wgpu::all_devices().into_iter().filter(|g| takes(g.api)) {
        d.push(format!("{} {}{}", g.id(), g.name, if g.usable() { "" } else { " (no double precision: not used)" }));
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refusal names the string that was typed and what this build takes.
    #[test]
    fn a_string_that_names_no_device_is_refused_by_name() {
        assert!(batch_device(None).unwrap().is_none());
        assert!(batch_device(Some("cpu")).unwrap().is_none());
        for bad in ["gpu", "", "cpu:0", "opencl:0", "cuda:x", "vulkan:x", "vulkan:-1", "metal:one"] {
            let e = batch_device(Some(bad)).err().unwrap_or_else(|| panic!("{bad:?} names no device")).to_string();
            assert!(e.contains(&format!("{bad:?}")), "{bad:?}: {e}");
            // what would be accepted: the form of the interface asked for, or the forms of this build
            let kind = bad.split(':').next().unwrap();
            let built = match kind {
                "cuda" => cfg!(feature = "cuda"),
                "vulkan" => cfg!(feature = "vulkan"),
                "metal" => cfg!(feature = "metal") || (cfg!(feature = "vulkan") && !cfg!(target_vendor = "apple")),
                _ => false,
            };
            if built {
                assert!(e.contains(&format!("expected {kind}:N")), "{bad:?}: {e}");
            } else {
                assert!(e.contains(&accepted()), "{bad:?}: {e}");
            }
        }
    }
}
