//! The GPU a volume solve runs on: a Vulkan adapter (`vulkan:N`, feature
//! `vulkan`, the device of `electronsim-wgpu`) or an NVIDIA GPU through
//! CUDA (`cuda:N`, feature `cuda`, the device of `electronsim-cuda`). Both
//! run the same plan with the same kernels in double precision;
//! [`VolumeDevice`] and [`VolumeMatrix`] are whichever the device string
//! names. An Apple GPU (`metal:N`) has no double precision and is refused
//! by every build, with that reason.
use anyhow::{Result,bail};

/// The device strings this build takes, in words.
pub fn accepted() -> &'static str {
    match (cfg!(feature="cuda"),cfg!(feature="vulkan")) {
        (true,true)=>"auto, cpu, cuda:N or vulkan:N",
        (true,false)=>"auto, cpu or cuda:N",
        (false,true)=>"auto, cpu or vulkan:N",
        (false,false)=>"auto or cpu (it has no GPU volume solve)",
    }
}

/// The back end a device string names (`vulkan:0` gives `vulkan`; the name
/// alone is its first device), if it has that form.
fn kind(name:&str) -> Option<&str> {
    let (kind,index)=name.split_once(':').unwrap_or((name,"0"));
    (matches!(kind,"vulkan"|"cuda"|"metal") && !index.is_empty() && index.bytes().all(|b|b.is_ascii_digit())).then_some(kind)
}

/// Whether a device string names a GPU this build can run a volume solve on.
pub fn names_gpu(name:&str) -> bool {
    matches!(kind(name),Some("vulkan") if cfg!(feature="vulkan")) || matches!(kind(name),Some("cuda") if cfg!(feature="cuda"))
}

/// Refuse a device string this build cannot use, naming it and the reason.
pub fn check(name:&str) -> Result<()> {
    if name=="auto" || name=="cpu" || names_gpu(name) {return Ok(());}
    match kind(name) {
        Some("metal")=>bail!("device {name:?}: the volume solve needs double precision on the GPU, which Metal does not have; this build takes {}",accepted()),
        Some("vulkan")=>bail!("device {name:?}: this build of electronsim has no Vulkan volume solve; it takes {}",accepted()),
        Some("cuda")=>bail!("device {name:?}: this build of electronsim has no CUDA volume solve; it takes {}",accepted()),
        _=>bail!("unknown device {name:?}: this build takes {}",accepted()),
    }
}

#[cfg(feature="gpu")]
pub use backend::{VolumeBudget,VolumeDevice,VolumeMatrix};

#[cfg(feature="gpu")]
mod backend {
    use super::*;
    use electronsim_core::sparse::Pattern;
    pub use electronsim_core::volume::VolumeBudget;
    use std::{collections::BTreeMap,sync::Arc};

    #[cfg(feature="vulkan")]
    use electronsim_wgpu::volume as vulkan;
    #[cfg(feature="cuda")]
    use electronsim_cuda::volume as cuda;

    /// An open GPU of either back end.
    pub enum VolumeDevice {
        #[cfg(feature="vulkan")]
        Vulkan(Arc<vulkan::VolumeDevice>),
        #[cfg(feature="cuda")]
        Cuda(Arc<cuda::VolumeDevice>),
    }

    /// The factors and work space of one matrix on a [`VolumeDevice`].
    pub enum VolumeMatrix {
        #[cfg(feature="vulkan")]
        Vulkan(Box<vulkan::VolumeMatrix>),
        #[cfg(feature="cuda")]
        Cuda(Box<cuda::VolumeMatrix>),
    }

    // The same call on whichever back end the value is of.
    macro_rules! each {
        ($value:expr, $x:ident => $call:expr) => {
            match $value {
                #[cfg(feature="vulkan")]
                Self::Vulkan($x)=>$call,
                #[cfg(feature="cuda")]
                Self::Cuda($x)=>$call,
            }
        };
    }

    impl VolumeDevice {
        /// The device an automatic volume solve of `rows` rows takes: the
        /// first eligible CUDA device, else the first eligible Vulkan
        /// adapter; or why there is none.
        pub fn automatic_candidate(rows:usize) -> Result<String> {
            let mut reasons:Vec<String>=Vec::new();
            #[cfg(feature="cuda")]
            match cuda::VolumeDevice::automatic_candidate(rows) {
                Ok(id)=>return Ok(id),
                Err(e)=>reasons.push(e.to_string()),
            }
            #[cfg(feature="vulkan")]
            match vulkan::VolumeDevice::automatic_candidate(rows) {
                Ok(id)=>return Ok(id),
                Err(e)=>reasons.push(e.to_string()),
            }
            bail!("{}",reasons.join("; "))
        }

        /// Open the device a string names.
        pub fn open(name:&str) -> Result<Arc<Self>> {
            check(name)?;
            match kind(name) {
                #[cfg(feature="vulkan")]
                Some("vulkan")=>Ok(Arc::new(Self::Vulkan(vulkan::VolumeDevice::open(name)?))),
                #[cfg(feature="cuda")]
                Some("cuda")=>Ok(Arc::new(Self::Cuda(cuda::VolumeDevice::open(name)?))),
                _=>bail!("device {name:?} is not a GPU: a volume device is one of {}",accepted()),
            }
        }

        /// Share one allowance between all live matrices of an automatic run.
        pub fn automatic_budget(&self) -> Arc<VolumeBudget> {
            each!(self,d=>d.automatic_budget())
        }

        /// Bytes of a rectangular wire's DC matrices on this device.
        pub fn wire_dc_bytes(&self,axes:[&[u8];3],side:usize) -> Result<u64> {
            each!(self,d=>d.wire_dc_bytes(axes,side))
        }
    }

    impl VolumeMatrix {
        /// Bytes of the persistent buffers and of the largest readback.
        pub fn planned_grid_bytes(dev:&VolumeDevice,p:&Pattern,groups:Option<&[usize]>,xyz:Option<&[[u32;3]]>) -> Result<(u64,u64)> {
            match dev {
                #[cfg(feature="vulkan")]
                VolumeDevice::Vulkan(d)=>vulkan::VolumeMatrix::planned_grid_bytes(d,p,groups,xyz),
                #[cfg(feature="cuda")]
                VolumeDevice::Cuda(d)=>cuda::VolumeMatrix::planned_grid_bytes(d,p,groups,xyz),
            }
        }

        pub fn with_budget(dev:Arc<VolumeDevice>,p:&Pattern,groups:Option<&[usize]>,requested:usize,xyz:Option<&[[u32;3]]>,budget:Option<&Arc<VolumeBudget>>) -> Result<Self> {
            Ok(match &*dev {
                #[cfg(feature="vulkan")]
                VolumeDevice::Vulkan(d)=>Self::Vulkan(Box::new(vulkan::VolumeMatrix::with_budget(d.clone(),p,groups,requested,xyz,budget)?)),
                #[cfg(feature="cuda")]
                VolumeDevice::Cuda(d)=>Self::Cuda(Box::new(cuda::VolumeMatrix::with_budget(d.clone(),p,groups,requested,xyz,budget)?)),
            })
        }

        pub fn memory(&self) -> BTreeMap<String,u64> {each!(self,m=>m.memory())}
        pub fn fenced_submissions(&self) -> usize {each!(self,m=>m.fenced_submissions())}
        pub fn take_fenced_submissions(&self) -> usize {each!(self,m=>m.take_fenced_submissions())}
        pub fn factor(&self,values:&[f64]) -> Result<()> {each!(self,m=>m.factor(values))}
        pub fn solve(&self,rhs:&mut [f64]) -> Result<usize> {each!(self,m=>m.solve(rhs))}
        pub fn factor_solve_direct(&self,values:&[f64],rhs:&mut [f64]) -> Result<usize> {each!(self,m=>m.factor_solve_direct(values,rhs))}
        pub fn solve_many(&self,rhs:&mut [Vec<f64>]) -> Result<usize> {each!(self,m=>m.solve_many(rhs))}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_device_string_this_build_cannot_use_is_refused_by_name() {
        for name in ["auto","cpu"] {check(name).unwrap();}
        let metal=check("metal:0").unwrap_err().to_string();
        assert!(metal.contains("\"metal:0\"") && metal.contains("double precision") && metal.contains("cpu"),"{metal}");
        for (name,built) in [("vulkan:0",cfg!(feature="vulkan")),("cuda:1",cfg!(feature="cuda"))] {
            assert_eq!(names_gpu(name),built);
            match check(name) {
                Ok(())=>assert!(built),
                Err(e)=>{
                    let e=e.to_string();
                    assert!(!built && e.contains(name) && e.contains("this build") && e.contains("cpu"),"{e}");
                }
            }
        }
        assert_eq!(names_gpu("vulkan"),cfg!(feature="vulkan"));
        for name in ["gpu","vulkan:","cuda:x","cuda:-1","opencl:0","cpu:0",""] {
            let e=check(name).unwrap_err().to_string();
            assert!(e.contains(&format!("{name:?}")) && e.contains("cpu"),"{e}");
        }
    }
}
