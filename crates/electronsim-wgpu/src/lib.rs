//! # electronsim-wgpu
//!
//! GPU device of electronsim for batches of small-signal systems
//! ([`electronsim_core::batch`]): a sweep over frequencies, and a Monte
//! Carlo batch of sweeps, is a set of systems `(G_s + j w_k C_s) x = b_s`
//! with one sparsity pattern, and one GPU thread per system replays the
//! recorded factorisation on it and refines its solution. The kernels run
//! through wgpu on
//!
//! * Vulkan (AMD through RADV, NVIDIA, Intel; device strings `vulkan:N`), in
//!   double precision, with one refinement on the GPU (`kernels.wgsl`);
//! * Metal (Apple GPUs; `metal:N`), which has no double precision: the
//!   kernels compute with pairs of f32 (`double_word.wgsl`), and the CPU
//!   refines the solutions to the accuracy of double precision and accepts
//!   none that does not reach it (`double_word.rs`).
//!
//! A dispatch is kept short (some drivers reset a GPU job that runs for
//! seconds and tell no one): the systems go in chunks sized from the
//! measured time of the chunk before, and every chunk is checked to have
//! run in full before its numbers are used.

use anyhow::{Context as _, Result, anyhow, bail};
use electronsim_core::batch::{Device, SmallSignal, check};
use electronsim_core::kept::{Kept, forked};
use electronsim_core::sparse::{Lu, Pattern};
use num_complex::Complex64;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod double_word;
pub mod volume;
pub use double_word::{Refinement, Solutions};

const KERNEL: &str = include_str!("kernels.wgsl");
const DOUBLE_WORD: &str = include_str!("double_word.wgsl");

/// Which wgpu backend a device string names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Api {
    Vulkan,
    Metal,
}

impl Api {
    fn backends(self) -> wgpu::Backends {
        match self {
            Api::Vulkan => wgpu::Backends::VULKAN,
            Api::Metal => wgpu::Backends::METAL,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Api::Vulkan => "vulkan",
            Api::Metal => "metal",
        }
    }
    /// Its name in a message.
    fn title(self) -> &'static str {
        match self {
            Api::Vulkan => "Vulkan",
            Api::Metal => "Metal",
        }
    }
    /// The APIs this build can use on this platform.
    pub fn available() -> Vec<Api> {
        let mut v = vec![Api::Vulkan];
        if cfg!(target_vendor = "apple") {
            v.push(Api::Metal);
        }
        v
    }
    /// The API a device string names (`vulkan`, `vulkan:1`, `metal:0`) and
    /// the device's number.
    pub fn parse(s: &str) -> Option<(Api, usize)> {
        let (name, n) = s.split_once(':').unwrap_or((s, "0"));
        let api = match name {
            "vulkan" => Api::Vulkan,
            "metal" => Api::Metal,
            _ => return None,
        };
        Some((api, n.parse().ok()?))
    }
}

/// What a device offers.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub api: Api,
    pub index: usize,
    pub name: String,
    /// "integrated GPU", "discrete GPU", "CPU", ...
    pub kind: String,
    /// Double precision in shaders.
    pub double: bool,
    max_buffer: u64,
    max_storage_buffers: u32,
    max_immediates: u32,
    max_workgroups: u32,
}

impl DeviceInfo {
    /// The device string (`vulkan:0`, `metal:0`).
    pub fn id(&self) -> String {
        format!("{}:{}", self.api.name(), self.index)
    }
    /// Whether the kernels run on it: in double precision, or on Metal,
    /// which has none, in pairs of f32.
    pub fn usable(&self) -> bool {
        self.double || self.api == Api::Metal
    }
}

/// What `list` gives for `api`, asked once and kept for the life of the process.
fn once_per_api<T: Clone>(kept: &Kept<(Api, T)>, api: Api, list: impl FnOnce() -> T) -> T {
    kept.with(|kept| {
        if let Some((_, l)) = kept.iter().find(|(a, _)| *a == api) {
            return l.clone();
        }
        let l = list();
        kept.push((api, l.clone()));
        l
    })
}

/// The adapters of the APIs asked for so far.
static ADAPTERS: Kept<(Api, Vec<wgpu::Adapter>)> = Kept::new();

/// The adapters of an API. The driver is asked once in the life of the
/// process, so a device string (`vulkan:0`) names the same GPU for as long
/// as the program runs. Asking again at every call made a new driver
/// instance each time, and NVIDIA's Vulkan driver for the GB10 (arm64,
/// driver 580) stops reporting its GPU after about a dozen of them in one
/// process: `vulkan:0` then named the next device, the software one.
/// A process forked from one that has asked is refused (see [`forked`]).
fn adapters(api: Api) -> Result<Vec<wgpu::Adapter>> {
    if !Api::available().contains(&api) {
        return Ok(vec![]);
    }
    if ADAPTERS.inherited() {
        bail!(forked(api.title()));
    }
    Ok(once_per_api(&ADAPTERS, api, || {
        // (a platform without the API's loader has no adapters: not an error)
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = api.backends();
        desc.flags = wgpu::InstanceFlags::empty().with_env();
        let inst = wgpu::Instance::new(desc);
        let list = pollster::block_on(inst.enumerate_adapters(api.backends()));
        let infos = list.iter().enumerate().map(|(i, a)| info_of(api, i, a)).collect();
        LISTED.lock().unwrap_or_else(|e| e.into_inner()).push((api, infos));
        list
    }))
}

/// What the adapters asked for so far are: plain data, which a process
/// forked from this one can still read.
static LISTED: Mutex<Vec<(Api, Vec<DeviceInfo>)>> = Mutex::new(Vec::new());

fn info_of(api: Api, index: usize, a: &wgpu::Adapter) -> DeviceInfo {
    let i = a.get_info();
    let l = a.limits();
    DeviceInfo {
        api,
        index,
        name: i.name.clone(),
        kind: match i.device_type {
            wgpu::DeviceType::IntegratedGpu => "integrated GPU",
            wgpu::DeviceType::DiscreteGpu => "discrete GPU",
            wgpu::DeviceType::VirtualGpu => "virtual GPU",
            wgpu::DeviceType::Cpu => "CPU",
            _ => "other",
        }
        .to_string(),
        double: a.features().contains(wgpu::Features::SHADER_F64),
        max_buffer: l.max_buffer_size.min(l.max_storage_buffer_binding_size),
        max_storage_buffers: l.max_storage_buffers_per_shader_stage,
        max_immediates: l.max_immediate_size,
        max_workgroups: l.max_compute_workgroups_per_dimension,
    }
}

/// The devices of one API, in the order `vulkan:N` / `metal:N` count them.
pub fn devices(api: Api) -> Vec<DeviceInfo> {
    // (in a forked process an error, and the list is the one of its parent)
    let _ = adapters(api);
    let listed = LISTED.lock().unwrap_or_else(|e| e.into_inner());
    listed.iter().find(|(a, _)| *a == api).map_or_else(Vec::new, |(_, infos)| infos.clone())
}

/// Every device of every API available here.
pub fn all_devices() -> Vec<DeviceInfo> {
    Api::available().into_iter().flat_map(devices).collect()
}

/// Invocations per workgroup of the kernel.
const THREADS: u32 = 64;
/// Operations of the first chunk of a batch; the size then follows the
/// measured rate, growing by at most a factor of 4 per chunk.
const WORK_FIRST: f64 = 2e8;
/// Updates of a factorisation beyond which a batch is left to the CPU: one
/// GPU thread replays the program of one system from end to end, and a long
/// one keeps it for seconds (half a million updates stalled both GPUs
/// tried).
pub const MAX_UPDATES: usize = 100_000;
/// Time one chunk should take at most.
const CHUNK_TARGET: Duration = Duration::from_millis(150);
/// Longest wait for one chunk before the device is declared hung.
const CHUNK_WAIT: Duration = Duration::from_secs(120);
/// Bytes of work space one chunk may take.
const WORK_BYTES: u64 = 1 << 30;
/// What `status` holds for a system the kernel has not touched.
const UNTOUCHED: u32 = u32::MAX;

/// The arithmetic of the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arithmetic {
    Double,
    /// Pairs of f32, with that function of `double_word.wgsl` for the exact product.
    DoubleWord(&'static str),
}

/// The kernels of a batch, built for a device.
enum Kernels {
    /// `kernels.wgsl`, in double precision.
    Double(wgpu::ComputePipeline),
    /// `double_word.wgsl`, in pairs of f32.
    DoubleWord { factor: wgpu::ComputePipeline, solve: wgpu::ComputePipeline },
}

/// One GPU.
pub struct Gpu {
    info: DeviceInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: Kernels,
    layout: wgpu::BindGroupLayout,
    error: Arc<Mutex<Option<String>>>,
    /// One batch at a time: the error slot is the device's.
    busy: Mutex<()>,
    /// The device has reported an error: it is not handed out again.
    spoiled: std::sync::atomic::AtomicBool,
}

/// The devices kept between batches (see [`Gpu::shared`]).
static SHARED: Kept<Arc<Gpu>> = Kept::new();

/// Let go of the devices this process keeps between batches (see
/// [`Gpu::shared`]) and between volume solves; the next one opens its
/// device again. Returns how many were let go of.
pub fn release_devices() -> usize {
    SHARED.with(std::mem::take).len() + volume::release()
}

fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl Gpu {
    /// Open device `index` of `api` and build the kernels: in double
    /// precision, or on Metal in pairs of f32. (With the environment
    /// variable `ELECTRONSIM_DOUBLE_WORD` set to 1, in pairs of f32 on
    /// Vulkan too.)
    pub fn new(api: Api, index: usize) -> Result<Gpu> {
        if api == Api::Metal || std::env::var("ELECTRONSIM_DOUBLE_WORD").is_ok_and(|v| v == "1") {
            return Self::new_double_word(api, index);
        }
        Self::open(api, index, false, Arithmetic::Double)
    }

    /// Open a device with the kernels in pairs of f32, whether or not it
    /// has double precision: how the kernels of Metal are tested on other
    /// GPUs. A device whose shader compiler does not keep their arithmetic
    /// is refused; one whose `fma` rounds twice (Mesa's software Vulkan up
    /// to 25.2) multiplies in halves.
    pub fn new_double_word(api: Api, index: usize) -> Result<Gpu> {
        let gpu = Self::open(api, index, false, Arithmetic::DoubleWord("fused"))?;
        let Err(first) = gpu.check_double_word() else { return Ok(gpu) };
        let gpu = Self::open(api, index, false, Arithmetic::DoubleWord("split"))?;
        gpu.check_double_word().map_err(|_| first)?;
        Ok(gpu)
    }

    /// Device `index` of `api`, opened once per process and shared by the
    /// batches on it: opening a device and building the kernel takes a
    /// fifth of a second, which a sequence of short sweeps would pay each
    /// time. The batches of a shared device run one after another. A
    /// device that has reported an error is opened afresh. A process forked
    /// from one that has used the API is refused.
    pub fn shared(api: Api, index: usize) -> Result<Arc<Gpu>> {
        SHARED.with(|shared| {
            shared.retain(|g| !g.is_spoiled());
            if let Some(g) = shared.iter().find(|g| g.info.api == api && g.info.index == index) {
                return Ok(g.clone());
            }
            let gpu = Arc::new(Gpu::new(api, index)?);
            shared.push(gpu.clone());
            Ok(gpu)
        })
    }

    fn open(api: Api, index: usize, timestamps: bool, arithmetic: Arithmetic) -> Result<Gpu> {
        let list = devices(api);
        let found = list.len();
        let Some(info) = list.into_iter().nth(index) else {
            bail!("{}:{index} was requested, but this machine has {found} {} device(s)", api.name(), api.name());
        };
        let adapter = adapters(api).with_context(|| info.id())?.swap_remove(index);
        let double = arithmetic == Arithmetic::Double;
        if double && !info.double {
            bail!("{}:{index} ({}) has no double precision in shaders, which these kernels need", api.name(), info.name);
        }
        if !adapter.features().contains(wgpu::Features::IMMEDIATES) || info.max_storage_buffers < 8 || info.max_immediates < 36 {
            bail!("{}:{index} ({}) lacks what the kernel uses (immediates, eight storage buffers)", api.name(), info.name);
        }
        let mut required_features = wgpu::Features::IMMEDIATES;
        required_features |= if double { wgpu::Features::SHADER_F64 } else { wgpu::Features::MAPPABLE_PRIMARY_BUFFERS };
        if !adapter.features().contains(required_features) {
            bail!("{}:{index} ({}) lacks what the kernels use ({:?})", api.name(), info.name, required_features - adapter.features());
        }
        if timestamps { required_features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY; }
        let desc = wgpu::DeviceDescriptor { label: Some("electronsim"), required_features, required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| anyhow!("opening {} ({}): {e}", info.name, api.name()))?;
        let error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                let mut msg = e.to_string();
                let mut src = std::error::Error::source(&e);
                while let Some(s) = src {
                    msg.push_str(&format!(": {s}"));
                    src = s.source();
                }
                *g = Some(msg);
            }
        }));
        let source = match arithmetic {
            Arithmetic::Double => KERNEL.into(),
            Arithmetic::DoubleWord(product) => DOUBLE_WORD.replace("PRODUCT(", &format!("{product}(")).into(),
        };
        // (the kernel indexes its buffers with the program's own indices, as the CPU does: no bounds checks)
        let module = unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some("small-signal batch"), source: wgpu::ShaderSource::Wgsl(source) }, wgpu::ShaderRuntimeChecks::unchecked()) };
        let read_only = [true, true, true, true, true, false, false, false];
        let entries: Vec<wgpu::BindGroupLayoutEntry> = read_only
            .iter()
            .enumerate()
            .map(|(b, ro)| wgpu::BindGroupLayoutEntry {
                binding: b as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: *ro }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[Some(&layout)], immediate_size: if double { 32 } else { 36 } });
        let pipeline = |entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("small-signal batch"), layout: Some(&pl), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let kernels = if double { Kernels::Double(pipeline("main")) } else { Kernels::DoubleWord { factor: pipeline("factor"), solve: pipeline("solve") } };
        let gpu = Gpu { info, device, queue, kernels, layout, error, busy: Mutex::new(()), spoiled: false.into() };
        gpu.check().context("building the kernel")?;
        Ok(gpu)
    }

    /// The device this is.
    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// Whether the device has reported an error.
    fn is_spoiled(&self) -> bool {
        self.spoiled.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn check(&self) -> Result<()> {
        if let Some(e) = self.error.lock().unwrap_or_else(|p| p.into_inner()).take() {
            self.spoiled.store(true, std::sync::atomic::Ordering::Relaxed);
            bail!("{} ({}): {e}", self.info.name, self.info.api.name());
        }
        Ok(())
    }

    fn buffer(&self, bytes: u64, data: Option<&[u8]>) -> Result<wgpu::Buffer> {
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.info.max_buffer {
            bail!("a buffer of {:.2} GB exceeds the largest storage buffer of {} ({:.2} GB)", size as f64 / 1e9, self.info.name, self.info.max_buffer as f64 / 1e9);
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.check().context("creating device storage")?;
        if let Some(d) = data.filter(|d| !d.is_empty()) {
            let mut padded;
            let bytes = if d.len().is_multiple_of(4) {
                d
            } else {
                padded = d.to_vec();
                padded.resize(d.len().next_multiple_of(4), 0);
                &padded
            };
            self.queue.write_buffer(&buf, 0, bytes);
        }
        self.check().with_context(|| format!("allocating {:.3} GB on {}", size as f64 / 1e9, self.info.name))?;
        Ok(buf)
    }

    /// Read `bytes` bytes of each buffer after everything submitted has run.
    fn read(&self, parts: &[(&wgpu::Buffer, u64)]) -> Result<Vec<Vec<u8>>> {
        self.read_ranges(&parts.iter().map(|&(buffer,size)|(buffer,0,size)).collect::<Vec<_>>())
    }

    fn read_ranges(&self, parts:&[(&wgpu::Buffer,u64,u64)]) -> Result<Vec<Vec<u8>>> {
        let enc=self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:None});
        self.submit_and_read(enc,parts)
    }

    /// Append the staging copies to the producer and fence their single submission.
    fn submit_and_read(&self,mut enc:wgpu::CommandEncoder,parts:&[(&wgpu::Buffer,u64,u64)]) -> Result<Vec<Vec<u8>>> {
        let total:u64=parts.iter().map(|p| p.2.next_multiple_of(4)).sum();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: total.max(4), usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.check().context("creating readback storage")?;
        let mut off = 0;
        for (b, start, bytes) in parts {
            enc.copy_buffer_to_buffer(b, *start, &staging, off, bytes.next_multiple_of(4));
            off += bytes.next_multiple_of(4);
        }
        let idx = self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(idx), timeout: Some(CHUNK_WAIT) }).map_err(|e| anyhow!("waiting for {}: {e}", self.info.name))?;
        rx.recv().map_err(|e| anyhow!("{e}"))?.map_err(|e| anyhow!("reading back from {}: {e}", self.info.name))?;
        let all = slice.get_mapped_range().map_err(|e| anyhow!("mapping a read-back buffer: {e:?}"))?;
        let mut out = vec![];
        let mut off = 0usize;
        for (_, _, bytes) in parts {
            out.push(all[off..off + *bytes as usize].to_vec());
            off += bytes.next_multiple_of(4) as usize;
        }
        drop(all);
        staging.unmap();
        self.check()?;
        Ok(out)
    }
}

/// The program as the kernel reads it: fourteen offsets, then the arrays
/// (those of the factorisation, then the row and the column of every
/// matrix entry, for the residual of the refinement).
fn pack(lu: &Lu, pattern: &Pattern) -> Vec<u32> {
    let rows: Vec<u32> = pattern.entries.iter().map(|e| e.0).collect();
    let cols: Vec<u32> = pattern.entries.iter().map(|e| e.1).collect();
    let arrays: [&[u32]; 13] = [&lu.prow, &lu.pcol, &lu.pslot, &lu.lstart, &lu.lslot, &lu.lrow, &lu.ustart, &lu.uslot, &lu.ucol, &lu.tstart, &lu.tslot, &rows, &cols];
    let mut out = vec![0u32; 14];
    for (i, a) in arrays.iter().enumerate() {
        out[i] = out.len() as u32;
        out.extend_from_slice(a);
    }
    out
}

impl Device for Gpu {
    fn name(&self) -> String {
        format!("{} ({})", self.info.id(), self.info.name)
    }

    fn accepts(&self, lu: &Lu) -> bool {
        lu.tslot.len() <= MAX_UPDATES
    }

    fn leaves(&self) -> &'static str {
        match self.kernels {
            Kernels::Double(_) => "their recorded pivots do not hold",
            Kernels::DoubleWord { .. } => "their recorded pivots do not hold, or the refinement did not bring them to the accuracy of double precision",
        }
    }

    fn solve(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>> {
        let _one = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let solved = self.solve_batch(lu, pattern, samples, omegas, select);
        if solved.is_err() {
            // whatever went wrong, the next batch opens its device afresh
            self.spoiled.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        solved
    }
}

impl Gpu {
    fn solve_batch(&self, lu: &Lu, pattern: &Pattern, samples: &[SmallSignal], omegas: &[f64], select: &[usize]) -> Result<Vec<Vec<Option<Vec<Complex64>>>>> {
        check(lu, pattern, samples)?;
        let (n, nnz, nslots, nfreq, nsel) = (lu.n, pattern.len(), lu.nslots, omegas.len(), select.len());
        let systems = samples.len() * nfreq;
        if systems == 0 || nsel == 0 {
            return Ok(samples.iter().map(|_| omegas.iter().map(|_| Some(vec![])).collect()).collect());
        }
        let Kernels::Double(pipeline) = &self.kernels else {
            return Ok(self.solve_double_word(lu, pattern, samples, omegas, select)?.0);
        };
        let program = pack(lu, pattern);
        if program.len() as u64 * 4 > self.info.max_buffer || systems > u32::MAX as usize {
            bail!("the factorisation ({} updates) or the batch ({systems} systems) is more than {} holds", lu.tslot.len(), self.info.name);
        }
        // per sample: G and C by entry, and the right-hand side
        let mut gc = Vec::with_capacity(samples.len() * 2 * nnz);
        let mut rhs = Vec::with_capacity(samples.len() * 2 * n);
        for s in samples {
            gc.extend_from_slice(&s.g);
            gc.extend_from_slice(&s.c);
            rhs.extend(s.b.iter().flat_map(|c| [c.re, c.im]));
        }
        let select: Vec<u32> = select.iter().map(|i| *i as u32).collect();
        // what one system costs: operations, and bytes of work space
        let ops = (2 * lu.tslot.len() + 6 * nslots + 2 * nnz + 16 * n) as f64;
        let per_work = ((nslots + 3 * n) * 16) as u64;
        let hold = (WORK_BYTES.min(self.info.max_buffer) / per_work).min(self.info.max_buffer / (nsel as u64 * 16)).max(1) as usize;
        if per_work > self.info.max_buffer {
            bail!("one system of {nslots} slots is more than {} holds", self.info.name);
        }
        let most = hold.min(systems);
        let bufs = [
            self.buffer(program.len() as u64 * 4, Some(bytes_of(&program)))?,
            self.buffer(gc.len() as u64 * 8, Some(bytes_of(&gc)))?,
            self.buffer(rhs.len() as u64 * 8, Some(bytes_of(&rhs)))?,
            self.buffer(nfreq as u64 * 8, Some(bytes_of(omegas)))?,
            self.buffer(nsel as u64 * 4, Some(bytes_of(&select)))?,
            self.buffer(most as u64 * per_work, None)?,
            self.buffer((most * nsel * 16) as u64, None)?,
            self.buffer(most as u64 * 4, None)?,
        ];
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layout, entries: &entries });
        self.check()?;
        let mut out: Vec<Vec<Option<Vec<Complex64>>>> = samples.iter().map(|_| Vec::with_capacity(nfreq)).collect();
        // (the rate of one circuit says little about another: every batch starts small)
        let mut budget = WORK_FIRST;
        let mut first = 0usize;
        while first < systems {
            let count = ((budget / ops) as usize).clamp(1, most).min(systems - first);
            // every system of the chunk must report: the marks say whether the kernel reached it
            self.queue.write_buffer(&bufs[7], 0, bytes_of(&vec![UNTOUCHED; count]));
            let groups = (count as u32).div_ceil(THREADS);
            let per_row = self.info.max_workgroups.min(65535);
            let (gx, gy) = if groups <= per_row { (groups, 1) } else { (per_row, groups.div_ceil(per_row)) };
            let words = [count as u32, gx * THREADS, first as u32, n as u32, nnz as u32, nslots as u32, nfreq as u32, nsel as u32];
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.set_immediates(0, bytes_of(&words));
                pass.dispatch_workgroups(gx, gy, 1);
            }
            let t0 = Instant::now();
            self.queue.submit(Some(enc.finish()));
            let got = self.read(&[(&bufs[6], (count * nsel * 16) as u64), (&bufs[7], count as u64 * 4)])?;
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let status: Vec<u32> = got[1].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            if status.contains(&UNTOUCHED) {
                bail!("{} ({}) dropped queued work: {} of {count} systems of a chunk did not run. The driver reset the GPU (on Linux, `journalctl -k` names it), and the results are not valid", self.info.name, self.info.api.name(), status.iter().filter(|s| **s == UNTOUCHED).count());
            }
            let values: Vec<f64> = got[0].as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
            for (item, st) in status.iter().enumerate() {
                let x = (*st == 0).then(|| (0..nsel).map(|i| Complex64::new(values[(item * nsel + i) * 2], values[(item * nsel + i) * 2 + 1])).collect());
                out[(first + item) / nfreq].push(x);
            }
            let rate = count as f64 * ops / dt;
            budget = (rate * CHUNK_TARGET.as_secs_f64()).min(4.0 * budget).max(ops);
            first += count;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The driver is asked for the devices of an API once, whatever the
    /// number of calls: a driver that reports fewer devices the second time
    /// (as NVIDIA's does for the GB10 after a dozen instances) cannot move
    /// `vulkan:0` to another device while the program runs.
    #[test]
    fn the_devices_of_an_api_are_listed_once() {
        let kept: Kept<(Api, Vec<&str>)> = Kept::new();
        let asked = std::cell::Cell::new(0);
        for _ in 0..20 {
            let list = once_per_api(&kept, Api::Vulkan, || {
                asked.set(asked.get() + 1);
                if asked.get() == 1 { vec!["the GPU", "the software device"] } else { vec!["the software device"] }
            });
            assert_eq!(list, vec!["the GPU", "the software device"]);
        }
        assert_eq!(asked.get(), 1);
        // each API has its own list
        let metal = once_per_api(&kept, Api::Metal, || {
            asked.set(asked.get() + 1);
            vec!["the Mac's GPU"]
        });
        assert_eq!((metal, asked.get()), (vec!["the Mac's GPU"], 2));
    }
}
