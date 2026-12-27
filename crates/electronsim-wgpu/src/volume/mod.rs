//! Double-precision sparse device solves. The operator is the assembled
//! Jacobian in row order. Coarse and patch factors, all Arnoldi vectors,
//! rotations and convergence decisions stay on the selected adapter. The
//! plan of a matrix (row order, bands, fronts) is that of
//! [`electronsim_core::volume`], which the CUDA device shares.
mod wire;
mod profile;
mod budget;
pub use electronsim_core::volume::VolumeBudget;
use profile::{Dispatch,Timings};
use super::{Api,Gpu,bytes_of};
use anyhow::{Result,Context,ensure};
use electronsim_core::sparse::Pattern;
use electronsim_core::volume::{Layout,front,tiles};
use std::{collections::BTreeMap,sync::{Arc,atomic::{AtomicUsize,Ordering}}};

const INDIRECT_BYTES:u64=(7+32)*3*4;
fn page_bytes(gpu:&Gpu) -> u64 {gpu.info.max_buffer.min(u64::from(u32::MAX)*8)/16*16}

const SHADER:&str=include_str!("volume.wgsl");
const NAMES:[&str;20]=["scatter","factor","matvec","restrict_rhs","lift","substitute","rotate","schedule","partial_dot","finish_dot","project","publish_column","diagonal_tile","panel_tiles","trailing_tiles","invert_diagonal","front_factor","front_substitute","front_update","front_assemble"];

/// The device of the last simulation.
static LAST: electronsim_core::kept::Kept<Arc<VolumeDevice>> = electronsim_core::kept::Kept::new();

/// Let go of the kept volume device (see [`VolumeDevice::open`]). Returns
/// how many were let go of.
pub fn release() -> usize {
    LAST.with(std::mem::take).len()
}

pub struct VolumeDevice {
    profile:bool, isolated:bool, gpu:Gpu, factor_pages:usize, layout:wgpu::BindGroupLayout, pipelines:Vec<wgpu::ComputePipeline>,
}

impl VolumeDevice {
    /// Automatic volume solves use a discrete, double-precision adapter.
    /// A software or integrated device is still available by explicit ID.
    pub fn automatic(rows:usize) -> Option<String> {
        Self::automatic_candidate(rows).ok()
    }

    pub fn automatic_candidate(rows:usize) -> Result<String> {
        let basis=(rows as u64).checked_mul(33*8).context("Arnoldi basis exceeds addressable storage")?.next_multiple_of(16);
        let features=wgpu::Features::SHADER_F64 | wgpu::Features::IMMEDIATES;
        let mut reason="no eligible discrete double-precision Vulkan adapter for this grid".to_string();
        for (index,a) in super::adapters(Api::Vulkan).iter().enumerate() {
            if a.get_info().device_type!=wgpu::DeviceType::DiscreteGpu || !a.features().contains(features) {continue;}
            let limits=a.limits();
            let binding=limits.max_buffer_size.min(limits.max_storage_buffer_binding_size);
            if limits.max_storage_buffers_per_shader_stage<8 || limits.max_immediate_size<32 {
                reason=format!("vulkan:{index} lacks eight storage bindings or 32 bytes of immediates");
            } else if basis>binding {
                reason=format!("vulkan:{index} Arnoldi basis needs {basis} bytes, binding limit is {binding}");
            } else if rows.div_ceil(128)>limits.max_compute_workgroups_per_dimension as usize {
                reason=format!("vulkan:{index} grid exceeds the compute dispatch limit");
            } else {return Ok(format!("vulkan:{index}"));}
        }
        anyhow::bail!("{reason}")
    }

    fn check_factor_bytes(&self,bytes:u64) -> Result<()> {
        let page=page_bytes(&self.gpu);
        ensure!(bytes<=page*self.factor_pages as u64,
            "patch factors need {bytes} bytes on {} ({} bindings of {page} bytes)",self.gpu.info.name,self.factor_pages);
        Ok(())
    }

    /// Share one allowance between all live matrices of an automatic run.
    pub fn automatic_budget(&self) -> Arc<VolumeBudget> {
        let adapter=&super::adapters(self.gpu.info.api)[self.gpu.info.index];
        let bytes=budget::available(adapter).unwrap_or(self.gpu.info.max_buffer.min(256<<20));
        VolumeBudget::new(bytes,self.gpu.info.max_buffer)
    }

    pub fn open(name:&str) -> Result<Arc<Self>> {
        let (api,id)=Api::parse(name).with_context(||format!("unknown volume device {name:?}, expected cpu or vulkan:N"))?;
        let mode=std::env::var("ELECTRONSIM_VOLUME_TIMESTAMPS").unwrap_or_default();
        let isolated=mode=="isolated";
        let profile=mode=="1" || isolated;
        // A sweep often constructs several successive simulations. Retain
        // the last compiled program; each simulation still
        // owns all factor and RHS buffers. Overlapping users get independent
        // devices so their async driver errors and polling remain isolated.
        // One that has reported an error is not used again.
        if let Some(dev)=LAST.with(|last|last.iter().find(|dev| {
            Arc::strong_count(dev)==1 && !dev.gpu.is_spoiled() && dev.gpu.info.api==api && dev.gpu.info.index==id
                && dev.profile==profile && dev.isolated==isolated
        }).cloned()) {
            return Ok(dev);
        }
        let gpu=Gpu::open(api,id,profile,super::Arithmetic::Double)?;
        let device=&gpu.device;
        // A storage binding can be much smaller than device memory. Factor
        // pages span bindings; the same pivot indices still address the LU.
        let factor_pages=(gpu.info.max_storage_buffers as usize-6).min(4);
        let mut source=SHADER.replace("FACTOR_PAGE_SIZE",&format!("{}u",page_bytes(&gpu)/8))
            .replace("FRONT_IN_ONE_PAGE",if front::MAX_FACTORS<=page_bytes(&gpu)/8 {"true"} else {"false"});
        let mut declarations=String::new();
        let mut read=String::new();
        let mut write=String::new();
        for page in 1..factor_pages {
            declarations+=&format!("@group(0) @binding({}) var<storage,read_write> lu{page}:array<f64>;\n",6+page);
            read+=&format!("case {page}u: {{return lu{page}[slot];}}");
            write+=&format!("case {page}u: {{lu{page}[slot]=value;}}");
        }
        source=source.replace("// FACTOR_PAGES",&declarations).replace("// READ_PAGES",&read).replace("// WRITE_PAGES",&write);
        let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("volume GMRES"),source:wgpu::ShaderSource::Wgsl(source.into())});
        gpu.check().context("volume shader")?;
        let entries=(0..(6+factor_pages as u32)).map(|i|wgpu::BindGroupLayoutEntry {binding:i,visibility:wgpu::ShaderStages::COMPUTE,
            ty:wgpu::BindingType::Buffer {ty:wgpu::BufferBindingType::Storage {read_only:i<2},has_dynamic_offset:false,min_binding_size:None},count:None}).collect::<Vec<_>>();
        let layout=device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {label:Some("volume matrices"),entries:&entries});
        let pl=device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {label:None,bind_group_layouts:&[Some(&layout)],immediate_size:32});
        let mut pipelines=vec![];
        for name in NAMES {
            pipelines.push(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {label:Some(name),layout:Some(&pl),module:&shader,
                entry_point:Some(name),compilation_options:Default::default(),cache:None}));
            gpu.check().with_context(|| format!("volume pipeline {name}"))?;
        }
        let dev=Arc::new(Self {profile,isolated,gpu,factor_pages,layout,pipelines});
        let _before=LAST.with(|last|std::mem::replace(last,vec![dev.clone()]));
        Ok(dev)
    }
}

pub struct VolumeMatrix {
    _reservation:Option<electronsim_core::volume::budget::Reservation>,
    dev:Arc<VolumeDevice>,plan:Layout,buffers:Vec<wgpu::Buffer>,group:wgpu::BindGroup,
    #[cfg(test)] inverse_dispatch_width:u32,
    rhs_capacity:usize, rhs_stride:u32, indirect:wgpu::Buffer, restart_hint:AtomicUsize,fenced_submissions:AtomicUsize,
}

impl VolumeMatrix {
    fn layout(dev:&VolumeDevice,p:&Pattern,groups:Option<&[usize]>,xyz:Option<&[[u32;3]]>) -> Result<(Layout,Vec<u64>)> {
        let plan=Layout::new(p,groups,xyz)?;
        match Self::buffer_sizes(dev,p,groups,&plan) {
            Ok(sizes)=>Ok((plan,sizes)),
            Err(_) if plan.front.is_some()=>{
                // On an adapter with a small binding limit a narrow band
                // can fit even when the frontal contribution buffers do not.
                let plan=Layout::band(p,groups)?;
                let sizes=Self::buffer_sizes(dev,p,groups,&plan)?;
                Ok((plan,sizes))
            }
            Err(e)=>Err(e),
        }
    }

    fn buffer_sizes(dev:&VolumeDevice,p:&Pattern,groups:Option<&[usize]>,plan:&Layout) -> Result<Vec<u64>> {
        Self::sizes(dev,p.n,plan.patches as usize,plan.fields as usize,p.len()+plan.coarse_entries,plan.index.len(),
            plan.factors as u64,plan.front.as_ref().map_or(0,|f|f.work),groups.is_some())
    }

    fn sizes(dev:&VolumeDevice,rows:usize,patches:usize,fields:usize,entries:usize,index:usize,factors:u64,front_work:usize,iterative:bool) -> Result<Vec<u64>> {
        let n=rows as u64;
        let gpu=&dev.gpu;
        let page_bytes=page_bytes(gpu);
        let factor_bytes=factors*8;
        dev.check_factor_bytes(factor_bytes)?;
        let mut sizes=vec![index as u64*4,entries as u64*8,factor_bytes.min(page_bytes),
            (4*n+fields as u64+front_work as u64)*8,if iterative {33*n*8}else{16},if iterative {(1221+33*u64::from(tiles(n)))*8}else{1187*8},4+INDIRECT_BYTES];
        for (name,&size) in ["topology","Jacobian","patch and coarse factors","vectors","Arnoldi basis","Hessenberg matrix","status"].iter().zip(&sizes) {
            ensure!(size.next_multiple_of(16)<=gpu.info.max_buffer,
                "{name} needs {size} bytes on {}, storage binding limit {} bytes",gpu.info.name,gpu.info.max_buffer);
        }
        ensure!(n.div_ceil(128)<=u64::from(gpu.info.max_workgroups) && patches<(gpu.info.max_workgroups as usize),"volume exceeds compute dispatch limits on {}",gpu.info.name);
        for page in 1..dev.factor_pages {
            sizes.push(factor_bytes.saturating_sub(page as u64*page_bytes).min(page_bytes));
        }
        Ok(sizes)
    }
    /// Persistent buffers plus the largest synchronous result readback.
    pub fn planned_bytes(dev:&VolumeDevice,p:&Pattern,groups:Option<&[usize]>) -> Result<(u64,u64)> {
        Self::planned_grid_bytes(dev,p,groups,None)
    }
    /// Include the same optional grid ordering as the allocated matrix.
    pub fn planned_grid_bytes(dev:&VolumeDevice,p:&Pattern,groups:Option<&[usize]>,xyz:Option<&[[u32;3]]>) -> Result<(u64,u64)> {
        let (_,sizes)=Self::layout(dev,p,groups,xyz)?;
        Ok((INDIRECT_BYTES+sizes.iter().map(|v|v.max(&16).next_multiple_of(16)).sum::<u64>(),p.n as u64*8+12))
    }
    pub fn new(dev:Arc<VolumeDevice>,p:&Pattern,groups:Option<&[usize]>) -> Result<Self> {
        Self::with_rhs_capacity(dev,p,groups,1)
    }

    /// Reserve independent frontal work vectors for contact excitations.
    /// Split batches that would cross a storage binding or shader index limit.
    pub fn with_rhs_capacity(dev:Arc<VolumeDevice>,p:&Pattern,groups:Option<&[usize]>,requested:usize) -> Result<Self> {
        Self::with_grid(dev,p,groups,requested,None)
    }

    /// Coordinates allow a geometric separator ordering of coupled fields.
    pub fn with_grid(dev:Arc<VolumeDevice>,p:&Pattern,groups:Option<&[usize]>,requested:usize,xyz:Option<&[[u32;3]]>) -> Result<Self> {
        Self::with_budget(dev,p,groups,requested,xyz,None)
    }

    pub fn with_budget(dev:Arc<VolumeDevice>,p:&Pattern,groups:Option<&[usize]>,requested:usize,xyz:Option<&[[u32;3]]>,budget:Option<&Arc<VolumeBudget>>) -> Result<Self> {
        let (plan,mut sizes)=Self::layout(&dev,p,groups,xyz)?;
        let gpu=&dev.gpu;
        let stride=sizes[3]/8;
        let capacity=if plan.front.is_some() {
            (gpu.info.max_buffer/sizes[3]).min(u64::from(u32::MAX)/stride) as usize
        } else {1};
        let rhs_capacity=requested.max(1).min(capacity.max(1));
        let rhs_stride=stride as u32;
        sizes[3]*=rhs_capacity as u64;
        let reservation=budget.map(|b|b.reserve(&sizes,p.n as u64*8*rhs_capacity as u64+12,INDIRECT_BYTES)).transpose()?;
        let mut buffers=vec![];
        for (i,&bytes) in sizes.iter().enumerate() {
            buffers.push(gpu.buffer(bytes,(i==0).then(||bytes_of(&plan.index)))?);
        }
        let entries=buffers.iter().enumerate().map(|(i,b)|wgpu::BindGroupEntry {binding:i as u32,resource:b.as_entire_binding()}).collect::<Vec<_>>();
        let group=gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {label:None,layout:&dev.layout,entries:&entries});
        let indirect=gpu.device.create_buffer(&wgpu::BufferDescriptor {label:Some("active GMRES dispatches"),size:INDIRECT_BYTES,
            usage:wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::INDIRECT,mapped_at_creation:false});
        gpu.check().context("allocating volume solver")?;
        Ok(Self {#[cfg(test)] inverse_dispatch_width:u32::MAX,_reservation:reservation,dev,plan,buffers,group,indirect,rhs_capacity,rhs_stride,restart_hint:AtomicUsize::new(4),fenced_submissions:AtomicUsize::new(0)})
    }

    pub fn memory(&self) -> BTreeMap<String,u64> {
        let mut sizes:BTreeMap<_,_>=["topology","jacobian","band_factors","work_vectors","arnoldi","hessenberg","status"].into_iter()
            .zip(&self.buffers).map(|(name,b)|(name.to_string(),b.size())).collect();
        for (page,b) in self.buffers[7..].iter().enumerate() {
            sizes.insert(format!("band_factors_page_{}",page+2),b.size());
        }
        sizes.insert("indirect".to_string(),self.indirect.size());
        sizes
    }

    /// Every volume submission producing a host result is synchronously
    /// fenced. The isolated profiler also fences each individual dispatch.
    pub fn fenced_submissions(&self) -> usize {self.fenced_submissions.load(Ordering::Relaxed)}
    pub fn take_fenced_submissions(&self) -> usize {self.fenced_submissions.swap(0,Ordering::Relaxed)}

    fn submit_and_read(&self,enc:wgpu::CommandEncoder,parts:&[(&wgpu::Buffer,u64,u64)]) -> Result<Vec<Vec<u8>>> {
        self.fenced_submissions.fetch_add(1,Ordering::Relaxed);
        self.dev.gpu.submit_and_read(enc,parts)
    }

    fn params(&self,k:u32,first:u32,last:u32,mode:u32) -> [u32;8] {
        [self.plan.order.len() as u32,self.plan.patches,self.plan.fields,(self.plan.slots.len()+self.plan.coarse_entries) as u32,k,first,last,mode]
    }
    fn encoder(&self) -> wgpu::CommandEncoder {
        self.dev.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {label:Some("volume solver")})
    }
    fn dispatch(&self,pass:&mut wgpu::ComputePass<'_>,kernel:usize,params:[u32;8],groups:u32,indirect:Option<u64>) {
        pass.set_pipeline(&self.dev.pipelines[kernel]);
        pass.set_immediates(0,bytes_of(&params));
        if let Some(offset)=indirect {pass.dispatch_workgroups_indirect(&self.indirect,offset);}
        else {
            let width=groups.min(self.dev.gpu.info.max_workgroups);
            #[cfg(test)] let width=if kernel==15 {width.min(self.inverse_dispatch_width)} else {width};
            pass.dispatch_workgroups(width,groups.div_ceil(width),1);
        }
    }
    fn pass<'a>(&self,enc:&'a mut wgpu::CommandEncoder,timestamp_writes:Option<wgpu::ComputePassTimestampWrites<'_>>) -> wgpu::ComputePass<'a> {
        let mut pass=enc.begin_compute_pass(&wgpu::ComputePassDescriptor {label:None,timestamp_writes});
        pass.set_bind_group(0,&self.group,&[]);
        pass
    }
    fn record_factor(&self,values:&[f64],forward_rhs:bool,enc:&mut wgpu::CommandEncoder,times:&mut Timings) -> Result<()> {
        let l=&self.plan;
        ensure!(values.len()==l.slots.len(),"volume factor values must match the recorded matrix pattern");
        let gpu=&self.dev.gpu;
        let entries=values.len()+l.coarse_entries;
        if l.front.is_some() {
            // Frontal scatter consumes the original host slot order.
            gpu.queue.write_buffer(&self.buffers[1],0,bytes_of(values));
        } else if let Some(size)=wgpu::BufferSize::new(entries as u64*8) {
            // Gather the fine coefficients straight into the upload. A
            // full second host copy of the reordered Jacobian can exceed
            // one hundred megabytes at a single Newton iteration.
            let mut upload=gpu.queue.write_buffer_with(&self.buffers[1],0,size)
                .context("staging the volume Jacobian")?;
            let mut tile=[0.;256];
            for (i,slots) in l.slots.chunks(tile.len()).enumerate() {
                for (dest,&slot) in tile.iter_mut().zip(slots) {*dest=values[slot as usize];}
                let offset=i*tile.len()*8;
                upload.slice(offset..offset+slots.len()*8).copy_from_slice(bytes_of(&tile[..slots.len()]));
            }
            let mut sums=vec![0.;l.coarse_entries];
            for (&slot,&val) in l.coarse_slots.iter().zip(values) {sums[slot as usize]+=val;}
            if !sums.is_empty() {upload.slice(values.len()*8..).copy_from_slice(bytes_of(&sums));}
        }
        enc.clear_buffer(&self.buffers[2],0,None);
        for b in &self.buffers[7..] {enc.clear_buffer(b,0,None);}
        enc.clear_buffer(&self.buffers[6],0,None);
        let mut ops=vec![Dispatch::new(0,self.params(0,0,0,0),(entries as u32).div_ceil(128).max(1),None)];
        if let Some(front)=&l.front {
            for (level,&(start,count)) in front.levels.iter().enumerate() {
                let (parts,assemblies)=front.assembly[level];
                if assemblies>0 {ops.push(Dispatch::new(19,self.params(0,parts,assemblies,0),assemblies,None));}
                let (tiles,num_tiles)=front.updates[level];
                ops.push(Dispatch::new(16,self.params(0,start,0,u32::from(forward_rhs)),count,None));
                if num_tiles>0 {ops.push(Dispatch::new(18,self.params(0,tiles,num_tiles,0),num_tiles,None));}
            }
        } else {
            let bandwidth=l.index[l.index[2] as usize+2];
            if l.fields==0 && bandwidth>=8 && l.longest>=128 {
                for first in (0..l.longest).step_by(16) {
                    let adjacent=bandwidth.min(l.longest.saturating_sub(first+16)).div_ceil(16);
                    let p=self.params(0,first,adjacent,0);
                    ops.push(Dispatch::new(12,p,1,None));
                    if adjacent>0 {
                        ops.push(Dispatch::new(13,p,2*adjacent,None));
                        ops.push(Dispatch::new(14,p,adjacent*adjacent,None));
                    }
                }
            } else {
                for first in (0..l.longest.max(l.fields)).step_by(32) {
                    ops.push(Dispatch::new(1,self.params(0,first,first+32,0),l.patches+u32::from(l.fields>0),None));
                }
            }
            if l.inverse_tiles>0 {ops.push(Dispatch::new(15,self.params(0,0,l.inverse_tiles,0),l.inverse_tiles,None));}
        }
        times.record(self,enc,&ops)
    }

    pub fn factor(&self,values:&[f64]) -> Result<()> {
        let gpu=&self.dev.gpu;
        let mut enc=self.encoder();
        let mut times=Timings::default();
        self.record_factor(values,false,&mut enc,&mut times)?;
        let status=self.submit_and_read(enc,&[(&self.buffers[6],0,4)])?;
        ensure!(status[0]==[0;4],"singular or nonfinite pivot in volume patch or coarse matrix on {}",gpu.info.name);
        times.report(self,"factor",0)
    }

    fn substitutions(&self,ops:&mut Vec<Dispatch>,mode:u32,indirect:bool) {
        let (size,count,offset)=match mode {1=>(self.plan.fields,1,36),_=>(self.plan.longest,self.plan.patches,24)};
        for direction in 0..2 {
            for first in (0..size).step_by(512) {
                ops.push(Dispatch::new(5,self.params(direction,first,first+512,mode),count,indirect.then_some(offset)));
            }
        }
    }
    /// A direct Newton correction needs only the completed solution and pivot
    /// status. Factor and substitute in order in a single command buffer.
    pub fn factor_solve_direct(&self,values:&[f64],rhs:&mut [f64]) -> Result<usize> {
        ensure!(self.plan.fields==0,"a direct volume solver is required");
        self.solve_with_values(rhs,Some(values))
    }

    pub fn solve(&self,rhs:&mut [f64]) -> Result<usize> {
        self.solve_with_values(rhs,None)
    }

    fn solve_with_values(&self,rhs:&mut [f64],values:Option<&[f64]>) -> Result<usize> {
        let l=&self.plan;
        ensure!(rhs.len()==l.order.len() && rhs.iter().all(|x|x.is_finite()),"volume RHS must have one finite value per row");
        let n=rhs.len() as u32;
        let gpu=&self.dev.gpu;
        let scale=rhs.iter().fold(0.0f64,|x,v|x.max(v.abs()));
        if scale==0. {
            if let Some(values)=values {self.factor(values)?;}
            return Ok(0);
        }
        let input:Vec<_>=l.order.iter().map(|&i|rhs[i]/scale).collect();
        let bytes=u64::from(n)*8;
        let mut enc=self.encoder();
        let mut times=Timings::default();
        if l.fields==0 {
            gpu.queue.write_buffer(&self.buffers[3],bytes,bytes_of(&input));
            if let Some(values)=values {self.record_factor(values,true,&mut enc,&mut times)?;}
            let mut ops=Vec::new();
            if let Some(front)=&l.front {
                if values.is_none() {
                    for &(start,count) in &front.levels {ops.push(Dispatch::new(17,self.params(0,start,0,0),count,None));}
                }
                for &(start,count) in front.levels.iter().rev() {ops.push(Dispatch::new(17,self.params(1,start,0,0),count,None));}
            } else {self.substitutions(&mut ops,2,false);}
            times.record(self,&mut enc,&ops)?;
            let read=self.submit_and_read(enc,&[(&self.buffers[3],bytes,bytes),(&self.buffers[6],0,4)])?;
            ensure!(read[1]==[0;4],"singular or nonfinite pivot in direct volume matrix on {}",gpu.info.name);
            self.unpack_solution(rhs,scale,&read[0])?;
            times.report(self,if values.is_some() {"factor_solve"} else {"solve"},0)?;
            return Ok(0);
        }
        let tiles=tiles(u64::from(n));
        let mut dims=vec![0,n.div_ceil(128),1,1,l.fields.div_ceil(64),1,1,l.patches,1,1,1,1,1,tiles,32,1,32,1,1,tiles,1,1];
        for columns in 1..=32 {dims.extend([tiles,columns,1]);}
        gpu.queue.write_buffer(&self.buffers[6],0,bytes_of(&dims));
        gpu.queue.write_buffer(&self.buffers[3],0,bytes_of(&input));
        enc.clear_buffer(&self.buffers[5],0,None);
        enc.clear_buffer(&self.buffers[3],bytes,Some(bytes));
        let result=[(&self.buffers[3],bytes,bytes),(&self.buffers[5],1186*8,8),(&self.buffers[6],0,4)];
        // Submit a complete GMRES solve using the last RHS as a work estimate.
        // If that estimate is exhausted, retain the basis and the accumulated
        // solution and submit the rest of the original 24-restart budget once.
        let budget=self.restart_hint.load(Ordering::Relaxed);
        let mut first=0;
        let (read,count,status)=loop {
            let end=if first==0 {budget} else {24};
            for cycle in first..end {
                self.restart(&mut enc,&mut times,cycle as u32,tiles)?;
                if self.dev.isolated && times.finished(self,&mut enc)? {break;}
            }
            first=end;
            let read=self.submit_and_read(enc,&result)?;
            let count=f64::from_ne_bytes(read[1][..].try_into()?) as usize;
            let status=u32::from_ne_bytes(read[2][..].try_into()?);
            if status!=0 || first==24 {break (read,count,status);}
            times.continuation();
            enc=self.encoder();
        };
        if status==1 {
            self.restart_hint.store((count.div_ceil(32)+1).clamp(2,24),Ordering::Relaxed);
        }
        ensure!(status==1,"volume GMRES on {} ended after {count} iterations with status {status} (0 exhausted, 3 breakdown)",gpu.info.name);
        self.unpack_solution(rhs,scale,&read[0])?;
        times.report(self,"solve",count)?;
        Ok(count)
    }

    fn unpack_solution(&self,rhs:&mut [f64],scale:f64,bytes:&[u8]) -> Result<()> {
        for (&i,raw) in self.plan.order.iter().zip(bytes.chunks_exact(8)) {
            rhs[i]=scale*f64::from_ne_bytes(raw.try_into()?);
        }
        ensure!(rhs.iter().all(|v|v.is_finite()),"nonfinite volume solution on {}",self.dev.gpu.info.name);
        Ok(())
    }

    /// Solve independent terminal drives together against the same factors.
    pub fn solve_many(&self,rhs:&mut [Vec<f64>]) -> Result<usize> {
        if self.rhs_capacity==1 || rhs.len()<2 {
            return rhs.iter_mut().try_fold(0,|count,b|Ok(count+self.solve(b)?));
        }
        let front=self.plan.front.as_ref().expect("batched frontal workspace");
        let n=self.plan.order.len();
        ensure!(rhs.iter().all(|b|b.len()==n && b.iter().all(|v|v.is_finite())),"invalid volume RHS batch");
        let gpu=&self.dev.gpu;
        for chunk in rhs.chunks_mut(self.rhs_capacity) {
            let mut ranges=Vec::with_capacity(chunk.len());
            let mut scales=Vec::with_capacity(chunk.len());
            for (j,b) in chunk.iter().enumerate() {
                let scale=b.iter().fold(0.0f64,|m,v|m.max(v.abs()));
                let scale=if scale>0. {scale} else {1.};
                scales.push(scale);
                let offset=(j as u64*u64::from(self.rhs_stride)+n as u64)*8;
                let input:Vec<_>=self.plan.order.iter().map(|&i|b[i]/scale).collect();
                gpu.queue.write_buffer(&self.buffers[3],offset,bytes_of(&input));
                ranges.push((&self.buffers[3],offset,n as u64*8));
            }
            let mut enc=self.encoder();
            let mut ops=Vec::new();
            for (direction,&(start,count)) in front.levels.iter().map(|l|(0,l)).chain(front.levels.iter().rev().map(|l|(1,l))) {
                let mut params=self.params(direction,start,count,chunk.len() as u32);
                params[3]=self.rhs_stride;
                ops.push(Dispatch::new(17,params,count*chunk.len() as u32,None));
            }
            let mut times=Timings::default();
            times.record(self,&mut enc,&ops)?;
            let read=self.submit_and_read(enc,&ranges)?;
            times.report_batch(self,"solve",0,chunk.len())?;
            for ((b,raw),scale) in chunk.iter_mut().zip(read).zip(scales) {
                self.unpack_solution(b,scale,&raw)?;
            }
        }
        Ok(0)
    }

    fn restart(&self,enc:&mut wgpu::CommandEncoder,times:&mut Timings,cycle:u32,tiles:u32) -> Result<()> {
        enc.copy_buffer_to_buffer(&self.buffers[6],4,&self.indirect,0,INDIRECT_BYTES);
        let mut ops=Vec::new();
        for k in std::iter::once(32).chain(0..32) {
            let p=self.params(k,cycle,0,0);
            ops.push(Dispatch::new(2,p,0,Some(0)));
            ops.push(Dispatch::new(3,p,0,Some(12)));
            self.substitutions(&mut ops,1,true);
            ops.push(Dispatch::new(4,p,0,Some(0)));
            self.substitutions(&mut ops,0,true);
            let p=self.params(k,cycle,tiles,0);
            if k==32 {
                ops.push(Dispatch::new(10,p,0,Some(72)));
            } else {
                for reorth in 0..2 {
                    let p=self.params(k,cycle,tiles,reorth);
                    ops.push(Dispatch::new(8,p,0,Some(84+12*u64::from(k))));
                    ops.push(Dispatch::new(9,p,0,Some(60)));
                    ops.push(Dispatch::new(10,p,0,Some(72)));
                }
            }
            ops.push(Dispatch::new(6,p,0,Some(36)));
            ops.push(Dispatch::new(11,p,0,Some(0)));
            // Refresh indirect dimensions entirely on the device. Avoid
            // launching a full grid for the unused suffix of a short solve.
            if k!=32 && k%8==7 && k<31 {
                ops.push(Dispatch::new(7,self.params(0,0,0,0),1,None));
                times.record(self,enc,&ops)?;
                ops.clear();
                enc.copy_buffer_to_buffer(&self.buffers[6],4,&self.indirect,0,INDIRECT_BYTES);
            }
        }
        ops.push(Dispatch::new(7,self.params(0,0,0,0),1,None));
        times.record(self,enc,&ops)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_padded_inverse_dispatch_visits_the_coarse_factor_once() {
        let Ok(name)=std::env::var("ELECTRONSIM_WGPU_DEVICE") else {return};
        let Some(name)=(if name=="auto" {VolumeDevice::automatic(1024)} else {Some(name)}) else {return};
        if name.starts_with("metal") {return;} // no volume solve there
        let dev=VolumeDevice::open(&name).unwrap();
        // Dense diagonal patches and one edge between each pair give both
        // the patch and coarse bands a nontrivial diagonal-block inverse.
        let (patches,side)=(37,32);
        let mut p=Pattern::new(patches*side);
        let groups:Vec<_>=(0..p.n).map(|i|3*(i/side)).collect();
        for i in 0..p.n {
            for j in 0..side {p.slot(i,(i/side)*side+j);}
            if i%side==0 {for j in 0..patches {p.slot(i,j*side);}}
        }
        let mut m=VolumeMatrix::new(dev.clone(),&p,Some(&groups)).unwrap();
        m.inverse_dispatch_width=13;
        assert!(m.plan.inverse_tiles>13 && m.plan.inverse_tiles%13!=0);
        let values=p.entries.iter().map(|&(i,j)|if i==j {4.} else {-0.01}).collect::<Vec<_>>();
        m.factor(&values).unwrap();
        let d=m.plan.index[2] as usize+4*patches;
        let first_pivot=m.plan.index[d+3]+m.plan.index[d+2];
        let read=m.submit_and_read(m.encoder(),&[(&m.buffers[2],8*u64::from(first_pivot),8)]).unwrap();
        let inverse=f64::from_ne_bytes(read[0][..].try_into().unwrap());
        let coarse_diagonal=side as f64*(4.-0.01*(side-1) as f64);
        assert!((inverse*coarse_diagonal-1.).abs()<1e-12,"coarse diagonal inverse {inverse}");
    }
}
