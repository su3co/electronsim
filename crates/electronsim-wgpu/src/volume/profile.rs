//! Time individual dispatches only on request. Ordinary solves keep their
//! original pass boundaries and never copy a timestamp to the host.
use super::*;
use std::time::Instant;

pub(super) struct Dispatch {
    pub kernel:usize, pub params:[u32;8], pub groups:u32, pub indirect:Option<u64>,
}
impl Dispatch {
    pub fn new(kernel:usize,params:[u32;8],groups:u32,indirect:Option<u64>) -> Self {
        Self {kernel,params,groups,indirect}
    }

    fn name(&self) -> &'static str {
        match (self.kernel,self.params[7]) {
            (5,1)=>"coarse_substitute",(5,2)=>"direct_substitute",(5,_)=>"patch_substitute",
            (12..=14,_)=>"factor",(16,1)=>"front_factor_forward",(17,_)=>"direct_substitute",(k,_)=>NAMES[k],
        }
    }
}

#[derive(Default)]
pub(super) struct Timings {
    batches:Vec<(Vec<&'static str>,wgpu::Buffer)>,
    seconds:BTreeMap<&'static str,f64>,
    host_seconds:BTreeMap<&'static str,f64>,
    dispatches:usize, extra_submits:usize, extra_waits:usize,
}

impl Timings {
    pub fn record(&mut self,m:&VolumeMatrix,enc:&mut wgpu::CommandEncoder,ops:&[Dispatch]) -> Result<()> {
        let gpu=&m.dev.gpu;
        if !m.dev.profile {
            let mut pass=m.pass(enc,None);
            for op in ops {m.dispatch(&mut pass,op.kernel,op.params,op.groups,op.indirect);}
            return Ok(());
        }
        self.dispatches+=ops.len();
        let timestamps=gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        // Each pair brackets one compute pass, even on backends without
        // timestamps inside passes. Split at the portable query-set limit.
        for chunk in ops.chunks(wgpu::QUERY_SET_MAX_QUERIES as usize/2) {
            let count=chunk.len() as u32*2;
            let set=timestamps.then(||gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label:Some("volume timestamps"),ty:wgpu::QueryType::Timestamp,count,
            }));
            for (i,op) in chunk.iter().enumerate() {
                let start=Instant::now();
                let writes=set.as_ref().map(|s|wgpu::ComputePassTimestampWrites {
                    query_set:s,beginning_of_pass_write_index:Some(i as u32*2),end_of_pass_write_index:Some(i as u32*2+1),
                });
                let mut pass=m.pass(enc,writes);
                m.dispatch(&mut pass,op.kernel,op.params,op.groups,op.indirect);
                drop(pass);
                if m.dev.isolated || !timestamps {
                    let done=std::mem::replace(enc,m.encoder()).finish();
                    let index=gpu.queue.submit(Some(done));
                    m.fenced_submissions.fetch_add(1,Ordering::Relaxed);
                    gpu.device.poll(wgpu::PollType::Wait {submission_index:Some(index),timeout:Some(super::super::CHUNK_WAIT)})?;
                    *self.host_seconds.entry(op.name()).or_default()+=start.elapsed().as_secs_f64();
                    self.extra_submits+=1;
                    self.extra_waits+=1;
                }
            }
            if let Some(set)=set {
                let buf=gpu.device.create_buffer(&wgpu::BufferDescriptor {label:Some("volume query results"),
                    size:u64::from(count)*8,usage:wgpu::BufferUsages::QUERY_RESOLVE|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false});
                enc.resolve_query_set(&set,0..count,&buf,0);
                self.batches.push((chunk.iter().map(|op|op.name()).collect(),buf));
            }
        }
        Ok(())
    }

    // Only the isolated diagnostic run polls between restart cycles. It
    // measures submit-through-fence time alongside the pass timestamps.
    pub fn finished(&mut self,m:&VolumeMatrix,enc:&mut wgpu::CommandEncoder) -> Result<bool> {
        let status=m.submit_and_read(std::mem::replace(enc,m.encoder()),&[(&m.buffers[6],0,4)])?;
        self.extra_submits+=1;
        self.extra_waits+=1;
        Ok(status[0]!=[0;4])
    }

    pub fn continuation(&mut self) {self.extra_submits+=1;self.extra_waits+=1;}

    pub fn report(self,m:&VolumeMatrix,stage:&str,iterations:usize) -> Result<()> {
        self.report_batch(m,stage,iterations,1)
    }

    pub fn report_batch(mut self,m:&VolumeMatrix,stage:&str,iterations:usize,rhs_count:usize) -> Result<()> {
        if !m.dev.profile {return Ok(());}
        let gpu=&m.dev.gpu;
        let mode=if self.batches.is_empty() {"submit_wait"} else {"timestamp"};
        if !self.batches.is_empty() {
            let parts=self.batches.iter().map(|(_,b)|(b,0,b.size())).collect::<Vec<_>>();
            let read=m.submit_and_read(m.encoder(),&parts)?;
            self.extra_submits+=1;
            self.extra_waits+=1;
            for ((names,_),raw) in self.batches.iter().zip(read) {
                for (name,pair) in names.iter().zip(raw.chunks_exact(16)) {
                    let ticks=u64::from_ne_bytes(pair[8..].try_into()?).wrapping_sub(u64::from_ne_bytes(pair[..8].try_into()?));
                    *self.seconds.entry(name).or_default()+=ticks as f64*f64::from(gpu.queue.get_timestamp_period())*1e-9;
                }
            }
        }
        if mode=="submit_wait" {self.seconds.clone_from(&self.host_seconds);}
        if m.dev.isolated {eprintln!("volume_fences stage={stage} rows={} seconds={:?}",m.plan.order.len(),self.host_seconds);}
        // The compute results and their staging copies share one submission.
        eprintln!("volume_kernels stage={stage} mode={mode} rows={} nnz={} fields={} patches={} iterations={iterations} rhs_count={rhs_count} dispatches={} submissions={} waits={} seconds={:?}",
            m.plan.order.len(),m.plan.slots.len(),m.plan.fields,m.plan.patches,self.dispatches,1+self.extra_submits,1+self.extra_waits,self.seconds);
        let mut bytes=m.plan.traffic(stage,iterations);
        if stage=="factor_solve" && m.plan.front.is_none() {
            for (class,count) in m.plan.traffic("factor",0) {*bytes.entry(class).or_default()+=count;}
        }
        for count in bytes.values_mut() {*count*=rhs_count as u64;}
        eprintln!("volume_operand_bytes stage={stage} rows={} bytes={bytes:?}",m.plan.order.len());
        Ok(())
    }
}
