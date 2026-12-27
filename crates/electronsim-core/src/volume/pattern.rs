//! A spatial patch becomes a band matrix after bandwidth ordering. Its
//! elimination stays inside the band, so equal-sized patches can execute
//! the same pivot loop without storing an instruction for every update.
use super::front::Fronts;
use anyhow::{Result,ensure};
use crate::sparse::Pattern;
use std::collections::{BTreeMap,VecDeque};

/// What the kernels of a volume solve read: the topology words (`index`),
/// the row order, and where every matrix entry goes.
pub struct Layout {
    pub index:Vec<u32>, pub order:Vec<usize>, pub slots:Vec<u32>,
    pub coarse_slots:Vec<u32>, pub coarse_entries:usize,
    pub longest:u32, pub patches:u32, pub fields:u32, pub factors:usize, pub front:Option<Fronts>, pub inverse_tiles:u32,
}

// Reverse Cuthill-McKee, separately in each connected component.
fn bandwidth_order(rows:&[usize],neighbors:&Graph,seen:&mut [bool]) -> Vec<usize> {
    let mut seeds=rows.to_vec();
    seeds.sort_by_key(|&i| neighbors.row(i).len());
    let mut order=Vec::with_capacity(rows.len());
    let mut queue=VecDeque::new();
    for seed in seeds {
        if seen[seed] {continue;}
        seen[seed]=true;
        queue.push_back(seed);
        while let Some(i)=queue.pop_front() {
            order.push(i);
            for &j in neighbors.row(i) {
                let j=j as usize;
                if !seen[j] {seen[j]=true;queue.push_back(j);}
            }
        }
    }
    order.reverse();
    order
}

// A volume has millions of short stencil rows. Build the symmetric graph
// in two flat allocations; an allocation for every row dominates ordering
// time even though only its few near neighbors enter the band.
struct Graph {offsets:Vec<usize>,columns:Vec<u32>}
impl Graph {
    fn row(&self,i:usize) -> &[u32] {&self.columns[self.offsets[i]..self.offsets[i+1]]}
}

fn neighbors(n:usize,edges:impl Iterator<Item=(usize,usize)>+Clone) -> Graph {
    let off_diagonal=edges.filter(|(r,c)| r!=c);
    let mut ends=vec![0usize;n+1];
    for (r,c) in off_diagonal.clone() {ends[r+1]+=1;ends[c+1]+=1;}
    for i in 0..n {ends[i+1]+=ends[i];}
    let mut cursor=ends[..n].to_vec();
    let mut columns=vec![0u32;ends[n]];
    for (r,c) in off_diagonal {
        columns[cursor[r]]=c as u32;cursor[r]+=1;
        columns[cursor[c]]=r as u32;cursor[c]+=1;
    }
    drop(cursor);
    // The two directed Jacobian entries often record the same undirected
    // edge. Remove duplicates in place, retaining ascending vertex IDs.
    let mut write=0;
    for i in 0..n {
        let start=ends[i];
        let end=ends[i+1];
        ends[i]=write;
        columns[start..end].sort_unstable();
        let mut previous=u32::MAX;
        for read in start..end {
            let j=columns[read];
            if j!=previous {columns[write]=j;write+=1;previous=j;}
        }
    }
    ends[n]=write;
    columns.truncate(write);
    for pair in ends.windows(2) {
        columns[pair[0]..pair[1]].sort_unstable_by_key(|&j| {
            let i=j as usize;
            (ends[i+1]-ends[i],j)
        });
    }
    Graph {offsets:ends,columns}
}

/// The bandwidth of a graph after its bandwidth ordering.
pub fn band_width(n:usize,edges:&[(usize,usize)]) -> usize {
    let graph=neighbors(n,edges.iter().copied());
    let order=bandwidth_order(&(0..n).collect::<Vec<_>>(),&graph,&mut vec![false;n]);
    let mut positions=vec![0;n];
    for (i,row) in order.into_iter().enumerate() {positions[row]=i;}
    edges.iter().map(|&(i,j)|positions[i].abs_diff(positions[j])).max().unwrap_or(0)
}

fn append(index:&mut Vec<u32>,slot:usize,words:impl IntoIterator<Item=u32>) {
    index[slot]=index.len() as u32;
    index.extend(words);
}

impl Layout {
    /// Operand bytes, counting the three operands of each band update. A
    /// cache hit still counts here. These are algorithmic rates, not DRAM
    /// counters. Exclude inactive columns and empty indirect dispatches.
    pub fn traffic(&self,stage:&str,iterations:usize) -> BTreeMap<&'static str,u64> {
        let n=self.order.len() as u64;
        let nnz=self.slots.len() as u64;
        let mut out=BTreeMap::new();
        let mut add=|name,bytes|*out.entry(name).or_default()+=bytes;
        let restarts=iterations.div_ceil(32).max(1) as u64;
        let applications=iterations as u64+restarts;
        if let Some(f)=&self.front {
            if stage=="factor" || stage=="factor_solve" {
                add("scatter",20*nnz);
                add("front_update",f.update_bytes);
                add("front_assemble",f.assembly_bytes);
                if stage=="factor" {add("front_factor",f.factor_bytes);}
                else {
                    add("front_factor_forward",f.factor_bytes+f.forward_bytes);
                    add("direct_substitute",f.backward_bytes);
                }
            } else {add("direct_substitute",f.forward_bytes+f.backward_bytes);}
            return out;
        }
        let start=self.index[2] as usize;
        let num=self.patches as usize+usize::from(self.fields!=0);
        for (i,d) in self.index[start..start+4*num].chunks_exact(4).enumerate() {
            let size=u64::from(d[1]);
            let bw=u64::from(d[2]);
            let tail=(size-bw)*bw + bw*bw.saturating_sub(1)/2;
            if stage=="factor" {
                let square=(size-bw)*bw*bw + bw*bw.saturating_sub(1)*(2*bw).saturating_sub(1)/6;
                add("factor",8*size+16*tail+24*square);
                if (15..=512).contains(&bw) && size>=32 {
                    let last=size%16;
                    add("invert_diagonal",16*((size/16)*256+last*last));
                }
            } else {
                let name=if self.fields==0 {"direct_substitute"} else if i==self.patches as usize {"coarse_substitute"} else {"patch_substitute"};
                let traffic=if bw<=512 || size<=1024 {
                    // Each triangular coefficient comes from storage once.
                    // Pivot updates use shared memory until the chunk ends;
                    // successive chunks overlap by at most one bandwidth.
                    let chunks=size.div_ceil(512);
                    let windows=size+(1..chunks).map(|i|bw.min(size-i*512)).sum::<u64>();
                    let diag=if bw>=15 && size>=32 {16*size} else {8*size};
                    16*tail+diag+32*windows
                } else {40*size+48*tail};
                add(name,traffic*if self.fields==0 {1} else {applications});
            }
        }
        if stage=="factor" {
            let entries=nnz+self.coarse_entries as u64;
            let start=self.index[3] as usize;
            let kept=self.index[start..start+entries as usize].iter().filter(|&&i|i!=u32::MAX).count();
            add("scatter",4*entries+16*kept as u64);
        } else if self.fields>0 {
            add("matvec",(20*nnz+16*n)*applications+8*n*restarts);
            add("restrict_rhs",(12*n+16*u64::from(self.fields))*applications);
            add("lift",(24*nnz+24*n)*applications);
            let dots=(0..iterations).map(|i|(i%32+1) as u64).sum::<u64>();
            let tiles=u64::from(super::tiles(n));
            let it=iterations as u64;
            add("partial_dot",(44*n+16*tiles)*dots);
            add("finish_dot",(16*tiles+48)*dots);
            add("project",28*n*applications+16*n*it+16*n*dots+8*tiles*applications);
            add("rotate",8*tiles*applications);
            add("publish_column",16*n*applications+8*n*it+16*n*restarts);
        }
        out
    }

    pub fn new(p:&Pattern,groups:Option<&[usize]>,xyz:Option<&[[u32;3]]>) -> Result<Self> {
        let n=p.n;
        ensure!(n>0 && n<u32::MAX as usize/40 && p.len()<u32::MAX as usize,"volume matrix exceeds 32-bit shader indices");
        ensure!(groups.is_none_or(|g|g.len()==n),"volume patch groups must cover every matrix row");
        if groups.is_none() && (128..=20000).contains(&n) {
            ensure!(xyz.is_none_or(|c|c.len()==n),"grid coordinates must cover the matrix rows");
            if let Some(plan)=Fronts::plan(p,xyz)? {return Ok(plan);}
        }
        Self::band(p,groups)
    }

    /// One band per patch, and a band for the coarse matrix.
    pub fn band(p:&Pattern,groups:Option<&[usize]>) -> Result<Self> {
        let n=p.n;
        let block=|i:usize|groups.map_or(0,|g|g[i]/3);
        let mut patches=BTreeMap::<usize,Vec<usize>>::new();
        let mut fields=BTreeMap::new();
        let mut field=vec![0;n];
        for i in 0..n {
            patches.entry(block(i)).or_default().push(i);
            if let Some(g)=groups {
                let next=fields.len();
                field[i]=*fields.entry(g[i]).or_insert(next);
            }
        }
        let nf=fields.len();
        let nb=patches.len();
        let pairs=||p.entries.iter().map(|&(r,c)|(r as usize,c as usize));
        let graph=neighbors(n,pairs().filter(|&(r,c)| block(r)==block(c)));
        let mut seen=vec![false;n];
        let mut order=vec![];
        let mut bands=vec![];
        for rows in patches.values() {
            let start=order.len();
            order.extend(bandwidth_order(rows,&graph,&mut seen));
            bands.push((start,rows.len(),0usize));
        }
        drop(graph);
        let mut position=vec![0;n];
        let mut owner=vec![0;n];
        for (b,&(s,len,_)) in bands.iter().enumerate() {
            for i in s..s+len {position[order[i]]=i;owner[i]=b;}
        }
        let longest=bands.iter().map(|b|b.1).max().unwrap() as u32;
        let mut coarse=Pattern::stencil(nf);
        let coarse_slots=if nf>0 {
            pairs().map(|(r,c)|coarse.slot(field[r],field[c]) as u32).collect()
        } else {vec![]};
        let cg=neighbors(nf,coarse.entries.iter().map(|&(r,c)|(r as usize,c as usize)));
        let co=bandwidth_order(&(0..nf).collect::<Vec<_>>(),&cg,&mut vec![false;nf]);
        let mut cf=vec![0;nf];
        for (i,&c) in co.iter().enumerate() {cf[c]=i;}
        let (starts,entries)=p.compressed(|r,c|(position[r as usize],position[c as usize] as u32));
        let slots=entries.iter().map(|e|e.1).collect();
        if nf>0 {bands.push((n,nf,0));}
        let all=|| starts.windows(2).enumerate().flat_map(|(r,w)|entries[w[0]..w[1]].iter().map(move |e|(r,e.0 as usize)))
            .chain(coarse.entries.iter().map(|&(r,c)|(n+cf[r as usize],n+cf[c as usize])));
        let block_of=|i:usize|if i<n {owner[i]} else {nb};
        for (r,c) in all() {
            let b=block_of(r);
            if b==block_of(c) {bands[b].2=bands[b].2.max(r.abs_diff(c));}
        }
        let mut desc=vec![];
        let mut bases=vec![];
        let mut factors=0u64;
        for &(s,len,w) in &bands {
            bases.push(factors);
            desc.extend([s as u32,len as u32,w as u32,factors as u32]);
            factors+=len as u64*(2*w+1) as u64;
            ensure!(factors<u32::MAX as u64,"patch factors require {} GiB and exceed 32-bit storage indices",factors*8/(1<<30));
        }
        let mut index=vec![0;8];
        append(&mut index,0,starts.iter().map(|&i|i as u32));
        append(&mut index,1,entries.iter().map(|e|e.0));
        append(&mut index,2,desc);
        append(&mut index,3,all().map(|(r,c)| {
            let b=block_of(r);
            if b!=block_of(c) {return u32::MAX;}
            let (s,_,w)=bands[b];
            (bases[b] as usize+(c-s)*(2*w+1)+(r+w-c)) as u32
        }));
        let mut members=vec![vec![];nf];
        if nf>0 {
            append(&mut index,4,order.iter().map(|&r|cf[field[r]] as u32));
            for (i,&r) in order.iter().enumerate() {members[cf[field[r]]].push(i as u32);}
        }
        let mut start=0;
        append(&mut index,5,std::iter::once(0).chain(members.iter().map(|v| {start+=v.len() as u32;start})));
        append(&mut index,6,members.into_iter().flatten());
        let tiles:Vec<_>=bands.iter().enumerate().filter(|(_,(_,size,w))|*size>=32 && (15..=512).contains(w))
            .flat_map(|(id,&(_,len,_))|(0..len).step_by(16).map(move |first|[id as u32,first as u32])).collect();
        let inverse_tiles=tiles.len() as u32;
        append(&mut index,7,tiles.into_iter().flatten());
        ensure!(index.len()<u32::MAX as usize,"volume topology exceeds 32-bit indices");
        Ok(Self {front:None,inverse_tiles,longest,index,order,slots,coarse_slots,coarse_entries:coarse.len(),patches:nb as u32,fields:nf as u32,factors:factors as usize})
    }
}
