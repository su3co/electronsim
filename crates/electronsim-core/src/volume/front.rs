//! Multifrontal LU for direct volume solves. A front owns a contiguous
//! group of pivots and passes its Schur complement to its unique parent.
//! All fronts at a tree height assemble and eliminate independently.
use super::pattern::Layout;
use anyhow::Result;
use crate::sparse::Pattern;
use std::collections::BTreeSet;

/// Factor entries beyond which the band solver is kept.
pub const MAX_FACTORS:u64=1<<27;

/// The dispatch ranges of a frontal plan, per level of the tree.
pub struct Fronts {
    pub levels:Vec<(u32,u32)>, pub assembly:Vec<(u32,u32)>, pub updates:Vec<(u32,u32)>, pub work:usize,
    pub factor_bytes:u64, pub assembly_bytes:u64, pub update_bytes:u64, pub forward_bytes:u64, pub backward_bytes:u64,
}

struct Front {
    first:usize, width:usize, variables:Vec<u32>, children:Vec<usize>,
    level:usize, base:usize, vector:usize,
}

impl Fronts {
    // Dissect the longest grid axis. The inherited minimum-degree order
    // breaks ties within a leaf and along each separator. The symbolic
    // fill below still includes every edge that crosses a separator.
    fn dissect(order:&mut [usize],xyz:&[[u32;3]]) {
        if order.len()<=32 {return;}
        let mut lo=[u32::MAX;3];let mut hi=[0;3];
        for &i in order.iter() {for k in 0..3 {lo[k]=lo[k].min(xyz[i][k]);hi[k]=hi[k].max(xyz[i][k]);}}
        let mut axis=0;
        for k in 1..3 {if hi[k]-lo[k]>hi[axis]-lo[axis] {axis=k;}}
        if hi[axis]-lo[axis]<2 {return;}
        let mid=lo[axis]+(hi[axis]-lo[axis])/2;
        order.sort_by_key(|&i|match xyz[i][axis].cmp(&mid) {
            std::cmp::Ordering::Less=>0,std::cmp::Ordering::Greater=>1,std::cmp::Ordering::Equal=>2,
        });
        let left=order.partition_point(|&i|xyz[i][axis]<mid);
        let right=order.partition_point(|&i|xyz[i][axis]!=mid);
        Self::dissect(&mut order[..left],xyz);
        Self::dissect(&mut order[left..right],xyz);
    }

    fn filled_columns(pattern:&Pattern,order:&[usize]) -> (Vec<usize>,Vec<Vec<u32>>,u64) {
        let n=pattern.n;
        let mut position=vec![0;n];
        for (i,&v) in order.iter().enumerate() {position[v]=i;}
        let mut columns=vec![BTreeSet::new();n];
        for &(a,b) in &pattern.entries {
            let (r,c)=(position[a as usize],position[b as usize]);
            if r!=c {columns[r.min(c)].insert(r.max(c) as u32);}
        }
        // In the filled graph a column's later neighbors form a clique.
        // Passing its tail to the first neighbor produces the same fill
        // without inserting all pairs of tail vertices into the graph.
        let mut filled=Vec::with_capacity(n);
        for j in 0..n {
            let col:Vec<_>=std::mem::take(&mut columns[j]).into_iter().collect();
            if let Some((&parent,tail))=col.split_first() {columns[parent as usize].extend(tail);}
            filled.push(col);
        }
        let work=filled.iter().map(|c|(c.len() as u64).pow(2)).sum();
        (position,filled,work)
    }

    pub fn plan(pattern:&Pattern,xyz:Option<&[[u32;3]]>) -> Result<Option<Layout>> {
        let n=pattern.n;
        let (mut order,_)=pattern.minimum_degree_order()?;
        let (mut position,mut filled,work)=Self::filled_columns(pattern,&order);
        if let Some(xyz)=xyz {
            let mut spatial=order.clone();
            Self::dissect(&mut spatial,xyz);
            let (pos,cols,spatial_work)=Self::filled_columns(pattern,&spatial);
            if spatial_work<work {order=spatial;position=pos;filled=cols;}
        }
        let mut fronts=Vec::new();
        let mut owner=vec![0;n];
        let (mut first,mut factors,mut workspace)=(0,0usize,0usize);
        while first<n {
            let mut last=first;
            // A parent contains its child's entire remaining clique. Small
            // amounts of extra fill let adjacent pivots share one dispatch.
            while last+1<n && last-first<15 && filled[last].first()==Some(&(last as u32+1))
                && filled[last+1].len()<=filled[last].len()+2 {last+=1;}
            let width=last-first+1;
            let mut variables:Vec<_>=(first as u32..=last as u32).collect();
            variables.extend_from_slice(&filled[last]);
            let size=variables.len();
            // Retain the band solver for structures whose dense frontal
            // workspace would exceed one GiB or the shader index range.
            if size>4096 || factors as u64+(size as u64).pow(2)>MAX_FACTORS {return Ok(None);}
            owner[first..=last].fill(fronts.len());
            fronts.push(Front {first,width,variables,children:vec![],level:0,base:factors,vector:workspace});
            factors+=size*size;
            workspace+=size;
            first=last+1;
        }
        for child in 0..fronts.len() {
            let f=&fronts[child];
            if let Some(&p)=f.variables.get(f.width) {
                let parent=owner[p as usize];
                let level=f.level+1;
                fronts[parent].level=fronts[parent].level.max(level);
                fronts[parent].children.push(child);
            }
        }
        let mut index=vec![0;9];
        let desc=index.len();
        index[7]=desc as u32;
        index.resize(desc+8*fronts.len(),0);
        let mut levels=vec![vec![];1+fronts.iter().map(|f|f.level).max().unwrap()];
        let mut tiles=vec![vec![];levels.len()];
        let mut assembly=vec![vec![];levels.len()];
        let mut factor_bytes=0;
        let mut assembly_bytes=0;
        let mut update_bytes=0;
        let mut forward_bytes=0;
        let mut backward_bytes=0;
        for (id,f) in fronts.iter().enumerate() {
            let rows=f.variables.len() as u64;
            let width=f.width as u64;
            // Count explicit storage operands, including cached reads. A
            // small front moves its whole matrix into and out of shared
            // memory once. Larger fronts update global factors in place.
            if rows<=32 {factor_bytes+=16*rows*rows;}
            // A front has at most sixteen pivots. Factor its two panels in
            // one group, then distribute the trailing product across tiles.
            let tail=rows-width;
            let tiled=rows>=64;
            if tiled {
                factor_bytes+=16*width*width+32*width*tail;
                for col in (f.width..f.variables.len()).step_by(16) {
                    for row in (f.width..f.variables.len()).step_by(16) {
                        tiles[f.level].extend([id as u32,row as u32,col as u32]);
                    }
                }
                update_bytes+=16*tail*tail+16*width*tail*tail.div_ceil(16);
            }
            let local_rhs=rows<=1024;
            forward_bytes+=8*rows+8*width;
            backward_bytes+=if local_rhs {24*width} else {48*width};
            // Wide fronts gather one ancestor value and index per tail row.
            backward_bytes+=if tiled && local_rhs {(12+8*width)*tail} else {20*width*tail};
            let upper=width*(width-1)/2;
            backward_bytes+=if local_rhs {8*upper} else {24*upper};
            let vars=index.len();
            index.extend(&f.variables);
            // A single group would gather an entire large child matrix.
            // Parent tiles own disjoint entries and sum children in order.
            let parallel=rows>=64 && !f.children.is_empty();
            if parallel {
                assembly_bytes+=16*rows*rows; // read and write each parent entry once
                for col in (0..f.variables.len()).step_by(16) {
                    for row in (0..f.variables.len()).step_by(16) {
                        assembly[f.level].extend([id as u32,row as u32,col as u32]);
                    }
                }
            }
            let kids=index.len();
            index.resize(kids+2*f.children.len(),0);
            for (i,&child) in f.children.iter().enumerate() {
                let cf=&fronts[child];
                index[kids+2*i]=child as u32;
                index[kids+2*i+1]=index.len() as u32;
                index.extend(cf.variables[cf.width..].iter().map(|v|f.variables.binary_search(v).unwrap() as u32));
                if parallel {
                    let start=index.len();
                    index.resize(start+f.variables.len(),u32::MAX);
                    for (i,&v) in cf.variables[cf.width..].iter().enumerate() {
                        index[start+f.variables.binary_search(&v).unwrap()]=cf.width as u32+i as u32;
                    }
                }
                let tail=(cf.variables.len()-cf.width) as u64;
                if parallel {
                    assembly_bytes+=8*rows*rows+8*tail*tail; // two map lookups per entry, then each child value
                } else {factor_bytes+=if rows<=32 {16*tail*tail} else {32*tail*tail};}
                forward_bytes+=if tiled && local_rhs {4*rows+8*tail} else if local_rhs {12*tail} else {28*tail};
            }
            levels[f.level].push(id as u32);
            let size=f.variables.len();
            index[desc+8*id..desc+8*(id+1)].copy_from_slice(&[f.base as u32,size as u32,f.width as u32,
                f.first as u32,vars as u32,kids as u32,f.children.len() as u32,f.vector as u32]);
            for i in 1..=f.width {
                let tail=(size-i) as u64;
                if rows>32 && !tiled {
                    factor_bytes+=8+16*tail+32*tail*tail;
                }
                forward_bytes+=if local_rhs {8*tail} else {24*tail};
            }
        }
        let ranges=levels.into_iter().map(|ids| {
            let range=(index.len() as u32,ids.len() as u32);
            index.extend(ids);
            range
        }).collect();
        let mut tile_ranges=|tiles:Vec<Vec<u32>>|tiles.into_iter().map(|words| {
            let range=(index.len() as u32,(words.len()/3) as u32);
            index.extend(words);
            range
        }).collect();
        let updates=tile_ranges(tiles);
        let assembly=tile_ranges(assembly);
        index[3]=index.len() as u32;
        index.extend(pattern.entries.iter().map(|&(r,c)| {
            let (r,c)=(position[r as usize],position[c as usize]);
            let f=&fronts[owner[r.min(c)]];
            let row=f.variables.binary_search(&(r as u32)).unwrap();
            let col=f.variables.binary_search(&(c as u32)).unwrap();
            (f.base+col*f.variables.len()+row) as u32
        }));
        let front=Fronts {levels:ranges,updates,assembly,work:workspace,factor_bytes,assembly_bytes,update_bytes,forward_bytes,backward_bytes};
        Ok(Some(Layout {index,order,slots:(0..pattern.len() as u32).collect(),coarse_slots:vec![],coarse_entries:0,
            longest:n as u32,patches:1,fields:0,factors,front:Some(front),inverse_tiles:0}))
    }
}
