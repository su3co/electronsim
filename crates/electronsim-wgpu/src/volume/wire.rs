//! Count the DC stencil of a rectangular wire one patch shape at a time.
//! The fine-grid matrix is never materialized. Its repeated interior patches
//! have identical row order, neighbors and band factors.
use super::{VolumeDevice,VolumeMatrix,INDIRECT_BYTES};
use super::pattern::band_width;
use anyhow::{Result,ensure};
use std::collections::{BTreeSet,HashMap};

struct Patch {
    first:[Option<[usize;3]>;2],
    rows:usize, entries:usize, factors:u64, inverse_tiles:usize,
    faces:[Vec<u8>;6],
}

fn inverse_tiles(rows:usize,width:usize) -> usize {
    if rows>=32 && (15..=512).contains(&width) {rows.div_ceil(16)} else {0}
}

impl Patch {
    // x tags: 0 extension, 1 gate, 2 end contact. The two transverse
    // axes use 0 for oxide, 1 for silicon (including its surface), 2
    // for the outside face. The packed masks describe free field rows.
    fn new(axes:[&[u8];3],coupled:bool) -> Self {
        let [nx,ny,nz]=axes.map(|a|a.len());
        let mut masks=Vec::with_capacity(nx*ny*nz);
        let mut faces:[Vec<u8>;6]=Default::default();
        let mut first=[None;2];
        let mut counts=[0;2];
        let mut ids=Vec::with_capacity(nx*ny*nz);
        for (z,&az) in axes[2].iter().enumerate() {
            for (y,&ay) in axes[1].iter().enumerate() {
                for (x,&ax) in axes[0].iter().enumerate() {
                    let silicon=ay==1 && az==1;
                    let held=ax==2 && silicon || ax==1 && (ay==2 || az==2);
                    let mask=if held {0} else if coupled && silicon {3} else {1};
                    masks.push(mask);
                    ids.push(counts);
                    let pos=[x,y,z];
                    for field in 0..2 {
                        if mask & (1<<field)!=0 {first[field].get_or_insert(pos);counts[field]+=1;}
                    }
                    for (axis,n) in [nx,ny,nz].into_iter().enumerate() {
                        if pos[axis]==0 {faces[2*axis].push(mask);}
                        if pos[axis]+1==n {faces[2*axis+1].push(mask);}
                    }
                }
            }
        }
        let mut edges=Vec::new();
        let mut entries=0;
        for (i,&mask) in masks.iter().enumerate() {
            let [p,c]=ids[i];
            let c=c+counts[0];
            if mask==0 {continue;}
            entries+=1;
            if mask==3 {edges.push((p,c));entries+=3;}
            for (pos,step) in [(i%nx,1),(i/nx%ny,nx),(i/(nx*ny),nx*ny)] {
                if pos==0 {continue;}
                let j=i-step;
                let common=mask&masks[j];
                if common==0 {continue;}
                let [q,d]=ids[j];
                edges.push((p,q));
                entries+=2;
                if common==3 {
                    let d=d+counts[0];
                    edges.extend([(c,d),(c,q),(d,p)]);
                    entries+=4;
                }
            }
        }
        let rows=counts.iter().sum();
        let width=band_width(rows,&edges);
        Self {first,rows,entries,factors:rows as u64*(2*width+1) as u64,inverse_tiles:inverse_tiles(rows,width),faces}
    }
}

impl VolumeDevice {
    /// Wire axes tag gate/end and silicon/outside nodes. Only the small
    /// coarse graph and one copy of each distinct fine patch are ordered.
    pub fn wire_dc_bytes(&self,axes:[&[u8];3],side:usize) -> Result<u64> {
        let mut persistent=0;
        let mut largest=0;
        for coupled in [false,true] {
            let (buffers,rows)=self.wire_matrix_bytes(axes,side,coupled)?;
            persistent+=buffers;
            largest=largest.max(rows);
        }
        Ok(persistent+8*largest as u64+12)
    }

    fn wire_matrix_bytes(&self,axes:[&[u8];3],side:usize,coupled:bool) -> Result<(u64,usize)> {
        let [nx,ny,_]=axes.map(|a|a.len());
        let [bx,by,bz]=axes.map(|a|a.len().div_ceil(side));
        let mut types=HashMap::new();
        let mut shapes=Vec::new();
        let mut patches=Vec::with_capacity(bx*by*bz);
        let mut first_rows=Vec::new();
        let (mut rows,mut entries,mut tiles_count,mut factors,mut active)=(0,0,0,0,0);
        for (k,z) in axes[2].chunks(side).enumerate() {
            for (j,y) in axes[1].chunks(side).enumerate() {
                for (i,x) in axes[0].chunks(side).enumerate() {
                    let key=[x,y,z];
                    let shape=*types.entry(key).or_insert_with(|| {shapes.push(Patch::new(key,coupled));shapes.len()-1});
                    let p=&shapes[shape];
                    for (field,pos) in p.first.iter().enumerate() {
                        if let Some([u,v,w])=pos {
                            let node=i*side+u+nx*(j*side+v+ny*(k*side+w));
                            first_rows.push((field,node,patches.len()));
                        }
                    }
                    patches.push(shape);
                    rows+=p.rows;
                    entries+=p.entries;
                    factors+=p.factors;
                    tiles_count+=p.inverse_tiles;
                    active+=usize::from(p.rows>0);
                }
            }
        }
        // Most rejected candidates already exceed the factor bindings
        // before adding the coarse LU. Avoid constructing their graphs.
        self.check_factor_bytes(8*factors)?;
        first_rows.sort_unstable();
        let fields=first_rows.len();
        let mut ids=vec![[usize::MAX;2];patches.len()];
        for (id,(field,_,patch)) in first_rows.into_iter().enumerate() {ids[patch][field]=id;}
        let mut coarse=vec![BTreeSet::new();fields];
        let mut connect=|a:usize,b:usize| {coarse[a].insert(b);};
        let mut interfaces=HashMap::new();
        for (i,&shape) in patches.iter().enumerate() {
            let [p,c]=ids[i];
            if p!=usize::MAX {connect(p,p);}
            if c!=usize::MAX {connect(c,c);connect(p,c);connect(c,p);}
            for (axis,(pos,stride)) in [(i%bx,1),(i/bx%by,bx),(i/(bx*by),bx*by)].into_iter().enumerate() {
                if pos==0 {continue;}
                let neighbor=i-stride;
                let other=patches[neighbor];
                let (potential,carrier)=*interfaces.entry((axis,shape,other)).or_insert_with(|| {
                    let face=shapes[shape].faces[2*axis].iter().zip(&shapes[other].faces[2*axis+1]);
                    (face.clone().filter(|(a,b)|*a & *b!=0).count(),face.filter(|(a,b)|*a & *b==3).count())
                });
                let [q,d]=ids[neighbor];
                if potential>0 {connect(p,q);connect(q,p);entries+=2*potential;}
                if carrier>0 {connect(c,d);connect(d,c);connect(c,q);connect(d,p);entries+=4*carrier;}
            }
        }
        let coarse_edges:Vec<_>=coarse.iter().enumerate().flat_map(|(i,s)|s.iter().map(move |&j|(i,j))).collect();
        let coarse_entries=coarse_edges.len();
        let width=band_width(fields,&coarse_edges);
        factors+=fields as u64*(2*width+1) as u64;
        tiles_count+=inverse_tiles(fields,width);
        // Eight offsets, CSR starts/columns, four words per band, scatter
        // slots, field membership and the two-word occupied tile schedule.
        let index=8+(rows+1)+entries+4*(active+1)+(entries+coarse_entries)+rows+(fields+1)+rows+2*tiles_count;
        ensure!(index<u32::MAX as usize && factors<u64::from(u32::MAX),"wire topology or factors exceed 32-bit storage indices");
        let sizes=VolumeMatrix::sizes(self,rows,active,fields,entries+coarse_entries,index,factors,0,true)?;
        let resident=INDIRECT_BYTES+sizes.iter().map(|v|v.max(&16).next_multiple_of(16)).sum::<u64>();
        Ok((resident,rows))
    }
}
