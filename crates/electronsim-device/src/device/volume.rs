//! Transverse slabs of a tensor-product box grid. Geometric coefficients are
//! divided by the active width, as in the planar transport and contact code.
use super::{Cell,Contact,Device,Edge,Geometry,Mosfet};
use crate::material::EPS0;
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtrudedMosfet {
    pub mosfet:Mosfet,
    pub planes:usize,
    #[serde(default)] pub trench_width:f64,
    pub trench_depth:Option<f64>,
}

impl ExtrudedMosfet {
    pub fn build(&self,gap:f64) -> Result<Device> {
        ensure!(self.planes>=2 && self.mosfet.width.is_finite() && self.mosfet.width>0.,"the active width needs at least two planes and positive width");
        ensure!(self.trench_width.is_finite() && self.trench_width>=0.,"trench_width must be finite and nonnegative");
        let trench=self.trench_width>0.;
        let depth=self.trench_depth.unwrap_or(self.mosfet.junction_depth);
        ensure!(!trench || (depth>0. && depth<self.mosfet.depth),"trench_depth must be inside the substrate");
        let mut d=self.mosfet.build_section(gap,None,trench.then_some(depth))?;
        let plane=d.nx()*d.ny();
        let width=d.width;
        let mut z:Vec<_>=(0..self.planes).map(|i| width*0.5*(1.-(std::f64::consts::PI*i as f64/(self.planes-1) as f64).cos())).collect();
        if trench {
            let dx=width.min(self.trench_width)/(self.planes-1) as f64;
            let outer=super::graded(&[0.,self.trench_width],&[(0.,dx)],1.5,self.trench_width/3.);
            z=outer[1..].iter().rev().map(|v| -v).chain(z).chain(outer[1..].iter().map(|v| width+v)).collect();
        }
        let silicon=d.cells.clone();
        let mut isolation=silicon.clone();
        for (i,c) in isolation.iter_mut().enumerate() {
            if *c==Cell::Silicon && d.y[i/(d.nx()-1)]<depth {*c=Cell::Insulator(3.9);}
        }
        d.cells.clear();
        for w in z.windows(2) {d.cells.extend_from_slice(if w[0]<0. || w[1]>width {&isolation} else {&silicon});}
        for contact in &mut d.contacts {
            let section=std::mem::take(&mut contact.nodes);
            for (iz,&pos) in z.iter().enumerate() {
                if pos>=0. && pos<=width || contact.barrier.is_some() || contact.name=="body" {
                    contact.nodes.extend(section.iter().map(|n| n+iz*plane));
                }
            }
        }
        d.donors=d.donors.repeat(z.len());
        d.acceptors=d.acceptors.repeat(z.len());
        d.z=z;
        Ok(d)
    }
}

impl Device {
    pub(crate) fn depth(&self,i:usize,surface:usize) -> f64 {
        let (nx,ny)=(self.nx(),self.ny());
        let dy=self.y[(i/nx)%ny]-self.y[(surface/nx)%ny];
        let dz=if self.z.is_empty() {0.} else {self.z[i/(nx*ny)]-self.z[surface/(nx*ny)]};
        dy.hypot(dz)
    }

    pub(crate) fn lateral(&self,e:&Edge,g:&Geometry) -> bool {
        let stride=e.b-e.a;
        if self.z.is_empty() || stride==1 {return stride==1;}
        // Treat transport parallel to the nearest interface as tangential.
        let normal=g.normal[e.a].or(g.normal[e.b]);
        normal.is_some_and(|(_,a,b,_)| {
            let transverse=a/(self.nx()*self.ny())!=b/(self.nx()*self.ny());
            transverse==(stride==self.nx())
        })
    }

    pub(super) fn volume_geometry(&self,eps:f64) -> Geometry {
        let (nx,ny)=(self.nx(),self.ny());
        let plane=nx*ny;
        let cells=(nx-1)*(ny-1);
        let n=self.nodes();
        let mut g=Geometry {exists:vec![false;n],semi:vec![false;n],area:vec![0.;n],edges:vec![],
            interface_length:vec![0.;n],interface_eps:vec![0.;n],normal:vec![None;n]};
        for (iz,span) in self.z.windows(2).enumerate() {
            let layer=&self.cells[iz*cells..(iz+1)*cells];
            let xy=self.section_geometry(layer,eps);
            let dz=span[1]-span[0];
            let half=0.5*dz/self.width;
            for off in [iz*plane,(iz+1)*plane] {
                for j in 0..plane {
                    let k=off+j;
                    g.exists[k]|=xy.exists[j];
                    g.semi[k]|=xy.semi[j];
                    g.area[k]+=half*xy.area[j];
                    g.interface_length[k]+=half*xy.interface_length[j];
                    g.interface_eps[k]+=half*xy.interface_length[j]*xy.interface_eps[j];
                    if let Some((surf,a,b,inv))=xy.normal[j] {
                        let candidate=off+surf;
                        if g.normal[k].is_none_or(|(old,_,_,_)| self.depth(k,candidate)<self.depth(k,old)) {
                            g.normal[k]=Some((candidate,off+a,off+b,inv));
                        }
                    }
                }
                g.edges.extend(xy.edges.iter().map(|e| Edge {a:off+e.a,b:off+e.b,len:e.len,
                    c_eps:half*e.c_eps,c_semi:half*e.c_semi,c_insulator:half*e.c_insulator}));
            }
            // Four adjacent cell quarters make the face of a z-directed box edge.
            let mut face=vec![[0.;3];plane];
            for (c,&material) in layer.iter().enumerate() {
                if material==Cell::Void {continue;}
                let (x,y)=(c%(nx-1),c/(nx-1));
                let quarter=(self.x[x+1]-self.x[x])*(self.y[y+1]-self.y[y])/(4.*self.width);
                let dielectric=match material {Cell::Silicon=>eps,Cell::Insulator(r)=>r*EPS0,Cell::Void=>unreachable!()};
                for j in [x+nx*y,x+1+nx*y,x+nx*(y+1),x+1+nx*(y+1)] {
                    face[j][0]+=quarter*dielectric;
                    face[j][if material==Cell::Silicon {1} else {2}]+=quarter;
                }
                if iz==0 {continue;}
                let previous=self.cells[(iz-1)*cells+c];
                let (direction,oxide)=match (previous,material) {
                    (Cell::Insulator(r),Cell::Silicon)=>(1isize,r),
                    (Cell::Silicon,Cell::Insulator(r))=>(-1,r),
                    _=>continue,
                };
                for j in [x+nx*y,x+1+nx*y,x+nx*(y+1),x+1+nx*(y+1)] {
                    let surf=j+iz*plane;
                    g.interface_length[surf]+=quarter;
                    g.interface_eps[surf]+=quarter*oxide*EPS0;
                    let mut k=iz;
                    loop {
                        let next=k.checked_add_signed(direction).filter(|&s| s<self.z.len() && self.cells[k.min(s)*cells+c]==Cell::Silicon);
                        let near=if k==iz {k} else {k.checked_add_signed(-direction).unwrap()};
                        let far=next.unwrap_or(k);
                        let node=j+k*plane;
                        let depth=(self.z[k]-self.z[iz]).abs();
                        if near!=far && g.normal[node].is_none_or(|(s,_,_,_)| {
                            let dy=self.y[(j/nx)%ny]-self.y[(s/nx)%ny];
                            depth<dy.hypot(self.z[k]-self.z[s/plane])
                        }) {
                            g.normal[node]=Some((surf,j+near*plane,j+far*plane,1./(self.z[far]-self.z[near]).abs()));
                        }
                        match next {Some(s)=>k=s,None=>break}
                    }
                }
            }
            for (j,[dielectric,semi,insulator]) in face.into_iter().enumerate().filter(|(_,f)| f[0]>0.) {
                g.edges.push(Edge {a:j+iz*plane,b:j+(iz+1)*plane,len:dz,
                    c_eps:dielectric/dz,c_semi:semi/dz,c_insulator:insulator/dz});
            }
        }
        for (v,a) in g.interface_eps.iter_mut().zip(&g.interface_length) {if *a>0. {*v/=a;}}
        g
    }
}

/// Rectangular silicon wire. Source and drain terminate the wire. Gate metal
/// covers the four external oxide faces over the central length.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct Wire {
    pub gate_length:f64, pub extension:f64, pub width:f64, pub height:f64, pub oxide_thickness:f64,
    pub gate_barrier:f64, pub channel_doping:f64, pub well_doping:f64, pub junction_spread:f64,
    pub spacing:f64,
}

impl Default for Wire {
    fn default() -> Self {
        Self {gate_length:3e-6,extension:1.2e-6,width:8e-7,height:8e-7,oxide_thickness:1e-7,
            gate_barrier:0.5,channel_doping:1e17,well_doping:2e19,junction_spread:2e-7,spacing:2e-7}
    }
}

impl Wire {
    pub(crate) fn axes(&self) -> Result<[Vec<f64>;3]> {
        ensure!([self.gate_length,self.extension,self.width,self.height,self.oxide_thickness,self.channel_doping,
            self.well_doping,self.junction_spread,self.spacing].iter().all(|v| v.is_finite() && *v>0.) &&
            self.gate_barrier.is_finite(),"wire dimensions, spacing and dopings must be positive and finite");
        let left=self.extension;
        let right=left+self.gate_length;
        let axis=|breaks:&[f64]| super::graded(breaks,&[],1.,self.spacing);
        let x=axis(&[0.,left,right,right+left]);
        let cross=|size:f64| axis(&[-self.oxide_thickness,0.,size,size+self.oxide_thickness]);
        Ok([x,cross(self.height),cross(self.width)])
    }

    pub fn build(&self) -> Result<Device> {
        let [x,y,z]=self.axes()?;
        let left=self.extension;
        let right=left+self.gate_length;
        let (nx,ny,nz)=(x.len(),y.len(),z.len());
        let mut contacts=vec![
            Contact {name:"source".into(),nodes:vec![],barrier:None},
            Contact {name:"drain".into(),nodes:vec![],barrier:None},
            Contact {name:"gate".into(),nodes:vec![],barrier:Some(self.gate_barrier)}];
        let mut donors=Vec::new();
        let mut acceptors=Vec::new();
        let mut cells=Vec::new();
        for (k,&w) in z.iter().enumerate() {
            for (j,&v) in y.iter().enumerate() {
                for (i,&u) in x.iter().enumerate() {
                    let node=i+nx*(j+ny*k);
                    let core=(0.0..=self.height).contains(&v) && (0.0..=self.width).contains(&w);
                    if core && (i==0 || i+1==nx) {contacts[usize::from(i!=0)].nodes.push(node);}
                    if (left..=right).contains(&u) && (j==0 || k==0 || j+1==ny || k+1==nz) {
                        contacts[2].nodes.push(node);
                    }
                    if i+1<nx && j+1<ny && k+1<nz {
                        cells.push(if v>=0. && v<self.height && w>=0. && w<self.width {Cell::Silicon} else {Cell::Insulator(3.9)});
                    }
                    let distance=(u-left).min(right-u).max(0.);
                    donors.push(if core {self.well_doping*(-(distance/self.junction_spread).powi(2)).exp()} else {0.});
                    acceptors.push(if core {self.channel_doping} else {0.});
                }
            }
        }
        Ok(Device {x,y,z,cells,donors,acceptors,contacts,reference:[None,Some("source".into())],width:self.width})
    }
}
