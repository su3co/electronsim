//! Rectangular masks on the electrical tensor grid. Material is cell-centred,
//! dopants are nodal, and a metal or interface is a chain of complete edges.
use super::{Cell,Contact,Device,graded};
use anyhow::{Result,ensure,bail,Context};
use serde::{Serialize,Deserialize};

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(untagged)]
pub enum Axis {
    Lines(Vec<f64>),
    Graded {spacing:f64,max_spacing:f64,#[serde(default="super::growth")] growth:f64},
}

fn increasing(v:&[f64]) -> bool {
    v.len()>=2 && v.iter().all(|x|x.is_finite()) && v.windows(2).all(|s|s[1]>s[0])
}

impl Axis {
    fn lines(&self,mut required:Vec<f64>) -> Result<Vec<f64>> {
        ensure!(required.iter().all(|x|x.is_finite()),"region and segment coordinates must be finite");
        required.sort_by(f64::total_cmp);
        required.dedup();
        match self {
            Self::Lines(v)=>{
                ensure!(increasing(v),"mesh lines must be finite and strictly increasing");
                for x in required {ensure!(v.binary_search_by(|a|a.total_cmp(&x)).is_ok(),"region edge or contact coordinate {x} is missing from the mesh");}
                Ok(v.clone())
            }
            Self::Graded {spacing,max_spacing,growth}=>{
                ensure!(spacing.is_finite() && *spacing>0. && max_spacing.is_finite() && max_spacing>=spacing && growth.is_finite() && *growth>=1.,
                    "graded mesh needs positive spacing, max_spacing >= spacing and growth >= 1");
                ensure!(increasing(&required),"a mesh axis needs at least two distinct coordinates");
                ensure!(required.iter().all(|&x|x+spacing>x),"mesh spacing is below coordinate resolution");
                let fine=required.iter().map(|&x|(x,*spacing)).collect::<Vec<_>>();
                Ok(graded(&required,&fine,*growth,*max_spacing))
            }
        }
    }
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(untagged,deny_unknown_fields)]
pub enum Doping {
    Uniform(f64),
    Gaussian {peak:f64,center_y:f64,depth:f64,window:[f64;2],straggle:f64},
    Table {x:Vec<f64>,y:Vec<f64>,values:Vec<f64>},
}
impl Default for Doping {fn default()->Self {Self::Uniform(0.)}}

impl Doping {
    fn check(&self,rect:&Region)->Result<()> {
        let density=|v:f64|v.is_finite() && v>=0.;
        match self {
            Self::Uniform(v)=>ensure!(density(*v),"doping must be a finite nonnegative density"),
            Self::Gaussian {peak,center_y,depth,window,straggle}=>ensure!(density(*peak) && center_y.is_finite() && depth.is_finite() && *depth>0.
                && window.iter().all(|v|v.is_finite()) && window[0]<=window[1] && straggle.is_finite() && *straggle>0.,
                "Gaussian implant needs finite nonnegative peak, an ordered window and positive depth and straggle"),
            Self::Table {x,y,values}=>ensure!(increasing(x) && increasing(y) && x[0]<=rect.x[0] && x[x.len()-1]>=rect.x[1]
                && y[0]<=rect.y[0] && y[y.len()-1]>=rect.y[1] && x.len().checked_mul(y.len())==Some(values.len()) && values.iter().all(|&v|density(v)),
                "doping table must cover the region with increasing axes and one nonnegative density per node (x fastest)"),
        }
        Ok(())
    }
    fn at(&self,px:f64,py:f64)->f64 {
        match self {
            Self::Uniform(v)=>*v,
            Self::Gaussian {peak,center_y,depth,window,straggle}=>{
                let lateral=(window[0]-px).max(px-window[1]).max(0.);
                peak*(-((py-center_y)/depth).powi(2)-(lateral/straggle).powi(2)).exp()
            }
            Self::Table {x,y,values}=>{
                let pos=|axis:&[f64],v:f64| {
                    let i=axis.partition_point(|&a|a<v).saturating_sub(1).min(axis.len()-2);
                    (i,(v-axis[i])/(axis[i+1]-axis[i]))
                };
                let (ix,u)=pos(x,px); let (iy,v)=pos(y,py);
                let row=|j:usize|values[j*x.len()+ix]*(1.-u)+values[j*x.len()+ix+1]*u;
                row(iy)*(1.-v)+row(iy+1)*v
            }
        }
    }
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub x:[f64;2], pub y:[f64;2], pub material:String,
    pub permittivity:Option<f64>,
    #[serde(default)] pub donors:Doping, #[serde(default)] pub acceptors:Doping,
    #[serde(default)] pub add:bool,
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Electrode {
    pub name:String, pub from:[f64;2], pub to:[f64;2],
    pub barrier:Option<f64>,
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interface {
    pub from:[f64;2],pub to:[f64;2],
    #[serde(default)] pub fixed_charge:f64,
    #[serde(default)] pub velocity:f64,
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Regions {
    pub x:Axis,pub y:Axis,pub regions:Vec<Region>,pub contacts:Vec<Electrode>,
    #[serde(default)] pub interfaces:Vec<Interface>,
    #[serde(default)] pub reference:[Option<String>;2],
    pub width:f64,
}

/// Fixed elementary charges and SRH capture velocity integrated over the
/// Si/oxide edge length of each surface box, per cm of device width.
#[derive(Clone,Debug,Default)]
pub(crate) struct Surfaces {pub charge:Vec<f64>, pub capture:Vec<f64>}

impl Regions {
    pub(crate) fn build(&self) -> Result<(Device,Surfaces)> {
        ensure!(!self.regions.is_empty() && !self.contacts.is_empty() && self.width.is_finite() && self.width>0.,
            "regions need rectangles, contacts and a positive device width in cm");
        let axis=|a:&Axis,k:usize| {
            let mut edges:Vec<_>=self.regions.iter().flat_map(|r|if k==0 {r.x} else {r.y}).collect();
            for (from,to) in self.contacts.iter().map(|c|(c.from,c.to)).chain(self.interfaces.iter().map(|i|(i.from,i.to))) {
                edges.extend([from[k],to[k]]);
            }
            a.lines(edges)
        };
        let x=axis(&self.x,0)?; let y=axis(&self.y,1)?;
        let (nx,ny)=(x.len(),y.len());
        let nn=nx.checked_mul(ny).context("region mesh size overflow")?;
        let mut cells=vec![Cell::Void;(nx-1)*(ny-1)];
        let mut donors=vec![0.;nn]; let mut acceptors=vec![0.;nn];
        let indices=|a:&[f64],bounds:[f64;2]| (a.partition_point(|v|*v<bounds[0]),a.partition_point(|v|*v<bounds[1]));
        for r in &self.regions {
            ensure!(increasing(&r.x) && increasing(&r.y),"a rectangle must have positive width and height");
            let mat=match r.material.as_str() {
                "si"|"silicon"=>Cell::Silicon,
                "void"=>Cell::Void,
                "oxide"|"sio2"=>Cell::Insulator(r.permittivity.unwrap_or(3.9)),
                "insulator"=>Cell::Insulator(r.permittivity.context("an insulator needs relative permittivity")?),
                m=>bail!("unknown region material {m}"),
            };
            if let Cell::Insulator(e)=mat {ensure!(e.is_finite() && e>0.,"relative permittivity must be positive");}
            r.donors.check(r)?;r.acceptors.check(r)?;
            let (left,right)=indices(&x,r.x);let (top,bottom)=indices(&y,r.y);
            for iy in top..bottom {cells[iy*(nx-1)+left..iy*(nx-1)+right].fill(mat);}
            if mat!=Cell::Silicon {continue;}
            for iy in top..=bottom {for ix in left..=right {
                let i=ix+nx*iy;
                for (profile,density) in [(&r.donors,&mut donors[i]),(&r.acceptors,&mut acceptors[i])] {
                    let v=profile.at(x[ix],y[iy]);
                    *density=if r.add {*density+v} else {v};
                    ensure!(density.is_finite(),"overlapping dopants exceed floating-point range");
                }
            }}
        }
        // Walk the two cells beside each segment edge. Off-grid is void.
        let cell=|ix:isize,iy:isize| {
            if ix<0 || iy<0 || ix as usize>=nx-1 || iy as usize>=ny-1 {Cell::Void}
            else {cells[ix as usize+(nx-1)*iy as usize]}
        };
        let segment=|from:[f64;2],to:[f64;2]| -> Result<Vec<(usize,usize,f64,Cell,Cell)>> {
            let horizontal=from[1]==to[1];
            ensure!(horizontal!=(from[0]==to[0]),"a contact or interface must be a nonzero axis-aligned segment");
            let k=usize::from(!horizontal);
            let (along,across)=if horizontal {(&x,&y)} else {(&y,&x)};
            let j=across.partition_point(|v|*v<from[1-k]);
            let (start,end)=indices(along,[from[k].min(to[k]),from[k].max(to[k])]);
            Ok((start..end).map(|i| {
                let (ix,iy,stride)=if horizontal {(i,j,1)} else {(j,i,nx)};
                let n=ix+nx*iy; let a=ix as isize; let b=iy as isize;
                (n,n+stride,along[i+1]-along[i],cell(a,b),if horizontal {cell(a,b-1)} else {cell(a-1,b)})
            }).collect())
        };
        let mut contacts=vec![];
        for c in &self.contacts {
            ensure!(!c.name.is_empty() && !contacts.iter().any(|p:&Contact|p.name==c.name),"contacts need distinct nonempty names");
            ensure!(c.barrier.is_none_or(f64::is_finite),"nonfinite gate work function");
            let mut nodes=vec![];
            for (a,b,_,m,n) in segment(c.from,c.to)? {
                ensure!((m==Cell::Void)!=(n==Cell::Void),"contact {} must lie on an exposed material boundary",c.name);
                let inside=if m==Cell::Void {n} else {m};
                ensure!((inside==Cell::Silicon)==c.barrier.is_none(),"contact {} must be ohmic on silicon or a gate on an insulator",c.name);
                if nodes.is_empty(){nodes.push(a);} nodes.push(b);
            }
            contacts.push(Contact {name:c.name.clone(),barrier:c.barrier,nodes});
        }
        for name in self.reference.iter().flatten() {
            ensure!(contacts.iter().any(|c|&c.name==name && c.barrier.is_none()),"carrier reference {name} must be an ohmic contact");
        }
        let mut surfaces=Surfaces::default();
        if !self.interfaces.is_empty() {
            surfaces.charge=vec![0.;nn];surfaces.capture=vec![0.;nn];
            let mut used=std::collections::HashSet::new();
            for edge in &self.interfaces {
                ensure!(edge.fixed_charge.is_finite() && edge.velocity.is_finite() && edge.velocity>=0.,"invalid fixed interface charge or recombination velocity");
                for (a,b,len,m,n) in segment(edge.from,edge.to)? {
                    ensure!(matches!((m,n),(Cell::Silicon,Cell::Insulator(_))|(Cell::Insulator(_),Cell::Silicon)),"interface segment must separate silicon and insulator");
                    ensure!(used.insert((a,b)),"overlapping interface segments");
                    for i in [a,b] {surfaces.charge[i]+=edge.fixed_charge*0.5*len;surfaces.capture[i]+=edge.velocity*0.5*len;}
                }
            }
        }
        if surfaces.capture.iter().all(|&s|s==0.) {surfaces.capture.clear();}
        ensure!(cells.contains(&Cell::Silicon),"a transport device needs a silicon region");
        let dev=Device {x,y,z:vec![],cells,donors,acceptors,contacts,reference:self.reference.clone(),width:self.width};
        Ok((dev,surfaces))
    }
}
