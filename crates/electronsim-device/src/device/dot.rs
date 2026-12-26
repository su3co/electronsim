//! Patterned planar MOS dot. The reservoir gates reach the end contacts.
use super::{Cell,Contact,Device};
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(default,deny_unknown_fields)]
pub struct QuantumDot {
    /// Signed elementary charges per square cm and common metal offset in volts.
    pub fixed_interface_charge:f64, pub flatband_offset:f64,
    pub interface_valleys:bool,
    pub reservoir:Reservoir,
    pub reservoir_gap:Option<[f64;2]>,
    pub screening_load:Option<f64>,
    pub edge_refinement:Option<usize>, pub island:Option<Island>,
    pub gate_layers:Vec<GateLayer>,
    pub double:bool, pub common_top:bool, pub states:usize, pub region:Option<[[f64;2];3]>,
    pub plunger_length:f64, pub gate_width:f64, pub barrier_length:f64, pub center_length:f64,
    pub gap:f64, pub lead_length:f64, pub margin:f64, pub oxide_thickness:f64, pub depth:f64,
    pub spacing:f64, pub vertical_spacing:f64, pub gate_barrier:f64, pub contact_doping:f64,
}

#[derive(Clone,Copy,Debug,Default,PartialEq,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum Reservoir {#[default] Bulk,Sheet}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Island {
    #[serde(default)] pub adaptive_basis:bool,
    pub electrons:usize,
    #[serde(default="spin_and_valley")] pub multiplicity:usize,
    pub metal_disk:Option<MetalDisk>,
}

fn spin_and_valley() -> usize {4}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetalDisk {pub center:[f64;3],pub radius:f64}

/// Each dielectric runs up from the previous plane (silicon for the first).
/// Rectangles on its top face may extend up into the next slab.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GateLayer {
    #[serde(default)] pub dielectric_regions:Vec<DielectricRegion>,
    pub thickness:f64, pub material:Option<Dielectric>, pub permittivity:Option<f64>, pub gates:Vec<GatePatch>,
}

/// Rectangular dielectric footprints spanning the layer, e.g. a local oxide coat.
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DielectricRegion {pub x:Option<[f64;2]>, pub z:Option<[f64;2]>, pub permittivity:f64}

#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(rename_all="lowercase")]
pub enum Dielectric {SiO2,Al2O3}

impl GateLayer {
    fn relative_permittivity(&self) -> Result<f64> {
        let value=self.permittivity.or(self.material.map(|m|match m {Dielectric::SiO2=>3.9,Dielectric::Al2O3=>9.0}))
            .ok_or_else(||anyhow::anyhow!("gate layer needs a material or relative permittivity"))?;
        ensure!(value.is_finite() && value>0.,"gate layer needs a positive relative permittivity");
        Ok(value)
    }
}

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatePatch {
    pub name:String, pub x:Option<[f64;2]>, pub z:Option<[f64;2]>,
    #[serde(default)] pub metal_thickness:f64,
}

// A footprint boundary and a nominal device edge can round to slightly
// different coordinates. Use the grid merge tolerance for membership too.
const EDGE_TOLERANCE:f64=1e-10;

fn in_patch(coord:f64,bounds:Option<[f64;2]>,spacing:f64) -> bool {
    let tol=spacing*EDGE_TOLERANCE;
    bounds.is_none_or(|[lo,hi]|lo-tol<=coord && coord<=hi+tol)
}

fn add_edges(mut breaks:Vec<f64>,extra:impl Iterator<Item=f64>,spacing:f64,refinement:Option<usize>) -> Result<Vec<f64>> {
    breaks.extend(extra);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup_by(|a,b|(*a-*b).abs()<spacing*EDGE_TOLERANCE);
    axis(&breaks,spacing,refinement)
}

impl Default for QuantumDot {
    fn default() -> Self {
        Self {fixed_interface_charge:0.,flatband_offset:0.,interface_valleys:false,reservoir:Reservoir::Bulk,reservoir_gap:None,screening_load:None,edge_refinement:None,island:None,gate_layers:vec![],double:false,common_top:false,states:4,region:None,plunger_length:20e-7,gate_width:22e-7,
            barrier_length:10e-7,center_length:12e-7,gap:3e-7,lead_length:15e-7,margin:8e-7,
            oxide_thickness:5e-7,depth:16e-7,spacing:3e-7,vertical_spacing:2e-7,gate_barrier:0.1,contact_doping:1e19}
    }
}

/// Mirror the positive grid exactly, including the metal edges.
fn symmetric(positive:Vec<f64>) -> Vec<f64> {
    positive[1..].iter().rev().map(|&v|-v).chain(positive.iter().copied()).collect()
}

fn axis(breaks:&[f64],h:f64,refinement:Option<usize>) -> Result<Vec<f64>> {
    let mut out=vec![breaks[0]];
    for b in breaks.windows(2) {
        if b[1]<=b[0] {continue;}
        let base=((b[1]-b[0])/h-1e-12).ceil().max(1.) as usize;
        let n=base.checked_mul(refinement.unwrap_or(1)).ok_or_else(||anyhow::anyhow!("dot mesh size overflow"))?;
        out.try_reserve(n)?;
        for j in 1..n {
            let t=j as f64/n as f64;
            // Resolve the mixed boundary at a metal edge and the thin
            // inversion layer on the silicon side of the oxide interface.
            let fraction=if refinement.is_some() {(0.5*std::f64::consts::PI*t).sin().powi(2)} else {t};
            out.push(b[0]+(b[1]-b[0])*fraction);
        }
        out.push(b[1]);
    }
    Ok(out)
}

impl QuantumDot {
    fn plunger_end(&self) -> f64 {
        if self.double {self.center_length/2.+self.gap+self.plunger_length} else {self.plunger_length/2.}
    }

    pub fn bounds(&self,d:&Device) -> [[f64;2];3] {
        let end=self.plunger_end()+self.gap+self.barrier_length/2.;
        self.region.unwrap_or([[-end,end],[0.,self.depth],[d.z[0],*d.z.last().unwrap()]])
    }

    pub fn build(&self) -> Result<Device> {
        ensure!([self.plunger_length,self.gate_width,self.barrier_length,self.center_length,self.lead_length,self.margin,
            self.oxide_thickness,self.depth,self.spacing,self.vertical_spacing,self.contact_doping].iter().all(|v|v.is_finite() && *v>0.)
            && self.gap.is_finite() && self.gap>=0. && self.gate_barrier.is_finite(),"invalid dot dimension, doping or gate barrier");
        ensure!(self.gap>0. || self.common_top || !self.gate_layers.is_empty(),"coplanar gate fingers need a positive gap");
        ensure!(!self.double || !self.common_top,"a double dot needs two independent plungers");
        ensure!(self.states>=if self.double {2} else {1},"too few dot orbitals");
        if let Some(island)=&self.island {
            ensure!(!self.double && island.electrons>0 && island.electrons<usize::MAX && island.multiplicity>0,"an island needs a single dot and positive electron count and multiplicity");
            ensure!(!(island.adaptive_basis && island.metal_disk.is_some()),"a metal disk has no orbital basis");
            ensure!(island.metal_disk.is_some() || self.states.saturating_mul(island.multiplicity)>island.electrons,"increase states to hold N+1 electrons");
        }
        ensure!(self.screening_load.is_none_or(|n|n.is_finite() && n>=0.) && !(self.screening_load.is_some() && self.double),
            "screening load needs a single dot and a nonnegative electron count");
        ensure!(self.edge_refinement!=Some(0),"edge refinement must be positive");
        let edge=self.plunger_end();
        let barrier=edge+self.gap;
        let lead=barrier+self.barrier_length+self.gap;
        let mut breaks=vec![0.];
        if self.double {breaks.extend([self.center_length/2.,self.center_length/2.+self.gap]);}
        breaks.extend([edge,barrier,barrier+self.barrier_length/2.,barrier+self.barrier_length,lead,lead+self.lead_length]);
        let extent=lead+self.lead_length;
        let half_width=self.gate_width/2.+self.margin;
        let mut planes=vec![];
        let mut permittivities=vec![];
        let mut height=0.;
        let mut y_breaks=vec![0.,self.depth];
        for layer in &self.gate_layers {
            ensure!(layer.thickness.is_finite() && layer.thickness>0.,
                "gate layers need positive thickness");
            permittivities.push(layer.relative_permittivity()?);
            height+=layer.thickness;
            y_breaks.push(-height);
            planes.push(height);
            for r in &layer.dielectric_regions {
                ensure!(r.permittivity.is_finite() && r.permittivity>0., "invalid local dielectric permittivity");
                for (bounds,limit) in [(r.x,extent),(r.z,half_width)] {
                    ensure!(bounds.is_none_or(|[lo,hi]|-limit-1e-18<=lo && lo<hi && hi<=limit+1e-18),"dielectric footprint outside dot grid");
                }
            }
            for patch in &layer.gates {
                ensure!(!patch.name.is_empty() && !["source","drain"].contains(&patch.name.as_str()),"invalid metal gate name");
                for (bounds,limit) in [(patch.x,extent),(patch.z,half_width)] {
                    ensure!(bounds.is_none_or(|[lo,hi]|-limit-1e-18<=lo && lo<hi && hi<=limit+1e-18),"gate footprint outside dot grid");
                }
                ensure!(patch.metal_thickness.is_finite() && patch.metal_thickness>=0.,"invalid metal thickness");
                y_breaks.push(-height-patch.metal_thickness);
            }
        }
        let patches=||self.gate_layers.iter().flat_map(|l|&l.gates);
        let regions=||self.gate_layers.iter().flat_map(|l|&l.dielectric_regions);
        let z_breaks=vec![0.,self.gate_width/2.,half_width];
        let lateral=|breaks:Vec<f64>,edges:Vec<f64>| {
            if planes.is_empty() {Ok(symmetric(axis(&breaks,self.spacing,self.edge_refinement)?))}
            else {add_edges(symmetric(breaks),edges.into_iter(),self.spacing,self.edge_refinement)}
        };
        let x=lateral(breaks,patches().flat_map(|p|p.x.into_iter().flatten()).chain(regions().flat_map(|r|r.x.into_iter().flatten())).collect())?;
        let z=lateral(z_breaks,patches().flat_map(|p|p.z.into_iter().flatten()).chain(regions().flat_map(|r|r.z.into_iter().flatten())).collect())?;
        let y=if planes.is_empty() {axis(&[-self.oxide_thickness,0.,self.depth],self.vertical_spacing,self.edge_refinement)?}
            else {add_edges(y_breaks,std::iter::empty(),self.vertical_spacing,self.edge_refinement)?};
        let (nx,ny,nz)=(x.len(),y.len(),z.len());
        let nn=nx.checked_mul(ny).and_then(|n|n.checked_mul(nz)).ok_or_else(||anyhow::anyhow!("dot mesh size overflow"))?;
        let mut contacts=vec![];
        let mut terminal=|name:&str,b| {
            if let Some(k)=contacts.iter().position(|c:&Contact|c.name==name) {return k;}
            contacts.push(Contact {name:name.into(),nodes:vec![],barrier:b});
            contacts.len()-1
        };
        let source=terminal("source",None);
        let drain=terminal("drain",None);
        // Not named `barrier`: that is the position of the outer barrier gates, used below.
        let offset=self.gate_barrier+self.flatband_offset;
        ensure!(offset.is_finite() && self.fixed_interface_charge.is_finite(),"invalid dot flat-band offset or interface charge");
        let metal=Some(offset);
        let default_gates=planes.is_empty().then(||{
            let left=terminal(if self.double {"left"} else {"plunger"},metal);
            let right=if self.double {terminal("right",metal)} else {left};
            let outer=[terminal("barrier_left",metal),terminal("barrier_right",metal)];
            let accumulation=if self.common_top {[left;2]} else {[terminal("lead_left",metal),terminal("lead_right",metal)]};
            let center=self.double.then(||terminal("barrier",metal));
            (left,right,outer,accumulation,center)
        });
        let mut metals=vec![];
        for (layer,&h) in self.gate_layers.iter().zip(&planes) {
            for patch in &layer.gates {metals.push((patch,h,terminal(&patch.name,metal)));}
        }
        ensure!(default_gates.is_some() || !metals.is_empty(),"empty metal stack");
        let mut cells=vec![];
        let mut donors=vec![0.;nn];
        for (k,&zz) in z.iter().enumerate() {for (j,&yy) in y.iter().enumerate() {for (i,&xx) in x.iter().enumerate() {
            let n=i+nx*(j+ny*k);
            if i+1<nx && j+1<ny && k+1<nz {
                let cell=if yy>=0. {Cell::Silicon} else if planes.is_empty() {Cell::Insulator(3.9)} else {
                    let slab=planes.partition_point(|&h|h < -(yy+y[j+1])/2.);
                    let mut local=None;
                    if let Some(layer)=self.gate_layers.get(slab) {
                        let (cx,cz)=((xx+x[i+1])*0.5,(zz+z[k+1])*0.5);
                        for r in &layer.dielectric_regions {
                            if in_patch(cx,r.x,self.spacing) && in_patch(cz,r.z,self.spacing) {
                                ensure!(local.is_none_or(|e|e==r.permittivity),"conflicting local dielectrics");
                                local=Some(r.permittivity);
                            }
                        }
                    }
                    Cell::Insulator(local.unwrap_or_else(||permittivities.get(slab).copied().unwrap_or(1.)))
                };
                cells.push(cell);
            }
            let end=i==0 || i+1==nx;
            if end && yy>=0. {
                donors[n]=self.contact_doping;
                contacts[if i==0 {source} else {drain}].nodes.push(n);
            }
            let Some((left,right,outer,accumulation,center))=default_gates else {
                let mut owner=None;
                for &(patch,h,g) in &metals {
                    if -yy>=h-1e-18 && -yy<=h+patch.metal_thickness+1e-18 && in_patch(xx,patch.x,self.spacing) && in_patch(zz,patch.z,self.spacing) {
                        ensure!(owner.is_none_or(|old|old==g),"metal gates touch at ({xx},{yy},{zz})");
                        owner=Some(g);
                    }
                }
                if let Some(g)=owner {contacts[g].nodes.push(n);}
                continue;
            };
            if j!=0 {continue;}
            let pos=xx.abs();
            let side=usize::from(xx>0.);
            let gate=if pos>=barrier && pos<=barrier+self.barrier_length {Some(outer[side])}
                else if self.double && pos<=self.center_length/2. {center}
                else if zz.abs()>self.gate_width/2. {None}
                else if self.common_top || pos>=lead {Some(accumulation[side])}
                else if pos<=edge && (!self.double || pos>=self.center_length/2.+self.gap) {Some([left,right][side])}
                else {None};
            if let Some(g)=gate {contacts[g].nodes.push(n);}
        }}}
        let width=z[nz-1]-z[0];
        Ok(Device {x,y,z,cells,donors,acceptors:vec![0.;nn],contacts,width,reference:[Some("source".into()),Some("source".into())]})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The default gates are placed by position along the channel. Each one must own metal
    // nodes, and each outer barrier must span exactly its length.
    #[test]
    fn default_gates_own_their_nodes() {
        for double in [false,true] {
            let dot=QuantumDot {double,..Default::default()};
            let device=dot.build().unwrap();
            let nx=device.x.len();
            for c in &device.contacts {assert!(!c.nodes.is_empty(),"contact {} has no nodes (double {double})",c.name);}
            for name in ["barrier_left","barrier_right"] {
                let c=device.contacts.iter().find(|c|c.name==name).unwrap();
                let (lo,hi)=c.nodes.iter().map(|&n|device.x[n%nx].abs()).fold((f64::MAX,0f64),|(lo,hi),v|(lo.min(v),hi.max(v)));
                assert!((hi-lo-dot.barrier_length).abs()<1e-9*dot.barrier_length,"{name} spans {lo} to {hi} cm (double {double})");
            }
        }
    }
}
