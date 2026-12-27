//! Integrate carrier counts over a rectangular aperture. Each silicon cell
//! contributes its four quarter-cell boxes, clipped to the aperture, so
//! adjacent apertures partition the charge even on a graded mesh.
use super::{Populations,Simulation};
use crate::device::Cell;
use std::collections::BTreeMap;
use anyhow::{Result,ensure};
use serde::{Deserialize,Serialize};

#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Aperture {pub x:[f64;2],pub y:[f64;2]}

pub(super) struct Probes(Vec<(String,Vec<(usize,f64)>)>);

impl Probes {
    pub fn new(sim:&Simulation) -> Result<Self> {
        let d=&sim.device;
        let mut apertures=Vec::new();
        for (name,window) in &sim.controls.carrier_probes {
            ensure!(d.z.is_empty(),"carrier probes require a planar cross-section");
            for (interval,axis) in [(&window.x,&d.x),(&window.y,&d.y)] {
                ensure!(interval[0]>=axis[0] && interval[1]<=axis[axis.len()-1] && interval[0]<interval[1],
                    "carrier probe {name} must have a positive area within the grid");
            }
            let mut area=vec![0.;d.nodes()];
            let clip=|lo:f64,hi:f64,r:[f64;2]| (hi.min(r[1])-lo.max(r[0])).max(0.);
            for (j,y) in d.y.windows(2).enumerate() {for (i,x) in d.x.windows(2).enumerate() {
                if d.cells[i+(d.nx()-1)*j]!=Cell::Silicon {continue;}
                let (cx,cy)=(x[0]+(x[1]-x[0])/2.,y[0]+(y[1]-y[0])/2.);
                let dx=[clip(x[0],cx,window.x),clip(cx,x[1],window.x)];
                let dy=[clip(y[0],cy,window.y),clip(cy,y[1],window.y)];
                for (s,&w) in dx.iter().enumerate() {for (t,&h) in dy.iter().enumerate() {
                    area[i+s+d.nx()*(j+t)]+=w*h;
                }}
            }}
            let weights=area.into_iter().enumerate().filter(|(_,a)|*a>0.).map(|(i,a)|
                (i,a/sim.geometry.area[i]*d.width)).collect::<Vec<_>>();
            ensure!(!weights.is_empty(),"carrier probe {name} contains no silicon");
            apertures.push((name.clone(),weights));
        }
        Ok(Self(apertures))
    }

    pub fn counts(&self,pop:&Populations) -> BTreeMap<String,[f64;2]> {
        self.0.iter().map(|(name,weights)| {
            let counts=[0,1].map(|c|weights.iter().map(|&(i,w)|w*pop[i][c].free.exp()).sum());
            (name.clone(),counts)
        }).collect()
    }
}

impl Simulation {
    pub(crate) fn carrier_counts(&self) -> Result<BTreeMap<String,[f64;2]>> {
        if self.controls.carrier_probes.is_empty() {return Ok(BTreeMap::new());}
        Ok(Probes::new(self)?.counts(&self.populations()))
    }
}
