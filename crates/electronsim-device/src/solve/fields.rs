//! Spatial observables of the accepted DC state. Box weights are the same
//! silicon measures used by Poisson and carrier continuity.
use super::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldSelection {
    All(bool),
    Points(Vec<usize>),
}

impl FieldSelection {
    pub(crate) fn validate(&self, count:usize) -> Result<()> {
        if let Self::Points(points)=self {
            anyhow::ensure!(points.iter().all(|&i|i<count),"field bias point outside the requested sweep");
        }
        Ok(())
    }

    pub(crate) fn at(&self, point:usize) -> bool {
        match self {Self::All(value)=>*value, Self::Points(points)=>points.contains(&point)}
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Fields {
    pub potential:Vec<f64>,
    pub electron_density:Vec<f64>,
    pub hole_density:Vec<f64>,
    pub log_electron_density:Vec<f64>,
    pub log_hole_density:Vec<f64>,
    pub electron_quasi_fermi:Vec<f64>,
    pub hole_quasi_fermi:Vec<f64>,
    pub electric_field:[Vec<f64>;3],
    pub generation:Vec<f64>,
    pub recombination:Vec<f64>,
    pub charge_density:Vec<f64>,
    pub silicon_volume:Vec<f64>,
    pub transport_volume:Vec<f64>,
}

impl Simulation {
    fn nodal_electric_field(&self) -> [Vec<f64>;3] {
        let nodes=self.device.nodes();
        let mut field=[vec![0.;nodes],vec![0.;nodes],vec![0.;nodes]];
        let mut weights=field.clone();
        for e in &self.geometry.edges {
            let axis=match e.b-e.a {1=>0, stride if stride==self.device.nx()=>1, _=>2};
            let inverse=1./e.len;
            let flux=(self.state.psi[e.a]-self.state.psi[e.b])*inverse;
            // Linear interpolation of the adjacent half-edge slopes to a
            // nonuniform node. A boundary has just the one measured slope.
            for i in [e.a,e.b] {
                field[axis][i]+=inverse*flux;
                weights[axis][i]+=inverse;
            }
        }
        for c in 0..3 {
            for i in 0..nodes {
                if weights[c][i]>0. {field[c][i]/=weights[c][i];}
                else if !(c==2 && self.device.z.is_empty() && self.geometry.exists[i]) {field[c][i]=f64::NAN;}
            }
        }
        field
    }

    pub fn fields(&self) -> Fields {
        let mut potential=self.state.psi.clone();
        let [mut electron_quasi_fermi,mut hole_quasi_fermi]=self.state.phi.clone();
        let [mut log_electron_density,mut log_hole_density]=self.ln_densities();
        let silicon_volume:Vec<_>=self.geometry.area.iter().map(|a|a*self.device.width).collect();
        let mut transport_volume=vec![0.;self.device.nodes()];
        let mut charge_density=vec![f64::NAN;self.device.nodes()];
        let mut generation=charge_density.clone();
        let mut recombination=charge_density.clone();
        for (i,&area) in self.geometry.area.iter().enumerate() {
            if !self.geometry.exists[i] {potential[i]=f64::NAN;}
            if !self.geometry.semi[i] {
                electron_quasi_fermi[i]=f64::NAN;
                hole_quasi_fermi[i]=f64::NAN;
                continue;
            }
            if self.contact_of[i]==NONE && (self.sheet_reservoir || self.empty_dot.get(i)==Some(&true)) {
                log_electron_density[i]=(self.sheet_electrons(i,self.state.psi[i]).v/area).ln();
                log_hole_density[i]=f64::NEG_INFINITY;
            }
            charge_density[i]=Q*self.box_charge(i,self.state.psi[i]).v/area;
            generation[i]=self.log_pairs.get(i).map_or(0.,|pairs|(pairs+self.log_light-area.ln()).exp());
            // The carrier populations of an empty storage well may be set
            // by separate reference reservoirs. Their initial pair rate
            // is still defined before transport is allowed to fill it.
            let fixed=self.surfaces.is_some() && self.controls.carriers.as_deref()==Some("none") &&
                (self.material.physics.recombination || self.surfaces.as_ref().is_some_and(|s|!s.capture.is_empty()));
            recombination[i]=if self.recombines() || fixed {
                let (capture,split)=self.recombination(i);
                split.v.signum()*(capture.v+split.v.abs().ln()-area.ln()).exp()
            } else {0.};
            if self.phi_index[i]!=NONE && self.solved.iter().any(|solved|*solved) {transport_volume[i]=silicon_volume[i];}
        }
        Fields {potential,electron_quasi_fermi,hole_quasi_fermi,electric_field:self.nodal_electric_field(),
            electron_density:log_electron_density.iter().map(|v|v.exp()).collect(),
            hole_density:log_hole_density.iter().map(|v|v.exp()).collect(),log_electron_density,log_hole_density,
            generation,recombination,charge_density,silicon_volume,transport_volume}
    }
}
