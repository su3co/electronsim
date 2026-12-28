//! Steady finite-volume lattice heat conduction with isothermal electrodes.
//! Thermal resistances apply to the complete electrode and specified width.
use super::*;
use anyhow::ensure;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalControls {
    /// Each named electrode is connected to the bath by this resistance
    /// (K/W, or K cm²/W for a stack). Zero holds it at the bath temperature.
    pub contacts: BTreeMap<String,f64>,
    /// Use the boundary-limited silicon conductivity of a thin SOI film.
    #[serde(default)]
    pub thin_film: bool,
    /// Area-specific Si/insulator thermal boundary resistance in K cm²/W.
    /// Zero enforces temperature continuity. The electrical grid is unchanged.
    #[serde(default)]
    pub interface_resistivity: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Heat {
    /// Flattened in grid order (x varies fastest), kelvin. Void nodes are null.
    pub temperature: Vec<Option<f64>>,
    pub channel_temperature: Option<f64>,
    pub joule_power: f64,
    pub terminal_power: f64,
    pub heat_out: BTreeMap<String,f64>,
    pub iterations: usize,
}

fn interpolate(t:f64, knots:&[(f64,f64)]) -> f64 {
    let hi = knots.partition_point(|&(x,_)| x<t).clamp(1,knots.len()-1);
    let ((a,ka),(b,kb)) = (knots[hi-1],knots[hi]);
    ka*(t/a).powf((kb/ka).ln()/(b/a).ln())
}

// W/(cm K). Bulk Si: Ho, Powell & Liley, JPCRD 1 (1972), p. 394;
// their high-purity 1 K entry is an extrapolation. Film: Ghibaudo,
// Cassé & Balestra, arXiv:2309.04199, Eq. (6), calibrated for 6 nm Si.
pub(crate) fn silicon(t:f64, film:bool) -> f64 {
    if film { return 1.0/(1.06e4*t.powf(-1.7)+0.026*t); }
    interpolate(t,&[(1.,0.0693),(2.,0.454),(3.,1.38),(4.,2.97),(5.,5.27),(6.,8.23),
        (8.,15.5),(10.,23.3),(15.,41.6),(20.,49.8),(25.,51.3),(30.,48.1),(50.,26.8),
        (80.,13.4),(100.,8.84),(150.,4.09),(200.,2.64),(250.,1.91),(300.,1.48),
        (400.,0.989),(500.,0.762),(600.,0.619),(800.,0.422),(1000.,0.312)])
}

// Vitreous SiO2: Zeller & Pohl, Phys. Rev. B 4 (1971) 2029, low-T
// measurements tabulated in Handbook of Glass Properties, Table 2.14.
// The same table gives room-temperature and warm values in W/(m K).
pub(crate) fn oxide(t:f64) -> f64 {
    0.01*interpolate(t,&[(1.,0.015),(2.,0.047),(5.,0.10),(10.,0.13),(20.,0.17),(100.,0.67),
        (123.,0.84),(173.,1.05),(273.,1.32),(298.,1.37),(373.,1.48),(473.,1.59),(573.,1.71)])
}

enum Conductor { Silicon, Oxide, Interface }

struct ThermalLink {
    a:usize,
    b:usize,
    factor:f64,
    material:Conductor,
}

struct ThermalGrid {
    links: Vec<ThermalLink>,
    contact_of: Vec<usize>,
    index: Vec<usize>,
    contact: Vec<Option<(usize,f64)>>,
    matrix: Stamps,
}

impl ThermalGrid {
    fn new(sim:&Simulation, settings:&ThermalControls) -> Result<Self> {
        ensure!(!settings.contacts.is_empty(),"thermal conduction needs a bath contact");
        let rb = settings.interface_resistivity;
        ensure!(rb.is_finite() && rb>=0., "interface_resistivity must be finite and nonnegative");
        // On a resistive boundary, each material has its own temperature
        // at the same position. Only the silicon side feeds the carriers.
        let mut oxide_side:Vec<_> = (0..sim.device.nodes()).collect();
        let mut contact_of = sim.contact_of.clone();
        let mut links = Vec::new();
        if rb>0. {
            for (i,&face) in sim.geometry.interface_length.iter().enumerate().filter(|(_,face)| **face>0.) {
                oxide_side[i] = contact_of.len();
                let electrode = sim.contact_of[i];
                if sim.device.contacts.get(electrode).is_some_and(|c| c.barrier.is_some()) {
                    contact_of[i]=NONE;
                    contact_of.push(electrode);
                } else { contact_of.push(NONE); }
                links.push(ThermalLink { a:i,b:oxide_side[i],factor:face*sim.device.width/rb,material:Conductor::Interface });
            }
        }
        for e in &sim.geometry.edges {
            if e.c_semi>0. { links.push(ThermalLink { a:e.a,b:e.b,factor:sim.device.width*e.c_semi,material:Conductor::Silicon }); }
            if e.c_insulator>0. { links.push(ThermalLink { a:oxide_side[e.a],b:oxide_side[e.b],factor:sim.device.width*e.c_insulator,material:Conductor::Oxide }); }
        }
        let mut index = vec![NONE;contact_of.len()];
        let mut contact = vec![None;sim.bias.len()];
        let mut n = 0;
        for (name,&r) in &settings.contacts {
            let k = sim.device.contact(name)?;
            ensure!(r.is_finite() && r>=0.0,"invalid thermal resistance at {name}");
            let idx = if r==0.0 {NONE} else {n+=1; n-1};
            contact[k] = Some((idx,r));
        }
        for (i,id) in index.iter_mut().enumerate() {
            if let Some((idx,_)) = contact.get(contact_of[i]).copied().flatten() { *id=idx; }
            else if sim.geometry.exists.get(i).copied().unwrap_or(true) { *id=n; n+=1; }
        }
        Ok(Self { links, contact_of, index, contact, matrix:Stamps::new(n,false) })
    }

    fn conduction(&mut self, sim:&Simulation, rise:&[f64], watts:&[f64], film:bool) -> Result<(Vec<f64>, BTreeMap<String,f64>)> {
        let mut rhs = vec![0.0;self.matrix.pattern.n];
        let mut leaving = vec![0.0;sim.bias.len()];
        for (i,&power) in watts.iter().enumerate() {
            if self.index[i]!=NONE { rhs[self.index[i]]+=power; }
            if self.contact_of[i]!=NONE { leaving[self.contact_of[i]]+=power; }
        }
        self.matrix.begin();
        for e in &self.links {
            let (a,b) = (self.index[e.a],self.index[e.b]);
            // Midpoint conductivity integrates Fourier's law on each edge.
            // Adjacent silicon and oxide half faces conduct in parallel.
            let t = sim.material.t+0.5*(rise[e.a]+rise[e.b]);
            let g = e.factor*match e.material { Conductor::Silicon => silicon(t,film), Conductor::Oxide => oxide(t), Conductor::Interface => 1. };
            for (i,j,from,to) in [(a,b,e.a,e.b),(b,a,e.b,e.a)] {
                if i!=NONE && i!=j {
                    self.matrix.add(i,i,g);
                    if j!=NONE { self.matrix.add(i,j,-g); }
                }
                let k = self.contact_of[from];
                if k!=NONE { leaving[k] += g*(rise[to]-rise[from]); }
            }
        }
        let mut out = BTreeMap::new();
        for (k,c) in self.contact.iter().enumerate() {
            if let Some((idx,r)) = *c {
                let watts = if r>0.0 {
                    self.matrix.add(idx,idx,1.0/r);
                    rise[self.contact_of.iter().position(|&c| c==k).unwrap()]/r
                } else { leaving[k] };
                out.insert(sim.device.contacts[k].name.clone(),watts);
            }
        }
        if !rhs.is_empty() { self.matrix.solve(&mut rhs)?; }
        let target = self.index.iter().map(|&k| rhs.get(k).copied().unwrap_or(0.0)).collect();
        Ok((target,out))
    }
}

impl Simulation {
    fn power_density_boxes(&self) -> Vec<f64> {
        let mut watts = vec![0.0;self.device.nodes()];
        let unit = self.device.width*Q;
        for e in self.geometry.edges.iter().filter(|e| e.c_semi>0.) {
            for c in 0..2 {
                if !self.solved[c] { continue; }
                let (ln,m) = self.flux(c,e);
                let drop = (self.state.phi[c][e.b]-self.state.phi[c][e.a]).abs();
                let power = (ln.v+(unit*m.v.abs()*drop).ln()).exp();
                watts[e.a] += 0.5*power;
                watts[e.b] += 0.5*power;
            }
        }
        if self.recombines() {
            for (i,p) in watts.iter_mut().enumerate().filter(|(i,_)| self.phi_index[*i]!=NONE) {
                let (ln,m) = self.recombination(i);
                *p += (ln.v+(unit*m.v*(self.state.phi[1][i]-self.state.phi[0][i])).abs().ln()).exp();
            }
        }
        watts
    }

    fn lattice(&mut self, temp:&[f64]) -> Result<()> {
        let mut local = Vec::with_capacity(temp.len());
        for &t in temp {
            ensure!(t.is_finite() && (1.0..=573.0).contains(&t),"lattice temperature {t} K outside the conductivity data (1–573 K)");
            local.push(Material::at_temperature(t,&self.material.physics,false)?);
        }
        self.local = local;
        for i in 0..self.device.nodes() {
            if !self.geometry.semi[i] { continue; }
            self.level[0][i] = self.local[i].level(Carrier::Electron,self.device.donors[i]).unwrap_or(f64::NAN);
            self.level[1][i] = self.local[i].level(Carrier::Hole,self.device.acceptors[i]).unwrap_or(f64::NAN);
            self.neutral[i] = self.neutral_potential(i);
        }
        self.init_mobility();
        self.hold_contacts();
        Ok(())
    }

    fn channel_temperature(&self, temp:&[f64]) -> Option<f64> {
        let gate = self.device.contacts.get(self.device.contact("gate").ok()?)?;
        let nx = self.device.nx();
        let (mut integral,mut length) = (0.,0.);
        for &g in &gate.nodes {
            if let Some(i) = (g..temp.len()).step_by(nx).find(|&i| self.geometry.interface_length[i]>0.0) {
                let w = self.geometry.interface_length[i];
                integral += temp[i]*w;
                length += w;
            }
        }
        (length>0.).then(|| integral/length)
    }

    pub(super) fn solve_thermal(&mut self, to:&[f64], settings:&ThermalControls) -> Result<Effort> {
        ensure!((1.0..=573.0).contains(&self.material.t),"thermal model covers 1–573 K baths");
        ensure!(!self.material.physics.quantum && self.controls.frequencies.is_empty() && self.controls.transient.is_none()
            && !self.controls.capacitance,"self-heating currently supports classical DC transport");
        let mut sim = Self::build(self.device.clone(),self.material.clone(),self.controls.clone(),false,self.surfaces.clone())?;
        let mut grid = ThermalGrid::new(&sim,settings)?;
        let mut temp:Vec<_> = (0..self.device.nodes()).map(|i| self.local.get(i).unwrap_or(&self.material).t).collect();
        let mut rise:Vec<_> = temp.iter().map(|t| t-self.material.t).collect();
        sim.bias.clone_from(&self.bias);
        sim.state.clone_from(&self.state);
        if !self.local.is_empty() { sim.lattice(&temp)?; }
        rise.resize(grid.index.len(),0.0);
        let mut effort = sim.solve_bias(to)?;
        for iteration in 1..=sim.controls.max_iterations {
            let power = sim.power_density_boxes();
            let joule:f64 = power.iter().sum();
            let (mut target,mut out) = grid.conduction(&sim,&rise,&power,settings.thin_film)?;
            // A rise in the last digit of the bath temperature changes no
            // material property, and `target` solves the heat equation. At
            // zero bias the power is the rounding of the potentials, which
            // differs from one electrical solution to the next.
            let hidden = |rise:&[f64]| rise.iter().all(|r| r.abs()<=f64::EPSILON*sim.material.t);
            if hidden(&rise) && hidden(&target) {
                rise = target;
                for (t,r) in temp.iter_mut().zip(&rise) { *t = sim.material.t + r; }
                (target,out) = grid.conduction(&sim,&rise,&power,settings.thin_film)?;
            }
            let error = target.iter().zip(&rise).map(|(a,b)| (a-b).abs()/(sim.material.t+b)).fold(0.,f64::max);
            let lost:f64 = out.values().sum();
            // Retain the rise separately even when adding it to the bath
            // rounds to the bath itself.
            if error < 1e-6 && (lost-joule).abs() <= 1e-4*joule {
                let terminal_power = sim.terminals().iter().zip(&sim.bias).map(|(i,v)| i.current*(v-sim.bias[0])).sum();
                sim.heat = Some(Heat { temperature:temp.iter().zip(&sim.geometry.exists).map(|(&t,&exists)| exists.then_some(t)).collect(),
                    channel_temperature:sim.channel_temperature(&temp),joule_power:joule,terminal_power,heat_out:out,iterations:iteration });
                *self=sim;
                return Ok(effort);
            }
            // Limit the first cold iteration when the hot conductivity will
            // be orders of magnitude larger than the bath conductivity.
            let damp = (0.6/error).min(0.65);
            for (r,target) in rise.iter_mut().zip(target) {
                *r += damp*(target-*r);
                }
            for (t,r) in temp.iter_mut().zip(&rise) {
                *t = sim.material.t + r;
            }
            sim.lattice(&temp)?;
            let before = sim.factorisations;
            effort.rounds += sim.settle()?;
            effort.factorisations += sim.factorisations-before;
            sim.refresh_mobility();
        }
        bail!("electrical and thermal solutions did not settle")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Spec, simulation};

    #[test]
    fn a_heat_flux_produces_the_prescribed_interface_temperature_jump() {
        let spec:Spec = serde_json::from_str(r#"{"temperature":300,"structure":{"stack":{"layers":[
            {"material":"silicon","thickness":1e-5,"donors":1e18},{"material":"oxide","thickness":1e-6}]}},"bias":[]}"#).unwrap();
        let sim = simulation(&spec).unwrap();
        let rb = 2e-4;
        let settings = ThermalControls { contacts:[("bottom".into(),0.)].into(),thin_film:false,interface_resistivity:rb };
        let mut grid = ThermalGrid::new(&sim,&settings).unwrap();
        let mut watts = vec![0.;sim.device.nodes()];
        let flux = 123.;
        for &i in &sim.device.contacts[0].nodes { watts[i]=0.5*flux; }
        let cold = vec![0.;grid.index.len()];
        let (rise,_) = grid.conduction(&sim,&cold,&watts,false).unwrap();
        for e in grid.links.iter().filter(|e| matches!(e.material,Conductor::Interface)) {
            assert!(((rise[e.a]-rise[e.b])/(rb*flux)-1.).abs()<1e-9);
        }
        let (_,out) = grid.conduction(&sim,&rise,&watts,false).unwrap();
        assert!((out["bottom"]/flux-1.).abs()<0.001);
    }
}
