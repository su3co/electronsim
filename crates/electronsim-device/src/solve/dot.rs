//! Empty-dot electrostatics and the constant-interaction matrix. Dirichlet
//! data, reservoir charge susceptibility and the orbital source all use
//! the Jacobian of the converged Poisson equation.
mod island;
use island::IslandPoint;
use super::{Effort,Simulation,NONE};
use crate::device::QuantumDot;
use crate::material::Q;
use crate::orbitals::{self,Orbitals,SILICON_MASSES};
use anyhow::{Result,ensure};
use faer::{Mat,Side};
use serde::Serialize;

#[derive(Clone,Debug,Serialize)]
pub struct DotPoint {
    #[serde(skip_serializing_if="Option::is_none")] pub island:Option<IslandPoint>,
    pub orbitals:Orbitals,
    pub potential:Vec<f64>,
    /// One row per localized charge distribution, one column per contact.
    pub lever_arms:Vec<Vec<f64>>,
    pub charging_energies:Vec<Vec<f64>>,
    pub site_energies:Vec<f64>,
    pub tunnel_coupling:Option<f64>,
}

// Diagonalize x within the low-energy pair. At zero detuning this returns
// the sum and difference of the bonding and antibonding orbitals. Away from
// resonance it separates the site detuning from the tunnel matrix element.
fn localized(x:&[f64],o:&Orbitals,double:bool) -> Result<(Vec<Vec<f64>>,Vec<f64>,Option<f64>)> {
    if !double {
        return Ok((vec![o.amplitudes[0].iter().zip(&o.volumes).map(|(u,v)|u*u*v).collect()],vec![o.levels[0]],None));
    }
    let mut position=Mat::zeros(2,2);
    for a in 0..2 {for b in 0..=a {
        position[(a,b)]=o.nodes.iter().enumerate().map(|(i,n)|x[n%x.len()]*o.amplitudes[a][i]*o.amplitudes[b][i]*o.volumes[i]).sum::<f64>();
    }}
    let ev=position.self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("dot localization: {e:?}"))?;
    let tolerance=(x[x.len()-1]-x[0])*f64::EPSILON.sqrt();
    ensure!(ev.S()[0] < -tolerance && ev.S()[1]>tolerance,"the lowest two orbitals do not span both dots");
    let u=ev.U();
    let gap=o.levels[1]-o.levels[0];
    let mut probabilities=vec![];
    let mut energies=vec![];
    for j in 0..2 {
        probabilities.push((0..o.nodes.len()).map(|i|(u[(0,j)]*o.amplitudes[0][i]+u[(1,j)]*o.amplitudes[1][i]).powi(2)*o.volumes[i]).collect());
        energies.push(o.levels[0]+u[(1,j)].powi(2)*gap);
    }
    Ok((probabilities,energies,Some((gap*u[(1,0)]*u[(1,1)]).abs())))
}

impl Simulation {
    pub(crate) fn set_empty_dot(&mut self,bounds:[[f64;2];3]) -> Result<()> {
        let axes=[&self.device.x,&self.device.y,&self.device.z];
        for (axis,[lo,hi]) in axes.iter().zip(bounds) {
            ensure!(axis[0]<=lo && lo<hi && hi<=axis[axis.len()-1],"quantum region outside dot grid");
        }
        let (nx,ny)=(self.device.nx(),self.device.ny());
        self.empty_dot=(0..self.device.nodes()).map(|i| {
            let indices=[i%nx,(i/nx)%ny,i/(nx*ny)];
            (0..3).all(|k| (bounds[k][0]..=bounds[k][1]).contains(&axes[k][indices[k]]))
        }).collect();
        Ok(())
    }

    pub(super) fn dot_bias(&mut self,to:&[f64]) -> Result<Effort> {
        ensure!(to.len()==self.bias.len() && to.iter().all(|v|v.is_finite()),"invalid dot bias");
        self.bias.copy_from_slice(to);
        self.hold_contacts();
        let source=self.device.contact("source")?;
        let drain=self.device.contact("drain")?;
        for i in 0..self.device.nodes() {
            let lead=if self.device.x[i%self.device.nx()]<=0. {source} else {drain};
            for phi in &mut self.state.phi {phi[i]=to[lead];}
        }
        let before=self.factorisations;
        self.solve_poisson()?;
        Ok(Effort {factorisations:self.factorisations-before,steps:1,..Default::default()})
    }

    fn hartree(&mut self,nodes:&[usize],weights:&[f64]) -> Result<Vec<f64>> {
        let mut rhs=vec![0.;self.poisson.pattern.n];
        for (&i,&w) in nodes.iter().zip(weights) {
            let row=self.psi_index[i];
            if row!=NONE {rhs[row]+=Q*w/(self.device.width*self.diagonal[i]);}
        }
        self.poisson.backsolve(&mut rhs)?;
        Ok(nodes.iter().map(|&i|if self.psi_index[i]==NONE {0.} else {rhs[self.psi_index[i]]}).collect())
    }

    pub(crate) fn dot_observables(&mut self,dot:&QuantumDot) -> Result<DotPoint> {
        let d=&self.device;
        let band=self.state.psi.iter().map(|v|-v).collect::<Vec<_>>();
        let orbitals=orbitals::solve([&d.x,&d.y,&d.z],&d.cells,dot.bounds(d),&band,SILICON_MASSES,dot.states)?;
        let (weights,site_energies,tunnel_coupling)=localized(&d.x,&orbitals,dot.double)?;
        self.poisson_equation(&self.state.psi.clone(),true);
        self.poisson.factor()?;
        let mut drives=vec![vec![0.;self.poisson.pattern.n];self.bias.len()];
        for e in &self.geometry.edges {
            for (i,h) in [(e.a,e.b),(e.b,e.a)] {
                if self.psi_index[i]!=NONE && self.contact_of[h]!=NONE {
                    drives[self.contact_of[h]][self.psi_index[i]]+=e.c_eps/self.diagonal[i];
                }
            }
        }
        let (source,drain)=(self.device.contact("source")?,self.device.contact("drain")?);
        for (i,&row) in self.psi_index.iter().enumerate() {
            if row!=NONE && self.geometry.semi[i] {
                let rho=self.box_charge(i,self.state.psi[i]);
                let lead=if self.device.x[i%self.device.nx()]<=0. {source} else {drain};
                drives[lead][row]+=Q*(rho.d[1]+rho.d[2])/self.diagonal[i];
            }
        }
        let mut lever_arms=vec![vec![0.;drives.len()];weights.len()];
        for (k,rhs) in drives.iter_mut().enumerate() {
            self.poisson.backsolve(rhs)?;
            for (j,p) in weights.iter().enumerate() {
                lever_arms[j][k]=orbitals.nodes.iter().zip(p).map(|(&i,w)|w*if self.psi_index[i]!=NONE {rhs[self.psi_index[i]]} else {f64::from(self.contact_of[i]==k)}).sum();
            }
        }
        let mut charging_energies=vec![];
        for p in &weights {
            let response=self.hartree(&orbitals.nodes,p)?;
            charging_energies.push(weights.iter().map(|w|w.iter().zip(&response).map(|(p,v)|p*v).sum()).collect());
        }
        let island=dot.island.as_ref().map(|spec|self.island_point(spec,&orbitals,&drives,dot.bounds(&self.device))).transpose()?;
        Ok(DotPoint {island,orbitals,potential:self.state.psi.clone(),lever_arms,charging_energies,site_energies,tunnel_coupling})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cell,Contact,Device};
    use crate::material::{Material,Physics};
    use crate::solve::{Controls,LinearSolver};

    #[test]
    fn a_gaussian_in_a_grounded_sphere_has_the_image_charge_energy() {
        // One octant carries e/8 and has zero normal field on its mirror planes.
        let radius=32e-7;
        let sigma=radius/8.;
        let n=33usize;
        let axis:Vec<f64>=(0..n).map(|k|radius*k as f64/(n-1) as f64).collect();
        let mut surface=vec![];
        let mut nodes=vec![];
        let mut density=vec![];
        for (k,&z) in axis.iter().enumerate() {for (j,&y) in axis.iter().enumerate() {for (i,&x) in axis.iter().enumerate() {
            let r2=x*x+y*y+z*z;
            let at=i+n*(j+n*k);
            if r2>=radius*radius {surface.push(at);} else {
                nodes.push(at);
                density.push((-r2/(2.*sigma*sigma)).exp());
            }
        }}}
        let device=Device {x:axis.clone(),y:axis.clone(),z:axis,cells:vec![Cell::Silicon;(n-1).pow(3)],
            contacts:vec![Contact {name:"shell".into(),barrier:Some(0.),nodes:surface}],width:radius,
            reference:[None,None],donors:vec![0.;n.pow(3)],acceptors:vec![0.;n.pow(3)]};
        let material=Material::silicon(4.2,&Physics::default()).unwrap();
        let eps=material.eps;
        let mut sim=Simulation::new(device,material,Controls {carriers:Some("none".into()),device:"cpu".into(),linear_solver:LinearSolver::Lu,..Default::default()}).unwrap();
        sim.empty_dot=vec![true;n.pow(3)];
        sim.poisson_equation(&vec![0.;n.pow(3)],true);
        sim.poisson.factor().unwrap();
        for (&i,p) in nodes.iter().zip(&mut density) {*p*=sim.geometry.area[i]*radius;}
        let mass=density.iter().sum::<f64>();
        for p in &mut density {*p/=8.*mass;}
        let response=sim.hartree(&nodes,&density).unwrap();
        let energy=8.*density.iter().zip(response).map(|(p,v)|p*v).sum::<f64>();
        let pi=std::f64::consts::PI;
        let exact=Q/(4.*pi*eps)*(1./(sigma*pi.sqrt())-1./radius);
        eprintln!("Gaussian sphere U = {energy:.9} eV, exact {exact:.9} eV, relative error {:.7}",energy/exact-1.);
        assert!((energy/exact-1.).abs()<0.01);
    }
}
