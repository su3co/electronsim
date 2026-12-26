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
    #[serde(skip_serializing_if="Option::is_none")] pub screening:Option<[ScreeningResponse;2]>,
    pub orbitals:Orbitals,
    pub potential:Vec<f64>,
    /// One row per localized charge distribution, one column per contact.
    pub lever_arms:Vec<Vec<f64>>,
    pub charging_energies:Vec<Vec<f64>>,
    pub site_energies:Vec<f64>,
    #[serde(skip_serializing_if="Option::is_none")] pub site_valley_splittings:Option<Vec<f64>>,
    pub tunnel_coupling:Option<f64>,
}

#[derive(Clone,Debug,Serialize)]
pub struct ScreeningResponse {pub energy:f64,pub lever_arms:Vec<f64>}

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
    pub(crate) fn set_empty_dot(&mut self,dot:&QuantumDot) -> Result<()> {
        let mut bounds=dot.bounds(&self.device);
        if let Some(gap)=dot.reservoir_gap {bounds[0]=gap;}
        self.fixed_interface_charge=dot.fixed_interface_charge;
        self.sheet_reservoir=dot.reservoir==crate::device::Reservoir::Sheet;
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
        let mut orbitals=orbitals::solve([&d.x,&d.y,&d.z],&d.cells,dot.bounds(d),&band,SILICON_MASSES,dot.states)?;
        let (weights,site_energies,tunnel_coupling)=localized(&d.x,&orbitals,dot.double)?;
        let site_valley_splittings=if dot.interface_valleys {
            let bounds=dot.bounds(d)[1];
            ensure!(bounds[0]==0.,"valley coupling needs the quantum wall at the silicon-oxide interface");
            let interface=orbitals::ValleyInterface::new(d.nx(),&d.y,bounds)?;
            interface.resolve(&mut orbitals);
            Some(weights.iter().map(|p|interface.site_splitting(&orbitals.nodes,p)).collect())
        } else {None};
        let drives=self.dot_drives()?;
        let lever_arms=weights.iter().map(|w|self.contact_projection(&orbitals.nodes,w,&drives)).collect();
        let mut charging_energies=vec![];
        for p in &weights {
            let response=self.hartree(&orbitals.nodes,p)?;
            charging_energies.push(weights.iter().map(|w|w.iter().zip(&response).map(|(p,v)|p*v).sum()).collect());
        }
        let island=dot.island.as_ref().map(|spec|self.island_point(spec,&orbitals,&drives,dot.bounds(&self.device))).transpose()?;
        let screening=if let Some(load)=dot.screening_load {
            // Hold the normalized spatial probe fixed to isolate the change in
            // reservoir susceptibility. Rebuild Poisson at the occupied bias.
            let (nodes,probe)=match &island {
                Some(s)=>(&s.nodes,s.electron_counts.iter().map(|q|q/s.electrons as f64).collect()),
                None=>(&orbitals.nodes,weights[0].clone()),
            };
            let empty=self.screening_response(nodes,&probe,&drives)?;
            let saved=self.state.psi.clone();
            self.fixed_electrons=vec![0.;saved.len()];
            for (&i,q) in nodes.iter().zip(&probe) {self.fixed_electrons[i]=load*q;}
            let loaded=(|| -> Result<_> {
                self.solve_poisson()?;
                let fields=self.dot_drives()?;
                self.screening_response(nodes,&probe,&fields)
            })();
            self.fixed_electrons.clear();
            self.state.psi=saved;
            Some([empty,loaded?])
        } else {None};
        Ok(DotPoint {island,screening,site_valley_splittings,orbitals,potential:self.state.psi.clone(),lever_arms,charging_energies,site_energies,tunnel_coupling})
    }

    fn screening_response(&mut self,nodes:&[usize],probe:&[f64],fields:&[Vec<f64>]) -> Result<ScreeningResponse> {
        let field=self.hartree(nodes,probe)?;
        let energy=probe.iter().zip(field).map(|(q,v)|q*v).sum();
        let lever_arms=self.contact_projection(nodes,probe,fields);
        Ok(ScreeningResponse {energy,lever_arms})
    }

    fn contact_projection(&self,nodes:&[usize],weights:&[f64],fields:&[Vec<f64>]) -> Vec<f64> {
        fields.iter().enumerate().map(|(k,rhs)|nodes.iter().zip(weights).map(|(&i,w)|
            w*if self.psi_index[i]==NONE {f64::from(self.contact_of[i]==k)} else {rhs[self.psi_index[i]]}).sum()).collect()
    }

    fn dot_drives(&mut self) -> Result<Vec<Vec<f64>>> {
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
        for rhs in &mut drives {self.poisson.backsolve(rhs)?;}
        Ok(drives)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cell,Contact,Device};
    use crate::material::{Material,Physics};
    use crate::solve::{Controls,LinearSolver};

    #[test]
    fn the_sheet_terminates_in_neutral_bulk_ohmic_contacts() {
        let dot=QuantumDot {reservoir:crate::device::Reservoir::Sheet,..Default::default()};
        let mut sim=Simulation::new(dot.build().unwrap(),Material::silicon(4.2,&Physics::default()).unwrap(),
            Controls {carriers:Some("none".into()),device:"cpu".into(),..Default::default()}).unwrap();
        sim.set_empty_dot(&dot).unwrap();
        sim.hold_contacts();
        for c in &sim.device.contacts {
            if c.barrier.is_some() {continue;}
            for &i in &c.nodes {
                let charge=sim.box_charge(i,sim.state.psi[i]).v;
                let donors=sim.device.donors[i]*sim.geometry.area[i];
                assert!(charge.abs()<1e-8*donors,"uncompensated contact charge {charge} for {donors} donors");
            }
        }
    }

    #[test]
    fn fixed_sheet_charge_shifts_the_flat_band_of_a_planar_capacitor() {
        let nm=1e-7;
        let y=vec![-5.*nm,-2.*nm,0.,3.*nm,9.*nm];
        let cells=(0..16).map(|i|if (i/2)%4<2 {Cell::Insulator(3.9)} else {Cell::Silicon}).collect();
        let contact=|j,name:&str| Contact {name:name.into(),nodes:(0..45).filter(|i|(i/3)%5==j).collect(),barrier:Some(0.)};
        let device=Device {x:vec![0.,nm,4.*nm],y,z:vec![0.,2.*nm,7.*nm],width:7.*nm,cells,
            donors:vec![0.;45],acceptors:vec![0.;45],contacts:vec![contact(0,"gate"),contact(4,"body")],reference:[None,None]};
        let mut sim=Simulation::new(device,Material::silicon(4.2,&Physics::default()).unwrap(),
            Controls {carriers:Some("none".into()),device:"cpu".into(),..Default::default()}).unwrap();
        sim.empty_dot=vec![true;45];
        for density in [-4.5e11,0.,4.5e11] {
            sim.fixed_interface_charge=density;
            let shift=-Q*density*5.*nm/(3.9*crate::material::EPS0);
            sim.bias[0]=shift;
            sim.hold_contacts();
            sim.solve_poisson().unwrap();
            let error=(0..45).filter(|i|(i/3)%5>=2).map(|i|sim.state.psi[i].abs()).fold(0.,f64::max);
            eprintln!("sheet {density:e} cm^-2, predicted flat-band shift {shift:.10} V, maximum Si potential {error:e} V");
            assert!(error<1e-12);
        }
    }

    #[test]
    fn a_uniform_gated_sheet_has_oxide_and_quantum_capacitance_in_series() {
        // Periodicity follows from the uniform metal and insulating side faces.
        // Use the gate flux from two independent nonlinear Poisson solutions.
        let nm=1e-7;
        let area=(4.*nm)*(7.*nm);
        for temp in [4.2,1.,0.1] {
            let x=vec![0.,1.3*nm,4.*nm];
            let y=vec![-nm,0.,3.*nm,8.*nm];
            let z=vec![0.,2.*nm,7.*nm];
            let cells=(0..12).map(|i|if (i/2)%3==0 {Cell::Insulator(3.9)} else {Cell::Silicon}).collect();
            let nodes=(0..36).filter(|i|(i/3)%4==0).collect();
            let device=Device {x,y,z,width:7.*nm,cells,donors:vec![0.;36],acceptors:vec![0.;36],
                reference:[None,None],contacts:vec![Contact {nodes,name:"gate".into(),barrier:Some(0.)}]};
            let mut sim=Simulation::new(device,Material::silicon(temp,&Physics::default()).unwrap(),
                Controls {carriers:Some("none".into()),device:"cpu".into(),..Default::default()}).unwrap();
            sim.sheet_reservoir=true;
            sim.empty_dot=vec![false;36];
            let charges=[0.0999,0.1001].map(|v| {
                for &i in &sim.device.contacts[0].nodes {sim.state.psi[i]=v;}
                sim.solve_poisson().unwrap();
                sim.contact_charges()[0]
            });
            let cap=(charges[1]-charges[0])/(0.0002*area);
            // Independent SI DOS, with spin and valley degeneracies both two.
            let cq=4.*Q.powi(2)*0.19*9.1093837e-31/(2.*std::f64::consts::PI*1.054571817e-34_f64.powi(2))*1e-4;
            let cox=3.9*crate::material::EPS0/nm;
            let expected=1./(1./cq+1./cox);
            eprintln!("{temp} K: C/A={cap:.10e}, Cox={cox:.10e}, Cq={cq:.10e}, series={expected:.10e} F/cm², relative error {:.3e}",cap/expected-1.);
            assert!((cap/expected-1.).abs()<0.03);
        }
    }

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
