//! Fixed-number ground states in the empty-dot orbital basis. The pair
//! Hartree functional removes the average self term at finite N.
use super::{Simulation,NONE};
use crate::device::Island;
use crate::orbitals::{self,Orbitals,SILICON_MASSES};
use anyhow::{Result,bail,ensure};
use faer::{Mat,Side};
use serde::Serialize;

#[derive(Clone,Debug,Serialize)]
pub struct IslandPoint {
    pub electrons:usize, pub total_energies:[f64;3], pub addition_energy:f64,
    #[serde(skip_serializing_if="Option::is_none")] pub energy_bounds:Option<[f64;3]>,
    pub lever_arms:Vec<f64>, pub nodes:Vec<usize>, pub electron_counts:Vec<f64>,
}

fn dot(a:&[f64],b:&[f64]) -> f64 {a.iter().zip(b).map(|(x,y)|x*y).sum()}

struct Ground {energy:f64,charge:Vec<f64>}
struct Basis<'a> {nodes:&'a [usize],waves:Mat<f64>,bare:Mat<f64>,copies:usize}

impl Basis<'_> {
    fn evaluate(&self,sim:&mut Simulation,p:&Mat<f64>,n:usize) -> Result<(Ground,Mat<f64>)> {
        // waves contains sqrt(box volume) times the envelope.
        let mixed=&self.waves*p;
        let mut charge=vec![0.;self.waves.nrows()];
        for j in 0..p.ncols() {for (i,q) in charge.iter_mut().enumerate() {*q+=mixed[(i,j)]*self.waves[(i,j)];}}
        let field=sim.hartree(self.nodes,&charge)?;
        let pair=(n-1) as f64/n as f64;
        let driven=Mat::from_fn(charge.len(),p.ncols(),|i,j|self.waves[(i,j)]*field[i]*pair);
        let mut h=self.waves.transpose()*&driven;
        let mut energy=0.5*pair*dot(&charge,&field);
        for j in 0..p.ncols() {
            for i in 0..p.nrows() {
                energy+=self.bare[(i,j)]*p[(i,j)];
                h[(i,j)]+=self.bare[(i,j)];
            }
            h[(j,j)]-=self.bare[(0,0)];
        }
        Ok((Ground {energy,charge},h))
    }

    fn ground(&self,sim:&mut Simulation,n:usize) -> Result<Ground> {
        let dim=self.waves.ncols();
        if n==0 {return Ok(Ground {energy:0.,charge:vec![0.;self.waves.nrows()]});}
        let occupation=|i:usize|n.saturating_sub(i.saturating_mul(self.copies)).min(self.copies) as f64;
        let mut p=Mat::from_fn(dim,dim,|i,j|if i==j {occupation(i)} else {0.});
        let mut search=p.clone();
        let mut step=10.;
        let mut age=0;
        let mut last_gap=f64::INFINITY;
        for _ in 0..1000 {
            let (_,h)=self.evaluate(sim,&search,n)?;
            // Projection onto 0 <= P <= multiplicity, trace(P) = N.
            loop {
                let trial=Mat::from_fn(dim,dim,|i,j|search[(i,j)]-step*h[(i,j)]);
                let ev=trial.self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("island projection: {e:?}"))?;
                let mut lo=ev.S()[0]-self.copies as f64;
                let mut hi=ev.S()[dim-1];
                for _ in 0..56 {
                    let mid=0.5*(lo+hi);
                    let sum=(0..dim).map(|j|(ev.S()[j]-mid).clamp(0.,self.copies as f64)).sum::<f64>();
                    if sum>n as f64 {lo=mid;} else {hi=mid;}
                }
                let weighted=Mat::from_fn(dim,dim,|i,j|ev.U()[(i,j)]*(ev.S()[j]-hi).clamp(0.,self.copies as f64));
                let next=weighted*ev.U().transpose();
                let (candidate,g)=self.evaluate(sim,&next,n)?;
                let (mut curvature,mut norm,mut restart)=(0.,0.,0.);
                for j in 0..dim {for i in 0..dim {
                    let diff=next[(i,j)]-search[(i,j)];
                    curvature+=(g[(i,j)]-h[(i,j)])*diff;
                    restart-=diff*(next[(i,j)]-p[(i,j)]);
                    norm+=diff*diff;
                }}
                if curvature>norm/step+1e-23 {
                    step*=0.5;
                    ensure!(step>1e-12,"island line search stalled");
                    continue;
                }
                // Filling the lowest eigenvalues minimizes the linearized
                // functional, giving a bound on the remaining energy error.
                let eig=g.self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("island gradient: {e:?}"))?;
                let mut gap=0.;
                for j in 0..dim {
                    gap-=occupation(j)*eig.S()[j];
                    for i in 0..dim {gap+=next[(i,j)]*g[(i,j)];}
                }
                last_gap=gap;
                if gap<=2e-9 {return Ok(candidate);}
                if restart>0. {age=0;}
                let beta=age as f64/(age+3) as f64;
                age+=1;
                search=Mat::from_fn(dim,dim,|i,j|next[(i,j)]+beta*(next[(i,j)]-p[(i,j)]));
                p=next;
                step*=1.15;
                break;
            }
        }
        bail!("island ground state did not converge at N={n}, remaining energy bound {last_gap} eV")
    }
}

impl Simulation {
    // Enrich the trial space with occupied orbitals of the current Hartree
    // Hamiltonian. Its lowest eigenvalue sum bounds the linear functional
    // over the entire real-space grid, including states outside our basis.
    fn adaptive_ground(&mut self,o:&Orbitals,bounds:[[f64;2];3],copies:usize,n:usize) -> Result<(Ground,f64)> {
        if n==0 {return Ok((Ground {energy:0.,charge:vec![0.;o.nodes.len()]},0.));}
        if n==1 {
            let charge=o.amplitudes[0].iter().zip(&o.volumes).map(|(u,v)|u*u*v).collect();
            return Ok((Ground {energy:o.levels[0],charge},0.));
        }
        let mut waves:Vec<Vec<f64>>=o.amplitudes.iter().map(|v|v.iter().zip(&o.volumes).map(|(a,b)|a*b.sqrt()).collect()).collect();
        let mut applied:Vec<Vec<f64>>=waves.iter().zip(&o.levels).map(|(v,e)|v.iter().map(|a|a*e).collect()).collect();
        let pairs=(n-1) as f64/n as f64;
        let mut last=f64::INFINITY;
        for _ in 0..25 {
            let dim=waves.len();
            let basis=Basis {nodes:&o.nodes,copies,waves:Mat::from_fn(o.nodes.len(),dim,|i,j|waves[j][i]),
                bare:Mat::from_fn(dim,dim,|i,j|0.5*(dot(&waves[i],&applied[j])+dot(&waves[j],&applied[i])))};
            let ground=basis.ground(self,n)?;
            let field=self.hartree(&o.nodes,&ground.charge)?.into_iter().map(|v|pairs*v).collect::<Vec<_>>();
            let mut band=self.state.psi.iter().map(|v|-v).collect::<Vec<_>>();
            for (&i,v) in o.nodes.iter().zip(&field) {band[i]+=v;}
            let d=&self.device;
            let next=orbitals::solve([&d.x,&d.y,&d.z],&d.cells,bounds,&band,SILICON_MASSES,n.div_ceil(copies))?;
            let minimum=next.levels.iter().enumerate().map(|(i,e)|e*(n-i*copies).min(copies) as f64).sum::<f64>();
            last=ground.energy+0.5*dot(&ground.charge,&field)-minimum;
            ensure!(last >= -1e-8,"negative full-grid island energy gap {last} eV");
            if last<=2e-7 {return Ok((ground,last.max(0.)));}
            for (v,e) in next.amplitudes.iter().zip(next.levels) {
                let mut w=v.iter().zip(&o.volumes).map(|(a,b)|a*b.sqrt()).collect::<Vec<_>>();
                let mut h=w.iter().zip(&field).map(|(a,p)|a*(e-p)).collect::<Vec<_>>();
                // Apply the same basis change to H0*w, so the physical
                // one-body energy remains defined by the empty-dot potential.
                for _ in 0..2 {for (q,hq) in waves.iter().zip(&applied) {
                    let c=dot(q,&w);
                    for i in 0..w.len() {w[i]-=c*q[i];h[i]-=c*hq[i];}
                }}
                let norm=dot(&w,&w).sqrt();
                if norm>1e-5 {
                    for (a,b) in w.iter_mut().zip(&mut h) {*a/=norm;*b/=norm;}
                    waves.push(w);
                    applied.push(h);
                }
            }
            ensure!(waves.len()>dim,"full-grid island basis stalled, energy gap {last} eV");
        }
        bail!("full-grid island energy gap {last} eV after basis enrichment")
    }

    // Solve G q = potential on a floating metal sheet. G uses the same
    // screened response, units and boundary conditions as the orbitals.
    fn metal_charge(&mut self,nodes:&[usize],voltage:&[f64]) -> Result<Vec<f64>> {
        let mut charge=vec![0.;nodes.len()];
        let mut r=voltage.to_vec();
        let mut d=r.clone();
        let mut rr=dot(&r,&r);
        let tolerance=rr*1e-18;
        for _ in 0..500 {
            if rr<=tolerance {return Ok(charge);}
            let field=self.hartree(nodes,&d)?;
            let step=rr/dot(&d,&field);
            for j in 0..d.len() {
                charge[j]+=step*d[j];
                r[j]-=step*field[j];
            }
            let next=dot(&r,&r);
            for j in 0..d.len() {d[j]=r[j]+next/rr*d[j];}
            rr=next;
        }
        bail!("metal island potential did not converge")
    }

    pub(super) fn island_point(&mut self,spec:&Island,o:&Orbitals,drives:&[Vec<f64>],bounds:[[f64;2];3]) -> Result<IslandPoint> {
        let n=spec.electrons;
        let mut energy_bounds=None;
        let (nodes,states)=if let Some(disk)=&spec.metal_disk {
            let [cx,cy,cz]=disk.center;
            ensure!(disk.radius.is_finite() && disk.radius>0. && cx-disk.radius>=bounds[0][0] && cx+disk.radius<=bounds[0][1]
                && cz-disk.radius>=bounds[2][0] && cz+disk.radius<=bounds[2][1] && (bounds[1][0]..=bounds[1][1]).contains(&cy),"metal disk outside quantum region");
            let y=self.device.y.iter().position(|v|(v-cy).abs()<1e-16).ok_or_else(||anyhow::anyhow!("disk needs a grid plane at its center y"))?;
            let (nx,ny)=(self.device.nx(),self.device.ny());
            let mut nodes=vec![];
            for (k,&z) in self.device.z.iter().enumerate() {for (i,&x) in self.device.x.iter().enumerate() {
                if (x-cx).hypot(z-cz)<=disk.radius {
                    let at=i+nx*(y+ny*k);
                    ensure!(self.psi_index[at]!=NONE && self.geometry.semi[at],"disk intersects electrode or lies outside silicon");
                    nodes.push(at);
                }
            }}
            ensure!(!nodes.is_empty(),"empty metal disk");
            let unit=self.metal_charge(&nodes,&vec![1.;nodes.len()])?;
            let cap=unit.iter().sum::<f64>();
            let band=nodes.iter().map(|&i|-self.state.psi[i]).collect::<Vec<_>>();
            let offset=self.metal_charge(&nodes,&band)?;
            let q0=offset.iter().sum::<f64>();
            let states=[n-1,n,n+1].map(|count|{
                let mu=(count as f64+q0)/cap;
                let charge=unit.iter().zip(&offset).map(|(a,b)|mu*a-b).collect::<Vec<_>>();
                let energy=0.5*(mu*count as f64+dot(&charge,&band));
                Ground {energy,charge}
            });
            (nodes,states)
        } else if spec.adaptive_basis {
            let mut ground=|count|self.adaptive_ground(o,bounds,spec.multiplicity,count);
            let [(left,a),(center,b),(right,c)]=[ground(n-1)?,ground(n)?,ground(n+1)?];
            energy_bounds=Some([a,b,c]);
            (o.nodes.clone(),[left,center,right])
        } else {
            let waves=Mat::from_fn(o.nodes.len(),o.levels.len(),|i,j|o.amplitudes[j][i]*o.volumes[i].sqrt());
            let bare=Mat::from_fn(o.levels.len(),o.levels.len(),|i,j|if i==j {o.levels[j]} else {0.});
            let basis=Basis {nodes:&o.nodes,waves,bare,copies:spec.multiplicity};
            (o.nodes.clone(),[basis.ground(self,n-1)?,basis.ground(self,n)?,basis.ground(self,n+1)?])
        };
        let total_energies=states.each_ref().map(|s|s.energy);
        let addition_energy=(total_energies[2]-total_energies[1])-(total_energies[1]-total_energies[0]);
        let lever_arms=drives.iter().enumerate().map(|(k,rhs)|nodes.iter().enumerate().map(|(j,&i)|{
            let field=if self.psi_index[i]==NONE {f64::from(self.contact_of[i]==k)} else {rhs[self.psi_index[i]]};
            (states[2].charge[j]-states[1].charge[j])*field
        }).sum()).collect();
        let [_,occupied,_]=states;
        Ok(IslandPoint {energy_bounds,electrons:n,total_energies,addition_energy,lever_arms,nodes,electron_counts:occupied.charge})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cell,Contact,Device};
    use crate::material::{EPS0,Q,Material,Physics};
    use crate::solve::{Controls,LinearSolver};

    #[test]
    fn a_floating_thin_disk_has_the_interface_capacitance() {
        // Mirror planes at x=z=0. Stretch the exterior to put the
        // grounded faces far from the disk without refining empty space.
        let radius=20e-7;
        let per_radius=16;
        let h=radius/per_radius as f64;
        let stretch=|mut v:Vec<f64>| {
            let mut step=h;
            while *v.last().unwrap()<60.*radius {
                v.push(v.last().unwrap()+step);
                step*=1.36;
            }
            v
        };
        let x=stretch((0..=per_radius).map(|i|i as f64*h).collect());
        let half=stretch(vec![0.]);
        let y=half[1..].iter().rev().map(|v|-v).chain(half.iter().copied()).collect::<Vec<_>>();
        let (nx,ny)=(x.len(),y.len());
        let mut cells=vec![];
        let mut wall=vec![];
        let mut disk=vec![];
        for k in 0..nx {for (j,&yy) in y.iter().enumerate() {for i in 0..nx {
            let at=i+nx*(j+ny*k);
            if i+1<nx && j+1<ny && k+1<nx {cells.push(if yy<0. {Cell::Insulator(3.9)} else {Cell::Silicon});}
            if i+1==nx || k+1==nx || j==0 || j+1==ny {wall.push(at);}
            if yy==0. && x[k].hypot(x[i])<=radius {disk.push(at);}
        }}}
        let nn=nx*ny*nx;
        let d=Device {x:x.clone(),y,z:x,width:radius,cells,donors:vec![0.;nn],acceptors:vec![0.;nn],
            reference:[None,None],contacts:vec![Contact {name:"shell".into(),nodes:wall,barrier:Some(0.)}]};
        let mat=Material::silicon(4.2,&Physics::default()).unwrap();
        let exact=8.*0.5*(mat.eps+3.9*EPS0)*radius;
        let mut sim=Simulation::new(d,mat,Controls {carriers:Some("none".into()),device:"cpu".into(),linear_solver:LinearSolver::Lu,..Default::default()}).unwrap();
        sim.empty_dot=vec![true;nn];
        sim.poisson_equation(&vec![0.;nn],true);
        sim.poisson.factor().unwrap();
        let charge=sim.metal_charge(&disk,&vec![1.;disk.len()]).unwrap();
        let c=4.*Q*charge.iter().sum::<f64>();
        eprintln!("disk {nx}x{ny}x{nx}, C={:.6} aF, isolated interface disk {:.6} aF, error {:.4}%",c*1e18,exact*1e18,100.*(c/exact-1.));
        assert!((c/exact-1.).abs()<0.03);
    }
}
