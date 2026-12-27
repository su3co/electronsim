//! Solve the terminal open-circuit equations with the device equations solved
//! at each trial voltage. Perturb only floating terminals, holding the same
//! charge history on every trial of a transient time step.
use super::*;
use anyhow::ensure;
use faer::{Mat,linalg::solvers::Solve};

pub(super) fn open_circuit<T>(initial:&[f64],free:&[usize],vt:f64,tol:f64,
    mut evaluate:impl FnMut(&[f64])->Result<(Vec<f64>,T)>) -> Result<(Vec<f64>,T)> {
    let mut bias=initial.to_vec();
    let nv=free.len();
    let probe=(vt*1e-3).max(1e-8);
    for _ in 0..100 {
        let (residual,value)=evaluate(&bias)?;
        if free.iter().all(|&k|residual[k]==0.) {return Ok((bias,value));}
        let mut jac=Mat::zeros(nv,nv);
        for (j,&k) in free.iter().enumerate() {
            let mut shifted=bias.clone();
            shifted[k]+=probe;
            let (test,_)=evaluate(&shifted)?;
            for (i,&r) in free.iter().enumerate() {jac[(i,j)]=(test[r]-residual[r])/probe;}
        }
        let mut rhs=Mat::zeros(nv,1);
        for (i,&k) in free.iter().enumerate() {
            let scale=(0..nv).map(|j|jac[(i,j)].abs()).fold(0.,f64::max);
            ensure!(scale.is_finite() && scale>0.,"floating terminal has no resolved current response to voltage");
            rhs[(i,0)]=-residual[k]/scale;
            for j in 0..nv {jac[(i,j)]/=scale;}
        }
        let step=jac.partial_piv_lu().solve(&rhs);
        let largest=step.col(0).iter().map(|d|d.abs()).fold(0.,f64::max);
        ensure!(step.col(0).iter().all(|v|v.is_finite()),"singular floating terminal conductance");
        let damping=if largest>0.1 {0.1/largest} else {1.};
        for (j,&k) in free.iter().enumerate() {bias[k]+=step[(j,0)]*damping;}
        if largest<=tol {
            let (_,value)=evaluate(&bias)?;
            return Ok((bias,value));
        }
    }
    anyhow::bail!("floating terminal current did not reach zero within the voltage tolerance")
}

/// A single released electrode has a scalar charge constraint. Two solved
/// voltages give its local slope; probe again if a secant stops reducing the
/// residual. Every trial uses the same finite-volume charge history.
pub(super) fn open_scalar<T>(initial:&[f64],k:usize,vt:f64,tol:f64,
    mut evaluate:impl FnMut(&[f64])->Result<(Vec<f64>,T)>) -> Result<T> {
    let mut bias=initial.to_vec();
    let probe=(vt*1e-3).max(1e-8);
    let (mut residual,mut value)=evaluate(&bias)?;
    let mut slope=None;
    for _ in 0..100 {
        let f=residual[k];
        if f==0. {return Ok(value);}
        let g=if let Some(g)=slope.take() {g} else {
            let mut shifted=bias.clone();
            shifted[k]+=probe;
            (evaluate(&shifted)?.0[k]-f)/probe
        };
        ensure!(g.is_finite() && g!=0.,"floating terminal has no resolved charge response to voltage");
        let delta=(-f/g).clamp(-0.1,0.1);
        bias[k]+=delta;
        (residual,value)=evaluate(&bias)?;
        if delta.abs()<=tol {return Ok(value);}
        if residual[k].abs()<0.8*f.abs() {
            let secant=(residual[k]-f)/delta;
            if secant.is_finite() && secant*g>0. {slope=Some(secant);}
        }
    }
    anyhow::bail!("floating terminal charge did not converge within the voltage tolerance")
}

impl Simulation {
    pub(crate) fn floating_at(&self,point:usize) -> Result<Vec<usize>> {
        let Some(names)=self.controls.floating.get(point) else {return Ok(vec![]);};
        self.floating_names(names,true)
    }

    pub(crate) fn floating_names(&self,names:&[String],dc:bool) -> Result<Vec<usize>> {
        if names.is_empty() {return Ok(vec![]);}
        let mut free=vec![];
        for name in names {
            let k=self.device.contact(name)?;
            ensure!(!dc || self.device.contacts[k].barrier.is_none(),"floating DC potential of an insulated gate is undetermined by zero current");
            ensure!(!free.contains(&k),"duplicate floating contact {name}");
            free.push(k);
        }
        ensure!(self.device.contacts.iter().enumerate().any(|(k,c)|c.barrier.is_none() && !free.contains(&k)),
            "a floating-contact solve needs a driven ohmic reference");
        Ok(free)
    }

    pub(crate) fn solve_floating(&mut self,to:&[f64],free:&[usize]) -> Result<Effort> {
        if free.is_empty() {return self.solve(to);}
        let mut effort=Effort::default();
        open_circuit(to,free,self.material.vt,self.material.vt*self.controls.tolerance,|bias| {
            let e=self.solve(bias)?;
            effort.rounds+=e.rounds;effort.factorisations+=e.factorisations;
            effort.steps+=e.steps;effort.retries+=e.retries;
            Ok((self.terminals().iter().map(|v|v.current).collect(),()))
        })?;
        Ok(effort)
    }
}
