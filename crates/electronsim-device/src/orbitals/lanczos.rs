//! Deflated shift-invert Lanczos. A fresh start in the orthogonal complement
//! after locking each state also recovers exact multiplicities.
use anyhow::{Result,bail,ensure};
use faer::{Mat,Side};

fn dot(a:&[f64],b:&[f64]) -> f64 {a.iter().zip(b).map(|(x,y)|x*y).sum()}

fn remove(v:&mut [f64],basis:&[Vec<f64>]) {
    for q in basis {
        let c=dot(v,q);
        for (v,q) in v.iter_mut().zip(q) {*v-=c*q;}
    }
}

pub(super) fn lowest(n:usize,count:usize,inverse:impl Fn(&mut [f64]),apply:impl Fn(&[f64])->Vec<f64>) -> Result<(Vec<f64>,Vec<Vec<f64>>)> {
    let mut locked=Vec::new();
    let mut levels=Vec::new();
    let mut refine_space=false;
    let mut seed=72315631u64;
    for state in 0..count {
        let mut start=(0..n).map(|_|{
            seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;
            ((seed>>11) as f64)*2f64.powi(-52)-1.
        }).collect::<Vec<_>>();
        let mut converged=false;
        let mut best=f64::INFINITY;
        for restart in 0..12 {
            let limit=(n-state).min(40+8*restart);
            remove(&mut start,&locked);
            remove(&mut start,&locked);
            let norm=dot(&start,&start).sqrt();
            ensure!(norm.is_finite() && norm>0.,"empty Lanczos start");
            for v in &mut start {*v/=norm;}
            let mut basis=vec![start];
            let mut projected=Mat::zeros(limit,limit);
            start=vec![];
            for j in 0..limit {
                let mut w=basis[j].clone();
                inverse(&mut w);
                projected[(j,j)]=dot(&basis[j],&w);
                for _ in 0..2 {remove(&mut w,&locked);remove(&mut w,&basis);}
                let next=dot(&w,&w).sqrt();
                let breakdown=next<=32.*f64::EPSILON*projected[(j,j)].abs();
                if j+1==limit || breakdown || (j+1)%6==0 {
                    let ev=projected.as_ref().submatrix(0,0,j+1,j+1).self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("Lanczos Ritz solve: {e:?}"))?;
                    let mut u=vec![0.;n];
                    for (k,q) in basis.iter().enumerate() {
                        let c=ev.U()[(k,j)];
                        for (a,b) in u.iter_mut().zip(q) {*a+=c*b;}
                    }
                    let h=apply(&u);
                    let energy=dot(&u,&h);
                    let mut residual=h.iter().zip(&u).map(|(a,b)|a-energy*b).collect::<Vec<_>>();
                    let tolerance=2e-10*energy.abs().max(1e-6);
                    let full=dot(&residual,&residual).sqrt();
                    // A locked, nearly degenerate state can leave a residual
                    // inside the locked span. A final Ritz rotation removes it.
                    remove(&mut residual,&locked);
                    let outside=dot(&residual,&residual).sqrt();
                    best=best.min(outside);
                    if outside<=tolerance/(count as f64).sqrt() {
                        refine_space|=full>tolerance;
                        locked.push(u);
                        levels.push(energy);
                        converged=true;
                        break;
                    }
                    if j+1==limit || breakdown {start=u;break;}
                }
                projected[(j+1,j)]=next;
                for v in &mut w {*v/=next;}
                basis.push(w);
            }
            if converged {break;}
        }
        if !converged {bail!("shift-invert Lanczos did not converge for orbital {state} (projected residual {best:e} eV)");}
    }
    if refine_space {
        let mut projected=Mat::zeros(count,count);
        for (j,u) in locked.iter().enumerate() {
            let h=apply(u);
            for i in j..count {projected[(i,j)]=dot(&locked[i],&h);}
        }
        let ev=projected.self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("locked Ritz solve: {e:?}"))?;
        let mut rotated=Vec::with_capacity(count);
        for j in 0..count {
            let mut u=vec![0.;n];
            for (k,q) in locked.iter().enumerate() {
                let c=ev.U()[(k,j)];
                for (v,&w) in u.iter_mut().zip(q) {*v+=c*w;}
            }
            let e=ev.S()[j];
            let residual=apply(&u).iter().zip(&u).map(|(a,b)|(a-e*b).powi(2)).sum::<f64>().sqrt();
            ensure!(residual<=2e-10*e.abs().max(1e-6),"orbital {j} residual {residual:e} eV after Ritz rotation");
            levels[j]=e;
            rotated.push(u);
        }
        locked=rotated;
    }
    Ok((levels,locked))
}
