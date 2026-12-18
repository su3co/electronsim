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
    let mut seed=72315631u64;
    for state in 0..count {
        let mut start=(0..n).map(|_|{
            seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;
            ((seed>>11) as f64)*2f64.powi(-52)-1.
        }).collect::<Vec<_>>();
        let limit=(n-state).min(40);
        let mut converged=false;
        for _ in 0..12 {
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
                    let residual=h.iter().zip(&u).map(|(a,b)|(a-energy*b).powi(2)).sum::<f64>().sqrt();
                    if residual<=2e-10*energy.abs().max(1e-6) {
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
        if !converged {bail!("shift-invert Lanczos did not converge for orbital {state}");}
    }
    Ok((levels,locked))
}
