//! For an additive potential in a solid box, changing the transverse basis
//! makes the *same shifted 3-D matrix* block diagonal. Krylov vectors still
//! span the full volume. Each longitudinal block then needs only a line LU.
use super::Axis;
use anyhow::{Result,ensure};
use electronsim_core::sparse::{Lu,Pattern};
use faer::{Mat,Side};

pub(super) struct Modes {
    nx:usize, ny:usize, nz:usize,
    diagonal:Vec<f64>, upper:Vec<f64>, offsets:Vec<f64>,
    lu:Lu, factors:Vec<Vec<f64>>, y:Mat<f64>, z:Mat<f64>,
}

impl Modes {
    pub(super) fn new(lines:&[Axis;3],v:&[f64]) -> Result<Option<Self>> {
        let [nx,ny,nz]=lines.each_ref().map(|a|a.volume.len());
        let scale=v.iter().copied().fold(0.,f64::max);
        let axis_potential=[v[..nx].to_vec(),(0..ny).map(|j|v[j*nx]-v[0]).collect(),(0..nz).map(|k|v[k*nx*ny]-v[0]).collect()];
        if v.iter().enumerate().any(|(i,&e)|(axis_potential[0][i%nx]+axis_potential[1][(i/nx)%ny]+axis_potential[2][i/(nx*ny)]-e).abs()>32.*f64::EPSILON*scale) {
            return Ok(None);
        }
        let transverse=|k:usize| {
            let a=&lines[k];
            let n=a.volume.len();
            let mut h=Mat::zeros(n,n);
            for i in 0..n {
                h[(i,i)]=a.diagonal[i]+axis_potential[k][i];
                if i+1<n {h[(i+1,i)]=a.upper[i];}
            }
            h.self_adjoint_eigen(Side::Lower).map_err(|e|anyhow::anyhow!("transverse basis: {e:?}"))
        };
        let (ey,ez)=(transverse(1)?,transverse(2)?);
        let offsets=(0..nz).flat_map(|k|(0..ny).map({let (ey,ez)=(&ey,&ez);move |j|ey.S()[j]+ez.S()[k]})).collect::<Vec<_>>();
        let diagonal:Vec<_>=lines[0].diagonal.iter().zip(&axis_potential[0]).map(|(a,b)|a+b).collect();
        let upper=lines[0].upper.clone();
        let mut p=Pattern::stencil(nx);
        let slots=(0..nx).map(|i|p.slot(i,i)).collect::<Vec<_>>();
        let mut base=diagonal.clone();
        for (i,&h) in upper.iter().enumerate() {p.slot(i,i+1);p.slot(i+1,i);base.extend([h,h]);}
        let mut first=base.clone();
        for &slot in &slots {first[slot]+=offsets[0];}
        let (lu,first)=Lu::analyze(&p,&first,&|i|format!("orbital plane {i}"))?;
        let mut factors=vec![first];
        for &offset in &offsets[1..] {
            let mut f=base.clone();
            for &slot in &slots {f[slot]+=offset;}
            f.resize(lu.nslots,0.);
            ensure!(lu.factor(&mut f).is_ok(),"singular transverse mode");
            factors.push(f);
        }
        Ok(Some(Self {nx,ny,nz,diagonal,upper,offsets,lu,factors,y:ey.U().to_owned(),z:ez.U().to_owned()}))
    }

    pub(super) fn inverse(&self,v:&mut [f64]) {
        for (line,f) in v.chunks_exact_mut(self.nx).zip(&self.factors) {self.lu.solve(f,line);}
    }

    pub(super) fn apply(&self,v:&[f64]) -> Vec<f64> {
        let mut out=vec![0.;v.len()];
        for ((x,y),&offset) in v.chunks_exact(self.nx).zip(out.chunks_exact_mut(self.nx)).zip(&self.offsets) {
            for i in 0..self.nx {y[i]=(self.diagonal[i]+offset)*x[i];}
            for (i,&h) in self.upper.iter().enumerate() {y[i]+=h*x[i+1];y[i+1]+=h*x[i];}
        }
        out
    }

    pub(super) fn to_grid(&self,v:&mut [f64]) {
        let (nx,ny,nz)=(self.nx,self.ny,self.nz);
        for plane in v.chunks_exact_mut(nx*ny) {
            let x=faer::MatRef::from_column_major_slice(plane,nx,ny)*self.y.transpose();
            for j in 0..ny {plane[j*nx..(j+1)*nx].copy_from_slice(x.col_as_slice(j));}
        }
        let x=faer::MatRef::from_column_major_slice(v,nx*ny,nz)*self.z.transpose();
        for k in 0..nz {v[k*nx*ny..(k+1)*nx*ny].copy_from_slice(x.col_as_slice(k));}
    }
}
