//! Restarted GMRES on the assembled sparse device Jacobian. The block
//! Jacobi preconditioner follows a coarse Galerkin correction. Each local
//! solve keeps the potentials and carriers of one spatial patch together.
use anyhow::Result;
use electronsim_core::{kept::on_own_threads,sparse::{General,Pattern}};
use faer::{Mat,MatRef,MatMut,Par,dyn_stack::{MemStack,StackReq},matrix_free::{LinOp,Precond},
    sparse::{SymbolicSparseColMat,SparseColMatRef}};
use rayon::prelude::*;

struct Block { rows:Vec<usize>, slots:Vec<usize>, lu:General<f64> }

pub(super) struct Krylov {
    matrix:SymbolicSparseColMat<usize>,
    place:Vec<usize>,
    values:Vec<f64>,
    blocks:Vec<Block>,
    // One constant basis function per field and patch. The projected
    // Jacobian carries long-wavelength errors between the local solves.
    field:Vec<usize>,
    coarse_slot:Vec<usize>,
    // Compressed A Z subtracts the coarse correction from each local RHS.
    lift_slot:Vec<usize>,
    lift:Vec<Vec<(usize,usize)>>,
    lift_values:Vec<f64>,
    coarse_values:Vec<f64>,
    coarse:General<f64>,
    coarse_count:usize,
}

impl std::fmt::Debug for Krylov {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>) -> std::fmt::Result {f.write_str("device block Jacobi")}
}

impl Krylov {
    pub fn new(p:&Pattern,group:&[usize]) -> Result<Self> {
        let max=group.iter().copied().max().unwrap_or(0);
        let mut rows=vec![vec![];1+max/3];
        let mut representatives=vec![usize::MAX;max+1];
        let mut field=Vec::with_capacity(group.len());
        let mut count=0;
        for &g in group {
            if representatives[g]==usize::MAX {representatives[g]=count;count+=1;}
            field.push(representatives[g]);
        }
        let mut coarse_pattern=Pattern::new(count);
        let coarse_slot=p.entries.iter().map(|&(r,c)| coarse_pattern.slot(field[r as usize],field[c as usize])).collect();
        let coarse_values=vec![0.;coarse_pattern.len()];
        let coarse=General::new(&coarse_pattern,false)?;
        let mut lift=vec![Vec::<(usize,usize)>::new();p.n];
        let mut lift_values=vec![];
        let lift_slot=p.entries.iter().map(|&(r,c)| {
            let row=&mut lift[r as usize];
            let col=field[c as usize];
            if let Some((_,k))=row.iter().find(|(j,_)| *j==col) {return *k;}
            let k=lift_values.len();
            row.push((col,k));
            lift_values.push(0.);
            k
        }).collect();
        let mut index=vec![0;p.n];
        for (i,&g) in group.iter().enumerate() {index[i]=rows[g/3].len(); rows[g/3].push(i);}
        let mut patterns:Vec<_>=rows.iter().map(|r| Pattern::new(r.len())).collect();
        let mut slots=vec![vec![];rows.len()];
        for (k,&(r,c)) in p.entries.iter().enumerate() {
            let (r,c)=(r as usize,c as usize);
            if group[r]/3==group[c]/3 {
                let g=group[r]/3;
                patterns[g].slot(index[r],index[c]);
                slots[g].push(k);
            }
        }
        let blocks=on_own_threads(|| rows.into_par_iter().zip(slots).zip(patterns).filter(|((r,_),_)| !r.is_empty())
            .map(|((rows,slots),p)| Ok(Block {rows,slots,lu:General::new(&p,false)?})).collect::<Result<Vec<_>>>())?;
        let (matrix,place)=p.columns();
        Ok(Self {matrix,place,values:vec![0.;p.len()],blocks,field,coarse_slot,lift_slot,lift,lift_values,coarse_values,coarse,coarse_count:count})
    }
    pub fn factor(&mut self,values:&[f64]) -> Result<()> {
        for (&i,&v) in self.place.iter().zip(values) {self.values[i]=v;}
        self.lift_values.fill(0.);
        for (&k,&v) in self.lift_slot.iter().zip(values) {self.lift_values[k]+=v;}
        self.coarse_values.fill(0.);
        for (&k,&v) in self.coarse_slot.iter().zip(values) {self.coarse_values[k]+=v;}
        self.coarse.factor_unchecked(&self.coarse_values).map_err(|_| anyhow::anyhow!("singular coarse device preconditioner"))?;
        on_own_threads(|| self.blocks.par_iter_mut().try_for_each(|b| {
            let entries=b.slots.iter().map(|&k| values[k]).collect::<Vec<_>>();
            b.lu.factor_unchecked(&entries).map_err(|_| anyhow::anyhow!("singular device preconditioner block"))
        }))
    }
    pub fn solve(&self,rhs:&mut [f64]) -> Result<usize> {
        if rhs.iter().all(|&v| v==0.) {return Ok(0);}
        let n=rhs.len();
        let a=SparseColMatRef::new(self.matrix.as_ref(),&self.values);
        let b=Mat::from_fn(n,1,|i,_| rhs[i]);
        let mut x=Mat::zeros(n,1);
        let (_,iterations)=faer_gmres::restarted_gmres(a,b.as_ref(),x.as_mut(),32.min(n),24,2e-11,0.,Some(self),Par::Seq)
            .map_err(|e| anyhow::anyhow!("device GMRES: {e}"))?;
        for i in 0..n {rhs[i]=x[(i,0)];}
        Ok(iterations)
    }
}

impl LinOp<f64> for Krylov {
    fn nrows(&self) -> usize {self.matrix.nrows()}
    fn ncols(&self) -> usize {self.matrix.ncols()}
    fn apply_scratch(&self,_:usize,_:Par) -> StackReq {StackReq::empty()}
    fn apply(&self,mut out:MatMut<f64>,rhs:MatRef<f64>,_:Par,_:&mut MemStack) {
        for j in 0..rhs.ncols() {
            let mut coarse=vec![0.;self.coarse_count];
            for (i,&g) in self.field.iter().enumerate() {coarse[g]+=rhs[(i,j)];}
            self.coarse.solve(&mut coarse,false);
            let parts:Vec<_>=on_own_threads(|| self.blocks.par_iter().map(|block| {
                let mut v=block.rows.iter().map(|&i| {
                    let lifted=self.lift[i].iter().map(|&(g,k)| self.lift_values[k]*coarse[g]).sum::<f64>();
                    rhs[(i,j)]-lifted
                }).collect::<Vec<_>>();
                block.lu.solve(&mut v,false);
                v
            }).collect());
            for (block,v) in self.blocks.iter().zip(parts) {
                for (&row,value) in block.rows.iter().zip(v) {out[(row,j)]=value+coarse[self.field[row]];}
            }
        }
    }
    fn conj_apply(&self,out:MatMut<f64>,rhs:MatRef<f64>,p:Par,s:&mut MemStack) {self.apply(out,rhs,p,s);}
}
impl Precond<f64> for Krylov {
    fn apply_in_place_scratch(&self,_:usize,_:Par) -> StackReq {StackReq::empty()}
    fn apply_in_place(&self,rhs:MatMut<f64>,p:Par,s:&mut MemStack) {
        let input=rhs.to_owned();
        self.apply(rhs,input.as_ref(),p,s);
    }
    fn conj_apply_in_place(&self,rhs:MatMut<f64>,p:Par,s:&mut MemStack) {self.apply_in_place(rhs,p,s);}
}
