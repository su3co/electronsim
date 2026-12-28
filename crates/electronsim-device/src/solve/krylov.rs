//! Restarted GMRES on the assembled sparse device Jacobian. The block
//! Jacobi preconditioner follows a coarse Galerkin correction. Each local
//! solve keeps the potentials and carriers of one spatial patch together.
use anyhow::Result;
use electronsim_core::{kept::on_own_threads,sparse::{General,Pattern}};
use faer::{Mat,MatRef,MatMut,Par,dyn_stack::{MemStack,StackReq},matrix_free::{LinOp,Precond},
    sparse::{SymbolicSparseColMat,SparseColMatRef}};
use rayon::prelude::*;

const TOLERANCE:f64=2e-11;
const RESTART:usize=32;
const CYCLES:usize=24;
const DIRECT_LIMIT:f64=8e9;

/// GMRES used up its iterations.
#[derive(Debug)]
pub(super) struct Stalled {iterations:usize,residual:f64}

impl std::fmt::Display for Stalled {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f,"GMRES stalled at a relative residual of {:.1e} after {} iterations ({TOLERANCE:e} is needed)",self.residual,self.iterations)
    }
}
impl std::error::Error for Stalled {}

/// The grid points from which a volume is solved by GMRES.
#[cfg(not(test))]
pub(super) fn volume_points() -> usize {super::KRYLOV_VOLUME_POINTS}
/// The largest sparse LU factorization that replaces GMRES unasked (bytes).
#[cfg(not(test))]
pub(super) fn direct_limit() -> f64 {DIRECT_LIMIT}
#[cfg(test)]
pub(super) use tests::{direct_limit,volume_points};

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
        #[cfg(test)]
        if tests::STALL.get() {return Err(Stalled {iterations:0,residual:1.}.into());}
        let n=rhs.len();
        let a=SparseColMatRef::new(self.matrix.as_ref(),&self.values);
        let b=Mat::from_fn(n,1,|i,_| rhs[i]);
        let mut x=Mat::zeros(n,1);
        let restart=RESTART.min(n);
        let Ok((_,iterations))=faer_gmres::restarted_gmres(a,b.as_ref(),x.as_mut(),restart,CYCLES,TOLERANCE,0.,Some(self),Par::Seq) else {
            let size=|v:&Mat<f64>| {
                let mut out=Mat::zeros(n,1);
                self.apply(out.as_mut(),v.as_ref(),Par::Seq,MemStack::new(&mut []));
                out.norm_l2()
            };
            return Err(Stalled {iterations:restart*CYCLES,residual:size(&(&b-a*&x))/size(&b)}.into());
        };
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

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::{device::{ExtrudedMosfet,Mosfet,Wire},material::Physics};
    use std::cell::Cell;

    thread_local! {
        /// Every solve by GMRES stalls.
        pub(super) static STALL:Cell<bool>=const {Cell::new(false)};
        static POINTS:Cell<usize>=const {Cell::new(KRYLOV_VOLUME_POINTS)};
        static LIMIT:Cell<f64>=const {Cell::new(super::DIRECT_LIMIT)};
    }
    pub(in crate::solve) fn direct_limit() -> f64 {LIMIT.get()}
    pub(in crate::solve) fn volume_points() -> usize {POINTS.get()}

    fn wire(solver:LinearSolver) -> Simulation {
        let wire=Wire {spacing:4e-7,..Default::default()}.build().unwrap();
        Simulation::new(wire,Material::silicon(300.,&Default::default()).unwrap(),
            Controls {device:"cpu".into(),linear_solver:solver,tolerance:1e-9,..Default::default()}).unwrap()
    }

    #[test]
    fn sparse_lu_takes_over_from_a_stalled_iterative_solver_and_says_so() {
        POINTS.set(1);
        let (bias,step)=([0.,0.01,0.4],[0.,0.02,0.4]);
        let pulse=dynamics::TransientControls {duration:1e-14,tolerance:2e-5};
        let mut lu=wire(LinearSolver::Lu);
        lu.solve(&bias).unwrap();
        let (current,capacitance)=(lu.terminals()[1].current,lu.capacitance().unwrap());
        let trace=lu.transient(&[step.to_vec()],&pulse).unwrap();
        let close=|a:f64,b:f64,scale:f64| assert!((a-b).abs()<1e-6*scale.abs(),"{a:e} for {b:e}");
        for stage in ["none","bias","capacitance","transient"] {
            let mut sim=wire(LinearSolver::Auto);
            assert!(sim.coupled.groups.is_some());
            sim.solve(&[0.;3]).unwrap();
            STALL.set(stage=="bias");
            sim.solve(&bias).unwrap();
            close(sim.terminals()[1].current,current,current);
            STALL.set(STALL.get() || stage=="capacitance");
            for (row,expected) in sim.capacitance().unwrap().iter().zip(&capacitance) {
                for (a,b) in row.iter().zip(expected) {close(*a,*b,capacitance[2][2]);}
            }
            STALL.set(STALL.get() || stage=="transient");
            let (own,profile)=sim.profiled_transient(&[step.to_vec()],&pulse).unwrap();
            assert_eq!(own.len(),trace.len());
            close(own.last().unwrap().transferred[2],trace.last().unwrap().transferred[2],trace.last().unwrap().transferred[1]);
            STALL.set(false);
            assert_eq!(profile.solver_reason.is_some(),stage=="transient");
            assert_eq!(sim.solver_reason.is_some_and(|r|r.contains("GMRES stalled")),stage!="none","{stage}");
            assert_eq!(sim.coupled.groups.is_none(),stage!="none");
        }
        // The user's own choice is not replaced, nor is a factorization
        // above the limit begun. The run stops with a hint.
        LIMIT.set(1.);
        for solver in [LinearSolver::Gmres,LinearSolver::Auto] {
            let mut sim=wire(solver);
            sim.solve(&[0.;3]).unwrap();
            STALL.set(true);
            for error in [sim.solve(&bias).unwrap_err(),sim.capacitance().unwrap_err()] {
                let text=format!("{error:#}");
                assert!(text.contains("controls.linear_solver \"lu\"") && text.contains("GMRES stalled"),"{text}");
                assert_eq!(text.contains("GB"),solver==LinearSolver::Auto,"{text}");
            }
            STALL.set(false);
            assert!(sim.linear_profile().stalled_solves<=STALLS && sim.bias==[0.;3] && sim.solver_reason.is_none());
        }
    }

    #[test]
    fn a_section_keeps_sparse_lu_at_any_size() {
        // A mesh of regions above the size at which a volume goes to GMRES took 10 to 25 times as long as one below it.
        POINTS.set(1);
        let material=Material::silicon(300.,&Default::default()).unwrap();
        for surfaces in [None,Some(Default::default())] {
            let device=Mosfet::default().build(material.gap).unwrap();
            let sim=Simulation::build(device,material.clone(),Controls::default(),false,surfaces).unwrap();
            assert!(sim.coupled.groups.is_none() && sim.controls.device=="cpu");
        }
    }

    #[test]
    fn a_micrometre_channel_beside_trenches_ends_with_sparse_lu() {
        // The long cells of the channel next to the oxide trenches defeat
        // the preconditioner. The run used to continue in ever smaller steps.
        let volume=ExtrudedMosfet {mosfet:Mosfet {gate_length:1e-4,width:0.25e-4,growth:1.5,..Default::default()},
            planes:3,trench_width:50e-7,trench_depth:None};
        let physics=Physics {statistics:"boltzmann".into(),incomplete_ionization:false,mobility_model:MobilityModel::Constant,
            velocity_saturation:false,recombination:false,..Default::default()};
        let material=Material::silicon(300.,&physics).unwrap();
        let run=|solver| {
            POINTS.set(1);
            let device=volume.build(material.gap).unwrap();
            let mut sim=Simulation::new(device,material.clone(),Controls {device:"cpu".into(),linear_solver:solver,..Default::default()}).unwrap();
            POINTS.set(KRYLOV_VOLUME_POINTS);
            sim.solve(&[0.;4]).unwrap();
            let effort=sim.solve(&[0.,0.01,0.,0.]).unwrap();
            println!("{:?} on {} points: {effort:?}, {:?}, {:?}",solver,sim.device.nodes(),sim.solver_reason,sim.linear_profile());
            sim
        };
        let (lu,sim)=(run(LinearSolver::Lu),run(LinearSolver::Auto));
        assert!(lu.solver_reason.is_none() && sim.solver_reason.as_ref().unwrap().contains("GMRES stalled"));
        assert_eq!(sim.linear_profile().stalled_solves,1);
        assert!((sim.terminals()[1].current/lu.terminals()[1].current-1.).abs()<1e-6);
    }
}
