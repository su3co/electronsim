//! Driven harmonic balance on a one- or two-dimensional Fourier grid.
//! A point on a two-tone grid carries independent phases, even when the
//! physical frequencies happen to have a common period.
use crate::circuit::{Kind,Source,Waveform};
use crate::engine::{Engine,Load};
use crate::kept::on_own_threads;
use crate::run::Table;
use crate::sparse::Solver;
use anyhow::{Context,Result,bail,ensure};
use faer::{Mat,MatRef,MatMut,Par,dyn_stack::{MemStack,StackReq},linalg::solvers::Solve,matrix_free::LinOp};
use num_complex::Complex64 as Z;
use rayon::prelude::*;
use rustfft::{Fft,FftPlanner};
use serde::{Serialize,Deserialize};
use std::{f64::consts::TAU,sync::Arc};

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct HbOptions {
    pub frequencies:Vec<f64>,
    pub harmonics:Vec<usize>,
    /// Additional solved orders per tone beyond the reported band.
    #[serde(default)]
    pub guard:usize,
    /// A transient of this length gives the start of a one-tone analysis:
    /// its last period, in place of the operating point.
    #[serde(default)]
    pub tstab:f64,
}

struct Grid {
    fixed:Vec<Vec<(usize,Z)>>, size:[usize;2], n:usize, omega:Vec<f64>, indices:Vec<Vec<isize>>,
    forward:[Arc<dyn Fft<f64>>;2], inverse:[Arc<dyn Fft<f64>>;2],
}

impl Grid {
    fn new(s:&HbOptions,n:usize) -> Result<Self> {
        ensure!((1..=2).contains(&s.frequencies.len()) && s.frequencies.len()==s.harmonics.len(),
                "HB needs one or two frequencies and a harmonic count for each");
        ensure!(s.frequencies.iter().all(|f| f.is_finite() && *f>0.) && s.harmonics.iter().all(|&h| h>0),
                "HB frequencies and harmonic counts must be positive");
        ensure!(s.frequencies.len()==1 || s.frequencies[0]!=s.frequencies[1],"the two HB tones must be distinct");
        let mut size=[1,1];
        for (j,&h) in s.harmonics.iter().enumerate() {
            size[j]=h.checked_add(s.guard).and_then(|k|k.checked_mul(2)).and_then(|x|x.checked_add(1)).context("HB grid is too large")?;
        }
        let bins=size[0].checked_mul(size[1]).context("HB grid is too large")?;
        ensure!(n>0 && bins.checked_mul(n).and_then(|v|v.checked_mul(size_of::<Z>())).is_some_and(|v| v<=isize::MAX as usize),
                "invalid HB system dimensions");
        let mut indices=Vec::with_capacity(bins); let mut omega=Vec::with_capacity(bins);
        for k in 0..bins {
            let ids=[k/size[1], k%size[1]];
            let mode:Vec<_>=ids.iter().enumerate().take(s.frequencies.len()).map(|(j,&i)|
                if i<=size[j]/2 {i as isize} else {i as isize-size[j] as isize}).collect();
            omega.push(TAU*mode.iter().zip(&s.frequencies).map(|(&a,f)|a as f64*f).sum::<f64>());
            indices.push(mode);
        }
        let mut planner=FftPlanner::new();
        Ok(Self {fixed:vec![],n,size,indices,omega,forward:size.map(|d|planner.plan_fft_forward(d)),
                 inverse:size.map(|d|planner.plan_fft_inverse(d))})
    }

    // Coefficients are exp(+j k.phase) amplitudes. The forward transform
    // includes 1/N, so a real sinusoid of unit peak has |X1| = 1/2.
    fn transform(&self,v:&mut [Z],inverse:bool) {
        let plans=if inverse {&self.inverse} else {&self.forward};
        let [a,b]=self.size;
        for (dim,fft) in plans.iter().enumerate() {
            let (lines,len,stride)=if dim==0 {(b,a,b)} else {(a,b,1)};
            if len==1 { continue; }
            let mut line=vec![Z::default();len];
            let mut scratch=vec![Z::default();fft.get_inplace_scratch_len()];
            for t in 0..lines {
                let off=if dim==0 {t} else {t*b};
                for signal in 0..self.n {
                    for (i,x) in line.iter_mut().enumerate() { *x=v[(off+i*stride)*self.n+signal]; }
                    fft.process_with_scratch(&mut line,&mut scratch);
                    for (i,&x) in line.iter().enumerate() { v[(off+i*stride)*self.n+signal]=x; }
                }
            }
        }
        if !inverse { for x in v { *x /= (a*b) as f64; } }
    }
    // Store one real number per mode for GMRES. Real circuit waveforms
    // satisfy X[-k] = conj(X[k]), so Re(X[k])+Im(X[k]) is invertible.
    fn unpack(&self,packed:&[f64],i:usize) -> Z {
        let [a,b]=self.size;
        let k=i/self.n;
        let opposite=((a-k/b)%a)*b+(b-k%b)%b;
        let (u,v)=(packed[i],packed[opposite*self.n+i%self.n]);
        Z::new((u+v)/2.,(u-v)/2.)
    }
    fn network_product(&self,entries:&[(u32,u32)],x:&[Z],y:&mut [Z]) {
        for (k,block) in self.fixed.iter().enumerate() {
            for &(slot,a) in block {
                let (r,c)=entries[slot];
                y[k*self.n+r as usize]+=a*x[k*self.n+c as usize];
            }
        }
    }
    fn dynamic(&self,mut f:Vec<Z>,mut q:Vec<Z>) -> Vec<Z> {
        self.transform(&mut f,false); self.transform(&mut q,false);
        for (k,(f,q)) in f.iter_mut().zip(q).enumerate() { *f += Z::new(0.,self.omega[k/self.n])*q; }
        f
    }
}

struct Drive<'a> { source:&'a Source, injection:Vec<(usize,f64)>, axis:usize, period:f64, delay:f64 }

fn forcing(e:&Engine,g:&Grid,s:&HbOptions) -> Result<Vec<Vec<f64>>> {
    let mut drives=vec![];
    for d in &e.ckt.devices {
        let (src,injection)=match &d.kind {
            Kind::Vsource {src,..} => (src,vec![(e.unknown(&format!("i({})",d.name)).context("missing voltage-source branch")?,1.)]),
            Kind::Isource {src,p,n} => (src,[(*p,-1.),(*n,1.)].into_iter().filter(|x| x.0>0).map(|(i,w)|(i-1,w)).collect()),
            Kind::Behav {prog,..} if prog.uses_time() && s.frequencies.len()==2 =>
                bail!("{} uses scalar time on a two-tone torus; drive its controls with independent periodic sources",d.name),
            _ => continue,
        };
        let (axis,period,delay)=if let Some(w)=&src.wave {
            let (rate,p,td)=match w {
                Waveform::Sin {freq,td,theta,..} if *theta==0. && *freq>0. => (*freq,1./freq,*td),
                Waveform::Pulse {per,td,..} if *per>0. => (1./per,*per,*td),
                _ => bail!("HB needs a periodic waveform on {}",d.name),
            };
            // A source belongs to the tone it is a harmonic of. A tone it
            // matches to rounding comes before one it is only within 1e-9
            // of, so two tones that close keep their own sources.
            let mut tones:Vec<_>=s.frequencies.iter().enumerate().filter_map(|(i,&f)| {
                let order=(rate/f).round();
                let miss=(rate/(order*f)-1.).abs();
                (order>=1. && miss<1e-9).then_some((miss>4.*f64::EPSILON,order as u64,i))
            }).collect();
            tones.sort();
            let &(inexact,order,axis)=tones.first().with_context(||format!("{} is not periodic in a specified HB tone",d.name))?;
            ensure!(!inexact || tones.len()==1,"the frequency of {} is within 1e-9 of a harmonic of both HB tones and equal to neither; write it as one of the two tones",d.name);
            ensure!(order<=(g.size[axis]/2) as u64,"{} drive is outside the solved HB harmonics; increase the order or guard",d.name);
            (axis,p,td)
        } else {(0,1.,0.)};
        drives.push(Drive {source:src,injection,axis,period,delay});
    }
    Ok((0..g.omega.len()).map(|k| {
        let coords=[k/g.size[1],k%g.size[1]];
        let mut rhs=vec![0.;g.n];
        for d in &drives {
            let t=coords[d.axis] as f64/(g.size[d.axis] as f64*s.frequencies[d.axis]);
            // The ordinary load already stamped this source at phase one.
            let base=coords[0] as f64/(g.size[0] as f64*s.frequencies[0]);
            let value=d.source.at(d.delay+(t-d.delay).rem_euclid(d.period))-d.source.at(base);
            for &(row,w) in &d.injection { rhs[row]+=w*value; }
        }
        rhs
    }).collect())
}

struct Evaluation { residual:Vec<Z>, slopes:Vec<Vec<Z>> }

fn evaluate(e:&mut Engine,g:&Grid,s:&HbOptions,x:&[Z],rhs:&[Vec<f64>]) -> Result<Evaluation> {
    let mut samples=x.to_vec();
    g.transform(&mut samples,true);
    let mut f=Vec::with_capacity(x.len()); let mut q=Vec::with_capacity(x.len());
    let mut ac=e.complex_solver_for_batch(); let mut slopes=Vec::with_capacity(rhs.len());
    for (k,sample) in samples.chunks_exact(g.n).enumerate() {
        let bias:Vec<_>=sample.iter().map(|z| z.re).collect();
        let ld=Load {time:(k/g.size[1]) as f64/(g.size[0] as f64*s.frequencies[0]),tran_op:true,..Load::dc(e.ckt.options.gmin)};
        e.load_at_bias(&bias,&ld).with_context(||format!("HB grid point {k}"))?;
        if s.frequencies.len()==1 { e.check_formula_period(1./s.frequencies[0])?; }
        let mut static_r:Vec<_>=e.rhs.iter().zip(&rhs[k]).map(|(a,b)|-a-b).collect();
        for (&(r,c),&a) in e.solver.pattern.entries.iter().zip(&e.solver.values) { static_r[r as usize]+=a*bias[c as usize]; }
        f.extend(static_r.into_iter().map(Z::from));
        q.extend(e.terminal_charge().into_iter().map(Z::from));
        e.load_in_time(&bias,1.,&mut ac);
        slopes.push(ac.values[..ac.pattern.len()].to_vec());
    }
    let mut residual=g.dynamic(f,q);
    g.network_product(&ac.pattern.entries,x,&mut residual);
    Ok(Evaluation {residual,slopes})
}

struct Newton<'a> { grid:&'a Grid, slopes:&'a [Vec<Z>], factors:Vec<Solver<Z>>, scale:&'a [f64] }

impl Newton<'_> {
    fn precondition(&self,v:&mut [Z]) {
        for (solver,b) in self.factors.iter().zip(v.chunks_exact_mut(self.grid.n)) {
            solver.solve(b);
            for (z,s) in b.iter_mut().zip(self.scale) { *z/=s; }
        }
    }
    fn product(&self,mut v:Vec<Z>) -> Vec<Z> {
        let g=self.grid;
        for (z,s) in v.iter_mut().zip(self.scale.iter().cycle()) { *z*=s; }
        let spectrum=(!g.fixed.is_empty()).then(||v.clone());
        g.transform(&mut v,true);
        let mut f=vec![Z::default();v.len()]; let mut q=f.clone();
        let entries=&self.factors[0].pattern.entries;
        for (k,slopes) in self.slopes.iter().enumerate() {
            let base=k*g.n;
            for (&(r,c),a) in entries.iter().zip(slopes) {
                f[base+r as usize]+=a.re*v[base+c as usize];
                q[base+r as usize]+=a.im*v[base+c as usize];
            }
        }
        let mut y=g.dynamic(f,q);
        if let Some(x)=spectrum { g.network_product(entries,&x,&mut y); }
        self.precondition(&mut y);
        y
    }
}
impl std::fmt::Debug for Newton<'_> {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>)->std::fmt::Result {f.write_str("HB Newton matrix")}
}
impl LinOp<f64> for Newton<'_> {
    fn nrows(&self)->usize {self.grid.omega.len()*self.grid.n}
    fn ncols(&self)->usize {self.nrows()}
    fn apply_scratch(&self,_:usize,_:Par)->StackReq {StackReq::empty()}
    fn apply(&self,mut out:MatMut<f64>,rhs:MatRef<f64>,_:Par,_:&mut MemStack) {
        for j in 0..rhs.ncols() {
            let packed:Vec<_>=(0..rhs.nrows()).map(|i|rhs[(i,j)]).collect();
            let v=(0..packed.len()).map(|i|self.grid.unpack(&packed,i)).collect();
            for (i,z) in self.product(v).iter().enumerate() {out[(i,j)]=z.re+z.im;}
        }
    }
    fn conj_apply(&self,out:MatMut<f64>,rhs:MatRef<f64>,par:Par,mem:&mut MemStack) {self.apply(out,rhs,par,mem);}
}
fn norm(v:&[Z]) -> f64 { v.iter().map(|z|z.norm()).fold(0.,f64::max) }

/// The largest system of Newton equations solved directly when GMRES stalls.
const DIRECT:usize=12000;

impl Engine {
    /// Solve the static-current plus differentiated-charge balance in every retained Fourier bin.
    pub fn hb(&mut self,s:&HbOptions) -> Result<Table> {
        self.check_periodic_devices("HB")?;
        let mut grid=Grid::new(s,self.n)?;
        ensure!(s.tstab.is_finite() && s.tstab>=0.,"HB needs a nonnegative tstab");
        let n=self.n;
        let start=if s.tstab>0. {
            ensure!(s.frequencies.len()==1,"tstab starts a one-tone HB: a transient has no place on the grid of two independent phases");
            // The last period of the transient, ending on a multiple of the
            // period: the sample times of the grid.
            let (period,samples)=(1./s.frequencies[0],grid.size[0]);
            let stop=(s.tstab/period*(1.-1e-12)).ceil()*period;
            // (steps no longer than those of a default shooting analysis, however few the samples of the grid)
            let h=period/samples.max(256) as f64;
            let tr=self.tran(h,stop,(stop-period-h).max(0.),Some(h),false).context("HB, the transient of tstab")?;
            let mut x=Vec::with_capacity(samples*n);
            for k in 0..samples { x.extend(crate::periodic::interpolate(&tr,stop-period+k as f64*period/samples as f64).into_iter().map(Z::from)); }
            grid.transform(&mut x,false);
            x
        } else {
            let mut x=vec![Z::default();grid.omega.len()*n];
            for (v,dc) in x.iter_mut().zip(self.op_for(false)?.x) { *v=Z::from(dc); }
            x
        };
        self.with_harmonic_networks(&grid.omega.clone(),|e,blocks| {
            grid.fixed=blocks;
            e.solve_balance(s,&grid,start)
        })
    }

    fn solve_balance(&mut self,s:&HbOptions,grid:&Grid,mut x:Vec<Z>) -> Result<Table> {
        let rhs=forcing(self,grid,s)?;
        let n=self.n; let bins=grid.omega.len(); let m=bins*n;
        let (reltol,vntol,abstol)=(self.ckt.options.reltol,self.ckt.options.vntol,self.ckt.options.abstol);
        let is_voltage=self.is_voltage.clone();
        // The largest value a waveform with these coefficients can take, for each unknown.
        let swing=|v:&[Z]| (0..n).map(|j| (0..bins).map(|k| v[k*n+j].norm()).sum::<f64>()).collect::<Vec<_>>();
        let table=|e:&Engine,x:&[Z],iteration:usize,mismatch:f64| -> Result<Table> {
            ensure!(x.iter().all(|z| z.is_finite()),"the HB solution is not finite");
            let band:Vec<_>=grid.indices.iter().enumerate().filter(|(_,idx)| idx.iter().zip(&s.harmonics)
                .all(|(k,h)|k.unsigned_abs()<=*h)).map(|(k,_)|k).collect();
            let modes:Vec<_>=band.iter().map(|&k|&grid.indices[k]).collect();
            Ok(Table {kind:"hb".into(),sweep_name:"frequency".into(),sweep:band.iter().map(|&k|grid.omega[k]/TAU).collect(),
                names:e.names.clone(),data:(0..n).map(|j|band.iter().map(|&k|x[k*n+j].re).collect()).collect(),
                imag:Some((0..n).map(|j|band.iter().map(|&k|x[k*n+j].im).collect()).collect()),
                meta:serde_json::json!({"indices":modes,"frequencies":s.frequencies,"harmonics":s.harmonics,"guard":s.guard,
                    "iterations":iteration,"mismatch":mismatch})})
        };
        let scale:Vec<_>=self.is_voltage.iter().map(|v| if *v {1.} else {1e-3}).collect();
        let mut eval=evaluate(self,grid,s,&x,&rhs)?;
        for iteration in 0..80 {
            let mut mean=vec![Z::default();self.solver.pattern.len()];
            for row in &eval.slopes { for (a,b) in mean.iter_mut().zip(row) { *a+=b/bins as f64; } }
            let mut factors=Vec::with_capacity(bins);
            for (k,&w) in grid.omega.iter().enumerate() {
                let mut p=self.complex_solver_for_batch();
                for (a,b) in p.values.iter_mut().zip(&mean) { *a=Z::new(b.re,w*b.im); }
                if let Some(block)=grid.fixed.get(k) { for &(slot,z) in block {p.values[slot]+=z;} }
                p.factor().context("HB per-harmonic preconditioner")?;
                factors.push(p);
            }
            let jac=Newton {grid,slopes:&eval.slopes,factors,scale:&scale};
            let mut residual=eval.residual.clone();
            jac.precondition(&mut residual);
            let mismatch=norm(&residual);
            ensure!(residual.iter().all(|v| v.is_finite()),"nonfinite HB residual");
            if mismatch<1e-13 { return table(self,&x,iteration,mismatch); }
            let b=Mat::from_fn(m,1,|i,_|-residual[i].re-residual[i].im);
            let mut dx=Mat::zeros(m,1);
            if let Err(stalled)=faer_gmres::restarted_gmres(&jac,b.as_ref(),dx.as_mut(),m.min(40),10,1e-10,1e-15,None,Par::Seq) {
                // The preconditioner holds each conductance at its mean over
                // the cycle. Where a conductance changes by orders of
                // magnitude within the cycle (a switch, a device driven far
                // into compression) the iteration stalls, and the Newton
                // equations are solved directly.
                ensure!(m<=DIRECT,"HB GMRES: {stalled}; the {m} unknowns of this grid are more than the {DIRECT} a direct solve of the Newton equations takes");
                dx=on_own_threads(|| {
                    let mut a=Mat::<f64>::zeros(m,m);
                    for first in (0..m).step_by(64) {
                        let columns:Vec<_>=(first..m.min(first+64)).into_par_iter().map(|c| {
                            let mut unit=vec![0.;m];
                            unit[c]=1.;
                            jac.product((0..m).map(|i|grid.unpack(&unit,i)).collect())
                        }).collect();
                        for (j,column) in columns.iter().enumerate() {
                            for (i,z) in column.iter().enumerate() { a[(i,first+j)]=z.re+z.im; }
                        }
                    }
                    a.partial_piv_lu().solve(&b)
                });
                ensure!((0..m).all(|i| dx[(i,0)].is_finite()),"singular HB Newton equations (an undetermined periodic state)");
            }
            let packed:Vec<_>=(0..m).map(|i|dx[(i,0)]).collect();
            // The Newton update within a thousandth of the tolerance of each
            // unknown: where rounding keeps the residual from falling
            // further, the balance is solved.
            let update:Vec<Z>=(0..m).map(|i| scale[i%n]*grid.unpack(&packed,i)).collect();
            let settled=swing(&update).iter().zip(swing(&x)).zip(&is_voltage).all(|((d,a),v)| *d<=1e-3*(reltol*a+if *v {vntol} else {abstol}));
            // Use the same preconditioner for the trial and the current residual.
            let mut fraction=1.;
            let accepted=loop {
                let trial:Vec<_>=x.iter().enumerate().map(|(i,z)| z+fraction*scale[i%n]*grid.unpack(&packed,i)).collect();
                if let Ok(candidate)=evaluate(self,grid,s,&trial,&rhs) {
                    let mut test=candidate.residual.clone();
                    jac.precondition(&mut test);
                    if test.iter().all(|z|z.is_finite()) && norm(&test)<mismatch {break (trial,candidate);}
                }
                fraction*=0.5;
                if fraction<1./65536. {
                    ensure!(settled,"HB line search failed at iteration {iteration}, scaled residual {mismatch:.3e}");
                    return table(self,&x,iteration,mismatch);
                }
            };
            (x,eval)=accepted;
        }
        bail!("HB failed to converge after 80 Newton updates")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse;

    #[test]
    fn the_resistor_and_capacitor_balance_at_the_signed_drive_frequencies() {
        let mut e=Engine::new(parse("RC\nV1 in 0 sin(0 1 2)\nR1 in x 1\nC1 x 0 1\n").unwrap()).unwrap();
        let t=e.hb(&HbOptions {frequencies:vec![2.],harmonics:vec![3],guard:0,tstab:0.}).unwrap();
        let j=e.unknown("v(x)").unwrap();
        let x=Z::new(t.data[j][1],t.imag.as_ref().unwrap()[j][1]);
        assert!((x-Z::new(0.,-0.5)/Z::new(1.,2.*TAU)).norm()<1e-12);
        assert!((t.imag.as_ref().unwrap()[j][6]+x.im).abs()<1e-12);
    }

    #[test]
    fn the_two_tone_cubic_has_both_intermodulation_lines() {
        let mut e=Engine::new(parse("cubic\nV1 a 0 sin(0 .1 2)\nV2 x a sin(0 .2 3.7)\nB1 y 0 i=v(x)**3\nR1 y 0 1\n").unwrap()).unwrap();
        let t=e.hb(&HbOptions {frequencies:vec![2.,3.7],harmonics:vec![4,4],guard:0,tstab:0.}).unwrap();
        for (mode,a,b) in [([2,-1],0.1,0.2),([-1,2],0.2,0.1)] {
            let k=t.meta["indices"].as_array().unwrap().iter().position(|idx|*idx==serde_json::json!(mode)).unwrap();
            let y=e.unknown("v(y)").unwrap();
            assert!((2.*t.imag.as_ref().unwrap()[y][k].abs()-0.75*a*a*b).abs()<1e-12);
        }
    }
}
