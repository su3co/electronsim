//! Adjoint of the driven two-history shooting equations. Only the boundary
//! has complex coefficients. The step solves use the real circuit factors.

use crate::analysis::sweep_points;
use crate::circuit::Kind;
use crate::conversion::{Conversion,NoiseMethod,Sample};
use crate::engine::{Engine,NoiseSource};
use crate::periodic::{PssResult,Sweep};
use crate::run::Table;
use anyhow::{Result,ensure};
use faer::{Mat,MatMut,MatRef,Par,dyn_stack::{MemStack,StackReq},linalg::solvers::Solve,matrix_free::LinOp};
use num_complex::Complex64 as Z;
use serde_json::json;
use std::f64::consts::TAU;

struct Adjoint<'a> {
    sweep:&'a Sweep,
    entries:&'a [(u32,u32)],
    steps:usize,
    nodes:usize,
}

/// z I minus the real, two-history adjoint period map. GMRES uses the
/// real and imaginary parts stacked in one vector.
struct Boundary<'a> { adj:&'a Adjoint<'a>, z:Z }

impl std::fmt::Debug for Boundary<'_> {
    fn fmt(&self,f:&mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("driven-noise boundary") }
}

impl LinOp<f64> for Boundary<'_> {
    fn nrows(&self) -> usize { 4*self.adj.nodes }
    fn ncols(&self) -> usize { self.nrows() }
    fn apply_scratch(&self,_:usize,_:Par) -> StackReq { StackReq::empty() }
    fn apply(&self,mut out:MatMut<f64>,rhs:MatRef<f64>,_:Par,_:&mut MemStack) {
        let m=2*self.adj.nodes;
        for j in 0..rhs.ncols() {
            let mut re:Vec<_>=(0..m).map(|i| rhs[(i,j)]).collect();
            let mut im:Vec<_>=(0..m).map(|i| rhs[(m+i,j)]).collect();
            self.adj.homogeneous(&mut re);
            self.adj.homogeneous(&mut im);
            for i in 0..m {
                let v=self.z*Z::new(rhs[(i,j)],rhs[(m+i,j)]);
                out[(i,j)]=v.re-re[i];
                out[(m+i,j)]=v.im-im[i];
            }
        }
    }
    fn conj_apply(&self,out:MatMut<f64>,rhs:MatRef<f64>,par:Par,mem:&mut MemStack) { self.apply(out,rhs,par,mem); }
}

impl Adjoint<'_> {
    fn homogeneous(&self,w:&mut [f64]) {
        let mut u=vec![0.;self.nodes];
        for i in (0..self.steps).rev() { self.sweep.reverse(i,self.entries,w,&mut u); }
    }

    fn monodromy(&self) -> Mat<f64> {
        let m=2*self.nodes;
        let mut a=Mat::zeros(m,m);
        for col in 0..m {
            let mut w=vec![0.;m];
            w[col]=1.;
            self.homogeneous(&mut w);
            for row in 0..m { a[(row,col)]=w[row]; }
        }
        a
    }

    fn backwards(&self, w:&mut [f64], forcing:&[f64], out:usize, reference:usize, correction:&[Vec<Z>], imag:bool, save:bool) -> Vec<Vec<f64>> {
        let mut response=if save {vec![vec![];self.steps]} else {vec![]};
        let mut u=vec![0.;self.nodes];
        for i in (0..self.steps).rev() {
            if out>0 { w[self.nodes+out-1]+=forcing[i]; }
            if reference>0 { w[self.nodes+reference-1]-=forcing[i]; }
            if !correction.is_empty() {
                for (v,d) in w[self.nodes..].iter_mut().zip(&correction[i]) { *v+=if imag {d.im} else {d.re}; }
            }
            self.sweep.reverse(i,self.entries,w,&mut u);
            if save { response[i].clone_from(&u); }
        }
        response
    }

    fn sensitivity(&self, matrix:Option<&Mat<f64>>, turn:f64, forcing:&[Z], out:usize, reference:usize, correction:&[Vec<Z>]) -> Result<Vec<Vec<Z>>> {
        let m=2*self.nodes;
        let mut end=[vec![0.;m],vec![0.;m]];
        let drive=[forcing.iter().map(|v| v.re).collect::<Vec<_>>(),forcing.iter().map(|v| v.im).collect()];
        for (k,(w,b)) in end.iter_mut().zip(&drive).enumerate() { self.backwards(w,b,out,reference,correction,k==1,false); }
        // Rotating the terminal adjoint forward through the seam gives the
        // initial adjoint. Include both BDF history states in this equation.
        let z=Z::from_polar(1.,TAU*turn);
        if let Some(matrix)=matrix {
            let a=Mat::from_fn(m,m,|r,c| if r==c { z-matrix[(r,c)] } else { Z::from(-matrix[(r,c)]) });
            let b=Mat::from_fn(m,1,|r,_| Z::new(end[0][r],end[1][r]));
            let x=a.partial_piv_lu().solve(&b);
            for i in 0..m {
                ensure!(x[(i,0)].is_finite(),"singular driven-noise boundary");
                end[0][i]=x[(i,0)].re; end[1][i]=x[(i,0)].im;
            }
        } else {
            let op=Boundary {adj:self,z};
            let b=Mat::from_fn(2*m,1,|i,_| end[i/m][i%m]);
            let mut x=Mat::zeros(2*m,1);
            faer_gmres::restarted_gmres(&op,b.as_ref(),x.as_mut(),32.min(2*m),10,1e-12,0.,None,Par::Seq)
                .map_err(|e| anyhow::anyhow!("driven-noise boundary GMRES: {e}"))?;
            for i in 0..2*m { end[i/m][i%m]=x[(i,0)]; }
        }
        let re=self.backwards(&mut end[0],&drive[0],out,reference,correction,false,true);
        let im=self.backwards(&mut end[1],&drive[1],out,reference,correction,true,true);
        Ok(re.into_iter().zip(im).map(|(r,i)| r.into_iter().zip(i).map(|(a,b)| Z::new(a,b)).collect()).collect())
    }
}

// A compiled source may have any spectrum. Most are a single modulated
// power law. Check the exponent at each bias and across the resolved band.
// For nonseparable spectra ask the model for each actual frequency.
struct Spectrum {
    source:NoiseSource,
    white:Vec<f64>,
    colored:Vec<f64>,
    exponent:Option<f64>,
    direct:bool,
}

fn density(values:&[(usize,Vec<f64>)], id:(usize,usize)) -> f64 {
    values.iter().find(|(e,_)| *e==id.0).unwrap().1[id.1]
}

// The derivative of a linearly interpolated crossing time is the sampled
// voltage perturbation divided by the secant slope, with opposite sign.
fn observation(orbit:&PssResult, out:usize, reference:usize, sample:Sample) -> Result<(usize,f64,Option<f64>)> {
    let steps=orbit.time.len()-1;
    let h=orbit.period/steps as f64;
    match sample {
        Sample::Phase(phase) => {
            ensure!((0.0..1.0).contains(&phase),"sample phase must be in [0,1)");
            let j=phase*steps as f64;
            Ok((j.floor() as usize,j.fract(),None))
        }
        Sample::Rising(t) | Sample::Falling(t) => {
            let voltage=|x:&[f64]| {
                let at=|k:usize| if k==0 {0.} else {x[k-1]};
                at(out)-at(reference)
            };
            for (j,pair) in orbit.x.windows(2).enumerate() {
                let (a,b)=(voltage(&pair[0]),voltage(&pair[1]));
                if matches!(sample,Sample::Rising(_)) && a<t && b>=t ||
                    matches!(sample,Sample::Falling(_)) && a>t && b<=t {
                    return Ok((j,(t-a)/(b-a),Some((b-a)/h)));
                }
            }
            anyhow::bail!("no requested threshold crossing on the driven orbit")
        }
    }
}

impl Engine {
    fn orbit_spectra(&mut self, wave:&[Vec<f64>], low:f64, high:f64) -> Result<Vec<Spectrum>> {
        let steps=wave.len()-1;
        let mut spectra:Vec<_>=self.noise_sources(&wave[1]).into_iter().map(|source| Spectrum {
            source,white:Vec::with_capacity(steps),colored:Vec::with_capacity(steps),exponent:None,direct:false,
        }).collect();
        let has_model=spectra.iter().any(|s| s.source.model.is_some());
        for x in &wave[1..] {
            self.accept_switches(x);
            let local=self.noise_sources(x);
            let probes=if has_model {[low,(low*high).sqrt(),high].map(|f| self.model_noise(f))} else {Default::default()};
            for (p,s) in spectra.iter_mut().zip(local) {
                let (white,colored)=if let Some(id)=s.model {
                    let [a,b,c]=probes.each_ref().map(|v| density(v,id));
                    ensure!([a,b,c].iter().all(|v| v.is_finite() && *v>=0.),"invalid {} {} noise density",s.device,s.kind);
                    if a==c && a==b {
                        if a>0. && p.exponent.get_or_insert(0.).abs()>1e-10 {p.direct=true;}
                        (a,0.)
                    } else if a>0. && b>0. && c>0. {
                        let exponent=(c.ln()-a.ln())/(high/low).ln();
                        if ((a.ln()+c.ln())*0.5-b.ln()).abs()>1e-9 ||
                            (*p.exponent.get_or_insert(exponent)-exponent).abs()>1e-10 {p.direct=true;}
                        (0.,a/low.powf(exponent))
                    } else {p.direct=true; (0.,0.)}
                } else {
                    p.exponent=Some(-s.exponent);
                    (s.white,s.flicker)
                };
                p.white.push(white.sqrt()); p.colored.push(colored.sqrt());
            }
        }
        Ok(spectra)
    }

    pub(crate) fn time_noise(&mut self, orbit:&PssResult, s:&Conversion, out:usize, reference:usize, input:&str, sample:Option<Sample>, method:NoiseMethod, flicker_band:Option<[f64;2]>) -> Result<Table> {
        let ns=orbit.time.len()-1;
        let n=self.n;
        ensure!(out<=n && reference<=n,"invalid periodic-noise output");
        let f0=1./orbit.period;
        let fs=ns as f64*f0;
        let bank=if let Some([low,high])=flicker_band {
            ensure!(sample.is_some() && low>0. && low<high && high<=0.5*fs*(1.+1e-12),
                "sampled flicker corners must be positive, ordered and within mesh Nyquist");
            Some(crate::transient_noise::FlickerBank::new(1./fs,low,high))
        } else { None };
        let freqs=sweep_points(s.kind,s.points,s.fstart,s.fstop)?;
        let obs=sample.map(|v| observation(orbit,out,reference,v)).transpose()?;
        if obs.is_some() {
            ensure!(s.output_band==0 && s.fstart>=0. && s.fstop<=0.5*f0*(1.+1e-12),"sampled spectra use the baseband from zero to half the clock frequency");
        }
        let src=self.independent_sources().into_iter().find(|s| s.name.eq_ignore_ascii_case(input));
        ensure!(src.is_some() || (input.is_empty() && obs.is_some()),"unknown periodic-noise input source");
        let injection=src.as_ref().map_or(&[][..],|s| s.injection.as_slice());
        let stationary=obs.is_none() && orbit.x.iter().all(|x| *x==orbit.x[0]) &&
            !self.ckt.devices.iter().any(|d| matches!(&d.kind,Kind::Behav {prog,..} if prog.uses_time()));
        let start=[orbit.x[ns-1].as_slice(),orbit.x[0].as_slice()].concat();
        let sweep=self.shoot(&start,orbit.period,orbit.start_time,ns,false)?;
        let entries=self.solver.pattern.entries.clone();
        let adj=Adjoint {sweep:&sweep,entries:&entries,steps:ns,nodes:n};
        let iterative=method==NoiseMethod::Gmres || method==NoiseMethod::Time && n>200;
        let matrix=(!stationary && !iterative).then(|| adj.monodromy());
        let lowest=freqs.iter().map(|f| ((f/f0).round()*f0-f).abs()).filter(|f| *f>0.).fold(f0,f64::min);
        // Compare the finite generator on the same uniform Gear trajectory
        // as its transfer matrix, including the bias at each switch edge.
        let spectra=if let Some([low,high])=flicker_band {
            self.orbit_spectra(&sweep.wave,low,high)?
        } else {self.orbit_spectra(&orbit.x,lowest,fs)?};
        let names:Vec<_>=["onoise","inoise","gain2"].map(String::from).into_iter()
            .chain(spectra.iter().map(|s| format!("onoise({}:{})",s.source.device,s.source.kind))).collect();
        let mut data=vec![vec![];names.len()];
        let fft=rustfft::FftPlanner::new().plan_fft_inverse(ns);
        let mut ac=self.complex_solver_for_batch();
        for &f in &freqs {
            let fo=f+s.output_band as f64*f0;
            let (gain2,psd)=if stationary {
                // A constant linearization has an analytic time derivative
                // at the single observed frequency, including above mesh Nyquist.
                self.load_in_time(&orbit.x[0],TAU*fo,&mut ac);
                ac.factor()?;
                let mut u=vec![Z::default();n];
                if out>0 {u[out-1]+=1.;} if reference>0 {u[reference-1]-=1.;}
                ac.solve_transposed(&mut u);
                let gain:Z=injection.iter().map(|&(k,b)| u[k]*b).sum();
                let local=self.noise_sources(&orbit.x[0]);
                let model=self.model_noise(fo.abs());
                let mut psd=vec![];
                for s in local {
                    let d=if let Some(id)=s.model {density(&model,id)} else {s.white+if s.flicker>0. {s.flicker/fo.abs().powf(s.exponent)} else {0.}};
                    let at=|k:i32| if k<0 {Z::default()} else {u[k as usize]};
                    psd.push((at(s.p)-at(s.n)).norm_sqr()*d);
                }
                (if s.output_band==0 {gain.norm_sqr()} else {0.},psd)
            } else {
                ensure!(fo.abs()<fs/2. && f.abs()<fs/2.,"refine the orbit to resolve the input and output frequencies");
                let angle=|hz:f64,i:usize| TAU*(hz/f0)*((i+1) as f64/ns as f64);
                let forcing=if let Some((j,a,_))=obs {
                    let mut b=vec![Z::default();ns];
                    // Mesh entry 0 is stored as the endpoint of the period.
                    let previous=if j==0 { Z::from_polar(1.,-TAU*f/f0) } else {Z::from(1.)};
                    b[(j+ns-1)%ns]=previous*((1.-a)*ns as f64);
                    b[j]=Z::from(a*ns as f64);
                    b
                } else {(0..ns).map(|i| Z::from_polar(1.,-angle(fo,i))).collect()};
                let first=adj.sensitivity(matrix.as_ref(),f/f0,&forcing,out,reference,&[])?;
                // Deferred correction from BDF2 to BDF3. The difference
                // of their charge derivatives is the third backward
                // difference divided by 3h. Its transpose samples ahead.
                let twist=Z::from_polar(1.,-TAU*f/f0);
                let u=if obs.is_some() {first} else {
                let mut defect=vec![vec![Z::default();n];ns];
                for i in 0..ns {
                    let v:Vec<_>=(0..n).map(|k| {
                        let at=|j:usize| first[j%ns][k]*if j>=ns {twist} else {Z::from(1.)};
                        -(at(i)-3.*at(i+1)+3.*at(i+2)-at(i+3))*(fs/3.)
                    }).collect();
                    for (&(r,c),cap) in entries.iter().zip(sweep.charge_at(i)) {
                        defect[i][c as usize]+=cap*v[r as usize];
                    }
                }
                adj.sensitivity(matrix.as_ref(),f/f0,&forcing,out,reference,&defect)?
                };
                let gain:Z=u.iter().enumerate().map(|(i,row)| injection.iter().map(|&(k,b)| row[k]*b).sum::<Z>()*
                    Z::from_polar(1.,angle(f,i))).sum::<Z>()/ns as f64;
                let base=f-(f/f0).round()*f0;
                let phase:Vec<_>=(0..ns).map(|i| Z::from_polar(1.,angle(base,i))).collect();
                let bins:Vec<_>=(0..ns).map(|k| {
                    let band=if k as f64+base/f0>=ns as f64/2. {k as isize-ns as isize} else {k as isize};
                    (base+band as f64*f0).abs()
                }).collect();
                let mut psd=vec![];
                let mut laws=std::collections::HashMap::new();
                for s in &spectra {
                    let a:Vec<_>=u.iter().zip(&phase).map(|(row,p)| {
                        let at=|k:i32| if k<0 {Z::default()} else {row[k as usize]};
                        (at(s.source.p)-at(s.source.n))*p
                    }).collect();
                    let mut power=a.iter().zip(&s.white).map(|(z,d)| (z*d).norm_sqr()).sum::<f64>()/ns as f64;
                    if s.direct {
                        ensure!(bank.is_none(),"finite flicker corners require a separable source spectrum");
                        power=0.;
                        for (k,&hz) in bins.iter().enumerate() {
                            let mut coef=Z::default();
                            for (i,&z) in a.iter().enumerate() {
                                self.noise_sources(&orbit.x[i+1]);
                                let d=density(&self.model_noise(hz),s.source.model.unwrap());
                                ensure!(d.is_finite() && d>=0.,"invalid model spectrum at {hz} Hz");
                                coef+=z*Z::from_polar(d.sqrt(),TAU*(k*i) as f64/ns as f64);
                            }
                            power+=(coef/ns as f64).norm_sqr();
                        }
                    } else if s.colored.iter().any(|v| *v>0.) {
                        let mut coeff:Vec<_>=a.iter().zip(&s.colored).map(|(v,d)| v*d).collect();
                        fft.process(&mut coeff);
                        let exponent=s.exponent.unwrap();
                        if let Some(bank)=&bank {
                            ensure!(exponent<0. && exponent> -2.,"OU bank requires a decaying power law with exponent below two");
                            let law=laws.entry(exponent.to_bits()).or_insert_with(||
                                bins.iter().map(|&hz| bank.density(hz,-exponent)).collect::<Vec<_>>());
                            for (z,d) in coeff.iter().zip(law) { power+=(z/ns as f64).norm_sqr() * *d; }
                        } else {
                            for (z,hz) in coeff.iter().zip(&bins) {
                                if z.norm_sqr()>0. { power+=(z/ns as f64).norm_sqr()*hz.powf(exponent); }
                            }
                        }
                    }
                    psd.push(power);
                }
                (gain.norm_sqr(),psd)
            };
            let total=psd.iter().sum::<f64>();
            for (row,v) in data.iter_mut().zip([total,total/gain2,gain2].into_iter().chain(psd)) {row.push(v);}
        }
        let mut meta=json!({"method":"time","boundary":if stationary {"stationary"} else if iterative {"gmres"} else {"dense"},"unknowns":n,"steps":ns,"fundamental":f0,"output_band":s.output_band});
        if let Some((j,a,slope))=obs {
            let integral=|row:&[f64]| row.windows(2).zip(freqs.windows(2)).map(|(p,f)| (p[0]+p[1])*0.5*(f[1]-f[0])).sum::<f64>();
            meta["sample_phase"]=json!((j as f64+a)/ns as f64);
            meta["voltage_variance"]=json!(integral(&data[0]));
            if let Some(slope)=slope {
                ensure!(freqs.len()>1,"rms edge jitter requires a frequency interval");
                meta["slope"]=json!(slope);
                meta["rms_jitter"]=json!(integral(&data[0]).sqrt()/slope.abs());
                let shares:serde_json::Map<_,_>=spectra.iter().zip(&data[3..]).map(|(s,row)|
                    (format!("{}:{}",s.source.device,s.source.kind),json!(integral(row)/slope.powi(2)))).collect();
                meta["jitter_variances"]=json!(shares);
            }
        }
        Ok(Table {kind:"pnoise".into(),sweep_name:"frequency".into(),sweep:freqs,names,data,imag:None,
            meta})
    }
}
