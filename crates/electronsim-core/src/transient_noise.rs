//! Fixed-step stochastic transient with a held current for each white-noise
//! draw and exactly sampled Ornstein-Uhlenbeck processes for flicker noise.

use crate::analysis::TranResult;
use crate::engine::{Engine,Load,NoiseSource};
use anyhow::{Result,Context,ensure};
use rand::{SeedableRng,rngs::StdRng};
use rand_distr::{Distribution,StandardNormal};
use serde::{Serialize,Deserialize};
use std::f64::consts::TAU;

#[derive(Clone,Debug,Serialize,Deserialize)]
pub struct TransientNoise {
    pub tstep:f64,
    pub tstop:f64,
    #[serde(default)] pub tstart:f64,
    #[serde(default)] pub uic:bool,
    #[serde(default="first_seed")] pub seed:u64,
    pub fmin:Option<f64>,
    pub fmax:Option<f64>,
    /// Comma-separated device:kind labels. A /white or /flicker suffix can
    /// select one component of a generator that carries both.
    pub source:Option<String>,
    /// Keep drawing the selected innovations through zero-density intervals.
    #[serde(default)] pub common_draws:bool,
    /// Negate every innovation of a seed for antithetic sampling.
    #[serde(default)] pub antithetic:bool,
}

fn first_seed() -> u64 {1}

struct Pole { corner:f64, decay:f64, innovation:f64 }

pub(crate) struct FlickerBank {
    poles:Vec<Pole>,
    log_spacing:f64,
    step:f64,
}

impl FlickerBank {
    pub(crate) fn new(h:f64,low:f64,high:f64) -> Self {
        let span=(high/low).ln();
        let modes=((high/low).log10()*6.).ceil().max(1.) as usize;
        let log_spacing=span/modes as f64;
        let poles=(0..modes).map(|k| {
            let corner=low*((k as f64+0.5)*log_spacing).exp();
            let a=TAU*corner*h;
            Pole {corner,decay:(-a).exp(),innovation:(-(-2.*a).exp_m1()).sqrt()}
        }).collect();
        Self {poles,log_spacing,step:h}
    }

    fn weight(corner:f64, exponent:f64) -> f64 {
        if exponent==1. {1.} else {corner.powf(1.-exponent)*(TAU*exponent/4.).sin()}
    }

    /// One-sided PSD of the unit-coefficient OU bank on its actual time grid.
    pub(crate) fn density(&self, hz:f64, exponent:f64) -> f64 {
        let angle=(0.5*TAU*hz*self.step).sin().powi(2);
        self.poles.iter().map(|p| {
            let one_minus_decay=-(-TAU*p.corner*self.step).exp_m1();
            Self::weight(p.corner,exponent)*p.innovation.powi(2)/(one_minus_decay.powi(2)+4.*p.decay*angle)
        }).sum::<f64>()*2.*self.step*self.log_spacing
    }
}

struct Generator {
    rng:StdRng,
    bank:FlickerBank,
    // Each source keeps stationary OU states through intervals of zero coupling.
    states:Vec<Vec<f64>>,
}

impl Generator {
    fn new(seed:u64, h:f64, low:f64, high:f64, count:usize) -> Self {
        Self {rng:StdRng::seed_from_u64(seed),bank:FlickerBank::new(h,low,high),states:vec![vec![];count]}
    }

    fn current(&mut self, i:usize, white:f64, flicker:f64, exponent:f64, h:f64, always:(bool,bool)) -> f64 {
        let mut sample=if white>0. || always.0 {
            let z:f64=StandardNormal.sample(&mut self.rng);
            z*(white/(2.*h)).sqrt()
        } else {0.};
        let states=&mut self.states[i];
        if (flicker>0. || always.1) && states.is_empty() {
            states.extend(self.bank.poles.iter().map(|_| -> f64 {StandardNormal.sample(&mut self.rng)}));
        }
        if !states.is_empty() {
            let mut sum=0.;
            for (x,p) in states.iter_mut().zip(&self.bank.poles) {
                let z:f64=StandardNormal.sample(&mut self.rng);
                *x=p.decay* *x+p.innovation*z;
                // A density f^-a is a log-spaced mixture of Lorentzians,
                // with variance proportional to corner^(1-a) sin(pi*a/2).
                let weight=FlickerBank::weight(p.corner,exponent).sqrt();
                sum+=*x*weight;
            }
            sample+=sum*(flicker*self.bank.log_spacing).sqrt();
        }
        sample
    }
}

fn select_sources(sources:&[NoiseSource],names:Option<&str>) -> Result<Vec<(usize,bool,bool)>> {
    let mut selected=Vec::new();
    if let Some(names)=names {
        for entry in names.split(',').map(str::trim) {
            let (name,white,colored)=if let Some(name)=entry.strip_suffix("/white") {(name,true,false)}
                else if let Some(name)=entry.strip_suffix("/flicker") {(name,false,true)} else {(entry,true,true)};
            let i=sources.iter().position(|s| format!("{}:{}",s.device,s.kind).eq_ignore_ascii_case(name))
                .ok_or_else(|| anyhow::anyhow!("unknown transient noise source {name:?}"))?;
            ensure!(!selected.iter().any(|&(j,_,_)| j==i),"duplicate transient noise source {name:?}");
            selected.push((i,white,colored));
        }
    } else {selected.extend((0..sources.len()).map(|i| (i,true,true)));}
    Ok(selected)
}

impl Engine {
    fn transient_sources(&self,x:&[f64],low:f64,high:f64) -> Result<Vec<NoiseSource>> {
        let mut sources=self.noise_sources(x);
        if sources.iter().any(|s| s.model.is_some()) {
            let mid=(low*high).sqrt();
            let probes=[low,mid,high].map(|f| self.model_noise(f));
            for s in &mut sources {
                if let Some((e,k))=s.model {
                    let [a,b,c]=probes.each_ref().map(|v| v.iter().find(|(idx,_)| *idx==e).unwrap().1[k]);
                    let flicker=((a-c)/(1./low-1./high)).max(0.);
                    let white=(c-flicker/high).max(0.);
                    if (white+flicker/mid-b).abs()<=1e-5*b.abs()+1e-14*a.abs() {
                        s.white=white; s.flicker=flicker;
                    } else {
                        // Compiled flicker models can have a non-unit exponent.
                        // Check the middle probe before using the same OU bank
                        // as the built-in transistor's power-law generator.
                        let exponent=(a.ln()-c.ln())/(high/low).ln();
                        let predicted=a*(mid/low).powf(-exponent);
                        ensure!(a>0. && c>0. && exponent>0. && exponent<2. &&
                            (predicted-b).abs()<=1e-5*b.abs(),
                            "{} {} has no supported transient noise power law across {}..{} Hz",s.device,s.kind,low,high);
                        s.white=0.; s.flicker=a*low.powf(exponent); s.exponent=exponent;
                    }
                }
            }
        }
        Ok(sources)
    }

    pub fn transient_noise(&mut self,o:&TransientNoise) -> Result<TranResult> {
        let h=o.tstep;
        let count=(o.tstop/h).round();
        ensure!(h.is_finite() && h>0. && count.is_finite() && count>=1. && count<usize::MAX as f64 &&
            (count*h-o.tstop).abs()<=1e-12*o.tstop && (0.0..=o.tstop).contains(&o.tstart),
            "transient noise requires a positive fixed step, an integer number of steps and 0 <= tstart <= tstop");
        let low=o.fmin.unwrap_or((1./o.tstop).min(0.05/h));
        let high=o.fmax.unwrap_or(0.5/h);
        ensure!(low>0. && low<high && high<=0.5/h && (high/low).is_finite(),"flicker corners require 0 < fmin < fmax <= step Nyquist");
        ensure!(!self.has_lines(),"transient noise does not support delayed transmission lines");
        let gmin=self.ckt.options.gmin;
        let mut x=if o.uic {self.start_uic(1e-8*h)} else {
            let op=self.op_for(true)?;
            self.start_transient(&op.x,gmin); op.x
        };
        let mut sources=self.transient_sources(&x,low,high)?;
        let selected=select_sources(&sources,o.source.as_deref())?;
        let mut noise=Generator::new(o.seed,h,low,high,sources.len());
        let mut rhs=vec![0.;self.n];
        let mut tr=TranResult {time:vec![],x:vec![],kept:None,accepted:0,rejected:0,iterations:0};
        if o.tstart==0. {tr.time.push(0.);tr.x.push(x.clone());}
        for j in 1..=count as usize {
            let time=j as f64*h;
            let mut ld=Load::gear(h,h,time,gmin);
            if j==1 {ld.a0=1./h; ld.a2=0.;}
            if !self.linear {
                // A changing internal PSP noise conductance and its density
                // must be evaluated at the same switch bias. Predict the end
                // of the step with the already noisy accepted charge history.
                tr.iterations+=self.newton(&mut x,ld,self.ckt.options.itl4.max(30))
                    .with_context(|| format!("noise predictor at {time} s"))?;
                sources=self.transient_sources(&x,low,high)?;
                self.save_noise_probe_bias(&x);
                ld.noise_corrector=true;
            }
            rhs.fill(0.);
            for &(i,white,colored) in &selected {
                let s=&sources[i];
                ensure!(s.white.is_finite() && s.white>=0. && s.flicker.is_finite() && s.flicker>=0.,
                    "{} {} has invalid transient noise density",s.device,s.kind);
                ensure!(s.flicker==0. || s.exponent>0. && s.exponent<2.,"transient flicker requires a frequency exponent between zero and two");
                let v=noise.current(i,if white {s.white} else {0.},if colored {s.flicker} else {0.},s.exponent,h,(o.common_draws && white,o.common_draws && colored));
                let v=if o.antithetic {-v} else {v};
                if s.p>=0 {rhs[s.p as usize]-=v;}
                if s.n>=0 {rhs[s.n as usize]+=v;}
            }
            tr.iterations+=self.newton_with_current(&mut x,ld,self.ckt.options.itl4.max(30),&rhs)
                .with_context(|| format!("transient noise step {j} at {time} s"))?;
            self.accept(&x);
            tr.accepted+=1;
            if time>=o.tstart {tr.time.push(time);tr.x.push(x.clone());}
        }
        Ok(tr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_noise_of_the_ou_bank_integrates_to_its_stationary_variance() {
        let step=1e-6;
        let bank=FlickerBank::new(step,1e3,3e5);
        for exponent in [0.7,1.,1.3] {
            let df=0.5/step/4096.;
            let sampled=(0..4096).map(|i| bank.density((i as f64+0.5)*df,exponent)).sum::<f64>()*df;
            let stationary=bank.poles.iter().map(|p| FlickerBank::weight(p.corner,exponent)).sum::<f64>()*bank.log_spacing;
            assert!((sampled/stationary-1.).abs()<1e-11);
        }
    }
}

impl Engine {
    /// Finite-record variance of the linearized stochastic transient. The
    /// independent white and OU innovations have unit covariance, so the
    /// squared response to each innovation sums to the output variance.
    pub(crate) fn transient_noise_moment(&mut self,h:f64,stop:f64,low:f64,high:f64,out:usize,reference:usize,seeds:&[u64],sources:Option<&str>,common_draws:bool) -> Result<crate::run::Table> {
        use crate::sparse::StepFactor;
        struct Frame { factor:StepFactor, charge:Vec<f64>, density:Vec<[f64;3]> }
        let count=(stop/h).round();
        ensure!(h>0. && h.is_finite() && count>=1. && count<usize::MAX as f64 && (count*h-stop).abs()<=1e-12*stop,
            "transient moment needs a positive step and an integer number of steps");
        ensure!(low>0. && low<high && high<=0.5/h*(1.+1e-12),"invalid OU noise band");
        self.check_periodic_devices("transient noise moment")?;
        let gmin=self.ckt.options.gmin;
        let mut x=self.op_for(true)?.x;
        self.start_transient(&x,gmin);
        let labels=self.transient_sources(&x,low,high)?;
        let selected=select_sources(&labels,sources)?;
        let mut ac=self.complex_solver_for_batch();
        let mut frames=Vec::new();
        for j in 1..=count as usize {
            let mut ld=Load::gear(h,h,j as f64*h,gmin);
            if j==1 {ld.a0=1./h;ld.a2=0.;}
            self.newton(&mut x,ld,self.ckt.options.itl4.max(30)).with_context(|| format!("quiet noise step {j}"))?;
            let sources=self.transient_sources(&x,low,high)?;
            self.save_noise_probe_bias(&x);
            ld.noise_corrector=true;
            self.load(&x,&ld);
            self.solver.factor()?;
            let factor=self.solver.save_factor();
            let before=self.switch_memory();
            self.accept(&x);
            let changes:Vec<_>=before.iter().zip(self.switch_memory()).map(|(a,b)| *a!=b).collect();
            self.check_switching_instants("transient noise moment",&changes,None)?;
            self.load_in_time(&x,1.,&mut ac);
            frames.push(Frame { factor,charge:ac.values.iter().map(|z| z.im).collect(),
                density:sources.iter().map(|s| [s.white,s.flicker,s.exponent]).collect() });
        }
        let bank=FlickerBank::new(h,low,high);
        let mut white=vec![0.;labels.len()];
        let mut colored=white.clone();
        let mut ou=vec![vec![];labels.len()];
        let mut cost=vec![0.;self.n];
        let mut earlier=cost.clone();
        if out>0 {cost[out-1]+=1.;}
        if reference>0 {cost[reference-1]-=1.;}
        let mut projection=if seeds.is_empty() {vec![]} else {vec![vec![0.;selected.len()];frames.len()]};
        for i in (0..frames.len()).rev() {
            let frame=&frames[i];
            frame.factor.transpose(&mut cost);
            for (index,&(k,use_white,use_flicker)) in selected.iter().enumerate() {
                let s=&labels[k];
                let at=|n:i32| if n<0 {0.} else {cost[n as usize]};
                let z=at(s.n)-at(s.p);
                let [sw,sf,a]=frame.density[k];
                if !projection.is_empty() {projection[i][index]=z;}
                if use_white {white[k]+=z*z*sw/(2.*h);}
                if !use_flicker {continue;}
                if sf>0. && ou[k].is_empty() {ou[k].resize(bank.poles.len(),0.);}
                for (memory,p) in ou[k].iter_mut().zip(&bank.poles) {
                    if sf>0. {
                        ensure!(a>0. && a<2.,"unsupported OU slope for {}:{}",s.device,s.kind);
                        *memory+=z*(sf*bank.log_spacing*FlickerBank::weight(p.corner,a)).sqrt();
                    }
                    colored[k]+=(*memory*p.innovation).powi(2);
                    *memory*=p.decay;
                }
            }
            // Voltage and charge history at t=0 are deterministic. All
            // earlier stochastic steps use the two-history Gear formula.
            if i>0 {
                let mut older=vec![0.;self.n];
                for (slot,&(r,c)) in self.solver.pattern.entries.iter().enumerate() {
                    earlier[c as usize]+=2.*frames[i-1].charge[slot]*cost[r as usize]/h;
                    if i>1 {older[c as usize]-=0.5*frames[i-2].charge[slot]*cost[r as usize]/h;}
                }
                cost=earlier; earlier=older;
            }
        }
        // Use the same draws as a noisy Newton transient to isolate the
        // nonlinear correction without its much larger linear sampling scatter.
        let samples:Vec<f64>=seeds.iter().map(|&seed| {
            let mut rng=Generator::new(seed,h,low,high,labels.len());
            let mut sample=0.;
            for (frame,response) in frames.iter().zip(&projection) {
                for (&(k,white,flicker),&z) in selected.iter().zip(response) {
                    let [sw,sf,alpha]=frame.density[k];
                    sample+=z*rng.current(k,if white {sw} else {0.},if flicker {sf} else {0.},alpha,h,(common_draws && white,common_draws && flicker));
                }
            }
            sample
        }).collect();
        let mut names=vec![];
        let mut data=vec![];
        for &(i,_,_) in &selected {
            let s=&labels[i];
            colored[i]+=ou[i].iter().map(|v| v*v).sum::<f64>();
            names.push(format!("white({}:{})",s.device,s.kind)); data.push(vec![white[i]]);
            names.push(format!("flicker({}:{})",s.device,s.kind)); data.push(vec![colored[i]]);
        }
        Ok(crate::run::Table {kind:"tran_noise_moment".into(),sweep_name:"time".into(),sweep:vec![stop],
            names,data,imag:None,meta:serde_json::json!({"samples":samples,"variance":white.iter().sum::<f64>()+colored.iter().sum::<f64>()})})
    }
}
