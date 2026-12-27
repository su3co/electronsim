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
}

fn first_seed() -> u64 {1}

struct Pole { corner:f64, decay:f64, innovation:f64 }

struct Generator {
    rng:StdRng,
    poles:Vec<Pole>,
    // Each source keeps its own stationary unit-variance OU processes,
    // including through intervals where its coupling to the circuit is zero.
    states:Vec<Vec<f64>>,
    log_spacing:f64,
}

impl Generator {
    fn new(seed:u64, h:f64, low:f64, high:f64, count:usize) -> Self {
        let span=(high/low).ln();
        let modes=((high/low).log10()*6.).ceil().max(1.) as usize;
        let log_spacing=span/modes as f64;
        let poles=(0..modes).map(|k| {
            let corner=low*((k as f64+0.5)*log_spacing).exp();
            let a=TAU*corner*h;
            Pole {corner,decay:(-a).exp(),innovation:(-(-2.*a).exp_m1()).sqrt()}
        }).collect();
        Self {rng:StdRng::seed_from_u64(seed),poles,states:vec![vec![];count],log_spacing}
    }

    fn current(&mut self, i:usize, white:f64, flicker:f64, exponent:f64, h:f64) -> f64 {
        let mut sample=if white>0. {
            let z:f64=StandardNormal.sample(&mut self.rng);
            z*(white/(2.*h)).sqrt()
        } else {0.};
        let states=&mut self.states[i];
        if flicker>0. && states.is_empty() {
            states.extend(self.poles.iter().map(|_| -> f64 {StandardNormal.sample(&mut self.rng)}));
        }
        if !states.is_empty() {
            let mut sum=0.;
            for (x,p) in states.iter_mut().zip(&self.poles) {
                let z:f64=StandardNormal.sample(&mut self.rng);
                *x=p.decay* *x+p.innovation*z;
                // A density f^-a is a log-spaced mixture of Lorentzians,
                // with variance proportional to corner^(1-a) sin(pi*a/2).
                let weight=if exponent==1. {1.} else {(p.corner.powf(1.-exponent)*(TAU*exponent/4.).sin()).sqrt()};
                sum+=*x*weight;
            }
            sample+=sum*(flicker*self.log_spacing).sqrt();
        }
        sample
    }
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
        ensure!(!self.has_delays(),"transient noise does not support delayed transmission lines");
        let gmin=self.ckt.options.gmin;
        let mut x=if o.uic {self.start_uic()} else {
            let op=self.op_for(true)?;
            self.start_transient(&op.x,gmin); op.x
        };
        let mut sources=self.transient_sources(&x,low,high)?;
        let mut selected=Vec::new();
        if let Some(names)=&o.source {
            for entry in names.split(',').map(str::trim) {
                let (name,white,colored)=if let Some(name)=entry.strip_suffix("/white") {(name,true,false)}
                    else if let Some(name)=entry.strip_suffix("/flicker") {(name,false,true)} else {(entry,true,true)};
                let i=sources.iter().position(|s| format!("{}:{}",s.device,s.kind).eq_ignore_ascii_case(name))
                    .ok_or_else(|| anyhow::anyhow!("unknown transient noise source {name:?}"))?;
                ensure!(!selected.iter().any(|&(j,_,_)| j==i),"duplicate transient noise source {name:?}");
                selected.push((i,white,colored));
            }
        } else {selected.extend((0..sources.len()).map(|i| (i,true,true)));}
        let mut noise=Generator::new(o.seed,h,low,high,sources.len());
        let mut rhs=vec![0.;self.n];
        let mut tr=TranResult {time:vec![],x:vec![],accepted:0,rejected:0,iterations:0};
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
                let v=noise.current(i,if white {s.white} else {0.},if colored {s.flicker} else {0.},s.exponent,h);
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
