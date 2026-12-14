//! Harmonic transfer matrices about a driven orbit. The derivative acts
//! on the product C(t) v(t), hence the row frequency multiplies C.

use crate::analysis::sweep_points;
use crate::circuit::{Kind, SweepKind};
use crate::engine::{Engine, Load, NoiseSource};
use crate::periodic::{PssOptions,PssResult};
use crate::run::Table;
use crate::sparse::{Pattern,Solver};
use anyhow::{Result, Context, ensure};
use num_complex::Complex64 as Z;
use serde::{Serialize,Deserialize};
use serde_json::json;
use std::f64::consts::TAU;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Probe {
    Ac(String),
    Transfer { out: usize, reference: usize },
    Noise { out: usize, reference: usize, input: String, #[serde(default)] method: NoiseMethod, #[serde(default)] sample:Option<Sample> },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Sample {
    Phase(f64),
    Rising(f64),
    Falling(f64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all="lowercase")]
pub enum NoiseMethod { #[default] Time, Dense, Gmres, Fourier }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversion {
    pub probe: Probe,
    pub sidebands: usize,
    pub output_band: isize,
    pub kind: SweepKind,
    pub points: usize,
    pub fstart: f64,
    pub fstop: f64,
}

pub(crate) fn samples(e: &mut Engine, orbit: &PssResult, j: usize, offset: f64) {
    // Behavioural source gradients belong to the time of this sample.
    e.load(&orbit.x[j],&Load { tran_op:true, time:offset+orbit.time[j], ..Load::dc(e.ckt.options.gmin) });
}

pub(crate) struct Source { pub(crate) name: String, pub(crate) injection: Vec<(usize,f64)> }

impl Engine {
    pub(crate) fn independent_sources(&self) -> Vec<Source> {
        self.ckt.devices.iter().filter_map(|d| {
            let injection = match &d.kind {
                Kind::Vsource {..} => vec![(self.unknown(&format!("i({})",d.name))?,1.0)],
                Kind::Isource {p,n,..} => [(*p,-1.0),(*n,1.0)].into_iter().filter(|(k,_)| *k>0).map(|(k,s)| (k-1,s)).collect(),
                _ => return None,
            };
            Some(Source { name:d.name.clone(), injection })
        }).collect()
    }

    pub fn conversion(&mut self, opts:&PssOptions, spec:&Conversion) -> Result<Table> {
        ensure!(!opts.oscillator,"PAC, PTF and folded PNoise require a driven orbit");
        let r = self.pss(opts)?;
        self.conversion_at(&r,spec)
    }

    pub(crate) fn conversion_at(&mut self, orbit:&PssResult, s:&Conversion) -> Result<Table> {
        if let Probe::Noise {out,reference,input,method,sample} = &s.probe && *method!=NoiseMethod::Fourier {
            return self.time_noise(orbit,s,*out,*reference,input,*sample,*method);
        }
        ensure!(!matches!(s.probe,Probe::Noise {sample:Some(_),..}),"sampling requires time-domain noise");
        let ns = orbit.time.len()-1;
        ensure!(s.sidebands <= (ns-1)/4,"use at least 4*sidebands+1 orbit steps to resolve the conversion matrix");
        let m = s.sidebands;
        let bands = 2*m+1;
        ensure!(s.output_band.unsigned_abs()<=m,"observed sideband is outside the retained range");
        let n = self.n;
        let f0 = 1.0/orbit.period;
        let freqs = sweep_points(s.kind,s.points,s.fstart,s.fstop)?;
        let sources = self.independent_sources();
        let source = |name:&str| sources.iter().find(|src| src.name.eq_ignore_ascii_case(name)).with_context(|| format!("no independent source named {name}"));
        let mut ac = self.complex_solver_for_batch();
        let mut spectra = vec![Vec::with_capacity(ns);ac.pattern.len()];
        let noise = matches!(s.probe,Probe::Noise {..});
        let mut densities = vec![];
        for j in 0..ns {
            samples(self,orbit,j,orbit.start_time);
            self.load_ac(&orbit.x[j],1.0,&mut ac);
            for (row,z) in spectra.iter_mut().zip(&ac.values) { row.push(*z); }
            if noise { densities.push(self.noise_sources(&orbit.x[j])); }
        }
        // Transform G and C separately (the two have different units).
        let fft = rustfft::FftPlanner::new().plan_fft_forward(ns);
        let spectral = |v:&mut Vec<Z>| {
            let scale = v.iter().map(|z| z.norm()).fold(0.0,f64::max);
            fft.process(v);
            for z in v { *z /= ns as f64; if z.norm() < 1e-14*scale { *z = Z::default(); } }
        };
        let mut pattern = Pattern::new(n*bands);
        let mut terms = vec![];
        for (&(r,c),values) in ac.pattern.entries.iter().zip(spectra) {
            let mut g:Vec<_> = values.iter().map(|z| Z::from(z.re)).collect();
            let mut cap:Vec<_> = values.iter().map(|z| Z::from(z.im)).collect();
            spectral(&mut g); spectral(&mut cap);
            for i in 0..bands {
                for j in 0..bands {
                    let k = (i+ns-j)%ns;
                    if g[k]!=Z::default() || cap[k]!=Z::default() {
                        let slot = pattern.slot(i*n+r as usize,j*n+c as usize);
                        terms.push((slot,i,g[k],cap[k]));
                    }
                }
            }
        }
        let mut solver = Solver::<Z>::new(pattern,vec![]);
        let names:Vec<_> = match &s.probe {
            Probe::Ac(_) => (0..bands).flat_map(|i| self.names.iter().map(move |sig| format!("{sig}@{}",i as isize-m as isize))).collect(),
            Probe::Transfer { .. } => sources.iter().map(|src| src.name.clone()).collect(),
            Probe::Noise { .. } => ["onoise","inoise","gain2"].map(String::from).into_iter()
                .chain(densities[0].iter().map(|src| format!("onoise({}:{})",src.device,src.kind))).collect(),
        };
        let mut rows = vec![Vec::with_capacity(freqs.len());names.len()];
        for &f in &freqs {
            for &(k,i,g,c) in &terms { solver.values[k] = g+Z::new(0.0,TAU*(f+(i as f64-m as f64)*f0))*c; }
            solver.factor()?;
            let mut z = vec![Z::default();n*bands];
            match &s.probe {
                Probe::Ac(input) => {
                    for &(k,b) in &source(input)?.injection { z[m*n+k] += b; }
                    solver.solve(&mut z);
                    for (row,v) in rows.iter_mut().zip(z) { row.push(v); }
                }
                Probe::Transfer {out,reference} | Probe::Noise {out,reference,..} => {
                    ensure!(*out<=n && *reference<=n,"invalid output node");
                    let ix = (m as isize+s.output_band) as usize*n;
                    if *out>0 { z[ix+out-1] += 1.0; }
                    if *reference>0 { z[ix+reference-1] -= 1.0; }
                    solver.solve_transposed(&mut z);
                    let gain = |src:&Source| -> Z { src.injection.iter().map(|&(k,b)| z[m*n+k]*b).sum() };
                    if let Probe::Noise {input,..} = &s.probe {
                        let gain2 = gain(source(input)?).norm_sqr();
                        let psd = self.folded_density(orbit,&densities,&z,m,f)?;
                        let total = psd.iter().sum::<f64>();
                        for (row,v) in rows.iter_mut().zip([total,total/gain2,gain2].into_iter().chain(psd)) { row.push(Z::from(v)); }
                    } else {
                        for (row,src) in rows.iter_mut().zip(&sources) { row.push(gain(src)); }
                    }
                }
            }
        }
        Ok(Table { kind:match &s.probe { Probe::Ac(_) => "pac", Probe::Transfer {..} => "ptf", Probe::Noise {..} => "pnoise" }.into(),
            sweep_name:"frequency".into(),sweep:freqs,names,data:rows.iter().map(|row| row.iter().map(|z| z.re).collect()).collect(),
            imag:(!noise).then(|| rows.iter().map(|row| row.iter().map(|z| z.im).collect()).collect()),
            meta:json!({"fundamental":f0,"sidebands":m,"output_band":s.output_band}) })
    }

    fn folded_density(&mut self, orbit:&PssResult, densities:&[Vec<NoiseSource>], adjoint:&[Z], m:usize, f:f64) -> Result<Vec<f64>> {
        let ns = densities.len();
        let bands = 2*m+1;
        let count = densities[0].len();
        let mut white = vec![vec![Z::default();bands];count];
        let mut flicker = white.clone();
        let has_model = densities[0].iter().any(|src| src.model.is_some());
        let frequencies: Vec<_> = (0..bands).map(|k| (f+(k as f64-m as f64)/orbit.period).abs()).collect();
        for (j,srcs) in densities.iter().enumerate() {
            let theta = TAU*j as f64/ns as f64;
            let phase:Vec<_> = (0..bands).map(|k| Z::from_polar(1.0,(k as f64-m as f64)*theta)).collect();
            if has_model { self.noise_sources(&orbit.x[j]); }
            let model: Vec<_> = if has_model { frequencies.iter().map(|f| self.model_noise(*f)).collect() } else { vec![] };
            for (i,src) in srcs.iter().enumerate() {
                let at = |h:usize,k:i32| if k<0 {Z::default()} else {adjoint[h*self.n+k as usize]};
                let a:Z = (0..bands).map(|k| (at(k,src.n)-at(k,src.p))*phase[k].conj()).sum::<Z>()/ns as f64;
                for k in 0..bands {
                    let w = if let Some((e,s)) = src.model {
                        model[k].iter().find(|(idx,_)| *idx==e).context("missing OSDI noise spectrum")?.1[s]
                    } else { src.white };
                    ensure!(w.is_finite() && w>=0.0,"{} {} has invalid spectral density at {} Hz",src.device,src.kind,frequencies[k]);
                    white[i][k] += a*phase[k]*w.sqrt();
                    flicker[i][k] += a*phase[k]*src.flicker.sqrt();
                }
            }
        }
        Ok(white.iter().zip(flicker).map(|(w,v)| (0..bands).map(|k| w[k].norm_sqr()+if v[k].norm_sqr()>0.0 {v[k].norm_sqr()/frequencies[k]} else {0.0}).sum()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::parse;

    #[test]
    fn periodic_response_of_a_constant_bias_has_no_conversion() {
        let mut e = Engine::new(parse("RC\nV1 in 0 ac 1\nR1 in x 1k\nR2 x 0 1k\nC1 x 0 1n\n").unwrap()).unwrap();
        let f=1e5;
        let opts=PssOptions {period:Some(1e-6),steps:32,..Default::default()};
        let mut s=Conversion {probe:Probe::Ac("v1".into()), kind:SweepKind::Lin, points:1, fstart:f, fstop:f,sidebands:3,output_band:0};
        let t=e.conversion(&opts,&s).unwrap();
        let k=e.unknown("v(x)").unwrap();
        let expected=e.ac(SweepKind::Lin,1,f,f).unwrap().x[0][k];
        let row=t.names.iter().position(|s| s=="v(x)@0").unwrap();
        assert!((Z::new(t.data[row][0],t.imag.as_ref().unwrap()[row][0])/expected-1.).norm()<1e-12);
        assert!(t.signal("v(x)@1").unwrap()[0].abs()<1e-15);
        s.probe=Probe::Noise {out:k+1,reference:0,input:"v1".into(),method:NoiseMethod::Fourier,sample:None};
        let periodic=e.conversion(&opts,&s).unwrap();
        let stationary=e.noise(k+1,0,"v1",SweepKind::Lin,1,f,f).unwrap();
        assert!((periodic.data[0][0]/stationary.output[0]-1.).abs()<1e-10);
    }
}
