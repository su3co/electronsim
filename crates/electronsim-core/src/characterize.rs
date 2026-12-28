//! Independent Liberty measurements on a cell's transistor netlist. Parse
//! each cell once, solve DC once per initial state, then reuse that bias for
//! every slew, load and constraint trial. Only scalars leave the engine.
use crate::analysis::TranResult;
use crate::circuit::{Circuit,Kind,Waveform};
use crate::engine::{Engine,Load};
use crate::parse::{ParseOptions,parse_with};
use anyhow::{Result,Context,bail,ensure};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value,json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Bench { netlist:String, states:Vec<State> }
#[derive(Deserialize)]
struct State {
    initial:BTreeMap<String,f64>, points:Vec<Point>,
    #[serde(default)] resistors:BTreeMap<String,f64>,
}

#[derive(Deserialize)]
struct Point {
    #[serde(default)] waves:BTreeMap<String,Vec<[f64;3]>>, // time, volts, multiple of search offset
    #[serde(default)] loads:BTreeMap<String,f64>,
    #[serde(default)] stop:f64,
    #[serde(default)] step:f64,
    measures:Vec<Measure>,
    search:Option<Search>,
    pulse:Option<Pulse>,
}

#[derive(Deserialize)]
struct Search {
    low:f64, high:f64, resolution:f64,
    // First two measures are reference and observed crossings. An absent
    // crossing fails the trial. A quiet output instead uses its min or max.
    quiet:Option<[f64;2]>, // sign, threshold: sign*(value-threshold) >= 0
}

/// Width is the interval between the two reference input thresholds.
#[derive(Deserialize)]
struct Pulse {
    source:String, center:f64, ramp:f64, return_ramp:f64, voltage:f64, high:bool,
    leading_fraction:f64, trailing_fraction:f64,
}

impl Pulse {
    fn minimum_width(&self) -> f64 {
        self.ramp*(1.-self.leading_fraction)+self.return_ramp*self.trailing_fraction
    }
}

#[derive(Deserialize)]
struct Measure {
    signal:String, kind:String,
    #[serde(default)] from:f64,
    level:Option<f64>,
    fraction:Option<f64>,
    to:Option<f64>,
}

impl Measure {
    fn value(&self, index:usize, r:&TranResult) -> Result<Option<f64>> {
        let k = r.time.partition_point(|t| *t < self.from);
        ensure!(k<r.time.len(),"measurement starts after the transient");
        // The value at rest, at `from` or at the end, is the mean over the
        // time step there. The trapezoidal rule does not damp a circuit that
        // is faster than its steps: the current of a capacitance alternates
        // about its true value from one sample to the next, and the mean of
        // the two ends of a step is exactly the charge it moved over its time.
        if let Some(j)=match self.kind.as_str() {"first"=>Some(k),"last"=>Some(r.time.len()-1),_=>None} {
            return Ok(Some(0.5*(r.x[j.saturating_sub(1)][index]+r.x[j][index])));
        }
        let mut prev = r.x[k][index];
        if k>0 && r.time[k]>self.from {
            let f = (self.from-r.time[k-1])/(r.time[k]-r.time[k-1]);
            prev = r.x[k-1][index] + f*(prev-r.x[k-1][index]);
        }
        let end=self.to.unwrap_or(*r.time.last().unwrap());
        ensure!(end>=self.from && end<=*r.time.last().unwrap(),"measurement ends outside the transient");
        let mut t0=self.from;
        let mut sum=0.;
        let mut extreme=prev;
        let rising=self.kind=="rise";
        // A clamped three-state output signals turn-off by the loss of
        // drive current. Resolve its threshold between the two DC levels.
        let level=if let Some(f)=self.fraction {
            let last=r.x.last().unwrap()[index];
            ensure!((0.0..=1.).contains(&f) && (last>prev)==rising && last!=prev,"invalid relative crossing");
            prev.min(last)+f*(last-prev).abs()
        } else {self.level.unwrap_or(0.)};
        for j in k..r.time.len() {
            let (mut t,mut v)=(r.time[j],r.x[j][index]);
            if t>end {
                v=prev+(v-prev)*(end-t0)/(t-t0);
                t=end;
            }
            match self.kind.as_str() {
                "rise" | "fall" => {
                    if (rising && prev<level && v>=level) || (!rising && prev>level && v<=level) {
                        return Ok(Some(t0+(t-t0)*(level-prev)/(v-prev)));
                    }
                },
                "integral"=>sum+=(v+prev)*0.5*(t-t0),
                "min"=>extreme=extreme.min(v),
                "max"=>extreme=extreme.max(v),
                other=>bail!("unknown measurement {other:?}"),
            }
            prev=v; t0=t;
            if t==end {break;}
        }
        Ok(match self.kind.as_str() { "integral"=>Some(sum),"min"|"max"=>Some(extreme),_=>None })
    }
}

fn voltage_source<'a>(c:&'a mut Circuit, name:&str) -> Result<&'a mut crate::circuit::Source> {
    let i=c.find_device(name).with_context(|| format!("missing voltage source {name}"))?;
    if let Kind::Vsource{src,..}=&mut c.devices[i].kind {Ok(src)} else {bail!("{name} is not a voltage source")}
}

fn measure(circuit:&Circuit, bias:&[f64], indices:&[usize], p:&Point, offset:f64) -> Result<Vec<Option<f64>>> {
    if p.stop==0. {
        ensure!(p.waves.is_empty() && p.search.is_none() && p.measures.iter().all(|m| m.kind=="dc"),"invalid DC measurement");
        return Ok(indices.iter().map(|&i| Some(bias[i])).collect());
    }
    ensure!(p.step>0. && p.stop>0., "invalid transient duration or step");
    let mut c=circuit.clone();
    for (name,events) in &p.waves {
        let src=voltage_source(&mut c,name)?;
        let points:Vec<_>=events.iter().map(|&[t,v,k]| (t+k*offset,v)).collect();
        ensure!(points.first()==Some(&(0.,src.dc)) && points.windows(2).all(|w| w[0].0<w[1].0),"waveform {name} must start at the DC bias and increase in time");
        src.wave=Some(Waveform::Pwl{points});
    }
    if let Some(pulse)=&p.pulse {
        let src=voltage_source(&mut c,&pulse.source)?;
        let v=|f:f64| pulse.voltage * if pulse.high {f} else {1.-f};
        let mut points=match src.wave.take() {
            Some(Waveform::Pwl{points})=>points,None=>vec![(0.,src.dc)],_=>bail!("unexpected pulse source waveform")
        };
        let (t,r)=(pulse.center,pulse.ramp);
        let start=t-r*pulse.leading_fraction;
        ensure!(r>0. && pulse.return_ramp>0. && offset>=pulse.minimum_width() &&
                points.last().unwrap().0<start && points.last().unwrap().1==v(0.),"invalid full-swing pulse");
        points.push((start,v(0.)));
        points.push((t+r*(1.-pulse.leading_fraction),v(1.)));
        if offset>pulse.minimum_width() {
            points.push((t+offset-pulse.return_ramp*pulse.trailing_fraction,v(1.)));
        }
        points.push((t+offset+pulse.return_ramp*(1.-pulse.trailing_fraction),v(0.)));
        src.wave=Some(Waveform::Pwl{points});
    }
    for (name,&load) in &p.loads {
        let i=c.find_device(name).with_context(||format!("missing load {name}"))?;
        ensure!(load>=0.,"negative load");
        match &mut c.devices[i].kind {Kind::Capacitor{c,..}=>*c=load,_=>bail!("{name} is not a capacitor")}
    }
    let mut engine=Engine::new(c)?;
    let r=engine.tran_from_bias(p.step,p.stop,bias)?;
    if p.measures.iter().all(|m| m.kind=="final_dc") {
        for (name,waves) in &p.waves {engine.set_source(name,waves.last().unwrap()[1])?;}
        let mut x=r.x.last().unwrap().clone();
        engine.newton(&mut x,Load::dc(engine.ckt.options.gmin),engine.ckt.options.itl1)?;
        return Ok(indices.iter().map(|&i| Some(x[i])).collect());
    }
    p.measures.iter().zip(indices).map(|(m,&i)| m.value(i,&r)).collect()
}

fn point(c:&Circuit,bias:&[f64],names:&[String],p:&Point,runs:&mut usize) -> Result<Value> {
    let indices=p.measures.iter().map(|m| names.iter().position(|n| n.eq_ignore_ascii_case(&m.signal))
        .with_context(||format!("unknown signal {:?}",m.signal))).collect::<Result<Vec<_>>>()?;
    let mut trial=|offset| {
        if p.stop>0. {*runs+=1;}
        measure(c,bias,&indices,p,offset)
    };
    let Some(s)=&p.search else {
        let v=trial(0.)?;
        return Ok(json!({"values":v,"runs":runs}));
    };
    ensure!(s.low<s.high && s.resolution>0., "invalid constraint bracket");
    // Even with no plateau the two specified threshold crossings have a
    // finite separation. Test that shortest full-swing pulse directly.
    let (mut lo,mut hi)=(p.pulse.as_ref().map_or(s.low,|p|s.low.max(p.minimum_width())),s.high);
    ensure!(lo<hi,"constraint bracket is shorter than the full-swing ramp");
    let reference=trial(hi)?;
    let delay=|v:&[Option<f64>]| Some(v.get(1).copied().flatten()? - v.first().copied().flatten()?);
    let limit=if s.quiet.is_some() {0.} else {
        let t=delay(&reference).context("missing unconstrained clock or output crossing")?;
        t+0.1*t.abs()
    };
    let passes=|v:&[Option<f64>]| if let Some([sign,threshold])=s.quiet {
        v.first().copied().flatten().is_some_and(|x| sign*(x-threshold)>=0.)
    } else {delay(v).is_some_and(|d| d<=limit)};
    ensure!(passes(&reference),"safe end of constraint bracket failed");
    if passes(&trial(lo)?) {
        ensure!(p.pulse.as_ref().is_some_and(|p|lo==p.minimum_width()),"unsafe end of constraint bracket passed");
        return Ok(json!({"values":[lo],"runs":runs}));
    }
    while hi-lo>s.resolution {
        let mid=(hi+lo)*0.5;
        if mid==hi || mid==lo {break;}
        if passes(&trial(mid)?) {hi=mid;} else {lo=mid;}
    }
    Ok(json!({"values":[hi],"runs":runs}))
}

fn state(base:&Circuit,s:&State) -> Result<Vec<Value>> {
    let mut c=base.clone();
    for (name,&v) in &s.initial {let src=voltage_source(&mut c,name)?;src.dc=v;src.wave=None;}
    for (name,&resistance) in &s.resistors {
        ensure!(resistance.is_finite() && resistance>0.,"invalid fixture resistance");
        let i=c.find_device(name).with_context(|| format!("missing fixture {name}"))?;
        match &mut c.devices[i].kind {
            Kind::Resistor{r,..}=>*r=resistance,
            _=>bail!("{name} is not a resistor"),
        }
    }
    let mut engine=Engine::new(c.clone())?;
    let bias=engine.op_for(true)?.x;
    let names=engine.names.clone();
    drop(engine);
    Ok(s.points.par_iter().map(|p| {
        let mut runs=0;
        point(&c,&bias,&names,p,&mut runs).unwrap_or_else(|e|json!({"error":format!("{e:#}"),"runs":runs}))
    }).collect())
}

pub fn run(jobs:&str, options:&ParseOptions, threads:usize) -> Result<String> {
    ensure!(threads>0 && threads<=32,"threads must be between 1 and 32");
    let benches:Vec<Bench>=serde_json::from_str(jobs)?;
    let pool=rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let results:Vec<_>=pool.install(|| benches.par_iter().map(|b| {
        let c=parse_with(&b.netlist,options);
        b.states.par_iter().map(|s| {
            let out=c.as_ref().map_err(|e|anyhow::anyhow!("{e:#}")).and_then(|c|state(c,s));
            out.unwrap_or_else(|e|vec![json!({"error":format!("{e:#}")});s.points.len()])
        }).collect::<Vec<_>>()
    }).collect());
    Ok(serde_json::to_string(&results)?)
}
