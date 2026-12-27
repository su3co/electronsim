//! Internal shooting times. Keep the public samples evenly spaced for FFTs.
use crate::circuit::Kind;
use crate::engine::{Engine, Load};

#[derive(Clone, Debug)]
pub(crate) struct EventGrid {
    pub time: Vec<f64>,
    pub output: Vec<usize>,
}

impl EventGrid {
    // BDF2 on the actual previous two intervals, including at the seam.
    pub fn load(&self, j:usize, base:f64, gmin:f64) -> Load {
        let ns=self.time.len()-1;
        let width=|i:usize| self.time[i+1]-self.time[i];
        let h=width((j+ns-1)%ns);
        let last=width((j+ns-2)%ns);
        Load::gear(h,last,base+self.time[j],gmin)
    }
}

impl Engine {
    pub(crate) fn event_grid(&self, wave:&[Vec<f64>], base:f64, period:f64) -> Option<EventGrid> {
        let ns=wave.len()-1;
        let h=period/ns as f64;
        let uniform:Vec<_>=(0..=ns).map(|j|period*(j as f64/ns as f64)).collect();
        let mut points=uniform.clone();
        points.extend(self.breakpoints(base+period).into_iter().filter(|t|*t>base).map(|t|t-base));
        let sort=|v:&mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.dedup_by(|a,b| (*a-*b).abs()<h*1e-8);
        };
        sort(&mut points);
        let mut events=vec![];
        for d in &self.ckt.devices {
            let Kind::Switch {cp,cn,model,..}=&d.kind else {continue};
            // A source connected directly across the control gives its exact
            // waveform, even for a pulse narrower than one output sample.
            let source=self.ckt.devices.iter().find_map(|d| match &d.kind {
                Kind::Vsource {p,n,src} if p==cp && n==cn => Some((src,1.)),
                Kind::Vsource {p,n,src} if p==cn && n==cp => Some((src,-1.)),
                _=>None,
            });
            let control=|t:f64| {
                if let Some((src,sign))=source {return sign*src.at(base+t);}
                let row=t/h;
                let j=(row.floor() as usize).min(ns-1);
                let v=|k:usize| {
                    let node=|i:usize|i.checked_sub(1).map_or(0.,|i|wave[k][i]);
                    node(*cp)-node(*cn)
                };
                v(j)+(row-j as f64)*(v(j+1)-v(j))
            };
            let width=model.vh.abs().max(1e-3);
            for pair in points.windows(2) {
                let (lo,hi)=(pair[0],pair[1]);
                let (a,b)=(control(lo),control(hi));
                if a==b {continue;}
                // Resolve both hysteresis thresholds or the smooth transition
                // in log conductance, including crossings at an output sample.
                // (32 levels on each side: the small-signal gain through the
                // transition is an integral over the few of them where the
                // switch conducts as its load does)
                for k in (-32i32..=32).step_by(if model.vh>0. {64} else {1}) {
                    let level=model.vt+width*(k as f64/32.);
                    if level<a.min(b) || level>a.max(b) {continue;}
                    let mut left=lo;
                    let mut right=hi;
                    for _ in 0..36 {
                        let mid=0.5*(left+right);
                        if (control(mid)<level)==(a<b) {left=mid;} else {right=mid;}
                    }
                    let t=0.5*(left+right);
                    events.push(t);
                    if k.abs()==32 || k==0 {
                        // Graded shoulders also resolve discontinuous edges.
                        for scale in [1./512.,1./256.,1./128.,1./64.,1./32.,1./16.,0.125,0.25,0.5] {
                            for dt in [-scale*h,scale*h] {events.push((t+dt).rem_euclid(period));}
                        }
                    }
                }
            }
        }
        if !events.is_empty() {
            // Following a conductance jump, resolve charge relaxation between
            // the samples used for harmonic projection.
            points.extend(uniform.windows(2).map(|p|0.5*(p[0]+p[1])));
        }
        points.extend(events);
        sort(&mut points);
        if points.len()==ns+1 {return None;}
        // Two nearby crossings (or a crossing beside a reporting sample) can
        // leave a tiny interval before a normal one. Grade the return to the
        // regular grid across the seam too, keeping BDF2 zero-stable.
        loop {
            let mut last=period-points[points.len()-2];
            let mut extra=vec![];
            for pair in points.windows(2) {
                let width=pair[1]-pair[0];
                if width>2.25*last {extra.push(pair[0]+0.5*width);}
                last=width;
            }
            if extra.is_empty() {break;}
            points.extend(extra);
            points.sort_by(f64::total_cmp);
        }
        let output=uniform.iter().map(|t|points.partition_point(|&v|v < t-h*1e-8)).collect();
        Some(EventGrid {time:points,output})
    }
}
