//! Figures extracted from a transfer sweep at fixed terminal biases.
//! Use the log current for ratios, threshold crossings and subthreshold swing.
use crate::spec::{Output, Spec, run};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::f64::consts::LN_10;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Sample {
    pub vgs: f64,
    pub vds: f64,
    pub current: f64,
    pub ln_current: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Figures {
    pub vds: f64,
    pub vgs_mid: Vec<f64>,
    pub gm: Vec<f64>,
    pub gm_over_id: Vec<f64>,
    pub threshold_cc: Option<f64>,
    pub threshold_gm: Option<f64>,
    pub swing_mv_dec: Option<f64>,
    pub on_current: f64,
    pub off_current: f64,
    pub log10_on_current: Option<f64>,
    pub log10_off_current: Option<f64>,
}

pub fn samples(output: &Output) -> Result<Vec<Sample>> {
    output.points.iter().map(|p| {
        let voltage = |name| p.bias.get(name).copied().ok_or_else(|| anyhow::anyhow!("a transfer sweep needs the {name} contact"));
        for (name, v) in &p.bias {
            ensure!(name == "gate" || output.points[0].bias.get(name) == Some(v), "a transfer sweep needs constant {name} bias");
        }
        let source = voltage("source")?;
        let drain = p.terminals.iter().find(|t| t.contact=="drain").ok_or_else(|| anyhow::anyhow!("missing drain current"))?;
        Ok(Sample { vgs:voltage("gate")?-source, vds:voltage("drain")?-source, current:drain.current,
            ln_current:drain.ln_current.is_finite().then_some(drain.ln_current) })
    }).collect()
}

impl Figures {
    /// Positive DIBL (V/V) means that raising |Vds| lowers |Vth|.
    pub fn dibl(&self, high: &Figures) -> Result<f64> {
        self.threshold_lowering(high)?.ok_or_else(|| anyhow::anyhow!("the threshold current must lie on both sweeps"))
    }

    fn threshold_lowering(&self, high: &Figures) -> Result<Option<f64>> {
        ensure!(self.vds*high.vds>0.0 && high.vds.abs()>self.vds.abs(), "DIBL needs increasing drain bias magnitudes of the same polarity");
        Ok(self.threshold_cc.zip(high.threshold_cc).map(|(a,b)| self.vds.signum()*(a-b)/(high.vds.abs()-self.vds.abs())))
    }
}

pub fn extract(samples: &[Sample], threshold_current: f64, window: [f64;2]) -> Result<Figures> {
    ensure!(threshold_current.is_finite() && threshold_current>0.0 && window[0]>0.0 && window[1]>window[0] && window[1].is_finite(), "specify positive threshold current and an increasing positive current window");
    let mut points = Vec::<&Sample>::new();
    for p in samples {
        ensure!(p.vgs.is_finite() && p.vds.is_finite() && p.current.is_finite() && p.ln_current.is_none_or(f64::is_finite), "nonfinite transfer sample");
        if let Some(q) = points.last() {
            ensure!(q.vds==p.vds, "a transfer sweep needs constant Vds");
            if p.vgs==q.vgs {
                let same = match (p.ln_current, q.ln_current) {
                    (Some(a), Some(b)) => (a-b).abs() < 1e-6,
                    (None, None) => true,
                    _ => false,
                };
                ensure!(same, "different currents at repeated gate voltage");
                continue;
            }
        }
        points.push(p);
    }
    ensure!(points.len()>=2, "at least two distinct gate voltages are required");
    let vds = points[0].vds;
    ensure!(vds!=0.0, "a transfer sweep needs nonzero Vds");
    if (points[1].vgs-points[0].vgs)*vds<0.0 { points.reverse(); }
    let (off,on) = (points[0],*points.last().unwrap());
    let mut result = Figures { vds, vgs_mid:vec![], gm:vec![], gm_over_id:vec![],
        threshold_cc:None, threshold_gm:None, swing_mv_dec:None, on_current:on.current, off_current:off.current,
        log10_on_current:on.ln_current.map(|l|l/LN_10), log10_off_current:off.ln_current.map(|l|l/LN_10) };
    let mut best_log_gm = f64::NEG_INFINITY;
    let mut crossings = [None;3];
    for pair in points.windows(2) {
        let (a,b) = (pair[0],pair[1]);
        let dv = b.vgs-a.vgs;
        ensure!(dv*vds>0.0, "gate voltages must be monotone");
        let gm = (b.current-a.current)/dv;
        result.vgs_mid.push((a.vgs+b.vgs)/2.0);
        result.gm.push(gm);
        // Normalize the two currents to the larger one before dividing.
        let (la,lb) = (a.ln_current.unwrap_or(f64::NEG_INFINITY), b.ln_current.unwrap_or(f64::NEG_INFINITY));
        let delta = lb-la;
        result.gm_over_id.push(2.0*(0.5*delta).tanh()/dv);
        // The tangent intercept remains measurable even when both currents
        // round to zero. Work with their ratio for a forward transfer curve.
        if delta>0.0 && a.current*vds.signum()>=0.0 && b.current*vds.signum()>=0.0 {
            let rise = -(-delta).exp_m1();
            let log_gm = lb+rise.ln()-dv.abs().ln();
            if log_gm>best_log_gm {
                best_log_gm = log_gm;
                result.threshold_gm = Some(a.vgs-dv*(-delta).exp()/rise-vds/2.0);
            }
        } else if gm>0.0 && gm.ln()>best_log_gm {
            best_log_gm = gm.ln();
            result.threshold_gm = Some(a.vgs-a.current/gm-vds/2.0);
        }
        for (j,target) in [threshold_current,window[0],window[1]].into_iter().enumerate() {
            let log = target.ln();
            if crossings[j].is_none() && la.is_finite() && delta>0.0 && la<=log && log<=lb {
                crossings[j] = Some(a.vgs+dv*(log-la)/delta);
            }
        }
    }
    result.threshold_cc = crossings[0];
    if let (Some(lo),Some(hi)) = (crossings[1],crossings[2]) {
        result.swing_mv_dec = Some(1000.0*(hi-lo).abs()/((window[1].ln()-window[0].ln())/LN_10));
    }
    Ok(result)
}

#[derive(Serialize)]
pub struct TemperatureRow {
    pub temperature: f64,
    pub figures: Figures,
    pub dibl: Option<f64>,
}

/// Repeat a specified transfer sweep, optionally at a second drain bias for DIBL.
pub fn temperature_sweep(spec: &Spec, temperatures: &[f64], threshold: f64, window: [f64;2], high_vds: Option<f64>) -> Result<Vec<TemperatureRow>> {
    let mut trial = spec.clone();
    let mut table = vec![];
    for &t in temperatures {
        trial.temperature = t;
        let base = run(&trial)?;
        let figures = extract(&samples(&base)?,threshold,window)?;
        let dibl = if let Some(vds) = high_vds {
            let mut high = trial.clone();
            for (bias,point) in high.bias.iter_mut().zip(&base.points) {
                bias.insert("drain".into(),point.bias["source"]+vds);
            }
            figures.threshold_lowering(&extract(&samples(&run(&high)?)?,threshold,window)?)?
        } else { None };
        table.push(TemperatureRow {temperature:t,figures,dibl});
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_three_point_sweep_has_hand_calculated_figures_for_either_polarity() {
        for sign in [1.,-1.] {
            let sample = |v:f64,i:f64| Sample {vgs:sign*v, vds:sign*0.1, current:sign*i,ln_current:Some(i.ln())};
            let p = [sample(0.,1e-9),sample(0.1,1e-8),sample(0.3,1e-6)];
            let f = extract(&p,1e-7,[1e-9,1e-7]).unwrap();
            assert!((f.threshold_cc.unwrap()-sign*0.2).abs()<1e-12);
            assert!((f.threshold_gm.unwrap()-sign*(0.1-0.2/99.-0.05)).abs()<1e-12);
            assert!((f.gm[0]-9e-8).abs()<1e-16);
            assert!((f.gm_over_id[0]-sign*180./11.).abs()<1e-10);
            assert!((f.swing_mv_dec.unwrap()-100.).abs()<1e-10);
            assert_eq!((f.on_current,f.off_current),(sign*1e-6,sign*1e-9));
            let mut tiny = p.clone();
            for s in &mut tiny { s.current = 0.; s.ln_current = s.ln_current.map(|l|l-1000.); }
            let scaled = extract(&tiny,1e-7,[1e-9,1e-7]).unwrap();
            assert!((scaled.threshold_gm.unwrap()-f.threshold_gm.unwrap()).abs()<1e-12);
            let mut high = p.clone();
            for s in &mut high { s.vds=sign*0.6; s.vgs-=sign*0.05; }
            assert!((f.dibl(&extract(&high,1e-7,[1e-9,1e-7]).unwrap()).unwrap()-0.1).abs()<1e-12);
        }
    }
}
