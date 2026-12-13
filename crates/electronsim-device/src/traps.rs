//! Quasi-static interface charge. Acceptor states are neutral when empty
//! and follow the electron quasi-Fermi level. Donor states are neutral
//! when full and follow the hole quasi-Fermi level. Their edge peaks lie
//! at Ec and Ev respectively. Energies are integrated only over the gap.
use crate::dual::Dual;
use crate::stats::{gauss_legendre, occupation};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrapBand {
    /// A discrete level measured inward from the corresponding band edge.
    pub level: Option<TrapLevel>,
    /// States per square cm per eV.
    pub uniform: f64,
    pub edge: f64,
    /// e-folding width of the edge DOS (eV).
    pub width: f64,
    /// Seconds for the exponential edge states. None shares the interface time.
    pub edge_time_constant: Option<f64>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrapLevel {
    pub depth:f64,
    pub density:f64,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InterfaceTraps {
    /// Occupation relaxation time in seconds (zero for instantaneous capture).
    pub time_constant: f64,
    pub donor: TrapBand,
    pub acceptor: TrapBand,
}

impl InterfaceTraps {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.time_constant.is_finite() || self.time_constant < 0.0 { bail!("invalid trap time constant"); }
        for band in [self.donor, self.acceptor] {
            if band.edge_time_constant.is_some_and(|v| !v.is_finite() || v<0.) { bail!("invalid edge trap time constant"); }
            if let Some(level) = band.level {
                if !level.depth.is_finite() || !level.density.is_finite() || level.depth<0. || level.density<0. {
                    bail!("trap level depth and sheet density must be finite and nonnegative");
                }
            }
            if [band.uniform, band.edge, band.width].iter().any(|v| !v.is_finite() || *v < 0.0) || (band.edge > 0.0 && band.width == 0.0) {
                bail!("interface trap densities must be nonnegative and a nonzero edge density needs a positive width");
            }
        }
        Ok(())
    }

    pub(crate) fn charge(&self, psi: Dual<3>, phin: Dual<3>, phip: Dual<3>, vt: f64, gap: f64) -> Dual<3> {
        self.donor.occupied(phip - psi - gap, vt, gap) - self.acceptor.occupied(psi - phin, vt, gap)
    }
}

impl TrapBand {
    pub(crate) fn occupied(&self, fermi: Dual<3>, vt: f64, gap: f64) -> Dual<3> {
        let x = fermi.v;
        let mut n = 0.0;
        let mut slope = 0.0;
        if let Some(level) = self.level.filter(|l| l.depth<=gap) {
            let (f,var) = occupation((-level.depth-x)/vt);
            n += level.density*f;
            slope += level.density*var/vt;
        }
        if self.uniform > 0.0 {
            // Integral of Fermi occupation. Separate the zero-T contribution
            // to keep two large softpluses from cancelling near full occupancy.
            let round = |e: f64| vt * (-e.abs() / vt).exp().ln_1p();
            n += self.uniform * ((x + gap).clamp(0.0, gap) + round(x + gap) - round(x));
            let ends = if x > -0.5 * gap {
                occupation(x / vt).0 - occupation((x + gap) / vt).0
            } else {
                occupation(-(x + gap) / vt).0 - occupation(-x / vt).0
            };
            slope += self.uniform * ends;
        }
        if self.edge > 0.0 {
            let (count,log_slope)=self.edge_occupation(x,vt,gap);
            n+=count;
            slope+=log_slope.exp();
        }
        fermi.chain(n, slope)
    }

    /// Occupied edge density and log(dN/dEf). A band that is full to
    /// machine precision still has number fluctuations. Scale the variance
    /// by the maximum of exp(E/width - |E-Ef|/vt) before integrating.
    pub(crate) fn edge_occupation(&self,x:f64,vt:f64,gap:f64) -> (f64,f64) {
        if self.edge==0. { return (0.,f64::NEG_INFINITY); }
        let w=self.width;
        let left=(x-40.*vt).clamp(-gap,0.);
        let right=(x+40.*vt).clamp(-gap,0.);
        let envelope=|e:f64| e/w-((e-x)/vt).abs();
        let peak=envelope(if w<vt {0.} else {x.clamp(-gap,0.)});
        // Outside the Fermi window the variance is exponential to roundoff.
        let tail=|a:f64,b:f64,rate:f64| {
            let width=b-a;
            let area=if rate==0. {width} else {-(-width*rate.abs()).exp_m1()/rate.abs()};
            (envelope(if rate>0. {b} else {a})-peak).exp()*area
        };
        let empty=tail(right,0.,1./w-1./vt);
        let mut variance=empty+tail(-gap,left,1./w+1./vt);
        let mut count=self.edge*w*(left/w).exp()*-((-gap-left)/w).exp_m1()
            +(self.edge.ln()+peak+empty.ln()).exp();
        // The Fermi factor varies by at most 80 natural log units here.
        // 120 DOS e-foldings therefore resolve even the scaled variance.
        let lo=left.max(right-120.*w);
        if right>lo {
            static RULE:OnceLock<Vec<(f64,f64)>>=OnceLock::new();
            let rule=RULE.get_or_init(|| gauss_legendre(8));
            let panels=((right-lo)/(4.*vt.min(w))).ceil().max(1.) as usize;
            let h=(right-lo)/panels as f64;
            for i in 0..panels {
                for &(z,weight) in rule {
                    let e=lo+(i as f64+0.5*(1.+z))*h;
                    let reduced=(e-x)/vt;
                    let weight=0.5*h*weight;
                    count+=self.edge*(e/w).exp()*occupation(reduced).0*weight;
                    variance+=(envelope(e)-peak).exp()*weight/(1.+(-reduced.abs()).exp()).powi(2);
                }
            }
        }
        (count,self.edge.ln()+peak+variance.ln()-vt.ln())
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_full_edge_band_retains_the_logarithm_of_its_fluctuations() {
        let band=TrapBand { edge:2e14,width:0.0035,..Default::default() };
        let vt=8.617333262e-5*4.2;
        let (count,slope)=band.edge_occupation(1.,vt,1.17);
        assert!((count/(band.edge*band.width)-1.).abs()<1e-12);
        let expected=(band.edge*band.width/(band.width+vt)).ln()-1./vt;
        assert!(slope < -1000. && (slope-expected).abs()<1e-10);
    }

    #[test]
    fn the_integrated_trap_band_has_the_fermi_derivative() {
        let band = TrapBand { uniform: 2e11, edge: 1e13, width: 0.004, ..Default::default() };
        for vt in [0.02585, 0.000362, 8.617e-6] {
            for x in [-0.5, -0.01, 0.0] {
                let get = |e| band.occupied(Dual::var(e, 0), vt, 1.12);
                let h = vt * 1e-3;
                let diff = (get(x + h).v - get(x - h).v) / (2.0 * h);
                assert!((get(x).d[0] / diff - 1.0).abs() < 2e-6);
            }
        }
    }
}
