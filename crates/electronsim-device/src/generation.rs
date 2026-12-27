//! Optical pair creation. Rates are pairs per cm³ per second. A profile uses
//! the electrical node order, x fastest. A spectrum lists integrated bins.
use crate::device::{Cell, Device, Geometry};
use anyhow::{Result, ensure, bail};
use serde::{Deserialize, Serialize};
mod silicon;
mod green;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Generation {
    Uniform(f64),
    Spatial(Distribution),
}

#[derive(Default, Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Distribution {
    pub rate: f64,
    pub regions: Vec<Region>,
    pub profile: Option<Profile>,
    pub illumination: Option<Illumination>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub rate: f64,
    #[serde(default)] pub x: Option<[f64;2]>,
    #[serde(default)] pub y: Option<[f64;2]>,
    #[serde(default)] pub z: Option<[f64;2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)] pub axes: Vec<Vec<f64>>,
    pub values: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Illumination {
    pub face: String,
    /// Illuminated intervals in the transverse coordinates, in axis order.
    #[serde(default)] pub aperture:Vec<[f64;2]>,
    pub spectrum: Vec<Band>,
    #[serde(default)] pub absorption: Absorption,
    #[serde(default)] pub transmission: Vec<[f64;2]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub wavelength_nm: f64,
    pub photon_flux: Option<f64>,
    pub irradiance: Option<f64>,
}

fn positive_rate(r:f64) -> bool { r.is_finite() && r>=0. }

fn add_log(total:&mut f64, term:f64) {
    if term==f64::NEG_INFINITY {return;}
    let high=total.max(term);
    *total=high+(total.min(term)-high).exp().ln_1p();
}

fn bracket(axis:&[f64], x:f64) -> (usize,f64) {
    let i=axis.partition_point(|&v| v<x).saturating_sub(1).min(axis.len()-2);
    (i,(x-axis[i])/(axis[i+1]-axis[i]))
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all="lowercase")]
pub enum SiliconModel { #[default] Auto, Green, Franta }

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Absorption {
    Model(SiliconModel),
    Table(Vec<[f64;2]>),
}

impl Default for Absorption {
    fn default() -> Self { Self::Model(SiliconModel::Auto) }
}

impl Absorption {
    fn coefficient(&self, w:f64, temperature:f64) -> Result<f64> {
        if let Self::Table(rows)=self {
            ensure!(!rows.is_empty() && rows.iter().all(|&[nm,a]| nm.is_finite() && nm>0. && positive_rate(a))
                && rows.windows(2).all(|r|r[0][0]<r[1][0]),"absorption needs increasing wavelengths in nm and nonnegative coefficients in cm^-1");
            ensure!((rows[0][0]..=rows.last().unwrap()[0]).contains(&w),"absorption table does not cover optical bin");
            let i=rows.partition_point(|row|row[0]<w);
            if rows[i][0]==w {return Ok(rows[i][1]);}
            let ([a,x],[b,y])=(rows[i-1],rows[i]);
            return Ok(x+(y-x)*((w-a)/(b-a)));
        }
        let use_green=(249. ..=473.).contains(&temperature) && (250. ..=1450.).contains(&w);
        match self {
            Self::Model(SiliconModel::Auto) if !use_green => franta(w,temperature),
            Self::Model(SiliconModel::Franta) => franta(w,temperature),
            _ => {
                ensure!(use_green,"Green silicon absorption covers 250–1450 nm and 249–473 K");
                // Equations 9–10: b = T0 * (1/alpha) * d(alpha)/dT at T0.
                let row=(w-250.)/10.;
                let i=(row.floor() as usize).min(green::TABLE.len()-2);
                let log_alpha=|j:usize| {
                    let (alpha,coefficient)=green::TABLE[j];
                    alpha.ln()+0.03*coefficient*(temperature/300.).ln()
                };
                Ok((log_alpha(i)+(row-i as f64)*(log_alpha(i+1)-log_alpha(i))).exp())
            }
        }
    }
}

pub fn silicon_absorption(wavelength_nm:f64, temperature:f64) -> Result<f64> {
    Absorption::default().coefficient(wavelength_nm,temperature)
}

fn franta(wavelength_nm:f64, temperature:f64) -> Result<f64> {
    let temperatures=[10.,50.,100.,150.,200.,250.,300.];
    ensure!((10. ..=300.).contains(&temperature) && (300. ..=1100.).contains(&wavelength_nm),
        "Franta silicon absorption table covers 300–1100 nm and 10–300 K");
    let (j,t)=bracket(&temperatures,temperature);
    let row=(wavelength_nm-300.)/5.;
    let i=(row.floor() as usize).min(silicon::LOG_ALPHA.len()-2);
    let at=|r:usize| {let a=silicon::LOG_ALPHA[r]; a[j]+t*(a[j+1]-a[j])};
    Ok((at(i)+(row-i as f64)*(at(i+1)-at(i))).exp())
}

impl Profile {
    fn add(&self, axes:&[&[f64]], rates:&mut [f64]) -> Result<()> {
        ensure!(self.values.iter().copied().all(positive_rate),"generation profile needs finite nonnegative rates");
        if self.axes.is_empty() {
            ensure!(self.values.len()==rates.len(),"generation profile needs one rate per electrical node");
            for (r,&v) in rates.iter_mut().zip(&self.values) {*r+=v;}
            return Ok(());
        }
        ensure!(self.axes.len()==axes.len(),"generation profile axes must match electrical dimension");
        let mut size=1usize;
        for (a,b) in self.axes.iter().zip(axes) {
            ensure!(a.len()>=2 && a.iter().all(|v|v.is_finite()) && a.windows(2).all(|v|v[1]>v[0]) &&
                a[0]<=b[0] && a.last()>=b.last(),"generation axes must increase and cover the device");
            size=size.checked_mul(a.len()).ok_or_else(||anyhow::anyhow!("generation grid too large"))?;
        }
        ensure!(self.values.len()==size,"generation profile length differs from product of axes");
        for (node,r) in rates.iter_mut().enumerate() {
            let mut index=node;
            let mut base=0;
            let mut strides=[0;3];
            let mut fractions=[0.;3];
            let mut stride=1;
            for (d,a) in axes.iter().enumerate() {
                let (i,f)=bracket(&self.axes[d],a[index%a.len()]);
                base+=stride*i;
                strides[d]=stride;
                fractions[d]=f;
                stride*=self.axes[d].len();
                index/=a.len();
            }
            for corner in 0..(1<<axes.len()) {
                let (mut slot,mut weight)=(base,1.);
                for d in 0..axes.len() {
                    if corner&(1<<d)!=0 {slot+=strides[d]; weight*=fractions[d];}
                    else {weight*=1.-fractions[d];}
                }
                *r+=weight*self.values[slot];
            }
        }
        Ok(())
    }
}

impl Region {
    fn deposit(&self, dev:&Device, axes:&[&[f64]], pairs:&mut [f64]) -> Result<()> {
        let bounds=[self.x,self.y,self.z];
        ensure!(positive_rate(self.rate) && (axes.len()==3 || self.z.is_none()) &&
            bounds.iter().flatten().all(|a| a.iter().all(|v|v.is_finite()) && a[0]<a[1]),"invalid generation region or rate");
        let stride=[1,dev.nx(),dev.nx()*dev.ny()];
        for (cell,&material) in dev.cells.iter().enumerate() {
            if material!=Cell::Silicon {continue;}
            let mut base=0;
            let mut index=cell;
            let mut lengths=[[0.;2];3];
            for (k,a) in axes.iter().enumerate() {
                let pos=index%(a.len()-1);
                index/=a.len()-1;
                base+=pos*stride[k];
                let (lo,hi)=(a[pos],a[pos+1]);
                let mid=lo+0.5*(hi-lo);
                let [left,right]=bounds[k].unwrap_or([lo,hi]);
                lengths[k]=[(mid.min(right)-lo.max(left)).max(0.),(hi.min(right)-mid.max(left)).max(0.)];
            }
            for corner in 0..1<<axes.len() {
                let mut node=base;
                let mut volume=if axes.len()==3 {1./dev.width} else {1.};
                for k in 0..axes.len() {
                    let side=(corner>>k)&1;
                    volume*=lengths[k][side];
                    node+=stride[k]*side;
                }
                add_log(&mut pairs[node],self.rate.ln()+volume.ln());
            }
        }
        Ok(())
    }
}

// Each silicon cell contributes half of each dimension to each corner box.
// Integrate Beer absorption over those half-cells. Void and oxide transmit
// incident flux to the next silicon surface without consuming optical depth.
impl Illumination {
    fn deposit(&self, dev:&Device, axes:&[&[f64]], temperature:f64, pairs:&mut [f64]) -> Result<()> {
        let (d,reverse)=match self.face.as_str() {
            "x-"=>(0,false),"x+"=>(0,true),"y-"=>(1,false),"y+"=>(1,true),
            "z-"=>(2,false),"z+"=>(2,true),_=>bail!("illumination face must be x-, x+, y-, y+, z- or z+"),
        };
        ensure!(d<axes.len() && !self.spectrum.is_empty(),"illumination requires a device face and a nonempty spectrum");
        let aperture=&self.aperture;
        ensure!(aperture.is_empty() || (aperture.len()==axes.len()-1 && aperture.iter().all(|r|
            r[0].is_finite() && r[1].is_finite() && r[0]<r[1])),"illumination aperture needs an increasing interval for each transverse axis");
        let surface=&self.transmission;
        ensure!(surface.iter().all(|[w,t]| w.is_finite() && *w>0. && (0. ..=1.).contains(t)) &&
            surface.windows(2).all(|v|v[0][0]<v[1][0]),"transmission needs increasing wavelengths and fractions from zero to one");
        let mut cells=[1;3];
        for (k,a) in axes.iter().enumerate() {cells[k]=a.len()-1;}
        let cell_stride=[1,cells[0],cells[0]*cells[1]];
        let node_stride=[1,dev.nx(),dev.nx()*dev.ny()];
        for band in &self.spectrum {
            let w=band.wavelength_nm;
            let alpha=self.absorption.coefficient(w,temperature)?;
            let flux=match (band.photon_flux,band.irradiance) {
                (Some(f),None)=>f,(None,Some(power))=>power*(w*1e-9)/(6.62607015e-34*299792458.),
                _=>bail!("give exactly one of photon_flux (cm^-2 s^-1) and irradiance (W/cm²) per optical bin"),
            };
            ensure!(positive_rate(flux),"optical flux must be finite and nonnegative");
            let transmission=if surface.is_empty() {1.} else {
                ensure!(w>=surface[0][0] && w<=surface.last().unwrap()[0],"transmission table does not cover optical bin");
                let k=surface.partition_point(|p|p[0]<w);
                if surface[k][0]==w {surface[k][1]} else {
                    let ([a,u],[b,v])=(surface[k-1],surface[k]);
                    u+(v-u)*(w-a)/(b-a)
                }
            };
            for start in 0..dev.cells.len() {
                if start/cell_stride[d]%cells[d]!=0 {continue;}
                // Each transverse half-cell receives its own fraction of the
                // incident ray. This also covers apertures ending inside a cell.
                let mut fraction=[[1.;2];3];
                if !aperture.is_empty() {
                    for (r,k) in aperture.iter().zip((0..axes.len()).filter(|&k|k!=d)) {
                        let j=start/cell_stride[k]%cells[k];
                        let (a,b)=(axes[k][j],axes[k][j+1]);
                        let mid=a+0.5*(b-a);
                        fraction[k]=[(a,mid),(mid,b)].map(|(lo,hi)| ((hi.min(r[1])-lo.max(r[0]))/(hi-lo)).clamp(0.,1.));
                    }
                    if fraction.iter().any(|s|s==&[0.,0.]) {continue;}
                }
                let mut log_incident=flux.ln()+transmission.ln();
                for depth in 0..cells[d] {
                    let cell=start+(if reverse {cells[d]-1-depth} else {depth})*cell_stride[d];
                    if dev.cells[cell]!=Cell::Silicon {continue;}
                    let mut near=0;
                    let mut cross=if axes.len()==3 {1./dev.width} else {1.};
                    let mut path=0.;
                    for (k,axis) in axes.iter().enumerate() {
                        let pos=cell/cell_stride[k]%cells[k];
                        near+=pos*node_stride[k];
                        let half=(axis[pos+1]-axis[pos])*0.5;
                        if k==d {path=half;} else {cross*=half;}
                    }
                    let optical_depth=alpha*path;
                    let log_absorbed=log_incident+cross.ln()+(-(-optical_depth).exp_m1()).ln();
                    for corner in 0..1<<axes.len() {
                        let mut node=near;
                        for (k,&s) in node_stride[..axes.len()].iter().enumerate() {
                            if corner&(1<<k)!=0 {node+=s;}
                        }
                        let first=(corner&(1<<d)==0)!=reverse;
                        let log_area=if aperture.is_empty() {0.} else {
                            (0..axes.len()).map(|k|fraction[k][(corner>>k)&1]).product::<f64>().ln()
                        };
                        add_log(&mut pairs[node],log_area+if first {log_absorbed} else {log_absorbed-optical_depth});
                    }
                    log_incident-=2.*optical_depth;
                }
            }
        }
        Ok(())
    }
}

impl Generation {
    /// Log of the pair rate integrated over each silicon control volume,
    /// before the common device width. An empty vector selects the dark path.
    pub(crate) fn log_pairs(&self, dev:&Device, geometry:&Geometry, temperature:f64) -> Result<Vec<f64>> {
        if matches!(self,Self::Uniform(r) if *r==0.) {return Ok(Vec::new());}
        let mut axes=vec![dev.x.as_slice(),dev.y.as_slice()];
        if !dev.z.is_empty() {axes.push(dev.z.as_slice());}
        let rate=match self {Self::Uniform(r)=>*r, Self::Spatial(p)=>p.rate};
        ensure!(positive_rate(rate),"generation rate must be finite and nonnegative");
        let mut pairs=vec![rate;dev.nodes()];
        if let Self::Spatial(p)=self {
            if let Some(profile)=&p.profile {profile.add(&axes,&mut pairs)?;}
        }
        for (r,a) in pairs.iter_mut().zip(&geometry.area) {*r=r.ln()+a.ln();}
        if let Self::Spatial(p)=self {
            for region in &p.regions {region.deposit(dev,&axes,&mut pairs)?;}
        }
        if let Self::Spatial(p)=self && let Some(light)=&p.illumination {light.deposit(dev,&axes,temperature,&mut pairs)?;}
        ensure!(pairs.iter().all(|&r|r.is_finite() || r==f64::NEG_INFINITY),"integrated generation exceeds floating-point range");
        if pairs.iter().all(|&r|r==f64::NEG_INFINITY) {return Ok(Vec::new());}
        Ok(pairs)
    }
}

/// Dimensionless intensity applied to the complete spatial generation profile.
/// DC also sets the initial condition of a transient. Each subsequent bias
/// plateau may have its own scale; a sine instead samples absolute time.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Light {
    pub dc:f64,
    pub levels:Vec<f64>,
    pub sine:Option<Sine>,
}

impl Default for Light {
    fn default() -> Self {Self {dc:1.,levels:vec![],sine:None}}
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Sine {
    pub offset:f64,
    pub amplitude:f64,
    pub frequency:f64,
    #[serde(default)] pub phase:f64,
}

impl Light {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(positive_rate(self.dc) && self.levels.iter().copied().all(positive_rate),"light scales must be finite and nonnegative");
        if let Some(s)=&self.sine {
            ensure!(self.levels.is_empty() && positive_rate(s.offset) && s.amplitude.abs()<=s.offset &&
                (s.offset+s.amplitude.abs()).is_finite() && s.frequency.is_finite() && s.frequency>0. && s.phase.is_finite(),
                "sinusoidal light requires a positive frequency, offset at least |amplitude| and no plateau levels");
        }
        Ok(())
    }
    pub(crate) fn scale(&self, plateau:usize, time:f64) -> f64 {
        if let Some(s)=&self.sine {s.offset+s.amplitude*(std::f64::consts::TAU*s.frequency*time+s.phase).sin()}
        else {self.levels.get(plateau).copied().unwrap_or(self.dc)}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Wire;
    use crate::material::EPS0;

    #[test]
    fn a_thick_layer_keeps_its_absorbed_flux_after_a_thousand_optical_depths() {
        use crate::device::Stack;
        let slab:Stack=serde_json::from_str(r#"{"layers":[{"material":"si","thickness":0.1,"spacing":0.001,"max_spacing":0.001}]}"#).unwrap();
        let dev=slab.build().unwrap();
        let g=dev.geometry(11.7*EPS0);
        let light=Illumination {aperture:vec![],absorption:Absorption::default(),face:"y-".into(),transmission:vec![],spectrum:vec![
            Band {wavelength_nm:450.,photon_flux:Some(1.),irradiance:None}]};
        let pairs=Generation::Spatial(Distribution {illumination:Some(light),..Default::default()}).log_pairs(&dev,&g,300.).unwrap();
        let last=pairs[dev.nodes()-1];
        assert!(last.is_finite() && last < -1000.);
        assert!((pairs.iter().map(|v|v.exp()).sum::<f64>()-1.).abs()<1e-12);
    }

    #[test]
    fn absorption_conserves_incident_photons_through_each_wire_face() {
        let wire=Wire::default();
        let dev=wire.build().unwrap();
        let geometry=dev.geometry(11.7*EPS0);
        let length=wire.gate_length+2.*wire.extension;
        let alpha=silicon_absorption(650.,77.).unwrap();
        for (axis,depth,area) in [("x",length,wire.width*wire.height),("y",wire.height,length*wire.width),("z",wire.width,length*wire.height)] {
            for side in ["-","+"] {
                let light=Illumination {aperture:vec![],absorption:Absorption::default(),face:format!("{axis}{side}"),transmission:vec![[600.,0.5],[700.,0.9]],
                    spectrum:vec![Band {wavelength_nm:650.,photon_flux:Some(1e14),irradiance:None}]};
                let log=Generation::Spatial(Distribution {illumination:Some(light),..Default::default()}).log_pairs(&dev,&geometry,77.).unwrap();
                let integrated=log.iter().map(|v| v.exp()).sum::<f64>()*dev.width;
                let expected=area*0.7e14*(-(-alpha*depth).exp_m1());
                assert!((integrated/expected-1.).abs()<1e-12,"{axis}{side}: {integrated} vs {expected}");
            }
        }
    }
}
