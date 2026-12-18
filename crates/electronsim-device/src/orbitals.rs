//! Electron envelopes in a three-dimensional silicon box. The positive y axis
//! points into the wafer. The ±y Delta valleys share this orbital spectrum.
use crate::device::Cell;
use crate::material::Q;
use crate::mobility::{HBAR,M0};
use anyhow::{Result,ensure};
use electronsim_core::sparse::{General,Pattern};
use serde::Serialize;

mod lanczos;
mod transverse;

pub const SILICON_MASSES:[f64;3]=[0.19,0.916,0.19];

#[derive(Clone,Debug,Serialize)]
pub struct Orbitals {
    pub levels:Vec<f64>,
    /// x-fast grid indices and physical integration volumes in cm³.
    pub nodes:Vec<usize>,
    pub volumes:Vec<f64>,
    /// Real envelopes in cm^(-3/2), in the order of nodes.
    pub amplitudes:Vec<Vec<f64>>,
}

struct Axis {
    start:usize,
    volume:Vec<f64>,
    diagonal:Vec<f64>,
    upper:Vec<f64>,
}

impl Axis {
    fn new(x:&[f64],bounds:[f64;2],mass:f64) -> Result<Self> {
        ensure!(x.len()>=3 && x.iter().all(|v|v.is_finite()) && x.windows(2).all(|w|w[0]<w[1]),"quantum axes must be finite and strictly increasing");
        ensure!(mass.is_finite() && mass>0.,"effective masses must be positive and finite");
        let [lo,hi]=bounds;
        ensure!(x[0]<=lo && lo<hi && hi<=x[x.len()-1],"quantum region must be inside the grid");
        let start=x.partition_point(|&v|v<=lo);
        let end=x.partition_point(|&v|v<hi);
        ensure!(end>start,"no interior grid point along a quantum axis");
        let kinetic=1e4*HBAR.powi(2)/(2.*M0*Q*mass);
        let mut volume=Vec::new();
        let mut diagonal=Vec::new();
        for i in start..end {
            let left=x[i]-x[i-1].max(lo);
            let right=x[i+1].min(hi)-x[i];
            volume.push((left+right)*0.5);
            diagonal.push(kinetic*(1./left+1./right)/volume[i-start]);
        }
        let upper=(start..end-1).map(|i|-kinetic/((x[i+1]-x[i])*(volume[i-start]*volume[i+1-start]).sqrt())).collect();
        Ok(Self {start,volume,diagonal,upper})
    }
}

/// Hard walls at the sub-box faces and at all silicon boundaries. An empty
/// cell array denotes homogeneous silicon. Energy is the conduction edge (eV).
pub fn solve(axes:[&[f64];3],cells:&[Cell],bounds:[[f64;2];3],band:&[f64],masses:[f64;3],states:usize) -> Result<Orbitals> {
    let axis=|k:usize|Axis::new(axes[k],bounds[k],masses[k]);
    let lines=[axis(0)?,axis(1)?,axis(2)?];
    let [nx,ny,nz]=axes.map(|a|a.len());
    ensure!(nx.checked_mul(ny).and_then(|v|v.checked_mul(nz))==Some(band.len()),"band must have one energy per grid node");
    ensure!(cells.is_empty() || cells.len()==(nx-1)*(ny-1)*(nz-1),"wrong number of material cells");
    let [sx,sy,sz]=lines.each_ref().map(|a|a.volume.len());
    let mut index=vec![usize::MAX;sx*sy*sz];
    let (mut nodes,mut volumes,mut potential)=(vec![],vec![],vec![]);
    for z in 0..sz {for y in 0..sy {for x in 0..sx {
        let [i,j,k]=[lines[0].start+x,lines[1].start+y,lines[2].start+z];
        if !cells.is_empty() && !(k-1..=k).all(|c|(j-1..=j).all(|b|(i-1..=i).all(|a|cells[a+(nx-1)*(b+(ny-1)*c)]==Cell::Silicon))) {continue;}
        let node=i+nx*(j+ny*k);
        ensure!(band[node].is_finite(),"nonfinite conduction edge inside the quantum region");
        index[x+sx*(y+sy*z)]=nodes.len();
        nodes.push(node);
        volumes.push(lines[0].volume[x]*lines[1].volume[y]*lines[2].volume[z]);
        potential.push(band[node]);
    }}}
    ensure!(states>0 && states<=nodes.len(),"requested {states} states for {} interior silicon points",nodes.len());
    // With Dirichlet walls the lowest potential is strictly below the spectrum.
    // Subtraction here also keeps the residual independent of the energy origin.
    let shift=potential.iter().copied().fold(f64::INFINITY,f64::min);
    for e in &mut potential {*e-=shift;}
    let (mut levels,mut amplitudes)=if nodes.len()==index.len() && let Some(modes)=transverse::Modes::new(&lines,&potential)? {
        let (e,mut u)=lanczos::lowest(nodes.len(),states,|v|modes.inverse(v),|v|modes.apply(v))?;
        for v in &mut u {modes.to_grid(v);}
        (e,u)
    } else {
        let mut pattern=Pattern::stencil(nodes.len());
        let mut values=vec![];
        for (site,&row) in index.iter().enumerate().filter(|(_,r)|**r!=usize::MAX) {
            let xyz=[site%sx,(site/sx)%sy,site/(sx*sy)];
            pattern.slot(row,row);
            values.push(potential[row]+(0..3).map(|k|lines[k].diagonal[xyz[k]]).sum::<f64>());
            for (k,stride) in [1,sx,sx*sy].into_iter().enumerate() {
                let i=xyz[k];
                for (edge,other) in [(i.checked_sub(1),site.wrapping_sub(stride)),((i+1<lines[k].volume.len()).then_some(i),site+stride)] {
                    if let Some(edge)=edge && index[other]!=usize::MAX {
                        pattern.slot(row,index[other]);
                        values.push(lines[k].upper[edge]);
                    }
                }
            }
        }
        let mut lu=General::new(&pattern,true)?;
        lu.factor(&values).map_err(|_|anyhow::anyhow!("singular confined Hamiltonian"))?;
        lanczos::lowest(nodes.len(),states,|v|lu.solve(v,false),|v|{
            let mut result=vec![0.;v.len()];
            for (&(r,c),&h) in pattern.entries.iter().zip(&values) {result[r as usize]+=h*v[c as usize];}
            result
        })?
    };
    for e in &mut levels {*e+=shift;}
    for v in &mut amplitudes {for (u,vol) in v.iter_mut().zip(&volumes) {*u/=vol.sqrt();}}
    Ok(Orbitals {levels,nodes,volumes,amplitudes})
}
