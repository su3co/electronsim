//! The cross-section of a device: a grid of rectangles, each empty, an
//! insulator or silicon; the doping at the grid points; the contacts.
//!
//! Lengths are in cm, densities in cm^-3. `y` points down into the silicon;
//! a device is uniform along the third direction, and currents are per cm
//! of it until multiplied by a width.

mod volume;
pub mod regions;
pub use volume::{ExtrudedMosfet,Wire};

use crate::material::EPS0;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// What fills a rectangle of the grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    Void,
    /// An insulator of this relative permittivity.
    Insulator(f64),
    Silicon,
}

/// A set of grid points held at one voltage.
#[derive(Clone, Debug)]
pub struct Contact {
    pub name: String,
    pub nodes: Vec<usize>,
    /// `None`: an ohmic contact on silicon. `Some(b)`: a gate on an
    /// insulator whose work function is `b` volts above the electron
    /// affinity of silicon (0 for n+ polysilicon, the gap for p+).
    pub barrier: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Device {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Transverse planes of a volume. Empty for per-width cross sections.
    pub z: Vec<f64>,
    /// One per rectangle: index `ix + (nx - 1) * iy`.
    pub cells: Vec<Cell>,
    /// One per grid point: index `ix + nx * iy`.
    pub donors: Vec<f64>,
    pub acceptors: Vec<f64>,
    pub contacts: Vec<Contact>,
    /// The contact whose voltage is the quasi-Fermi potential of a carrier
    /// that is not solved (electrons, holes).
    pub reference: [Option<String>; 2],
    /// Currents are multiplied by this width (cm).
    pub width: f64,
}

/// Two neighbouring grid points and what joins them.
#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub a: usize,
    pub b: usize,
    pub len: f64,
    /// Permittivity times the cross-section of the edge over its length
    /// (F/cm per cm of depth).
    pub c_eps: f64,
    /// The cross-section in silicon over the length.
    pub c_semi: f64,
    pub c_insulator: f64,
}

/// What the equations need of the grid.
#[derive(Clone, Debug)]
pub struct Geometry {
    /// Points that touch a filled rectangle.
    pub exists: Vec<bool>,
    /// Points that touch silicon.
    pub semi: Vec<bool>,
    /// The area of silicon around each point (cm^2).
    pub area: Vec<f64>,
    pub edges: Vec<Edge>,
    pub interface_length: Vec<f64>,
    /// Face-weighted permittivity of the insulator along a planar interface.
    pub interface_eps: Vec<f64>,
    /// Nearest planar interface, the two Si nodes for d(psi)/dy, and signed inverse spacing.
    pub normal: Vec<Option<(usize, usize, usize, f64)>>,
}

impl Device {
    pub fn nx(&self) -> usize {
        self.x.len()
    }
    pub fn ny(&self) -> usize {
        self.y.len()
    }
    pub fn nodes(&self) -> usize {
        self.x.len() * self.y.len() * self.z.len().max(1)
    }
    pub fn node(&self, ix: usize, iy: usize) -> usize {
        ix + self.x.len() * iy
    }
    /// The names of the contacts that exchange carriers with the silicon.
    /// The others are gates.
    pub fn ohmic_contacts(&self) -> Vec<String> {
        self.contacts.iter().filter(|c| c.barrier.is_none()).map(|c| c.name.clone()).collect()
    }
    pub fn contact(&self, name: &str) -> Result<usize> {
        match self.contacts.iter().position(|c| c.name == name) {
            Some(k) => Ok(k),
            None => bail!("no contact named {name:?} (the device has {})", self.contacts.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")),
        }
    }

    /// The control volumes of the grid points (box method): the silicon
    /// area around each point and, for each pair of neighbours, the
    /// cross-section between their boxes.
    pub fn geometry(&self, eps_silicon: f64) -> Geometry {
        if self.z.is_empty() {self.section_geometry(&self.cells,eps_silicon)} else {self.volume_geometry(eps_silicon)}
    }

    fn section_geometry(&self, cells:&[Cell], eps_silicon:f64) -> Geometry {
        let (nx, ny) = (self.nx(), self.ny());
        let cell = |ix: usize, iy: usize| cells[ix + (nx - 1) * iy];
        let eps = |c: Cell| match c {
            Cell::Void => 0.0,
            Cell::Insulator(r) => r * EPS0,
            Cell::Silicon => eps_silicon,
        };
        let mut g = Geometry { exists: vec![false; nx * ny], semi: vec![false; nx * ny], area: vec![0.0; nx * ny], edges: vec![], interface_length: vec![0.0; nx * ny], interface_eps: vec![0.0; nx * ny], normal: vec![None; nx * ny] };
        for iy in 0..ny - 1 {
            for ix in 0..nx - 1 {
                let c = cell(ix, iy);
                if c == Cell::Void {
                    continue;
                }
                let quarter = 0.25 * (self.x[ix + 1] - self.x[ix]) * (self.y[iy + 1] - self.y[iy]);
                for n in [self.node(ix, iy), self.node(ix + 1, iy), self.node(ix, iy + 1), self.node(ix + 1, iy + 1)] {
                    g.exists[n] = true;
                    if c == Cell::Silicon {
                        g.semi[n] = true;
                        g.area[n] += quarter;
                    }
                }
            }
        }
        for ix in 0..nx - 1 {
            for iy in 1..ny - 1 {
                let (down, oxide) = match (cell(ix, iy - 1), cell(ix, iy)) {
                    (Cell::Insulator(r), Cell::Silicon) => (true, r),
                    (Cell::Silicon, Cell::Insulator(r)) => (false, r),
                    _ => continue,
                };
                for col in [ix, ix + 1] {
                    let surface = self.node(col, iy);
                    let half = 0.5 * (self.x[ix + 1] - self.x[ix]);
                    g.interface_length[surface] += half;
                    g.interface_eps[surface] += half * oxide * EPS0;
                    let mut row = iy;
                    loop {
                        let n = self.node(col, row);
                        let next = if down { row.checked_add(1).filter(|r| *r < ny) } else { row.checked_sub(1) };
                        let next = next.filter(|r| cell(ix, row.min(*r)) == Cell::Silicon);
                        let prev = if row == iy { row } else if down { row - 1 } else { row + 1 };
                        let far = next.unwrap_or(row);
                        if prev != far && g.normal[n].is_none_or(|(old, _, _, _)| (self.y[row] - self.y[iy]).abs() < (self.y[row] - self.y[old / nx]).abs()) {
                            let dy = (self.y[far] - self.y[prev]).abs();
                            g.normal[n] = Some((surface, self.node(col, prev), self.node(col, far), 1.0 / dy));
                        }
                        match next { Some(r) => row = r, None => break }
                    }
                }
            }
        }
        for i in 0..nx * ny {
            if g.interface_length[i] > 0.0 { g.interface_eps[i] /= g.interface_length[i]; }
        }
        // Vertical Si/oxide faces also carry sheet states, including the
        // half segments at a corner of a patterned insulator.
        for iy in 0..ny-1 {
            for ix in 1..nx-1 {
                if matches!((cell(ix-1, iy), cell(ix, iy)), (Cell::Silicon, Cell::Insulator(_)) | (Cell::Insulator(_), Cell::Silicon)) {
                    let half = 0.5 * (self.y[iy+1] - self.y[iy]);
                    g.interface_length[self.node(ix, iy)] += half;
                    g.interface_length[self.node(ix, iy+1)] += half;
                }
            }
        }
        let mut edge = |a: usize, b: usize, len: f64, sides: [Option<(Cell, f64)>; 2]| {
            let (mut c_eps, mut c_semi, mut c_insulator) = (0.0, 0.0, 0.0);
            for (c, half) in sides.into_iter().flatten() {
                c_eps += eps(c) * half / len;
                if c == Cell::Silicon { c_semi += half / len; }
                if matches!(c, Cell::Insulator(_)) { c_insulator += half / len; }
            }
            if c_eps > 0.0 {
                g.edges.push(Edge { a, b, len, c_eps, c_semi, c_insulator });
            }
        };
        for iy in 0..ny {
            for ix in 0..nx - 1 {
                let above = (iy > 0).then(|| (cell(ix, iy - 1), 0.5 * (self.y[iy] - self.y[iy - 1])));
                let below = (iy < ny - 1).then(|| (cell(ix, iy), 0.5 * (self.y[iy + 1] - self.y[iy])));
                edge(self.node(ix, iy), self.node(ix + 1, iy), self.x[ix + 1] - self.x[ix], [above, below]);
            }
        }
        for iy in 0..ny - 1 {
            for ix in 0..nx {
                let left = (ix > 0).then(|| (cell(ix - 1, iy), 0.5 * (self.x[ix] - self.x[ix - 1])));
                let right = (ix < nx - 1).then(|| (cell(ix, iy), 0.5 * (self.x[ix + 1] - self.x[ix])));
                edge(self.node(ix, iy), self.node(ix, iy + 1), self.y[iy + 1] - self.y[iy], [left, right]);
            }
        }
        g
    }
}

/// Grid lines through every one of `breaks` whose spacing is `h` at each of
/// the points `fine` (`(x, h)`), grows away from them by `ratio` per line
/// and stays below `hmax`.
pub fn graded(breaks: &[f64], fine: &[(f64, f64)], ratio: f64, hmax: f64) -> Vec<f64> {
    let spacing = |x: f64| fine.iter().map(|(at, h)| h + (ratio - 1.0) * (x - at).abs()).fold(hmax, f64::min);
    let mut lines = vec![breaks[0]];
    for w in breaks.windows(2) {
        let (a, b) = (w[0], w[1]);
        let mut steps: Vec<f64> = vec![];
        let mut x = a;
        while x < b {
            let mut h = spacing(x);
            h = spacing(x + 0.5 * h);
            h = spacing(x + 0.5 * h);
            steps.push(h);
            x += h;
        }
        // the last step overshoots: all of them shrink to end on the break
        let scale = (b - a) / (x - a);
        let mut at = a;
        for (k, h) in steps.iter().enumerate() {
            at += h * scale;
            lines.push(if k + 1 == steps.len() { b } else { at });
        }
    }
    lines
}

/// One layer of a stack: a thickness of one material with uniform doping.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    /// `silicon`, `oxide` (relative permittivity 3.9) or `insulator` with
    /// `permittivity`.
    pub material: String,
    pub thickness: f64,
    #[serde(default)]
    pub permittivity: Option<f64>,
    #[serde(default)]
    pub donors: f64,
    #[serde(default)]
    pub acceptors: f64,
    /// The grid spacing at both faces of the layer and the largest inside
    /// (by default a fiftieth and a tenth of the thickness, the spacing at
    /// the faces not above 1 nm). Beside a p-n junction the default is also
    /// no longer than the Debye length at 300 K, as far as the depletion
    /// layer can reach.
    #[serde(default)]
    pub spacing: Option<f64>,
    #[serde(default)]
    pub max_spacing: Option<f64>,
}

impl Layer {
    fn junction_with(&self, next: &Layer) -> bool {
        let silicon = |l: &Layer| matches!(l.material.as_str(), "silicon" | "si");
        silicon(self) && silicon(next) && (self.donors - self.acceptors) * (next.donors - next.acceptors) < 0.0
    }

    /// Grid points at distances from a junction, with the spacing there. The
    /// edge of a depletion layer is a few Debye lengths wide and moves with
    /// the bias. Where a cell is longer, the capacitance ripples each time
    /// the edge crosses one. The points follow it to breakdown (Sze and
    /// Gibbons, Appl. Phys. Lett. 8, 111, 1966) or 100 V, whichever is nearer.
    fn depletion_grid(&self) -> impl Iterator<Item = (f64, f64)> {
        let doping = (self.donors - self.acceptors).abs();
        let (eps, vt, q) = (11.7 * 8.854e-14, 0.02585, 1.602e-19);
        let debye = (eps * vt / (q * doping)).sqrt();
        let widest = (2.67e10 * doping.powf(-0.875)).min((2.0 * 100.0 / vt).sqrt() * debye);
        (0..).map(move |k| (2.0 * f64::from(k) * debye, debye)).take_while(move |(x, _)| *x < widest)
    }
}

/// A stack of layers between two contacts, uniform across: a capacitor, a
/// diode, a resistor. Its currents are per cm^2.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stack {
    pub layers: Vec<Layer>,
    /// The names of the contacts on the first and under the last layer. A
    /// contact on an insulator is a gate.
    #[serde(default = "top_name")]
    pub top: String,
    #[serde(default = "bottom_name")]
    pub bottom: String,
    /// The work function of a gate above the electron affinity of silicon
    /// (V): 0 for n+ polysilicon.
    #[serde(default)]
    pub gate_barrier: f64,
    #[serde(default = "growth")]
    pub growth: f64,
}

fn top_name() -> String {
    "top".into()
}
fn bottom_name() -> String {
    "bottom".into()
}
fn growth() -> f64 {
    1.2
}

impl Stack {
    pub fn build(&self) -> Result<Device> {
        if self.layers.is_empty() {
            bail!("a stack needs at least one layer");
        }
        let mut cells_of_layer = vec![];
        let mut y = vec![0.0];
        let mut top = 0.0;
        for (k, l) in self.layers.iter().enumerate() {
            if !(l.thickness > 0.0) {
                bail!("a layer of thickness {} cm", l.thickness);
            }
            let cell = match l.material.as_str() {
                "silicon" | "si" => Cell::Silicon,
                "oxide" | "sio2" => Cell::Insulator(l.permittivity.unwrap_or(3.9)),
                "insulator" => Cell::Insulator(l.permittivity.ok_or_else(|| anyhow::anyhow!("an insulator layer needs its permittivity"))?),
                other => bail!("layer material {other:?}: use silicon, oxide or insulator"),
            };
            let h = l.spacing.unwrap_or((l.thickness / 50.0).min(1e-7));
            let hmax = l.max_spacing.unwrap_or(l.thickness / 10.0);
            let mut fine = vec![(top, h), (top + l.thickness, h)];
            if l.max_spacing.is_none() {
                for (face, side, into) in [(top, k.checked_sub(1), 1.0), (top + l.thickness, Some(k + 1), -1.0)] {
                    if side.and_then(|k| self.layers.get(k)).is_some_and(|next| l.junction_with(next)) {
                        fine.extend(l.depletion_grid().take_while(|(x, _)| *x < l.thickness).map(|(x, h)| (face + into * x, h)));
                    }
                }
            }
            let lines = graded(&[top, top + l.thickness], &fine, self.growth, hmax);
            for line in &lines[1..] {
                y.push(*line);
                cells_of_layer.push((cell, l.donors, l.acceptors));
            }
            top += l.thickness;
        }
        let ny = y.len();
        let x = vec![0.0, 1.0];
        let cells: Vec<Cell> = cells_of_layer.iter().map(|c| c.0).collect();
        // the doping of a grid point is that of the silicon it touches (at a junction: the layer below)
        let doping = |iy: usize| {
            let below = (iy < ny - 1).then(|| cells_of_layer[iy]).filter(|c| c.0 == Cell::Silicon);
            let above = (iy > 0).then(|| cells_of_layer[iy - 1]).filter(|c| c.0 == Cell::Silicon);
            below.or(above).map_or((0.0, 0.0), |c| (c.1, c.2))
        };
        let (mut donors, mut acceptors) = (vec![0.0; 2 * ny], vec![0.0; 2 * ny]);
        for iy in 0..ny {
            let (d, a) = doping(iy);
            for ix in 0..2 {
                donors[ix + 2 * iy] = d;
                acceptors[ix + 2 * iy] = a;
            }
        }
        let barrier = |c: Cell| (c != Cell::Silicon).then_some(self.gate_barrier);
        let contacts = vec![
            Contact { name: self.top.clone(), nodes: vec![0, 1], barrier: barrier(cells[0]) },
            Contact { name: self.bottom.clone(), nodes: vec![2 * (ny - 1), 2 * (ny - 1) + 1], barrier: barrier(cells[ny - 2]) },
        ];
        // A capacitor with one connected Si slab and one ohmic reservoir
        // is in equilibrium at every gate bias. Both quasi-Fermi levels
        // follow that reservoir throughout the slab.
        let ohmic: Vec<_> = contacts.iter().filter(|c| c.barrier.is_none()).collect();
        let one_slab = cells.split(|c| *c != Cell::Silicon).filter(|slab| !slab.is_empty()).count() == 1;
        let reference = if ohmic.len() == 1 && one_slab { [0, 1].map(|_| Some(ohmic[0].name.clone())) } else { [None, None] };
        Ok(Device { x, y, z:vec![], cells, donors, acceptors, contacts, reference, width: 1.0 })
    }
}

/// Additional subdivisions of original mesh intervals intersecting a
/// surface region. Lateral position and silicon depth are in cm.
#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SurfaceWindow {
    pub x:[f64;2], pub depth:f64, pub divisions:usize,
}

// A single region is convenient for one peak. Accept several regions
// when retaining the surrounding mesh and halving only the peak again.
fn surface_windows<'de,D:serde::Deserializer<'de>>(d:D) -> Result<Vec<SurfaceWindow>,D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {One(SurfaceWindow),Many(Vec<SurfaceWindow>)}
    Ok(match Option::<Input>::deserialize(d)? {
        None=>vec![],Some(Input::One(w))=>vec![w],Some(Input::Many(ws))=>ws,
    })
}

/// A planar bulk MOSFET: source and drain wells in a doped substrate, a
/// gate on an oxide over the channel between them.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mosfet {
    /// `n` or `p`: the carriers of the channel.
    #[serde(rename = "polarity", alias = "channel")]
    pub channel: String,
    /// The distance between the two junctions at the surface.
    pub gate_length: f64,
    pub oxide_thickness: f64,
    pub oxide_permittivity: f64,
    /// The doping of the substrate (of the kind opposite to the channel).
    pub substrate_doping: f64,
    /// Optional total surface channel doping and Gaussian 1/e depth, in cm.
    pub channel_doping: Option<f64>,
    pub implant_depth: f64,
    /// Excess body-type dopant concentration at each nominal junction and
    /// Gaussian 1/e widths along the surface and into silicon.
    pub pocket_doping: f64,
    pub pocket_reach: f64,
    pub pocket_depth: f64,
    /// The peak doping of the source and drain, and the depth at which it
    /// has fallen to the substrate's.
    pub well_doping: f64,
    pub junction_depth: f64,
    /// How far each well reaches sideways under the gate, as a part of its
    /// depth.
    pub lateral_spread: f64,
    /// The length of the source and drain regions beside the gate, and the
    /// gap between the gate and each contact on them.
    pub well_length: f64,
    pub spacer: f64,
    /// The gate reaches this far over each junction.
    pub overlap: f64,
    /// The depth of silicon simulated; the substrate contact is under it.
    pub depth: f64,
    /// The work function of the gate above the electron affinity of
    /// silicon (V). By default polysilicon doped like the wells: 0 for an
    /// n-channel, the gap of silicon for a p-channel.
    pub gate_barrier: Option<f64>,
    /// The width of the transistor: currents are for this width.
    pub width: f64,
    /// The grid: the spacing at the oxide interface and at the junctions,
    /// the growth from line to line, and the largest spacing as a part of
    /// the gate length.
    pub surface_spacing: f64,
    pub junction_spacing: f64,
    pub growth: f64,
    pub coarsest: f64,
    pub oxide_lines: usize,
    /// Split each graded cell into this many intervals along both axes.
    pub mesh_divisions: usize,
    /// Minimum subdivisions of graded intervals at the two gate overlaps
    /// and in the first two junction spacings of silicon below the oxide.
    pub overlap_divisions: usize,
    #[serde(default,skip_serializing_if="Vec::is_empty",deserialize_with="surface_windows")]
    pub mesh_window:Vec<SurfaceWindow>,
}

impl Default for Mosfet {
    fn default() -> Mosfet {
        Mosfet {
            channel: "n".into(),
            gate_length: 250e-7,
            oxide_thickness: 2.5e-7,
            oxide_permittivity: 3.9,
            substrate_doping: 5e17, channel_doping: None, implant_depth: 30e-7,
            pocket_doping: 0., pocket_reach: 25e-7, pocket_depth: 30e-7,
            well_doping: 1e20,
            junction_depth: 50e-7,
            lateral_spread: 0.7,
            well_length: 80e-7,
            spacer: 15e-7,
            overlap: 10e-7,
            depth: 300e-7,
            gate_barrier: None,
            width: 1e-4,
            surface_spacing: 1e-8,
            junction_spacing: 1e-7,
            growth: 1.25,
            coarsest: 0.05,
            oxide_lines: 4,
            mesh_divisions: 1, overlap_divisions:1,mesh_window:vec![],
        }
    }
}

/// A fully depleted film on a buried oxide. The nested MOSFET supplies the
/// lateral mask, doping and front oxide. Both work functions default to midgap.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Soi {
    pub film_thickness: f64,
    pub buried_oxide: f64,
    pub back_barrier: Option<f64>,
    pub mosfet: Mosfet,
}

impl Default for Soi {
    fn default() -> Self {
        Self { film_thickness: 7e-7, buried_oxide: 25e-7, back_barrier: None, mosfet: Mosfet::default() }
    }
}

impl Soi {
    pub fn build(&self, gap: f64) -> Result<Device> {
        if !self.film_thickness.is_finite() || !self.buried_oxide.is_finite() || self.film_thickness <= 0.0 || self.buried_oxide <= 0.0 {
            bail!("film and buried oxide thickness must be positive and finite");
        }
        self.mosfet.build_section(gap,Some(self),None)
    }
}

impl Mosfet {
    pub fn build(&self, gap: f64) -> Result<Device> { self.build_section(gap,None,None) }

    fn build_section(&self, gap: f64, soi: Option<&Soi>, trench_depth:Option<f64>) -> Result<Device> {
        let n_channel = match self.channel.as_str() {
            "n" => true,
            "p" => false,
            other => bail!("channel {other:?}: use n or p"),
        };
        let surface_doping=self.channel_doping.unwrap_or(self.substrate_doping);
        if self.channel_doping.is_some() && !(surface_doping>0. && surface_doping<self.well_doping && self.implant_depth>0. && self.implant_depth.is_finite()) {
            bail!("channel doping must lie between zero and the well doping and the implant depth must be positive");
        }
        if !(self.pocket_doping.is_finite() && self.pocket_doping >= 0. && self.pocket_reach.is_finite() && self.pocket_reach > 0. && self.pocket_depth.is_finite() && self.pocket_depth > 0.) {
            bail!("pocket concentration must be finite and nonnegative and both widths positive and finite");
        }
        if self.overlap + self.spacer >= self.well_length {
            bail!("the wells ({} cm) are shorter than the overlap of the gate plus the spacer", self.well_length);
        }
        if (soi.is_none() && self.junction_depth >= self.depth) || self.well_doping <= self.substrate_doping {
            bail!("the wells must be shallower than the silicon and doped above the substrate");
        }
        let (lw, lg) = (self.well_length, self.gate_length);
        let total = 2.0 * lw + lg;
        let (gate0, gate1) = (lw - self.overlap, lw + lg + self.overlap);
        let (source_end, drain_start) = (gate0 - self.spacer, gate1 + self.spacer);
        let divisions=self.mesh_divisions;
        if divisions==0 || self.overlap_divisions==0 { bail!("mesh_divisions and overlap_divisions must be positive"); }
        let windows=&self.mesh_window;
        for w in windows {
            if !(w.x[0]>=0. && w.x[0]<w.x[1] && w.x[1]<=total && w.depth>0. && w.depth.is_finite() && w.divisions>0) {
                bail!("mesh_window needs an x interval inside the device, a positive depth and positive divisions");
            }
        }
        let refine=|lines:Vec<f64>,counts:&dyn Fn(f64,f64)->(bool,usize)| -> Result<Vec<f64>> {
            if divisions==1 && self.overlap_divisions==1 && windows.is_empty() {return Ok(lines);}
            let mut out=Vec::new();
            for w in lines.windows(2) {
                let (overlap,local)=counts(w[0],w[1]);
                let mut count=divisions.max(local);
                if overlap {count=count.max(self.overlap_divisions);}
                out.try_reserve(count)?;
                for i in 0..count {out.push(w[0]+(w[1]-w[0])*(i as f64/count as f64));}
            }
            out.push(*lines.last().unwrap());
            Ok(out)
        };
        let hj = self.junction_spacing;
        let x = graded(&[0.0, source_end, gate0, lw, lw + lg, gate1, drain_start, total], &[(gate0, hj), (lw, hj), (lw + lg, hj), (gate1, hj)], self.growth, self.coarsest * lg);
        let silicon = if let Some(s) = soi {
            graded(&[0.0,s.film_thickness],&[(0.0,self.surface_spacing),(s.film_thickness,self.surface_spacing)],self.growth,s.film_thickness/12.0)
        } else {
            let mut breaks=vec![0.,self.junction_depth,self.depth];
            if let Some(from)=trench_depth { breaks.push(from); breaks.sort_by(f64::total_cmp); breaks.dedup(); }
            graded(&breaks,&[(0.,self.surface_spacing),(self.junction_depth,2.*hj)],self.growth,self.depth/12.)
        };
        let x=refine(x,&|a,b|(b>gate0-hj && a<lw+hj || b>lw+lg-hj && a<gate1+hj,windows.iter().filter(|w|b>w.x[0] && a<w.x[1]).map(|w|w.divisions).max().unwrap_or(1)))?;
        let silicon=refine(silicon,&|a,_|(a<2.*hj,windows.iter().filter(|w|a<w.depth).map(|w|w.divisions).max().unwrap_or(1)))?;
        let no = self.oxide_lines.max(1).checked_mul(divisions).ok_or_else(|| anyhow::anyhow!("refined oxide size overflows"))?;
        let mut y: Vec<f64> = (0..no).map(|k| -self.oxide_thickness * (no - k) as f64 / no as f64).collect();
        y.extend(&silicon);
        let film_end = y.len()-1;
        if let Some(s) = soi {
            let box_grid = graded(&[s.film_thickness,s.film_thickness+s.buried_oxide],&[(s.film_thickness,hj)],self.growth,s.buried_oxide/4.0);
            y.extend(&refine(box_grid,&|_,_|(false,1))?[1..]);
        }
        let (nx, ny) = (x.len(), y.len());
        let mut cells = vec![Cell::Silicon; (nx - 1) * (ny - 1)];
        cells[film_end*(nx-1)..].fill(Cell::Insulator(3.9));
        for iy in 0..no {
            for ix in 0..nx - 1 {
                let mid = 0.5 * (x[ix] + x[ix + 1]);
                cells[ix + (nx - 1) * iy] = if mid > gate0 && mid < gate1 { Cell::Insulator(self.oxide_permittivity) } else { Cell::Void };
            }
        }
        // each well: flat to its edge, then a Gaussian that meets the substrate doping at the junction
        let sy = self.junction_depth / (self.well_doping / self.substrate_doping).ln().sqrt();
        let sx = self.lateral_spread * if self.channel_doping.is_some() { self.junction_depth / (self.well_doping/surface_doping).ln().sqrt() } else { sy };
        let reach = self.lateral_spread * self.junction_depth;
        let well = |px: f64, py: f64| {
            let fall = |d: f64, s: f64| (-(d / s).powi(2)).exp();
            let source = fall((px - (lw - reach)).max(0.0), sx);
            let drain = fall(((lw + lg + reach) - px).max(0.0), sx);
            self.well_doping * source.max(drain) * fall(py.max(0.0), sy)
        };
        let (mut wells, mut substrate) = (vec![0.0; nx * ny], vec![0.0; nx * ny]);
        let pockets: Vec<_> = x.iter().map(|px| {
            let from = |junction: f64| (-((px-junction)/self.pocket_reach).powi(2)).exp();
            self.pocket_doping * (from(lw) + from(lw+lg))
        }).collect();
        for iy in no..=film_end {
            let depth_factor = (-(y[iy]/self.pocket_depth).powi(2)).exp();
            let doping=self.channel_doping.map_or(self.substrate_doping,|peak|
                self.substrate_doping+(peak-self.substrate_doping)*(-(y[iy]/self.implant_depth).powi(2)).exp());
            for ix in 0..nx {
                wells[ix + nx * iy] = well(x[ix], y[iy]);
                substrate[ix + nx * iy] = doping + pockets[ix]*depth_factor;
            }
        }
        let (donors, acceptors) = if n_channel { (wells, substrate) } else { (substrate, wells) };
        let surface = |from: f64, to: f64| (0..nx).filter(|ix| x[*ix] >= from - 1e-12 && x[*ix] <= to + 1e-12).map(|ix| ix + nx * no).collect::<Vec<_>>();
        let gate = (0..nx).filter(|ix| x[*ix] >= gate0 - 1e-12 && x[*ix] <= gate1 + 1e-12).collect::<Vec<_>>();
        let contacts = vec![
            Contact { name: "source".into(), nodes: surface(0.0, source_end), barrier: None },
            Contact { name: "drain".into(), nodes: surface(drain_start, total), barrier: None },
            Contact { name: "gate".into(), nodes: gate, barrier: Some(self.gate_barrier.unwrap_or(if soi.is_some() { gap/2.0 } else if n_channel { 0.0 } else { gap })) },
            Contact { name: if soi.is_some() { "back" } else { "body" }.into(), nodes: (0..nx).map(|ix| ix + nx * (ny - 1)).collect(), barrier: soi.map(|s| s.back_barrier.unwrap_or(gap/2.0)) },
        ];
        // the carriers of the substrate are not solved: they follow the substrate contact
        let body = Some(if soi.is_some() { "source" } else { "body" }.to_string());
        let reference = if n_channel { [None, body] } else { [body, None] };
        Ok(Device { x, y, z:vec![], cells, donors, acceptors, contacts, reference, width: self.width })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pockets_add_body_dopants_at_both_junctions_of_either_polarity() {
        for channel in ["n","p"] {
            let m = Mosfet { channel: channel.into(), pocket_doping: 8e17, ..Mosfet::default() };
            let dev = m.build(1.12).unwrap();
            let body = if channel == "n" { &dev.acceptors } else { &dev.donors };
            for (ix,&x) in dev.x.iter().enumerate() {
                for (iy,&y) in dev.y.iter().enumerate().filter(|(_,y)| **y >= 0.) {
                    let extra: f64 = [m.well_length, m.well_length+m.gate_length].iter().map(|edge|
                        m.pocket_doping * (-((x-edge)/m.pocket_reach).powi(2) - (y/m.pocket_depth).powi(2)).exp()).sum();
                    assert!((body[iy*dev.x.len()+ix]-m.substrate_doping-extra).abs() < 1e-14*m.pocket_doping);
                }
            }
        }
    }

    #[test]
    fn graded_lines_pass_through_their_breaks() {
        let x = graded(&[0.0, 1.0, 3.0], &[(1.0, 0.01)], 1.3, 0.5);
        assert!(x.contains(&1.0) && *x.last().unwrap() == 3.0 && x.windows(2).all(|w| w[1] > w[0]));
        let at = x.iter().position(|v| *v == 1.0).unwrap();
        assert!((x[at + 1] - 1.0) < 0.02 && x.windows(2).all(|w| w[1] - w[0] <= 0.5 + 1e-12));
    }

    #[test]
    fn the_boxes_of_a_stack_fill_it() {
        let s = Stack { layers: vec![Layer { material: "oxide".into(), thickness: 2e-7, permittivity: None, donors: 0.0, acceptors: 0.0, spacing: None, max_spacing: None }, Layer { material: "silicon".into(), thickness: 1e-5, permittivity: None, donors: 0.0, acceptors: 1e17, spacing: None, max_spacing: None }], top: "gate".into(), bottom: "body".into(), gate_barrier: 0.0, growth: 1.2 };
        let d = s.build().unwrap();
        let g = d.geometry(11.7 * EPS0);
        assert!((g.area.iter().sum::<f64>() - 1e-5).abs() < 1e-17);
        assert!(d.contacts[0].barrier.is_some() && d.contacts[1].barrier.is_none());
        // the oxide in series: its capacitance per area
        let series: f64 = g.edges.iter().filter(|e| e.c_semi == 0.0 && d.y[e.b / 2] <= 2e-7 + 1e-15 && e.b - e.a == 2 && e.a % 2 == 0).map(|e| 1.0 / e.c_eps).sum();
        assert!((1.0 / series / (3.9 * EPS0 / 2e-7) - 0.5).abs() < 1e-9, "{}", 1.0 / series);
    }

    #[test]
    fn a_mosfet_has_its_four_contacts() {
        let d = Mosfet::default().build(1.12).unwrap();
        assert_eq!(d.contacts.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["source", "drain", "gate", "body"]);
        assert!(d.contacts.iter().all(|c| !c.nodes.is_empty()));
        let g = d.geometry(11.7 * EPS0);
        // the junction at the surface is where the gate length says
        let (nx, no) = (d.nx(), Mosfet::default().oxide_lines);
        let row = |ix: usize| ix + nx * no;
        let first_p = (0..nx).find(|ix| d.donors[row(*ix)] < d.acceptors[row(*ix)]).unwrap();
        assert!((d.x[first_p] - 80e-7).abs() < 2.5e-7, "{}", d.x[first_p]);
        assert!(d.nodes() < 12_000 && g.exists.iter().filter(|e| **e).count() > 1000, "{} nodes", d.nodes());
    }
}

mod dot;
pub use dot::{Island,QuantumDot,Reservoir};
