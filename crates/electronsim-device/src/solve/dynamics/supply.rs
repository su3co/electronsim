//! The charge an ohmic contact supplies.
//!
//! To first order in frequency the current of contact `i` is its DC change
//! plus `jω C_ij`, with
//!
//! `C_ij = D_i x_j + Σ w_i δq(x_j)`.
//!
//! `x_j` is the static response of the device to the voltage of contact `j`,
//! `D_i x_j` the charge on the metal by Gauss's law, `δq` the change of the
//! carriers and ionised states of a box, and `w_i` the share of it that came
//! through contact `i`: the direct current that a unit current injected into
//! the box sends there. The shares are the adjoint of the static solution.
//! Those of all ohmic contacts add to one in every box, so the matrix
//! conserves charge. At equilibrium a share is the response of the
//! quasi-Fermi potential to the voltage of the contact (reciprocity). Along
//! a uniform channel it is the linear partition of Ward and Dutton (IEEE J.
//! Solid-State Circuits 13, 703, 1978).
use super::*;
use crate::quantum::Gradient;

impl Simulation {
    /// By contact, the share of every unknown carrier. Empty for a gate.
    pub(in crate::solve) fn supply_shares(&mut self, gradients:&[Gradient]) -> Result<Vec<Vec<f64>>> {
        let n=self.coupled.pattern.n;
        let mut shares=vec![vec![];self.bias.len()];
        let ohmic:Vec<_>=(0..shares.len()).filter(|&k|self.device.contacts[k].barrier.is_none()).collect();
        // A carrier that is not solved follows its reference contact.
        if ohmic.is_empty() || !self.solved.contains(&true) {return Ok(shares);}
        let net=self.static_network(gradients);
        let mut lift=vec![NONE;n];
        for (k,region) in self.region.iter().enumerate() {
            for &i in region {
                let majority=usize::from(self.device.donors[i]<self.device.acceptors[i]);
                let r=self.columns[i][majority+1];
                if r<n {lift[r]=k;}
            }
        }
        lift.extend(0..shares.len());
        lift.push(NONE);
        let mut matrix=Stamps::new(n,!self.device.z.is_empty());
        matrix.groups=self.coupled.groups.clone();
        for (k,share) in ohmic.iter().zip(net.shares(&lift,&ohmic,&mut matrix)?) {shares[*k]=share;}
        self.coupled.profile.add(&matrix.profile);
        Ok(shares)
    }

    // The transport equations in amperes with Poisson's equation beside them.
    pub(super) fn static_network(&mut self,gradients:&[Gradient]) -> ac::Network {
        let solution=self.state.phi.clone();
        self.hold_equilibrium();
        self.refresh_mobility();
        // At zero frequency the AC network keeps its transport alone.
        let mut net=self.ac_network(&self.populations(),Complex::default(),Default::default());
        self.subband_transport(gradients,&mut net);
        self.poisson_rows(gradients,&mut net);
        self.state.phi=solution;
        self.refresh_mobility();
        net
    }

    // Poisson's equation of each node, in volts, as a current to the ground
    // terminal. Its weight in the adjoint of a biased device is a current
    // per volt, of order one in units of the largest drift term. Without a
    // drift current no potential changes a current and the weight is zero.
    fn poisson_rows(&self,gradients:&[Gradient],net:&mut ac::Network) {
        let ground=self.coupled.pattern.n+self.bias.len();
        let potentials=self.poisson.pattern.n;
        let Some(unit)=net.largest(|col|col<potentials) else {return};
        let scale=|i:usize|unit-self.diagonal[i].ln();
        for e in &self.geometry.edges {
            for (i,j) in [(e.a,e.b),(e.b,e.a)] {
                let (r,far)=(self.psi_index[i],self.columns[j][0]);
                if r!=NONE {net.add(r,ground,r,far,Complex::from(1.),scale(i)+e.c_eps.ln());}
            }
        }
        // A charge below the rounding of its row does not change the
        // potential. It can belong to carriers that no contact exchanges,
        // whose weight would be the inverse of a vanishing leakage.
        let felt=|i:usize,slope:f64|Q*slope.abs()>f64::EPSILON*self.diagonal[i];
        for i in (0..self.device.nodes()).filter(|&i|self.geometry.semi[i] && self.psi_index[i]!=NONE) {
            let r=self.psi_index[i];
            let charge=self.box_charge(i,self.state.psi[i]);
            for c in (0..2).filter(|&c|felt(i,charge.d[c+1])) {
                net.add(r,ground,r,self.columns[i][c+1],Complex::from(charge.d[c+1]),scale(i)+Q.ln());
            }
        }
        for g in gradients.iter().filter(|g|self.psi_index[g.node]!=NONE) {
            let r=self.psi_index[g.node];
            let slope=self.subband_charge(g);
            for &(col,v) in g.columns.iter().filter(|(_,v)|felt(g.node,slope*v)) {
                net.add(r,ground,r,col,Complex::from(slope*v),scale(g.node)+Q.ln());
            }
        }
    }

    // Derivative of the charge of a box (elementary charges per unit depth)
    // to the shift of the subbands of one carrier.
    fn subband_charge(&self,g:&Gradient) -> f64 {
        let (i,c,m)=(g.node,g.carrier,&self.material);
        let energy=if c==0 {self.state.psi[i]-self.state.phi[c][i]} else {self.state.phi[c][i]-self.state.psi[i]-m.gap};
        let (l,d,_)=m.all[c].eval((energy-self.shift[i][c])/m.vt);
        let slope=(l+m.ln_states[c]).exp()*d/m.vt*self.geometry.area[i];
        if c==0 {slope} else {-slope}
    }

    // The currents of a biased device also follow the shift of the subbands,
    // and with it the potentials of the whole normal line. The five colors
    // of `stamp_subbands` leave at most one shifted end on an edge.
    fn subband_transport(&mut self,gradients:&[Gradient],net:&mut ac::Network) {
        let nx=self.device.nx();
        let h=(0.002*self.material.vt).min(2e-6);
        let unit=(Q*self.device.width).ln();
        let edges:Vec<_>=self.geometry.edges.iter().filter(|e|e.c_semi>0.).copied().collect();
        let saved=self.shift.clone();
        for (c,sign) in [(0,-1.),(1,1.)] {
            if !self.solved[c] {continue;}
            for color in 0..5 {
                let mut at=vec![None;self.device.nodes()];
                for g in gradients.iter().filter(|g|g.carrier==c && (g.node%nx+2*(g.node/nx))%5==color) {at[g.node]=Some(g);}
                if at.iter().all(|g|g.is_none()) {continue;}
                let [plus,minus]=[h,-h].map(|h| {
                    for g in at.iter().flatten() {self.shift[g.node][c]=saved[g.node][c]+h;}
                    self.refresh_mobility();
                    let flux:Vec<_>=edges.iter().map(|e| {let (ln,m)=self.edge_flux::<0>(c,e);(ln.v,m.v)}).collect();
                    let lost:Vec<_>=at.iter().flatten().map(|g| if self.recombines() && self.phi_index[g.node]!=NONE {
                        let (ln,m)=self.recombination(g.node);(ln.v,m.v)} else {(0.,0.)}).collect();
                    (flux,lost)
                });
                let slope=|a:(f64,f64),b:(f64,f64)| {
                    let top=a.0.max(b.0);
                    (((a.0-top).exp()*a.1-(b.0-top).exp()*b.1)/(2.*h),top+unit)
                };
                for (e,(&a,&b)) in edges.iter().zip(plus.0.iter().zip(&minus.0)) {
                    let Some(g)=at[e.a].or(at[e.b]) else {continue};
                    let (d,scale)=slope(a,b);
                    let (fa,fb)=(self.columns[e.a][c+1],self.columns[e.b][c+1]);
                    for &(col,v) in &g.columns {net.add(fa,fb,col,self.columns[g.node][0],Complex::from(sign*d*v),scale);}
                }
                for (g,(&a,&b)) in at.iter().flatten().zip(plus.1.iter().zip(&minus.1)) {
                    let (d,scale)=slope(a,b);
                    let cols=self.columns[g.node];
                    for &(col,v) in &g.columns {net.add(cols[1],cols[2],col,cols[0],Complex::from(-d*v),scale);}
                }
                for g in at.iter().flatten() {self.shift[g.node][c]=saved[g.node][c];}
            }
        }
    }

    /// The charge every ohmic contact supplies to the boxes of a response,
    /// in contact order (zero for a gate). Not a number where the shares do
    /// not place the charge: the exchange of some of it is so slow (dopants
    /// frozen out in a biased device, a floating body) that no digit of the
    /// limit at zero frequency is left.
    pub(in crate::solve) fn supplied_charges(&self,shares:&[Vec<f64>],gradients:&[Gradient],x:Tangent) -> Vec<f64> {
        let n=self.coupled.pattern.n;
        let unit=Q*self.device.width;
        let mut sum=vec![0.;shares.len()];
        let ohmic:Vec<_>=(0..sum.len()).filter(|&k|self.device.contacts[k].barrier.is_none()).collect();
        let (mut moved,mut unplaced)=(0.,0.);
        let mut share=|col:usize,charge:f64| {
            let mut whole=0.;
            for &k in &ohmic {
                let part=if col<n {shares[k][col]} else {f64::from(u8::from(col==n+k))};
                whole+=part;
                sum[k]+=unit*charge*part;
            }
            moved+=charge.abs();
            unplaced+=(charge*(1.-whole)).abs();
        };
        for i in (0..self.device.nodes()).filter(|&i|self.phi_index[i]!=NONE) {
            let charge=self.box_charge(i,self.state.psi[i]);
            let cols=self.columns[i];
            for col in [1,2] {share(cols[col],charge.d[col]*x.drop(cols[col],cols[0]));}
        }
        for g in gradients.iter().filter(|g|self.phi_index[g.node]!=NONE) {
            let cols=self.columns[g.node];
            let shift:f64=g.columns.iter().map(|&(col,v)|v*x.drop(col,cols[0])).sum();
            share(cols[g.carrier+1],self.subband_charge(g)*shift);
        }
        if unplaced.is_nan() || unplaced>1e-6*moved {for k in ohmic {sum[k]=f64::NAN;}}
        sum
    }
}
