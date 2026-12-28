//! Linearized electrical KCL, with the Poisson equation multiplied by
//! jω and each continuity row in amperes. All stamps act on voltage
//! differences. In particular a conducting island with a very small
//! leakage retains its constant-voltage null mode in the residual.
use super::*;
use electronsim_core::kept::on_own_threads;
use rayon::prelude::*;

pub(super) struct Term {
    rows:[usize;2], cols:[usize;2], unit:Complex, log:f64,
}

pub(super) struct Network {
    terms:Vec<Term>, internal:usize, terminals:usize,
}

pub(super) struct Fields {
    values:Vec<Vec<Complex>>, low:Vec<Vec<Complex>>, lift:Vec<usize>,
}
impl Fields {
    pub fn voltage(&self,k:usize) -> (&[Complex],&[usize]) {(&self.values[k],&self.lift)}

    pub fn drop(&self,k:usize,a:usize,b:usize) -> Complex {
        let (hi,lo)=Self::difference(&self.values[k],&self.low[k],&self.lift,k,[a,b]);
        hi+lo
    }
    fn difference(x:&[Complex],low:&[Complex],lift:&[usize],k:usize,[a,b]:[usize;2]) -> (Complex,Complex) {
        let base=f64::from(i32::from(lift[a]==k)-i32::from(lift[b]==k));
        let va=x.get(a).copied().unwrap_or_default();
        let vb=x.get(b).copied().unwrap_or_default();
        let tail=low.get(a).copied().unwrap_or_default()-low.get(b).copied().unwrap_or_default();
        let (v,e)=two_sum(va.re,-vb.re);
        let (v,f)=two_sum(v,base);
        let (re,er)=two_sum(v,e+f+tail.re);
        let (v,e)=two_sum(va.im,-vb.im);
        let (im,ei)=two_sum(v,e+tail.im);
        (Complex::new(re,im),Complex::new(er,ei))
    }
}

// The part lost by a rounded addition. Keep it across corrections so
// two nearly equipotential nodes retain their small physical difference.
fn two_sum(a:f64,b:f64) -> (f64,f64) {
    let s=a+b;
    let bp=s-a;
    (s,(a-(s-bp))+(b-bp))
}

type Symbolic=Option<(Vec<(u32,u32)>,General<Complex>)>;

impl Network {
    pub fn new(internal:usize,terminals:usize) -> Self {Self {terms:vec![],internal,terminals}}

    // Keep the logarithmic magnitude until the receiving row's scale is
    // known. Deeply depleted continuity equations can still be solved when
    // every one of their dimensional currents would underflow.
    pub fn add(&mut self,u:usize,v:usize,a:usize,b:usize,coef:Complex,log_scale:f64) {
        if u==v || a==b || coef==Complex::default() || log_scale==f64::NEG_INFINITY {return;}
        let mag=coef.norm();
        self.terms.push(Term {rows:[u,v],cols:[a,b],unit:coef/mag,log:mag.ln()+log_scale});
    }

    // Every equilibrium branch is reciprocal. A drift-current modulation
    // or a biased recombination derivative couples different branch ports.
    pub fn controlled(&self) -> bool {self.terms.iter().any(|t|t.rows!=t.cols)}

    pub fn solve(&self,lift:&[usize],units:&[f64],transpose:bool,symbolic:&mut Symbolic) -> Result<Fields> {
        let n=self.internal;
        let mut top=vec![f64::NEG_INFINITY;n];
        let ends=|t:&Term|if transpose {(t.cols,t.rows)} else {(t.rows,t.cols)};
        for t in &self.terms {
            let (rs,cs)=ends(t);
            for r in rs {if r<n {for c in cs {top[r]=top[r].max(t.log-units[c]);}}}
        }
        let mut pattern=Pattern::stencil(n);
        let mut values=vec![];
        // The same row-scaled stamps form the matrix and its residual.
        let mut rows=vec![Vec::new();n];
        for t in &self.terms {
            let (rs,cs)=ends(t);
            for (r,sign) in [(rs[0],1.),(rs[1],-1.)] {
                if r>=n {continue;}
                let v=t.unit*(sign*(t.log-top[r]).exp());
                rows[r].push((cs,v));
            }
            // Preserve the forward stencil order for both factorizations.
            // Pivoting the transposed matrix directly loses accuracy in
            // the low-frequency carrier response of a depleted channel.
            for (i,pr) in t.rows.into_iter().enumerate() {
                for (j,pc) in t.cols.into_iter().enumerate() {
                    if pr>=n || pc>=n {continue;}
                    let (r,c)=if transpose {(pc,pr)} else {(pr,pc)};
                    let slot=pattern.slot(pr,pc);
                    if slot==values.len() {values.push(Complex::default());}
                    let sign=if i==j {1.} else {-1.};
                    values[slot]+=t.unit*(sign*(t.log-top[r]-units[c]).exp());
                }
            }
        }
        let mut fields=Fields {values:vec![vec![Complex::default();n];self.terminals],low:vec![vec![Complex::default();n];self.terminals],lift:lift.to_vec()};
        if n==0 {return Ok(fields);}
        if symbolic.as_ref().is_none_or(|(entries,_)|*entries!=pattern.entries) {
            *symbolic=Some((pattern.entries.clone(),General::new(&pattern,false)?));
        }
        let lu=&mut symbolic.as_mut().unwrap().1;
        // At low frequency a biased adjoint can have Poisson and carrier
        // columns many orders apart even after each row has unit scale.
        // Equilibrate the assembled columns before numerical pivoting.
        let mut column=vec![0.0f64;n];
        let column_of=|&(r,c):&(u32,u32)|if transpose {r as usize} else {c as usize};
        for (c,v) in pattern.entries.iter().map(column_of).zip(&values) {column[c]=column[c].max(v.norm());}
        ensure!(column.iter().all(|s|*s>0. && s.is_finite()),"empty AC column");
        for (c,v) in pattern.entries.iter().map(column_of).zip(&mut values) {*v/=column[c];}
        drop(pattern);
        lu.factor_unchecked(&values).map_err(|_|anyhow::anyhow!("singular AC system"))?;
        drop(values);
        let max_corrections=if transpose && self.controlled() {16} else {5};
        // Each contact has its own right-hand side and residual. Share the
        // read-only factors so a single fine mesh can use the worker pool.
        let correct=|(k,(x,low)):(usize,(&mut Vec<Complex>,&mut Vec<Complex>))| -> Result<()> {
            // A rounded CSR diagonal can differ from the sum of its faces
            // by more than the entire leakage of a floating region. Use
            // the uncombined face currents for residual correction.
            let mut rhs=vec![Complex::default();n];
            for _ in 0..max_corrections {
                for (row,out) in rows.iter().zip(&mut rhs) {
                    let mut sum=Complex::default();
                    let mut err=Complex::default();
                    for &(cols,c) in row {
                        let (z,small)=Fields::difference(x,low,lift,k,cols);
                        err+=c*small;
                        let re=c.re*z.re;let im=c.re*z.im;
                        let a=two_sum(sum.re,re);let b=two_sum(sum.im,im);
                        let re2= -c.im*z.im;let im2=c.im*z.re;
                        let u=two_sum(a.0,re2);let v=two_sum(b.0,im2);
                        err.re+=a.1+u.1+c.re.mul_add(z.re,-re)+(-c.im).mul_add(z.im,-re2);
                        err.im+=b.1+v.1+c.re.mul_add(z.im,-im)+c.im.mul_add(z.re,-im2);
                        sum=Complex::new(u.0,v.0);
                    }
                    *out= -(sum+err);
                }
                lu.solve(&mut rhs,transpose);
                let mut settled=true;
                for (row_index,(((v,tail),&step),&s)) in x.iter_mut().zip(low.iter_mut()).zip(&rhs).zip(&column).enumerate() {
                    let dv=(step/s)*(-units[row_index]).exp();
                    let (re,er)=two_sum(v.re,tail.re+dv.re);
                    let (im,ei)=two_sum(v.im,tail.im+dv.im);
                    *v=Complex::new(re,im);
                    *tail=Complex::new(er,ei);
                    settled &= dv.re.abs()<=8.*f64::EPSILON*v.re.abs() && dv.im.abs()<=8.*f64::EPSILON*v.im.abs();
                }
                if settled {break;}
            }
            ensure!(x.iter().all(|v|v.is_finite()),"nonfinite AC field");
            Ok(())
        };
        on_own_threads(|| fields.values.par_iter_mut().zip(&mut fields.low).enumerate().try_for_each(correct))?;
        Ok(fields)
    }

    /// The largest logarithmic magnitude of the terms that sense a column.
    pub fn largest(&self,column:impl Fn(usize)->bool) -> Option<f64> {
        self.terms.iter().filter(|t|t.cols.into_iter().any(&column)).map(|t|t.log).reduce(f64::max)
    }

    /// The part of a static current that reaches each of `contacts` when it
    /// is injected at an unknown: the real transpose of the network, with
    /// one volt at the contact, solved for departures from `lift` in the
    /// given empty matrix.
    pub fn shares(&self,lift:&[usize],contacts:&[usize],matrix:&mut Stamps) -> Result<Vec<Vec<f64>>> {
        let start=std::time::Instant::now();
        let n=self.internal;
        let mut top=vec![f64::NEG_INFINITY;n];
        for t in &self.terms {
            for c in t.cols {if c<n {top[c]=top[c].max(t.log);}}
        }
        let mut rows=vec![Vec::new();n];
        matrix.begin();
        for t in &self.terms {
            for (c,sign) in t.cols.into_iter().zip([t.unit.re,-t.unit.re]) {
                if c>=n {continue;}
                let v=sign*(t.log-top[c]).exp();
                rows[c].push((t.rows,v));
                for (r,v) in t.rows.into_iter().zip([v,-v]) {if r<n {matrix.add(c,r,v);}}
            }
        }
        // An equation without a term leaves its unknown at zero.
        for (c,top) in top.iter().enumerate() {if *top==f64::NEG_INFINITY {matrix.add(c,c,1.);}}
        matrix.record_assembly(start,true);
        matrix.factor()?;
        contacts.iter().map(|&k| {
            let (mut x,mut low)=(vec![0.0f64;n],vec![0.0f64;n]);
            // Correct with the uncombined branches, as for the fields above:
            // a rounded diagonal can hide the leakage of a floating region.
            for _ in 0..16 {
                let mut rhs:Vec<_>=rows.iter().map(|row| {
                    let (mut sum,mut err)=(0.,0.);
                    for &([a,b],v) in row {
                        let base=f64::from(i32::from(lift[a]==k)-i32::from(lift[b]==k));
                        let at=|x:&[f64],i:usize|x.get(i).copied().unwrap_or(0.);
                        let (d,e)=two_sum(at(&x,a),-at(&x,b));
                        let (d,f)=two_sum(d,base);
                        let (s,g)=two_sum(sum,v*d);
                        err+=g+v.mul_add(d,-v*d)+v*(e+f+at(&low,a)-at(&low,b));
                        sum=s;
                    }
                    -(sum+err)
                }).collect();
                matrix.backsolve(&mut rhs)?;
                for ((v,tail),step) in x.iter_mut().zip(&mut low).zip(&rhs) {(*v,*tail)=two_sum(*v,*tail+step);}
                if rhs.iter().all(|step|step.abs()<1e-9) {break;}
            }
            Ok(x.iter().zip(lift).map(|(x,&l)|x+f64::from(u8::from(l==k))).collect())
        }).collect()
    }

    pub fn admittance(&self,fields:&Fields) -> Vec<Vec<Complex>> {
        // Testing KCL against the receiving voltage field leaves only
        // boundary current. At equilibrium every resistive diagonal term
        // is a conductance times a squared quasi-Fermi voltage drop.
        let mut y=vec![vec![Complex::default();self.terminals];self.terminals];
        let mut drives=vec![Complex::default();self.terminals];
        let biased=self.controlled();
        for t in &self.terms {
            // Ordinary dimensional coefficients are representable. For an
            // extreme logarithmic scale, fold the two drops in before exp.
            let coef=(t.log.abs()<690.).then(||t.unit*t.log.exp());
            for (j,v) in drives.iter_mut().enumerate() {*v=fields.drop(j,t.cols[0],t.cols[1]);}
            for (k,row) in y.iter_mut().enumerate() {
                // At equilibrium use complex power for the tiny dissipative
                // part. Under bias, integrate current across the contact's
                // lifted region. KCL cancels its internal branches exactly,
                // including drift currents unrelated to a gate displacement.
                let test=if biased {
                    let [a,b]=t.rows;
                    Complex::from(f64::from(i32::from(fields.lift[a]==k)-i32::from(fields.lift[b]==k)))
                } else {fields.drop(k,t.rows[0],t.rows[1]).conj()};
                if test==Complex::default() {continue;}
                for (y,&drive) in row.iter_mut().zip(&drives) {
                    if let Some(c)=coef {*y+=c*(test*drive);}
                    else {
                        let (a,b)=(test.norm(),drive.norm());
                        if a>0. && b>0. {*y+=t.unit*(test/a)*(drive/b)*(t.log+a.ln()+b.ln()).exp();}
                    }
                }
            }
        }
        y
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_controlled_branch_has_the_expected_forward_and_adjoint_voltage() {
        // A stiff branch joins nodes 0 and 1. Its terminals are grounded
        // through 1 S on the left and driven through 2 S on the right.
        // A quadrature current into the left shunt senses the right shunt.
        let stiffness=1e12_f64;
        let gain=Complex::new(0.,3.);
        let mut net=Network::new(2,2);
        for (a,b,g) in [(0,2,1.),(1,3,2.),(0,1,stiffness)] {
            net.add(a,b,a,b,Complex::from(g),0.);
        }
        net.add(0,2,1,3,gain,0.);
        let denominator=3.+gain+2./stiffness;
        let lift=[1,1,0,1];
        let mut symbolic=None;
        for transpose in [false,true] {
            let units=if transpose {[-35.,0.,0.,0.]} else {[0.;4]};
            let fields=net.solve(&lift,&units,transpose,&mut symbolic).unwrap();
            let expected=if transpose {Complex::from(2.)} else {2.+gain};
            assert!((fields.drop(1,0,2)-expected/denominator).norm()<1e-10);
            // The differential voltage is twelve orders below the drive.
            assert!((fields.drop(1,1,0)*stiffness-2./denominator).norm()<1e-10);
        }
    }

    #[test]
    fn the_shares_of_the_contacts_give_the_derivative_of_the_direct_current() {
        // The adjoint of the static equations turns any change of the drive
        // into a contact current, dI_i/dV_j among them. Finite differences
        // of the solved currents test every derivative that enters a share.
        for (quantum,carriers,bias) in [(false,"n",[0.,0.4,0.8,0.]),(true,"n",[0.,0.4,0.8,0.]),(false,"np",[0.,0.4,0.8,-0.4])] {
            let spec:crate::spec::Spec=serde_json::from_value(serde_json::json!({"temperature":77.,"physics":{"quantum":quantum},
                "structure":{"mosfet":{"gate_length":4e-6}},"controls":{"carriers":carriers,"tolerance":1e-8},"bias":[]})).unwrap();
            let mut sim=crate::spec::simulation(&spec).unwrap();
            sim.solve(&bias).unwrap();
            let gradients=if quantum {crate::quantum::gradients(&sim.quantum_lines,&sim.material,&sim.state,&sim.columns).unwrap()} else {vec![]};
            let shares=sim.supply_shares(&gradients).unwrap();
            let net=sim.static_network(&gradients);
            let n=sim.coupled.pattern.n;
            let mut slope=[[0.;4];4];
            for t in &net.terms {
                for (i,share) in shares.iter().enumerate().filter(|(_,s)|!s.is_empty()) {
                    let at=|r:usize|if r<n {share[r]} else {f64::from(u8::from(r==n+i))};
                    let flow=t.unit.re*t.log.exp()*(at(t.rows[0])-if t.rows[1]==n+4 {0.} else {at(t.rows[1])});
                    for (j,out) in slope[i].iter_mut().enumerate() {
                        *out+=flow*f64::from(i32::from(t.cols[0]==n+j)-i32::from(t.cols[1]==n+j));
                    }
                }
            }
            for drive in [1,2] {
                let h=1e-4;
                let [plus,minus]=[h,-h].map(|h| {
                    let mut v=bias;
                    v[drive]+=h;
                    sim.solve(&v).unwrap();
                    sim.terminals().into_iter().map(|t|t.current).collect::<Vec<_>>()
                });
                for i in [0,1] {
                    let expected=(plus[i]-minus[i])/(2.*h);
                    println!("quantum {quantum}, {carriers}: dI{i}/dV{drive} {:e}, difference {expected:e}",slope[i][drive]);
                    assert!((slope[i][drive]-expected).abs()<1e-6*slope[1][2]);
                }
            }
        }
    }
}
