//! Linearized electrical KCL, with the Poisson equation multiplied by
//! jω and each continuity row in amperes. All stamps act on voltage
//! differences. In particular a conducting island with a very small
//! leakage retains its constant-voltage null mode in the residual.
use super::*;

pub(super) struct Term {
    rows:[usize;2], cols:[usize;2], unit:Complex, log:f64,
}

pub(super) struct Network {
    terms:Vec<Term>, internal:usize, terminals:usize,
}

pub(super) struct Fields {
    values:Vec<Vec<Complex>>, lift:Vec<usize>,
}
impl Fields {
    pub fn voltage(&self,k:usize) -> (&[Complex],&[usize]) {(&self.values[k],&self.lift)}

    pub fn drop(&self,k:usize,a:usize,b:usize) -> Complex {
        Self::difference(&self.values[k],&self.lift,k,[a,b])
    }
    fn difference(x:&[Complex],lift:&[usize],k:usize,[a,b]:[usize;2]) -> Complex {
        let base=i32::from(lift[a]==k)-i32::from(lift[b]==k);
        (x.get(a).copied().unwrap_or_default()-x.get(b).copied().unwrap_or_default())+f64::from(base)
    }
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

    pub fn solve(&self,lift:&[usize],transpose:bool,symbolic:&mut Symbolic) -> Result<Fields> {
        let n=self.internal;
        let mut top=vec![f64::NEG_INFINITY;n];
        let ends=|t:&Term|if transpose {(t.cols,t.rows)} else {(t.rows,t.cols)};
        for t in &self.terms {
            for r in ends(t).0 {if r<n {top[r]=top[r].max(t.log);}}
        }
        let mut pattern=Pattern::new(n);
        let mut values=vec![];
        // The same row-scaled stamps form the matrix and its residual.
        let mut rows=vec![Vec::new();n];
        for t in &self.terms {
            let (rs,cs)=ends(t);
            for (r,sign) in [(rs[0],1.),(rs[1],-1.)] {
                if r>=n {continue;}
                let v=t.unit*(sign*(t.log-top[r]).exp());
                rows[r].push((cs,v));
                for (c,value) in [(cs[0],v),(cs[1],-v)] {
                    if c>=n {continue;}
                    let slot=pattern.slot(r,c);
                    if slot==values.len() {values.push(Complex::default());}
                    values[slot]+=value;
                }
            }
        }
        let mut fields=Fields {values:vec![vec![Complex::default();n];self.terminals],lift:lift.to_vec()};
        if n==0 {return Ok(fields);}
        if symbolic.as_ref().is_none_or(|(entries,_)|*entries!=pattern.entries) {
            *symbolic=Some((pattern.entries.clone(),General::new(&pattern,false)?));
        }
        let lu=&mut symbolic.as_mut().unwrap().1;
        lu.factor_unchecked(&values).map_err(|_|anyhow::anyhow!("singular AC system"))?;
        for (k,x) in fields.values.iter_mut().enumerate() {
            // A rounded CSR diagonal can differ from the sum of its faces
            // by more than the entire leakage of a floating region. Use
            // the uncombined face currents for residual correction.
            let mut rhs=vec![Complex::default();n];
            for _ in 0..5 {
                for (row,out) in rows.iter().zip(&mut rhs) {
                    *out= -row.iter().map(|&(cols,coef)|coef*Fields::difference(x,lift,k,cols)).sum::<Complex>();
                }
                lu.solve(&mut rhs,false);
                let mut settled=true;
                for (v,&dv) in x.iter_mut().zip(&rhs) {
                    *v+=dv;
                    settled &= dv.re.abs()<=8.*f64::EPSILON*v.re.abs() && dv.im.abs()<=8.*f64::EPSILON*v.im.abs();
                }
                if settled {break;}
            }
            ensure!(x.iter().all(|v|v.is_finite()),"nonfinite AC field");
        }
        Ok(fields)
    }

    pub fn admittance(&self,fields:&Fields) -> Vec<Vec<Complex>> {
        // Testing KCL against the receiving voltage field leaves only
        // boundary current. At equilibrium every resistive diagonal term
        // is a conductance times a squared quasi-Fermi voltage drop.
        let mut y=vec![vec![Complex::default();self.terminals];self.terminals];
        for t in &self.terms {
            let coef=t.unit*t.log.exp();
            for (k,row) in y.iter_mut().enumerate() {
                let test=fields.drop(k,t.rows[0],t.rows[1]).conj();
                for (j,y) in row.iter_mut().enumerate() {
                    *y+=coef*(test*fields.drop(j,t.cols[0],t.cols[1]));
                }
            }
        }
        y
    }

}
