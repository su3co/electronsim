//! The batch solver on a GPU against the CPU: the same systems, the same
//! recorded factorisation. The tests run on the device named by
//! `ELECTRONSIM_WGPU_DEVICE` (`vulkan:0`, ...; `auto` takes the first GPU
//! with double precision) and pass without running when it is not set: a
//! test run must not take a GPU that someone else is using.

use electronsim_core::batch::{self, Cpu, Device, SmallSignal};
use electronsim_core::circuit::SweepKind;
use electronsim_core::engine::Engine;
use electronsim_core::parse::parse;
use electronsim_core::sparse::Lu;
use electronsim_wgpu::{Api, Gpu};

fn gpu() -> Option<Gpu> {
    let named = match std::env::var("ELECTRONSIM_WGPU_DEVICE") {
        Ok(s) => s,
        Err(_) => {
            eprintln!("ELECTRONSIM_WGPU_DEVICE is not set: skipping");
            return None;
        }
    };
    let (api, index) = if named == "auto" {
        match electronsim_wgpu::all_devices().iter().find(|d| d.kind != "CPU" && d.double) {
            Some(d) => (d.api, d.index),
            None => {
                eprintln!("no GPU with double precision: skipping");
                return None;
            }
        }
    } else {
        Api::parse(&named).unwrap_or_else(|| panic!("ELECTRONSIM_WGPU_DEVICE={named}: expected vulkan:N, metal:N or auto"))
    };
    let dev = Gpu::new(api, index).expect("opening the device");
    eprintln!("device: {}", dev.name());
    Some(dev)
}

/// An amplifier with a tuned load, and a ladder of `stages` RC sections behind it.
fn amplifier(stages: usize, spread: f64) -> String {
    let mut s = format!("amplifier\nVcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b {}\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\nL1 c n0 10u\nCl n0 0 1n\n.model qn npn (is=2e-15 bf={} vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)\n", 100e3 * spread, 150.0 * spread);
    for k in 0..stages {
        s += &format!("Rs{k} n{k} n{} {}\nCs{k} n{} 0 {}p\n", k + 1, 100.0 + 7.0 * (k % 5) as f64, k + 1, 2 + k % 3);
    }
    s + &format!("Rl n{stages} 0 10k\n")
}

/// The small-signal equations of a circuit, its engine and its sweep on the CPU.
fn equations(netlist: &str) -> (Engine, SmallSignal) {
    let mut e = Engine::new(parse(netlist).unwrap()).unwrap();
    let op = e.op().unwrap();
    let ss = e.small_signal(&op.x).expect("lumped elements only");
    (e, ss)
}

#[test]
fn a_sweep_on_the_gpu_equals_the_cpu() {
    let Some(dev) = gpu() else { return };
    let (mut e, ss) = equations(&amplifier(40, 1.0));
    let ac = e.ac(SweepKind::Dec, 25, 10.0, 1e9).unwrap();
    let omegas: Vec<f64> = ac.freqs.iter().map(|f| 2.0 * std::f64::consts::PI * f).collect();
    let pattern = e.solver.pattern.clone();
    let (lu, _) = Lu::analyze(&pattern, &ss.values(omegas[omegas.len() / 2]), &|i| format!("x{i}")).unwrap();
    let select: Vec<usize> = (0..e.n).collect();
    let got = batch::solve(&dev, &lu, &pattern, std::slice::from_ref(&ss), &omegas, &select).unwrap();
    let mut worst = 0.0f64;
    for (k, x) in ac.x.iter().enumerate() {
        let scale = x.iter().fold(0.0f64, |m, v| m.max(v.norm()));
        worst = worst.max(x.iter().zip(&got[0][k]).fold(0.0f64, |m, (a, b)| m.max((a - b).norm())) / scale);
    }
    eprintln!("{} frequencies of {} unknowns: the GPU differs from the CPU sweep by {worst:.1e}", omegas.len(), e.n);
    assert!(worst < 1e-9, "{worst}");
}

#[test]
fn a_batch_of_samples_equals_the_cpu_and_reports_failed_pivots() {
    let Some(dev) = gpu() else { return };
    // samples of one circuit with spread parameters, a few unknowns asked for
    let spreads: Vec<f64> = (0..37).map(|i| 0.8 + 0.01 * i as f64).collect();
    let mut samples = vec![];
    let mut first = None;
    for s in &spreads {
        let (e, ss) = equations(&amplifier(12, *s));
        samples.push(ss);
        first.get_or_insert(e);
    }
    let e = first.unwrap();
    let omegas: Vec<f64> = (0..53).map(|k| 2.0 * std::f64::consts::PI * 10f64.powf(1.0 + 8.0 * k as f64 / 52.0)).collect();
    let pattern = e.solver.pattern.clone();
    let (lu, _) = Lu::analyze(&pattern, &samples[0].values(omegas[20]), &|i| format!("x{i}")).unwrap();
    let select = vec![e.unknown("v(n12)").unwrap(), e.unknown("v(c)").unwrap(), e.unknown("i(vin)").unwrap()];
    // one sample whose recorded first pivot vanishes: the device must say so, not return numbers
    let mut odd = samples[5].clone();
    let p = lu.pslot[0] as usize;
    (odd.g[p], odd.c[p]) = (0.0, 0.0);
    samples[5] = odd;
    let cpu = Cpu.solve(&lu, &pattern, &samples, &omegas, &select).unwrap();
    let got = dev.solve(&lu, &pattern, &samples, &omegas, &select).unwrap();
    let mut worst = 0.0f64;
    for s in 0..samples.len() {
        for k in 0..omegas.len() {
            match (&cpu[s][k], &got[s][k]) {
                (Some(a), Some(b)) => {
                    let scale = a.iter().fold(0.0f64, |m, v| m.max(v.norm()));
                    worst = worst.max(a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).norm())) / scale);
                }
                (None, None) => assert_eq!(s, 5, "only the changed sample fails"),
                (a, b) => panic!("sample {s}, frequency {k}: the CPU has {}, the GPU {}", a.is_some(), b.is_some()),
            }
        }
    }
    assert!(got[5].iter().all(|x| x.is_none()));
    eprintln!("{} samples x {} frequencies: the GPU differs from the CPU batch by {worst:.1e}", samples.len(), omegas.len());
    assert!(worst < 1e-9, "{worst}");
}

#[test]
fn volume_patches_and_coarse_correction_solve_a_nonsymmetric_system() {
    use electronsim_core::sparse::Pattern;
    use electronsim_wgpu::volume::{VolumeDevice,VolumeMatrix};
    let Ok(mut name)=std::env::var("ELECTRONSIM_WGPU_DEVICE") else {return};
    if name=="auto" {
        let Some(d)=electronsim_wgpu::all_devices().into_iter().find(|d|d.double && d.kind!="CPU") else {return};
        name=d.id();
    }
    let first=VolumeDevice::open(&name).unwrap();
    let program=std::sync::Arc::downgrade(&first);
    drop(first);
    let dev=VolumeDevice::open(&name).unwrap();
    assert!(std::sync::Weak::ptr_eq(&program,&std::sync::Arc::downgrade(&dev)));
    // Span several workgroups, including a partial tile in every dot.
    let n=521;
    let mut p=Pattern::new(n);
    for i in 0..n {
        p.slot(i,i);
        if i>0 {p.slot(i,i-1);}
        if i+1<n {p.slot(i,i+1);}
        if i>=7 {p.slot(i,i-7);}
        if i>=29 {p.slot(i,i-29);}
    }
    let groups:Vec<_>=(0..n).map(|i|3*(i/17)+i%2).collect();
    for group in [None,Some(groups.as_slice())] {
        let m=VolumeMatrix::new(dev.clone(),&p,group).unwrap();
        let (resident,readback)=VolumeMatrix::planned_bytes(&dev,&p,group).unwrap();
        assert_eq!(resident,m.memory().values().sum::<u64>());
        assert_eq!(readback,8*n as u64+12);
        assert!(m.factor(&[]).is_err());
        assert!(m.solve(&mut [f64::NAN]).is_err());
        for diagonal in [3.8,4.7] {
            let a:Vec<_>=p.entries.iter().map(|&(r,c)|if r==c {diagonal} else if c>r {-1.2} else {-0.7}).collect();
            let x:Vec<_>=(0..n).map(|i|(i as f64*0.71).cos()).collect();
            let mut b=vec![0.;n];
            for (&(r,c),&v) in p.entries.iter().zip(&a){b[r as usize]+=v*x[c as usize];}
            if group.is_none() {
                let mut fused=b.clone();
                let before=m.fenced_submissions();
                assert_eq!(m.factor_solve_direct(&a,&mut fused).unwrap(),0);
                let fences=m.fenced_submissions()-before;
                assert!(fences>0);
                if std::env::var_os("ELECTRONSIM_VOLUME_TIMESTAMPS").is_none() {assert_eq!(fences,1);}
                assert!(fused.iter().zip(&x).all(|(v,w)|(v-w).abs()<1e-9));
                let singular=vec![0.;a.len()];
                assert!(m.factor_solve_direct(&singular,&mut fused).is_err());
                assert!(m.factor_solve_direct(&singular,&mut vec![0.;n]).is_err());
            }
            m.factor(&a).unwrap();
            let count=m.solve(&mut b).unwrap();
            assert_eq!(count>0,group.is_some());
            assert!(b.iter().zip(x).all(|(v,w)|(v-w).abs()<1e-9));
        }
        if group.is_none() {
            let batch=VolumeMatrix::with_rhs_capacity(dev.clone(),&p,None,2).unwrap();
            let a:Vec<_>=p.entries.iter().map(|&(r,c)|if r==c {4.7} else {-0.7}).collect();
            batch.factor(&a).unwrap();
            let x:Vec<_>=(0..n).map(|i|(i as f64*0.37).sin()).collect();
            let mut b=vec![0.;n];
            for (&(r,c),v) in p.entries.iter().zip(a) {b[r as usize]+=v*x[c as usize];}
            let mut loads=vec![b.clone(),b.iter().map(|v|1e-60*v).collect(),vec![0.;n]];
            assert_eq!(batch.solve_many(&mut loads).unwrap(),0);
            for (result,scale) in loads.iter().zip([1.,1e-60,0.]) {
                assert!(result.iter().zip(&x).all(|(a,b)|(a-scale*b).abs()<=1e-10*scale));
            }
        }
        assert!(m.factor(&vec![0.;p.len()]).is_err());
    }
    // Dense Schur complements span several 16x16 workgroups, including
    // partial right and bottom tiles. Lower and upper factors differ.
    let n=137;
    let mut dense=Pattern::new(n);
    let mut a=Vec::with_capacity(n*n);
    let x:Vec<_>=(0..n).map(|i|(0.17*i as f64).sin()).collect();
    let mut b=vec![0.;n];
    for r in 0..n {
        for (c,&xc) in x.iter().enumerate() {
            dense.slot(r,c);
            let value=if r==c {2.} else {((3*r+5*c)%13) as f64/1000.-0.005};
            a.push(value);
            b[r]+=value*xc;
        }
    }
    let m=VolumeMatrix::new(dev,&dense,None).unwrap();
    m.factor_solve_direct(&a,&mut b).unwrap();
    assert!(b.iter().zip(x).all(|(v,w)|(v-w).abs()<1e-11));
}
