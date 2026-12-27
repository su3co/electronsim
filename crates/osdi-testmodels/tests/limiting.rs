//! The operating point of circuits whose compiled models do not limit
//! their own voltages (no `$limit`), on the square-law transistor of this
//! crate.

use electronsim_core::parse::ParseOptions;
use electronsim_core::run::simulate;
use std::path::PathBuf;

/// The shared library of this crate, which cargo builds beside the tests.
fn library() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let name = format!("{}osdi_testmodels{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    for dir in [exe.parent().unwrap(), exe.parent().unwrap().parent().unwrap()] {
        if dir.join(&name).is_file() {
            return dir.join(&name);
        }
    }
    panic!("{name} is not beside {}", exe.display());
}

#[test]
fn a_long_line_of_inverters_without_limiting_has_its_operating_point() {
    // The square-law transistor carries no current below threshold: with the input low, every odd
    // output of a line of inverters is at the supply and every even one at ground. The model limits
    // none of its voltages, so a first Newton step taken whole puts the gates volts past the rails,
    // and each stage multiplies the error of the one before.
    for stages in [100, 400] {
        let mut net = String::from("line\n.model nmod es_mos type=1 vto=0.7 kp=110u lambda=0.04\n.model pmod es_mos type=-1 vto=-0.9 kp=45u lambda=0.05\nVdd vdd 0 5\nVin n0 0 0\n");
        for i in 0..stages {
            net += &format!("Np{i} n{o} n{i} vdd vdd pmod w=20u l=1u\nNn{i} n{o} n{i} 0 0 nmod w=10u l=1u\n", o = i + 1);
        }
        net += ".op\n";
        let opts = ParseOptions { osdi: vec![library()], ..Default::default() };
        let (tables, _) = simulate(&net, &[], &opts).unwrap_or_else(|e| panic!("{stages} stages: {e:#}"));
        for i in 1..=stages {
            let v = tables[0].signal(&format!("v(n{i})")).unwrap()[0];
            let rail = if i % 2 == 1 { 5.0 } else { 0.0 };
            assert!((v - rail).abs() < 1e-6, "{stages} stages: v(n{i}) = {v}");
        }
    }
}
