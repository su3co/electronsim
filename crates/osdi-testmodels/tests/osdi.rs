//! electronsim's OSDI loader, on the hand-written models of this crate.
//! The diode and the MOSFET keep to equations that a built-in device also
//! has, so every circuit of theirs is run twice: with the OSDI device and
//! with the built-in one. The resistor with a capacitor (`es_rc`) has what
//! published models and their compilers do at the edges of the interface;
//! its circuits have closed forms.

use electronsim_core::parse::ParseOptions;
use electronsim_core::run::{Table, simulate};
use std::path::PathBuf;

/// The shared library of this crate, which cargo builds beside the tests.
fn library() -> PathBuf {
    built("osdi_testmodels")
}

fn built(stem: &str) -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let name = format!("{}{stem}{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    for dir in [exe.parent().unwrap(), exe.parent().unwrap().parent().unwrap()] {
        if dir.join(&name).is_file() {
            return dir.join(&name);
        }
    }
    panic!("{name} is not beside {}", exe.display());
}

fn run(netlist: &str) -> Vec<Table> {
    try_run(netlist).unwrap_or_else(|e| panic!("{e:#}\n{netlist}"))
}

fn try_run(netlist: &str) -> anyhow::Result<Vec<Table>> {
    let opts = ParseOptions { osdi: vec![library()], ..Default::default() };
    Ok(simulate(netlist, &[], &opts)?.0)
}

/// The library as OSDI 0.3 and as OSDI 0.4.
fn libraries() -> [PathBuf; 2] {
    [library(), built("osdi_testmodels_v04")]
}

/// The tables and the warnings of a netlist with one of the libraries.
fn run_with(lib: &std::path::Path, netlist: &str) -> (Vec<Table>, Vec<String>) {
    simulate(netlist, &[], &ParseOptions { osdi: vec![lib.to_path_buf()], ..Default::default() }).unwrap_or_else(|e| panic!("{e:#}\n{netlist}"))
}

fn signal<'a>(t: &'a Table, name: &str) -> &'a [f64] {
    t.signal(name).unwrap_or_else(|| panic!("no {name} in {:?}", t.names))
}

/// The two signals agree to `tol` of the larger one's range.
fn same(t: &Table, a: &str, b: &str, tol: f64) {
    let (x, y) = (signal(t, a), signal(t, b));
    let scale = x.iter().chain(y).fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    let worst = x.iter().zip(y).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
    assert!(worst <= tol * scale, "{} {a} and {b} differ by {worst:e} of {scale:e}", t.kind);
    if let Some(im) = &t.imag {
        let (i, j) = (t.names.iter().position(|n| n == a).unwrap(), t.names.iter().position(|n| n == b).unwrap());
        let worst = im[i].iter().zip(&im[j]).fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(worst <= tol * scale, "{} imaginary parts of {a} and {b} differ by {worst:e}", t.kind);
    }
}

const DIODES: &str = "
.model dmod es_diode is=2e-14 n=1.1 rs=2 cj0=3p tt=5n kf=1e-14
.model dref d (is=2e-14 n=1.1 rs=2 cjo=3p m=0 tt=5n kf=1e-14)
.model dmod0 es_diode is=2e-14 n=1.1 cj0=3p tt=5n
.model dref0 d (is=2e-14 n=1.1 cjo=3p m=0 tt=5n)
.options reltol=1e-7
";

#[test]
fn the_library_describes_its_modules() {
    let lib = electronsim_core::osdi::load(&library()).unwrap();
    assert_eq!(lib.version, (0, 3));
    let names: Vec<String> = lib.modules().iter().map(|m| m.name()).collect();
    assert_eq!(names, ["es_diode", "es_mos", "es_rc", "es_rc_m"]);
    let d = lib.module("ES_DIODE").unwrap();
    assert_eq!((d.terminals(), d.node_names()), (2, vec!["A".to_string(), "C".into(), "CI".into()]));
    let p = d.param("RS").unwrap();
    assert!(!p.instance && p.units == "Ohm" && p.description == "series resistance");
    assert!(d.param("area").unwrap().instance && d.param("$mfactor").unwrap().instance);
    // an operating-point variable is not a parameter
    assert!(d.param("gd").is_none());
    assert_eq!(d.opvars().iter().map(|p| p.names[0].clone()).collect::<Vec<_>>(), ["id", "gd", "vd"]);
    let m = lib.module("es_mos").unwrap();
    assert_eq!(m.param("type").unwrap().ty, electronsim_core::osdi::Type::Integer);
    // loaded once
    assert!(std::sync::Arc::ptr_eq(&lib, &electronsim_core::osdi::load(&library()).unwrap()));
    assert!(electronsim_core::osdi::load(std::path::Path::new("/no/such/file.osdi")).is_err());
}

#[test]
fn a_library_of_version_0_4_is_read_through_the_size_it_exports() {
    let lib = electronsim_core::osdi::load(&built("osdi_testmodels_v04")).unwrap();
    assert_eq!(lib.version, (0, 4));
    // the second module is found past the fields that version added
    let names: Vec<String> = lib.modules().iter().map(|m| m.name()).collect();
    assert_eq!(names, ["es_diode", "es_mos", "es_rc", "es_rc_m"]);
    let net = format!("x\nV1 a 0 1\nR1 a b 1k\nN1 b 0 dx\nR2 a c 1k\nD1 c 0 dr\n.model dx es_diode is=2e-14 rs=3\n.model dr d (is=2e-14 rs=3)\n.options reltol=1e-7\n.dc V1 0 2 0.1\n");
    let t = simulate(&net, &[], &ParseOptions { osdi: vec![built("osdi_testmodels_v04")], ..Default::default() }).unwrap().0;
    same(&t[0], "v(b)", "v(c)", 1e-6);
}

#[test]
fn diode_with_its_series_resistance_as_an_internal_node() {
    let t = run(&format!("d\nV1 in 0 dc 1 ac 1\nR1 in a 100\nN1 a 0 dmod\nR2 in b 100\nD1 b 0 dref\n{DIODES}.op\n.dc V1 -2 2 0.05\n.ac dec 10 10k 1g\n"));
    // the internal node is an unknown, named after the model's node
    assert!(t[0].names.contains(&"v(n1#ci)".to_string()), "{:?}", t[0].names);
    for table in &t {
        same(table, "v(a)", "v(b)", 1e-6);
        same(table, "v(n1#ci)", "v(d1#anode)", 1e-6);
    }
    // the operating-point variables of the model
    let dev = &t[0].meta["devices"];
    let (id, gd) = (dev["n1"]["id"].as_f64().unwrap(), dev["n1"]["gd"].as_f64().unwrap());
    assert!((id - dev["d1"]["id"].as_f64().unwrap()).abs() < 1e-9 * id && (gd - dev["d1"]["gd"].as_f64().unwrap()).abs() < 1e-9 * gd, "{dev}");
}

#[test]
fn the_model_collapses_the_node_when_there_is_no_resistance() {
    let t = run(&format!("d\nV1 in 0 dc 1 ac 1\nR1 in a 100\nN1 a 0 dmod0\nR2 in b 100\nD1 b 0 dref0\n{DIODES}.op\n.dc V1 -2 2 0.05\n.ac dec 10 10k 1g\n"));
    assert!(!t[0].names.iter().any(|n| n.contains('#')), "{:?}", t[0].names);
    for table in &t {
        same(table, "v(a)", "v(b)", 1e-6);
    }
}

#[test]
fn area_and_multiplier_are_parameters_of_the_instance() {
    // six devices in parallel, written three ways
    let t = run(&format!("d\nV1 in 0 dc 1\nR1 in a 100\nN1 a 0 dmod area=2 m=3\nR2 in b 100\nN2 b 0 dmod area=6\nR3 in c 100\nD1 c 0 dref 6\n{DIODES}.dc V1 0 2 0.1\n"));
    same(&t[0], "v(a)", "v(b)", 1e-9);
    same(&t[0], "v(a)", "v(c)", 1e-6);
}

#[test]
fn rectifier_in_time() {
    let t = run(&format!("r\nV1 in 0 sin(0 5 1meg)\nN1 in a dmod\nR1 a 0 1k\nC1 a 0 1n\nD1 in b dref\nR2 b 0 1k\nC2 b 0 1n\n{DIODES}.tran 2n 4u\n"));
    let va = signal(&t[0], "v(a)");
    assert!(va.iter().cloned().fold(0.0, f64::max) > 3.5, "the output follows the peaks");
    same(&t[0], "v(a)", "v(b)", 2e-5);
}

#[test]
fn switching_with_stored_charge() {
    // the diode turns off: its diffusion charge keeps it conducting for a while
    let t = run(&format!("s\nV1 in 0 pulse(5 -5 20n 1n 1n 100n 200n)\nR1 in a 1k\nN1 a 0 dmod\nR2 in b 1k\nD1 b 0 dref\n{DIODES}.tran 0.2n 80n\n"));
    same(&t[0], "v(a)", "v(b)", 2e-4);
    let (time, va) = (&t[0].sweep, signal(&t[0], "v(a)"));
    let at = |when: f64| va[time.iter().position(|x| *x >= when).unwrap()];
    // 1.5 ns after the source reached -5 V the junction still holds its forward voltage
    assert!(at(22.5e-9) > 0.6 && at(60e-9) < -4.9, "{} {}", at(22.5e-9), at(60e-9));
}

#[test]
fn noise_of_the_model_against_the_built_in_sources() {
    let net = |dev: &str| format!("n\nV1 in 0 dc 2 ac 1\nR1 in out 1k\n{dev}\nC1 out 0 10p\n{DIODES}.noise v(out) v1 dec 5 10 100meg\n");
    let a = run(&net("N1 out 0 dmod"));
    let b = run(&net("D1 out 0 dref"));
    let (x, y) = (signal(&a[0], "onoise"), signal(&b[0], "onoise"));
    for (p, q) in x.iter().zip(y) {
        assert!((p - q).abs() <= 1e-6 * q.abs(), "{p} {q}");
    }
    // flicker noise dominates at 10 Hz, shot noise at 1 MHz; the sources carry the model's names
    let col = |name: &str| signal(&a[0], name).to_vec();
    let (shot, flicker, thermal) = (col("onoise(n1:shot)"), col("onoise(n1:flicker)"), col("onoise(n1:thermal)"));
    assert!(flicker[0] > 10.0 * shot[0] && shot[25] > 10.0 * flicker[25], "{} {} {} {}", flicker[0], shot[0], flicker[25], shot[25]);
    assert!(thermal.iter().all(|v| *v > 0.0));
}

const MOS: &str = "
.model nmod es_mos type=1 vto=0.7 kp=110u lambda=0.04 cgso=0.25n cgdo=0.25n
.model pmod es_mos type=-1 vto=-0.9 kp=45u lambda=0.05 cgso=0.25n cgdo=0.25n
.model nref nmos (level=1 vto=0.7 kp=110u lambda=0.04 cgso=0.25n cgdo=0.25n)
.model pref pmos (level=1 vto=-0.9 kp=45u lambda=0.05 cgso=0.25n cgdo=0.25n)
.options reltol=1e-7
";

#[test]
fn a_model_that_works_out_its_noise_in_a_noise_analysis_has_it_in_each_of_them() {
    // the module computes the density of its channel where analysis("noise") is true, as the public BSIM4 does for
    // tnoimod=1; the built-in transistor has the same one. Frequency sweeps before, between and after ask for the
    // small-signal matrices at the same operating point.
    let deck = |dev: &str| format!("n\nVdd vdd 0 3\nVg g 0 dc 1.2 ac 1\nR1 vdd d 2k\n{dev}\nC1 d 0 1p\n{MOS}.ac dec 2 1k 1g\n.noise v(d) vg dec 2 1k 1g\n.ac dec 2 1k 1g\n.noise v(d) vg dec 2 1k 1g\n");
    let a = run(&deck("N1 d g 0 0 nmod w=10u l=1u"));
    let b = run(&deck("M1 d g 0 0 nref w=10u l=1u").replace("lambda=0.04 cgso", "lambda=0.04 nlev=0 cgso").replace("es_mos type=1 vto=0.7 kp=110u lambda=0.04 nlev=0", "es_mos type=1 vto=0.7 kp=110u lambda=0.04"));
    for (x, y) in a.iter().zip(&b) {
        let name = if x.kind == "ac" { "v(d)" } else { "onoise" };
        for (p, q) in signal(x, name).iter().zip(signal(y, name)) {
            assert!((p - q).abs() <= 1e-6 * q.abs().max(1e-30), "{} {p} {q}", x.kind);
        }
    }
    let channel = signal(&a[1], "onoise(n1:channel)");
    assert!(channel[0] > 0.3 * signal(&a[1], "onoise")[0], "{channel:?}");
    // the noise parameters of a two-port, the noise around a periodic steady state and in time ask the same model
    let sp = |dev: &str| format!("n\nV1 a 0 dc 1.2 portnum 1 z0 50\nV2 c 0 dc 2 portnum 2 z0 50\n{dev}\n{MOS}.sp lin 1 1meg 1meg 1\n").replace("lambda=0.04 cgso=0.25n cgdo=0.25n\n.model pref", "lambda=0.04 nlev=0 cgso=0.25n cgdo=0.25n\n.model pref");
    let (x, y) = (run(&sp("N1 c a 0 0 nmod w=10u l=1u")), run(&sp("M1 c a 0 0 nref w=10u l=1u")));
    let nf = x[0].names.iter().position(|n| n.starts_with("nf")).unwrap_or_else(|| panic!("{:?}", x[0].names));
    assert!((x[0].data[nf][0] - y[0].data[nf][0]).abs() <= 1e-6 * y[0].data[nf][0].abs(), "{} {}", x[0].data[nf][0], y[0].data[nf][0]);
}

#[test]
fn transistor_characteristics_of_both_polarities() {
    // both devices on one drain source, each behind a meter (a source of zero volts)
    let t = run(&format!("m\nVd d 0 1\nVg g 0 2\nVa d da 0\nN1 da g 0 0 nmod w=10u l=1u\nVb d db 0\nM1 db g 0 0 nref w=10u l=1u\n{MOS}.dc Vd -0.2 3.3 0.05 Vg 0 3 1\n"));
    // (the built-in transistor also has junctions to the bulk, which leak picoamperes)
    same(&t[0], "i(va)", "i(vb)", 1e-7);
    // with the drain below the source the channel conducts the other way
    let i = signal(&t[0], "i(va)");
    assert!(i.iter().cloned().fold(0.0, f64::max) > 1e-3 && i.iter().cloned().fold(0.0, f64::min) < -1e-5, "{i:?}");
    let t = run(&format!("m\nVs s 0 3.3\nVd d 0 1\nVg g 0 1\nVa d da 0\nN1 da g s s pmod w=20u l=1u m=2\nVb d db 0\nM1 db g s s pref w=20u l=1u m=2\n{MOS}.dc Vd 0 3.3 0.05\n"));
    same(&t[0], "i(va)", "i(vb)", 1e-7);
    assert!(signal(&t[0], "i(va)")[0].abs() > 1e-4, "the p-channel device conducts");
}

#[test]
fn inverter_transfer_gain_and_switching() {
    let both = |kind: &str| {
        format!(
            "inv\nVdd vdd 0 3.3\nVin in 0 dc 1.55 ac 1 pulse(0 3.3 0.2n 0.1n 0.1n 1n 2.4n)\n\
             N1 o1 in 0 0 nmod w=2u l=0.5u\nN2 o1 in vdd vdd pmod w=5u l=0.5u\nC1 o1 0 30f\n\
             M1 o2 in 0 0 nref w=2u l=0.5u\nM2 o2 in vdd vdd pref w=5u l=0.5u\nC2 o2 0 30f\n{MOS}{kind}\n"
        )
    };
    let dc = run(&both(".dc Vin 0 3.3 0.02"));
    same(&dc[0], "v(o1)", "v(o2)", 1e-7);
    let ac = run(&both(".ac dec 10 1k 100g"));
    same(&ac[0], "v(o1)", "v(o2)", 1e-7);
    assert!(signal(&ac[0], "v(o1)")[0].abs() > 5.0, "the inverter has gain at its threshold");
    let tran = run(&both(".tran 5p 5n"));
    same(&tran[0], "v(o1)", "v(o2)", 2e-4);
    let op = run(&both(".op"));
    let dev = &op[0].meta["devices"];
    assert!((dev["n1"]["gm"].as_f64().unwrap() - dev["m1"]["gm"].as_f64().unwrap()).abs() < 1e-9, "{dev}");
}

#[test]
fn ring_oscillator_of_five_inverters() {
    let stage = |dev: &str, n: &str, p: &str, pre: &str| -> String {
        (0..5).map(|k| format!("{dev}n{pre}{k} {pre}{} {pre}{k} 0 0 {n} w=2u l=0.5u\n{dev}p{pre}{k} {pre}{} {pre}{k} vdd vdd {p} w=5u l=0.5u\nC{pre}{k} {pre}{} 0 20f\n", (k + 1) % 5, (k + 1) % 5, (k + 1) % 5)).collect()
    };
    let net = format!("ring\nVdd vdd 0 3.3\n{}{}{MOS}.ic v(a0)=0 v(b0)=0 v(a1)=3.3 v(b1)=3.3\n.tran 5p 6n uic\n", stage("N", "nmod", "pmod", "a"), stage("M", "nref", "pref", "b"));
    let t = run(&net);
    let (time, a, b) = (&t[0].sweep, signal(&t[0], "v(a2)"), signal(&t[0], "v(b2)"));
    // rising crossings of half the supply
    let crossings = |v: &[f64]| -> Vec<f64> { (1..v.len()).filter(|i| v[i - 1] < 1.65 && v[*i] >= 1.65).map(|i| time[i - 1] + (time[i] - time[i - 1]) * (1.65 - v[i - 1]) / (v[i] - v[i - 1])).collect() };
    let (ca, cb) = (crossings(a), crossings(b));
    assert!(ca.len() >= 3 && ca.len() == cb.len(), "{ca:?} {cb:?}");
    let period = |c: &[f64]| (c[c.len() - 1] - c[1]) / (c.len() - 2) as f64;
    assert!((period(&ca) - period(&cb)).abs() < 2e-3 * period(&cb), "{} {}", period(&ca), period(&cb));
}

#[test]
fn many_devices_on_several_threads_give_the_numbers_of_one() {
    // A chain of 60 inverters, 120 compiled devices: their evaluations of one load run on several
    // threads. A run started from a thread of a pool evaluates them one after the other (as the samples
    // of a Monte Carlo run do); every device computes from its own voltages into its own memory, so the
    // two runs must agree to the last bit.
    let mut net = String::from("chain\nVdd vdd 0 3.3\nVin n0 0 pulse(0 3.3 0.2n 0.1n 0.1n 2n 5n)\n");
    for k in 0..60 {
        net += &format!("Nn{k} n{} n{k} 0 0 nmod w=2u l=0.5u\nNp{k} n{} n{k} vdd vdd pmod w=5u l=0.5u\nC{k} n{} 0 5f\n", k + 1, k + 1, k + 1);
    }
    net += MOS;
    net += ".tran 10p 6n\n";
    let threaded = run(&net);
    let single = std::thread::scope(|s| s.spawn(|| rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| run(&net))).join().unwrap());
    assert!(threaded[0].sweep.len() > 200);
    assert_eq!(threaded[0].sweep, single[0].sweep);
    assert_eq!(threaded[0].data, single[0].data);
    // the pulse travels down the chain: its end goes high and comes back
    let out = signal(&threaded[0], "v(n60)");
    assert!(out[0] < 0.1 && out.iter().any(|v| *v > 3.2), "{}", out[0]);
}

#[test]
fn what_a_netlist_gets_wrong_is_said() {
    let err = |net: &str| format!("{:#}", try_run(net).unwrap_err());
    let e = err("x\nV1 a 0 1\nN1 a 0 dx\n.model dx es_diode n=-1\n.op\n");
    assert!(e.contains("parameter n is outside its range"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 dx area=-2\n.model dx es_diode\n.op\n");
    assert!(e.contains("parameter area is outside its range"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 dx rs=3\n.model dx es_diode\n.op\n");
    assert!(e.contains("rs is a parameter of the model dx"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 dx width=3\n.model dx es_diode\n.op\n");
    assert!(e.contains("es_diode has no parameter width"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 b dx\n.model dx es_diode\n.op\n");
    assert!(e.contains("2 terminals, 3 nodes"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 dx\n.model dx psp103va\n.op\n");
    assert!(e.contains("not a module of a loaded OSDI library") && e.contains("es_diode"), "{e}");
    let e = err("x\nV1 a 0 1\nN1 a 0 0 0 mx\n.model mx es_mos type=2\n.op\n");
    assert!(e.contains("parameter type is outside its range"), "{e}");
    // a real given to a whole-number parameter is rounded to the nearest, as Verilog-A converts it (the
    // model cards of a kit give PSP's LEVEL as 103.6): 0.6 is an n-channel device, 2.4 is out of range as 2 is
    assert!(try_run("x\nV1 a 0 1\nN1 a 0 0 0 mx\n.model mx es_mos type=0.6\n.op\n").is_ok());
    let e = err("x\nV1 a 0 1\nN1 a 0 0 0 mx\n.model mx es_mos type=2.4\n.op\n");
    assert!(e.contains("parameter type is outside its range"), "{e}");
    // a parameter the module does not have is reported, and the circuit still runs
    let (tables, warnings) = simulate("x\nV1 a 0 1\nR1 a b 1k\nN1 b 0 dx\n.model dx es_diode level=3\n.op\n", &[], &ParseOptions { osdi: vec![library()], ..Default::default() }).unwrap();
    assert!(warnings.iter().any(|w| w.contains("no parameter level")), "{warnings:?}");
    assert!(signal(&tables[0], "v(b)")[0] > 0.5);
}

#[test]
fn libraries_named_in_the_netlist_and_conditional_blocks() {
    let lib = library();
    // `.osdi` in the netlist, and the `pre_osdi` of an ngspice control block
    for load in [format!(".osdi \"{}\"", lib.display()), format!(".control\npre_osdi \"{}\"\n.endc", lib.display())] {
        let net = format!("x\n{load}\nV1 a 0 1\nR1 a b 1k\nN1 b 0 dx\n.model dx es_diode\n.op\n");
        let t = simulate(&net, &[], &ParseOptions::default()).unwrap().0;
        assert!(signal(&t[0], "v(b)")[0] > 0.5);
    }
    // a subcircuit that chooses its device by a parameter, as foundry libraries do, with the
    // model defined after its use and a model parameter that depends on the instance
    let sub = "
.subckt dio a c big=0 scale=1
.if (big == 1)
  N1 a c dx area=10
.elseif (big == 2)
  N1 a c dx area=100
.else
  N1 a c dx area='1*scale'
.endif
.model dx es_diode is='1e-14*scale'
.ends
";
    let one = |inst: &str| {
        let net = format!("x\nV1 a 0 1\nR1 a b 1k\n{inst}\n{sub}.op\n");
        let t = run(&net);
        signal(&t[0], "v(b)")[0]
    };
    let plain = |area: f64, is: f64| {
        let t = run(&format!("x\nV1 a 0 1\nR1 a b 1k\nN1 b 0 dx area={area}\n.model dx es_diode is={is}\n.op\n"));
        signal(&t[0], "v(b)")[0]
    };
    assert!((one("X1 b 0 dio") - plain(1.0, 1e-14)).abs() < 1e-12);
    assert!((one("X1 b 0 dio big=1") - plain(10.0, 1e-14)).abs() < 1e-12);
    assert!((one("X1 b 0 dio big=2") - plain(100.0, 1e-14)).abs() < 1e-12);
    assert!((one("X1 b 0 dio big=3 scale=4") - plain(4.0, 4e-14)).abs() < 1e-12);
    assert!(one("X1 b 0 dio big=2") < one("X1 b 0 dio big=1"));
    // conditions at the top level, with a parameter defined inside a branch
    let top = |sel: i32| {
        let t = run(&format!("x\n.param sel={sel}\n.if (sel > 0)\n.param r=2k\n.else\n.param r=1k\n.endif\nV1 a 0 1\nR1 a b {{r}}\nR2 b 0 1k\n.op\n"));
        signal(&t[0], "v(b)")[0]
    };
    assert!((top(1) - 1.0 / 3.0).abs() < 1e-12 && (top(0) - 0.5).abs() < 1e-12);
    let e = format!("{:#}", try_run("x\n.if (1)\nV1 a 0 1\nR1 a 0 1\n.op\n").unwrap_err());
    assert!(e.contains(".if without .endif"), "{e}");
}

/// The imaginary part of a signal of a small-signal table.
fn imag(t: &Table, name: &str) -> Vec<f64> {
    let k = t.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no {name} in {:?}", t.names));
    t.imag.as_ref().expect("a complex table")[k].clone()
}

#[test]
fn m_on_a_device_line_is_the_number_of_devices_in_parallel() {
    // `es_rc` has a parameter of its own named `M` (the parallel parts of its capacitor) beside the
    // `$mfactor` of every module. In a netlist `m=2`, in either case, is two devices in parallel:
    // 1 V across two resistors of 1 kOhm draws 2 mA, and the capacitance is that of two devices of 1 nF.
    let w = 2.0 * std::f64::consts::PI * 1e3;
    let run = |lib: &std::path::Path, model: &str, inst: &str| {
        let (t, warnings) = run_with(lib, &format!("m\nV1 a 0 dc 1 ac 1\nN1 a 0 rc {inst}\n.model rc {model} r=1k c0=1n\n.op\n.ac lin 1 1k 1k\n"));
        // the current that the source delivers at DC, and the capacitance seen at 1 kHz
        (-signal(&t[0], "i(v1)")[0], -imag(&t[1], "i(v1)")[0] / w, warnings)
    };
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-12 * y.abs();
    for lib in libraries() {
        let (i, c, warnings) = run(&lib, "es_rc", "");
        assert!(near(i, 1e-3) && near(c, 1e-9) && warnings.is_empty(), "{i} {c} {warnings:?}");
        for m in ["m=2", "M=2"] {
            let (i, c, warnings) = run(&lib, "es_rc", m);
            assert!(near(i, 2e-3) && near(c, 2e-9), "{m}: {i} A, {c} F");
            // the module's parameter of nearly the same name is not what was set: that is said
            assert!(warnings.iter().any(|w| w.contains("es_rc") && w.contains("number of devices in parallel")), "{warnings:?}");
        }
        // two devices written out give the same
        let (t, _) = run_with(&lib, "m\nV1 a 0 dc 1\nN1 a 0 rc\nN2 a 0 rc\n.model rc es_rc r=1k\n.op\n");
        assert!(near(-signal(&t[0], "i(v1)")[0], 2e-3));
        // the module's own `M` is a parameter of the model line: three parts of the capacitor, one resistor
        let (i, c, _) = run(&lib, "es_rc M=3", "");
        assert!(near(i, 1e-3) && near(c, 3e-9), "{i} {c}");
        let (i, c, _) = run(&lib, "es_rc M=3", "m=2");
        assert!(near(i, 2e-3) && near(c, 6e-9), "{i} {c}");
        // a module that declares `m` itself has taken the name (ngspice gives it the netlist's `m` too)
        let (i, c, warnings) = run(&lib, "es_rc_m", "m=2");
        assert!(near(i, 1e-3) && near(c, 2e-9) && warnings.is_empty(), "{i} {c} {warnings:?}");
    }
}

#[test]
fn a_noise_density_with_a_sign_counts_by_its_magnitude() {
    // 1 mA through 1 kOhm, either way round. The model gives its flicker noise the sign of the current,
    // as the CMC resistor models do. A noise power is not negative: the thermal noise 4kT/R and the
    // flicker noise kf I^2 / f add (ngspice takes the magnitude of each density a model returns).
    let kt4 = 4.0 * 1.380649e-23 * 300.15;
    for lib in libraries() {
        for src in ["I1 0 a dc 1m", "I1 a 0 dc 1m"] {
            let (t, _) = run_with(&lib, &format!("n\n{src}\nN1 a 0 rc\n.model rc es_rc r=1k kf=1e-12 af=2\n.noise v(a) I1 dec 1 1 100\n"));
            let (total, flicker) = (signal(&t[0], "onoise"), signal(&t[0], "onoise(n1:flicker)"));
            assert_eq!(t[0].sweep.len(), 3);
            for (k, f) in t[0].sweep.iter().enumerate() {
                let (thermal, one_over_f) = (kt4 / 1e3 * 1e6, 1e-12 * 1e-6 / f * 1e6);
                assert!((flicker[k] - one_over_f).abs() < 1e-9 * one_over_f, "{src} at {f} Hz: flicker {} against {one_over_f}", flicker[k]);
                assert!((total[k] - thermal - one_over_f).abs() < 1e-9 * one_over_f, "{src} at {f} Hz: {} against {}", total[k], thermal + one_over_f);
            }
        }
    }
}

#[test]
fn sensitivities_to_the_parameters_of_a_compiled_model() {
    // the twin with the built-in diode has the same equations; its sensitivities are checked against closed forms
    let t = run(&format!("{DIODES}V1 a 0 1.2 ac 1\nR1 a x 100\nN1 x 0 dmod area=2\nR2 a y 100\nD1 y 0 dref 2\n.sens v(x)\n.sens v(y)\n.sens v(x) ac lin 1 30meg 30meg\n.sens v(y) ac lin 1 30meg 30meg\n.options reltol=1e-10 vntol=1e-13\n"));
    for (x, y) in [(&t[0], &t[1]), (&t[2], &t[3])] {
        let get = |t: &Table, name: &str| (signal(t, name)[0], t.imag.as_ref().map_or(0.0, |_| imag(t, name)[0]));
        for (ours, built_in) in [("n1:is", "d1:is"), ("n1:n", "d1:n"), ("n1:rs", "d1:rs"), ("n1:cj0", "d1:cjo"), ("n1:tt", "d1:tt"), ("n1_area", "d1_area"), ("r1", "r2")] {
            let (a, b) = (get(x, ours), get(y, built_in));
            let size = b.0.hypot(b.1);
            assert!((a.0 - b.0).hypot(a.1 - b.1) <= 1e-6 * size, "{} {ours}: {a:?} {b:?}", x.sweep_name);
        }
    }
    // a parameter of the other branch changes nothing
    assert_eq!(signal(&t[0], "d1:is")[0], 0.0);
}

#[test]
fn an_instance_parameter_on_the_model_line_is_the_default_of_its_devices() {
    // `r` is a parameter of the instance. Given on the model line it holds for every device that does
    // not give its own: 1 V across 500 Ohm draws 2 mA. With the library of version 0.3 the set-up of an
    // instance does not copy the model's value into the instance (as OpenVAF 23.5 compiles it): the
    // simulator has to give it to the instance, as ngspice does.
    for lib in libraries() {
        let current = |model: &str, inst: &str| -signal(&run_with(&lib, &format!("p\nV1 a 0 1\nN1 a 0 rc {inst}\n.model rc es_rc {model}\n.op\n")).0[0], "i(v1)")[0];
        let near = |x: f64, y: f64| (x - y).abs() <= 1e-12 * y.abs();
        assert!(near(current("", ""), 1e-3), "{}", current("", ""));
        assert!(near(current("r=500", ""), 2e-3), "{}", current("r=500", ""));
        assert!(near(current("", "r=500"), 2e-3), "{}", current("", "r=500"));
        // the device's own value stands over the model's
        assert!(near(current("r=500", "r=250"), 4e-3), "{}", current("r=500", "r=250"));
        // a value outside the range is refused wherever it is given
        let opts = ParseOptions { osdi: vec![lib.clone()], ..Default::default() };
        let e = format!("{:#}", simulate("p\nV1 a 0 1\nN1 a 0 rc\n.model rc es_rc r=-1\n.op\n", &[], &opts).unwrap_err());
        assert!(e.contains("parameter r is outside its range"), "{e}");
    }
}

#[test]
fn a_transient_from_initial_conditions_starts_with_the_charges_at_those_voltages() {
    // The model's capacitor of 1 fF, which also holds 1 fC at zero voltage, between a source of 1.5 V
    // and a floating node with 1 fF to ground. With `uic` every node starts at 0 V and the source jumps.
    // The charge on the floating node is conserved, so it goes to 1.5 V * 1f / (1f + 1f) = 0.75 V
    // whatever the charge at zero voltage; so does the same circuit from the operating point with the
    // source ramped in a picosecond. (The 1e15 Ohm beside the capacitor leak 4e-10 of that in 1 ns.)
    for lib in libraries() {
        for (source, uic) in [("1.5", " uic"), ("pwl(0 0 1p 1.5)", "")] {
            let (t, _) = run_with(&lib, &format!("u\nV1 s 0 {source}\nN1 s g cap\nC1 g 0 1f\nR1 g 0 1e15\n.model cap es_rc r=1e15 c0=1f q0=1f\n.tran 1p 1n{uic}\n"));
            let vg = *signal(&t[0], "v(g)").last().unwrap();
            assert!((vg - 0.75).abs() < 1e-6, "{source}{uic}: v(g) = {vg} after 1 ns");
        }
    }
}

/// Drain current of the square-law transistor in saturation, the level 1
/// equation of SPICE without body effect: kp/2 W/L (vgs - vto)^2 (1 + lambda vds).
fn square_law(kp: f64, w_over_l: f64, vov: f64, lambda: f64, vds: f64) -> f64 {
    0.5 * kp * w_over_l * vov * vov * (1.0 + lambda * vds)
}

#[test]
fn a_card_of_a_level_that_is_not_built_in_is_a_model_of_the_module_named_for_it() {
    // kits give transistors as M elements with `.model ... nmos level=N` for a model their simulator has built
    // in. A row of the table of levels names the compiled module that stands for such a card; here the
    // square-law module stands for a level nobody has built in.
    let rows = ".osdi_level nmos 77 es_mos type=1\n.osdi_level pmos 77 es_mos type=-1\n";
    let cards = ".model nch nmos level=77 vto=0.7 kp=110u lambda=0.04 tox=2n\n.model pch pmos (level=77 vto=-0.9 kp=45u lambda=0.05)\n";
    let devices = "Vg g 0 1.5\nVd d 0 2\nM1 d g 0 0 nch w=10u l=1u\nVs s 0 3\nVgp gp 0 1.2\nVdp dp 0 0.5\nM2 dp gp s s pch w=20u l=2u m=3\n";
    // (the module also passes the simulator's gmin, 1e-12 S, across its channel)
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-6 * y.abs();
    for lib in libraries() {
        let (t, warnings) = run_with(&lib, &format!("x\n{rows}{cards}{devices}.op\n"));
        // n channel: vgs = 1.5 V, vds = 2 V. p channel, three in parallel: vsg = 1.8 V, vsd = 2.5 V
        let (i_n, i_p) = (-signal(&t[0], "i(vd)")[0], signal(&t[0], "i(vdp)")[0]);
        assert!(near(i_n, square_law(110e-6, 10.0, 1.5 - 0.7, 0.04, 2.0)), "{i_n}");
        assert!(near(i_p, 3.0 * square_law(45e-6, 10.0, 1.8 - 0.9, 0.05, 2.5)), "{i_p}");
        // the level chose the module and is not asked of it; what else the module does not have is named
        assert!(warnings.iter().any(|w| w.contains(".model nch") && w.contains("es_mos has no parameter tox")), "{warnings:?}");
        assert!(!warnings.iter().any(|w| w.contains("level")), "{warnings:?}");
        // a parameter of the row is the default of the card: a card that gives it stands over the row
        let (t, _) = run_with(&lib, &format!("x\n.osdi_level nmos 77 es_mos type=1 kp=1\n{cards}Vg g 0 1.5\nVd d 0 2\nM1 d g 0 0 nch w=10u l=1u\nM2 d g 0 0 bare w=10u l=1u\n.model bare nmos level=77 vto=0.7\n.op\n"));
        let both = square_law(110e-6, 10.0, 0.8, 0.04, 2.0) + square_law(1.0, 10.0, 0.8, 0.0, 2.0);
        assert!(near(-signal(&t[0], "i(vd)")[0], both), "{}", signal(&t[0], "i(vd)")[0]);
        // a built-in model takes some parameters of its card on the device line too (BSIM4: geomod, rbodymod, ...): one that
        // the module has for its model only is that of this device alone; one that the module lacks is named and left out
        let line = "Vg g 0 1.5\nVd d 0 2\nVe e 0 2\nM1 d g 0 0 nch w=10u l=1u vto=0.5 geomod=1\nM2 e g 0 0 nch w=10u l=1u\n";
        let (t, warnings) = run_with(&lib, &format!("x\n{rows}.model nch nmos level=77 vto=0.7 kp=110u lambda=0.04\n{line}.op\n"));
        assert!(near(-signal(&t[0], "i(vd)")[0], square_law(110e-6, 10.0, 1.0, 0.04, 2.0)) && near(-signal(&t[0], "i(ve)")[0], i_n), "{:?}", t[0].data);
        assert!(warnings.len() == 1 && warnings[0].contains("es_mos has no parameter geomod, which the lines of its devices give"), "{warnings:?}");
    }
    // the version in three parts is a number of the module; without tnom the card is at that of the circuit, as for a
    // built-in model, whatever the module would take (25 C here), and a tnom of the row or of the card stands over it
    let given = |net: &str, name: &str| {
        let opts = ParseOptions { osdi: vec![library()], ..Default::default() };
        let c = electronsim_core::parse::parse_with(net, &opts).unwrap_or_else(|e| panic!("{e:#}\n{net}"));
        let found = c.devices.iter().find_map(|e| match &e.kind {
            electronsim_core::circuit::Kind::Osdi(dev) => {
                let id = dev.module.param(name).unwrap().id;
                Some(dev.model_params.iter().rev().find(|(p, _)| *p == id).map(|(_, v)| match v {
                    electronsim_core::osdi::Value::Real(x) => *x,
                    other => panic!("{other:?}"),
                }))
            }
            _ => None,
        });
        found.unwrap()
    };
    let net = |row: &str, options: &str, card: &str| format!("x\n.osdi_level nmos 77 es_mos type=1 {row}\nVd d 0 1\nM1 d d 0 0 n1 w=1u l=1u\n.model n1 nmos level=77 {card}\n{options}\n.op\n");
    assert_eq!(given(&net("", "", "version=4.8.0"), "version"), Some(4.8));
    assert_eq!(given(&net("", "", "version='4.6.5'"), "version"), Some(4.65));
    assert_eq!(given(&net("", "", "version=4.5"), "version"), Some(4.5));
    for (row, options, card, t) in [("", "", "", 27.0), ("", ".options tnom=20", "", 20.0), ("", ".options tnom=20", "tnom=25", 25.0), ("tnom=30", ".options tnom=20", "", 30.0), ("tnom=30", "", "tnom=25", 25.0)] {
        assert_eq!(given(&net(row, options, card), "tnom"), Some(t), "{row}, {options}, {card}");
    }
    // the N element is the module as it is written: its default stays its own
    assert_eq!(given("x\nVd d 0 1\nN1 d d 0 0 n1 w=1u l=1u\n.model n1 es_mos vto=0.5\n.op\n", "tnom"), None);
    // without a row for the level, and with a row whose module is not loaded, the message says what is missing
    let err = |net: &str| format!("{:#}", try_run(net).unwrap_err());
    let e = err(&format!("x\n{cards}{devices}.op\n"));
    assert!(e.contains("MOSFET level 77 is not implemented") && e.contains(".osdi_level nmos 77 MODULE type=1"), "{e}");
    let e = err("x\nVd d 0 1\nM1 d d 0 0 n1 w=1u l=1u\n.model n1 pmos level=54 capmod=2\n.op\n");
    assert!(e.contains("MOSFET level 54") && e.contains("is not implemented") && e.contains("the module bsim4va of an OSDI library, which is not loaded (loaded: es_diode, es_mos, es_rc, es_rc_m)") && e.contains(".osdi_level pmos 54 MODULE type=-1"), "{e}");
    let e = err("x\n.osdi_level nmos 54 es_diode\nVd d 0 1\nM1 d d 0 0 n1 w=1u l=1u\n.model n1 nmos level=54\n.op\n");
    assert!(e.contains("es_diode has fewer than the 4 terminals of this line"), "{e}");
    for (line, what) in [(".osdi_level nmos 54", "the form is .osdi_level TYPE LEVEL MODULE"), (".osdi_level d 3 es_diode", "is not one of nmos, pmos, npn, pnp"), (".osdi_level nmos 1 es_mos", "level 1 of nmos is a built-in model"), (".osdi_level pmos 3 es_mos", "level 3 of pmos is a built-in model"), (".osdi_level nmos 5.5 es_mos", "a whole number")] {
        let e = err(&format!("x\n{line}\nV1 a 0 1\nR1 a 0 1\n.op\n"));
        assert!(e.contains(what), "{e}");
    }
}

#[test]
fn a_model_given_in_bins_is_taken_by_the_length_and_width_of_the_device() {
    // `name.1`, `name.2`, ... each with lmin, lmax, wmin, wmax: min <= value < max, the rule of ngspice.
    // The same cards as level 1 (the built-in transistor) and as a level that a compiled module stands for.
    let bins = |level: &str| format!(".model nb.1 nmos level={level} vto=0.5 kp=100u lmin=0.1u lmax=2u wmin=0.1u wmax=20u\n.model nb.2 nmos level={level} vto=0.9 kp=100u lmin=2u lmax=10u wmin=0.1u wmax=20u\n.model nb.3 nmos level={level} vto=1.2 kp=100u lmin=0.1u lmax=10u wmin=20u wmax=100u\n");
    let devices = "Vg g 0 1.5\nV1 d1 0 1.5\nV2 d2 0 1.5\nV3 d3 0 1.5\nM1 d1 g 0 0 nb l=1u w=10u\nM2 d2 g 0 0 nb l=2u w=10u\nM3 d3 g 0 0 nb l=2u w=20u\n";
    // (the drain junction of the built-in transistor leaks its saturation current, 1e-14 A)
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-9 * y.abs() + 2e-14;
    for level in ["1", "77"] {
        let (t, warnings) = run_with(&library(), &format!("x\n.osdi_level nmos 77 es_mos type=1\n{}{devices}.options gmin=1e-18\n.op\n", bins(level)));
        for (source, w_over_l, vto) in [("i(v1)", 10.0, 0.5), ("i(v2)", 5.0, 0.9), ("i(v3)", 10.0, 1.2)] {
            let i = -signal(&t[0], source)[0];
            assert!(near(i, square_law(100e-6, w_over_l, 1.5 - vto, 0.0, 1.5)), "level {level}, {source}: {i}");
        }
        // (the limits of the bins are the reader's: the compiled module is not asked for them)
        assert!(level == "1" || warnings.is_empty(), "{warnings:?}");
        let e = format!("{:#}", try_run(&format!("x\n.osdi_level nmos 77 es_mos type=1\n{}Vd d 0 1\nM1 d d 0 0 nb l=20u w=10u\n.op\n", bins(level))).unwrap_err());
        assert!(e.contains("model nb is given in 3 bins (nb.1 to nb.3)") && e.contains("none of them holds l = "), "{e}");
    }
    // a limit is met but for rounding: a width of 0.42 times 1e-6, one step below 4.2e-7, is in the bin that starts at
    // 0.42u. A device at the upper limit of the last bin, or up to 1 nm beyond it, takes that bin. (ngspice 45.2 does
    // both; w = 100.0011u with these bins, 1.1 nm beyond, is "could not find a valid modelname".)
    let edges = ".model ne.1 nmos level=1 vto=0.5 kp=100u lmin=0.1u lmax=10u wmin=0.1u wmax=0.42u\n.model ne.2 nmos level=1 vto=0.9 kp=100u lmin=0.1u lmax=10u wmin=0.42u wmax=100u\n";
    let (t, _) = run_with(&library(), &format!("x\n{edges}Vg g 0 1.5\nV1 d1 0 1.5\nV2 d2 0 1.5\nV3 d3 0 1.5\nM1 d1 g 0 0 ne l=1u w={{0.42*1e-6}}\nM2 d2 g 0 0 ne l=1u w=100u\nM3 d3 g 0 0 ne l=10.0005u w=0.1u\n.options gmin=1e-18\n.op\n"));
    for (source, w_over_l, vto) in [("i(v1)", 0.42, 0.9), ("i(v2)", 100.0, 0.9), ("i(v3)", 0.1 / 10.0005, 0.5)] {
        let i = -signal(&t[0], source)[0];
        assert!(near(i, square_law(100e-6, w_over_l, 1.5 - vto, 0.0, 1.5)), "{source}: {i}");
    }
    let e = format!("{:#}", try_run(&format!("x\n{edges}Vd d 0 1\nM1 d d 0 0 ne l=1u w=100.0011u\n.op\n")).unwrap_err());
    assert!(e.contains("none of them holds"), "{e}");
    // the width of a device with fingers is its total width; `.options wnflag=1` takes the width of one, as HSPICE and
    // ngspice in its HSPICE mode do (ngspice 45.2 with BSIM4 cards in these bins, w=2u nf=2: vth0 of the second bin by
    // default and with wnflag=0, of the first with wnflag=1; without nf the option changes nothing)
    let fingers = ".osdi_level nmos 77 es_mos type=1\n.model nw.1 nmos level=77 vto=0.5 kp=100u lmin=0.1u lmax=10u wmin=0.1u wmax=1.5u\n.model nw.2 nmos level=77 vto=0.9 kp=100u lmin=0.1u lmax=10u wmin=1.5u wmax=100u\nVg g 0 1.5\nV1 d1 0 1.5\nV2 d2 0 1.5\nM1 d1 g 0 0 nw l=1u w=2u nf=2\nM2 d2 g 0 0 nw l=1u w=2u\n.options gmin=1e-18\n";
    for (option, vto) in [("", 0.9), (".options wnflag=0\n", 0.9), (".options wnflag=1\n", 0.5)] {
        let (t, _) = run_with(&library(), &format!("x\n{fingers}{option}.op\n"));
        for (source, vto) in [("i(v1)", vto), ("i(v2)", 0.9)] {
            let i = -signal(&t[0], source)[0];
            assert!(near(i, square_law(100e-6, 2.0, 1.5 - vto, 0.0, 1.5)), "{option}{source}: {i}");
        }
    }
    // a name with no card at all is still "not defined"
    let e = format!("{:#}", try_run("x\nVd d 0 1\nM1 d d 0 0 nx l=1u w=1u\n.op\n").unwrap_err());
    assert!(e.contains("model \"nx\" is not defined"), "{e}");
}

#[test]
fn a_bipolar_card_of_a_level_that_is_not_built_in() {
    // the nodes of a Q line go to the module in their order, a missing substrate is ground, and the area factor
    // is a number of devices in parallel. (What the module computes does not matter for that: the square-law
    // module stands in, collector, base and emitter on its drain, gate and source.)
    // (the module also passes the simulator's gmin, 1e-12 S, across its channel)
    let near = |x: f64, y: f64| (x - y).abs() <= 1e-6 * y.abs();
    let one = square_law(110e-6, 1.0, 1.5 - 0.7, 0.0, 2.0);
    for (line, parallel) in [("Q1 c b 0 qm", 1.0), ("Q1 c b 0 qm 2", 2.0), ("Q1 c b 0 0 qm area=3", 3.0), ("Q1 c b 0 qm 2 m=4", 8.0)] {
        let (t, warnings) = run_with(&library(), &format!("x\n.osdi_level npn 9 es_mos type=1\nVb b 0 1.5\nVc c 0 2\n{line}\n.model qm npn level=9 vto=0.7 kp=110u\n.op\n"));
        assert!(near(-signal(&t[0], "i(vc)")[0], parallel * one), "{line}: {}", signal(&t[0], "i(vc)")[0]);
        assert!(warnings.is_empty(), "{warnings:?}");
    }
    let err = |net: &str| format!("{:#}", try_run(net).unwrap_err());
    let e = err("x\nVc c 0 1\nQ1 c c 0 qm\n.model qm npn level=9\n.op\n");
    assert!(e.contains("level 9 (VBIC), which is not built in") && e.contains("the module vbic13 or vbic13_4t or vbic13_5t of an OSDI library, which is not loaded"), "{e}");
    let e = err("x\nVc c 0 1\nQ1 c c 0 qm\n.model qm pnp level=8\n.op\n");
    assert!(e.contains("level 8 (HICUM), which is not built in") && e.contains(".osdi_level pnp 8 MODULE type=-1"), "{e}");
    // a line with more nodes than the module has terminals
    let e = err("x\n.osdi_level npn 9 es_mos type=1\nVc c 0 1\nQ1 c c 0 0 t qm\n.model qm npn level=9\n.op\n");
    assert!(e.contains("es_mos has fewer than the 5 terminals of this line"), "{e}");
}
