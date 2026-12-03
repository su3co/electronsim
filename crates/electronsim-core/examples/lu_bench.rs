//! The factorisations of the circuit matrix, timed on circuits of two kinds.
//!
//!     cargo run --release -p electronsim-core --example lu_bench [SIZES]
//!
//! Each circuit is built by the netlist reader and loaded at one bias point;
//! its matrix is then factorised and solved by the recorded program
//! (`sparse::Lu`) and by faer's sparse LU (`sparse::General`): as faer
//! configures itself, and by supernodes. The first line of a circuit gives
//! the work an elimination of the pattern takes (updates per entry, counted
//! from the pattern) and which factorisation the solver takes by itself.
//! For a circuit simulator the number that matters is the *refactorisation*:
//! the same pattern with new numbers, once per Newton iteration and time
//! step. The first factorisation (pivot search or ordering) is paid once.
//!
//! Sizes below 1000 are meshes of that many nodes on a side, sizes from 1000
//! on are chains of that many inverters; without sizes a default set runs.
//! The supernodal factorisation is not timed on the chains: it is made for
//! dense blocks and takes minutes on the long ones.

use electronsim_core::engine::{Engine, Load};
use electronsim_core::parse::parse;
use electronsim_core::sparse::{LONG, Method, Solver};
use std::time::Instant;

/// A resistor mesh with a capacitor at every node and sources along one edge:
/// the matrix of a power grid or of extracted interconnect.
fn mesh(n: usize) -> String {
    let mut s = String::from("mesh\n");
    for i in 0..n {
        for j in 0..n {
            if i + 1 < n {
                s += &format!("Rx{i}_{j} n{i}_{j} n{}_{j} {}\n", i + 1, 1.0 + 0.01 * ((i * 7 + j * 3) % 11) as f64);
            }
            if j + 1 < n {
                s += &format!("Ry{i}_{j} n{i}_{j} n{i}_{} {}\n", j + 1, 1.0 + 0.01 * ((i * 5 + j * 13) % 7) as f64);
            }
            s += &format!("C{i}_{j} n{i}_{j} 0 1f\n");
        }
        s += &format!("V{i} s{i} 0 1\nRs{i} s{i} n{i}_0 0.5\nRl{i} n{i}_{} 0 50\n", n - 1);
    }
    s
}

/// A chain of CMOS inverters with wire resistances: what most circuits look
/// like to the solver (a few entries per row, almost no fill-in).
fn chain(n: usize) -> String {
    let mut s = String::from("chain\nVdd vdd 0 1.8\nVin n0 0 0.9\n.model nch nmos (vto=0.5 kp=200u lambda=0.05)\n.model pch pmos (vto=-0.5 kp=80u lambda=0.05)\n");
    for k in 0..n {
        s += &format!("Mn{k} d{k} n{k} 0 0 nch w=1u l=0.18u\nMp{k} d{k} n{k} vdd vdd pch w=2u l=0.18u\nRw{k} d{k} n{} 200\nCw{k} n{} 0 2f\n", k + 1, k + 1);
    }
    s
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn time(reps: usize, mut f: impl FnMut()) -> f64 {
    median((0..reps).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).collect())
}

fn label(m: Method) -> &'static str {
    match m {
        Method::Program => "recorded program",
        Method::General => "faer, its own choice",
        Method::Supernodal => "faer, supernodal",
        Method::Auto => "none",
    }
}

fn bench(name: &str, netlist: &str, reps: usize, supernodal: bool) {
    let t = Instant::now();
    let mut e = Engine::new(parse(netlist).unwrap()).unwrap();
    let setup = t.elapsed().as_secs_f64();
    let n = e.n;
    e.load(&vec![0.3; n], &Load::dc(1e-12));
    let (pattern, values) = (e.solver.pattern.clone(), e.solver.values.clone());
    let rhs: Vec<f64> = (0..n).map(|i| ((i * 37 % 101) as f64 - 50.0) * 1e-3).collect();
    let solver = |method: Method| {
        let mut s = Solver::<f64>::new(pattern.clone(), vec![]);
        s.method = method;
        s.values.copy_from_slice(&values);
        s
    };
    let mut auto = solver(Method::Auto);
    auto.factor().unwrap();
    let t = Instant::now();
    let counted = pattern.predicted_updates().unwrap();
    let counting = t.elapsed().as_secs_f64();
    println!("{name:<28} {n:>7} unknowns {:>8} entries   netlist to equations {setup:.2} s", pattern.len());
    println!("  an elimination takes {:.1} updates per entry (counted in {:.1} ms; above {LONG} the solver takes faer's supernodal LU): the solver takes {}", counted / pattern.len() as f64, counting * 1e3, label(auto.in_use()));
    let mut reference: Option<Vec<f64>> = None;
    for method in [Method::Program, Method::General, Method::Supernodal] {
        if method == Method::Supernodal && !supernodal {
            continue;
        }
        let mut s = solver(method);
        let t = Instant::now();
        s.factor().unwrap();
        let first = t.elapsed().as_secs_f64();
        let refactor = time(reps, || s.factor().unwrap());
        let mut x = rhs.clone();
        let solve = time(reps, || { x.copy_from_slice(&rhs); s.solve(&mut x) });
        let note = match (s.program(), &reference) {
            (Some(p), _) => format!("{} updates recorded", p.tslot.len()),
            (None, Some(r)) => format!("solutions differ by {:.1e}", x.iter().zip(r).fold(0.0f64, |m, (p, q)| m.max((p - q).abs())) / r.iter().fold(0.0f64, |m, p| m.max(p.abs()))),
            (None, None) => String::new(),
        };
        println!("  {:<21} first {:>9.3} ms   refactor {:>9.3} ms   solve {:>7.3} ms   {note}", label(method), first * 1e3, refactor * 1e3, solve * 1e3);
        reference.get_or_insert(x);
    }
}

fn main() {
    let sizes: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let sizes = if sizes.is_empty() { vec![30, 60, 70, 100, 200, 1000, 20000, 100000] } else { sizes };
    println!("the factorisations of circuit matrices; times are medians, on one thread\n");
    for n in sizes {
        if n < 1000 {
            bench(&format!("resistor mesh {n} x {n}"), &mesh(n), 9, true);
        } else {
            bench(&format!("inverter chain, {n} stages"), &chain(n), 9, false);
        }
    }
}
