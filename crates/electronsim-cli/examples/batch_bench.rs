//! Batches of small-signal systems on the CPU and on GPUs.
//!
//!     cargo run --release -p electronsim-cli --features cuda,vulkan --example batch_bench -- [DEVICE ...] [--only UNKNOWNS]
//!
//! An amplifier with a ladder of RC sections behind it, at three sizes, then
//! meshes; for each, a batch of samples (the same circuit with spread
//! values) times frequencies is solved by the cores of the CPU and by every
//! GPU named (`cuda:0`, `vulkan:0`, `metal:0`; `vulkan:0` by default), from
//! the same recorded factorisation. Times are the best of three; a GPU's
//! include the transfer of the results. The CPU uses the threads of
//! `RAYON_NUM_THREADS` (all of them when it is not set).

use electronsim_cli::devices::batch_device;
use electronsim_core::batch::{Cpu, Device, SmallSignal};
use electronsim_core::engine::Engine;
use electronsim_core::parse::parse;
use electronsim_core::sparse::Lu;
use std::time::Instant;

fn amplifier(stages: usize, spread: f64) -> String {
    let mut s = format!("amplifier\nVcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b {}\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\nL1 c n0 10u\nCl n0 0 1n\n.model qn npn (is=2e-15 bf={} vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)\n", 100e3 * spread, 150.0 * spread);
    for k in 0..stages {
        s += &format!("Rs{k} n{k} n{} {}\nCs{k} n{} 0 {}p\n", k + 1, 100.0 + 7.0 * (k % 5) as f64, k + 1, 2 + k % 3);
    }
    s + &format!("Rl n{stages} 0 10k\n")
}

/// A mesh of resistors and capacitors driven at one corner: a matrix whose
/// elimination fills in (the interconnect of a layout, a power grid).
fn mesh(m: usize, spread: f64) -> String {
    let mut s = String::from("mesh\nVin in 0 dc 0 ac 1\nRin in n0_0 5\n");
    for i in 0..m {
        for j in 0..m {
            if i + 1 < m {
                s += &format!("Rx{i}_{j} n{i}_{j} n{}_{j} {}\n", i + 1, spread * (10.0 + ((i * 7 + j * 3) % 11) as f64));
            }
            if j + 1 < m {
                s += &format!("Ry{i}_{j} n{i}_{j} n{i}_{} {}\n", j + 1, 10.0 + ((i * 5 + j * 13) % 7) as f64);
            }
            s += &format!("C{i}_{j} n{i}_{j} 0 {}p\n", 1 + (i + j) % 3);
        }
    }
    s + &format!("Rl n{0}_{0} 0 200\n", m - 1)
}

fn best(mut f: impl FnMut()) -> f64 {
    (0..3).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let only: Option<usize> = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).and_then(|a| a.parse().ok());
    let mut names: Vec<&String> = args.iter().enumerate().filter(|(i, a)| a.as_str() != "--only" && (*i == 0 || args[i - 1] != "--only")).map(|(_, a)| a).collect();
    let default = "vulkan:0".to_string();
    if names.is_empty() {
        names.push(&default);
    }
    let gpus: Vec<_> = names.iter().map(|n| batch_device(Some(n.as_str())).unwrap().unwrap_or_else(|| panic!("{n}: a GPU such as cuda:0 or vulkan:0"))).collect();
    let threads = rayon::current_num_threads();
    println!("{} against {}\n", gpus.iter().map(|g| g.name()).collect::<Vec<_>>().join(", "), Cpu.name());
    print!("{:>9} {:>9} {:>9} {:>14} {:>9}", "unknowns", "updates", "systems", "thread/system", "CPU (s)");
    for n in &names {
        print!(" {:>12} {:>8} {:>8}", format!("{n} (s)"), "CPU/GPU", "differ");
    }
    println!();
    // (ladder stages or, from 10 000 on, the side of a mesh; samples; frequencies)
    for (stages, nsamples, nfreq) in [(10usize, 2000usize, 200usize), (200, 500, 200), (2000, 100, 100), (10_012, 200, 100), (10_024, 100, 100), (10_040, 50, 50)] {
        if only.is_some_and(|o| o != stages) {
            continue;
        }
        let mut samples: Vec<SmallSignal> = vec![];
        let mut engine = None;
        for i in 0..8 {
            let spread = 0.9 + 0.02 * i as f64;
            let netlist = if stages >= 10_000 { mesh(stages - 10_000, spread) } else { amplifier(stages, spread) };
            let mut e = Engine::new(parse(&netlist).unwrap()).unwrap();
            let op = e.op().unwrap();
            samples.push(e.small_signal(&op.x).unwrap());
            engine.get_or_insert(e);
        }
        // (the spread is repeated: the solve does not care)
        let samples: Vec<SmallSignal> = (0..nsamples).map(|i| samples[i % 8].clone()).collect();
        let e = engine.unwrap();
        let omegas: Vec<f64> = (0..nfreq).map(|k| 2.0 * std::f64::consts::PI * 10f64.powf(1.0 + 8.0 * k as f64 / (nfreq - 1) as f64)).collect();
        let pattern = e.solver.pattern.clone();
        let (lu, _) = Lu::analyze(&pattern, &samples[0].values(omegas[nfreq / 2]), &|i| format!("x{i}")).unwrap();
        let last = if stages >= 10_000 { format!("v(n{0}_{0})", stages - 10_001) } else { format!("v(n{stages})") };
        let select = vec![e.unknown(&last).unwrap()];
        let systems = nsamples * nfreq;
        let mut a = vec![];
        let t_cpu = best(|| a = Cpu.solve(&lu, &pattern, &samples, &omegas, &select).unwrap());
        print!("{:>9} {:>9} {:>9} {:>11.2} us {:>9.3}", e.n, lu.tslot.len(), systems, 1e6 * t_cpu / systems as f64 * threads as f64, t_cpu);
        for gpu in &gpus {
            if !gpu.accepts(&lu) {
                // a factorisation this long is not given to a GPU thread
                print!(" {:>12} {:>8} {:>8}", "declined", "", "");
                continue;
            }
            let mut b = vec![];
            let t_gpu = best(|| b = gpu.solve(&lu, &pattern, &samples, &omegas, &select).unwrap());
            // (the far end of the long ladder at the highest frequencies is below the range of double precision)
            let diff = a.iter().flatten().zip(b.iter().flatten()).filter(|(x, _)| x.as_ref().unwrap()[0].norm() > 1e-290).fold(0.0f64, |m, (x, y)| m.max((x.as_ref().unwrap()[0] - y.as_ref().unwrap()[0]).norm() / x.as_ref().unwrap()[0].norm()));
            print!(" {:>12.3} {:>8.1} {:>8.0e}", t_gpu, t_cpu / t_gpu, diff);
        }
        println!();
    }
}
