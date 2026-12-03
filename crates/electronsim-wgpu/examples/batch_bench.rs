//! Batches of small-signal systems on the CPU and on a GPU.
//!
//!     cargo run --release -p electronsim-wgpu --example batch_bench [DEVICE]
//!
//! An amplifier with a ladder of RC sections behind it, at three sizes;
//! for each, a batch of samples (the same circuit with spread values) times
//! frequencies is solved by the cores of the CPU and by the GPU named
//! (`vulkan:0` by default), from the same recorded factorisation. Times are
//! the best of three; the GPU's include the transfer of the results.

use electronsim_core::batch::{Cpu, Device, SmallSignal};
use electronsim_core::engine::Engine;
use electronsim_core::parse::parse;
use electronsim_core::sparse::Lu;
use electronsim_wgpu::{Api, Gpu};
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
    let name = std::env::args().nth(1).unwrap_or_else(|| "vulkan:0".into());
    let (api, index) = Api::parse(&name).expect("a device such as vulkan:0");
    let gpu = Gpu::new(api, index).unwrap();
    println!("{} against {}\n", gpu.name(), Cpu.name());
    println!("{:>9} {:>9} {:>9} {:>12} {:>11} {:>11} {:>8}", "unknowns", "updates", "systems", "per system", "CPU (s)", "GPU (s)", "CPU/GPU");
    // (ladder stages or, from 10 000 on, the side of a mesh; samples; frequencies)
    let only: Option<usize> = std::env::args().nth(2).and_then(|a| a.parse().ok());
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
        let mut a = vec![];
        let mut b = vec![];
        let t_cpu = best(|| a = Cpu.solve(&lu, &pattern, &samples, &omegas, &select).unwrap());
        if !gpu.accepts(&lu) {
            // a factorisation this long is not given to a GPU thread
            println!("{:>9} {:>9} {:>9} {:>9.2} us {:>11.3} {:>11} {:>8}", e.n, lu.tslot.len(), nsamples * nfreq, 1e6 * t_cpu / (nsamples * nfreq) as f64 * rayon_threads() as f64, t_cpu, "declined", "");
            continue;
        }
        let t_gpu = best(|| b = gpu.solve(&lu, &pattern, &samples, &omegas, &select).unwrap());
        let diff = a.iter().flatten().zip(b.iter().flatten()).fold(0.0f64, |m, (x, y)| m.max((x.as_ref().unwrap()[0] - y.as_ref().unwrap()[0]).norm() / x.as_ref().unwrap()[0].norm()));
        let systems = nsamples * nfreq;
        println!("{:>9} {:>9} {:>9} {:>9.2} us {:>11.3} {:>11.3} {:>8.1}   (differ by {diff:.0e})", e.n, lu.tslot.len(), systems, 1e6 * t_cpu / systems as f64 * rayon_threads() as f64, t_cpu, t_gpu, t_cpu / t_gpu);
    }
}

fn rayon_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}
