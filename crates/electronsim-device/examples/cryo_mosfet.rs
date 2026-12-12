//! The transfer curve of a 250 nm n-channel MOSFET from room temperature to
//! 100 mK, in double precision: `cargo run --release -p electronsim-device
//! --example cryo_mosfet`.
//!
//! For each temperature: the current at 0 V on the gate (as a power of ten:
//! it is far below the smallest double when cold), the steepest swing below
//! threshold, the current at 1.2 V, and the time of the 61 bias points. With
//! band tails 3.5 meV wide the swing stops falling near 40 K, as it does in
//! every measured technology; without them it follows the temperature.

use electronsim_device::device::{Mosfet, Soi};
use electronsim_device::material::Physics;
use electronsim_device::solve::Controls;
use electronsim_device::spec::{Spec, Structure, simulation};
use std::f64::consts::LN_10;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("    T (K)  tail (meV)  log10 Id(0 V)  swing (mV/dec)  Id(on) (uA/um)  time (s)  retried steps  rounds  factors  peak mobility");
    for (channel, film) in [("n",false), ("p",false), ("n",true)] {
        let sign = if channel == "n" { 1.0 } else { -1.0 };
        println!("{} {channel}MOS", if film { "SOI" } else { "bulk" });
        for (t, tail) in [(300.0, 0.0), (77.0, 0.0), (4.2, 0.0), (300.0, 3.5e-3), (77.0, 3.5e-3), (4.2, 3.5e-3), (1.0, 3.5e-3), (0.1, 3.5e-3)] {
            let spec = Spec { temperature: t, physics: Physics { tail_width: tail, ..Default::default() }, structure: if film { Structure::Soi(Soi::default()) } else { Structure::Mosfet(Mosfet { channel: channel.into(), ..Default::default() }) }, controls: Controls::default(), bias: vec![] };
            let start = Instant::now();
            let mut sim = simulation(&spec)?;
            let mut retries = sim.solve(&[0.0, sign*0.05, 0.0, 0.0])?.retries;
            let mut rounds = 0;
            let mut factors = 0;
            let mut peak: f64 = 0.0;
            let mut curve = vec![];
            for k in 0..=60 {
                let vg = sign*0.02 * k as f64;
                let effort = sim.solve(&[0.0, sign*0.05, vg, 0.0])?;
                rounds += effort.rounds;
                factors += effort.factorisations;
                retries += effort.retries;
                peak = peak.max(sim.effective_mobility().0[usize::from(sign < 0.0)]);
                let drain = &sim.terminals()[1];
                curve.push((vg, drain.ln_current / LN_10, drain.current));
            }
            let swing = curve.windows(2).map(|w| 1e3 * (w[1].0 - w[0].0).abs() / (w[1].1 - w[0].1)).fold(f64::INFINITY, f64::min);
            println!("{t:9.1}  {:10.1}  {:13.1}  {swing:14.2}  {:17.2}  {:8.2}  {retries:13}  {rounds:6}  {factors:7}  {peak:9.1}", tail * 1e3, curve[0].1, curve[60].2 * 1e6, start.elapsed().as_secs_f64());
        }
    }
    Ok(())
}
