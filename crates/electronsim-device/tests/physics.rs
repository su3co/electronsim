//! The solver against what is known exactly, warm and cold.

use electronsim_device::device::{Layer, Mosfet, Stack};
use electronsim_device::material::{EPS0, Material, Physics, Q};
use electronsim_device::solve::{Controls, Simulation};
use electronsim_device::spec::{Spec, Structure, run_json, simulation};
use std::f64::consts::LN_10;

fn layer(material: &str, thickness: f64, donors: f64, acceptors: f64) -> Layer {
    Layer { material: material.into(), thickness, permittivity: None, donors, acceptors, spacing: None, max_spacing: None }
}

fn stack(layers: Vec<Layer>, top: &str, bottom: &str) -> Stack {
    Stack { layers, top: top.into(), bottom: bottom.into(), gate_barrier: 0.0, growth: 1.2 }
}

/// The physics of a textbook: every dopant ionised, Boltzmann's statistics,
/// a constant mobility, no recombination.
fn textbook() -> Physics {
    Physics { mobility_model: electronsim_device::mobility::MobilityModel::Constant, statistics: "boltzmann".into(), incomplete_ionization: false, velocity_saturation: false, recombination: false, ..Default::default() }
}

#[test]
fn direct_volume_calls_reject_unsupported_physics_before_solving() {
    use electronsim_device::device::Wire;
    use electronsim_device::solve::dynamics::TransientControls;
    let wire = Wire::default().build().unwrap();
    let quantum = Material::silicon(300., &Physics { quantum:true, ..Physics::default() }).unwrap();
    assert!(Simulation::new(wire.clone(), quantum, Controls::default()).is_err());

    let classical = Material::silicon(300., &Physics::default()).unwrap();
    let mut sim = Simulation::new(wire, classical, Controls::default()).unwrap();
    let step = TransientControls { duration:1e-14, tolerance:1e-5 };
    assert!(sim.admittance(&[0.]).unwrap_err().to_string().contains("positive"));
    assert!(sim.transient(&[vec![0.;2]], &step).unwrap_err().to_string().contains("invalid transient bias"));
    sim.controls.device = "vulkan:999".into();
    assert!(sim.solve(&[0.;3]).unwrap_err().to_string().contains("constructed on cpu"));
    assert!(sim.capacitance().unwrap_err().to_string().contains("constructed on cpu"));
    sim.controls.device = "cpu".into();
    sim.controls.transient = Some(step.clone());
    sim.solve(&[0.;3]).unwrap();
    assert_eq!(sim.transient(&[vec![0.,0.,0.01]], &step).unwrap().last().unwrap().time,step.duration);
    sim.controls.thermal=Some(serde_json::from_str(r#"{"contacts":{"source":0.0}}"#).unwrap());
    assert!(sim.solve(&[0.;3]).unwrap_err().to_string().contains("classical isothermal"));
}

#[test]
fn a_resistor_obeys_ohm() {
    let m = Material::silicon(300.0, &textbook()).unwrap();
    let d = stack(vec![layer("silicon", 1e-4, 1e17, 0.0)], "a", "b").build().unwrap();
    let mut sim = Simulation::new(d, m, Controls::default()).unwrap();
    sim.solve(&[0.01, 0.0]).unwrap();
    let t = sim.terminals();
    let expected = Q * 400.0 * 1e17 * 0.01 / 1e-4;
    assert!((t[0].current / expected - 1.0).abs() < 1e-9, "{} A/cm^2 for {expected}", t[0].current);
    assert!((t[0].current + t[1].current).abs() < 1e-9 * expected);
}

#[test]
fn a_diode_follows_the_ideal_law() {
    let m = Material::silicon(300.0, &textbook()).unwrap();
    let (na, nd, w) = (1e17, 1e17, 2e-4);
    let d = stack(vec![layer("silicon", w, 0.0, na), layer("silicon", w, nd, 0.0)], "p", "n").build().unwrap();
    let mut sim = Simulation::new(d, m.clone(), Controls::default()).unwrap();
    // electrons diffuse across the p side, holes across the n side, each to its contact
    let ni2 = (m.ln_states[0] + m.ln_states[1] - m.gap / m.vt).exp();
    let depleted = (2.0 * m.eps * 0.8 / (Q * 0.5 * na)).sqrt() / 2.0;
    let j0 = Q * ni2 * m.vt * (m.mobility[0] / (na * (w - depleted)) + m.mobility[1] / (nd * (w - depleted)));
    let mut ratios = vec![];
    for v in [0.1, 0.2, 0.3, 0.4] {
        sim.solve(&[v, 0.0]).unwrap();
        ratios.push(sim.terminals()[0].current / (j0 * ((v / m.vt).exp() - 1.0)));
    }
    for r in &ratios {
        assert!((r - 1.0).abs() < 0.05, "current over the ideal law: {ratios:?}");
    }
    // in reverse the current is the saturation current, far below the smallest ratio of doubles to the forward one
    sim.solve(&[-0.5, 0.0]).unwrap();
    let back = sim.terminals()[0].current;
    assert!((-back / j0 - 1.0).abs() < 0.1, "{back} for {j0}");
}

/// Poisson's equation integrated once: the field at the surface of a MOS
/// capacitor against the integral of the charge over the potential.
fn first_integral(t: f64, gate: f64) -> (f64, f64) {
    let physics = Physics::default();
    let m = Material::silicon(t, &physics).unwrap();
    let (tox, na) = (2.5e-7, 5e17);
    let mut silicon = layer("silicon", 300e-7, 0.0, na);
    (silicon.spacing, silicon.max_spacing) = (Some(1e-9), Some(5e-7));
    let d = stack(vec![layer("oxide", tox, 0.0, 0.0), silicon], "gate", "body").build().unwrap();
    let (nx, ny) = (d.nx(), d.ny());
    let surface = (0..ny).find(|iy| (d.y[*iy] - tox).abs() < 1e-12).unwrap();
    let mut sim = Simulation::new(d, m.clone(), Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
    sim.solve(&[gate, 0.0]).unwrap();
    let (top, at, deep) = (sim.state.psi[0], sim.state.psi[surface * nx], sim.state.psi[(ny - 2) * nx]);
    // no charge in the oxide: its displacement is that of the silicon surface
    let field = 3.9 * EPS0 * (top - at) / (tox * m.eps);
    let lhs = 0.5 * m.eps * field * field;
    // Simpson's rule on steps far below kT/q
    let node = (ny - 2) * nx;
    let n = 400_000;
    let h = (at - deep) / n as f64;
    let mut sum = sim.charge_density(node, deep) + sim.charge_density(node, at);
    for k in 1..n {
        sum += sim.charge_density(node, deep + h * k as f64) * if k % 2 == 1 { 4.0 } else { 2.0 };
    }
    (lhs, -sum * h / 3.0)
}

#[test]
fn a_mos_capacitor_satisfies_the_first_integral_warm_and_cold() {
    for t in [300.0, 77.0, 4.2, 0.1] {
        for gate in [-2.0, -0.5, 1.0] {
            let (field, charge) = first_integral(t, gate);
            assert!((field / charge - 1.0).abs() < 0.01, "{t} K, gate {gate} V: {field} against {charge}");
        }
    }
}

/// The drain current of the default MOSFET at 50 mV on the drain, as a
/// logarithm, at each gate voltage.
fn transfer(t: f64, tail: f64, gates: &[f64]) -> Vec<f64> {
    let physics = Physics { mobility_model: electronsim_device::mobility::MobilityModel::Constant, tail_width: tail, ..Default::default() };
    let spec = Spec { temperature: t, physics, structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
    let mut sim = simulation(&spec).unwrap();
    sim.solve(&[0.0, 0.05, 0.0, 0.0]).unwrap();
    gates
        .iter()
        .map(|vg| {
            sim.solve(&[0.0, 0.05, *vg, 0.0]).unwrap();
            let t = sim.terminals();
            // what enters at the drain leaves at the source
            assert!((t[0].ln_current - t[1].ln_current).abs() < 1e-6 && t[0].sign == -t[1].sign, "{t:?}");
            t[1].ln_current
        })
        .collect()
}

/// Millivolts of gate per decade of current between two gate voltages.
fn swing(t: f64, tail: f64, a: f64, b: f64) -> f64 {
    let i = transfer(t, tail, &[a, b]);
    1e3 * (b - a) / ((i[1] - i[0]) / LN_10)
}

#[test]
fn the_swing_of_a_mosfet_follows_the_temperature() {
    // the swing is the thermal voltage times ln 10 times the body factor of this device, about 1.15 to 1.2
    for (t, a, b) in [(300.0, 0.0, 0.1), (77.0, 0.15, 0.25), (4.2, 0.1, 0.2), (1.0, 0.1, 0.2)] {
        let thermal = 1e3 * 8.617333262e-5 * t * LN_10;
        let s = swing(t, 0.0, a, b);
        assert!(s > 1.08 * thermal && s < 1.25 * thermal, "{t} K: {s} mV/decade for a thermal {thermal}");
    }
}

#[test]
fn a_band_tail_stops_the_swing_from_falling() {
    // below the temperature of the tail (41 K for 3.5 meV) the swing is that of the tail, as measured in every technology
    let tail = 3.5e-3;
    let limit = 1e3 * tail * LN_10;
    for t in [4.2, 1.0] {
        let s = swing(t, tail, 0.24, 0.28);
        assert!(s > 1.08 * limit && s < 1.25 * limit, "{t} K: {s} mV/decade for a tail of {limit}");
    }
    // far above it the tail changes nothing
    let (with, without) = (swing(300.0, tail, 0.0, 0.1), swing(300.0, 0.0, 0.0, 0.1));
    assert!((with / without - 1.0).abs() < 0.02, "{with} and {without} mV/decade");
}

#[test]
fn a_cold_mosfet_is_swept_into_strong_inversion() {
    for t in [4.2, 1.0] {
        let gates: Vec<f64> = (0..=12).map(|k| 0.1 * k as f64).collect();
        let i = transfer(t, 0.0, &gates);
        assert!(i.windows(2).all(|w| w[1] > w[0]), "{t} K: {i:?}");
        // off by hundreds of decades, on at tens of microamperes per micrometre
        assert!(i[0] / LN_10 < -300.0 && (i[12] / LN_10 + 4.13).abs() < 0.05, "{t} K: {i:?}");
    }
}

#[test]
fn a_specification_runs_from_json() {
    let out = run_json(r#"{"temperature": 4.2, "physics": {"tail_width": 0.0035}, "structure": {"mosfet": {"gate_length": 180e-7}},
        "bias": [{"drain": 0.05}, {"gate": 0.6}, {"gate": 1.2, "drain": 1.2}]}"#)
        .unwrap();
    let out: serde_json::Value = serde_json::from_str(&out).unwrap();
    let points = out["points"].as_array().unwrap();
    assert_eq!(points.len(), 3);
    let drain = |k: usize| points[k]["terminals"][1]["current"].as_f64().unwrap();
    assert!(drain(0) >= 0.0 && drain(1) > 1e-5 && drain(2) > 5.0 * drain(1), "{} {} {}", drain(0), drain(1), drain(2));
    assert!(run_json(r#"{"temperature": 4.2, "structure": {"mosfet": {"gate": 1}}, "bias": []}"#).is_err());
}

#[test]
fn mobility_depends_on_field_temperature_and_the_impurity_charge_state() {
    use electronsim_device::mobility::MobilityModel;
    for t in [300.0, 4.2, 0.1] {
        let d = stack(vec![layer("oxide", 2.5e-7, 0.0, 0.0), layer("silicon", 3e-5, 0.0, 1e16)], "gate", "body").build().unwrap();
        let mut sim = Simulation::new(d, Material::silicon(t, &Physics::default()).unwrap(), Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
        let mut peak = 0.0_f64;
        let mut last_field = 0.0;
        for vg in [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.4, 3.2, 4.0] {
            sim.solve(&[vg, 0.0]).unwrap();
            let (mu, field) = sim.effective_mobility();
            println!("MOS {t} K, {vg} V: Eeff {:.4} MV/cm, mu {:.1}", field[0] * 1e-6, mu[0]);
            assert!(mu[0].is_finite() && mu[0] > 0.0 && field[0] > last_field);
            last_field = field[0];
            peak = peak.max(mu[0]);
            if vg == 4.0 { assert!(mu[0] < 0.5 * peak); }
        }
    }
    for t in [4.2, 0.1] {
        let physics = Physics { mobility_model: MobilityModel::Bulk, ..Default::default() };
        let d = stack(vec![layer("silicon", 1e-4, 1e16, 0.0)], "a", "b").build().unwrap();
        let mut sim = Simulation::new(d, Material::silicon(t, &physics).unwrap(), Controls::default()).unwrap();
        sim.solve(&[0.0, 0.0]).unwrap();
        let mu = sim.effective_mobility().0[0];
        println!("Neutral scatterers {t} K: mu {mu}");
        assert!((1e4..1e6).contains(&mu));
    }
}

#[test]
fn a_uniform_interface_dos_adds_its_capacitance_to_the_subthreshold_swing() {
    use electronsim_device::traps::{InterfaceTraps, TrapBand};
    let temp = 300.0;
    let dit = 2e12;
    let physics = Physics { interface_traps: Some(InterfaceTraps { acceptor: TrapBand { uniform: dit, ..Default::default() }, ..Default::default() }), ..textbook() };
    let m = Material::silicon(temp, &physics).unwrap();
    let mos = Mosfet { gate_length: 1e-4, ..Default::default() };
    let cox = mos.oxide_permittivity * EPS0 / mos.oxide_thickness;
    let d = mos.build(m.gap).unwrap();
    let node = d.node(d.nx() / 2, mos.oxide_lines);
    let mut sim = Simulation::new(d, m.clone(), Controls::default()).unwrap();
    let mut current = vec![];
    for vg in [0.14, 0.15] {
        sim.solve(&[0.0, 0.001, vg, 0.0]).unwrap();
        current.push(sim.terminals()[1].ln_current);
    }
    let bending = sim.state.psi[node] - sim.neutral(node);
    let cd = (Q * m.eps * mos.substrate_doping / (2.0 * bending)).sqrt();
    let expected = LN_10 * m.vt * (1.0 + (cd + Q * dit) / cox);
    let swing = LN_10 * 0.01 / (current[1] - current[0]);
    println!("Uniform traps: swing {:.4}, predicted {:.4} mV/dec", 1e3 * swing, 1e3 * expected);
    assert!((swing / expected - 1.0).abs() < 0.03);
}

#[test]
fn a_cold_band_edge_trap_band_stretches_the_transfer_curve_near_threshold() {
    use electronsim_device::traps::{InterfaceTraps, TrapBand};
    let physics = Physics { interface_traps: Some(InterfaceTraps { acceptor: TrapBand { edge: 2e14, width: 0.0035, ..Default::default() }, ..Default::default() }), ..Default::default() };
    let spec = Spec { temperature: 4.2, physics, structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
    let mut sim = simulation(&spec).unwrap();
    let mut previous = None;
    let mut swings = vec![];
    for k in 0..=60 {
        let vg = 0.005 * k as f64 + 0.20;
        sim.solve(&[0.0, 0.001, vg, 0.0]).unwrap();
        let log = sim.terminals()[1].ln_current / LN_10;
        if let Some(last) = previous {
            if (-17.0..-11.0).contains(&log) {
                let ss = 5.0 / (log - last);
                swings.push(ss);
                println!("Edge traps 4.2 K: Vg {vg:.3}, log10 Id {log:.2}, SS {ss:.3} mV/dec");
            }
        }
        previous = Some(log);
    }
    assert!(swings.iter().any(|s| *s > 5.0 && *s < 15.0));
}

#[test]
fn the_gate_capacitance_reaches_cox_and_resolves_depletion_and_freezeout() {
    let tox = 30e-7;
    let cox = EPS0 * 3.9 / tox;
    let na = 1e16;
    for temp in [300.0, 4.2] {
        let m = Material::silicon(temp, &Physics::default()).unwrap();
        let mut silicon = layer("silicon", 8e-5, 0.0, na);
        silicon.spacing = Some(2e-9);
        silicon.max_spacing = Some(5e-7);
        let d = stack(vec![layer("oxide", tox, 0.0, 0.0), silicon], "gate", "body").build().unwrap();
        let surface = (0..d.ny()).find(|&j| d.y[j] == tox).unwrap() * d.nx();
        let mut sim = Simulation::new(d, m.clone(), Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
        for vg in [-6.0, -0.5, 6.0] {
            sim.solve(&[vg, 0.0]).unwrap();
            let c = sim.capacitance().unwrap();
            let cg = c[0][0];
            println!("MOS C-V {temp} K, Vg {vg}: Cgg/Cox {:.6}, row sum/Cox {:.3e}", cg / cox, (cg + c[0][1]) / cox);
            for row in c { assert!(row.iter().sum::<f64>().abs() < 5e-8 * cox); }
            if vg != -0.5 {
                assert!((cg / cox - 1.0).abs() < 0.02);
            } else if temp == 300.0 {
                let bending = sim.state.psi[surface] - sim.neutral(surface);
                let cd = (Q * m.eps * na / (2.0 * (bending - m.vt))).sqrt();
                let series = 1.0 / (1.0 / cox + 1.0 / cd);
                println!("Depletion: Jacobian {cg:e}, series {series:e} F/cm²");
                assert!((cg / series - 1.0).abs() < 0.025);
            }
            let q = sim.contact_charges();
            assert!((q.iter().sum::<f64>() + sim.total_charge()).abs() < cox * 1e-7);
        }
    }
}

#[test]
fn the_biased_transistor_capacitance_is_the_derivative_of_contact_charge() {
    let spec = Spec { temperature: 300.0, physics: Physics::default(), structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
    let mut sim = simulation(&spec).unwrap();
    let bias = [0.0, 0.05, 0.65, 0.0];
    sim.solve(&bias).unwrap();
    let c = sim.capacitance().unwrap();
    for row in &c {
        let largest = row.iter().copied().map(f64::abs).fold(0.0, f64::max);
        println!("C row {row:?}"); assert!(row.iter().sum::<f64>().abs() < 1e-7 * largest);
    }
    for drive in 0..bias.len() {
        let mut v = bias;
        let h = 1e-4;
        v[drive] += h;
        sim.solve(&v).unwrap();
        let plus = sim.contact_charges();
        v[drive] -= 2.0 * h;
        sim.solve(&v).unwrap();
        let minus = sim.contact_charges();
        let diff = (plus[2] - minus[2]) / (2.0 * h);
        assert!((diff - c[2][drive]).abs() < 2e-6 * c[2][2], "drive {drive}: {diff:e} vs {:e}", c[2][drive]);
    }
}

/// Every column adds to zero, because the contacts together hold the charge
/// of the device. Returns the largest sum as a fraction of `scale`.
fn lost_charge(c: &[Vec<f64>], scale: f64) -> f64 {
    (0..c.len()).map(|j| c.iter().map(|row| row[j]).sum::<f64>().abs()).fold(0.0, f64::max) / scale
}

#[test]
fn a_reversed_junction_has_the_capacitance_of_its_depletion_layer_at_both_contacts() {
    let m = Material::silicon(300.0, &textbook()).unwrap();
    let (na, nd) = (1e17, 1e16);
    let mut layers = vec![layer("silicon", 5e-4, 0.0, na), layer("silicon", 5e-4, nd, 0.0)];
    for l in &mut layers { l.spacing = Some(1e-7); l.max_spacing = Some(1e-6); }
    let mut sim = Simulation::new(stack(layers, "p", "n").build().unwrap(), m.clone(), Controls::default()).unwrap();
    // Boltzmann statistics and complete ionisation: the barrier of the neutral ends
    let built_in = m.vt * (na * nd).ln() + m.gap - m.vt * (m.ln_states[0] + m.ln_states[1]);
    for v in [0.0, -2.0, -5.0] {
        sim.solve(&[v, 0.0]).unwrap();
        let c = sim.capacitance().unwrap();
        // an abrupt junction with the majority tails of both edges (Sze, Physics of Semiconductor Devices, sec. 2.2)
        let abrupt = (Q * m.eps * na * nd / (na + nd) / (2.0 * (built_in - v - 2.0 * m.vt))).sqrt();
        println!("Junction at {v} V: {c:?} F/cm2, abrupt {abrupt:e}");
        for (i, row) in c.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let expected = if i == j { abrupt } else { -abrupt };
                assert!((value / expected - 1.0).abs() < if v == 0.0 { 5e-3 } else { 1e-3 }, "{v} V, C[{i}][{j}] = {value:e} for {expected:e}");
            }
        }
    }
}

#[test]
fn the_default_grid_of_a_junction_follows_its_depletion_edge() {
    let m = Material::silicon(300.0, &textbook()).unwrap();
    for (na, nd, thickness) in [(1e17f64, 1e16f64, 5e-4), (1e17, 1e17, 2e-4)] {
        let layers = vec![layer("silicon", thickness, 0.0, na), layer("silicon", thickness, nd, 0.0)];
        let mut sim = Simulation::new(stack(layers, "p", "n").build().unwrap(), m.clone(), Controls::default()).unwrap();
        let built_in = m.vt * (na * nd).ln() + m.gap - m.vt * (m.ln_states[0] + m.ln_states[1]);
        let inverse_square = |v: f64| 2.0 * (built_in - v - 2.0 * m.vt) * (na + nd) / (Q * m.eps * na * nd);
        let mut previous: Option<f64> = None;
        let (mut worst, mut slope) = (0.0f64, 0.0f64);
        for k in 4..=40 {
            let v = -0.125 * f64::from(k);
            sim.solve(&[v, 0.0]).unwrap();
            let c = sim.capacitance().unwrap()[0][0];
            worst = worst.max((c * inverse_square(v).sqrt() - 1.0).abs());
            if let Some(last) = previous {
                slope = slope.max(((c.powi(-2) - last) / (inverse_square(v) - inverse_square(v + 0.125)) - 1.0).abs());
            }
            previous = Some(c.powi(-2));
        }
        println!("{na:e}/{nd:e} on {} points: C within {worst:.1e}, the slope of 1/C^2 within {slope:.1e}", sim.device.ny());
        assert!(worst < 3e-3 && slope < 0.05);
    }
    // Only a junction asks for it, and max_spacing has the last word.
    let lines = |layers: &[electronsim_device::device::Layer], coarse: bool| {
        let mut layers = layers.to_vec();
        if coarse { for l in &mut layers { l.max_spacing = Some(l.thickness / 10.0); } }
        stack(layers, "a", "b").build().unwrap().y
    };
    let n = layer("silicon", 5e-4, 1e16, 0.0);
    for other in [layer("oxide", 1e-6, 0.0, 0.0), layer("silicon", 1e-4, 1e19, 0.0), layer("silicon", 1e-4, 0.0, 0.0)] {
        assert_eq!(lines(&[other.clone(), n.clone()], false), lines(&[other, n.clone()], true));
    }
    let p = layer("silicon", 5e-4, 0.0, 1e17);
    assert!(lines(&[p.clone(), n.clone()], false).len() > lines(&[p, n], true).len());
}

#[test]
fn the_capacitance_matrix_is_symmetric_at_equilibrium_and_conserves_charge_at_bias() {
    let small = Mosfet { gate_length: 5e-6, ..Default::default() };
    for (t, both, quantum) in [(300.0, false, false), (300.0, true, false), (77.0, true, false), (4.2, false, false), (77.0, false, true)] {
        let controls = Controls { carriers: both.then(|| "np".into()), ..Default::default() };
        let spec = Spec { temperature: t, physics: Physics { quantum, ..Default::default() }, structure: Structure::Mosfet(small.clone()), controls, bias: vec![] };
        let mut sim = simulation(&spec).unwrap();
        for bias in [[0.0; 4], [0.0, 0.0, 0.8, 0.0], [0.0, 0.3, 0.7, -0.2]] {
            sim.solve(&bias).unwrap();
            let c = sim.capacitance().unwrap();
            let largest = c[2][2];
            if t < 10.0 && bias[1] != 0.0 {
                // Dopants of the well edges that are frozen out follow over 1e27 s and gate the biased channel
                // meanwhile: Im(Y)/w grows as 1/w down to there. The gate keeps its charge.
                assert!(c[2].iter().all(|v| v.is_finite()) && [0, 1, 3].iter().all(|&k| c[k].iter().all(|v| v.is_nan())), "{c:?}");
                continue;
            }
            let mut skew = 0.0f64;
            for (i, row) in c.iter().enumerate() {
                assert!(row[i] > 0.0, "{t} K, {bias:?}: {c:?}");
                assert!(row.iter().sum::<f64>().abs() < 1e-7 * largest, "{t} K, {bias:?}: {c:?}");
                for (j, v) in row.iter().enumerate() { skew = skew.max((v - c[j][i]).abs() / largest); }
            }
            println!("{t} K, both {both}, quantum {quantum}, {bias:?}: lost {:.1e}, skew {skew:.1e}", lost_charge(&c, largest));
            assert!(lost_charge(&c, largest) < 1e-7);
            // Subbands are filled by the quasi-Fermi level at each point. Where a contact changes it along the
            // normal, beside the junctions, their response is not quite symmetric.
            let limit = if quantum { 5e-5 } else { 1e-9 };
            if bias[1] == 0.0 { assert!(skew < limit, "{t} K, {bias:?}: {c:?}"); } else { assert!(skew > 0.05); }
        }
    }
}

#[test]
fn the_quasi_static_matrix_is_the_low_frequency_limit_of_the_admittance() {
    for t in [300.0, 77.0] {
        let spec = Spec { temperature: t, physics: Physics::default(), structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
        let mut sim = simulation(&spec).unwrap();
        sim.solve(&[0.0, 0.5, 0.9, 0.0]).unwrap();
        let c = sim.capacitance().unwrap();
        let ac = sim.admittance(&[1e3]).unwrap().remove(0);
        for (i, row) in c.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let limit = ac.y[i][j].im / (std::f64::consts::TAU * 1e3);
                assert!((v - limit).abs() < 1e-6 * c[2][2], "{t} K, C[{i}][{j}] = {v:e}, Im(Y)/w = {limit:e}");
            }
        }
    }
}

#[test]
fn a_long_channel_in_saturation_takes_its_gate_charge_40_to_60_from_drain_and_source() {
    // Gradual channel, constant mobility: C_sg = -6/15 and C_dg = -4/15 of the oxide (Ward & Dutton, 1978;
    // Tsividis, Operation and Modeling of the MOS Transistor, sec. 8.3). The overlaps are those without a channel.
    let m = Mosfet { gate_length: 1e-3, oxide_thickness: 5e-7, substrate_doping: 1e15, ..Default::default() };
    let spec = Spec { temperature: 300.0, physics: textbook(), structure: Structure::Mosfet(m.clone()), controls: Controls::default(), bias: vec![] };
    let mut sim = simulation(&spec).unwrap();
    let cox = EPS0 * 3.9 / m.oxide_thickness * m.gate_length * m.width;
    sim.solve(&[0.0, 0.0, -1.5, 0.0]).unwrap();
    let off = sim.capacitance().unwrap();
    sim.solve(&[0.0, 4.0, 3.0, 0.0]).unwrap();
    let on = sim.capacitance().unwrap();
    let share = [0, 1].map(|k| (off[k][2] - on[k][2]) / cox);
    println!("Saturated 10 um channel: C_sg/Cox {:.4}, C_dg/Cox {:.4}", share[0], share[1]);
    assert!((share[0] / 0.4 - 1.0).abs() < 0.04 && (share[1] / (4.0 / 15.0) - 1.0).abs() < 0.04);
}

// Gate voltage at a fixed inversion sheet density and the depth of its peak.
// A lightly occupied first subband samples the near-triangular depletion well.
fn inversion_threshold(temp: f64, quantum: bool) -> (f64, f64, f64) {
    let m = Material::silicon(temp, &Physics { quantum, ..Default::default() }).unwrap();
    let tox = 2.5e-7;
    let mut si = layer("silicon", 1.5e-5, 0.0, 5e17);
    si.spacing = Some(5e-9);
    si.max_spacing = Some(3e-7);
    let d = stack(vec![layer("oxide", tox, 0.0, 0.0), si], "gate", "body").build().unwrap();
    let mut sim = Simulation::new(d, m, Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
    let mut lo = -0.3;
    let mut hi = 1.2;
    let mut peak = 0.0;
    let mut field = 0.0;
    for _ in 0..20 {
        let vg = 0.5 * (lo + hi);
        sim.solve(&[vg, 0.0]).unwrap();
        let logn = sim.ln_densities();
        let sheet: f64 = logn[0].iter().enumerate().filter(|(i, _)| sim.geometry.semi[*i]).map(|(i, n)| n.exp() * sim.geometry.area[i]).sum();
        let ix = (0..sim.device.nodes()).filter(|i| sim.geometry.semi[*i]).max_by(|&a, &b| logn[0][a].total_cmp(&logn[0][b])).unwrap();
        peak = sim.device.y[ix / sim.device.nx()] - tox;
        field = sim.contact_charges()[0] / sim.material.eps;
        if sheet < 1e10 { lo = vg; } else { hi = vg; }
    }
    (0.5 * (lo + hi), peak, field)
}

/// The six conduction valleys on (100) silicon, as the mass across the
/// interface and the number of valleys times the mass along it: two valleys
/// have the longitudinal mass across it and four the transverse one.
fn valleys() -> [(f64, f64); 2] {
    [(0.916, 2.0 * 0.19), (0.19, 4.0 * (0.916f64 * 0.19).sqrt())]
}

/// hbar^2/2m of the free electron (eV cm^2).
const KINETIC: f64 = 1e4 * 1.054571817e-34 * 1.054571817e-34 / (2.0 * 9.1093837e-31 * Q);

#[test]
fn confinement_displaces_the_charge_and_raises_the_threshold_of_a_mos_capacitor() {
    // The subbands of a triangular well are the zeros of the Airy function.
    let zeros = [2.338107, 4.087949, 5.520560, 6.786708, 7.944134, 9.022651, 10.040174, 11.008524, 11.936016, 12.828777];
    for t in [300.0, 4.2] {
        let (classical, _, weak) = inversion_threshold(t, false);
        let (quantum, peak, field) = inversion_threshold(t, true);
        let vt = 8.617333262e-5 * t;
        // The Fermi level above the surface edge that holds 1e10 cm^-2, in subbands and in a classical gas.
        let level = |sheet: &dyn Fn(f64) -> f64| {
            let (mut lo, mut hi) = (-1.0, 1.0);
            for _ in 0..60 { let mid = 0.5 * (lo + hi); if sheet(mid) < 1e10 { lo = mid } else { hi = mid } }
            lo
        };
        let subbands = |mu: f64| -> f64 {
            valleys().iter().map(|(across, along)| {
                let scale = (KINETIC / across * field * field).cbrt();
                along / (2.0 * std::f64::consts::PI * KINETIC) * vt * zeros.iter().map(|z| ((mu - z * scale) / vt).exp().ln_1p()).sum::<f64>()
            }).sum()
        };
        let nc = 2.86e19 * (t / 300.0).powf(1.5);
        let gas = |mu: f64| -> f64 {
            let h = 0.005;
            let sum: f64 = (0..12000).map(|k| h * (f64::from(k) + 0.5)).map(|x| h * x.powf(1.5) / ((x - mu / vt).exp() + 1.0)).sum();
            nc * vt / weak * sum / (0.75 * std::f64::consts::PI.sqrt())
        };
        let bending = level(&subbands) - level(&gas);
        // The oxide takes the rest of the gate voltage.
        let shift = quantum - classical - (field - weak) * 2.5e-7 * 11.7 / 3.9;
        let depth = (2.338107 - 1.018793) * (KINETIC / 0.916 / field).cbrt();
        println!("Quantum {t} K: classical Vt {classical:.6}, quantum Vt {quantum:.6}, shift {:.6} V, of which silicon {shift:.6}, triangular well {bending:.6} V; peak {:.4} nm, Airy {:.4} nm",
            quantum - classical, peak * 1e7, depth * 1e7);
        assert!((shift / bending - 1.0).abs() < 0.05);
        assert!((peak / depth - 1.0).abs() < 0.2);
    }
}

#[test]
fn a_flat_film_holds_the_subbands_of_a_square_well_and_turns_classical_with_its_thickness() {
    // Between two hard walls an almost empty film holds g m kT/(pi hbar^2) exp(-n^2 E1/kT) in each subband.
    for (t, thickness) in [(300.0, 5e-7), (300.0, 1e-6), (300.0, 2e-6), (300.0, 1e-5), (77.0, 5e-7), (77.0, 2e-6)] {
        let vt = 8.617333262e-5 * t;
        let nc = 2.0 * (6.0 * 0.19 * 0.916f64.sqrt()) * (vt / (4.0 * std::f64::consts::PI * KINETIC)).powf(1.5);
        let film = Layer { spacing: Some(thickness / 100.0), max_spacing: Some(5e-8f64.min(thickness / 40.0)), ..layer("silicon", thickness, 0.0, 1e10) };
        let device = Stack { gate_barrier: 0.56, ..stack(vec![layer("oxide", 2e-7, 0.0, 0.0), film, layer("oxide", 2e-7, 0.0, 0.0)], "top", "back") };
        let material = Material::silicon(t, &Physics { quantum: true, nc: Some(nc), ..textbook() }).unwrap();
        let mut sim = Simulation::new(device.build().unwrap(), material, Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
        sim.solve(&[0.0, 0.0]).unwrap();
        let logs = sim.ln_densities();
        // The film is flat within microvolts, and its edge at each point gives the classical density.
        let sheet: f64 = (0..sim.device.nodes()).filter(|&i| sim.geometry.semi[i])
            .map(|i| (logs[0][i] - sim.state.psi[i] / vt).exp() * sim.geometry.area[i]).sum();
        let well: f64 = valleys().iter().map(|(across, along)| {
            let ground = KINETIC / across * (std::f64::consts::PI / thickness).powi(2);
            along * vt / (2.0 * std::f64::consts::PI * KINETIC) * (1..400).map(|n| (-f64::from(n * n) * ground / vt).exp()).sum::<f64>()
        }).sum();
        let shift = |sheet: f64| 1e3 * vt * (nc * thickness / sheet).ln();
        println!("{t} K, {:.0} nm film: shift {:.3} mV, square well {:.3} mV", thickness * 1e7, shift(sheet), shift(well));
        assert!((shift(sheet) - shift(well)).abs() < 0.2);
    }
}

#[test]
fn quantized_channel_transport_converges_from_room_temperature_to_millikelvin() {
    for t in [300.0, 77.0, 4.2, 1.0, 0.1] {
        let spec = Spec { temperature: t, physics: Physics { quantum: true, tail_width: 0.0035, ..Default::default() },
            structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
        let mut sim = simulation(&spec).unwrap();
        let effort = sim.solve(&[0.0, 0.01, 0.6, 0.0]).unwrap();
        let currents = sim.terminals();
        println!("Quantum MOSFET {t} K, Vg 0.6 V: Id {:.6e}, {} rounds, {} retries", currents[1].current, effort.rounds, effort.retries);
        assert!(currents[1].current > 0.0 && (currents[1].ln_current - currents[0].ln_current).abs() < 1e-5);
    }
}

#[test]
fn the_capacitance_includes_the_response_of_the_confined_subbands() {
    let m = Material::silicon(4.2, &Physics { quantum: true, ..Default::default() }).unwrap();
    let d = stack(vec![layer("oxide", 2.5e-7, 0.0, 0.0), layer("silicon", 1.5e-5, 0.0, 5e17)], "g", "b").build().unwrap();
    let mut sim = Simulation::new(d, m, Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
    sim.solve(&[0.6, 0.0]).unwrap();
    let c = sim.capacitance().unwrap()[0][0];
    sim.solve(&[0.60001, 0.0]).unwrap();
    let hi = sim.contact_charges()[0];
    sim.solve(&[0.59999, 0.0]).unwrap();
    let lo = sim.contact_charges()[0];
    println!("4.2 K quantum Cgg {c:e}, charge difference {:e}", (hi-lo)/2e-5);
    assert!((c / ((hi-lo)/2e-5) - 1.0).abs() < 1e-3);
}

#[test]
fn room_temperature_inversion_mobility_follows_the_measured_universal_curve() {
    // Takagi et al. (1994), doi:10.1109/16.337449. Electron data read
    // from the open circles in Sano (2026), arXiv:2604.22155v2 Fig. 4(b).
    let measured = [(0.100, 708.), (0.201, 581.), (0.301, 523.), (0.402, 488.), (0.502, 429.),
        (0.602, 386.), (0.703, 369.), (0.802, 332.), (0.901, 303.), (1.000, 272.)];
    let m = Material::silicon(300.0, &Physics::default()).unwrap();
    let mut si = layer("silicon", 6e-5, 0.0, 1e16);
    si.spacing = Some(5e-9);
    si.max_spacing = Some(5e-7);
    let d = stack(vec![layer("oxide", 2.5e-7, 0.0, 0.0), si], "gate", "body").build().unwrap();
    let mut sim = Simulation::new(d, m.clone(), Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
    let mut curve = vec![];
    for k in 0..=80 {
        sim.solve(&[0.025 * k as f64 - 0.15, 0.0]).unwrap();
        let log = sim.ln_densities();
        let sheet: f64 = log[0].iter().zip(&sim.geometry.area).filter(|(_, a)| **a > 0.0).map(|(l, a)| l.exp() * a).sum();
        // Sano Eq. (31), Eeff = q(Ndep + Ns/2)/eps, with the total
        // semiconductor sheet charge obtained independently from gate flux.
        let field = 1e-6 * (sim.contact_charges()[0] - 0.5 * Q * sheet) / m.eps;
        curve.push((field, sim.effective_mobility().0[0]));
    }
    for (field, reference) in measured {
        let w = curve.windows(2).find(|w| w[0].0 <= field && w[1].0 >= field).unwrap();
        let mu = w[0].1 + (w[1].1 - w[0].1) * (field - w[0].0) / (w[1].0 - w[0].0);
        let error = mu / reference - 1.0;
        println!("Takagi {field:.3} MV/cm: measured {reference:.0}, calculated {mu:.1}, error {:.1}%", error * 100.0);
        assert!(error.abs() < 0.15);
    }
}

#[test]
fn a_narrow_edge_band_holds_the_local_swing_as_the_device_cools() {
    use electronsim_device::traps::{InterfaceTraps, TrapBand};
    // A fixed sheet population (5e11/cm²), concentrated within 1 micro-eV
    // of Ec. Through partial trap filling, dQit/dpsi rises as T falls.
    // One mobility at every density: the swing is that of the charge.
    let trap = TrapBand { edge: 5e17, width: 1e-6, ..Default::default() };
    let mut swings = vec![];
    for t in [77.0, 4.2, 1.0, 0.1] {
        let spec = Spec { temperature: t, physics: Physics { interface_traps: Some(InterfaceTraps { acceptor: trap, ..Default::default() }), mobility_model: electronsim_device::mobility::MobilityModel::Constant, ..Default::default() },
            structure: Structure::Mosfet(Mosfet::default()), controls: Controls::default(), bias: vec![] };
        let mut sim = simulation(&spec).unwrap();
        sim.solve(&[0.0, 0.001, 0.340, 0.0]).unwrap();
        let first = sim.terminals()[1].ln_current;
        sim.solve(&[0.0, 0.001, 0.345, 0.0]).unwrap();
        let swing = 5.0 * LN_10 / (sim.terminals()[1].ln_current - first);
        println!("Narrow edge DOS, 0.340–0.345 V, {t} K: {swing:.3} mV/dec");
        swings.push(swing);
    }
    assert!(swings[0] > 1.5 * swings[1] && swings[1] > 30.0);
    assert!(swings[2..].iter().all(|s| (s / swings[1] - 1.0).abs() < 0.1));
}

#[test]
fn cooling_increases_the_peak_channel_mobility_in_inversion() {
    let mos = Mosfet::default();
    let mut peak = vec![];
    for t in [300.0, 4.2] {
        let spec = Spec { temperature: t, physics: Physics::default(), structure: Structure::Mosfet(mos.clone()), controls: Controls::default(), bias: vec![] };
        let mut sim = simulation(&spec).unwrap();
        let i = sim.device.node(sim.device.nx()/2, mos.oxide_lines);
        let mut best = (0.0, 0.0);
        for k in 0..=60 {
            let vg = 0.02 * k as f64;
            sim.solve(&[0.0, 0.001, vg, 0.0]).unwrap();
            if sim.ln_densities()[0][i] >= mos.substrate_doping.ln() {
                let mu = sim.effective_mobility().0[0];
                if mu > best.1 { best = (vg, mu); }
            }
        }
        println!("Peak inversion mobility {t} K: {:.1} cm²/Vs at {:.2} V", best.1, best.0);
        peak.push(best.1);
    }
    println!("4.2 K / 300 K peak inversion mobility: {:.4}", peak[1] / peak[0]);
    // Paired peak effective mobilities, read from measured curves for bulk
    // silicon controls. Wong et al., SISPAD 2023, Fig. 4 (STD): ~1920/425.
    // Thomas, Warwick PhD thesis (2011), Fig. 5.19, (100): ~3150/455.
    // The thesis labels the liquid-helium measurement "4 K" (Sec. 3.2).
    assert!((4.5..=7.0).contains(&(peak[1] / peak[0])));
}

#[test]
fn the_clean_finite_device_has_a_bounded_low_temperature_mobility() {
    let mut values = vec![];
    for t in [0.1, 0.01] {
        let m = Material::silicon(t, &Physics::default()).unwrap();
        let d = stack(vec![layer("silicon", 1e-5, 0.0, 0.0)], "a", "b").build().unwrap();
        let mut sim = Simulation::new(d, m, Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
        sim.solve(&[0.0; 2]).unwrap();
        values.push(sim.effective_mobility().0[0]);
    }
    assert!(values[0].is_finite() && (values[0]/values[1]-1.0).abs() < 1e-9);
}

#[test]
fn a_single_reservoir_keeps_a_frozen_capacitor_in_equilibrium_at_each_gate_bias() {
    let d = stack(vec![layer("oxide", 3e-6, 0.0, 0.0), layer("silicon", 8e-5, 0.0, 1e16)], "g", "b").build().unwrap();
    let m = Material::silicon(0.1, &Physics::default()).unwrap();
    let mut sim = Simulation::new(d, m, Controls { carriers: Some("np".into()), ..Default::default() }).unwrap();
    for vg in [-0.5, 0.6] {
        sim.solve(&[vg, 0.0]).unwrap();
        let c = sim.capacitance().unwrap();
        assert!(c[0][0] > 0.0 && (c[0][0] + c[0][1]).abs() < 1e-10 * c[0][0]);
        assert!(sim.terminals().iter().all(|terminal| terminal.current == 0.0));
    }
}

/// Resistivity in ohm cm of donor- or acceptor-doped silicon.
fn resistivity(kind: &str, doping: f64, t: f64) -> f64 {
    let out = electronsim_device::thermoelectric::silicon_json(&serde_json::json!({kind: doping, "temperature": [t]}).to_string()).unwrap();
    100.0 / serde_json::from_str::<serde_json::Value>(&out).unwrap()["electrical"][0].as_f64().unwrap()
}

#[test]
fn bulk_resistivity_follows_the_measurements_from_light_doping_to_the_metal() {
    // Thurber, Mattis, Liu and Filliben (1981), NBS Special Publication
    // 400-64, 300 K: phosphorus and boron at 1e14, 1e15 ... 1e20 cm^-3.
    let measured = [("donors", [44.23, 4.616, 0.5372, 0.0854, 0.02356, 0.005796, 0.0007743]),
        ("acceptors", [134.7, 13.69, 1.485, 0.2066, 0.04374, 0.00888, 0.001179])];
    for (kind, values) in measured {
        for (k, reference) in values.into_iter().enumerate() {
            let n = 10f64.powi(14 + k as i32);
            let error = resistivity(kind, n, 300.0) / reference - 1.0;
            println!("{kind} {n:e}: {:.1}%", 100.0 * error);
            assert!(error.abs() < 0.10, "{kind} {n:e}: {error}");
        }
    }
}

#[test]
fn bulk_resistivity_follows_the_measurements_on_cooling() {
    // Read from Fig. 8 of Li (1977), NBS Special Publication 400-33
    // (phosphorus), and Fig. 6 of Li (1979), 400-47 (boron).
    let measured: [(&str, f64, &[(f64, f64)]); 7] = [
        ("donors", 9e15, &[(100.8, 0.1597), (203.8, 0.276), (299.9, 0.567), (400.7, 1.021)]),
        ("donors", 2e17, &[(102.6, 0.05143), (179.7, 0.04002), (300.8, 0.05199), (400.3, 0.07281)]),
        ("donors", 1e18, &[(100.8, 0.0451), (201.8, 0.02356), (300.0, 0.02162), (383.4, 0.02541)]),
        ("donors", 2.5e18, &[(100.6, 0.02443), (188.1, 0.01608), (300.3, 0.01388), (400.5, 0.01441)]),
        ("acceptors", 5.6e16, &[(98.8, 0.1627), (200.6, 0.1873), (251.5, 0.2519), (398.5, 0.5226)]),
        ("acceptors", 7e17, &[(99.6, 0.07142), (200.3, 0.04728), (300.3, 0.05716), (398.8, 0.06744)]),
        ("acceptors", 3.2e18, &[(98.2, 0.03491), (199.8, 0.02212), (325.7, 0.02112), (398.9, 0.02386)]),
    ];
    let mut squares = vec![];
    for (kind, n, points) in measured {
        for (t, reference) in points {
            let error = (resistivity(kind, n, *t) / reference).ln();
            println!("{kind} {n:e} {t} K: {:.1}%", 100.0 * error.exp_m1());
            assert!(error.abs() < if *t > 250.0 { 0.18 } else { 0.55 }, "{kind} {n:e} {t} K: {error}");
            squares.push(error * error);
        }
    }
    let rms = (squares.iter().sum::<f64>() / squares.len() as f64).sqrt();
    println!("rms {:.1}%", 100.0 * rms);
    assert!(rms < 0.20);
}

#[test]
fn a_metal_keeps_its_resistivity_down_to_zero_temperature() {
    // Prunnila et al. (2005), arXiv:cond-mat/0506045v2, Table I: silicon
    // heavily doped with phosphorus at 1.5 K, mOhm cm.
    for (n, reference) in [(3.5e19, 1.04), (6.7e19, 0.63), (1.2e20, 0.51), (1.6e20, 0.44)] {
        let cold = 1e3 * resistivity("donors", n, 1.5);
        println!("{n:e}: {cold:.2} against {reference}");
        assert!((cold / reference).ln().abs() < 0.40);
        assert!((1e3 * resistivity("donors", n, 4.2) / cold - 1.0).abs() < 0.01);
    }
}

#[test]
fn a_doped_channel_follows_the_measured_mobility_once_it_is_screened() {
    // Takagi et al. (1994) on 3e17 cm^-3 at 300 K, read from the vector
    // paths of Fig. 1 of arXiv:cond-mat/0411340. Below 400 kV/cm the
    // measured mobility falls off faster than the calculated one.
    let measured = [(416., 447.9), (480.6, 443.9), (572.2, 430.5), (698.1, 369.6), (801.9, 338.4), (907.8, 302.3), (1018.3, 270.1)];
    let m = Material::silicon(300.0, &Physics::default()).unwrap();
    let mut si = layer("silicon", 4e-5, 0.0, 3e17);
    si.spacing = Some(5e-9);
    si.max_spacing = Some(5e-7);
    let d = stack(vec![layer("oxide", 5e-7, 0.0, 0.0), si], "gate", "body").build().unwrap();
    let mut sim = Simulation::new(d, m, Controls { carriers: Some("none".into()), ..Default::default() }).unwrap();
    let mut curve = vec![];
    for k in 0..=76 {
        sim.solve(&[0.05 * k as f64, 0.0]).unwrap();
        let (mu, field) = sim.effective_mobility();
        curve.push((field[0] * 1e-3, mu[0]));
    }
    for (field, reference) in measured {
        let w = curve.windows(2).find(|w| w[0].0 <= field && w[1].0 >= field).unwrap();
        let mu = w[0].1 + (w[1].1 - w[0].1) * (field - w[0].0) / (w[1].0 - w[0].0);
        println!("3e17, {field:.0} kV/cm: measured {reference:.0}, calculated {mu:.1}, error {:.1}%", 100.0 * (mu / reference - 1.0));
        assert!((mu / reference - 1.0).abs() < 0.16);
    }
}

#[test]
fn hole_inversion_mobility_follows_takagis_measured_curve() {
    // Takagi et al. (1994), Fig. 2, lower branch, 300 K, (100) silicon.
    let measured = [(0.1,177.),(0.2,131.),(0.3,110.),(0.4,96.),(0.5,85.),
        (0.6,76.),(0.7,69.),(0.8,63.),(0.9,58.),(0.95,56.)];
    let m = Material::silicon(300.0, &Physics::default()).unwrap();
    let mut si = layer("silicon", 6e-5, 7.8e15, 0.0);
    si.spacing = Some(5e-9);
    si.max_spacing = Some(5e-7);
    let mut mos = stack(vec![layer("oxide",2.5e-7,0.0,0.0),si],"gate","body");
    mos.gate_barrier = m.gap;
    let mut sim = Simulation::new(mos.build().unwrap(),m.clone(),Controls::default()).unwrap();
    let mut curve = vec![];
    for k in 0..=140 {
        sim.solve(&[0.1-0.025*k as f64,0.0]).unwrap();
        let log = sim.ln_densities();
        let sheet: f64 = log[1].iter().zip(&sim.geometry.area).filter(|(_,a)| **a>0.0).map(|(l,a)| l.exp()*a).sum();
        let field = 1e-6*(-sim.contact_charges()[0] - (2.0/3.0)*Q*sheet)/m.eps;
        curve.push((field,sim.effective_mobility().0[1]));
    }
    let mut worst: f64 = 0.0;
    for (field, reference) in measured {
        let w = curve.windows(2).find(|w| w[0].0 <= field && field <= w[1].0).unwrap();
        let mu = w[0].1+(w[1].1-w[0].1)*(field-w[0].0)/(w[1].0-w[0].0);
        println!("Hole {field:.2} MV/cm: {mu:.1} vs {reference}");
        worst = worst.max((mu/reference-1.0).abs());
    }
    assert!(worst < 0.15, "maximum relative error {worst}");
}

#[test]
fn complementary_devices_mirror_when_the_carrier_parameters_match() {
    let physics = Physics { nc: Some(2.5e19), nv: Some(2.5e19), hole_mobility: 400., ..textbook() };
    let mut curves = vec![];
    for (channel,sign) in [("n",1.),("p",-1.)] {
        let spec = Spec {temperature:300., physics:physics.clone(), controls:Controls::default(), bias:vec![],
            structure:Structure::Mosfet(Mosfet { channel:channel.into(),..Default::default() })};
        let mut sim = simulation(&spec).unwrap();
        let mut curve = vec![];
        for gate in [0.,0.2,0.4,0.6] {
            sim.solve(&[0.,sign*0.01,sign*gate,0.]).unwrap();
            curve.push(sign*sim.terminals()[1].current);
        }
        curves.push(curve);
    }
    for (n,p) in curves[0].iter().zip(&curves[1]) { assert!((p/n-1.0).abs()<1e-5); }
}

#[test]
fn the_back_gate_moves_the_front_inversion_threshold_by_the_series_capacitance_ratio() {
    use electronsim_device::device::Soi;
    let film = Soi { mosfet: Mosfet { substrate_doping: 1e14, ..Default::default() }, ..Default::default() };
    for t in [300.,4.2] {
        let spec = Spec { temperature:t, physics:Physics::default(), structure:Structure::Soi(film.clone()),
            controls:Controls { carriers:Some("none".into()),..Default::default() }, bias:vec![] };
        let mut sim = simulation(&spec).unwrap();
        let i = sim.device.node(sim.device.nx()/2,film.mosfet.oxide_lines);
        let mut threshold = |back| {
            // Classical strong-inversion criterion at the front face: n = Na.
            let (mut low,mut high) = (0.,1.);
            for _ in 0..32 {
                let v = (low+high)/2.;
                sim.solve(&[0.,0.,v,back]).unwrap();
                if sim.ln_densities()[0][i] > film.mosfet.substrate_doping.ln() { high=v; } else { low=v; }
            }
            (low+high)/2.
        };
        let measured = (threshold(0.02)-threshold(-0.02))/0.04;
        let expected = -film.mosfet.oxide_thickness/(film.buried_oxide+film.film_thickness*3.9*EPS0/sim.material.eps);
        println!("SOI body factor {t} K: {measured:.6}, divider {expected:.6}");
        assert!((measured/expected-1.).abs()<0.05);
    }
}

#[test]
fn quantum_film_charge_gives_the_square_well_ground_energy() {
    use electronsim_device::device::Soi;
    // Both work functions align to a flat band in an almost empty film.
    // At 4.2 K the second subband is thermally inaccessible. The sheet
    // density divided by the 2-D DOS then gives the first subband energy.
    let t = 4.2;
    let film = Soi { film_thickness:5e-7, mosfet:Mosfet {substrate_doping:1e10, ..Default::default()}, ..Default::default() };
    let spec = Spec { temperature:t, physics:Physics { quantum:true,..Default::default() }, structure:Structure::Soi(film.clone()),
        controls:Controls {carriers:Some("none".into()),..Default::default()}, bias:vec![] };
    let sim = simulation(&spec).unwrap();
    let nx = sim.device.nx();
    let ix = nx/2;
    let dx = (sim.device.x[ix+1]-sim.device.x[ix-1])/2.;
    let logs = sim.ln_densities();
    let terms: Vec<_> = (ix..sim.device.nodes()).step_by(nx).filter(|&i| sim.geometry.semi[i]).map(|i| logs[0][i]+(sim.geometry.area[i]/dx).ln()).collect();
    let top = terms.iter().copied().fold(f64::NEG_INFINITY,f64::max);
    let sheet = top + terms.iter().map(|v|(v-top).exp()).sum::<f64>().ln();
    let hbar: f64 = 1.054571817e-34;
    let mass = 9.1093837e-31;
    let dos = 2.*0.19*mass*Q*1e-4/(std::f64::consts::PI*hbar*hbar);
    let edge = -sim.state.psi[sim.device.node(ix,film.mosfet.oxide_lines)];
    let energy = -sim.material.vt*(sheet-(dos*sim.material.vt).ln())-edge;
    let estimate = (std::f64::consts::PI*hbar/(film.film_thickness*0.01)).powi(2)/(2.*0.916*mass*Q);
    println!("SOI 5 nm film: {energy:.6} eV, square well {estimate:.6} eV");
    assert!((energy/estimate-1.).abs()<0.2);
}

#[test]
fn capacitor_displacement_current_approaches_static_charge_and_traps_relax() {
    use electronsim_device::traps::{InterfaceTraps,TrapBand};
    let stack = stack(vec![layer("oxide",3e-6,0.,0.), layer("silicon",1e-5,0.,1e17)],"gate","body");
    let tau = 1e-4;
    let mut values = vec![];
    for dit in [0.,1e12] {
        let physics = Physics { interface_traps:Some(InterfaceTraps { time_constant:tau,acceptor:TrapBand { uniform:dit,..Default::default() },..Default::default() }), ..textbook() };
        let mut sim = Simulation::new(stack.build().unwrap(),Material::silicon(300.,&physics).unwrap(),Controls::default()).unwrap();
        sim.solve(&[-0.5,0.]).unwrap();
        let cv = sim.capacitance().unwrap();
        let pole = 1./(std::f64::consts::TAU*tau);
        // Hold carrier quasi-Fermi levels at the reservoir to isolate the trap pole.
        sim.controls.carriers = Some("none".into());
        let spectrum = sim.admittance(&[pole*1e-4,pole,pole*1e4]).unwrap();
        let caps:Vec<_> = spectrum.iter().map(|s| s.y[0][0].im/(std::f64::consts::TAU*s.frequency)).collect();
        let s = &spectrum[0];
        for (i,row) in cv.iter().enumerate() {
            for (j,v) in row.iter().enumerate() {
                assert!((s.y[i][j].im/(std::f64::consts::TAU*s.frequency)-v).abs()<0.01*cv[0][0]);
            }
        }
        // The metal of the gate holds its terminal charge.
        assert!((s.charge_response[0][0].re/cv[0][0]-1.).abs()<0.01);
        for s in &spectrum {
            assert!((s.y[0][0]+s.y[1][0]).norm()<1e-6*s.y[0][0].norm());
        }
        println!("AC Dit={dit:e}, QS {:.6e}, gate capacitances {caps:?}",cv[0][0]);
        values.push(caps);
    }
    assert!(values[1][0]>1.05*values[0][0]);
    assert!((values[1][1]-values[1][2])/(values[1][0]-values[1][2])>0.35);
    assert!((values[1][1]-values[1][2])/(values[1][0]-values[1][2])<0.85);
}

#[test]
fn a_gate_step_conserves_terminal_current_and_reaches_the_static_gate_charge() {
    use electronsim_device::solve::dynamics::TransientControls;
    let stack = stack(vec![layer("oxide",5e-7,0.,0.),layer("silicon",2e-5,1e18,0.)],"gate","body");
    for t in [300.,4.2] {
        // Metallic reservoir and majority accumulation. Minority carriers
        // remain explicit continuity unknowns, including subnormal densities.
        let physics = Physics {incomplete_ionization:false,recombination:false,..Default::default()};
        let mut sim = Simulation::new(stack.build().unwrap(),Material::silicon(t,&physics).unwrap(),Controls::default()).unwrap();
        sim.solve(&[0.,0.]).unwrap();
        let min = sim.ln_densities()[1].iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY,f64::min)/LN_10;
        let trace = sim.transient(&[vec![0.01,0.]],&TransientControls {duration:2e-10,tolerance:2e-5}).unwrap();
        let last = trace.last().unwrap();
        sim.solve(&[0.01,0.]).unwrap();
        let expected = sim.contact_charges()[0]-trace[0].charge[0];
        let error = (last.transferred[0]/expected-1.).abs();
        let mut imbalance = 0.0f64;
        for p in &trace[1..] {
            imbalance = imbalance.max((p.transferred[0]+p.transferred[1]).abs()/expected.abs());
        }
        let peak = trace[1..].iter().map(|p|p.current[0].abs()).fold(0.0,f64::max);
        let step_imbalance = trace[1..].iter().map(|p|(p.current[0]+p.current[1]).abs()/peak).fold(0.0,f64::max);
        println!("Gate step {t} K, minority log10 {min:.1}, steps {}, gate {:.6e}, body {:.6e}, DC change {expected:.6e}, relative imbalance {imbalance:.2e}, max step KCL / peak current {step_imbalance:.2e}",trace.len()-1,last.transferred[0],last.transferred[1]);
        assert!(error<0.01 && imbalance<1e-6 && step_imbalance<1e-6);
        assert_eq!(last.time,2e-10);
        if t<10. { assert!(min< -300.); }
    }
}

#[test]
fn the_resistor_admittance_has_ohmic_conductance_and_dielectric_displacement() {
    let m = Material::silicon(300.,&textbook()).unwrap();
    let d = stack(vec![layer("silicon",1e-4,1e17,0.)],"a","b").build().unwrap();
    let mut sim = Simulation::new(d,m.clone(),Controls::default()).unwrap();
    sim.solve(&[0.,0.]).unwrap();
    let s = sim.admittance(&[1e3,1e7]).unwrap();
    let cv = sim.capacitance().unwrap();
    for (i,row) in cv.iter().enumerate() {
        for (j,&c) in row.iter().enumerate() {
            assert!((s[0].y[i][j].im/(std::f64::consts::TAU*1e3*c)-1.).abs()<0.01);
        }
    }
    let g = Q*400.*1e17/1e-4;
    let w = std::f64::consts::TAU*1e7;
    assert!((s[1].y[0][0].re/g-1.).abs()<1e-8);
    assert!((s[1].y[0][0].im/(w*m.eps/1e-4)-1.).abs()<1e-8);
}

#[test]
fn joule_heat_flows_through_the_lattice_and_the_contact_to_the_bath() {
    use electronsim_device::solve::thermal::ThermalControls;
    let device = stack(vec![layer("silicon",1e-4,1e19,0.)],"a","b").build().unwrap();
    for t in [1.0,4.2,300.] {
        let m = Material::silicon(t,&Physics::default()).unwrap();
        let contacts = [("b".into(),0.01)].into_iter().collect();
        let mut sim = Simulation::new(device.clone(),m,Controls {thermal:Some(ThermalControls {contacts,thin_film:false,interface_resistivity:0.}),..Default::default()}).unwrap();
        sim.solve(&[0.005,0.]).unwrap();
        let heat = sim.heat.as_ref().unwrap();
        let hot = heat.temperature[0].unwrap();
        let sink = heat.temperature.last().unwrap().unwrap();
        println!("Heat stack {t} K: hot {hot:.8} K, sink {sink:.8} K, electrical {:.6e}, lattice {:.6e}, bath {:.6e} W/cm2",heat.terminal_power,heat.joule_power,heat.heat_out["b"]);
        assert!(hot>sink && sink>t);
        assert!(((sink-t)/(0.01*heat.terminal_power)-1.).abs()<0.01);
        assert!((heat.joule_power/heat.terminal_power-1.).abs()<0.01);
        assert!((heat.heat_out["b"]/heat.joule_power-1.).abs()<0.01);
    }
}

#[test]
fn a_resistor_keeps_the_bath_temperature_at_rest_and_its_heat_balance_under_bias() {
    use electronsim_device::solve::thermal::ThermalControls;
    // Between two ends at the bath temperature the middle is warmer by
    // V^2 sigma/(8 kappa). Silicon conducts 1.48 W/(cm K) at 300 K.
    let sigma = Q*400.*1e17;
    for micrometres in [2.,15.,20.,30.] {
        let length = micrometres*1e-4;
        let bar = stack(vec![layer("silicon",length,1e17,0.)],"a","b").build().unwrap();
        let contacts = [("a".into(),0.),("b".into(),0.)].into();
        let controls = Controls {thermal:Some(ThermalControls {contacts,thin_film:false,interface_resistivity:0.}),..Default::default()};
        let mut sim = Simulation::new(bar,Material::silicon(300.,&textbook()).unwrap(),controls).unwrap();
        for v in [0.,1e-6,0.1,0.] {
            sim.solve(&[v,0.]).unwrap_or_else(|e| panic!("{micrometres} um at {v} V: {e:#}"));
            let heat = sim.heat.as_ref().unwrap();
            let out:f64 = heat.heat_out.values().sum();
            let warmest = heat.temperature.iter().flatten().fold(0.0f64,|a,&t|a.max(t))-300.;
            println!("{micrometres} um at {v} V: {} iterations, {:.6e} W/cm2 in, {out:.6e} out, {warmest:.6e} K",heat.iterations,heat.joule_power);
            if v==0. { assert!(warmest==0. && heat.joule_power<1e-20); } else {
                assert!((heat.joule_power/(v*v*sigma/length)-1.).abs()<1e-3);
                assert!((out/heat.joule_power-1.).abs()<=1e-4);
            }
            if v==0.1 { assert!((warmest/(v*v*sigma/(8.*1.48))-1.).abs()<0.02); }
        }
    }
}

#[test]
fn the_heated_soi_channel_has_a_measured_scale_of_temperature_rise() {
    use electronsim_device::device::Soi;
    use electronsim_device::solve::thermal::ThermalControls;
    // Triantopoulos et al., IEEE TED 66 (2019), Fig. 5(a), 4.2 K, W=10 um:
    // 44 K / 1 mW and 255 K / 10 mW give 440 and 255 K um/mW.
    // Compare the low-power point at the same power per width. The ideal
    // back, source and drain sinks are a boundary assumption of this model.
    let film = Soi { film_thickness:11e-7, buried_oxide:145e-7,
        mosfet:Mosfet { gate_length:50e-7,well_length:70e-7,junction_spacing:3e-7,..Default::default() },..Default::default() };
    let contacts = ["source","drain","back"].map(|s|(s.to_string(),0.)).into_iter().collect();
    let spec = Spec {temperature:4.2,structure:Structure::Soi(film),physics:Physics::default(),bias:vec![],
        controls:Controls { thermal:Some(ThermalControls {contacts,thin_film:true,interface_resistivity:0.}),..Default::default() }};
    let mut sim = simulation(&spec).unwrap();
    sim.solve(&[0.,0.16468,1.3,0.]).unwrap();
    let heat = sim.heat.as_ref().unwrap();
    let p = heat.terminal_power*1e3;
    let rise = heat.channel_temperature.unwrap()-spec.temperature;
    println!("Heated SOI: {p:.6} mW/um, rise {rise:.4} K, Rth W {:.3} K um/mW, bath {:.8e} W, Joule {:.8e} W",rise/p,heat.heat_out.values().sum::<f64>(),heat.joule_power);
    assert!((p/0.1-1.).abs()<0.01 && (255.0..=440.0).contains(&(rise/p)));
    assert!((heat.heat_out.values().sum::<f64>()/heat.terminal_power-1.).abs()<0.01);
}

#[test]
fn local_tail_statistics_agree_with_the_uniform_temperature_table() {
    // A small heated tail-DOS resistor also exercises local-temperature
    // occupancy, transport and the independently summed electrical power.
    let physics = Physics { tail_width:0.0035, ..Default::default() };
    let d = stack(vec![layer("silicon",1e-4,1e19,0.)],"a","b").build().unwrap();
    let spec = || Material::silicon(4.2,&physics).unwrap();
    let mut cold = Simulation::new(d.clone(),spec(),Controls::default()).unwrap();
    cold.solve(&[0.001,0.]).unwrap();
    use electronsim_device::solve::thermal::ThermalControls;
    let contacts = [("a".into(),0.),("b".into(),0.)].into_iter().collect();
    let mut hot = Simulation::new(d,spec(),Controls { thermal:Some(ThermalControls {contacts,thin_film:false,interface_resistivity:0.}),..Default::default() }).unwrap();
    hot.solve(&[0.001,0.]).unwrap();
    assert!((hot.terminals()[0].current/cold.terminals()[0].current-1.).abs()<1e-3);
    assert!(hot.heat.unwrap().iterations>1);
}

#[test]
fn adjoint_diffusion_noise_obeys_nyquist_and_the_ideal_diode_shot_law() {
    use electronsim_device::solve::dynamics::noise::NoiseControls;
    let controls = Controls { noise:Some(NoiseControls { spatial:true,..Default::default() }), frequencies:vec![1.], ..Default::default() };
    for t in [300.,4.2] {
        let physics = Physics { statistics:"fermi".into(), ..textbook() };
        let m = Material::silicon(t,&physics).unwrap();
        let mut slab = layer("silicon",1e-4,1e19,0.);
        slab.spacing=Some(1e-5);
        let mut sim = Simulation::new(stack(vec![slab],"a","b").build().unwrap(),m,controls.clone()).unwrap();
        sim.solve(&[0.,0.]).unwrap();
        let ac = sim.admittance(&[1.]).unwrap().remove(0);
        let noise = ac.noise.unwrap();
        let g = Q*physics.electron_mobility*1e19/1e-4;
        let nyquist = 4.*Q*sim.material.vt*g;
        assert!((noise.current[0][0].re/nyquist-1.).abs()<0.01);
        assert!((noise.current[0][1].re/nyquist+1.).abs()<0.01);
        let sum:f64 = noise.nodes.iter().map(|n| n[0][0].re).sum();
        assert!((sum/noise.current[0][0].re-1.).abs()<1e-10);
    }
    let diode = stack(vec![layer("silicon",2e-4,0.,1e17),layer("silicon",2e-4,1e17,0.)],"p","n");
    let mut sim = Simulation::new(diode.build().unwrap(),Material::silicon(300.,&textbook()).unwrap(),controls).unwrap();
    sim.solve(&[0.35,0.]).unwrap();
    let shot = 2.*Q*sim.terminals()[0].current;
    let ac = sim.admittance(&[1.]).unwrap().remove(0);
    assert!((ac.noise.unwrap().current[0][0].re/shot-1.).abs()<0.05);
}

#[test]
fn the_conductance_of_a_blocking_device_is_not_lost_beside_its_susceptance() {
    use electronsim_device::solve::dynamics::noise::NoiseControls;
    // Without recombination the current of a junction is the diffusion of the
    // minority carriers across both neutral sides: q ni^2 mu/(N W) each.
    let m = Material::silicon(300.,&textbook()).unwrap();
    let (doping,thickness) = (1e17,5e-4);
    let mut layers = vec![layer("silicon",thickness,0.,doping),layer("silicon",thickness,doping,0.)];
    for l in &mut layers { l.spacing=Some(1e-7); l.max_spacing=Some(1e-6); }
    let pairs = (m.ln_states[0]+m.ln_states[1]-m.gap/m.vt).exp();
    let depleted = (4.*m.eps*m.vt*(doping*doping/pairs).ln()/(Q*doping)).sqrt()/2.;
    let mobility = [m.physics.electron_mobility,m.physics.hole_mobility];
    let g = Q*pairs*(mobility[0]+mobility[1])/(doping*(thickness-depleted));
    let resistance = (thickness-depleted)*(1./mobility[0]+1./mobility[1])/(Q*doping);
    let mut sim = Simulation::new(stack(layers,"p","n").build().unwrap(),m,Controls {noise:Some(NoiseControls::default()),frequencies:vec![1.,1e3],..Default::default()}).unwrap();
    sim.solve(&[0.,0.]).unwrap();
    for s in sim.admittance(&[1.,1e3]).unwrap() {
        let noise = &s.noise.as_ref().unwrap().current;
        println!("Diode at {:e} Hz: Y {:?}, static conductance {g:e}, S/4kT {:e}",s.frequency,s.y[0][0],noise[0][0].re/(4.*Q*sim.material.vt));
        assert!(s.y[0][0].im>1e4*g*s.frequency/1e3);
        // The capacitance charges through the resistance of the neutral sides.
        let g = g+s.y[0][0].im.powi(2)*resistance;
        for (i,j,sign) in [(0,0,1.),(0,1,-1.),(1,0,-1.),(1,1,1.)] {
            assert!((s.y[i][j].re/(sign*g)-1.).abs()<0.01);
            assert!((noise[i][j].re/(4.*Q*sim.material.vt*s.y[i][j].re)-1.).abs()<1e-6);
        }
    }
    // A transistor that is off at 77 K. The gate is only a susceptance.
    let m = Material::silicon(77.,&Physics::default()).unwrap();
    let device = Mosfet::default().build(m.gap).unwrap();
    let controls = Controls {noise:Some(NoiseControls::default()),frequencies:vec![1.,1e6],..Default::default()};
    let mut sim = Simulation::new(device,m,controls).unwrap();
    sim.solve(&[0.;4]).unwrap();
    for s in sim.admittance(&[1.,1e6]).unwrap() {
        let noise = &s.noise.as_ref().unwrap().current;
        println!("Transistor at {:e} Hz: drain {:?}, S/4kT {:e}",s.frequency,s.y[1][1],noise[1][1].re/(4.*Q*sim.material.vt));
        assert!(s.y[1][1].im>1e5*s.y[1][1].re && s.y[1][1].re>0.);
        for i in 0..4 {
            let sum:f64 = (0..4).map(|j|s.y[j][i].re).sum();
            assert!(sum.abs()<1e-6*s.y[i][i].re,"column {i}: {sum:e}");
            for j in 0..4 {
                let nyquist = (s.y[i][j]+s.y[j][i].conj())*(2.*Q*sim.material.vt);
                assert!((noise[i][j]-nyquist).norm()<1e-6*(noise[i][i].re*noise[j][j].re).sqrt(),"{i},{j}: {:?} for {nyquist:?}",noise[i][j]);
            }
        }
    }
}

fn volume_bar(length:f64,height:f64,width:f64) -> electronsim_device::device::Device {
    use electronsim_device::device::{Cell,Contact,Device};
    let x:Vec<_>=(0..=8).map(|i|length*i as f64/8.).collect();
    let y=vec![0.,0.2*height,height];
    let z=vec![0.,0.4*width,width];
    let (nx,ny,nz)=(x.len(),y.len(),z.len());
    let contacts=[("a",0),("b",nx-1)].map(|(name,ix)|Contact {name:name.into(),barrier:None,
        nodes:(0..ny*nz).map(|i|i*nx+ix).collect()}).to_vec();
    Device {x,y,z,contacts,width,cells:vec![Cell::Silicon;(nx-1)*(ny-1)*(nz-1)],
        donors:vec![1e17;nx*ny*nz],acceptors:vec![0.;nx*ny*nz],reference:[None,Some("b".into())]}
}

#[test]
fn a_switched_volume_bar_transfers_the_analytic_dielectric_and_ohmic_charge() {
    use electronsim_device::solve::dynamics::TransientControls;
    let (length,height,width)=(1e-4,2e-5,3e-5);
    let bar=volume_bar(length,height,width);
    let material=Material::silicon(77.,&textbook()).unwrap();
    let capacitance=material.eps*height*width/length;
    let conductance=Q*400.*1e17*height*width/length;
    let mut sim=Simulation::new(bar,material,Controls {tolerance:1e-10,..Default::default()}).unwrap();
    sim.solve(&[0.,0.]).unwrap();
    for v in [0.002,0.02] {
        let trace=sim.transient(&[vec![v,0.]],&TransientControls {duration:2e-12,tolerance:1e-6}).unwrap();
        let (mut worst,mut balance)=(0.0f64,0.0f64);
        for point in &trace[1..] {
            let (displacement,conduction)=(capacitance*v,conductance*v*point.time);
            for (k,sign) in [(0,1.),(1,-1.)] {
                let dq=point.charge[k]-trace[0].charge[k];
                worst=worst.max((dq/displacement-sign).abs())
                    .max((point.injected[k]/conduction-sign).abs())
                    .max((point.transferred[k]/(displacement+conduction)-sign).abs());
            }
            let net_gauss=point.charge.iter().sum::<f64>()-trace[0].charge.iter().sum::<f64>();
            balance=balance.max((point.transferred.iter().sum::<f64>()-net_gauss).abs()/(displacement+conduction));
        }
        println!("bar {v} V, C {capacitance:e} F, G {conductance:e} S, steps {}, maximum relative charge error {worst:e}, net transfer minus net Gauss over one terminal transfer {balance:e}",trace.len()-1);
        let limit=if v==0.02 {2.3e-11} else {1e-10};
        assert!(worst<limit && balance<limit);
    }
}

#[test]
fn a_volume_bar_has_the_nyquist_noise_of_its_physical_cross_section() {
    use electronsim_device::solve::dynamics::noise::NoiseControls;
    let (length,height,width)=(1e-4,2e-5,3e-5);
    let bar=volume_bar(length,height,width);
    let conductance=Q*400.*1e17*width*height/length;
    for t in [300.,77.,4.2] {
        let m=Material::silicon(t,&textbook()).unwrap();
        let controls=Controls {noise:Some(NoiseControls::default()),frequencies:vec![1.,1e6],..Default::default()};
        let mut sim=Simulation::new(bar.clone(),m,controls).unwrap();
        for v in [0.,0.05] {
            sim.solve(&[v,0.]).unwrap();
            let expected=4.*1.380649e-23*t*conductance;
            for s in sim.admittance(&[1.,1e6]).unwrap() {
                let noise=s.noise.unwrap();
                let ratio=noise.current[0][0].re/expected;
                println!("volume bar {t} K {v} V {} Hz S/(4kT/R) {ratio:.12}",s.frequency);
                // Nyquist is an equilibrium identity. Under bias use the
                // finite-field bar tolerance of the planar noise benchmark.
                let limit=if v==0. {2.3e-11} else {1e-2};
                assert!((ratio-1.).abs()<limit);
                assert!((noise.current[1][1].re/expected-1.).abs()<limit);
                assert!((noise.current[0][1].re/expected+1.).abs()<limit);
                assert!((s.y[0][0].re/conductance-1.).abs()<2.3e-11);
            }
        }
    }
}

#[test]
fn an_illuminated_neutral_bar_stores_pairs_for_the_minority_lifetime() {
    use electronsim_device::generation::Generation;
    let rate=1e18;
    let lifetime=1e-8;
    let slab=stack(vec![layer("si",1e-2,0.,1e16)],"top","bottom");
    let mut densities=Vec::new();
    for generation in [None,Some(Generation::Uniform(rate))] {
        let physics=Physics {generation,recombination:true,electron_lifetime:lifetime,hole_lifetime:lifetime,..textbook()};
        let mut sim=Simulation::new(slab.build().unwrap(),Material::silicon(300.,&physics).unwrap(),Controls::default()).unwrap();
        sim.solve(&[0.,0.]).unwrap();
        let mid=sim.device.ny()/2*2;
        densities.push(sim.ln_densities().map(|v|v[mid].exp()));
    }
    for c in 0..2 {
        let excess=densities[1][c]-densities[0][c];
        eprintln!("carrier {c}: center excess {excess:.8e} cm^-3, G tau {:.8e}",rate*lifetime);
        assert!((excess/(rate*lifetime)-1.).abs()<0.002);
    }
}

#[test]
fn a_cold_light_step_includes_pairs_captured_by_frozen_dopants() {
    let spec=r#"{"temperature":4.2,"structure":{"stack":{"layers":[
        {"material":"si","thickness":0.00002,"donors":1e17},{"material":"si","thickness":0.0004},
        {"material":"si","thickness":0.00002,"acceptors":1e17}]}},
        "physics":{"generation":1e20},"controls":{"light":{"dc":0,"levels":[1]},
        "transient":{"duration":2e-11,"tolerance":5e-5},"profile":true},"bias":[{"top":0.1}]}"#;
    let output:serde_json::Value=serde_json::from_str(&run_json(spec).unwrap()).unwrap();
    let trace=output["transient"].as_array().unwrap();
    let current=trace.last().unwrap()["current"].as_array().unwrap();
    eprintln!("{} accepted and {} rejected steps, final currents {current:?}",trace.len()-1,output["run_profile"]["transient"]["rejected_steps"]);
    assert!(trace.len()<300 && current[0].as_f64().unwrap()>0.);
    // What enters leaves, to a fifth of the integration tolerance.
    assert!((current[0].as_f64().unwrap()+current[1].as_f64().unwrap()).abs()<1e-5*current[0].as_f64().unwrap());
}
