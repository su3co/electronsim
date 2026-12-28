//! Circuits whose equations depend on the frequency of a small-signal
//! analysis: a formula uses `hertz`.
//!
//! As in ngspice (manual 5.1.2) `hertz` is the frequency of the point in an
//! AC analysis and zero at the operating point, in DC sweeps and in the
//! transient. The operating point itself depends on it then (a resistor
//! `r = '100 + hertz'` with a direct current through it), so each frequency
//! has its own: the circuit is solved with that `hertz` and linearised
//! there. The matrix is not `G + j w C` with two constant matrices, which is
//! what a batch device takes ([`Engine::small_signal`] gives `None`).

use crate::analysis::{AcResult, NoiseResult, SensResult, SpResult};
use crate::circuit::SweepKind;
use crate::engine::Engine;
use anyhow::{Context, Result, bail};
use num_complex::Complex64;

impl Engine {
    /// Whether a sweep over frequency has to be taken one frequency at a
    /// time (it is not once [`Engine::at_each`] has set the frequency).
    pub(crate) fn one_by_one(&self) -> bool {
        self.uses_hertz && self.hertz.is_none()
    }

    /// Refuse an analysis that has one set of equations for all frequencies.
    pub(crate) fn refuse_hertz(&self, analysis: &str) -> Result<()> {
        if self.uses_hertz {
            bail!("{analysis} does not support a formula with hertz: the frequency is given to the formulas in .ac, .noise, .sp and .sens ... ac");
        }
        Ok(())
    }

    /// The analysis `one` at each of the frequencies, with `hertz` at that
    /// frequency.
    fn at_each<T>(&mut self, freqs: &[f64], mut one: impl FnMut(&mut Engine, f64) -> Result<T>) -> Result<Vec<T>> {
        let known = self.warnings.len();
        let mut out = Vec::with_capacity(freqs.len());
        for f in freqs {
            self.hertz = Some(*f);
            let r = one(self, *f).with_context(|| format!("at hertz = {f:e}"));
            self.hertz = None;
            out.push(r?);
        }
        // (a remark about the operating point comes once, not at every frequency)
        let mut seen = std::collections::HashSet::new();
        let mut at = 0;
        self.warnings.retain(|w| {
            at += 1;
            at <= known || seen.insert(w.clone())
        });
        Ok(out)
    }

    pub(crate) fn ac_one_by_one(&mut self, freqs: Vec<f64>) -> Result<AcResult> {
        let x = self.at_each(&freqs, |e, f| e.ac(SweepKind::Lin, 1, f, f))?;
        Ok(AcResult { freqs, x: x.into_iter().flat_map(|r| r.x).collect() })
    }

    pub(crate) fn sp_one_by_one(&mut self, freqs: &[f64], one: impl Fn(&mut Engine, &[f64]) -> Result<SpResult>) -> Result<SpResult> {
        let mut all = self.at_each(freqs, |e, f| one(e, &[f]))?.into_iter();
        let mut r = all.next().context("no frequency")?;
        for next in all {
            r.freqs.extend(next.freqs);
            r.s.extend(next.s);
            if let (Some(noise), Some(more)) = (&mut r.noise, next.noise) {
                noise.extend(more);
            }
        }
        Ok(r)
    }

    pub(crate) fn noise_one_by_one(&mut self, out: usize, reference: usize, input: &str, freqs: Vec<f64>) -> Result<NoiseResult> {
        let all = self.at_each(&freqs, |e, f| e.noise(out, reference, input, SweepKind::Lin, 1, f, f))?;
        let mut r = NoiseResult { freqs, output: vec![], input: vec![], gain2: vec![], contributions: vec![], total_output: 0.0, total_input: 0.0 };
        for (k, one) in all.into_iter().enumerate() {
            r.output.extend(one.output);
            r.input.extend(one.input);
            r.gain2.extend(one.gain2);
            // (a source may be there at some frequencies only)
            for (device, kind, density) in one.contributions {
                let at = r.contributions.iter().position(|(d, k, _)| *d == device && *k == kind).unwrap_or_else(|| {
                    r.contributions.push((device, kind, vec![0.0; k]));
                    r.contributions.len() - 1
                });
                r.contributions[at].2.extend(density);
            }
            r.contributions.iter_mut().for_each(|c| c.2.resize(k + 1, 0.0));
        }
        r.integrate();
        Ok(r)
    }

    pub(crate) fn sens_one_by_one(&mut self, output: &[(String, f64)], freqs: Vec<f64>) -> Result<SensResult> {
        let all = self.at_each(&freqs, |e, f| e.sens(output, Some((SweepKind::Lin, 1, f, f))))?;
        let mut r = SensResult { freqs, output: vec![], parameters: vec![] };
        for (k, one) in all.into_iter().enumerate() {
            r.output.extend(one.output);
            if k == 0 {
                r.parameters = one.parameters;
                continue;
            }
            for ((.., d), (.., more)) in r.parameters.iter_mut().zip(one.parameters) {
                d.extend::<Vec<Complex64>>(more);
            }
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use crate::run::{Table, simulate, simulate_on};

    fn run(netlist: &str) -> Vec<Table> {
        let (tables, warnings) = simulate(netlist, &[], &Default::default()).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        tables
    }

    fn row<'a>(t: &'a Table, name: &str) -> &'a [f64] {
        &t.data[t.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} in {:?}", t.names))]
    }

    #[test]
    fn hertz_is_the_frequency_of_an_ac_analysis() {
        // `ngspice -b` 45.2 with the same netlist and `.control ac dec 1 1k 100k print v(b) v(c) v(d)`. The diode is
        // at another operating point at every frequency.
        let netlist = "hertz
Vin in 0 dc 1 ac 1
I1 0 b dc 1 ac 1
Rx b 0 R='100+hertz'
B1 c 0 V=v(in)*hertz/1k
R1 in d 1k
D1 d 0 dm
Rd d 0 r='10k/(1+hertz/1k)'
C1 d 0 c='1n*(1+hertz/1k)'
.model dm d(is=1e-14 cjo=10p)
.options reltol=1e-6
.op
.ac dec 1 1k 100k
.op
.tran 1u 10u
.dc vin 0 1 0.5
.end
";
        let t = run(netlist);
        let ac = &t[1];
        let want = [
            [(1.1e3, 0.0), (1.01e4, 0.0), (1.001e5, 0.0)],
            [(1.0, 0.0), (10.0, 0.0), (100.0, 0.0)],
            [(9.0067643649e-2, -1.027480480e-4), (4.2343643952e-1, -1.370817541e-1), (2.6739002144e-3, -1.528862873e-2)],
        ];
        for (name, want) in ["v(b)", "v(c)", "v(d)"].iter().zip(want) {
            let k = ac.names.iter().position(|n| n == name).unwrap();
            for (j, (re, im)) in want.into_iter().enumerate() {
                let (x, y) = (ac.data[k][j], ac.imag.as_ref().unwrap()[k][j]);
                assert!((x - re).hypot(y - im) <= 2e-6 * re.hypot(im), "{name} at point {j}: {x} {y} instead of {re} {im}");
            }
        }
        // it is zero at the operating point, before and after, in a transient and in a DC sweep
        for table in [&t[0], &t[2], &t[3], &t[4]] {
            assert!(row(table, "v(b)").iter().all(|v| (v - 100.0).abs() < 1e-6) && row(table, "v(c)").iter().all(|v| *v == 0.0), "{}", table.kind);
        }
    }

    /// Each analysis of a circuit with `hertz` against the same circuit with
    /// the numbers of one frequency in the place of the formulas.
    #[test]
    fn every_frequency_is_that_of_the_circuit_with_its_values() {
        let net = |r: &str, c: &str, g: &str, an: &str| format!("t
V1 1 0 dc 0.8 ac 1 portnum 1 z0 50
R1 1 2 200 tc1=1m
Rx 2 3 r='{r}'
Cx 3 0 c='{c}'
D1 3 0 dm
.model dm d(is=1e-14 cjo=2p rs=5 kf=1e-15)
Gx 3 4 value={{{g}}}
R4 4 0 75
V2 4 0 dc 0 ac 0 portnum 2 z0 75
.options reltol=1e-9 abstol=1e-18 vntol=1e-12
{an}
.end
");
        for an in ["ac", "noise v(3) v1", "sp", "sens v(3) ac"] {
            // (the last word of `.sp` asks for the noise parameters)
            let line = |points: usize, from: f64, to: f64| if an == "sp" { format!(".sp lin {points} {from:e} {to:e} 1") } else { format!(".{an} lin {points} {from:e} {to:e}") };
            let all = &run(&net("100*(1+hertz/1meg)", "5p*(1 + 0*v(3) + hertz/2meg)", "v(3)*2m*(1+hertz/1meg)", &line(3, 1e6, 3e6)))[0];
            assert_eq!(all.sweep, [1e6, 2e6, 3e6], "{an}");
            for (j, f) in all.sweep.iter().enumerate() {
                let one = &run(&net(&format!("100*(1+{f:e}/1meg)+0*v(2)"), &format!("5p*(1 + 0*v(3) + {f:e}/2meg)"), &format!("v(3)*2m*(1+{f:e}/1meg)"), &line(1, *f, *f)))[0];
                // (the derivative of a capacitance that is no function of its own voltage is a signal of its own)
                let names: Vec<&String> = all.names.iter().filter(|n| *n != "i(cx#ddt)").collect();
                assert!(one.names.len() > 3 && one.names.iter().eq(names), "{an}: {:?} and {:?}", all.names, one.names);
                for name in &one.names {
                    let part = |t: &Table, j: usize| {
                        let k = t.names.iter().position(|n| n == name).unwrap();
                        (t.data[k][j], t.imag.as_ref().map_or(0.0, |i| i[k][j]))
                    };
                    let ((a, b), (x, y)) = (part(all, j), part(one, 0));
                    assert!((a - x).hypot(b - y) <= 1e-7 * x.hypot(y) + 1e-22, "{an} {name} at {f}: {a} {b} instead of {x} {y}");
                }
            }
        }
    }

    #[test]
    fn the_noise_of_a_resistor_that_depends_on_the_frequency() {
        // Nyquist: two resistors in parallel give 4 k T R1 Rx / (R1 + Rx), at every frequency
        let t = &run("t\nV1 1 0 dc 1 ac 1\nR1 1 2 1k\nRx 2 0 r='1k*(1+hertz/1k)'\n.noise v(2) V1 lin 4 1k 4k\n.end\n")[0];
        let four_kt = 4.0 * 1.380649e-23 * 300.15;
        let mut want = vec![];
        for (f, got) in t.sweep.iter().zip(row(t, "onoise")) {
            let rx = 1e3 * (1.0 + f / 1e3);
            want.push(four_kt * 1e3 * rx / (1e3 + rx));
            assert!((got - want.last().unwrap()).abs() < 1e-6 * got, "{got} and {want:?}");
        }
        // the total over the band is that of the densities at its frequencies
        let total = t.meta["total_output"].as_f64().unwrap_or_else(|| panic!("{}", t.meta));
        let sum: f64 = want.windows(2).map(|w| 0.5 * (w[0] + w[1]) * 1e3).sum();
        assert!((total - sum).abs() < 1e-6 * sum, "{total} and {sum}");
    }

    #[test]
    fn a_batch_device_does_not_take_a_circuit_with_hertz() {
        let net = |r: &str| format!("t\nI1 0 b dc 1 ac 1\nRx b 0 r='{r}'\nC1 b 0 1n\n.ac lin 5 1k 5k\n.end\n");
        let device = || Some(std::sync::Arc::new(crate::batch::Cpu) as std::sync::Arc<dyn crate::batch::Device>);
        let (tables, notes) = simulate_on(&net("100+hertz"), &[], &Default::default(), device()).unwrap();
        assert!(notes.len() == 1 && notes[0].contains("was not used"), "{notes:?}");
        for (f, v) in tables[0].sweep.iter().zip(row(&tables[0], "v(b)")) {
            let (r, x) = (100.0 + f, 2.0 * std::f64::consts::PI * f * 1e-9);
            assert!((v - r / (1.0 + (r * x).powi(2))).abs() < 1e-6 * r, "{v} at {f}");
        }
        // (a circuit of formulas without it goes to the device, derivatives and all)
        let other = net("100+0*v(b)").replace("C1 b 0 1n", "C1 b 0 c='1n*(1+0*i(v2))'\nV2 c 0 1\nB1 d 0 V=1u*ddt(v(b))");
        let (tables, notes) = simulate_on(&other, &[], &Default::default(), device()).unwrap();
        assert!(notes.is_empty(), "{notes:?}");
        for (f, v) in tables[0].sweep.iter().zip(row(&tables[0], "v(d)")) {
            // the real part of j w 1u R / (1 + j w R C)
            let (w, rc) = (2.0 * std::f64::consts::PI * f, 100.0 * 1e-9);
            let want = w * 1e-6 * 100.0 * w * rc / (1.0 + (w * rc).powi(2));
            assert!((v - want).abs() < 1e-9 * want, "{v} at {f} instead of {want}");
        }
    }

    #[test]
    fn analyses_without_one_frequency_refuse_hertz() {
        let net = |an: &str| format!("t\nV1 1 0 dc 1 ac 1 sin(1 0.1 1k)\nR1 1 2 1k\nRx 2 0 r='1k*(1+hertz/1k)'\nC1 2 0 1n\n.{an}\n.end\n");
        for (an, name) in [("pz v(2) V1", "pole-zero"), ("pss 1m\n.pac V1 lin 1 100 100 3", "PAC")] {
            let e = format!("{:#}", simulate(&net(an), &[], &Default::default()).unwrap_err());
            assert!(e.contains(name) && e.contains("does not support a formula with hertz"), "{an}: {e}");
        }
    }
}
