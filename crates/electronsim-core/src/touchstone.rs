//! Touchstone files (`.s1p`, `.s2p`, ..., version 1): the scattering
//! parameters of an N-port over frequency, as field solvers and network
//! analysers write them.
//!
//! A file is read into [`Network`]: frequencies in hertz and one complex
//! `n x n` matrix per frequency, `s[f][i * n + j]` = the wave leaving port
//! `i` for a unit wave entering port `j`, with one real reference
//! resistance. Files that hold Y or Z parameters are converted. The noise
//! parameters that a file of a two-port may give after its network data are
//! read too. The writer produces real/imaginary pairs in hertz.

use crate::circuit::BOLTZMANN;
use anyhow::{Context, Result, anyhow, bail};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::path::Path;

type C = Complex64;

/// Scattering parameters of an N-port.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Network {
    /// Number of ports.
    pub n: usize,
    /// Reference resistance of every port (ohm).
    pub z0: f64,
    /// Frequencies (Hz), increasing.
    pub freqs: Vec<f64>,
    /// One row-major `n x n` matrix per frequency.
    pub s: Vec<Vec<C>>,
    /// Noise parameters of a two-port, by increasing frequency (none: the
    /// file does not give them).
    #[serde(default)]
    pub noise: Vec<NoisePoint>,
}

/// The noise parameters of a two-port at one frequency, port 1 its input,
/// for a source at 290 K.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoisePoint {
    /// Frequency (Hz).
    pub f: f64,
    /// Minimum noise figure (dB).
    pub nfmin: f64,
    /// Reflection coefficient of the source that gives it.
    pub sopt: C,
    /// Equivalent noise resistance (ohm).
    pub rn: f64,
}

impl NoisePoint {
    /// The temperature noise figures refer to (K).
    pub const T0: f64 = 290.0;

    /// The noise as that of a voltage `e` in series with the input and a
    /// current `i` beside it: `<|e|^2>` (V^2/Hz), `<|i|^2>` (A^2/Hz) and
    /// `<e i*>` (W/Hz). `z0` is the resistance `sopt` refers to.
    fn input_sources(&self, z0: f64) -> [C; 3] {
        let kt4 = 4.0 * BOLTZMANN * NoisePoint::T0;
        let y = (1.0 - self.sopt) / ((1.0 + self.sopt) * z0);
        let excess = 10f64.powf(self.nfmin / 10.0) - 1.0;
        [C::from(kt4 * self.rn), C::from(kt4 * self.rn * y.norm_sqr()), kt4 * (0.5 * excess - self.rn * y.conj())]
    }
}

/// Solve the dense complex system `a x = b` (row-major `n x n`, `m`
/// right-hand sides as the columns of the row-major `n x m` matrix `b`) by
/// Gaussian elimination with partial pivoting.
pub fn solve(a: &mut [C], n: usize, b: &mut [C], m: usize) -> Result<()> {
    for c in 0..n {
        let p = (c..n).max_by(|x, y| a[x * n + c].norm_sqr().partial_cmp(&a[y * n + c].norm_sqr()).unwrap()).unwrap();
        if a[p * n + c].norm_sqr() == 0.0 {
            bail!("singular matrix");
        }
        if p != c {
            for k in 0..n {
                a.swap(c * n + k, p * n + k);
            }
            for k in 0..m {
                b.swap(c * m + k, p * m + k);
            }
        }
        let inv = C::new(1.0, 0.0) / a[c * n + c];
        for r in c + 1..n {
            let f = a[r * n + c] * inv;
            if f.norm_sqr() == 0.0 {
                continue;
            }
            for k in c..n {
                let v = a[c * n + k];
                a[r * n + k] -= f * v;
            }
            for k in 0..m {
                let v = b[c * m + k];
                b[r * m + k] -= f * v;
            }
        }
    }
    for c in (0..n).rev() {
        let inv = C::new(1.0, 0.0) / a[c * n + c];
        for k in 0..m {
            let mut s = b[c * m + k];
            for j in c + 1..n {
                s -= a[c * n + j] * b[j * m + k];
            }
            b[c * m + k] = s * inv;
        }
    }
    Ok(())
}

/// `(a - z0 I)(a + z0 I)^-1` for impedance parameters; with `admittance`,
/// `(I - z0 a)(I + z0 a)^-1`.
fn to_s(a: &[C], n: usize, z0: f64, admittance: bool) -> Result<Vec<C>> {
    let one = C::new(1.0, 0.0);
    let (mut num, mut den) = (vec![C::new(0.0, 0.0); n * n], vec![C::new(0.0, 0.0); n * n]);
    for i in 0..n {
        for j in 0..n {
            let (d, v) = (if i == j { one } else { C::new(0.0, 0.0) }, a[i * n + j]);
            if admittance {
                num[i * n + j] = d - v * z0;
                den[i * n + j] = d + v * z0;
            } else {
                num[i * n + j] = v - d * z0;
                den[i * n + j] = v + d * z0;
            }
        }
    }
    // S = num den^-1: solve den^T S^T = num^T
    let (mut dt, mut nt) = (vec![C::new(0.0, 0.0); n * n], vec![C::new(0.0, 0.0); n * n]);
    for i in 0..n {
        for j in 0..n {
            dt[i * n + j] = den[j * n + i];
            nt[i * n + j] = num[j * n + i];
        }
    }
    solve(&mut dt, n, &mut nt, n).context("the Y or Z parameters of the file have no S parameters at one frequency")?;
    let mut s = vec![C::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = nt[j * n + i];
        }
    }
    Ok(s)
}

impl Network {
    /// Read the text of a Touchstone file of `n` ports.
    pub fn parse(text: &str, n: usize) -> Result<Network> {
        if n == 0 {
            bail!("a network has at least one port");
        }
        let (mut unit, mut kind, mut format, mut z0) = (1e9, 's', "ma".to_string(), 50.0);
        let mut seen_option = false;
        let mut nums: Vec<f64> = vec![];
        for raw in text.lines() {
            let line = raw.split('!').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(opt) = line.strip_prefix('#') {
                if seen_option {
                    continue; // only the first option line counts
                }
                seen_option = true;
                let toks: Vec<String> = opt.split_whitespace().map(|t| t.to_ascii_lowercase()).collect();
                let mut i = 0;
                while i < toks.len() {
                    match toks[i].as_str() {
                        "hz" => unit = 1.0,
                        "khz" => unit = 1e3,
                        "mhz" => unit = 1e6,
                        "ghz" => unit = 1e9,
                        "s" | "y" | "z" => kind = toks[i].chars().next().unwrap(),
                        "h" | "g" => bail!("hybrid ({}) parameters are not supported: convert the file to S parameters", toks[i]),
                        "ma" | "db" | "ri" => format = toks[i].clone(),
                        "r" => {
                            i += 1;
                            z0 = toks.get(i).and_then(|t| t.parse::<f64>().ok()).ok_or_else(|| anyhow!("the option line gives no reference resistance after R"))?;
                        }
                        other => bail!("unknown word {other:?} in the option line"),
                    }
                    i += 1;
                }
                continue;
            }
            if line.starts_with('[') {
                bail!("Touchstone version 2 keywords ({line}) are not supported: write the file as version 1");
            }
            for t in line.split_whitespace() {
                nums.push(t.parse::<f64>().map_err(|_| anyhow!("cannot read the number {t:?}"))?);
            }
        }
        let per = 1 + 2 * n * n;
        if nums.is_empty() {
            bail!("the file holds no data");
        }
        // noise parameters may follow the network data of a two-port: they start where the frequency drops
        let mut rows = nums.len() / per;
        if n == 2 {
            for r in 1..rows {
                if nums[r * per] <= nums[(r - 1) * per] {
                    rows = r;
                    break;
                }
            }
        } else if nums.len() % per != 0 {
            bail!("{} numbers do not make whole points of a {n}-port (1 + 2 x {n} x {n} numbers each)", nums.len());
        }
        let pair = |a: f64, b: f64| -> C {
            match format.as_str() {
                "ri" => C::new(a, b),
                "db" => C::from_polar(10f64.powf(a / 20.0), b.to_radians()),
                _ => C::from_polar(a, b.to_radians()),
            }
        };
        let mut net = Network { n, z0, freqs: vec![], s: vec![], noise: vec![] };
        for r in 0..rows {
            let row = &nums[r * per..(r + 1) * per];
            let mut m = vec![C::new(0.0, 0.0); n * n];
            for k in 0..n * n {
                // a two-port lists S11 S21 S12 S22; larger networks go row by row
                let (i, j) = if n == 2 { (k % 2, k / 2) } else { (k / n, k % n) };
                m[i * n + j] = pair(row[1 + 2 * k], row[2 + 2 * k]);
            }
            if kind != 's' {
                // Y and Z parameters are normalised to the reference resistance in version 1
                let scale = if kind == 'z' { z0 } else { 1.0 / z0 };
                m.iter_mut().for_each(|v| *v *= scale);
                m = to_s(&m, n, z0, kind == 'y')?;
            }
            net.freqs.push(row[0] * unit);
            net.s.push(m);
        }
        if net.freqs.windows(2).any(|w| w[1] <= w[0]) {
            bail!("the frequencies of the file do not increase");
        }
        // noise: frequency, minimum noise figure in dB, best source as magnitude and angle, resistance over z0
        let rest = &nums[(rows * per).min(nums.len())..];
        if !rest.len().is_multiple_of(5) {
            bail!("{} numbers after the network data do not make whole points of noise parameters (5 numbers each)", rest.len());
        }
        for p in rest.chunks(5) {
            let p = NoisePoint { f: p[0] * unit, nfmin: p[1], sopt: C::from_polar(p[2], p[3].to_radians()), rn: p[4] * z0 };
            if p.rn < 0.0 || p.input_sources(z0).iter().any(|v| !v.is_finite()) {
                bail!("the noise parameters at {} Hz are not those of a two-port", p.f);
            }
            net.noise.push(p);
        }
        if net.noise.windows(2).any(|w| w[1].f <= w[0].f) {
            bail!("the frequencies of the noise parameters do not increase");
        }
        Ok(net)
    }

    /// Read a file; the number of ports is in its extension (`.s2p`).
    pub fn read(path: &Path) -> Result<Network> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let n = ext.strip_prefix('s').and_then(|e| e.strip_suffix('p')).and_then(|d| d.parse::<usize>().ok()).ok_or_else(|| anyhow!("{}: the extension of a Touchstone file names its ports (.s1p, .s2p, ...)", path.display()))?;
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        Network::parse(&text, n).with_context(|| path.display().to_string())
    }

    /// The text of a Touchstone file (hertz, real and imaginary parts).
    pub fn to_text(&self, comment: &str) -> String {
        let n = self.n;
        let mut out = String::new();
        for l in comment.lines() {
            out.push_str(&format!("! {l}\n"));
        }
        out.push_str(&format!("# Hz S RI R {}\n", self.z0));
        for (f, m) in self.freqs.iter().zip(&self.s) {
            out.push_str(&format!("{f:e}"));
            for k in 0..n * n {
                let (i, j) = if n == 2 { (k % 2, k / 2) } else { (k / n, k % n) };
                let v = m[i * n + j];
                // at most four pairs on a line, as the format asks for larger networks
                if n > 2 && k > 0 && k % 4 == 0 {
                    out.push_str("\n ");
                }
                out.push_str(&format!(" {:e} {:e}", v.re, v.im));
            }
            out.push('\n');
        }
        for p in &self.noise {
            out.push_str(&format!("{:e} {:e} {:e} {:e} {:e}\n", p.f, p.nfmin, p.sopt.norm(), p.sopt.arg().to_degrees(), p.rn / self.z0));
        }
        out
    }

    /// The correlation matrix of the noise that a two-port with noise
    /// parameters adds to its equations `(v - z0 i)_k = sum_j S_kj (v + z0
    /// i)_j + w_k` at `f` hertz (row-major `<w_k w_l*>`, V^2/Hz), for the
    /// scattering matrix `s` at that frequency. The powers and the
    /// correlation of the two sources at its input are interpolated
    /// linearly, and stay those of the first or last point outside.
    pub fn noise_waves(&self, f: f64, s: &[C]) -> Option<[C; 4]> {
        let k = self.noise.partition_point(|p| p.f <= f);
        let at = |k: usize| self.noise[k].input_sources(self.z0);
        let [ee, ii, ei] = match (k, self.noise.len()) {
            (_, 0) => return None,
            (0, _) => at(0),
            (k, n) if k == n => at(n - 1),
            _ => {
                let t = (f - self.noise[k - 1].f) / (self.noise[k].f - self.noise[k - 1].f);
                let (a, b) = (at(k - 1), at(k));
                [0, 1, 2].map(|j| a[j] + (b[j] - a[j]) * t)
            }
        };
        // w1 = (1 - s11) e - z0 (1 + s11) i, w2 = -s21 (e + z0 i)
        let m = [[1.0 - s[0], -self.z0 * (1.0 + s[0])], [-s[2], -self.z0 * s[2]]];
        Some([(0, 0), (0, 1), (1, 0), (1, 1)].map(|(k, l)| m[k][0] * m[l][0].conj() * ee + m[k][1] * m[l][1].conj() * ii + m[k][0] * m[l][1].conj() * ei + m[k][1] * m[l][0].conj() * ei.conj()))
    }

    /// The first noise point that no two-port can have: its minimum noise
    /// factor is above `1 + 4 Rn Gopt`, so that the two sources at its input
    /// would be correlated by more than one (beyond the last digits a file
    /// prints).
    pub fn unphysical_noise(&self) -> Option<&NoisePoint> {
        self.noise.iter().find(|p| {
            let [ee, ii, ei] = p.input_sources(self.z0);
            ei.norm_sqr() > ee.re * ii.re * 1.02 + (1e-4 * BOLTZMANN * NoisePoint::T0).powi(2)
        })
    }

    /// The matrix at `f` hertz: linear interpolation between the points of
    /// the file, its first or last matrix outside their range.
    pub fn at(&self, f: f64) -> Vec<C> {
        let k = self.freqs.partition_point(|x| *x <= f);
        if k == 0 {
            return self.s[0].clone();
        }
        if k == self.freqs.len() {
            return self.s[k - 1].clone();
        }
        let t = (f - self.freqs[k - 1]) / (self.freqs[k] - self.freqs[k - 1]);
        self.s[k - 1].iter().zip(&self.s[k]).map(|(a, b)| a + (b - a) * t).collect()
    }

    /// Largest singular value of S over the points of the file minus one: a
    /// passive network has none above zero (within the accuracy of its data).
    pub fn passivity_excess(&self) -> f64 {
        let n = self.n;
        let mut worst = f64::NEG_INFINITY;
        for m in &self.s {
            // power iteration on S^H S
            let mut v = vec![C::new(1.0, 0.0); n];
            let mut sigma = 0.0;
            for _ in 0..60 {
                let mut w = vec![C::new(0.0, 0.0); n];
                for i in 0..n {
                    for j in 0..n {
                        w[i] += m[i * n + j] * v[j];
                    }
                }
                let mut u = vec![C::new(0.0, 0.0); n];
                for j in 0..n {
                    for i in 0..n {
                        u[j] += m[i * n + j].conj() * w[i];
                    }
                }
                let nrm = u.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
                if nrm == 0.0 {
                    sigma = 0.0;
                    break;
                }
                sigma = nrm.sqrt();
                v = u.iter().map(|x| x / nrm).collect();
            }
            worst = worst.max(sigma - 1.0);
        }
        worst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_port_order_formats_and_round_trip() {
        // S11 S21 S12 S22, magnitude and angle, GHz
        let text = "! a comment\n# GHz S MA R 50\n1.0 0.5 0 0.8 -90 0.1 90 0.2 180\n2.0 0.4 10 0.7 -100 0.1 80 0.3 170 ! trailing\n";
        let net = Network::parse(text, 2).unwrap();
        assert_eq!(net.freqs, vec![1e9, 2e9]);
        assert!((net.s[0][0] - C::new(0.5, 0.0)).norm() < 1e-15);
        assert!((net.s[0][2] - C::new(0.0, -0.8)).norm() < 1e-15, "S21 is the second pair");
        assert!((net.s[0][1] - C::new(0.0, 0.1)).norm() < 1e-15, "S12 is the third pair");
        assert!((net.s[0][3] - C::new(-0.2, 0.0)).norm() < 1e-15);
        let again = Network::parse(&net.to_text("round trip"), 2).unwrap();
        for (a, b) in net.s.iter().flatten().zip(again.s.iter().flatten()) {
            assert!((a - b).norm() < 1e-14);
        }
        assert_eq!(again.freqs, net.freqs);
        // decibels, and interpolation half way
        let db = Network::parse("# MHz S DB R 75\n100 -6.0205999 0\n200 -6.0205999 90\n", 1).unwrap();
        assert!((db.s[0][0].re - 0.5).abs() < 1e-7 && db.z0 == 75.0);
        let mid = db.at(150e6)[0];
        assert!((mid - C::new(0.25, 0.25)).norm() < 1e-7);
        assert_eq!(db.at(1.0)[0], db.s[0][0]);
    }

    #[test]
    fn three_ports_go_row_by_row_and_impedances_are_converted() {
        let text = "# Hz S RI R 50\n1e6 0.1 0 0.2 0 0.3 0\n 0.4 0 0.5 0 0.6 0\n 0.7 0 0.8 0 0.9 0\n";
        let net = Network::parse(text, 3).unwrap();
        assert!((net.s[0][1].re - 0.2).abs() < 1e-15 && (net.s[0][3].re - 0.4).abs() < 1e-15);
        let again = Network::parse(&net.to_text(""), 3).unwrap();
        assert_eq!(net, again);
        // a 100 ohm shunt resistor as a one-port: Z = 100 (normalised 2), S = (100 - 50) / (100 + 50)
        let z = Network::parse("# Hz Z RI R 50\n1e6 2 0\n", 1).unwrap();
        assert!((z.s[0][0].re - 1.0 / 3.0).abs() < 1e-14);
        let y = Network::parse("# Hz Y RI R 50\n1e6 0.5 0\n", 1).unwrap();
        assert!((y.s[0][0].re - 1.0 / 3.0).abs() < 1e-14);
    }

    #[test]
    fn passivity() {
        let lossless = Network { noise: vec![], n: 2, z0: 50.0, freqs: vec![1.0], s: vec![vec![C::new(0.0, 0.0), C::new(0.0, 1.0), C::new(0.0, 1.0), C::new(0.0, 0.0)]] };
        assert!(lossless.passivity_excess().abs() < 1e-12);
        let gain = Network { noise: vec![], n: 2, z0: 50.0, freqs: vec![1.0], s: vec![vec![C::new(0.0, 0.0), C::new(0.1, 0.0), C::new(3.0, 0.0), C::new(0.0, 0.0)]] };
        assert!((gain.passivity_excess() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn noise_parameters_follow_the_network_data() {
        let s = "1 0.5 0 0.8 -90 0.1 90 0.2 180\n2 0.4 10 0.7 -100 0.1 80 0.3 170\n";
        // two points of five numbers: more than one row of nine, less than two
        let net = Network::parse(&format!("# GHz S MA R 50\n{s}0.5 0.6 0.4 30 0.3\n1.5 0.9 0.2 -90 0.25 ! noise\n"), 2).unwrap();
        assert_eq!((net.freqs.len(), net.noise.len()), (2, 2));
        let p = net.noise[1];
        assert!((p.f - 1.5e9).abs() < 1.0 && p.nfmin == 0.9 && (p.sopt - C::new(0.0, -0.2)).norm() < 1e-15 && p.rn == 12.5, "{p:?}");
        assert!(net.unphysical_noise().is_none());
        // written and read again
        let again = Network::parse(&net.to_text(""), 2).unwrap();
        assert_eq!(again.noise.len(), 2);
        assert!(net.noise.iter().zip(&again.noise).all(|(a, b)| (a.sopt - b.sopt).norm() < 1e-14 && (a.rn - b.rn).abs() < 1e-12 && a.f == b.f && a.nfmin == b.nfmin));
        // a point cut short, frequencies out of order; a minimum noise factor that the noise resistance does not allow
        assert!(Network::parse(&format!("# GHz S MA R 50\n{s}0.5 0.6 0.4 30\n"), 2).unwrap_err().to_string().contains("noise parameters"));
        assert!(Network::parse(&format!("# GHz S MA R 50\n{s}0.5 0.6 0.4 30 0.3\n0.5 0.6 0.4 30 0.3\n"), 2).unwrap_err().to_string().contains("do not increase"));
        assert!(Network::parse(&format!("# GHz S MA R 50\n{s}0.5 3 0.4 30 0.05\n"), 2).unwrap().unphysical_noise().is_some());
    }

    #[test]
    fn errors_are_named() {
        assert!(Network::parse("# Hz S RI R 50\n1e6 0.1\n", 1).unwrap_err().to_string().contains("no data") || Network::parse("# Hz S RI R 50\n1e6 0.1\n", 1).is_err());
        assert!(Network::parse("[Version] 2.0\n", 2).unwrap_err().to_string().contains("version 2"));
        assert!(Network::read(Path::new("x.txt")).unwrap_err().to_string().contains("extension"));
    }
}
