"""Circuits and their analyses."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from . import _core


class Result:
    """Signals of one analysis.

    `res["v(out)"]` is the signal as an array over `res.sweep` (time,
    frequency, or the swept source); AC signals are complex. `res.names`
    lists the signals; `res.meta` holds the scalars (iterations, device
    operating points, noise totals). `res.measures` and `res.four` hold what
    the `.measure` and `.four` lines of the netlist gave for this analysis,
    `res.step` the values it belongs to when the netlist has `.step` lines.
    """

    def __init__(self, table):
        self.kind = table["kind"]
        self.sweep_name = table["sweep_name"]
        self.sweep = np.asarray(table["sweep"])
        self.names = list(table["names"])
        data = np.asarray(table["data"])
        if "imag" in table:
            data = data + 1j * np.asarray(table["imag"])
        self.data = data
        self.meta = json.loads(table["meta"]) if isinstance(table["meta"], str) else table["meta"]
        self._rows = None
        # one value per name, not a signal over a sweep
        self._single = self.kind in ("op", "tf") or (self.kind == "sens" and not self.sweep_name)

    @property
    def step(self):
        """The values of the `.step` lines (or the temperature, `temp`, of a
        `.temp` line with several) that this analysis of `Circuit.run()` was
        made with: a dictionary, empty without such a line."""
        return {s["name"]: s["value"] for s in self.meta.get("step") or []}

    def _row(self, name):
        if self._rows is None:
            self._rows = {}
            # names are looked up whatever their case (the noise sources of a compiled model keep theirs)
            for i, n in enumerate(self.names):
                self._rows.setdefault(n.lower(), i)
        try:
            return self._rows[name.lower()]
        except KeyError:
            shown = self.names if len(self.names) <= 40 else [*self.names[:40], f"... ({len(self.names)} in all)"]
            raise KeyError(f"no signal {name!r}; the signals are {shown}") from None

    def __getitem__(self, name):
        v = self.data[self._row(name)]
        return v[0] if self._single else v

    def signals(self, names):
        """Several signals as one array with a row per name: the voltages of
        the nodes of a mesh, say, as `res.signals(names).reshape(n, n, -1)`.
        After `op` the array has one value per name."""
        v = self.data[[self._row(n) for n in names]]
        return v[:, 0] if self._single else v

    def __contains__(self, name):
        if self._rows is None:
            return name.lower() in self.names
        return name.lower() in self._rows

    def __repr__(self):
        return f"Result({self.kind}, {len(self.sweep)} points, signals={self.names})"

    @property
    def time(self):
        return self.sweep

    @property
    def frequency(self):
        return self.sweep

    @property
    def devices(self):
        """Operating points of the nonlinear devices (after `op`)."""
        return self.meta.get("devices", {})

    @property
    def measures(self):
        """The `.measure` (`.meas`) lines of the netlist for this kind of
        analysis: name -> value, in the order of the netlist. One that found
        nothing to measure is NaN (the reason is among the warnings of the
        circuit)."""
        return {m["name"]: _number(m["value"]) for m in self.meta.get("measures", ())}

    @property
    def four(self):
        """The `.four` lines of the netlist (after a transient analysis):
        name of the signal -> `Fourier`."""
        return {f["name"]: Fourier(f) for f in self.meta.get("four", ())}

    def as_dict(self):
        return {n: self[n] for n in self.names}


def _number(x):
    return float("nan") if x is None else float(x)


class Fourier:
    """Harmonics of a signal over the last period of a transient, as `.four`
    of a netlist computes them: the mean and nine harmonics of the signal
    taken at 200 equally spaced times.

    `frequency`, `magnitude` (peak) and `phase` (degrees, of a sine) have one
    entry per harmonic, the mean first; `normalized_magnitude` and
    `normalized_phase` are referred to the fundamental, and `thd` is the total
    harmonic distortion in percent. When the transient is shorter than one
    period the arrays are empty and `thd` is NaN.
    """

    def __init__(self, table):
        for k in ("frequency", "magnitude", "phase", "normalized_magnitude", "normalized_phase"):
            setattr(self, k, np.array([_number(x) for x in table[k]]))
        self.thd = _number(table["thd"])

    def __repr__(self):
        return f"Fourier({len(self.frequency)} harmonics, thd={self.thd:g} %)"


class PeriodicResult(Result):
    """A closed period sampled on a uniform mesh, including both endpoints."""

    @property
    def period(self):
        return self.meta["period"]

    @property
    def frequency(self):
        return self.meta["frequency"]

    def harmonics(self, name):
        """Complex Fourier coefficients from DC through floor(N/2)."""
        a = np.asarray(self.meta["harmonics"][self._row(name)])
        return a[:, 0] + 1j * a[:, 1]


class HarmonicResult(Result):
    def coefficient(self, name, *indices):
        """Complex coefficient at the signed harmonic indices of the drive tones."""
        idx = list(indices)
        try:
            i = self.meta["indices"].index(idx)
        except ValueError:
            raise KeyError(tuple(indices)) from None
        return self[name][i]


class PhaseNoiseResult(Result):
    def ppv(self, name):
        """Time advance per unit impulse in the named circuit equation."""
        i = self.meta["ppv_names"].index(name.lower())
        return np.asarray(self.meta["ppv"])[:, i]


def _result(table):
    if table["kind"] == "hb":
        return HarmonicResult(table)
    if table["kind"] == "phasenoise":
        return PhaseNoiseResult(table)
    return (PeriodicResult if table["kind"] == "pss" else Result)(table)


class Batch:
    """Signals of a Monte Carlo batch: `batch["v(out)"]` has the shape
    (runs, points)."""

    def __init__(self, d):
        self.kind = d["kind"]
        self.sweep_name = d["sweep_name"]
        self.sweep = np.asarray(d["sweep"])
        self.names = list(d["names"])
        data = np.asarray(d["data"])
        if "imag" in d:
            data = data + 1j * np.asarray(d["imag"])
        self.data = data
        self.failed = list(d["failed"])

    def __getitem__(self, name):
        try:
            return self.data[self.names.index(name.lower())]
        except ValueError:
            raise KeyError(f"no signal {name!r}; the signals are {self.names}") from None

    def __repr__(self):
        return f"Batch({self.kind}, runs={self.data.shape[1]}, points={len(self.sweep)}, signals={self.names})"


class SParameters:
    """Scattering parameters of an N-port over frequency.

    `s[k, i, j]` is the wave leaving port `i + 1` for a unit wave entering
    port `j + 1` at `frequency[k]` (Hz), every port with the reference
    resistance `z0` (one number, or one per port). `sp["s21"]` is one entry
    over frequency. They come from
    `Circuit.sparameters`, from a Touchstone file (`SParameters.read`), or
    from a field solver's arrays (`SParameters(frequency, s)`).

    `noise` holds the noise parameters of a two-port, or None: a dictionary
    of arrays over `noise["frequency"]`, `nfmin` (dB), `rn` (ohm) and `sopt`
    (the reflection coefficient of the best source), from an analysis also
    `nf` (the noise figure from a source of the resistance `z0`, dB), all for
    a source at `noise["temperature"]` kelvin. `sp["nf"]` is one of them.

    `measures` holds what the `.measure sp` lines of the netlist gave (name
    -> value).
    """

    def __init__(self, frequency, s, z0=50.0, noise=None):
        self.frequency = np.asarray(frequency, dtype=float)
        self.s = np.asarray(s, dtype=complex)
        if self.s.ndim == 1:
            self.s = self.s[:, None, None]
        if self.s.ndim != 3 or self.s.shape[1] != self.s.shape[2] or self.s.shape[0] != len(self.frequency):
            raise ValueError(f"S-parameters need the shape (frequencies, n, n); got {self.s.shape} for {len(self.frequency)} frequencies")
        # one reference resistance, or one per port (then the waves are power waves)
        self.z0 = float(z0) if np.ndim(z0) == 0 else np.asarray(z0, dtype=float)
        if np.ndim(self.z0) and len(self.z0) != self.s.shape[1]:
            raise ValueError(f"{len(self.z0)} reference resistances for {self.s.shape[1]} ports")
        self.noise = noise
        self.measures = {}

    @property
    def ports(self):
        return self.s.shape[1]

    def __getitem__(self, name):
        n = name.lower()
        if n in ("nf", "nfmin", "rn", "sopt"):
            if self.noise is None or n not in self.noise:
                raise KeyError(f"{name!r}: these S-parameters came without it (sparameters(..., noise=True) of a two-port has it)")
            return self.noise[n]
        if n.startswith("s(") and n.endswith(")"):
            i, j = (int(x) for x in n[2:-1].split(","))
        elif len(n) == 3 and n[0] == "s" and n[1:].isdigit():
            i, j = int(n[1]), int(n[2])
        else:
            raise KeyError(f"{name!r}: an entry is written 's21' (or 's(10,2)' beyond nine ports)")
        return self.s[:, i - 1, j - 1]

    def __repr__(self):
        z0 = f"{self.z0:g}" if np.ndim(self.z0) == 0 else "[" + ", ".join(f"{z:g}" for z in self.z0) + "]"
        return f"SParameters({self.ports} ports, {len(self.frequency)} frequencies, z0={z0})"

    @classmethod
    def read(cls, path):
        """Read a Touchstone file (`.s1p`, `.s2p`, ...; version 1), with the
        noise parameters that a file of a two-port may give (for a source at
        290 K)."""
        f, s, _, z0, points = _core.read_touchstone(str(path))
        noise = None
        if points:
            f_noise, nfmin, re, im, rn = np.array(points).T
            noise = {"temperature": 290.0, "frequency": f_noise, "nfmin": nfmin, "sopt": re + 1j * im, "rn": rn}
        return cls(f, s, z0, noise)

    def to_touchstone(self, comment=""):
        """The text of a Touchstone file (hertz, real and imaginary parts),
        with the noise parameters when there are any, as the format has them:
        for a source at 290 K."""
        if np.ndim(self.z0):
            raise ValueError("a Touchstone file has one reference resistance; these ports have different ones")
        points = []
        if self.noise is not None:
            k = self.noise["temperature"] / 290.0
            nfmin = 10 * np.log10(1 + (10 ** (np.asarray(self.noise["nfmin"]) / 10) - 1) * k)
            sopt = np.asarray(self.noise["sopt"], dtype=complex)
            points = np.column_stack([self.noise["frequency"], nfmin, sopt.real, sopt.imag, np.asarray(self.noise["rn"]) * k]).tolist()
        return _core.touchstone_text([float(x) for x in self.frequency], np.ascontiguousarray(self.s), self.z0, comment, points)

    def write(self, path, comment=""):
        """Write a Touchstone file; its extension must name the ports (`.s2p`)."""
        path = Path(path)
        if path.suffix.lower() != f".s{self.ports}p":
            raise ValueError(f"a {self.ports}-port is written to a .s{self.ports}p file, not {path.suffix!r}")
        path.write_text(self.to_touchstone(comment))
        return path

    def block(self, name, nodes, path):
        """Write the file and return the netlist line that puts the network
        in a circuit: `nodes` are the two nodes of every port, in order.

            line = sp.block("filter", ["in", "0", "out", "0"], "filter.s2p")
        """
        nodes = [str(n) for n in nodes]
        if len(nodes) != 2 * self.ports:
            raise ValueError(f"a {self.ports}-port takes {2 * self.ports} nodes, {len(nodes)} given")
        path = self.write(path)
        return f'YLIN{name} {" ".join(nodes)} file="{path.resolve()}"'


class PoleZero:
    """Poles and zeros of a transfer function (complex, in rad/s, each as
    many times as it is repeated), its gain at zero frequency (zero with a
    zero at the origin) and `leading`: at low frequency the transfer function
    tends to `leading * s**m`, `m` the number of zeros at the origin (without
    one, `leading` is the gain)."""

    def __init__(self, poles, zeros, gain, leading=None):
        self.poles = np.asarray(poles, dtype=complex)
        self.zeros = np.asarray(zeros, dtype=complex)
        self.gain = float(gain)
        self.leading = self.gain if leading is None else float(leading)

    @property
    def poles_hz(self):
        return self.poles / (2 * np.pi)

    @property
    def zeros_hz(self):
        return self.zeros / (2 * np.pi)

    def at(self, frequency):
        """The transfer function at frequencies (Hz), from the poles, the
        zeros and `leading`: `leading * s**m * prod(1 - s/z) / prod(1 - s/p)`
        over the zeros `z` away from the origin and the poles `p`, with `m`
        zeros at the origin."""
        at_origin = self.zeros == 0
        if not np.isfinite(self.leading) or np.any(self.poles == 0) or (self.leading == 0.0 and at_origin.any()):
            raise ValueError("the response from poles and zeros needs a finite gain at zero frequency, or with zeros at the origin the value of `leading`")
        s = 2j * np.pi * np.asarray(frequency, dtype=float)
        h = self.leading * s ** int(at_origin.sum())
        for z in self.zeros[~at_origin]:
            h = h * (1 - s / z)
        for p in self.poles:
            h = h / (1 - s / p)
        return h

    def __repr__(self):
        return f"PoleZero({len(self.poles)} poles, {len(self.zeros)} zeros, gain {self.gain:g})"


class Circuit:
    """A circuit from SPICE netlist text.

    The text holds elements, `.model`, `.subckt` and `.param` lines; analyses
    are methods. `params` overrides `.param` values. Text given here needs no
    title line (one is added); pass `title=False` if the first line of the
    text is a title, as in a netlist file. `osdi` lists OSDI libraries
    (compact models compiled from Verilog-A) whose modules the `.model`
    lines may name, besides those the netlist loads itself with `.osdi`.
    """

    def __init__(self, netlist, params=None, title=True, base_dir=None, osdi=()):
        self.netlist = ("* electronsim\n" + netlist) if title else netlist
        self.params = {k: float(v) for k, v in (params or {}).items()}
        self.base_dir = None if base_dir is None else str(base_dir)
        self.osdi = [str(p) for p in ([osdi] if isinstance(osdi, (str, Path)) else osdi)]
        self._added_title = bool(title)     # messages count the lines of the text as given
        self.nodes, self.devices, self.warnings = _core.inspect(self.netlist, self.params, self.base_dir, self.osdi, self._added_title)

    @classmethod
    def from_file(cls, path, params=None, osdi=()):
        """Read a netlist file (first line: title)."""
        path = Path(path)
        return cls(path.read_text(), params=params, title=False, base_dir=path.parent, osdi=osdi)

    def with_params(self, **params):
        """A copy with parameter values changed."""
        c = Circuit.__new__(Circuit)
        c.netlist, c.base_dir, c.osdi, c._added_title = self.netlist, self.base_dir, self.osdi, self._added_title
        c.params = {**self.params, **{k: float(v) for k, v in params.items()}}
        c.nodes, c.devices, c.warnings = _core.inspect(c.netlist, c.params, c.base_dir, c.osdi, c._added_title)
        return c

    def _run(self, request, seed=None, device=None):
        tables, said, instead = _core.simulate(self.netlist, json.dumps([request]), self.params, seed, self.base_dir, self.osdi, device, self._added_title)
        self._note(said)
        if instead:
            # what the CPU did in place of the device
            warnings.warn(instead, RuntimeWarning, stacklevel=3)
        return _result(tables[0])

    def _note(self, said):
        # what an analysis found worth telling joins the warnings of the netlist
        self.warnings.extend(w for w in said if w not in self.warnings)

    def run(self):
        """Run the analyses written in the netlist (`.op`, `.tran`, ...): a list
        with one result for each. With `.step` lines, or a `.temp` line with
        several temperatures, they are run for every combination of the
        values, and `result.step` says which values a result belongs to. (The
        methods for one analysis, `op()`, `tran()`, ..., run it once, with the
        values the netlist has outside its steps.)"""
        tables, said, _ = _core.simulate(self.netlist, "[]", self.params, None, self.base_dir, self.osdi, None, self._added_title)
        self._note(said)
        return [_result(t) for t in tables]

    def op(self, seed=None):
        """DC operating point."""
        return self._run({"type": "op"}, seed)

    def dc(self, source, start, stop, step, source2=None):
        """DC sweep of a source, of a resistor (its name), or of the
        temperature of the circuit (`"temp"`, degrees C);
        `source2=(name, start, stop, step)` nests a second sweep (the result
        then has `meta["outer"]`)."""
        return self._run({"type": "dc", "source": source, "start": start, "stop": stop, "step": step, "source2": source2})

    def ac(self, sweep, points, fstart, fstop, device=None):
        """Small-signal frequency response: `sweep` is "dec", "oct" or "lin".
        `device` names a GPU (`"cuda:0"`, `"vulkan:0"`, `"metal:0"`, see
        `electronsim.devices()`) that solves the frequencies as one batch;
        without it the CPU does. A circuit whose equations are not a batch
        (a transmission line, an S-parameter block, a large mesh) stays on
        the CPU, and a `RuntimeWarning` says so."""
        return self._run({"type": "ac", "sweep": sweep, "points": points, "fstart": fstart, "fstop": fstop}, device=device)

    def hb(self, frequencies, harmonics, guard=0, tstab=0.):
        """Driven harmonic balance. Solve guard extra orders beyond each reporting band.
        With tstab, a one-tone analysis starts from the last period of a transient
        of that length instead of the operating point."""
        return self._run({"type": "hb", "frequencies": np.atleast_1d(frequencies).tolist(),
                          "harmonics": np.atleast_1d(harmonics).tolist(), "guard": guard, "tstab": tstab})

    def pss(self, period=None, steps=256, tstab=0., oscillator=False, phase=None, method="gear"):
        """Shoot a driven circuit or find an oscillator period from a startup transient.
        `method` is the integration formula of the period: "gear" or "trap"."""
        return self._run(dict(type="pss", period=period, steps=steps, tstab=tstab,
                              oscillator=oscillator, phase=phase, method=method))

    def phase_noise(self, offsets, orbit=None, method="auto"):
        """Oscillator SSB phase noise (dBc/Hz), PPV, Floquet modes and white period jitter."""
        return self._run(dict(type="phasenoise",offsets=list(offsets),orbit=orbit,method=method))

    def pac(self, source, sweep, points, fstart, fstop, sidebands, orbit=None):
        """Unit-source conversion to each signal at f + k*f0, named signal@k."""
        return self._run(dict(type="pac", input=source, sweep=sweep, points=points, fstart=fstart,
                              fstop=fstop, sidebands=sidebands, orbit=orbit))

    def ptf(self, output, sweep, points, fstart, fstop, sidebands, output_band=0, reference=None, orbit=None):
        """Conversion from every independent source at f to the chosen output band."""
        return self._run(dict(type="ptf", output=output, reference=reference, sweep=sweep, points=points,
                              fstart=fstart, fstop=fstop, sidebands=sidebands, output_band=output_band, orbit=orbit))

    def pnoise(self, output, source, sweep, points, fstart, fstop, sidebands=None, output_band=0, reference=None, orbit=None, method=None):
        """One-sided folded noise and contributions at f + output_band*f0."""
        if method is None:
            method = "time" if sidebands is None else "fourier"
        if method == "fourier" and sidebands is None:
            raise ValueError("Fourier periodic noise requires a sideband count")
        return self._run(dict(type="pnoise", method=method, input=source, output=output, reference=reference, sweep=sweep,
                              points=points, fstart=fstart, fstop=fstop, sidebands=sidebands or 0,
                              output_band=output_band, orbit=orbit))

    def sampled_noise(self, output, phase, sweep, points, fstart, fstop, reference=None, orbit=None, method="time", flicker_band=None):
        """Voltage spectrum sampled once per period at phase in [0, 1). Optional flicker_band matches the transient OU corners."""
        return self._run(dict(type="pnoise", method=method, input="", output=output, reference=reference, sweep=sweep,
                              points=points, fstart=fstart, fstop=fstop, sample={"phase":phase},
                              flicker_band=flicker_band, orbit=orbit))

    def edge_jitter(self, output, threshold, sweep, points, fstart, fstop, edge="rising", reference=None, orbit=None, method="time"):
        """RMS timing jitter at the first matching crossing, integrated over the specified baseband."""
        if edge not in ("rising","falling"):
            raise ValueError("edge must be rising or falling")
        return self._run(dict(type="pnoise", method=method, input="", output=output, reference=reference, sweep=sweep,
                              points=points, fstart=fstart, fstop=fstop, sample={edge:threshold}, orbit=orbit))

    def transient_noise(self, tstep, tstop, seed=1, tstart=0., uic=False, fmin=None, fmax=None, source=None, common_draws=False, antithetic=False):
        """Fixed-step noise transient. source selects one or more device:kind labels."""
        if isinstance(source, (list, tuple)):
            source = ",".join(source)
        return self._run(dict(type="tran_noise", tstep=tstep, tstop=tstop, seed=seed, tstart=tstart,
                              uic=uic, fmin=fmin, fmax=fmax, source=source, common_draws=common_draws, antithetic=antithetic))

    def transient_noise_moment(self, output, tstep, tstop, *, fmin, fmax=None, reference=None, seeds=(), source=None, common_draws=False):
        """Source variances at the final sample of a fixed-step transient.

        Sum the second moments of the independent current innovations along
        the noiseless trajectory. Sources use the transient generator's OU
        bank. The initial circuit voltages are deterministic. For each seed,
        meta['samples'] also contains the linear response to that transient's
        actual draws. Set common_draws=True on both simulations to keep the
        same innovations even when a source density passes through zero.
        """
        if isinstance(source, (tuple, list)):
            source = ",".join(source)
        return self._run(dict(type="tran_noise_moment", output=output, reference=reference, seeds=list(seeds), source=source, common_draws=common_draws,
                              tstep=tstep, tstop=tstop, fmin=fmin, fmax=.5/tstep if fmax is None else fmax))

    def noise_ensemble(self, runs, tstep, tstop, signals=(), seed=1, **options):
        """Run consecutive independent noise seeds on one circuit using the CPU batch executor."""
        if isinstance(options.get("source"), (list, tuple)):
            options["source"] = ",".join(options["source"])
        return self.monte_carlo(runs, analysis="tran_noise", signals=signals, seed=seed,
                                tstep=tstep, tstop=tstop, **options)

    def tran(self, tstep, tstop, tstart=0.0, tmax=None, uic=False):
        """Transient analysis. The time points are those the integrator
        chose (`tstep` bounds the step); `uic=True` starts from the initial
        conditions instead of the operating point."""
        return self._run({"type": "tran", "tstep": tstep, "tstop": tstop, "tstart": tstart, "tmax": tmax, "uic": uic})

    def noise(self, output, source, sweep, points, fstart, fstop, reference=None):
        """Noise at the output node referred to the input source: signals
        `onoise` and `inoise` (V^2/Hz), `gain2`, and `onoise(device:kind)`
        per noise source."""
        return self._run({"type": "noise", "output": output, "reference": reference, "input": source, "sweep": sweep, "points": points, "fstart": fstart, "fstop": fstop})

    def sparameters(self, ports, sweep, points, fstart, fstop, z0=50.0, noise=False):
        """S-parameters seen from `ports` at the operating point: each port
        is a node name (against ground) or a pair of node names, and all have
        the reference resistance `z0`. The other analyses' sources play no
        part. Returns `SParameters`.

            sp = ckt.sparameters(["in", "out"], "lin", 201, 1e8, 5e9)
            abs(sp["s21"])

        With `ports=None` the ports are the RF ports of the netlist (voltage
        sources written with `portnum N [z0 R]`), each referred to its own
        `z0`, as the `.sp` analysis of a netlist takes them.

        With `noise=True` a two-port (the first port is its input) comes
        with its noise parameters: `sp["nf"]`, `sp["nfmin"]` (dB),
        `sp["rn"]` (ohm) and `sp["sopt"]`, for a source at the temperature
        of the circuit.
        """
        pairs = [] if ports is None else [(p, "0") if isinstance(p, str) else (str(p[0]), str(p[1])) for p in ports]
        res = self._run({"type": "sp", "ports": pairs, "z0": float(z0), "sweep": sweep, "points": points, "fstart": fstart, "fstop": fstop, "noise": bool(noise)})
        n = int(res.meta["ports"])
        z0s = res.meta.get("z0s") or [z0] * n
        same = all(z == z0s[0] for z in z0s)
        found = None
        if noise:
            found = {"temperature": res.meta["noise_temperature"], "frequency": res.sweep, "sopt": res["sopt"], **{k: res[k].real for k in ("nf", "nfmin", "rn")}}
        sp = SParameters(res.sweep, res.data[:n * n].reshape(n, n, -1).transpose(2, 0, 1), z0s[0] if same else z0s, found)
        sp.measures = res.measures
        return sp

    def tf(self, output, source, reference=None):
        """DC small-signal gain, input resistance and output resistance.
        `output` is a node (`"out"` or `"v(out)"`) or a current,
        `"i(vsense)"`: that through a voltage source, an inductor or a
        controlled voltage source."""
        return self._run({"type": "tf", "output": output, "reference": reference, "input": source})

    def sens(self, output, sweep=None, points=1, fstart=None, fstop=None, reference=None):
        """Sensitivities of an output to the parameters of the elements, in
        units of the output per unit of the parameter: of its value at the
        operating point, or with a sweep ("dec", "oct" or "lin") of the
        small-signal response over frequency (complex). `output` is a node
        or a current, as for `tf`.

            s = ckt.sens("out")
            s["r1"], s["q1:bf"], s["m1_w"]          # element, model, device line
            s["r1"] * s.meta["values"]["r1"]        # the change for a change of 100 %

        `meta["values"]` has the values of the parameters, `meta["output"]`
        (and `meta["output_imag"]`) the output. The names are those of
        ngspice's `.sens`; parameters that are zero are left out."""
        request = {"type": "sens", "output": output, "reference": reference}
        if sweep is not None:
            request |= {"sweep": sweep, "points": points, "fstart": fstart, "fstop": fstop if fstop is not None else fstart}
        return self._run(request)

    def pz(self, output, source, reference=None):
        """Poles and zeros of the small-signal transfer function from an
        independent source to an output voltage, at the operating point.
        Returns `PoleZero`: `poles` and `zeros` (complex, rad/s, a repeated
        root as many times as it is repeated), `gain` (at zero frequency),
        `leading` (what stands before the lowest power of `s`: the gain, or
        with zeros at the origin the constant that the gain cannot give) and
        the response `at(frequencies)`. For circuits of lumped elements (no
        transmission line or S-parameter block)."""
        res = self._run({"type": "pz", "output": output, "reference": reference, "input": source})
        s = np.asarray(res.data[:, 0], dtype=complex)
        n = int(res.meta["poles"])
        gain = res.meta["gain"]
        return PoleZero(s[:n], s[n:], float("inf") if gain is None else gain, res.meta.get("leading"))

    def monte_carlo(self, runs, analysis="op", signals=(), seed=1, device=None, **kwargs):
        """One analysis for `runs` samples of the statistical parameters of
        the netlist (`gauss`, `agauss`, `unif`, `aunif` in `.param`), in
        parallel. `analysis` is "op", "dc", "ac" or "tran" with the
        arguments of that method as keywords. Transient signals come on the
        uniform grid of `tstep`. With `analysis="ac"`, `device` names a GPU
        that solves every sample at every frequency as one batch (the
        operating points stay on the CPU); a `RuntimeWarning` says what
        the CPU had to do in its place. Sample `k` uses the seed
        `seed + k`: batches that are to be independent need seeds that
        differ by at least `runs`."""
        request = {"type": analysis, **kwargs}
        batch = _core.monte_carlo(self.netlist, json.dumps(request), int(runs), int(seed), [s for s in signals], self.params, self.base_dir, self.osdi, device, self._added_title)
        for w in batch["warnings"]:
            warnings.warn(w, RuntimeWarning, stacklevel=2)
        return Batch(batch)


def devices():
    """The devices of this machine: `"cpu"`, and the GPUs that can take the
    frequency sweeps of `Circuit.ac` and of Monte Carlo batches, as
    `"cuda:N name"` (NVIDIA, through CUDA), `"vulkan:N name"` (any GPU with
    double precision, through Vulkan) and `"metal:N name"` (Apple). A GPU
    that cannot be used is listed with a note saying why, and is refused
    when asked for."""
    return list(_core.devices())


def release_gpus():
    """Let go of the GPUs this process keeps open. A GPU is opened at its
    first use and kept for the calls that follow (opening one takes a tenth
    to half a second), so an idle process holds a few hundred megabytes of
    the GPU's memory until it exits or calls this. The next call that
    names a GPU opens it again. Returns how many were let go of."""
    return int(_core.release_gpus())


def simulate(path_or_text, params=None, osdi=()):
    """Run the analyses of a netlist file (or of netlist text with a title
    line) and return their results."""
    p = Path(str(path_or_text))
    if "\n" not in str(path_or_text) and p.exists():
        return Circuit.from_file(p, params, osdi=osdi).run()
    return Circuit(str(path_or_text), params, title=False, osdi=osdi).run()


def osdi_modules(path):
    """What an OSDI library holds: a dict with its `modules`, each with its
    `name` (the type to give a `.model`), `terminals`, `parameters` (of the
    instance or of the model, with units and descriptions) and
    `operating_point` variables."""
    return json.loads(_core.osdi_modules(str(path)))
