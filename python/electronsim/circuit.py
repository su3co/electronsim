"""Circuits and their analyses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _core


class Result:
    """Signals of one analysis.

    `res["v(out)"]` is the signal as an array over `res.sweep` (time,
    frequency, or the swept source); AC signals are complex. `res.names`
    lists the signals; `res.meta` holds the scalars (iterations, device
    operating points, noise totals).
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

    def __getitem__(self, name):
        try:
            i = self.names.index(name.lower())
        except ValueError:
            raise KeyError(f"no signal {name!r}; the signals are {self.names}") from None
        v = self.data[i]
        return v[0] if self.kind in ("op", "tf") else v

    def __contains__(self, name):
        return name.lower() in self.names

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

    def as_dict(self):
        return {n: self[n] for n in self.names}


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


class Circuit:
    """A circuit from SPICE netlist text.

    The text holds elements, `.model`, `.subckt` and `.param` lines; analyses
    are methods. `params` overrides `.param` values. Text given here needs no
    title line (one is added); pass `title=False` if the first line of the
    text is a title, as in a netlist file.
    """

    def __init__(self, netlist, params=None, title=True, base_dir=None):
        self.netlist = ("* electronsim\n" + netlist) if title else netlist
        self.params = {k: float(v) for k, v in (params or {}).items()}
        self.base_dir = None if base_dir is None else str(base_dir)
        self.nodes, self.devices, self.warnings = _core.inspect(self.netlist, self.params, self.base_dir)

    @classmethod
    def from_file(cls, path, params=None):
        """Read a netlist file (first line: title)."""
        path = Path(path)
        return cls(path.read_text(), params=params, title=False, base_dir=path.parent)

    def with_params(self, **params):
        """A copy with parameter values changed."""
        c = Circuit.__new__(Circuit)
        c.netlist, c.base_dir = self.netlist, self.base_dir
        c.params = {**self.params, **{k: float(v) for k, v in params.items()}}
        c.nodes, c.devices, c.warnings = _core.inspect(c.netlist, c.params, c.base_dir)
        return c

    def _run(self, request, seed=None):
        tables, _ = _core.simulate(self.netlist, json.dumps([request]), self.params, seed, self.base_dir)
        return Result(tables[0])

    def run(self):
        """Run the analyses written in the netlist (`.op`, `.tran`, ...)."""
        tables, _ = _core.simulate(self.netlist, "[]", self.params, None, self.base_dir)
        return [Result(t) for t in tables]

    def op(self, seed=None):
        """DC operating point."""
        return self._run({"type": "op"}, seed)

    def dc(self, source, start, stop, step, source2=None):
        """DC sweep of a source; `source2=(name, start, stop, step)` nests a
        second sweep (the result then has `meta["outer"]`)."""
        return self._run({"type": "dc", "source": source, "start": start, "stop": stop, "step": step, "source2": source2})

    def ac(self, sweep, points, fstart, fstop):
        """Small-signal frequency response: `sweep` is "dec", "oct" or "lin"."""
        return self._run({"type": "ac", "sweep": sweep, "points": points, "fstart": fstart, "fstop": fstop})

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

    def tf(self, output, source, reference=None):
        """DC small-signal gain, input resistance and output resistance."""
        return self._run({"type": "tf", "output": output, "reference": reference, "input": source})

    def monte_carlo(self, runs, analysis="op", signals=(), seed=1, **kwargs):
        """One analysis for `runs` samples of the statistical parameters of
        the netlist (`gauss`, `agauss`, `unif`, `aunif` in `.param`), in
        parallel. `analysis` is "op", "dc", "ac" or "tran" with the
        arguments of that method as keywords. Transient signals come on the
        uniform grid of `tstep`."""
        request = {"type": analysis, **kwargs}
        return Batch(_core.monte_carlo(self.netlist, json.dumps(request), int(runs), int(seed), [s for s in signals], self.params, self.base_dir))


def simulate(path_or_text, params=None):
    """Run the analyses of a netlist file (or of netlist text with a title
    line) and return their results."""
    p = Path(str(path_or_text))
    if "\n" not in str(path_or_text) and p.exists():
        return Circuit.from_file(p, params).run()
    return Circuit(str(path_or_text), params, title=False).run()
