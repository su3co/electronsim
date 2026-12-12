"""Device simulation: the cross-section of a transistor, or a stack of layers,
solved for the current of every contact, from room temperature down to
millikelvin.

    import numpy as np
    from electronsim import device

    cold = device.mosfet(
        temperature=4.2,
        physics={"tail_width": 0.0035},
        bias=[{"drain": 0.05}] + device.sweep("gate", np.linspace(0, 1.2, 61)),
    )
    print(cold.swing())                      # mV per decade below threshold
    print(cold.log10_current("drain")[1])    # far below the smallest double

Poisson's equation and the two continuity equations are solved in two
dimensions with the densities kept as logarithms, so a temperature of 4 K or
0.1 K needs no extended precision. Lengths are in cm, densities in cm^-3,
energies in eV and voltages in V. A specification is plain data (`run` takes
it as a dictionary); `mosfet` and `stack` write it for the two structures.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import _core

__all__ = ["run", "mosfet", "soi", "stack", "sweep", "Result"]


class Result:
    """The bias points of a run, in the order they were asked for."""

    def __init__(self, out: dict):
        #: The grid: points along and across.
        self.grid = tuple(out["grid"])
        #: Every bias point as data: `bias` (the voltage of each contact),
        #: `terminals` (the current into the device at each contact) and
        #: `effort` (how the point was reached).
        self.points = out["points"]
        first = self.points[0]["terminals"] if self.points else []
        #: The names of the contacts.
        self.contacts = [t["contact"] for t in first]

    def __len__(self) -> int:
        return len(self.points)

    def __repr__(self) -> str:
        return f"<device.Result: {len(self)} bias points, contacts {', '.join(self.contacts)}, grid {self.grid[0]}x{self.grid[1]}>"

    def _terminal(self, contact: str) -> list[dict]:
        if contact not in self.contacts:
            raise KeyError(f"no contact named {contact!r}: this device has {', '.join(self.contacts) or 'no bias points'}")
        k = self.contacts.index(contact)
        return [p["terminals"][k] for p in self.points]

    def voltage(self, contact: str) -> np.ndarray:
        """The voltage of a contact at every bias point."""
        if contact not in self.contacts:
            raise KeyError(f"no contact named {contact!r}: this device has {', '.join(self.contacts) or 'no bias points'}")
        return np.array([p["bias"][contact] for p in self.points])

    def current(self, contact: str) -> np.ndarray:
        """The current into the device at a contact, in amperes for the width
        of the device (per cm^2 for a stack). A current below the smallest
        double is 0 here: `log10_current` still has its size."""
        return np.array([t["current"] for t in self._terminal(contact)])

    def log10_current(self, contact: str) -> np.ndarray:
        """The decimal logarithm of the size of the current at a contact,
        which exists where the current itself is too small to be a number
        (1e-400 A is -400 here). Not a number where no current flows at all."""
        ln = [t["ln_current"] for t in self._terminal(contact)]
        return np.array([math.nan if v is None else v / math.log(10) for v in ln])

    def charge(self, contact: str) -> np.ndarray:
        """Gauss-law charge on a contact in C, or C/cm² for a stack."""
        if contact not in self.contacts:
            raise KeyError(f"no contact named {contact!r}")
        k = self.contacts.index(contact)
        return np.array([point["charges"][k] for point in self.points])

    def capacitance(self, contact: str | None = None, drive: str | None = None) -> np.ndarray:
        """Signed quasi-static dQ/dV in F (F/cm² for stacks). Request with
        controls={"capacitance": True}. With no names, returns matrices in
        contact order, shape (bias, contact, drive). A single name selects
        its diagonal C-V curve. Two names select a mutual entry."""
        if any("capacitance" not in point for point in self.points):
            raise ValueError("request capacitance with controls={'capacitance': True}")
        n = len(self.contacts)
        matrix = np.asarray([point["capacitance"] for point in self.points]).reshape(len(self), n, n)
        if contact is None and drive is None:
            return matrix
        if contact not in self.contacts:
            raise KeyError(f"no contact named {contact!r}")
        drive = contact if drive is None else drive
        if drive not in self.contacts:
            raise KeyError(f"no contact named {drive!r}")
        return matrix[:, self.contacts.index(contact), self.contacts.index(drive)]

    def _carrier_values(self, key: str, carrier: str) -> np.ndarray:
        if carrier not in ("electron", "hole"):
            raise ValueError("carrier must be 'electron' or 'hole'")
        k = int(carrier == "hole")
        return np.asarray([point[key][k] for point in self.points], dtype=float)

    def effective_mobility(self, carrier: str = "electron") -> np.ndarray:
        """Mobile-charge weighted lateral low-field mobility on the central
        column in cm²/(V s)."""
        return self._carrier_values("effective_mobility", carrier)

    def effective_field(self, carrier: str = "electron") -> np.ndarray:
        """Magnitude of the local normal field weighted by mobile charge on
        the central column, in V/cm."""
        return self._carrier_values("effective_field", carrier)

    def swing(self, gate: str = "gate", contact: str = "drain") -> float:
        """The steepest subthreshold swing of a gate sweep, in mV per decade
        of current: the smallest change of the gate voltage per decade
        between two consecutive bias points where the current rises."""
        v, l = self.voltage(gate), self.log10_current(contact)
        dv, dl = np.diff(v), np.diff(l)
        rising = (dl > 0) & (dv != 0) & np.isfinite(dl)
        if not rising.any():
            raise ValueError(f"the current at {contact} never rises with {gate} in this run")
        return float(np.min(1e3 * np.abs(dv[rising]) / dl[rising]))


def run(spec: dict | str) -> Result:
    """Solve a specification: `temperature` (K), `structure` (`{"mosfet":
    {...}}` or `{"stack": {...}}`), `bias` (a list of bias points, each the
    voltage of some contacts by name; a contact a point leaves out stays
    where it was, 0 V at first), and optionally `physics` and `controls`.
    A name the simulator does not know is refused."""
    text = spec if isinstance(spec, str) else json.dumps(spec)
    return Result(json.loads(_core.device_run(text)))


def _spec(temperature: float, structure: dict, bias, physics, controls) -> dict:
    spec = {"temperature": float(temperature), "structure": structure, "bias": [dict(p) for p in bias]}
    if physics:
        spec["physics"] = dict(physics)
    if controls:
        spec["controls"] = dict(controls)
    return spec


def mosfet(temperature: float, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """A planar bulk MOSFET in cross-section, with the contacts `source`,
    `drain`, `gate` and `body`. Without further arguments it is an n-channel
    transistor 250 nm long; `polarity="p"`, `gate_length`, `oxide_thickness`,
    `substrate_doping`, `width` and the others set it (lengths in cm)."""
    return run(_spec(temperature, {"mosfet": structure}, bias, physics, controls))


def soi(temperature: float, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Fully depleted silicon film between a front gate and a buried oxide.
    The back-plane contact is named `back`. Set lateral and front-gate
    parameters in the nested `mosfet` dictionary."""
    return run(_spec(temperature, {"soi": structure}, bias, physics, controls))


def stack(temperature: float, layers, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Layers on top of one another between the contacts `top` and `bottom`,
    in one dimension: a resistor, a diode, a capacitor. Currents are per
    cm^2."""
    return run(_spec(temperature, {"stack": {"layers": [dict(l) for l in layers], **structure}}, bias, physics, controls))


def sweep(contact: str, values, **fixed: float) -> list[dict]:
    """Bias points that step one contact through `values`, with other
    contacts held at the voltages given by name."""
    return [{contact: float(v), **{k: float(x) for k, x in fixed.items()}} for v in values]
