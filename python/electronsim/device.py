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
it as a dictionary); `mosfet`, `soi` and `stack` construct the respective geometries.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np

from . import _core
from ._dot_transport import diamonds, exchange_energy, sequential_tunnelling, stability_diagram
from ._photodiode import PhotodiodeResult, photodiode

__all__ = ["PhotodiodeResult", "photodiode", "diamonds", "exchange_energy", "sequential_tunnelling", "stability_diagram", "quantum_dot", "calibrate_dot_offset", "confined_states", "run", "mosfet", "extruded_mosfet", "wire", "volume_solver_bytes", "soi", "stack", "sweep", "temperature_sweep", "extract_ekv", "evaluate_ekv", "calibrate_mosfet", "grid_current", "grid_spectrum", "Result"]


class Result:
    """The bias points of a run, in the order they were asked for."""

    def __init__(self, out: dict):
        #: The grid: points along and across.
        self.grid = tuple(out["grid"])
        self.axes = tuple(np.asarray(a) for a in out.get("axes", ()) if len(a))
        self.temperature = out.get("temperature")
        #: Every bias point as data: `bias` (the voltage of each contact),
        #: `terminals` (the current into the device at each contact) and
        #: `effort` (how the point was reached).
        self.points = out["points"]
        self._profile = out.get("run_profile")
        self._transient = out.get("transient")
        #: Why sparse LU finished a run that the iterative solver could not
        #: (a `RuntimeWarning` says so), else None.
        self.solver_fallback = out.get("solver_fallback")
        first = self.points[0]["terminals"] if self.points else []
        #: The names of the contacts.
        self.contacts = [t["contact"] for t in first]
        #: Those that exchange carriers with the silicon. The others are gates.
        self.ohmic_contacts = out.get("ohmic_contacts", [])

    def __len__(self) -> int:
        return len(self.points)

    def __repr__(self) -> str:
        return f"<device.Result: {len(self)} bias points, contacts {', '.join(self.contacts)}, grid {'x'.join(map(str,self.grid))}>"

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

    def levels(self) -> np.ndarray:
        """Orbital energies (eV), with axes (bias, state)."""
        if any("orbitals" not in p for p in self.points):
            raise ValueError("this run has no quantum region")
        return np.array([p["orbitals"]["levels"] for p in self.points])

    def valley_splittings(self, *, sites=False):
        """Interface-induced valley gaps (eV) by bias and spatial orbital or site."""
        if sites:
            return self._dot_values("site_valley_splittings")
        if any("valley_splittings" not in p.get("orbitals", {}) for p in self.points):
            raise ValueError("valley splittings require interface_valleys=True")
        return np.array([p["orbitals"]["valley_splittings"] for p in self.points])

    def _dot_values(self, key):
        if not self.points or key not in self.points[0]:
            raise ValueError("this observable requires a gate-defined quantum dot")
        return np.asarray([p[key] for p in self.points])

    def lever_arms(self, contact=None):
        """Dimensionless responses indexed by bias, site (left first), contact."""
        values = self._dot_values("lever_arms")
        return values if contact is None else values[..., self.contacts.index(contact)]

    def charging_energies(self):
        """Screened Hartree energy matrices (eV) indexed by bias, site and site."""
        return self._dot_values("charging_energies")

    def screening_response(self):
        """Frozen probe curvature (eV) and contact responses before/after loading.
        The returned arrays have axes (bias, load) and (bias, load, contact).
        """
        pairs = self._dot_values("screening")
        return (np.asarray([[s["energy"] for s in pair] for pair in pairs]),
                np.asarray([[s["lever_arms"] for s in pair] for pair in pairs]))

    def dot_capacitances(self, *, island=False):
        """Single-dot constant-interaction equivalents in F on (bias, contact).
        For a relaxed island, shell filling contributes to the addition energy.
        """
        if self.charging_energies().shape[1] != 1:
            raise ValueError("contact decomposition requires a single dot")
        energy = self.addition_energies() if island else self.charging_energies()[:,0,0]
        alpha = self.island_lever_arms() if island else self.lever_arms()[:,0]
        if np.any(energy <= 0):
            raise ValueError("contact decomposition requires positive addition energy")
        return alpha * (1.602176634e-19 / energy[:,None])

    def island_total_energies(self):
        """Ground-state energies (eV) at N-1, N and N+1 for each bias."""
        return np.asarray([s["total_energies"] for s in self._dot_values("island")])

    def island_energy_bounds(self):
        """Remaining variational energy gaps (eV) for an adaptive island."""
        islands = self._dot_values("island")
        if "energy_bounds" not in islands[0]:
            raise ValueError("full-grid energy bounds require adaptive_basis")
        return np.asarray([s["energy_bounds"] for s in islands])

    def addition_energies(self):
        """Second differences of the relaxed island energies (eV), by bias."""
        return np.asarray([s["addition_energy"] for s in self._dot_values("island")])

    def island_lever_arms(self, contact=None, *, between=None):
        """Response of the N to N+1 chemical potential to a gate.
        The default holds the basis and screening fixed. With a contact and
        between=(i,j), return the secant from two independently relaxed points.
        All other contact voltages must agree at the two points.
        """
        if between is not None:
            i,j = between
            if contact not in self.contacts:
                raise ValueError("select one contact for an island voltage difference")
            vi,vj = self.points[i]["bias"],self.points[j]["bias"]
            dv = vj[contact]-vi[contact]
            if dv == 0 or any(vi[c] != vj[c] for c in self.contacts if c != contact):
                raise ValueError("vary only the selected contact between the two bias points")
            totals = self.island_total_energies()
            mu = totals[:,2]-totals[:,1]
            return -(mu[j]-mu[i])/dv
        values = np.asarray([s["lever_arms"] for s in self._dot_values("island")])
        return values if contact is None else values[:, self.contacts.index(contact)]

    def island_electron_counts(self):
        """Electron number integrated over each box on (bias,z,y,x)."""
        counts = np.zeros((len(self), *reversed(self.grid)))
        for row, island in zip(counts, self._dot_values("island")):
            row.ravel()[island["nodes"]] = island["electron_counts"]
        return counts

    def exchange_energy(self, detuning=None, *, point=0):
        """Two-electron Hubbard exchange (eV) at a double-dot bias point."""
        return exchange_energy(self, detuning, point=point)

    def tunnel_couplings(self):
        """Absolute localized-site tunnel matrix element in eV at each double-dot bias."""
        values = self._dot_values("tunnel_coupling")
        if values.dtype == object:
            raise ValueError("tunnel coupling requires a double dot")
        return values

    def carrier_current(self, contact: str, carrier: str, point: int = 0) -> float:
        """Electron or hole conventional current into a contact at a fields-enabled bias."""
        entry = self._terminal(contact)[point]
        if "carrier_currents" not in entry:
            raise ValueError(f"request controls.fields for bias point {point}")
        return entry["carrier_currents"][("electron", "hole").index(carrier)]

    def fields(self, point: int = 0) -> dict[str, np.ndarray]:
        """Return DC fields at a requested bias, indexed by (z, y, x) or (y, x).
        The electric field has a leading x, y, z component axis. Coordinates
        are in self.axes in x, y, z order (cm). Missing material is NaN.
        """
        data = self.points[point].get("fields")
        if data is None:
            raise ValueError(f"request controls.fields for bias point {point}")
        shape = self.grid[::-1]
        return {name: np.asarray(values, dtype=float).reshape((3, *shape) if name == "electric_field" else shape)
                for name, values in data.items()}

    def potential(self):
        """Empty-dot electrostatic potential (V) indexed by bias, z, y and x."""
        return self._dot_values("potential").reshape(len(self), *reversed(self.grid))

    def wavefunctions(self) -> np.ndarray:
        """Real envelopes in cm^(-3/2), with axes (bias, state, z, y, x)."""
        shape = (*self.levels().shape, *reversed(self.grid))
        waves = np.zeros(shape)
        for row, p in zip(waves, self.points):
            o = p["orbitals"]
            row.reshape(len(row), -1)[:, o["nodes"]] = o["amplitudes"]
        return waves

    def run_profile(self):
        """Final device, optional device_reason for CPU fallback, buffer sizes and stage timings."""
        if self._profile is None:
            raise ValueError("request controls.profile to record the whole run")
        return self._profile

    def linear_profile(self):
        """Assembly, factor/preconditioner, and linear solve times and iteration counts at each bias."""
        if any("linear_profile" not in point for point in self.points):
            raise ValueError("request controls.profile to record a bias-point profile")
        return [point["linear_profile"] for point in self.points]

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
        """Charge on the metal of a contact by Gauss's law in C, or C/cm² for
        a stack: the terminal charge of a gate.

        The metal of an ohmic contact lies in neutral silicon and holds next
        to none, whatever the contact has supplied as carriers (a
        `RuntimeWarning` says so). If it is the only ohmic contact, its
        terminal charge is minus the sum of the others. Between several, only
        changes are defined: see `capacitance` and `transient`."""
        if contact not in self.contacts:
            raise KeyError(f"no contact named {contact!r}")
        if contact in self.ohmic_contacts:
            warnings.warn(f"{contact!r} is an ohmic contact: its Gauss charge leaves out the carriers it supplies and is not "
                          "a terminal charge. Use capacitance() for its changes", RuntimeWarning, stacklevel=2)
        k = self.contacts.index(contact)
        return np.array([point["charges"][k] for point in self.points])

    def capacitance(self, contact: str | None = None, drive: str | None = None) -> np.ndarray:
        """Signed quasi-static dQ/dV in F (F/cm² for stacks). Request with
        controls={"capacitance": True}. With no names, returns matrices in
        contact order, shape (bias, contact, drive). A single name selects
        its diagonal C-V curve. Two names select a mutual entry.

        It is the limit of Im(Y)/ω at low frequency. The charge of an ohmic
        contact is what it supplies as carriers, and every column adds to
        zero. The rows of ohmic contacts are NaN, with a `RuntimeWarning`,
        where that limit has no digits: a charge inside the device that
        almost nothing exchanges with the contacts, as on frozen-out dopants
        at 4 K under bias. `controls.frequencies` gives the capacitance at a
        frequency there."""
        if any("capacitance" not in point for point in self.points):
            raise ValueError("request capacitance with controls={'capacitance': True}")
        n = len(self.contacts)
        matrix = np.asarray([point["capacitance"] for point in self.points], dtype=float).reshape(len(self), n, n)
        if contact is not None or drive is not None:
            if contact not in self.contacts:
                raise KeyError(f"no contact named {contact!r}")
            drive = contact if drive is None else drive
            if drive not in self.contacts:
                raise KeyError(f"no contact named {drive!r}")
            matrix = matrix[:, self.contacts.index(contact), self.contacts.index(drive)]
        if np.isnan(matrix).any():
            warnings.warn("the quasi-static capacitance of the ohmic contacts is NaN at some bias points: they exchange a part "
                          "of the charge too slowly for a limit at zero frequency. Request controls.frequencies",
                          RuntimeWarning, stacklevel=2)
        return matrix

    def lattice_temperature(self) -> np.ndarray:
        """Node temperatures in kelvin, axes (bias, y, x), NaN in void cells."""
        return np.asarray([h["temperature"] for h in self.heat()], dtype=float).reshape(len(self), *self.grid[::-1])

    def heat(self) -> list[dict]:
        """Per-bias channel temperature, electrical and Joule power, and outgoing heat by contact."""
        if any("heat" not in p for p in self.points):
            raise ValueError("request self-heating with controls.thermal")
        return [p["heat"] for p in self.points]

    def frequencies(self) -> np.ndarray:
        """Small-signal sample frequencies in Hz."""
        if not self.points or "spectrum" not in self.points[0]:
            raise ValueError("request a frequency grid with controls.frequencies")
        return np.array([s["frequency"] for s in self.points[0]["spectrum"]])

    def admittance(self, contact=None, drive=None) -> np.ndarray:
        """Complex short-circuit Y in S, with axes (bias, frequency, terminal, drive)."""
        return self._frequency_matrix("y", contact, drive)

    def charge_response(self, contact=None, drive=None) -> np.ndarray:
        """Complex charge on the metal of each contact per applied volt in F
        (F/cm² for stacks), in contact order. As in `charge`, that of an ohmic
        contact leaves out the carriers it supplies."""
        return self._frequency_matrix("charge_response", contact, drive)

    def _frequency_matrix(self, field, contact, drive):
        self.frequencies()
        parts = np.asarray([[s[field] for s in p["spectrum"]] for p in self.points])
        y = parts[..., 0] + 1j*parts[..., 1]
        if contact is None and drive is None:
            return y
        drive = contact if drive is None else drive
        if contact not in self.contacts or drive not in self.contacts:
            raise KeyError("unknown frequency-response contact")
        return y[:, :, self.contacts.index(contact), self.contacts.index(drive)]

    def gate_capacitance(self, gate="gate", drive=None) -> np.ndarray:
        """Imaginary gate admittance divided by angular frequency, F or F/cm²."""
        return self.admittance(gate, drive).imag / (2*np.pi*self.frequencies())

    def noise(self, contact=None, other=None, *, source=None, spatial=False) -> np.ndarray:
        """One-sided current cross-spectrum in A²/Hz, indexed by bias, frequency and
        contact pair. Select a source by name, or set spatial=True for total
        contributions on the (y, x) or volume (z, y, x) grid requested by controls.noise.spatial."""
        if spatial and source is not None:
            raise ValueError("spatial maps include all source types")
        self.frequencies()
        def select(s):
            if "noise" not in s:
                raise ValueError("request noise with controls.noise and controls.frequencies")
            n = s["noise"]
            if spatial and "nodes" not in n:
                raise ValueError("request node contributions with controls.noise.spatial")
            return n["nodes"] if spatial else n["current"] if source is None else n["sources"][source]
        parts = np.asarray([[select(s) for s in p["spectrum"]] for p in self.points])
        matrix = parts[..., 0] + 1j*parts[..., 1]
        if spatial:
            matrix = matrix.reshape(*matrix.shape[:2], *self.grid[::-1], *matrix.shape[-2:])
        if contact is None and other is None:
            return matrix
        other = contact if other is None else other
        if contact not in self.contacts or other not in self.contacts:
            raise KeyError("unknown noise contact")
        return matrix[..., self.contacts.index(contact), self.contacts.index(other)]

    def gate_referred_noise(self) -> np.ndarray:
        """Drain current noise divided by |Ydg|² in V²/Hz. NaN for undefined gain."""
        if any("noise" not in s for p in self.points for s in p.get("spectrum", [{}])):
            raise ValueError("request noise with controls.noise and controls.frequencies")
        self.frequencies()
        return np.asarray([[s["noise"]["gate_referred"] for s in p["spectrum"]] for p in self.points], dtype=float)

    def optical_response(self, contact=None):
        """Complex terminal current per unit modulation of the generation profile.
        Axes are bias, frequency and (unless selected) contact. Current is A
        for a transistor or wire and A/cm² for a stack.
        """
        self.frequencies()
        if any("optical_response" not in s for p in self.points for s in p["spectrum"]):
            raise ValueError("optical response needs a nonzero generation profile")
        parts = np.asarray([[s["optical_response"] for s in p["spectrum"]] for p in self.points])
        response = parts[..., 0] + 1j*parts[..., 1]
        return response if contact is None else response[..., self.contacts.index(contact)]

    def cutoff_frequency(self) -> np.ndarray:
        """Short-circuit current-gain unity crossing, Hz. NaN outside the sampled band."""
        self.frequencies()
        return np.array([p.get("cutoff_frequency", np.nan) for p in self.points])

    def carrier_counts(self, name: str) -> np.ndarray:
        """Electron and hole counts in a named planar aperture, one row per DC point."""
        if any(name not in p.get("carrier_counts", {}) for p in self.points):
            raise ValueError(f"request the aperture {name!r} in controls.carrier_probes")
        return np.asarray([p["carrier_counts"][name] for p in self.points])

    def transient(self) -> dict:
        """Accepted time steps and terminal arrays in contact order. Time in s, current in
        A and charge in C (per cm² for a stack). At each terminal transferred
        charge is the Gauss charge change plus cumulative reservoir injection."""
        if self._transient is None:
            raise ValueError("request time evolution with controls.transient")
        fields = ("time", "bias", "charge", "current", "transferred")
        trace = {key: np.asarray([p[key] for p in self._transient]) for key in fields}
        if self._transient and "carrier_counts" in self._transient[0]:
            trace["carrier_counts"] = {name: np.array([p["carrier_counts"][name] for p in self._transient])
                                       for name in self._transient[0]["carrier_counts"]}
        if self._transient and "light_scale" in self._transient[0]:
            trace["light_scale"] = np.array([p["light_scale"] for p in self._transient])
        if self._transient and "injected" not in self._transient[0]:
            # Older saved traces contain both terms needed to recover the reservoir charge.
            trace["injected"] = trace["transferred"] - (trace["charge"] - trace["charge"][0])
        else:
            trace["injected"] = np.asarray([p["injected"] for p in self._transient])
        return trace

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

    def extraction_curve(self, temperature=None, *, current=True, capacitance=False):
        """Build fit arrays at this run's temperature. The SOI back gate occupies B."""
        if temperature is None:
            temperature = self.temperature
        if temperature is None or self.temperature is not None and temperature != self.temperature:
            raise ValueError("the curve needs the temperature of the original run")
        if not current and not capacitance:
            raise ValueError("select current or gate capacitance for extraction")
        body = "back" if "back" in self.contacts else "body"
        curve = {"temperature": float(temperature),
                 "volts": np.column_stack([self.voltage(k) for k in ("drain", "gate", "source", body)]).tolist()}
        if current:
            curve["id"] = self.current("drain").tolist()
        if capacitance:
            curve["cgg"] = self.capacitance("gate").tolist()
        return curve

    def figures(self, threshold_current: float = 1e-7, window=(1e-12, 1e-8)) -> dict:
        """Extract signed currents, thresholds in V, interval gm in S and gm/Id in 1/V.
        Currents specifying crossings are positive magnitudes in amperes."""
        samples = []
        for point, drain in zip(self.points, self._terminal("drain")):
            bias = point["bias"]
            if any(v != self.points[0]["bias"].get(name) for name, v in bias.items() if name != "gate"):
                raise ValueError("a transfer sweep needs fixed non-gate biases")
            samples.append(dict(vgs=bias["gate"]-bias["source"], vds=bias["drain"]-bias["source"],
                                current=drain["current"], ln_current=drain["ln_current"]))
        return json.loads(_core.device_figures(json.dumps(samples), threshold_current, window))

    def threshold(self, current: float = 1e-7, method: str = "constant_current") -> float:
        """Constant-current threshold or linear maximum-gm intercept minus Vds/2."""
        key = {"constant_current": "threshold_cc", "maximum_gm": "threshold_gm"}[method]
        value = self.figures(current)[key]
        if value is None:
            raise ValueError("threshold is outside the measured transfer curve")
        return value

    def transconductance(self) -> np.ndarray:
        return np.asarray(self.figures()["gm"])

    def gm_over_id(self) -> np.ndarray:
        return np.asarray(self.figures()["gm_over_id"], dtype=float)

    def dibl(self, high, current: float = 1e-7) -> float:
        """Barrier lowering in V/V from two sweeps at increasing |Vds|."""
        lo, hi = self.figures(current), high.figures(current)
        if lo["vds"]*hi["vds"] <= 0 or abs(hi["vds"]) <= abs(lo["vds"]):
            raise ValueError("DIBL needs increasing drain bias magnitudes of the same polarity")
        if lo["threshold_cc"] is None or hi["threshold_cc"] is None:
            raise ValueError("the threshold current must lie on both sweeps")
        return np.sign(lo["vds"])*(lo["threshold_cc"]-hi["threshold_cc"])/(abs(hi["vds"])-abs(lo["vds"]))

    def swing(self, gate: str = "gate", contact: str = "drain", *, window=None) -> float:
        """The steepest subthreshold swing of a gate sweep, in mV per decade
        of current: the smallest change of the gate voltage per decade
        between two consecutive bias points where the current rises."""
        if window is not None:
            if (gate, contact) != ("gate", "drain"):
                raise ValueError("windowed swing uses the gate and drain")
            value = self.figures(window=window)["swing_mv_dec"]
            if value is None:
                raise ValueError("the current window extends beyond the sweep")
            return value
        v, l = self.voltage(gate), self.log10_current(contact)
        dv, dl = np.diff(v), np.diff(l)
        rising = (dl > 0) & (dv != 0) & np.isfinite(dl)
        if not rising.any():
            raise ValueError(f"the current at {contact} never rises with {gate} in this run")
        return float(np.min(1e3 * np.abs(dv[rising]) / dl[rising]))


def confined_states(axes, band, *, region=None, states=4, masses=(0.19, 0.916, 0.19), silicon=None, interface_valleys=False):
    """Solve a supplied conduction edge (eV) on three increasing axes (x,y,z in cm).
    Band values have shape (nz,ny,nx). Optional silicon flags have cell shape
    (nz-1,ny-1,nx-1). Region lists two hard-wall coordinates per axis.
    interface_valleys treats the lower y wall as a flat Si/SiO2 interface.
    """
    axes = tuple(np.asarray(a, dtype=float) for a in axes)
    if len(axes) != 3 or any(a.ndim != 1 or len(a) < 3 for a in axes):
        raise ValueError("supply three grid axes with at least three nodes each")
    grid = tuple(map(len, axes))
    band = np.asarray(band, dtype=float)
    if band.shape != grid[::-1]:
        raise ValueError("band shape must be (nz, ny, nx)")
    if silicon is not None and np.shape(silicon) != tuple(n-1 for n in grid[::-1]):
        raise ValueError("silicon must have one flag per cell")
    cells = [] if silicon is None else np.asarray(silicon, dtype=bool).ravel()
    bounds = [(a[0], a[-1]) for a in axes] if region is None else region
    data = _core.device_confined_states(axes, band.ravel(), cells, bounds, masses, states, interface_valleys)
    return Result(dict(grid=grid, axes=axes, points=[dict(bias={}, terminals=[], orbitals=json.loads(data))]))


def volume_solver_bytes(spec: dict) -> int:
    """Bytes planned for the DC Poisson and coupled device matrices, vectors and readback."""
    if not hasattr(_core, "device_volume_bytes"):
        raise RuntimeError("volume memory planning needs a GPU volume solve, and this build of electronsim has none (the Linux and Windows wheels have)")
    return _core.device_volume_bytes(json.dumps(spec))


def run(spec: dict | str) -> Result:
    """Solve a specification: `temperature` (K), `structure` (`{"mosfet":
    {...}}` or `{"stack": {...}}`), `bias` (a list of bias points, each the
    voltage of some contacts by name; a contact a point leaves out stays
    where it was, 0 V at first), and optionally `physics` and `controls`.
    A name the simulator does not know is refused."""
    text = spec if isinstance(spec, str) else json.dumps(spec)
    result = Result(json.loads(_core.device_run(text)))
    if result.solver_fallback:
        warnings.warn(f"{result.solver_fallback}. Sparse LU took over. controls={{'linear_solver': 'lu'}} starts with it",
                      RuntimeWarning, stacklevel=3)
    return result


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


def extruded_mosfet(temperature: float, bias, *, planes=3, trench_width=0., trench_depth=None,
                    physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Volume with planes across the active width and optional oxide trenches at its sides (cm)."""
    volume=dict(mosfet=structure,planes=planes,trench_width=trench_width,trench_depth=trench_depth)
    return run(_spec(temperature, {"extruded_mosfet":volume}, bias, physics, controls))


def quantum_dot(temperature, bias, *, double=False, physics=None, controls=None, **structure):
    """Gate-defined silicon MOS dot. Set double=True for left and right plungers
    and a central barrier. All dimensions and quantum-region bounds are in cm.
    fixed_interface_charge counts signed elementary charges/cm². A positive
    flatband_offset (V) lowers every gate potential at fixed applied voltage.
    """
    return run(_spec(temperature, {"quantum_dot": dict(structure, double=double)}, bias, physics, controls))


def _bracketed_transition(residual, bracket, tolerance):
    """Solve in volts, stopping on the chemical potential residual in eV."""
    lo, hi = bracket
    if not (np.isfinite([lo, hi, tolerance]).all() and lo < hi and tolerance > 0):
        raise ValueError("supply an increasing finite voltage bracket and a positive energy tolerance")
    a = residual(lo)
    if abs(a) <= tolerance:
        return lo
    b = residual(hi)
    bisect = False
    for _ in range(64):
        if abs(a) <= tolerance:
            return lo
        if abs(b) <= tolerance:
            return hi
        if not np.isfinite([a,b]).all() or (a < 0) == (b < 0):
            raise ValueError("the voltage bracket must straddle the charge transition")
        x = lo - a * (hi - lo) / (b - a)
        # A root close to one end can be a good secant. Bisect only after
        # poor residual improvement or if roundoff reproduces an endpoint.
        if bisect or not lo < x < hi:
            x = (lo+hi)/2
        y = residual(x)
        bisect = abs(y) >= .8*min(abs(a),abs(b))
        if (y < 0) == (a < 0):
            lo,a = x,y
        else:
            hi,b = x,y
    raise RuntimeError("charge transition did not reach the requested energy tolerance")


def calibrate_dot_offset(temperature, bias, *, transition, bracket, tolerance=1e-5, **structure):
    """Common flat-band offset (V) that places electron `transition` at a reservoir.

    Supply one dictionary of applied voltages with source and drain at equilibrium.
    Electron 1 uses the lowest orbital. Later additions use the relaxed N−1 to N
    energy difference. Island options can select the basis and spin multiplicity.
    """
    if isinstance(transition,bool) or not isinstance(transition,(int,np.integer)) or transition < 1:
        raise ValueError("transition must be a positive electron number")
    transition = int(transition)
    lead = bias.get("source",0.)
    if bias.get("drain",0.) != lead or structure.get("double"):
        raise ValueError("offset calibration requires a single dot and equal reservoir voltages")
    island = dict(structure.pop("island", None) or {})
    if "flatband_offset" in structure:
        raise ValueError("supply a bracket for the fitted flatband_offset")
    if transition > 1:
        copies = island.get("multiplicity",4)
        if isinstance(copies,bool) or not isinstance(copies,(int,np.integer)) or copies < 1:
            raise ValueError("island multiplicity must be a positive integer")
        structure["island"] = {"adaptive_basis":True, **island, "multiplicity":int(copies), "electrons":transition-1}
        structure.setdefault("states",max(4,(transition-1)//int(copies)+1))

    def residual(offset):
        r = quantum_dot(temperature,[bias],flatband_offset=offset,**structure)
        mu = r.levels()[0,0] if transition == 1 else np.diff(r.island_total_energies()[0])[-1]
        return mu+lead
    return _bracketed_transition(residual,bracket,tolerance)


def wire(temperature: float, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """A rectangular silicon n-channel wire with a gate on all four oxide faces."""
    return run(_spec(temperature, {"wire":structure}, bias, physics, controls))


def soi(temperature: float, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Fully depleted silicon film between a front gate and a buried oxide.
    The back-plane contact is named `back`. Set lateral and front-gate
    parameters in the nested `mosfet` dictionary."""
    return run(_spec(temperature, {"soi": structure}, bias, physics, controls))


def regions(temperature: float, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Solve a rectangular cross-section. x, y and width are in cm.
    Give named boundary contacts, ordered rectangles, and explicit or graded axes.
    See the device guide for implants, interfaces and floating contacts.
    """
    return run(_spec(temperature, {"regions": structure}, bias, physics, controls))


def stack(temperature: float, layers, bias, *, physics: dict | None = None, controls: dict | None = None, **structure) -> Result:
    """Layers on top of one another between the contacts `top` and `bottom`,
    in one dimension: a resistor, a diode, a capacitor. Currents are per
    cm^2."""
    return run(_spec(temperature, {"stack": {"layers": [dict(l) for l in layers], **structure}}, bias, physics, controls))


def sweep(contact: str, values, **fixed: float) -> list[dict]:
    """Bias points that step one contact through `values`, with other
    contacts held at the voltages given by name."""
    return [{contact: float(v), **{k: float(x) for k, x in fixed.items()}} for v in values]

def temperature_sweep(spec: dict, temperatures, *, threshold_current=1e-7, window=(1e-12, 1e-8), high_vds=None) -> list[dict]:
    """Run the same transfer specification at each temperature, optionally extracting DIBL."""
    return json.loads(_core.device_temperature_sweep(json.dumps(spec), list(temperatures), threshold_current, window, high_vds))

def extract_ekv(curves, *, initial=None, width_um=1., length_um=None, floor_current=1e-15, weak_current=1e-7, fit_gm_over_id=False, fit_gds=False,
                weak_scale=0.3, relative_scale=0.1, gds_scale=0.2):
    """Fit one geometry-specific JSON card to measured or simulated curves across temperatures.
    Each curve has temperature, volts (D,G,S,B rows), and id in A and/or cgg in F.
    Current classification thresholds are absolute amperes per micrometre of width.
    fit_gm_over_id adds relative errors of adjacent transfer slopes to the objective.
    fit_gds fits the length modulation parameters to positive output secants below
    10% of the endpoint DC conductance. gds_scale sets their relative residual scale.
    Each residual refers to its curve and point. standard_errors contains local covariance
    estimates in card units, with None for active bounds or unresolved parameters."""
    data = []
    for curve in curves:
        row = dict(curve)
        for k in ("volts", "id", "cgg"):
            if k in row:
                row[k] = np.asarray(row[k], dtype=float).tolist()
        data.append(row)
    options = dict(initial={} if initial is None else initial, width_um=width_um, length_um=length_um,
                   floor_current=floor_current, weak_current=weak_current, fit_gm_over_id=fit_gm_over_id, fit_gds=fit_gds,
                   weak_scale=weak_scale, relative_scale=relative_scale, gds_scale=gds_scale)
    return json.loads(_core.device_extract_ekv(json.dumps(data), json.dumps(options)))


def evaluate_ekv(card, temperature, volts):
    """Evaluate a compact card on rows of terminal voltages in D,G,S,B order."""
    return json.loads(_core.device_evaluate_ekv(json.dumps(card), temperature, np.asarray(volts, dtype=float).tolist()))


def ekv_model(name, card):
    """Return a SPICE .model line for an extracted card dictionary."""
    if not name or not all(ch.isalnum() or ch in "_-" for ch in name):
        raise ValueError("invalid SPICE model name")
    fields = []
    for key, value in card.items():
        if not key.isidentifier():
            raise ValueError("invalid EKV parameter name")
        if key in ("noise","shot"):
            for axis, array in value.items():
                allowed=("white_ratio","gate_flicker","room_white_ratio","measured_gate_flicker") if key=="noise" else ("fano",)
                if axis not in ("temperature","drain","gate",*allowed):
                    raise ValueError(f"unknown noise table field {axis}")
                fields.append(f"{key}_{axis}=" + ":".join(repr(float(x)) for x in array))
            continue
        if key == "polarity":
            if value not in ("n", "p"):
                raise ValueError("polarity must be n or p")
        elif value is None and key == "length_um":
            continue
        else:
            value = repr(float(value))
        fields.append(f"{key}={value}")
    return f".model {name} cryoekv ({' '.join(fields)})"


def calibrate_mosfet(section, temperature, volts, current, knobs, *, length_offsets_cm=None):
    """Fit bounded physical parameters to signed currents at one temperature.
    section contains a MOSFET structure and optionally physics, barrier_shift
    (V) and access_ohm_um (per contact). Each knob gives parameter, initial,
    min, max and the finite-difference step, all in physical units. Optional
    per-bias drawn-length offsets (cm) are added to the common gate length.
    """
    data = dict(section=section, temperature=temperature, volts=np.asarray(volts).tolist(),
                id=np.asarray(current).tolist(), knobs=knobs)
    if length_offsets_cm is not None:
        data["length_offsets_cm"]=np.asarray(length_offsets_cm).tolist()
    return json.loads(_core.device_calibrate(json.dumps(data)))


def grid_current(section, temperature, volts):
    """DC current (A) at external D,G,S,B voltages, including both contact drops."""
    return np.asarray(_core.device_grid_current(json.dumps(section), temperature, np.asarray(volts).tolist()))

def grid_spectrum(section, temperature, volts, frequencies, noise=None, *, fields=False):
    """Intrinsic spectra at the settled D,G,S,B biases behind both access resistors."""
    return Result(json.loads(_core.device_grid_spectrum(json.dumps(section),temperature,
        np.asarray(volts).tolist(),list(frequencies),json.dumps(noise),json.dumps(fields))))
