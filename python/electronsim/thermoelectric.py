"""Heat and current in thin films: conduction, the Seebeck voltage, Peltier and Thomson heat.

A `Sheet` is a rectangular grid on which films are laid: a plan view of thin
layers (a membrane with its conductors), or, with one film and its depth as
the thickness, a cross-section. Every film conducts heat along the sheet,
stores it, and, if its material conducts, carries current with its Seebeck
coefficient. The temperature is taken as uniform through the films at a
point, and conducting films that share a point are in contact there.

Units are SI throughout: metres, kelvin, watts, volts, amperes, seconds.

    from electronsim import thermoelectric as te

    n = te.Material("n", conductivity=30., capacity=1.6e6, electrical=5e4, seebeck=-200e-6)
    bar = te.Sheet([0., 50e-6, 100e-6], [0., 2e-6])
    bar.film(n, 1e-6)
    bar.hold((0., 0., 0., 2e-6), 300.)
    bar.hold((100e-6, 100e-6, 0., 2e-6), 310.)
    bar.terminal("cold", (0., 0., 0., 2e-6), voltage=0.)
    bar.terminal("hot", (100e-6, 100e-6, 0., 2e-6))
    print(bar.solve().terminals["hot"]["voltage"])      # 2 mV: -S times 10 K
"""
from dataclasses import dataclass
import json

import numpy as np

from . import _core

BOLTZMANN = 1.380649e-23
STEFAN = 5.670374419e-8


@dataclass(frozen=True)
class Material:
    """Thermal conductivity in W/(m K), heat capacity in J/(m³ K), electrical
    conductivity in S/m (None: an insulator) and Seebeck coefficient in V/K,
    each a number or one value per entry of `temperature` (K, increasing).
    Between the entries the values are linear, outside they keep the end value."""

    name: str
    conductivity: object
    capacity: object
    electrical: object = None
    seebeck: object = None
    temperature: object = (300.,)

    def _column(self, value):
        t = np.atleast_1d(np.asarray(self.temperature, dtype=float))
        if value is None:
            return None
        v = np.atleast_1d(np.asarray(value, dtype=float))
        if v.size == 1:
            v = np.full(t.size, v[0])
        if v.shape != t.shape:
            raise ValueError(f"{self.name}: one value per temperature")
        return v

    def __post_init__(self):
        # plain tuples, so that two materials of the same values compare equal
        for name in ("conductivity", "capacity", "electrical", "seebeck", "temperature"):
            v = getattr(self, name)
            if v is not None and np.ndim(v) > 0:
                object.__setattr__(self, name, tuple(float(x) for x in np.asarray(v, dtype=float).ravel()))
        t = np.atleast_1d(np.asarray(self.temperature, dtype=float))
        if t.ndim != 1 or np.any(np.diff(t) <= 0) or np.any(t <= 0) or not np.all(np.isfinite(t)):
            raise ValueError(f"{self.name}: temperatures must be positive and increasing")
        for name in ("conductivity", "capacity", "electrical"):
            v = self._column(getattr(self, name))
            if v is not None and (np.any(v < 0) or not np.all(np.isfinite(v))):
                raise ValueError(f"{self.name}: {name} must be finite and not negative")
        if self.conductivity is None or self.capacity is None:
            raise ValueError(f"{self.name}: a material needs a thermal conductivity and a heat capacity")
        if self.seebeck is not None and self.electrical is None:
            raise ValueError(f"{self.name}: a Seebeck coefficient needs an electrical conductivity")
        if self.seebeck is not None and not np.all(np.isfinite(self._column(self.seebeck))):
            raise ValueError(f"{self.name}: the Seebeck coefficient must be finite")

    def at(self, temperature):
        """The four properties at a temperature, as a dict (None where the material has none)."""
        t = np.atleast_1d(np.asarray(self.temperature, dtype=float))
        out = {}
        for name in ("conductivity", "capacity", "electrical", "seebeck"):
            v = self._column(getattr(self, name))
            out[name] = None if v is None else float(np.interp(temperature, t, v))
        return out

    def table(self):
        t = np.atleast_1d(np.asarray(self.temperature, dtype=float))
        out = dict(temperature=t.tolist(), conductivity=self._column(self.conductivity).tolist(), capacity=self._column(self.capacity).tolist())
        if self.electrical is not None:
            out["electrical"] = self._column(self.electrical).tolist()
        if self.seebeck is not None:
            out["seebeck"] = self._column(self.seebeck).tolist()
        return out


def lines(breaks, step):
    """Grid lines through every value of `breaks`, no further apart than `step`."""
    breaks = np.unique(np.round(np.asarray(breaks, dtype=float), 15))
    if breaks.size < 2 or not step > 0:
        raise ValueError("grid lines need two different positions and a positive step")
    parts = [np.linspace(a, b, max(1, int(np.ceil((b-a)/step-1e-9)))+1)[:-1] for a, b in zip(breaks[:-1], breaks[1:])]
    return np.append(np.concatenate(parts), breaks[-1])


class Sheet:
    """Films on the rectangular grid of the lines `x` and `y` (m), in surroundings at `bath` (K)."""

    def __init__(self, x, y, bath=300.):
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1 or self.x.size < 2 or self.y.size < 2 or np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) <= 0):
            raise ValueError("grid lines must increase, at least two each way")
        if not bath > 0:
            raise ValueError("the bath temperature must be positive")
        self.bath = float(bath)
        self.shape = (self.y.size-1, self.x.size-1)
        self.materials, self._thickness = [], []
        self._held = np.full((self.y.size, self.x.size), np.nan)
        self._flux = np.zeros(self.shape)
        self._exchange = np.zeros(self.shape)
        self._emissivity = np.zeros(self.shape)
        self._terminals, self._probes = {}, {}

    # selections
    def cells(self, box=None):
        """The cells whose centres lie in `box = (x0, x1, y0, y1)` (all of them without a box)."""
        if box is None:
            return np.ones(self.shape, dtype=bool)
        x0, x1, y0, y1 = box
        cx, cy = .5*(self.x[1:]+self.x[:-1]), .5*(self.y[1:]+self.y[:-1])
        return np.outer((cy > y0) & (cy < y1), (cx > x0) & (cx < x1))

    def nodes(self, box):
        """The grid points in `box`, its border included."""
        x0, x1, y0, y1 = box
        ex, ey = 1e-9*(self.x[-1]-self.x[0]), 1e-9*(self.y[-1]-self.y[0])
        return np.outer((self.y >= y0-ey) & (self.y <= y1+ey), (self.x >= x0-ex) & (self.x <= x1+ex))

    def _area(self):
        return np.outer(np.diff(self.y), np.diff(self.x))

    # building
    def film(self, material, thickness, box=None):
        """Lay `thickness` of a material on the cells of `box`. Laid twice, a material adds up."""
        if not thickness > 0:
            raise ValueError("a film needs a positive thickness")
        cells = self.cells(box)
        if not cells.any():
            raise ValueError(f"no cell of the grid lies in {box}")
        for k, m in enumerate(self.materials):
            if m is material or m == material:
                self._thickness[k][cells] += thickness
                return self
        self.materials.append(material)
        self._thickness.append(np.where(cells, float(thickness), 0.))
        return self

    def clear(self, box):
        """Remove every film from the cells of `box` (an opening)."""
        cells = self.cells(box)
        for t in self._thickness:
            t[cells] = 0.
        return self

    def thickness(self, material):
        """The thickness of a material in every cell."""
        for k, m in enumerate(self.materials):
            if m is material or m == material:
                return self._thickness[k].copy()
        return np.zeros(self.shape)

    def hold(self, box, temperature=None):
        """Hold the grid points of `box` at a temperature (the bath's without one)."""
        self._held[self.nodes(box)] = self.bath if temperature is None else float(temperature)
        return self

    def absorb(self, box=None, power=None, flux=None):
        """Absorbed heat on the cells of `box`: `power` in W spread evenly over them, or `flux` in W/m²."""
        if (power is None) == (flux is None):
            raise ValueError("give the absorbed power or its flux")
        cells = self.cells(box) & self.covered()
        if not cells.any():
            raise ValueError(f"no film lies in {box}")
        self._flux[cells] += flux if power is None else power/self._area()[cells].sum()
        return self

    def exchange(self, coefficient, box=None):
        """Heat given to the bath per area and kelvin, W/(m² K), both faces together (a gas, for
        instance). It replaces what the cells had."""
        self._exchange[self.cells(box)] = coefficient
        return self

    def radiate(self, emissivity, box=None):
        """Radiation to the bath with an `emissivity` that is the sum of those of the two faces. It
        replaces what the cells had."""
        self._emissivity[self.cells(box)] = emissivity
        return self

    def terminal(self, name, box, voltage=None, current=None, load=None):
        """Join the conductors at the grid points of `box` into a terminal: held at `voltage`, fed
        `current`, loaded with `load` ohm to zero volts, or (none given) left open."""
        if sum(v is not None for v in (voltage, current, load)) > 1:
            raise ValueError("give one of voltage, current and load")
        self._terminals[name] = (self.nodes(box), {k: float(v) for k, v in (("voltage", voltage), ("current", current), ("load", load)) if v is not None})
        return self

    def probe(self, name, x, y):
        """Report the temperature rise at the grid point nearest to (x, y) in time and against frequency."""
        self._probes[name] = (int(np.argmin(abs(self.y-y))), int(np.argmin(abs(self.x-x))))
        return self

    def covered(self):
        """The cells that carry a film."""
        return np.sum(self._thickness, axis=0) > 0 if self._thickness else np.zeros(self.shape, dtype=bool)

    def _corners(self, cells):
        """A quantity per cell shared out to its four grid points."""
        out = np.zeros((self.y.size, self.x.size))
        for dj in (0, 1):
            for di in (0, 1):
                out[dj:dj+self.shape[0], di:di+self.shape[1]] += .25*cells
        return out

    def network(self):
        """The nodes, links and sources as the solver takes them (a dict of plain lists)."""
        if not self.materials:
            raise ValueError("the sheet carries no film")
        ny, nx = self.shape
        dx, dy = np.diff(self.x), np.diff(self.y)
        index = np.arange((ny+1)*(nx+1)).reshape(ny+1, nx+1)
        a, b, mat, factor, cnode, cmat, cvol = [], [], [], [], [], [], []
        conducting = np.zeros((ny+1, nx+1), dtype=bool)
        for k, (m, t) in enumerate(zip(self.materials, self._thickness)):
            if not t.any():
                continue
            # along x: the half heights of the cells below and above a grid line
            pad = np.zeros((ny+2, nx))
            pad[1:-1] = t*dy[:, None]/2
            fx = (pad[:-1]+pad[1:])/dx[None, :]
            sel = fx > 0
            a.append(index[:, :-1][sel]); b.append(index[:, 1:][sel]); factor.append(fx[sel]); mat.append(np.full(sel.sum(), k))
            pad = np.zeros((ny, nx+2))
            pad[:, 1:-1] = t*dx[None, :]/2
            fy = (pad[:, :-1]+pad[:, 1:])/dy[:, None]
            sel = fy > 0
            a.append(index[:-1][sel]); b.append(index[1:][sel]); factor.append(fy[sel]); mat.append(np.full(sel.sum(), k))
            volume = self._corners(t*self._area())
            sel = volume > 0
            cnode.append(index[sel]); cvol.append(volume[sel]); cmat.append(np.full(sel.sum(), k))
            if m.electrical is not None:
                conducting |= sel
        present = self._corners(self.covered().astype(float)) > 0
        covered = self.covered()
        area = self._area()

        def per_node(cells):
            v = self._corners(np.where(covered, cells, 0.))
            sel = (v != 0) & present
            return dict(node=index[sel].tolist(), value=v[sel].tolist())

        held = np.isfinite(self._held) & present
        net = dict(bath=self.bath, materials=[m.table() for m in self.materials], nodes=int(index.size),
                   links=dict(a=np.concatenate(a).tolist(), b=np.concatenate(b).tolist(), material=np.concatenate(mat).tolist(), factor=np.concatenate(factor).tolist()),
                   capacity=dict(node=np.concatenate(cnode).tolist(), material=np.concatenate(cmat).tolist(), volume=np.concatenate(cvol).tolist()),
                   exchange=per_node(self._exchange*area), radiation=per_node(self._emissivity*area), power=per_node(self._flux*area),
                   fixed=dict(node=index[held].tolist(), value=self._held[held].tolist()), terminals=[], probes=[])
        for name, (nodes, drive) in self._terminals.items():
            nodes = nodes & conducting
            if not nodes.any():
                raise ValueError(f"terminal {name} touches no conductor")
            net["terminals"].append(dict(name=name, nodes=index[nodes].tolist(), **drive))
        for name, (j, i) in self._probes.items():
            if not present[j, i]:
                raise ValueError(f"probe {name} lies on no film")
            net["probes"].append(int(index[j, i]))
        return net

    def solve(self, times=None, scale=None, substeps=1, initial=None, frequencies=None, tolerance=1e-10):
        """The steady state; with `times` (s) and `scale` the response in time to the absorbed
        heat times `scale` (linear between the times; the run starts from the steady state at
        the first scale, or from the `initial` temperatures, one per grid point); with
        `frequencies` (Hz) the response to a small modulation of the absorbed heat."""
        net = self.network()
        net["tolerance"] = tolerance
        if times is not None:
            times, scale = np.asarray(times, dtype=float), np.asarray(scale, dtype=float)
            net["transient"] = dict(times=times.tolist(), scale=scale.tolist(), substeps=int(substeps))
            if initial is not None:
                start = np.asarray(initial, dtype=float)
                if start.shape != self._held.shape:
                    raise ValueError("initial needs one temperature per grid point")
                net["initial"] = np.where(np.isfinite(start), start, self.bath).ravel().tolist()
        if frequencies is not None:
            net["frequencies"] = np.atleast_1d(np.asarray(frequencies, dtype=float)).tolist()
        return Solution(self, json.loads(_core.thermoelectric_run(json.dumps(net))))


class Solution:
    """What `Sheet.solve` found. Fields are arrays over the grid points, `nan` away from the films."""

    def __init__(self, sheet, raw):
        self.sheet, self.raw = sheet, raw
        steady = raw["steady"]
        self._set(steady)
        self.steady = steady
        t, h = raw.get("transient"), raw.get("harmonic")
        names = list(sheet._probes)
        if t:
            self.times = np.array(t["times"])
            self.voltage = {k: np.array(v) for k, v in t["voltage"].items()}
            self.current = {k: np.array(v) for k, v in t["current"].items()}
            self.probes = {k: np.array(v) for k, v in zip(names, t["probes"])}
            self.balances = t["balance"]
            self._set(t["last"])
        if h:
            self.frequencies = np.array(h["frequencies"])
            self.response = {k: np.array(v)@np.array([1, 1j]) for k, v in h["voltage"].items()}
            self.probe_response = {k: np.array(v)@np.array([1, 1j]) for k, v in zip(names, h["probes"])}

    def _field(self, values):
        return np.array([np.nan if v is None else v for v in values]).reshape(self.sheet._held.shape)

    def _set(self, state):
        self.temperature, self.rise, self.potential = (self._field(state[k]) for k in ("temperature", "rise", "potential"))
        self.terminals, self.balance, self.iterations = state["terminals"], state["balance"], state["iterations"]
        self._fixed_heat = np.array(state["fixed_heat"])

    def heat(self, box=None):
        """The heat that the held grid points of `box` take up (W); all held points without a box."""
        held = np.isfinite(self.sheet._held) & np.isfinite(self.temperature)
        taken = np.zeros(held.shape)
        taken[held] = self._fixed_heat
        return float(taken.sum() if box is None else taken[self.sheet.nodes(box)].sum())


# Materials. The guide page on thermopiles names the measurement behind every number here.

_Q = 1.602176634e-19
_TABLE = np.arange(200., 451., 10.)
# heat capacity of the crystal in J/(mol K) against K (thermochemical tables), molar mass in g/mol, density in g/m³
_CP = dict(silicon=((100., 200., 250., 298.15, 300., 350., 400., 450., 500.), (7.268, 15.636, 18.221, 20.000, 20.050, 21.276, 22.142, 22.803, 23.330), 28.0855, 2.330e6),
           aluminium=((100., 200., 250., 298.15, 300., 350., 400., 450., 500.), (12.997, 21.338, 23.084, 24.209, 24.247, 25.113, 25.784, 26.335, 26.842), 26.9815386, 2.699e6))
# what the diffusive term leaves of the Seebeck coefficient of bulk silicon: V/K at 300 K and low doping, the power of 300/T, V/K left at high doping
_REST = dict(n=(320e-6, 2.4, 60e-6), p=(285e-6, 3.1, 75e-6))
_REST_DENSITY = (6.4e18, 1.2, 3.2)


def _temperatures(temperature, low=100., high=500.):
    t = _TABLE if temperature is None else np.atleast_1d(np.asarray(temperature, dtype=float))
    if t.ndim != 1 or np.any(np.diff(t) <= 0) or t[0] < low or t[-1] > high:
        raise ValueError(f"temperatures must increase and lie between {low:g} and {high:g} K, where the material tables hold")
    return t


def _capacity(of, t):
    kelvin, cp, mass, density = _CP[of]
    return np.interp(t, kelvin, cp)*density/mass


def _carrier(carrier):
    if carrier not in ("n", "p"):
        raise ValueError("the carrier is 'n' or 'p'")
    return carrier


def silicon_resistivity(density, carrier):
    """The resistivity in Ω m of silicon at 300 K doped with `density` (cm⁻³) of phosphorus
    ('n') or boron ('p'): the standard fits to measurements, 1e12 to 4e20 cm⁻³ for phosphorus
    and 1e14 to 1e20 cm⁻³ for boron."""
    n = np.asarray(density, dtype=float)
    if np.any(n < 1e12) or np.any(n > 4e20):
        raise ValueError("the resistivity fits hold from 1e12 to 4e20 dopants per cm³")
    if _carrier(carrier) == "n":
        x = np.log10(n/1e16)
        product = 10**((-3.0652+2.1853*x-0.61080*x**2+0.056189*x**3)/(1-0.67642*x+0.19542*x**2-0.018100*x**3))
    else:
        product = 0.00215+(0.02053-0.00215)/(1+(n/4.09e18)**-0.727)
    return product/(1.602e-19*n)/100.


def phonon_drag(density, temperature, carrier):
    """What the diffusive term leaves of the Seebeck coefficient of bulk single-crystal silicon,
    as a magnitude in V/K: the drag of the phonons on the carriers (strong in lightly doped
    silicon, growing fast on cooling) and, at high doping, a constant remainder. An empirical
    form fitted to measurements on bulk crystals with `density` dopants per cm³ between 1e14
    and 1e20 and from 135 to 450 K; it does not hold in films thinner than the path of the
    phonons, where the drag is lost."""
    a, power, stays = _REST[_carrier(carrier)]
    n0, b, q = _REST_DENSITY
    t = np.asarray(temperature, dtype=float)/300.
    return a*t**-power/(1+(np.asarray(density, dtype=float)/(n0*t**q))**b)+stays


def silicon(donors=0., acceptors=0., temperature=None, scattering=-0.5, drag=True, resistivity=None, conductivity=None, name=None):
    """Single-crystal silicon with `donors` and `acceptors` per cm³, as a material over
    `temperature` (K; 200 to 450 K in steps of 10 without one).

    The Seebeck coefficient has a computed and an empirical part. Computed: the Fermi level
    from charge neutrality with the device solver's bands and incomplete ionisation, and from
    it the diffusive thermopower of each band for a relaxation time that goes as the carrier
    energy to the power `scattering` (-1/2: acoustic phonons; 3/2: ionised impurities), the
    two bands weighted by their conductivities. Empirical: `phonon_drag`, added with `drag`
    (the default; leave it out for thin films and for polycrystalline silicon).

    The resistivity at 300 K is `resistivity` (Ω m) or, with one kind of dopant, the standard
    relation `silicon_resistivity`; its change with temperature is that of the solver's
    mobility model. The thermal conductivity is the solver's value for the pure crystal unless
    `conductivity` (W/(m K), a number or one per temperature) gives that of the doped or thin
    material, and the heat capacity is the crystal's."""
    t = _temperatures(temperature)
    if not (donors >= 0 and acceptors >= 0 and donors != acceptors):
        raise ValueError("silicon needs dopant densities that are not negative and not equal")
    ask = dict(donors=float(donors), acceptors=float(acceptors), temperature=list(t)+[300.], scattering=float(scattering))
    raw = json.loads(_core.thermoelectric_silicon(json.dumps(ask)))
    carrier = "n" if donors > acceptors else "p"
    kelvin = np.array(raw["temperature"])
    seebeck, electrical = np.array(raw["seebeck"]), np.array(raw["electrical"])
    if drag:
        # each band carries its own, weighted as the diffusive parts are
        band = _Q*np.array([raw["electrons"], raw["holes"]])*np.array(raw["mobility"]).T
        net = abs(donors-acceptors)
        seebeck = seebeck+(band[1]*phonon_drag(net, kelvin, "p")-band[0]*phonon_drag(net, kelvin, "n"))/band.sum(axis=0)
    if resistivity is None and min(donors, acceptors) == 0:
        resistivity = float(silicon_resistivity(max(donors, acceptors), carrier))
    if resistivity is not None:
        if not resistivity > 0:
            raise ValueError("the resistivity must be positive")
        electrical = electrical/(electrical[-1]*resistivity)
    thermal = np.array(raw["conductivity"])[:-1] if conductivity is None else conductivity
    return Material(name or f"{carrier}-silicon", thermal, _capacity("silicon", t), electrical[:-1], seebeck[:-1], t)


def polysilicon(carrier, temperature=None, resistivity=None, seebeck=None, conductivity=None, name=None):
    """Heavily doped polycrystalline silicon, 'n' or 'p', as a material over `temperature`.

    Without other values those measured on one pair of films (0.7 µm, implanted and
    annealed): 9.6 µΩ m, -118 µV/K and 31.9 W/(m K) for n, 15.9 µΩ m, 137 µV/K and
    33.6 W/(m K) for p, at room temperature. Films differ from process to process by more
    than a factor of two in each: give the `resistivity` (Ω m), `seebeck` (V/K) and
    `conductivity` (W/(m K)) of your own, as measured at 300 K.

    Against temperature the resistivity follows the coefficient measured on those films
    (-0.22 %/K for n, -0.17 %/K for p), the Seebeck coefficient goes as the temperature (as
    the diffusive thermopower of a degenerate conductor does, +0.33 %/K at 300 K), and the
    thermal conductivity stays; the heat capacity is that of the crystal. Measured films
    differ here too, from +0.1 to +0.9 %/K in the Seebeck coefficient: `resistivity`,
    `seebeck` and `conductivity` also take one value per entry of `temperature`, used as given."""
    t = _temperatures(temperature, 150.)
    rho, s, k, slope = dict(n=(9.6e-6, -118e-6, 31.9, -0.0022), p=(15.9e-6, 137e-6, 33.6, -0.0017))[_carrier(carrier)]
    rho = (rho if resistivity is None else resistivity)*(1+slope*(t-300.)) if np.ndim(resistivity) == 0 else np.asarray(resistivity, dtype=float)
    s = (s if seebeck is None else seebeck)*t/300. if np.ndim(seebeck) == 0 else np.asarray(seebeck, dtype=float)
    if np.any(rho <= 0) or np.any((s > 0) != (carrier == "p")):
        raise ValueError("polysilicon needs a positive resistivity and a Seebeck coefficient of the sign of its carriers")
    return Material(name or f"{carrier}-polysilicon", k if conductivity is None else conductivity, _capacity("silicon", t), 1/rho, s, t)


def aluminium(temperature=None, resistivity=3e-8, seebeck=-1.8e-6, conductivity=237., name="aluminium"):
    """Aluminium as a material over `temperature`: 0.03 µΩ m and 237 W/(m K), the values of
    the pure metal that thermopile designs use, and -1.8 µV/K. The metal lines of a chip
    conduct less (173 to 250 W/(m K) measured); give `resistivity` and `conductivity` of the
    process where they are known. The resistivity goes as the temperature, the heat capacity
    is the crystal's."""
    t = _temperatures(temperature)
    return Material(name, conductivity, _capacity("aluminium", t), 300./(resistivity*t), seebeck, t)


def oxide(conductivity=1.25, capacity=1.63e6, name="oxide"):
    """Silicon dioxide as grown or deposited on a chip: 1.25 W/(m K) measured on such films,
    1.63 MJ/(m³ K) of the glass."""
    return Material(name, conductivity, capacity)


def nitride(conductivity=2.3, capacity=2.2e6, name="nitride"):
    """A silicon nitride film: 2.3 W/(m K) and 2.2 MJ/(m³ K). Reported conductivities of
    nitride films run from 1.5 to 5.5 W/(m K) with the way they are deposited, and a membrane
    often loses most of its heat through this film: measure it, or set it from a device."""
    return Material(name, conductivity, capacity)


def nitrogen(temperature=300.):
    """The thermal conductivity of nitrogen gas at one atmosphere in W/(m K), 200 to 450 K. A
    membrane with gas on both faces, `below` and `above` metres from a wall, gives the walls
    `nitrogen(T)*(1/below + 1/above)` per area and kelvin: the `exchange` of a sheet."""
    t = np.asarray(temperature, dtype=float)
    if np.any(t < 200.) or np.any(t > 450.):
        raise ValueError("the nitrogen table holds from 200 to 450 K")
    return np.interp(t, (200., 250., 300., 350., 400., 450.), (0.018280, 0.022251, 0.025969, 0.029476, 0.032806, 0.035988))
