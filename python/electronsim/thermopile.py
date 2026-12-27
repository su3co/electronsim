"""A thermopile on a membrane: from the films and the layout to responsivity, noise and speed.

The detector is drawn in plan view on an `electronsim.thermoelectric.Sheet`: a
thin membrane over an opening in a frame that stays at the bath temperature,
an absorber in its middle, and thermocouples of two materials side by side
that run from the frame (the cold junctions) to the absorber (the hot ones)
and are joined in series by metal straps. `Thermopile` draws this layout;
`figures` reads the numbers off any sheet that has the terminals `plus` and
`minus`, so a layout drawn by hand works as well. Units are SI.
"""
from dataclasses import dataclass, field

import numpy as np

from . import thermoelectric as te

SIDES = ("south", "east", "north", "west")


@dataclass
class Thermopile:
    """A rectangular membrane with a central absorber and thermocouples from one, two or four sides.

    Lengths in metres. `membrane` and `absorber` are (size along x, size along y); the absorber is
    centred. `films` is the membrane's stack, [(material, thickness), ...]; `absorber_films` is laid
    on the absorber besides. A couple is a leg of material `a` and a leg of material `b` side by
    side, `gap` apart, each (material, thickness, width); the legs start on the frame and end
    `leg_length` inside the membrane edge, where a strap of `strap` (material, thickness) joins the
    pair. `couples` is the number per side, on `sides` 1 (south), 2 (south and north) or 4.
    """

    membrane: tuple
    absorber: tuple
    films: list
    a: tuple
    b: tuple
    strap: tuple
    couples: int
    leg_length: float = None
    sides: int = 4
    gap: float = 2e-6
    absorber_films: list = field(default_factory=list)
    strap_length: float = None
    rim: float = None
    emissivity: float = 0.
    absorber_emissivity: float = None
    exchange: float = 0.
    bath: float = 300.
    cell: float = None

    def __post_init__(self):
        if self.sides not in (1, 2, 4):
            raise ValueError("thermocouples come from 1, 2 or 4 sides")
        (lx, ly), (ax, ay) = self.membrane, self.absorber
        if not (0 < ax <= lx and 0 < ay <= ly):
            raise ValueError("the absorber must fit the membrane")
        wa, wb = self.a[2], self.b[2]
        if self.strap_length is None:
            self.strap_length = max(wa, wb)
        if self.rim is None:
            self.rim = max(wa, wb)
        if self.cell is None:
            self.cell = min(wa, wb, self.gap)
        if min(wa, wb, self.gap, self.strap_length, self.rim, self.cell) <= 0 or self.couples < 1:
            raise ValueError("widths, gaps and the number of couples must be positive")
        for side in SIDES[:1] if self.sides == 1 else SIDES[::2] if self.sides == 2 else SIDES:
            along, across = (lx, ly) if side in ("south", "north") else (ly, lx)
            if self.span > along:
                raise ValueError(f"{self.couples} couples of pitch {self.pitch:.3g} m do not fit a side of {along:.3g} m")
            if self.length(side) + self.strap_length > across:
                raise ValueError("the legs are longer than the membrane is wide")

    @property
    def pitch(self):
        return self.a[2]+self.b[2]+2*self.gap

    @property
    def span(self):
        return self.couples*self.pitch-self.gap

    @property
    def active(self):
        return SIDES[:1] if self.sides == 1 else SIDES[::2] if self.sides == 2 else SIDES

    @property
    def count(self):
        """The number of couples in series."""
        return self.couples*self.sides

    def length(self, side):
        """How far the legs of a side reach into the membrane: to the absorber's edge unless `leg_length` says."""
        if self.leg_length is not None:
            return self.leg_length
        (lx, ly), (ax, ay) = self.membrane, self.absorber
        return (ly-ay)/2 if side in ("south", "north") else (lx-ax)/2

    def _box(self, side, u0, u1, v0, v1):
        """A rectangle given along a side (u, counter-clockwise) and inward from its edge (v), as (x0, x1, y0, y1)."""
        lx, ly = self.membrane
        if side == "south":
            xs, ys = (u0, u1), (v0, v1)
        elif side == "east":
            xs, ys = (lx-v0, lx-v1), (u0, u1)
        elif side == "north":
            xs, ys = (lx-u0, lx-u1), (ly-v0, ly-v1)
        else:
            xs, ys = (v0, v1), (ly-u0, ly-u1)
        return (min(xs), max(xs), min(ys), max(ys))

    def _along(self, side):
        return self.membrane[0] if side in ("south", "north") else self.membrane[1]

    def shapes(self):
        """The rectangles of the layout: a list of (what, box) with what in a, b, strap, pad:minus, pad:plus."""
        wa, wb, g, s, r = self.a[2], self.b[2], self.gap, self.strap_length, self.rim
        # outside the membrane edge: the cold straps within `s`, then a clear strip, then the ring that links the sides
        cold, ring0, ring1 = -(r+s), -(r+s+g+r), -(r+s+g)
        out = []
        active = self.active
        for n, side in enumerate(active):
            along, reach = self._along(side), self.length(side)
            start = (along-self.span)/2
            for k in range(self.couples):
                ua = start+k*self.pitch
                ub = ua+wa+g
                out.append(("a", self._box(side, ua, ua+wa, cold, reach)))
                out.append(("b", self._box(side, ub, ub+wb, cold, reach)))
                out.append(("strap", self._box(side, ua, ub+wb, reach-s, reach)))
                if k+1 < self.couples:
                    out.append(("strap", self._box(side, ub, ub+wb+g+wa, cold, cold+s)))
            first, last = (start, start+wa), (start+self.span-wb, start+self.span)
            # the free ends reach down to the ring; the ring runs on to the next side that carries couples
            out.append(("pad:minus" if n == 0 else "strap", self._box(side, *first, ring0, cold)))
            out.append(("pad:plus" if n+1 == len(active) else "strap", self._box(side, *last, ring0, cold)))
            if n+1 < len(active):
                out.append(("strap", self._box(side, last[0], along-ring0, ring0, ring1)))
                nxt = active[n+1]
                between = SIDES[SIDES.index(side)+1:SIDES.index(nxt)]
                for idle in between:
                    out.append(("strap", self._box(idle, ring0, self._along(idle)-ring0, ring0, ring1)))
                nstart = (self._along(nxt)-self.span)/2
                out.append(("strap", self._box(nxt, ring0, nstart+wa, ring0, ring1)))
        return out

    def sheet(self):
        """The layout as films on a grid, with the frame held at the bath and the terminals `minus` and `plus`."""
        (lx, ly), (ax, ay) = self.membrane, self.absorber
        margin = self.rim+self.strap_length+self.gap+self.rim+self.gap
        shapes = self.shapes()
        xs = [-margin, lx+margin, 0., lx, (lx-ax)/2, (lx+ax)/2]+[v for _, b in shapes for v in b[:2]]
        ys = [-margin, ly+margin, 0., ly, (ly-ay)/2, (ly+ay)/2]+[v for _, b in shapes for v in b[2:]]
        sheet = te.Sheet(te.lines(xs, self.cell), te.lines(ys, self.cell), self.bath)
        inside = (0., lx, 0., ly)
        centre = ((lx-ax)/2, (lx+ax)/2, (ly-ay)/2, (ly+ay)/2)
        for material, thickness in self.films:
            sheet.film(material, thickness, inside)
        for material, thickness in self.absorber_films:
            sheet.film(material, thickness, centre)
        for what, box in shapes:
            material, thickness = (self.a if what == "a" else self.b if what == "b" else self.strap)[:2]
            sheet.film(material, thickness, box)
        # the frame: every grid point on or outside the membrane's edge
        for box in ((-margin, 0., -margin, ly+margin), (lx, lx+margin, -margin, ly+margin), (-margin, lx+margin, -margin, 0.), (-margin, lx+margin, ly, ly+margin)):
            sheet.hold(box)
        if self.emissivity:
            sheet.radiate(self.emissivity, inside)
        if self.absorber_emissivity is not None:
            sheet.radiate(self.absorber_emissivity, centre)
        if self.exchange:
            sheet.exchange(self.exchange, inside)
        pads = {what[4:]: box for what, box in shapes if what.startswith("pad:")}
        sheet.terminal("minus", pads["minus"], voltage=0.)
        sheet.terminal("plus", pads["plus"])
        sheet.probe("centre", lx/2, ly/2)
        self.centre = centre
        return sheet

    def figures(self, power=1e-9, absorptance=1., where="absorber", frequencies=None, amplifier=0.):
        """Draw the sheet, absorb `power` watts in the absorber (or over the whole `membrane`) and read the figures off it."""
        sheet = self.sheet()
        sheet.absorb(self.centre if where == "absorber" else (0., self.membrane[0], 0., self.membrane[1]), power=power)
        return figures(sheet, power, self.absorber[0]*self.absorber[1], absorptance, frequencies, amplifier)


@dataclass
class Figures:
    """Responsivity in V per watt incident; resistance in ohm; noise in V/√Hz at the terminals;
    the noise-equivalent power in W/√Hz and the specific detectivity in m √Hz/W for the sensitive
    `area`; the time constant in s, 1/(2 pi f) at the frequency where the response has fallen by
    √2; the thermal conductance in W/K seen by the absorbed heat; the limit that the temperature
    fluctuations of that conductance set to the noise-equivalent power."""

    responsivity: float
    resistance: float
    noise: float
    nep: float
    detectivity: float
    time_constant: float
    conductance: float
    fluctuation_nep: float
    voltage: float
    rise: float
    area: float
    absorptance: float
    temperature: float
    frequencies: np.ndarray
    response: np.ndarray
    solution: object

    def record(self, wavelength=None, absorptance=None):
        """Plain numbers and arrays for an optical model."""
        out = dict(responsivity=self.responsivity, resistance=self.resistance, time_constant=self.time_constant, noise=self.noise, nep=self.nep,
                   detectivity=self.detectivity, area=self.area, absorptance=self.absorptance, temperature=self.temperature,
                   frequency=self.frequencies.tolist(), response=np.abs(self.response).tolist())
        if wavelength is not None:
            out.update(wavelength=np.asarray(wavelength, dtype=float).tolist(), spectral_absorptance=np.asarray(absorptance, dtype=float).tolist())
        return out


def _corner(frequency, response):
    """The frequency where the response has fallen by √2 from its first entry (at 0 Hz), nan if none does.
    Between two frequencies 1/|r|² - 1 goes as the square of the frequency for one time constant."""
    fall = (abs(response[0])/abs(response[1:]))**2-1
    past = np.flatnonzero(fall >= 1)
    if past.size == 0 or past[0] == 0 or fall[past[0]-1] <= 0:
        return np.nan
    k = past[0]
    return float(np.exp(np.interp(0., np.log(fall[k-1:k+1]), np.log(frequency[k-1:k+1]))))


def figures(sheet, power, area, absorptance=1., frequencies=None, amplifier=0.):
    """The figures of a detector drawn on `sheet`, which absorbs `power` watts and has the
    terminals `minus` (held at zero volts) and `plus` (open). `absorptance` is the absorbed share of
    the incident power; `amplifier` an input noise in V/√Hz added to the detector's own. Without
    `frequencies` (Hz) the sweep finds the time constant by itself; with an empty list only the
    steady figures are computed and the time constant is nan."""
    span = np.logspace(-1, 5, 7) if frequencies is None else np.asarray(frequencies, dtype=float)
    out = sheet.solve(frequencies=np.concatenate([[0.], span]))
    plus = out.terminals["plus"]
    voltage = plus["voltage"]
    response = out.response["plus"]
    corner = _corner(span, response)
    if frequencies is None and np.isfinite(corner):
        # again close to it, where the response is one time constant to a good approximation
        near = corner*np.array([.8, 1., 1.25])
        again = sheet.solve(frequencies=np.concatenate([[0.], near])).response["plus"]
        order = np.argsort(np.concatenate([span, near]))
        span, response = np.concatenate([span, near])[order], np.concatenate([response[:1], np.concatenate([response[1:], again[1:]])[order]])
        corner = _corner(span, response)
    responsivity = absorptance*abs(voltage)/power
    noise = np.hypot(np.sqrt(plus["noise"]), amplifier)
    rise = np.nanmax(out.rise)
    covered = sheet._flux > 0
    mean = float(np.sum((sheet._flux*sheet._area())[covered]*.25*sum(out.rise[dj:dj+sheet.shape[0], di:di+sheet.shape[1]][covered] for dj in (0, 1) for di in (0, 1)))/power)
    conductance = power/mean
    return Figures(responsivity=responsivity, resistance=plus["resistance"], noise=noise, nep=noise/responsivity, detectivity=np.sqrt(area)*responsivity/noise,
                   time_constant=1/(2*np.pi*corner), conductance=conductance, fluctuation_nep=np.sqrt(4*te.BOLTZMANN*sheet.bath**2*conductance)/absorptance,
                   voltage=voltage, rise=rise, area=area, absorptance=absorptance, temperature=sheet.bath, frequencies=span, response=response[1:]*absorptance/power, solution=out)


def crossing(angle, power, rate, responsivity, time_constant, noise, bandwidth, threshold=.5, oversample=64):
    """A detector swept across a step of radiance (a horizon).

    `angle` (rad, increasing) and `power` (W on the element at each angle) describe the scene as
    the line of sight moves at `rate` rad/s. The detector answers with `responsivity` (V/W) through
    one time constant; its noise density `noise` (V/√Hz) is taken over `bandwidth` (Hz, the noise
    bandwidth of what follows). The crossing is where the voltage passes `threshold` of the way
    from its first to its last level.

    Returns a dict: time, voltage, the angle found, the angle a detector without delay would find,
    their difference (`lag`), the slope there in V/rad, the rms noise in V and the noise-equivalent
    angle in rad.
    """
    angle, power = np.asarray(angle, dtype=float), np.asarray(power, dtype=float)
    if angle.ndim != 1 or angle.shape != power.shape or np.any(np.diff(angle) <= 0) or not rate > 0:
        raise ValueError("the scene needs increasing angles, a power for each and a positive rate")
    span = (angle[-1]-angle[0])/rate
    step = min(time_constant, span/angle.size)/oversample
    time = np.arange(0., span+step/2, step)
    seen = np.interp(angle[0]+rate*time, angle, power)*responsivity
    # one time constant, exact for an input that is linear over a step
    decay = np.exp(-step/time_constant)
    voltage = np.empty_like(seen)
    voltage[0] = seen[0]
    ramp = time_constant/step*(1-decay)
    for k in range(1, seen.size):
        voltage[k] = decay*voltage[k-1]+(1-ramp)*seen[k]+(ramp-decay)*seen[k-1]
    level = seen[0]+threshold*(seen[-1]-seen[0])
    rising = seen[-1] > seen[0]

    def first(v):
        k = np.flatnonzero((v >= level) if rising else (v <= level))
        if k.size == 0 or k[0] == 0:
            raise ValueError("the voltage does not pass the threshold within the scene")
        k = k[0]
        t = time[k-1]+(level-v[k-1])/(v[k]-v[k-1])*step
        return angle[0]+rate*t, (v[k]-v[k-1])/(rate*step)

    found, slope = first(voltage)
    true, _ = first(seen)
    rms = noise*np.sqrt(bandwidth)
    return dict(time=time, voltage=voltage, static=seen, angle=found, true=true, lag=found-true, slope=slope, noise=rms, noise_angle=rms/abs(slope))
