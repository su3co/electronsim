"""Two-dimensional pinned-photodiode cross-section, with lengths in cm.

The 2.5 µm square storage implant follows Pelamatti et al., IEEE Transactions
on Electron Devices 62 (2015), Fig. 1b. The 80 nm spacer, the mask depths
and the implant concentrations are assumptions. The default includes a local
threshold adjustment at the entrance to the transfer gate. All charges include the
out-of-plane width. Voltages use the substrate contact as reference.
"""
from dataclasses import dataclass
import heapq

import numpy as np

from . import device

UM = 1e-4
Q = 1.602176634e-19
PITCH = 4.5 * UM
WIDTH = 2.5 * UM
PHYSICS = dict(statistics="boltzmann", incomplete_ionization=False, mobility_model="constant",
               electron_mobility=1000, hole_mobility=350, velocity_saturation=True,
               recombination=True, electron_lifetime=1e-4, hole_lifetime=1e-4)


@dataclass(frozen=True)
class PixelLayout:
    """Mask lengths in µm and ionized dopant concentrations in cm⁻³."""

    pitch: float = 4.5
    storage: float = 2.5
    epi: float = 4.
    storage_thickness: float = .24
    storage_donors: float = 4e16
    pin_acceptors: float = 3e18
    gate_length: float = .42

    def __post_init__(self):
        if (not all(np.isfinite([self.pitch, self.storage, self.epi, self.storage_thickness, self.storage_donors, self.pin_acceptors, self.gate_length]))
                or self.storage <= .1 or self.epi <= .70 or self.gate_length <= .22
                or self.pitch-self.storage <= .96+self.gate_length
                or not 0 < self.storage_thickness < self.epi-.06 or min(self.storage_donors, self.pin_acceptors) <= 0):
            raise ValueError("pixel geometry must leave room for the gate, drain, isolation and epi")

    def lateral(self, x):
        # Change only the storage interior and inactive shoulder beyond the FD.
        # Preserve the overlap with the spacer and the lateral implant straggle.
        if self.pitch == 4.5 and self.storage == 2.5 and self.gate_length == .42:
            return x
        d = self.storage-2.5
        g = self.gate_length-.42
        if g == 0.:
            return float(np.interp(x, [0., .30, 2.70, 3.74, 4.36, 4.5],
                                   [0., .30, 2.70+d, 3.74+d, self.pitch-.14, self.pitch]))
        return float(np.interp(x, [0., .30, 2.70, 2.92, 3.12, 3.74, 4.36, 4.5],
                               [0., .30, 2.70+d, 2.92+d, 3.12+d+g, 3.74+d+g, self.pitch-.14, self.pitch]))

    def depth(self, y):
        return y if y < 4. else self.epi+(y-4.)

    @property
    def opening(self):
        return [.30*UM, self.lateral(2.80)*UM]


REFERENCE = PixelLayout()
CMV4000 = PixelLayout(pitch=5.5, storage=5.5*np.sqrt(.42), epi=5.)
PELAMATTI_2015 = PixelLayout(pitch=7., gate_length=.7, storage_thickness=.28, storage_donors=3.4e16, pin_acceptors=1e18)


def _axis(breaks, spacings, refine):
    lines = []
    for a, b, h in zip(breaks, breaks[1:], spacings):
        base = int(np.ceil(round((b - a) / h, 10)))
        count = max(1, int(np.ceil(refine * base)))
        lines.extend(np.linspace(a * UM, b * UM, count + 1)[:-1])
    return lines + [breaks[-1] * UM]


def section(refine=1, *, pinned=True, pair=False, threshold_implant=True, layout=REFERENCE):
    """Return input masks for one pixel or two adjacent pixels sharing the epi."""
    if not isinstance(refine, (int, float)) or not np.isfinite(refine) or refine <= 0:
        raise ValueError("mesh refinement must be a positive finite factor")
    x = _axis([layout.lateral(v) for v in (0, .14, .30, 2.70, 2.80, 3.12, 3.20, 3.74, 4.36, 4.5)],
              [.1, .08, .12, .05, .05, .04, .09, .15, .1], refine)
    y = _axis([layout.depth(v) for v in (-.007, 0, .06, .15, .30, .32, .50, .70, 4, 4.25)],
              [.007, .02, .03, .04, .02, .06, .08, .20, .125], refine)
    if layout.storage_thickness != .24:
        y = sorted(set([*y, (.06+layout.storage_thickness)*UM]))
    regions, contacts, interfaces = [], [], []
    if pair:
        x = x + [value + layout.pitch*UM for value in x[1:]]
    for k in range(2 if pair else 1):
        offset = k * layout.pitch*UM

        def region(a, b, top, bottom, material="si", **dopants):
            regions.append(dict(x=[offset + layout.lateral(a)*UM, offset + layout.lateral(b)*UM], y=[layout.depth(top)*UM, layout.depth(bottom)*UM],
                                material=material, **dopants))

        def edge(a, b, depth):
            return {"from": [offset + layout.lateral(a)*UM, depth*UM], "to": [offset + layout.lateral(b)*UM, depth*UM]}

        region(0, 4.5, 0, 4, acceptors=3e15)
        region(0, 4.5, 4, 4.25, acceptors=1e18)
        region(2.80, 4.36, 0, .70, acceptors=8e16)
        region(2.80, 3.20, .15, .50, acceptors=2e17)
        region(.30, 2.80, .06, .06+layout.storage_thickness, donors=layout.storage_donors)
        if pinned:
            region(.30, 2.70, 0, .06, acceptors=layout.pin_acceptors)
        region(3.12, 3.74, 0, .15, donors=3e18)
        region(0, .14, 0, .32, "oxide")
        region(4.36, 4.5, 0, .32, "oxide")
        region(.14, 3.20, -.007, 0, "oxide")
        if threshold_implant:
            # Local n-type adjustment between storage well and transfer
            # channel. Its assumed Gaussian dose is independent of the pin.
            adjustment = dict(peak=1e17, center_y=.12*UM, depth=.09*UM,
                              window=[offset+layout.lateral(2.78)*UM, offset+layout.lateral(2.92)*UM], straggle=.11*UM)
            region(.30, 3.12, 0, .30, add=True, donors=adjustment)
        suffix = "2" if k else ""
        contacts.extend([dict(name="tg"+suffix, barrier=.15, **edge(2.70, 3.12, -.007)),
                         dict(name="fd"+suffix, **edge(3.20, 3.74, 0))])
        interfaces.append(dict(velocity=5., **edge(.30, 2.70, 0)))
    contacts.append({"name": "body", "from": [0, y[-1]], "to": [x[-1], y[-1]]})
    return dict(x=x, y=y, width=layout.storage*UM, regions=regions, contacts=contacts, interfaces=interfaces)


def simulate(temperature, bias, *, refine=1, pinned=True, pair=False, threshold_implant=True, layout=REFERENCE, generation=None, **controls):
    """Solve each bias with the same masks and SRH lifetimes."""
    physics = dict(PHYSICS)
    if generation is not None:
        physics["generation"] = generation
    if controls.setdefault("device", "cpu") == "cpu":
        # Keep the same factorization across grid refinements. The depleted
        # pixel's minority-carrier equations can stall iterative solves.
        controls.setdefault("linear_solver", "lu")
    return device.regions(temperature, bias, physics=physics, controls=controls,
                          **section(refine, pinned=pinned, pair=pair, threshold_implant=threshold_implant, layout=layout))


def transfer(high, duration, *, refine=1, temperature=300., low=-.5, reset=2.5,
             device_name="cpu", tolerance=.005, generation=None, edge=1e-10, settling=None, threshold_implant=True, layout=REFERENCE):
    """Release the diffusion, pulse the gate and allow charge under the gate to settle.

    The initial DC solution includes the specified generation profile. The
    exposure ends on release. Both gate edges are linear and the final
    low hold defaults to the high hold duration. Times are in seconds.
    """
    probes = {name: dict(x=[layout.lateral(left)*UM, layout.lateral(right)*UM], y=[0, layout.depth(4.25)*UM]) for name, left, right in
              [("well", 0, 2.80), ("channel", 2.80, 3.12), ("diffusion", 3.12, 4.5)]}
    # The gate implant straddles both reservoirs. The low-gate potential
    # saddle fixes their dividing plane independently of the pulse result.
    empty = empty_well(temperature, low=low, reset=reset, refine=refine, threshold_implant=threshold_implant, layout=layout)
    divide = escape_saddle(empty, layout=layout)[0]
    probes["storage"] = dict(x=[0., divide], y=[0., layout.depth(4.25)*UM])
    probes["sense"] = dict(x=[divide, layout.pitch*UM], y=[0., layout.depth(4.25)*UM])
    if any(not np.isfinite(t) or t <= 0 for t in (edge, duration, duration if settling is None else settling)):
        raise ValueError("transfer-gate edge, high and settling times must be finite and positive")
    pulse = []
    for level, hold in [(high, duration), (low, duration if settling is None else settling)]:
        pulse.append(dict(duration=edge, ramp=True, bias=dict(tg=level), floating=["fd"]))
        pulse.append(dict(duration=hold, bias=dict(tg=level), floating=["fd"]))
    light = dict(light=dict(dc=1., levels=[0.]*len(pulse))) if generation is not None else {}
    return simulate(temperature, [dict(fd=reset, tg=low)], refine=refine, generation=generation, threshold_implant=threshold_implant, layout=layout, **light,
                    carrier_probes=probes, waveform=pulse, transient=dict(duration=duration, tolerance=tolerance),
                    device=device_name, profile=True)


def _escape_path(result, point, layout):
    x, y = result.axes
    fields = result.fields(point)
    potential = fields["potential"]
    silicon = fields["silicon_volume"] > 0
    ix = np.argmin(abs(x - layout.lateral(1.55)*UM))
    iy = np.argmax(np.where((y >= .06*UM) & (y <= (.06+layout.storage_thickness)*UM), potential[:, ix], -np.inf))
    start = (iy, ix)
    fd = (np.argmin(abs(y)), np.argmin(abs(x - layout.lateral(3.45)*UM)))
    # A path can only carry charge over its lowest potential. Visit the path
    # with the highest such minimum first; the first arrival at the FD wins.
    # Carry the node setting each path's lowest potential. The coordinate
    # is used to partition the gate channel between its two reservoirs.
    queue, visited = [(-potential[start], start, start)], set()
    while queue:
        cost, node, saddle = heapq.heappop(queue)
        if node == fd:
            return potential[start], potential[start] + cost, (x[saddle[1]], y[saddle[0]])
        if node in visited:
            continue
        visited.add(node)
        j, i = node
        for ny, nx in [(j+1, i), (j-1, i), (j, i+1), (j, i-1)]:
            if 0 <= ny < len(y) and 0 <= nx < len(x) and silicon[ny, nx] and (ny, nx) not in visited:
                below = -potential[ny, nx] > cost
                heapq.heappush(queue, (max(cost, -potential[ny, nx]), (ny, nx), (ny, nx) if below else saddle))
    raise ValueError("no silicon path connects the storage well to the diffusion")


def escape_barrier(result, point=0, *, layout=REFERENCE):
    """Return the midwell potential and the least escape barrier to the FD, in V."""
    return _escape_path(result, point, layout)[:2]


def escape_saddle(result, point=0, *, layout=REFERENCE):
    """Return (x, y) in cm at the bottleneck of the least-barrier silicon path."""
    return _escape_path(result, point, layout)[2]


def spectrum(wavelength_nm, transmission, *, temperature=300., refine=1, pair=False,
             aperture=None, photon_flux=1e14, threshold_implant=True, layout=REFERENCE):
    """External QE through the specified opening with the transfer gates conducting.

    The denominator counts photons incident on the clear opening before
    surface transmission. A second column gives the adjacent diffusion's QE
    when two pixels share the epi. Each column has its own dark subtraction.
    """
    if aperture is None:
        aperture = layout.opening
    if photon_flux <= 0:
        raise ValueError("incident photon flux must be positive")
    bias = dict(tg=3.3, fd=2.5)
    names = ["fd"]
    if pair:
        bias.update(tg2=3.3, fd2=2.5)
        names.append("fd2")
    def currents(light=None):
        result = simulate(temperature, [bias], refine=refine, pair=pair, generation=light, threshold_implant=threshold_implant, layout=layout)
        return np.array([result.current(name)[0] for name in names])

    dark = currents()
    incident = Q * photon_flux * (aperture[1] - aperture[0]) * (layout.storage*UM)
    response = []
    for wavelength in wavelength_nm:
        illumination = dict(face="y-", aperture=[list(aperture)], transmission=transmission,
                            spectrum=[dict(wavelength_nm=float(wavelength), photon_flux=photon_flux)])
        response.append((currents(dict(illumination=illumination)) - dark)/incident)
    return np.array(response)


def empty_well(temperature=300., *, low=-.5, reset=2.5, refine=1, pinned=True, threshold_implant=True, layout=REFERENCE):
    """Full-depletion limit with electrons referenced to the reset drain and holes to the substrate."""
    return device.regions(temperature, [dict(tg=low, fd=reset)], **section(refine, pinned=pinned, threshold_implant=threshold_implant, layout=layout), physics=PHYSICS,
                          reference=["fd", "body"], controls=dict(carriers="none", fields=True))


def well_capacity(temperature=300., *, low=-.5, photon_flux=None, wavelength_nm=650., refine=1, threshold_implant=True, layout=REFERENCE):
    """Stored electrons at thermal equilibrium or stationary illuminated overflow.

    In the dark the body and diffusion are equipotential. For nonzero incident
    flux the diffusion is held at 2.5 V. A conducting gate establishes the
    initial depleted solution before the stationary solve at the off voltage.
    """
    opening = layout.opening
    probes = dict(well=dict(x=[0., layout.opening[1]], y=[0., layout.depth(4.25)*UM]))
    if photon_flux is None:
        result = simulate(temperature, [dict(tg=low, fd=0.)], refine=refine, carrier_probes=probes, threshold_implant=threshold_implant, layout=layout)
    else:
        if photon_flux <= 0:
            raise ValueError("photon_flux must be positive for illuminated overflow")
        light = dict(illumination=dict(face="y-", aperture=[opening],
                                       spectrum=[dict(wavelength_nm=wavelength_nm, photon_flux=photon_flux)]))
        result = simulate(temperature, [dict(tg=3.3, fd=2.5), dict(tg=low)], generation=light,
                          refine=refine, carrier_probes=probes, threshold_implant=threshold_implant, layout=layout)
    return float(result.carrier_counts("well")[-1, 0])


def dark_current(temperature, *, pinned=True, refine=1, collecting=False, threshold_implant=True, layout=REFERENCE):
    """Initial dark generation in the empty well's silicon column, in electrons/s.

    With collecting=True, return the independently solved dark terminal
    current of the reset diffusion with the transfer gate conducting.
    """
    if not collecting:
        result = empty_well(temperature, refine=refine, pinned=pinned, threshold_implant=threshold_implant, layout=layout)
        fields = result.fields()
        # The column under the well collects locally generated pairs. Clip
        # the last dual box rather than assigning its full width to the well.
        x, _ = result.axes
        right = np.r_[(x[1:] + x[:-1])/2, x[-1]]
        left = np.r_[x[0], (x[1:] + x[:-1])/2]
        fraction = np.clip((layout.opening[1] - left)/(right - left), 0., 1.)
        volume = fields["silicon_volume"] * fraction
        volume[-1, :] = 0.  # Ohmic substrate reservoir.
        return float(-np.nansum(fields["recombination"]*volume))

    result = simulate(temperature, [dict(tg=3.3, fd=2.5)], pinned=pinned, refine=refine, threshold_implant=threshold_implant, layout=layout)
    return float(result.current("fd")[0] / Q)


def dark_accumulation(temperature, *, pinned=True, refine=1, low=-.5, reset=2.5,
                      exposure=1e-5, threshold_implant=True, layout=REFERENCE):
    """Measure electrons accumulated per second during a dark exposure.

    Start with the reset diffusion and transfer gate conducting. Close
    the gate in 100 ps, allow 100 ns for the transient to clear, then
    difference the stored carrier counts across the requested exposure.
    """
    if not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("dark exposure must be finite and positive")
    geometry = dict(pinned=pinned, refine=refine, threshold_implant=threshold_implant, layout=layout)
    saddle = escape_saddle(empty_well(temperature, low=low, reset=reset, **geometry), layout=layout)[0]
    probe = dict(storage=dict(x=[0., saddle], y=[0., layout.depth(4.25)*UM]))
    waveform = [dict(duration=1e-10, bias=dict(tg=low), ramp=True),
                dict(duration=1e-7), dict(duration=exposure)]
    run = simulate(temperature, [dict(tg=3.3, fd=reset)], **geometry, carrier_probes=probe,
                   waveform=waveform, transient=dict(duration=exposure, tolerance=.003))
    trace = run.transient()
    begin = np.argmin(abs(trace["time"]-(1e-10+1e-7)))
    n = trace["carrier_counts"]["storage"][:, 0]
    return float((n[-1]-n[begin])/(trace["time"][-1]-trace["time"][begin]))


def diffusion_capacitance(voltages, *, frequency=1e5, temperature=300., low=-.5, refine=1, threshold_implant=True, layout=REFERENCE):
    """Return the biased diffusion's Im(Yfd,fd)/ω in farads with the gate low."""
    bias = [dict(tg=low, fd=float(v)) for v in voltages]
    if not bias or not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("diffusion capacitance requires at least one bias and a positive finite frequency")
    result = simulate(temperature, bias, refine=refine, threshold_implant=threshold_implant, layout=layout,
                      frequencies=[frequency])
    return result.gate_capacitance("fd", "fd")[:, 0]


def transfer_charge(result):
    """Account for a transferred electron packet at each accepted time.

    The three probes tile the silicon. The FD column includes the electron
    charge delivered to its ohmic metal. A positive conventional current
    into an n+ reservoir's silicon corresponds to electrons leaving for
    the metal. The n+ electron contact is assumed hole-blocking. The
    difference between loss from the buried well and loss across the FD
    boundary is the change in channel storage. After the light turns off,
    the remaining imbalance includes recombination and substrate exchange.
    """
    trace = result.transient()
    counts = trace["carrier_counts"]
    fd = result.contacts.index("fd")

    def change(name):
        electrons = counts[name][:, 0]
        return electrons - electrons[0]

    departed = -change("well")
    channel = change("channel")
    arrived = change("diffusion") + trace["injected"][:, fd]/Q
    upstream_loss = departed - channel
    ledger = dict(time=trace["time"], voltage=trace["bias"][:, fd], remaining=counts["well"][:, 0],
                  departed=departed, channel=channel, upstream_loss=upstream_loss,
                  arrived=arrived, imbalance=upstream_loss-arrived)
    if "storage" in counts and "sense" in counts:
        # These are independent volume integrals with a common boundary.
        # Include conduction into the FD metal in the readout reservoir.
        ledger["storage_loss"] = -change("storage")
        ledger["sense_gain"] = change("sense") + trace["injected"][:, fd]/Q
        ledger["storage_remaining"] = counts["storage"][:, 0]
        ledger["sense_imbalance"] = ledger["storage_loss"] - ledger["sense_gain"]
    return ledger


def device_card(refine=2, *, temperature=300., transmission=None, flux=1e12):
    """Extract the nominal column input for a flat-field exposure.

    Full well is the charge actually delivered after stationary 650 nm
    illumination at the given flux, a 3.3 V, 100 ns transfer and 100 ns
    settling. QE includes the clear aperture divided by the pixel area.
    The neighbouring column's share contributes under uniform illumination.
    """
    wave = np.arange(400., 1001., 100.)
    temps = sorted(set([250., 270., 290., 300., 310., 330., temperature-10, temperature, temperature+10]))
    return _extract_card(REFERENCE, refine, temperature, transmission, flux, wave,
                         (REFERENCE.storage/REFERENCE.pitch)**2, temps, 14)


def cmv4000_card(refine=2):
    """Extract a green photosite surrogate at the commercial sensor's 25 °C rating.

    The published pitch and optical fill set the silicon masks. The 5 µm
    epitaxial thickness is read into the part code E5 and is an assumption.
    The assumed microlens focuses 90% of incident photons onto the opening.
    The assumed green filter peaks at 80% at 540 nm, with 100 nm FWHM.
    """
    wave = np.array([400., 450., 500., 540., 550., 600., 650., 700., 800., 900., 1000.])
    throughput = .9*.8*np.exp(-4*np.log(2)*((wave-540.)/100.)**2)
    return _extract_card(CMV4000, refine, 298.15, None, 1e12, wave, throughput,
                         [288.15, 298.15, 308.15], 10)


def _extract_card(layout, refine, temperature, transmission, flux, wave, throughput, temps, bits):
    from ._pixel_readout import PixelCard

    bias = [.4, .8, 1.2, 1.6, 2., 2.3, 2.5, 2.8, 3.]
    if transmission is None:
        transmission = [[400., .74], [550., .90], [800., .88], [1000., .82]]
    geometry = dict(layout=layout, refine=refine)
    capacitance = diffusion_capacitance(bias, temperature=temperature, **geometry)
    response = spectrum(wave, transmission, temperature=temperature, pair=True, **geometry)
    illumination = dict(face="y-", aperture=[layout.opening],
                        spectrum=[dict(wavelength_nm=650., photon_flux=flux)])
    run = transfer(3.3, 1e-7, temperature=temperature, **geometry, generation=dict(illumination=illumination))
    full = transfer_charge(run)["sense_gain"][-1]
    dark = [dark_accumulation(t, **geometry) for t in temps]
    return PixelCard(bias, capacitance.tolist(), (wave*1e-9).tolist(),
                     (response.sum(axis=1)*throughput).tolist(), layout.pitch*1e-6,
                     float(full), temps, dark, temperature, bits)


def reference_card(name="reference"):
    """Load a saved device extraction for the reference or CMV4000 green photosite."""
    import json
    from importlib.resources import files
    from ._pixel_readout import PixelCard

    names = {"reference": "pinned_pixel.json", "cmv4000-green": "cmv4000_green.json"}
    if name not in names:
        raise ValueError("select reference or cmv4000-green")
    return PixelCard(**json.loads(files(__package__).joinpath(names[name]).read_text()))


def camera_record(card=None, *, pdk=None, steps=2048, bits=None, adc_span=None, analog_gain=None,
                  pedestal=None, full_well_margin=None):
    """Return a flat-field detector record in metres, kelvin, electrons and DN.

    The saved device extraction is used by default. Pass a fresh device_card()
    to repeat with a different mesh or temperature. If the IHP_PDK environment
    variable is set, the column uses its 3.3 V transistors. Pass pdk=False to
    select the Level-1 circuit explicitly.

    The converter settings default to the card's: its resolution, a 1 V span,
    unity ideal gain after the column and a half-scale pedestal. Give the
    resolution, the span in volts, the gain or the pedestal code to change
    them. Give full_well_margin in place of the span to set it from the
    simulated full-well signal: a full packet then reads 1/(1+margin) of the
    codes above the pedestal.
    """
    import os
    from dataclasses import replace
    from ._pixel_readout import full_well_span, noise_budget

    if card is None:
        card = reference_card()
    pdk = os.getenv("IHP_PDK") if pdk is None else pdk
    settings = dict(bits=bits, adc_span=adc_span, analog_gain=analog_gain, pedestal=pedestal)
    card = replace(card, **{k: v for k, v in settings.items() if v is not None})
    if full_well_margin is not None:
        if adc_span is not None:
            raise ValueError("give the ADC span or a margin above full well, not both")
        card = replace(card, adc_span=full_well_span(card, full_well_margin, pdk=pdk, steps=steps))
    budget = noise_budget(card, pdk=pdk, steps=steps)
    gain = budget["gain"]
    return dict(qe=[list(card.wavelength), list(card.qe)], pitch=float(card.pitch),
                full_well=float(card.full_well), reference_temperature=float(card.reference_temperature),
                dark=card.dark, doubling_temperature=card.doubling_temperature,
                read_noise=float(np.sqrt(sum(budget["variance"]["cds"].values()))/gain),
                gain=float(card.step/gain), bits=card.bits, pedestal=card.zero)
