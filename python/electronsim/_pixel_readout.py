"""Charge-domain pixel card and a clocked source-follower column."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .circuit import Circuit


Q = 1.602176634e-19
PERIOD = 512e-9
BITS = 14
ADC_SPAN = 1.0
SAMPLE_PHASE = 15/16
SAMPLE_STAGE = """Ebuf buf 0 col 0 1
VsampleR cr 0 pulse(0 1 112n 2n 2n 70n 512n)
VsampleS cs 0 pulse(0 1 352n 2n 2n 70n 512n)
Sr buf hr cr 0 sample
Ss buf hs cs 0 sample
.model sample sw(ron=2k roff=1e15 vt=.5 vh=0)
Chr hr 0 4p
Chs hs 0 4p"""


def _integral(y, x):
    """The trapezoidal rule; numpy has it under this name only from 2.0 on."""
    return float((np.diff(x)*(y[1:]+y[:-1])/2).sum())


@dataclass
class PixelCard:
    """Pixel-level quantities in SI, except populations in electrons."""

    bias: list
    capacitance: list
    wavelength: list
    qe: list
    pitch: float
    full_well: float
    dark_temperature: list
    dark_rate: list
    reference_temperature: float = 300.
    bits: int = BITS
    adc_span: float = ADC_SPAN
    analog_gain: float = 1.
    pedestal: float = None

    def __post_init__(self):
        if not isinstance(self.bits, int) or not 1 <= self.bits <= 32:
            raise ValueError("ADC resolution must be an integer from 1 to 32 bits")
        if not (np.isfinite(self.adc_span) and self.adc_span > 0
                and np.isfinite(self.analog_gain) and self.analog_gain > 0):
            raise ValueError("the ADC span in volts and the gain ahead of it must be positive")
        if self.pedestal is not None and not 0 <= self.pedestal < 1 << self.bits:
            raise ValueError("the pedestal must be a code inside the ADC range")

    @property
    def step(self):
        """One ADC code in volts at the sampled column, ahead of the ideal post-column gain."""
        return self.adc_span/self.analog_gain/(1 << self.bits)

    @property
    def zero(self):
        """Code of zero signal. Half scale unless a pedestal is set."""
        return (1 << self.bits)/2 if self.pedestal is None else float(self.pedestal)

    @property
    def dark(self):
        return float(np.interp(self.reference_temperature, self.dark_temperature, self.dark_rate))

    @property
    def doubling_temperature(self):
        t = self.reference_temperature
        rates = np.interp([t-10, t+10], self.dark_temperature, self.dark_rate)
        return float(20*np.log(2)/np.log(rates[1]/rates[0]))

    def packet(self, photons, exposure):
        """Integrated flat-field photons per pixel in each wavelength bin."""
        photons = np.asarray(photons, dtype=float)
        if (photons.shape != (len(self.qe),) or np.any(photons < 0) or not np.all(np.isfinite(photons))
                or not np.isfinite(exposure) or exposure < 0):
            raise ValueError("give nonnegative photon counts at each wavelength and an exposure in seconds")
        return float(min(self.full_well, photons @ self.qe + exposure*self.dark))

    def charge_source(self, node="fd"):
        """Integral of linearly interpolated C(V), extended flat past the end knots."""
        v, c = np.asarray(self.bias), np.asarray(self.capacitance)
        if len(v) < 2 or c.shape != v.shape or not np.all(np.diff(v) > 0) or not np.all(c > 0):
            raise ValueError("capacitance requires ordered voltage knots and positive capacitances")
        slopes = np.diff(c)/np.diff(v)
        terms = [f"({c[0]:.17g}*v({node}))"]
        for x, slope_change in zip(v, np.diff(np.r_[0., slopes, 0.])):
            hinge = f"max(v({node})-({x:.17g}),0)"
            terms.append(f"({.5*slope_change:.17g}*{hinge}*{hinge})")
        return f"Bstorage {node} 0 Q = " + " + ".join(terms)


def readout(card, electrons=0., *, pdk=None, steps=512):
    """Driven reset, transfer, and two column samples per period.

    The input current pulse has integral q times the delivered carrier count.
    The three readout MOSFETs load the nonlinear diffusion charge directly.
    The row is selected throughout its readout period. Sampling buffers isolate
    the column line from the two hold capacitors.
    """
    if not np.isfinite(electrons) or electrons < 0 or electrons > card.full_well*(1+1e-12):
        raise ValueError("packet must be between zero and the card full well")
    if pdk:
        root = Path(pdk).resolve()/"libs.tech/ngspice"
        models = f'.lib "{root}/models/cornerMOShv.lib" mos_tt'
        prefix, nch, pch = "X", "sg13_hv_nmos", "sg13_hv_pmos"
        osdi = [root/"osdi/psp103.osdi"]
    else:
        models = """.model nch nmos(level=1 capmod=1 nlev=3 vto=.65 kp=100u gamma=.45 phi=.75 lambda=.035 tox=7n cgso=1e-10 cgdo=1e-10 kf=2e-26 af=1)
.model pch pmos(level=1 capmod=1 nlev=3 vto=-.7 kp=45u gamma=.45 phi=.75 lambda=.04 tox=7n cgso=1e-10 cgdo=1e-10)"""
        prefix, nch, pch, osdi = "M", "nch", "pch", []
    # A 100 ns-area pulse represents the integrated transfer with the gate back low.
    amplitude = electrons*Q/100e-9
    net = f"""{models}
.temp {card.reference_temperature-273.15:.12g}
Vsup vdd 0 3.3
Vref ref 0 2.5
Vrow row 0 3.3
Vreset rst 0 pulse(3.3 0 8n 4n 4n 84n 512n)
Rdrive fd gateend 2meg
{prefix}reset gateend rst ref vdd {pch} w=.35u l=.4u
{prefix}sf vdd fd src 0 {nch} w=1.4u l=.5u
{prefix}row src row col 0 {nch} w=2u l=.5u
Ibias vdd mir 4u
{prefix}reference mir mir 0 0 {nch} w=2u l=2u
{prefix}load col mir 0 0 {nch} w=2u l=2u
Ccol col 0 25f
Cmetal fd 0 5f
{card.charge_source()}
Ipacket fd 0 pulse(0 {amplitude:.17g} 192n 2n 2n 98n 512n)
{SAMPLE_STAGE}
.pss 512n tstab=512n steps={int(steps)}"""
    return Circuit(net, osdi=osdi)


def levels(card, electrons, *, pdk=None, steps=512):
    """Reset and signal samples and diffusion voltages in periodic operation."""
    orbit = readout(card, electrons, pdk=pdk, steps=steps).pss(PERIOD, steps=steps, tstab=PERIOD)
    def sample(node, phase):
        return float(np.interp(phase*PERIOD, orbit.time, orbit[f"v({node})"]))
    return dict(reset=sample("hr", SAMPLE_PHASE), signal=sample("hs", SAMPLE_PHASE),
                fd_reset=sample("fd", .32), fd_signal=sample("fd", SAMPLE_PHASE))


def column_gain(card, *, pdk=None, steps=2048):
    """CDS column, FD and single-sample responses in volts per electron."""
    empty = levels(card, 0., pdk=pdk, steps=steps)
    n = min(5., card.full_well)
    filled = levels(card, n, pdk=pdk, steps=steps)
    def difference(r):
        return r["reset"]-r["signal"]
    return ((difference(filled)-difference(empty))/n,
            (empty["fd_signal"]-filled["fd_signal"])/n, (empty["signal"]-filled["signal"])/n)


def full_well_span(card, margin=0., *, pdk=None, steps=2048):
    """ADC span in volts that places a full packet 1/(1+margin) of the way up the codes above the pedestal.

    The signal is the simulated double-sampled column difference of a full
    packet, with the card's post-column gain and pedestal.
    """
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("the margin above full well must be nonnegative")
    empty, full = (levels(card, n, pdk=pdk, steps=steps) for n in (0., card.full_well))
    swing = full["reset"]-full["signal"]-(empty["reset"]-empty["signal"])
    scale = 1 << card.bits
    return float(swing*card.analog_gain*(1+margin)*scale/(scale-card.zero))


def noise_budget(card, *, pdk=None, steps=2048, points=48, min_frequency=2e3, transient_band=True):
    """One-sided sampled source variance in V² at the sampled column, the input of an ideal ADC at unity gain.

    The ADC entry is one code step referred to that point through the card's
    span and ideal post-column gain.
    Integrate to the readout Nyquist frequency. Independent subtractive dither
    gives one uniform quantization error after analogue subtraction. The
    low flicker corner sets the slowest pole of the sampled noise generator.
    Set transient_band=False for an ideal power law with a sharp observation cutoff.
    """
    c = readout(card, pdk=pdk, steps=steps)
    def spectra(circuit, double):
        band = (min_frequency, .5*steps/PERIOD) if transient_band else None
        lower = min_frequency*1e-3 if transient_band else min_frequency
        return circuit.sampled_noise("hr" if double else "hs", SAMPLE_PHASE, "dec",
                                     points, lower, .5/PERIOD,
                                     reference="hs" if double else None, flicker_band=band)
    def integrated(result, name):
        f, density = result.frequency, result[name]
        # Far below the slowest pole the finite-bank spectrum is flat.
        return _integral(density, f) + (float(f[0]*density[0]) if transient_band else 0.)
    gain, fd, single = column_gain(card, pdk=pdk, steps=steps)
    results, sources = {}, {}
    for double, label in [(False, "single"), (True, "cds")]:
        spectrum = spectra(c, double)
        budget = {k: 0. for k in ("reset", "follower_white", "follower_flicker", "column", "adc")}
        for name in spectrum.names:
            if not name.startswith("onoise("):
                continue
            source = name[7:-1]
            if source.startswith(("xreset.", "mreset:", "rdrive:")):
                group = "reset"
            elif source.startswith(("xsf.", "msf:")):
                group = "follower_flicker" if "flicker" in source else "follower_white"
            else:
                group = "column"
            if not double:
                sources.setdefault(group, []).append(source)
            budget[group] += integrated(spectrum, name)
        if not pdk:
            # Level 1 exposes the channel's thermal and flicker densities as
            # one generator. Removing KF leaves its operating point unchanged.
            white = spectra(Circuit(c.netlist.replace("kf=2e-26", "kf=0"), title=False), double)
            variance = integrated(white, "onoise(msf:channel)")
            budget["follower_flicker"] = max(0., budget["follower_white"]-variance)
            budget["follower_white"] = variance
            sources["follower_white"] = ["msf:channel/white"]
            sources["follower_flicker"] = ["msf:channel/flicker"]
        budget["adc"] = card.step**2/12
        results[label] = budget
    return dict(gain=gain, single_gain=single, fd_gain=fd, variance=results, sources=sources)


def digitize(voltage, dither, bits=BITS, span=ADC_SPAN, pedestal=None):
    """Ideal midrise ADC with a pedestal and known subtractive dither.

    The span is the input range in volts. The pedestal is the code of zero
    input, half scale unless given. Codes clip at both ends of the range.
    Return digital numbers relative to the pedestal. Subtractive dither is in
    LSB, uniformly distributed between −0.5 and +0.5 for a noise measurement.
    """
    scale = 1 << bits
    zero = scale/2 if pedestal is None else pedestal
    shifted = np.asarray(voltage)*scale/span + zero + dither
    return np.clip(np.floor(shifted), 0, scale-1) + .5 - dither - zero


def convert(card, voltage, dither):
    """Digitize a sampled column voltage with the card's gain, span, resolution and pedestal."""
    return digitize(voltage, dither, card.bits, card.adc_span/card.analog_gain, card.pedestal)


def photon_transfer(card, *, pdk=None, frames=16384, seed=2731, steps=2048, budget=None):
    """Variance–mean sweep through measured column voltages and quantization.

    Each exposure draws a Poisson packet, saturates the storage capacity,
    follows the nonlinear transfer, adds correlated-double-sampled analogue
    noise and passes through the ADC. The gain fit excludes clipping at the
    storage capacity and at the converter's top code. It uses the
    dimensionless curvature of the measured voltage response.
    """
    budget = budget if budget is not None else noise_budget(card, pdk=pdk, steps=steps)
    variances = budget["variance"]["cds"]
    analog = np.sqrt(sum(v for k, v in variances.items() if k != "adc"))
    read = np.sqrt(sum(variances.values()))/budget["gain"]
    electrons = np.r_[0., 1., np.linspace(card.full_well/16, card.full_well, 16)]
    curve = [levels(card, n, pdk=pdk, steps=steps) for n in electrons]
    signal = np.array([r["reset"]-r["signal"] for r in curve])
    signal -= signal[0]
    means = np.unique(np.r_[0., np.geomspace(.2, 1.4*card.full_well, 34),
                            card.full_well*np.array([.95, 1., 1.05])])
    rng = np.random.default_rng(seed)
    groups = 32
    if frames < groups*4 or frames % groups:
        raise ValueError("frames must be a multiple of 32 with at least 128 exposures")
    mean, variance, blocks = [], [], []
    for n in means:
        packets = np.minimum(rng.poisson(n, frames), card.full_well)
        v = np.interp(packets, electrons, signal) + rng.normal(0., analog, frames)
        dn = convert(card, v, rng.uniform(-.5, .5, frames))
        mean.append(dn.mean())
        variance.append(dn.var(ddof=1))
        blocks.append(dn.reshape(groups, -1))
    mean, variance = np.array(mean), np.array(variance)
    # For a nonlinear response v(n), shot variance is n*v'(n)^2. Divide
    # both axes of the response curve by their endpoints: the resulting
    # shape factor is independent of the absolute e/DN calibration.
    norm_n = electrons/card.full_well
    norm_v = signal/signal[-1]
    slope = np.gradient(norm_v,norm_n,edge_order=2)
    shape = np.ones_like(norm_v)
    shape[1:] = norm_n[1:]*slope[1:]**2/(norm_v[1:]*slope[0])
    # The converter's top code can lie below the storage capacity.
    top = np.interp(((1 << card.bits)-card.zero)*card.step, signal, electrons)
    fit = means < .8*top
    weight = 1/(means[fit]+read**2)
    if fit.sum() < 3:
        raise ValueError("insufficient linear shot-noise region to fit photon-transfer gain")
    def estimate(x,y):
        factor = np.interp(x*card.step/signal[-1],norm_v,shape)
        return 1/np.polyfit((x*factor)[fit], y[fit], 1, w=weight)[0]
    grouped = np.array(blocks)
    fits = [estimate(batch.mean(axis=1), batch.var(axis=1, ddof=1)) for batch in grouped.transpose(1,0,2)]
    return dict(illumination=means, mean=mean, variance=variance, conversion=estimate(mean,variance),
                standard_error=float(np.std(fits,ddof=1)/np.sqrt(groups)), read_noise=read,
                straight_line_gain=1/np.polyfit(mean[fit],variance[fit],1,w=weight)[0],
                electrons=electrons, voltage=signal)


def single_pole_check(tau=240e-9, *, temperature=300., steps=2048):
    """Compare sampled white noise and its covariance with an RC closed form.

    The source is a resistor charging 1 pF. The pixel's two buffered holds
    acquire its voltage 240 ns apart. Return the source and switch variances
    separately, both referred to the analogue ADC input.
    """
    k = 1.380649e-23
    cap, aperture, delta = 1e-12, 8e-9, 240e-9
    c = Circuit(f""".temp {temperature-273.15}
Rwhite col 0 {tau/cap:.17g}
Cwhite col 0 {cap}
{SAMPLE_STAGE}
.pss 512n tstab=512n steps={int(steps)}""")
    n = c.sampled_noise("hr", SAMPLE_PHASE, "lin", 129, 1., .5/PERIOD, reference="hs")
    unit = k*temperature/cap
    ideal = 2*unit*(-np.expm1(-delta/tau))
    # Cascade the source RC with the sampling switch's on-state RC.
    # The 72 ns tracking window spans nine aperture time constants.
    if np.isclose(tau, aperture, atol=0, rtol=1e-10):
        correlation = (1+delta/tau)*np.exp(-delta/tau)
    else:
        correlation = (tau*np.exp(-delta/tau)-aperture*np.exp(-delta/aperture))/(tau-aperture)
    expected = 2*unit*tau/(tau+aperture)*(1-correlation)
    area = lambda key: _integral(n[f"onoise({key}:thermal)"], n.frequency)
    return dict(instantaneous=ideal, finite_aperture=expected, sampled=area("rwhite"),
                switches=area("sr")+area("ss"), switches_expected=2*k*temperature/4e-12)


def ensemble_noise(card, *, pdk=None, steps=2048, runs=96, cycles=8, seed=5219,
                   sources=None, converter=True, min_frequency=2e3):
    """Independent fixed-step noisy reads, returning single and CDS rms with SE.

    The common column pedestal is removed ahead of the ADC. Frames of one
    realization share slow noise. The error uses independent realizations.
    """
    if runs < 2 or cycles < 1 or (steps*SAMPLE_PHASE) % 1:
        raise ValueError("use at least two runs, one cycle and a grid containing the read phase")
    circuit = readout(card, pdk=pdk, steps=steps)
    dt = PERIOD/steps
    readings = []
    for start in range(0, runs, 8):
        count = min(8, runs-start)
        b = circuit.noise_ensemble(count, dt, (cycles+1)*PERIOD, seed=seed+start,
                                   tstart=.99*PERIOD, fmin=min_frequency, source=sources,
                                   signals=["v(hr)", "v(hs)"])
        if b.failed:
            raise ValueError(f"noisy pixel transient failed: {b.failed[:3]}")
        read = np.rint(b.sweep/dt).astype(int) % steps == round(steps*SAMPLE_PHASE)
        signal = b["v(hs)"][:,read]
        readings.extend(np.stack([signal, b["v(hr)"][:,read]-signal], axis=-1))
    x = np.asarray(readings)
    # Each retained cycle has a deterministic startup pedestal. Estimate it
    # across independent seeds, preserving the noise shared between frames.
    x -= x.mean(axis=0)
    if converter:
        dither = np.random.default_rng(seed+17001).uniform(-.5,.5,x.shape)
        x = convert(card,x,dither)*card.step
        x -= x.mean(axis=0)
    variance = np.mean(x**2, axis=1)*runs/(runs-1)
    rms = np.sqrt(variance.mean(axis=0))
    se = variance.std(axis=0, ddof=1)/(2*rms*np.sqrt(runs))
    return dict(single=float(rms[0]), cds=float(rms[1]), single_se=float(se[0]), cds_se=float(se[1]))
