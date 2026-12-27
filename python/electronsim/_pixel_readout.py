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
Rdrive ref supply 100k
{prefix}reset fd rst supply vdd {pch} w=.5u l=.5u
{prefix}sf vdd fd src 0 {nch} w=1.4u l=.5u
{prefix}row src row col 0 {nch} w=2u l=.5u
Ibias col 0 4u
Ccol col 0 250f
{card.charge_source()}
Ipacket fd 0 pulse(0 {amplitude:.17g} 192n 2n 2n 98n 512n)
Ebuf buf 0 col 0 1
VsampleR cr 0 pulse(0 1 112n 2n 2n 58n 512n)
VsampleS cs 0 pulse(0 1 352n 2n 2n 58n 512n)
Sr buf hr cr 0 sample
Ss buf hs cs 0 sample
.model sample sw(ron=2k roff=1e15 vt=.5 vh=0)
Chr hr 0 2p
Chs hs 0 2p
.pss 512n tstab=512n steps={int(steps)}"""
    return Circuit(net, osdi=osdi)


def levels(card, electrons, *, pdk=None, steps=512):
    """Reset and signal samples and diffusion voltages in periodic operation."""
    orbit = readout(card, electrons, pdk=pdk, steps=steps).pss(PERIOD, steps=steps, tstab=PERIOD)
    def sample(node, phase):
        return float(np.interp(phase*PERIOD, orbit.time, orbit[f"v({node})"]))
    return dict(reset=sample("hr", SAMPLE_PHASE), signal=sample("hs", SAMPLE_PHASE),
                fd_reset=sample("fd", .32), fd_signal=sample("fd", SAMPLE_PHASE))
