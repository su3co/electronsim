"""Characterise a vertical silicon junction at its electrical terminals."""
from dataclasses import dataclass
import re

import numpy as np


@dataclass
class PhotodiodeResult:
    """Absolute terminal quantities for one area at one temperature.

    The first axis is junction voltage (anode minus cathode). Optical
    quantities also have a wavelength axis, and spectra a final frequency axis.
    """
    temperature: float
    area_cm2: float
    bias: np.ndarray
    wavelength_nm: np.ndarray
    frequency: np.ndarray
    dark_current: np.ndarray
    capacitance: np.ndarray
    responsivity: np.ndarray
    quantum_efficiency: np.ndarray
    ac_responsivity: np.ndarray
    bandwidth: np.ndarray
    noise: np.ndarray

    def model(self, name="detector", *, spectral_weights=None):
        """Emit a D model for this area, temperature and bias range.

        Optional spectral_weights give relative incident power per wavelength
        bin for a fixed broadband source. The optical node then reads their
        total incident power in watts.
        """
        if not re.fullmatch(r"[a-zA-Z_][\w.]*", name):
            raise ValueError("invalid diode model name")
        order = np.argsort(self.bias)
        def vector(values):
            return ":".join(format(v, ".17g") for v in values.flat)
        response = self.responsivity
        wavelength = f" wavelength_nm={vector(self.wavelength_nm)}"
        if spectral_weights is not None:
            weights = np.asarray(spectral_weights, dtype=float)
            if (weights.shape != self.wavelength_nm.shape or not np.all(np.isfinite(weights))
                    or np.any(weights < 0) or not weights.sum() > 0):
                raise ValueError("give nonnegative incident power per wavelength with a positive sum")
            response = response @ (weights/weights.sum())
            wavelength = ""
        return (f".model {name} d (tnom={self.temperature-273.15:.12g}\n"
                f"+ bias_v={vector(self.bias[order])} idark={vector(self.dark_current[order])}\n"
                f"+ capacitance={vector(self.capacitance[order])}{wavelength}\n"
                f"+ responsivity={vector(response[order])})")


def photodiode(temperature=300., layers=None, bias=(-0.1, -0.5, -1.), *, wavelength_nm=(450., 650., 850.),
               area_cm2=1e-4, face="y-", irradiance=1e-4, frequencies=None, transmission=(), absorption="auto", physics=None):
    """Solve a stack in darkness and at each incident wavelength.

    Layer thicknesses are in cm. Give opposite net doping at the two ends.
    Bias is V(anode)-V(cathode), irradiance is incident W/cm² per monochromatic
    run, and area_cm2 converts stack densities to total current, C and PSD.
    absorption selects "auto", "green", "franta", or [nm, cm^-1] rows. A missing 3 dB crossing is NaN.
    """
    from .device import stack, sweep
    if layers is None:
        layers = [dict(material="si", thickness=2e-5, donors=1e17, spacing=5e-7),
                  dict(material="si", thickness=1e-3, spacing=1e-6, max_spacing=2e-5),
                  dict(material="si", thickness=2e-5, acceptors=1e17, spacing=5e-7)]
    def net(layer):
        return layer.get("donors", 0.) - layer.get("acceptors", 0.)
    if len(layers) < 2 or net(layers[0])*net(layers[-1]) >= 0 or face not in ("y-", "y+"):
        raise ValueError("a vertical junction needs opposite end doping and a y- or y+ face")
    if not np.isfinite([area_cm2, irradiance]).all() or min(area_cm2, irradiance) <= 0:
        raise ValueError("area and irradiance must be finite and positive")
    bias, waves, freq = [np.atleast_1d(np.asarray(x, dtype=float)) for x in
                         (bias, wavelength_nm, np.geomspace(1e3, 1e10, 29) if frequencies is None else frequencies)]
    for values in (bias, waves, freq):
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or len(np.unique(values)) != len(values):
            raise ValueError("bias, wavelength and frequency must be nonempty finite vectors with distinct entries")
    if any(x[0] <= 0 or np.any(np.diff(x) <= 0) for x in (waves, freq)):
        raise ValueError("wavelengths and frequencies must be positive and increasing")
    anode = "bottom" if net(layers[0]) > 0 else "top"
    points = sweep(anode, bias)
    params = dict(physics or {})
    if "generation" in params:
        raise ValueError("photodiode sets generation from its monochromatic irradiance")
    dark = stack(temperature, layers, points, physics=params, controls={"frequencies": [freq[0]]})
    dark_current = dark.current(anode)*area_cm2
    response, ac, noise = [], [], []
    surface = list(transmission)
    for wave in waves:
        light = dict(face=face, spectrum=[dict(wavelength_nm=wave, irradiance=irradiance)], transmission=surface,
                     absorption=absorption if isinstance(absorption, str) else np.asarray(absorption).tolist())
        result = stack(temperature, layers, points, physics=dict(params, generation={"illumination": light}),
                       controls={"frequencies": freq.tolist(), "noise": {}})
        response.append((dark.current(anode)-result.current(anode))/irradiance)
        # The stack omits its optical derivative when no pairs are generated.
        if "optical_response" in result.points[0]["spectrum"][0]:
            ac.append(-result.optical_response(anode)/irradiance)
        else:
            ac.append(np.zeros((len(bias), len(freq)), dtype=complex))
        noise.append(result.noise(anode).real*area_cm2)
    response, ac, noise = (np.stack(items, axis=1) for items in (response, ac, noise))
    # Locate the first downward crossing in log frequency and log amplitude.
    bandwidth = np.full(response.shape, np.nan)
    for index in np.ndindex(response.shape):
        gain = np.abs(ac[index])
        target = gain[0]/np.sqrt(2)
        below = np.flatnonzero(gain < target)
        if len(below) and gain[below[0]] > 0:
            hi = below[0]
            bandwidth[index] = np.exp(np.interp(np.log(target), np.log(gain[hi-1:hi+1][::-1]), np.log(freq[hi-1:hi+1][::-1])))
    qe = response*(6.62607015e-34*299792458/1.602176634e-19)/(waves*1e-9)
    return PhotodiodeResult(temperature, area_cm2, bias, waves, freq, dark_current, dark.gate_capacitance(anode)[:, 0]*area_cm2,
                            response, qe, ac, bandwidth, noise)
