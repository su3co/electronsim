# From a silicon junction to a Sun angle

A square aperture illuminates four silicon junctions. Each junction drives a transimpedance amplifier (TIA) and a digitiser. The simulated quantity of interest is the error in the angle inferred from those four codes. Run the quadrant example at boresight, or the single-diode example at an incidence where the cosine response has a finite slope. [Runnable example](../../examples/sun_sensor.py)

```sh
python examples/sun_sensor.py quadrant
python examples/sun_sensor.py coarse --angle 45
```

## Detector and illumination

The default stack has a 10 µm intrinsic layer between 0.2 µm doped contacts. The illuminated n contact and p back contact have doping magnitudes of 10¹⁷ cm⁻³. Each quadrant is 5 mm square. The device solve at 300 K measures the current with and without light in 25 nm intervals over 300–1100 nm, the dark terminal admittance, and the optical response and noise. The three bias points bracket the nominal −0.5 V junction voltage. [Photodiode API and units](device-simulation.md#vertical-photodiodes)

```python
import numpy as np
from electronsim import device

det = device.photodiode(300, bias=[-.4, -.5, -.6], area_cm2=.25,
                        wavelength_nm=np.arange(300., 1101., 25.))
print(det.dark_current, det.capacitance)
card = det.model("detector")                         # spectral D model
# For a fixed spectral shape, weights are incident watts per bin.
# det.model("detector", spectral_weights=weights) accepts total in-band watts.
```

The default spectrum is a 5772 K blackbody normalised to **1361 W/m² over all wavelengths**. The silicon calculation uses 998.6 W/m² within its tabulation. It predicts 7.267 mA across the four quadrants at normal incidence. A separate stack solve under the full local irradiance gave 29.13 mA/cm², within 0.20% of the linear spectral sum. The calculation assumes unit window transmission. Actual solar lines and continuum structure matter for absolute current. With the extraterrestrial column of the ASTM G173 reference spectrum on the same 1361 W/m² scale, the example gave 7.474 mA, 2.8% above the blackbody result. Common optical power cancels from the ideal angle ratio and affects the noise floor. Supply absolute spectral irradiance with `--spectrum FILE` (whitespace-separated nm and W/m²/nm). [Reference spectrum and column definitions](https://www.nlr.gov/grid/solar-resource/spectra-am1.5)

## Transfer and field of view

The aperture width is 5 mm and the spacing is 1.4 mm. In each axis the square spot moves by H tan(θ). Its overlap with each quadrant gives the power after multiplying by the projected irradiance. For two projected angles the incidence cosine is 1/√(1+tan²θx+tan²θy). After dark subtraction, the right-minus-left sum divided by the full sum gives 2H tan(θx)/w throughout the unclipped field. The upper-minus-lower sum gives the other axis. The estimator applies the inverse tangent separately to each ratio.

| Quantity | Simulation | Published instrument |
|---|---:|---:|
| Aperture width / quadrant side / spacing | 5 / 5 / 1.4 mm | 5 / 5 / 1.4 mm |
| Field for two-sided angle sensing, per axis | ±60.75° | ±60° |
| Bare difference/sum linear in angle to 1% | ±9.86° | — |
| Random x error at boresight, 64–4096 Hz bins, kit readout | 30.34 arcsec RMS (0.00843°) | — |
| Calibrated incidence error across the field | — | 0.1° (1σ), 0.25° (3σ) |

Sun et al. measured the sensor on a two-axis turntable and calibrated its incidence response to a solar simulator. Their residual includes field distortion and the performance of that calibration. The example takes the three geometric dimensions directly from the paper. Its silicon profile and electronics are design assumptions. It omits quadrant gaps, mismatch, spot blur from the finite solar disk, mask misalignment, reflected Earth light and temperature drift. The geometric field ends where a complete row or column ceases to receive the spot. [Sun, Redondo Gutierrez and Yu, Fig. 2 and calibration results](https://doi.org/10.34133/space.0024)

![Digitised angle transfer and boresight noise versus measurement bandwidth](../img/sun-sensor.png)

## Readout and noise

With `IHP_PDK` set (or `--pdk DIR`), each amplifier uses an SG13G2 PSP nMOS differential pair, pMOS mirror load, 50 µA tail bias, 5 pF compensation and an ideal output buffer. Without the kit it uses a 100 dB single-pole voltage amplifier with approximately 10 MHz gain-bandwidth and a 1.5 kΩ input noise resistor. Each circuit contains four optical D instances and four TIAs. The coarse case uses one of each. Feedback is 45 Ω in a quadrant and 11.25 Ω in the coarse channel, which receives four times the boresight power. The ADC has 18 bits, a 1.2 V range and a sample rate of 32,768 samples/s. The transfer table uses rounded codes. The noise ensemble uses known subtractive dither to realise an independent uniform quantisation error.

The kit amplifier is a single stage with an open-loop gain of about 20. Its output moves by 77.9 mV for the 81.8 mV that photocurrent times feedback would give (95.3%), and that fraction falls from 95.4% at a quarter of the boresight light to 95.1% at twice and 81.9% at four times. The common factor cancels in the ratio. The signal dependence does not: the digitised transfer of the example reads (19.972°, −14.978°) at (20°, −15°), an error near 100 arcsec that a calibration must remove and that exceeds the random error. The converter column also reflects the smaller signal, 1.561 arcsec against 1.489 for an ideal amplifier.

The one-sided output PSDs from `.noise` are multiplied by the squared derivative of the angle estimator with respect to each output. Channels have independent device noise and ideal common supplies. For a 512-sample record, positive-frequency bins are 64 Hz apart. The example sums bin power from the first positive bin to each reported upper frequency. DC offsets and drift below the first bin have a different effect from fluctuations in this band. Values below are x-axis RMS arcseconds at boresight.

| Upper Hz | Photocurrent shot | Dark shot | Feedback | Kit amplifier | ADC | Total | Transient ensemble |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.0276 | 0.00067 | 0.0220 | 17.01 | 0.276 | 17.02 | 19.28 |
| 1024 | 0.0781 | 0.00191 | 0.0621 | 25.55 | 0.781 | 25.56 | 27.00 |
| 4096 | 0.1563 | 0.00381 | 0.1243 | 30.30 | 1.561 | 30.34 | 31.36 |

The check runs 24 independent `.trannoise` records through the four ADCs and the nonlinear angle estimator. At 4096 Hz the ensemble variance divided by the predicted variance was 1.068 ± 0.070 (one standard error). The macromodel gave 1.665 arcsec analytically and 1.684 arcsec by ensemble. Its input noise model omits the kit transistors’ strong low-frequency noise. The simplified single-diode case estimates unsigned incidence from the cosine response relative to its normal-incidence signal. At 45° the kit prediction and ensemble were 48.02 and 48.05 arcsec in the same band. At boresight the cosine slope vanishes, so the linearised coarse angle noise is undefined.
