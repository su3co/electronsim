# Validation

## Against ngspice

`scripts/compare_ngspice.py` runs ten circuits through electronsim and
through ngspice and compares every signal. The deviation is the largest
difference over the sweep, relative to the range of the signal. Transient
signals are compared at ngspice's time points.

Output of the script (electronsim 0.1.0 against ngspice 45.2):

| Circuit | Signal | Deviation |
|---|---|---|
| Diode dc sweep | `v(a)` | 0.0033 % |
| Bjt amplifier operating point | `v(b)` | 0.0000 % |
| Bjt amplifier operating point | `v(c)` | 0.0001 % |
| Bjt amplifier operating point | `v(e)` | 0.0001 % |
| Bjt amplifier frequency response | `v(c)` | 0.0036 % |
| Nmos output characteristics | `i(vd)` | 0.0000 % |
| Cmos inverter transfer curve | `v(out)` | 0.0228 % |
| Common-source amplifier frequency response | `v(out)` | 0.0000 % |
| Rlc step response | `v(out)` | 0.0001 % |
| Diode rectifier with a filter | `v(out)` | 0.0204 % |
| Cmos inverter switching | `v(out)` | 0.0669 % |
| Bjt switching | `v(c)` | 0.0614 % |

The largest deviation is 0.07 %, on the two switching transients, where the
two programs choose different time steps. The circuits use every device
model with its charge storage: a diode with series resistance, breakdown,
junction capacitance and transit time; a bipolar transistor with Early
effect, high-level injection, leakage, the three series resistances, both
junction capacitances and both transit times; MOSFETs with body effect,
channel-length modulation, Meyer gate capacitances, overlap and junction
capacitances.

![electronsim and ngspice: an amplifier's frequency response and an inverter's switching](img/ngspice.svg)

## Against closed forms

`cargo test -p electronsim-core` runs 29 tests. They include:

| Subject | Check |
|---|---|
| Sparse solver | solution, transposed solution and refactorisation of a matrix with zero diagonals; a new pivot search when a recorded pivot vanishes; a singular matrix names the unknown |
| Device physics | every derivative of the diode, bipolar and MOSFET equations against finite differences, in every region; the symmetry of the MOSFET under exchange of drain and source |
| Divider, controlled sources | exact voltages and currents; gain and resistances of `.tf` |
| Inverter | switching threshold where both transistors saturate, within 20 mV |
| Common-emitter amplifier | mid-band gain `gm (rc || ro)` within 3 % |
| RC and RLC transients | the exponential and the damped oscillation, within 0.5 % of full scale |
| Low-pass filter, transformer | the complex response to 1e-9; the turns ratio |
| Noise | a divider of two equal resistors `r`: output density `4 k T r / 2`, input-referred `4 k T 2 r`, to 1e-9 |
| Monte Carlo | mean and spread of a divider with two Gaussian resistors; reproducibility of a seed |
| Ring oscillator | five stages oscillate rail to rail |
