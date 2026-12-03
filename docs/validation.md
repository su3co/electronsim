# Validation

## Against ngspice

`scripts/compare_ngspice.py` runs 24 circuits through electronsim and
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
| Transmission line: step into a mismatched line | `v(a)` | 0.0005 % |
| Transmission line: step into a mismatched line | `v(b)` | 0.0001 % |
| Transmission line: frequency response with a reactive load | `v(a)` | 0.0000 % |
| Transmission line: frequency response with a reactive load | `v(b)` | 0.0000 % |
| Formula sources: product, cubic and limiter | `v(m)` | 0.0676 % |
| Formula sources: product, cubic and limiter | `v(l)` | 0.0871 % |
| Polynomial sources (E and F with POLY) | `v(o)` | 0.0089 % |
| Polynomial sources (E and F with POLY) | `v(f)` | 0.0228 % |
| S-parameters: LC network between a 50 and a 75 ohm port | `s11` | 0.0000 % |
| S-parameters: LC network between a 50 and a 75 ohm port | `s21` | 0.0000 % |
| S-parameters: LC network between a 50 and a 75 ohm port | `s12` | 0.0000 % |
| S-parameters: LC network between a 50 and a 75 ohm port | `s22` | 0.0000 % |
| S-parameters: common-source amplifier | `s11` | 0.0289 % |
| S-parameters: common-source amplifier | `s21` | 0.0000 % |
| S-parameters: common-source amplifier | `s12` | 0.0000 % |
| S-parameters: common-source amplifier | `s22` | 0.0000 % |
| OSDI 0.3 diode: dc sweep | `v(a)` | 0.0000 % |
| OSDI 0.4 diode: dc sweep | `v(a)` | 0.0000 % |
| OSDI 0.3 diode: frequency response | `v(a)` | 0.0000 % |
| OSDI 0.4 diode: frequency response | `v(a)` | 0.0000 % |
| OSDI 0.3 diode: turn-off with stored charge | `v(a)` | 0.0397 % |
| OSDI 0.4 diode: turn-off with stored charge | `v(a)` | 0.0397 % |
| OSDI 0.3 diode: noise | `onoise` | 0.0000 % |
| OSDI 0.4 diode: noise | `onoise` | 0.0000 % |
| OSDI 0.3 inverter: transfer curve | `v(out)` | 0.0001 % |
| OSDI 0.4 inverter: transfer curve | `v(out)` | 0.0001 % |
| OSDI 0.3 inverter: frequency response | `v(out)` | 0.0000 % |
| OSDI 0.4 inverter: frequency response | `v(out)` | 0.0000 % |
| OSDI 0.3 inverter: switching | `v(out)` | 0.0511 % |
| OSDI 0.4 inverter: switching | `v(out)` | 0.0511 % |
| Formula source in a feedback loop (transient) | `v(x)` | 0.0011 % |
| Formula source in a feedback loop (transient) | `v(z)` | 0.0014 % |

The largest deviation is 0.09 %. On the switching transients the two
programs choose different time steps; on the swept formula sources both stop
their Newton iterations at the same relative tolerance (0.1 %). The circuits
use every device model with its charge storage: a diode with series
resistance, breakdown, junction capacitance and transit time; a bipolar
transistor with Early effect, high-level injection, leakage, the three series
resistances, both junction capacitances and both transit times; MOSFETs with
body effect, channel-length modulation, Meyer gate capacitances, overlap and
junction capacitances. The last seven circuits are the transmission line (a
step that reflects at both ends, and a frequency response with a reactive
load), the sources given by formulas and polynomials, and the S-parameter
analysis: a passive network between ports of 50 and 75 ohm, and a transistor
amplifier.

The seven OSDI circuits load one library file into both programs: the two
compact models that `crates/osdi-testmodels` writes by hand against the OSDI
interface (a diode with series resistance, charge storage, limiting and
noise; a MOSFET of both polarities). Each runs twice, with the library built
for version 0.3 of the interface and for version 0.4. They check the
simulator's side of the interface, with the tolerance of the Newton
iterations tightened in both programs (ngspice tests only node voltages for
such devices). One of them, the diode turning off, is compared from ngspice
45 on: ngspice 42 returns voltages far outside the supply for it, where
ngspice 45, electronsim and the built-in diode of the same equations agree. They say
nothing about a model compiled from Verilog-A, none of which has been run
yet ([compact models](guide/compact-models.md)).

One difference from ngspice is deliberate and is avoided in these circuits:
`x ** y` with an integer `y` is the power of the signed `x` here, where
ngspice takes `|x| ** y`. `pwr(x, y)` is `|x| ** y` in both.

![electronsim and ngspice: an amplifier's frequency response and an inverter's switching](img/ngspice.svg)

## Against closed forms

`cargo test -p electronsim-core` runs 45 tests. They include:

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
| Formulas | the derivative of every function and operator against central differences; the coefficient order of `POLY`; a nonlinear conductance against the root of its quadratic; a formula inside a subcircuit; a charge `Q = C v` against the RC exponential |
| Transmission line | the bounce diagram of a step into a mismatched line (reflections -1/3 and +1/3) at three times, within 2e-3; a quarter-wave transformer turns 100 ohm into 50 ohm to 1e-6; steps a thousand times longer than the delay stay stable |
| Touchstone files | the order of the entries of a two-port and of larger networks; magnitude-angle, decibel and real-imaginary forms; Y and Z parameters; the largest singular value |
| Rational models | a rational function with one real pole and one complex pair is recovered to 1e-9, poles included; a delay is fitted with stable poles |
| S-parameters | a Butterworth low-pass: -3 dB at the cut-off and no loss, to 2e-4; its Touchstone file used as a block gives the lumped circuit's frequency response (2e-4), operating point (1e-3) and step response (5e-3) |
