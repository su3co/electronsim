# Validation

## Against ngspice

`scripts/compare_ngspice.py` runs 27 circuits through electronsim and
through ngspice and compares every signal (a foundry kit has a script and a
section of its own, below). The deviation is the largest
difference over the sweep, relative to the range of the signal. Transient
signals are compared at ngspice's time points.

Output of the script (the development version after electronsim 0.1.2 against ngspice 45.2):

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
| Diode rectifier with a filter | `v(out)` | 0.0298 % |
| Cmos inverter switching | `v(out)` | 0.0054 % |
| Bjt switching | `v(c)` | 0.0616 % |
| Transmission line: step into a mismatched line | `v(a)` | 0.0005 % |
| Transmission line: step into a mismatched line | `v(b)` | 0.0000 % |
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
| OSDI 0.3 diode: turn-off with stored charge | `v(a)` | 0.0316 % |
| OSDI 0.4 diode: turn-off with stored charge | `v(a)` | 0.0316 % |
| OSDI 0.3 diode: noise | `onoise` | 0.0000 % |
| OSDI 0.4 diode: noise | `onoise` | 0.0000 % |
| OSDI 0.3 inverter: transfer curve | `v(out)` | 0.0001 % |
| OSDI 0.4 inverter: transfer curve | `v(out)` | 0.0001 % |
| OSDI 0.3 inverter: frequency response | `v(out)` | 0.0000 % |
| OSDI 0.4 inverter: frequency response | `v(out)` | 0.0000 % |
| OSDI 0.3 inverter: switching | `v(out)` | 0.0760 % |
| OSDI 0.4 inverter: switching | `v(out)` | 0.0760 % |
| Power grid, 100 x 100: static voltages | `v(n30_70)` | 0.0000 % |
| Power grid, 100 x 100: static voltages | `v(n0_0)` | 0.0000 % |
| Power grid, 100 x 100: static voltages | `v(n50_50)` | 0.0000 % |
| Power grid, 100 x 100: impedance | `v(n30_70)` | 0.0000 % |
| Power grid, 100 x 100: impedance | `v(n0_0)` | 0.0000 % |
| Power grid, 40 x 40: wake-up | `v(n12_28)` | 0.0102 % |
| Power grid, 40 x 40: wake-up | `v(n0_0)` | 0.0042 % |
| Formula source in a feedback loop (transient) | `v(x)` | 0.0007 % |
| Formula source in a feedback loop (transient) | `v(z)` | 0.0015 % |

The largest deviation is 0.09 %. On the switching transients the two
programs choose different time steps (of the 0.06 % of the bipolar switch,
ngspice is 0.06 % and electronsim 0.01 % from a run with steps of 0.3 ps and
`reltol=1e-6`); on the swept formula sources both stop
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

The three power grid circuits are the supply mesh of
`examples/power_grid.py`: 10 055 unknowns at 100 x 100 nodes, whose matrix
electronsim gives to the supernodal factorisation, in the operating point
and in the small-signal analysis; and the wake-up transient on the mesh of
40 x 40 with `.options solver=general`, which exercises the same path in
time (the step that only halves or doubles, the factorisation that is
kept). The transient of the large mesh is left out of this comparison
because ngspice takes 20 s for it with KLU; `scripts/bench_power_grid.py`
runs it in both programs ([features](features.md)).

The seven OSDI circuits load one library file into both programs: the two
compact models that `crates/osdi-testmodels` writes by hand against the OSDI
interface (a diode with series resistance, charge storage, limiting and
noise; a MOSFET of both polarities). Each runs twice, with the library built
for version 0.3 of the interface and for version 0.4. They check the
simulator's side of the interface, with the tolerance of the Newton
iterations tightened in both programs (ngspice tests only node voltages for
such devices). One of them, the diode turning off, is compared from ngspice
45 on: ngspice 42 returns voltages far outside the supply for it, where
ngspice 45, electronsim and the built-in diode of the same equations agree.
Models compiled from Verilog-A are the subject of the next section.

One difference from ngspice is deliberate and is avoided in these circuits:
`x ** y` with an integer `y` is the power of the signed `x` here, where
ngspice takes `|x| ** y`. `pwr(x, y)` is `|x| ** y` in both.

![electronsim and ngspice: an amplifier's frequency response and an inverter's switching](img/ngspice.svg)

## Against ngspice on a foundry kit

`scripts/compare_ihp.py` runs circuits of the IHP SG13G2 open kit (130 nm
BiCMOS) in both programs. Both load the same library files: the kit's
Verilog-A models compiled to OSDI by OpenVAF (PSP 103.6 for the 1.2 V and
3.3 V transistors, its non-quasi-static variant for the RF transistors,
r3_cmc for the polysilicon resistors, MOSVAR for the varactors), and both
read the kit's model files as they are. The diodes and capacitors of the kit
are built-in models. Two circuits use the kit's standard cells from its own
netlist. The deviation is the largest difference over the sweep, relative to
the range of the signal; both programs iterate with `reltol = 1e-6`, because
ngspice tests only the node voltages of OSDI devices and at its default
tolerance a point of one of its sweeps is 1e-3 off its own operating point.

| Circuit | Signal | Deviation |
|---|---|---|
| Nmos 1.2 V: transfer characteristic | `i(vd)` | 0.0000 % |
| Nmos 1.2 V: output characteristic | `i(vd)` | 0.0000 % |
| Nmos 1.2 V: body bias, four fingers, 85 C | `i(vd)` | 0.0000 % |
| Nmos 1.2 V: body bias, four fingers, 85 C | `i(vb)` | 0.0001 % |
| Pmos 1.2 V: transfer characteristic | `i(vd)` | 0.0000 % |
| Nmos 3.3 V: transfer characteristic | `i(vd)` | 0.0000 % |
| Pmos 3.3 V: output characteristic | `i(vd)` | 0.0000 % |
| Inverter: transfer curve | `v(out)` | 0.0002 % |
| Inverter: transfer curve | `i(vdd)` | 0.0000 % |
| Inverter: switching | `v(out)` | 0.0330 % |
| Inverter: frequency response | `v(out)` | 0.0000 % |
| Inverter: noise | `onoise` | 0.0000 % |
| Differential amplifier: operating point | `v(out)` | 0.0000 % |
| Differential amplifier: operating point | `v(a)` | 0.0000 % |
| Differential amplifier: operating point | `v(tail)` | 0.0000 % |
| Differential amplifier: operating point | `v(nb)` | 0.0000 % |
| Differential amplifier: frequency response | `v(out)` | 0.0000 % |
| Differential amplifier: noise | `onoise` | 0.0000 % |
| Ring of five library inverters: period | period: 356.29 ps, ngspice 356.29 ps | 0.0002 % |
| Library flip-flop: clock to output | delay: 188.16, 168.75 ps, ngspice 188.17, 168.77 ps | 0.0063 % |
| Rf nmos (non-quasi-static model): frequency response | `v(d)` | 0.0000 % |
| Rf nmos (non-quasi-static model): frequency response | `i(vg)` | 0.0000 % |
| Polysilicon resistors: current against voltage | `i(v2)` | 0.0000 % |
| Polysilicon resistors: current against voltage | `i(v3)` | 0.0000 % |
| Polysilicon resistors: current against voltage | `i(v4)` | 0.0000 % |
| Polysilicon resistors: frequency response | `v(b)` | 0.0000 % |
| MOS varactor: admittance in depletion | `i(v2)` | 0.0000 % |
| MOS varactor: admittance in accumulation | `i(v2)` | 0.0000 % |
| MIM capacitor: frequency response | `v(b)` | 0.0000 % |
| RF MIM capacitor: frequency response | `v(b)` | 0.0000 % |
| Antenna diodes: current against voltage | `i(v1)` | 0.0000 % |
| Antenna diodes: current against voltage | `i(v2)` | 0.0007 % |
| ESD diodes at a pad: current against voltage | `i(v1)` | 0.0007 % |
| Substrate tap: current against voltage | `i(v1)` | 0.0000 % |

The largest deviation is 0.033 %. The numbers are the same, to eight digits of
the deviation, with the libraries of OpenVAF 23.5.0 (version 0.3 of the
interface) and of OpenVAF-Reloaded (version 0.4).

The last circuit of the script is a counter of four bits wired from the
kit's flip-flops and gates (`examples/ihp_counter.py`: 182 transistors, 643
unknowns), run for 19 ns at the default tolerances of both programs. The
counts are the same in both, and the delays from the clock to the last bit
are 205.49, 181.75 ps here and 205.54, 181.73 ps in ngspice. electronsim takes
2.3 s and 4183 time points, ngspice 4.2 s and 4036 (both evaluate the
models on several threads).

What this run found is in the list of what the kit needs of a simulator,
all of which electronsim now does: a whole number given as a real (`level =
103.6`); expressions with parentheses and comparisons written without quotes
in `.param` lines; a value on an instance line that stands over a `.param`
of the subcircuit's body; a resistor whose value is a formula of a node
voltage; diodes with a side wall, recombination and knee currents and the
`off` flag; capacitors given by their geometry and a model; model files in
Latin-1; and a matrix whose entries differ by twenty orders of magnitude
without any cancellation (the internal equations of the non-quasi-static
model beside capacitances at 10 MHz).

Not covered: the kit's bipolar transistors. They are VBIC models (level 9)
that ngspice has built in; electronsim's bipolar transistor is the
Gummel-Poon model, and it says so when it meets one of another level.

One number of ngspice is not reproduced on purpose. The small-signal
conductance of a diode with a recombination current is, here, the derivative
of its DC current. ngspice's differs from the slope of its own DC curve by
1.6 % in such a diode, because its derivative of the depletion-width factor
leaves out a term: `scripts/compare_ngspice.py` prints, for `is = 1e-15, isr
= 1e-11, nr = 2, vj = 0.7, m = 0.4, ik = 5m` at 0.2 V, a slope of ngspice's
DC curve of 7.8465e-9 S, ngspice's small-signal conductance of 7.9720e-9 S,
and electronsim's of 7.8465e-9 S.

## Against closed forms

`cargo test -p electronsim-core` runs 71 tests. They include:

| Subject | Check |
|---|---|
| Sparse solver | solution, transposed solution and refactorisation of a matrix with zero diagonals; a new pivot search when a recorded pivot vanishes; a singular matrix names the unknown |
| The factorisations | the recorded program and faer's two factorisations solve the same real and complex systems, transposed ones included, to 1e-9; a mesh of 110 x 110 nodes goes to the supernodal one and a chain of 50 000 stays with the program; the count of updates from the pattern is within a factor two of the recorded program; a singular matrix is reported by all three |
| The factorisations in a circuit | a mesh with a diode and a transistor: operating point, frequency response, noise and transient agree between the program and faer to 1e-9 (1e-6 in time) |
| Linear circuits | a ladder of resistors, inductors and capacitors: one solution per time step, and the same numbers to the last bit whether a factorisation is kept or redone |
| Sweeps as batches | the small-signal equations as `G + j w C` reproduce the frequency sweep to 1e-9; a transmission line is recognised as not of that form; a sweep and a Monte Carlo batch of sweeps through a batch device equal the plain ones; a system whose recorded pivot vanishes is marked and solved with its own pivot search |
| A sharp resonance | LC ladders of 100 and 1000 sections with a quality factor of 1e4, and of 300 sections with 1e5, swept over their first resonance: every node voltage of the sweep, of the batch and the transfer from the adjoint solution against the closed form `cosh(g (n - k + 1/2)) / cosh(g (n + 1/2))`, to 1e-10 (5e-12 to 6e-11 measured; without the refinement of the solutions 2e-9 to 2e-7) |
| Batches on a GPU (`cargo test -p electronsim-wgpu` on a GPU with double precision through Vulkan, `cargo test -p electronsim-cuda` on an NVIDIA GPU through CUDA) | a sweep of 201 frequencies and a batch of 37 samples by 53 frequencies equal the CPU to 1e-9 (6e-14 on an RTX PRO 6000 through Vulkan, 9e-14 through CUDA; 3e-11 on a Radeon 8065S before the kernels refined their solutions); the sample with a vanished pivot is reported, not answered; the ladders of 100 and 1000 sections over their resonance hold the closed form and the CPU to 1e-10 (1e-11 on an RTX PRO 6000 through Vulkan, 8e-12 through CUDA) |
| Batches on an Apple GPU (the kernels in pairs of single-precision numbers: `cargo test -p electronsim-wgpu` with `metal:0`, and on any Vulkan device beside the kernels in double precision) | the same sweep and batch equal the CPU to 1e-9 (9e-14 and 5e-14 on an Apple GPU of the M4 family); the ladders over their resonance hold the closed form and the CPU to 1e-10 (5e-12 and 9e-12); every node of an RC line of 2000 sections, down to 1e-277 V, holds the closed form to 1e-10 (3e-12) and no system is left to the CPU; a GPU whose compiler does not keep the arithmetic of the pairs is refused when it is opened |
| The volume solve on a GPU (the same two commands) | a nonsymmetric system of known solution through the band factor, through GMRES with patches and a coarse correction, and through dense fronts: 1e-15, 6e-11 and 1e-15 from the solution through CUDA; the factor and its solution take one submission |
| Device physics | every derivative of the diode, bipolar and MOSFET equations against finite differences, in every region; the symmetry of the MOSFET under exchange of drain and source |
| Divider, controlled sources | exact voltages and currents; gain and resistances of `.tf` |
| Sensitivities | a divider against its closed form and ngspice's `.sens`; a biased diode against the derivatives of its equation, at DC and over frequency with the shift of the operating point; an amplifier with every kind of element (level-1 MOSFET, bipolar transistor, diode, coupled inductors, transmission line, controlled sources) against difference quotients of ngspice's operating point and AC analysis, within 1e-5 |
| Inverter | switching threshold where both transistors saturate, within 20 mV |
| Common-emitter amplifier | mid-band gain `gm (rc || ro)` within 3 % |
| RC and RLC transients | the exponential and the damped oscillation, within 0.5 % of full scale |
| Low-pass filter, transformer | the complex response to 1e-9; the turns ratio |
| Noise | a divider of two equal resistors `r`: output density `4 k T r / 2`, input-referred `4 k T 2 r`, to 1e-9 |
| Monte Carlo | mean and spread of a divider with two Gaussian resistors; reproducibility of a seed |
| Ring oscillator | five stages oscillate rail to rail |
| Formulas | the derivative of every function and operator against central differences; the coefficient order of `POLY`; a nonlinear conductance against the root of its quadratic; a formula inside a subcircuit; a charge `Q = C v` against the RC exponential |
| Transmission line | the bounce diagram of a step into a mismatched line (reflections -1/3 and +1/3) at three times, within 2e-3; a quarter-wave transformer turns 100 ohm into 50 ohm to 1e-6; steps a thousand times longer than the delay stay stable |
| Lossy line | six lines (small, medium and large losses, with conductance, without inductance, resistances alone) between resistors: operating point and frequency response from 1 kHz to 100 GHz against the chain matrix of the telegraph equations, to 1e-9; a ramp against their numerical inverse Laplace transform at both ends, within 1e-3 of the step (ngspice 45.2 with the same netlists: within 2e-3, except 1.4e-2 and 0.22 at the open end of two of them); 200 round trips between 1 ohm and an open end; no voltage before the delay; the resistance at the end of a step; the same waveform as the ideal line without losses; thermal noise against `4 k T Re(Z)`, to 1e-9; sensitivities against the derivatives of the closed form |
| Coupled lines | a symmetric pair against the telegraph equations of its even and its odd mode: operating point and 1 kHz to 100 GHz to 1e-9, a ramp against their numerical inverse Laplace transform at both conductors within 5e-4 of the step (ngspice 45.2 with the same netlist: up to 0.02 off), thermal noise against `4 k T Re(Z)`; a pair without losses against two ideal lines, to the `reltol` of 1e-5 over 100 ns; three unequal conductors with full matrices against the matrix exponential, to 1e-8, and in time within 1e-3; the models of random bundles are passive at every frequency and exact at zero; four open conductors reflecting for 50 ns keep to a few time points per step |
| Touchstone files | the order of the entries of a two-port and of larger networks; magnitude-angle, decibel and real-imaginary forms; Y and Z parameters; the largest singular value; noise parameters read and written |
| Noise of a Touchstone block | the noise a file's noise parameters give from sources of 12, 50 and 200 ohm and with two loads, against `F = Fmin + 4 rn \|Gs - Gopt\|^2 / ((1 - \|Gs\|^2) \|1 + Gopt\|^2)`, to 1e-9; a transistor stage replaced by its own file gives the same output noise in another circuit, to 1e-8 |
| Rational models | a rational function with one real pole and one complex pair is recovered to 1e-9, poles included; a delay is fitted with stable poles |
| Models of tables with delays | a line of 100 wavelengths with skin effect within 1e-3 of its telegraph equations at every frequency and between them, with fewer than 30 states, passive up to 20 times the band; a mismatched line without losses becomes its echoes alone, at whole multiples of its delay; a filter with 1 % of noise stays passive and its deviation is reported |
| Tables in time | the lossy line as a block, against its telegraph equations: operating point, a tone, a pulse, and ringing over a hundred round trips between 1 ohm and an open end against the numerical inverse Laplace transform (2e-2 of a swing of 1, and 1.5e-3 once it has died away) |
| Noise parameters of a two-port | a resistor in series, one across the line and a matched attenuator against their closed forms; a bipolar stage between a 50 and a 75 ohm port against `.sp` of ngspice, noise figures within 5e-5 dB, and with flicker noise against its `.noise` |
| S-parameters | a Butterworth low-pass: -3 dB at the cut-off and no loss, to 2e-4; its Touchstone file used as a block gives the lumped circuit's frequency response (2e-4), operating point (1e-3) and step response (5e-3) |
