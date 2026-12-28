# Examples

The scripts in `examples/` are complete runs. Each prints its results, and
where a closed form exists it prints that beside them.
`python examples/<name>.py` runs one; `tests/test_python.py` runs all of them.

## CMOS inverter

`cmos_inverter.py`: a 3.3 V inverter with level-1 transistors, its transfer
curve and its switching into a second inverter.

| Quantity | Value |
|---|---|
| Switching threshold | 1.558 V |
| Peak voltage gain | 56.3 |
| Delay, high to low and low to high | 52.6 ps, 55.1 ps |

![An inverter: transfer curve and switching](../img/inverter.svg)

## Silicon mobility

`silicon_mobility.py` compares the device solver's low-field mobility with measured silicon: bulk resistivity against doping at 300 K and against temperature from 74 to 500 K, metallic phosphorus at 1.5 K, and electrons in an inversion layer at 300 K. [Model and errors](device-simulation.md#low-field-mobility)

## Cryogenic CMOS circuits

`cryo_inverter.py` uses extracted bulk cards in a 0.8 V inverter, five-stage ring oscillator, current mirror and differential pair at 300, 77, 4.2 and 1 K. The example returns the inverter transfer curve and reports switching point, gain, static currents, ring frequency, energy per transition and input-referred noise. [Results and geometry](device-simulation.md#circuits-with-an-extracted-card)

## Re-centring an open kit

`cryo_recenter.py --pdk DIR` runs the original SG13G2 inverter, NAND2 and four-bit counter with the extracted 130 nm cards and the kit's typical PSP model at 300, 77 and 4.2 K. Use `--baseline` for the measured warm sweeps, `--calibrate OUTPUT` for the 300 K grid calibration and held-out temperatures, `--check-lengths OUTPUT` for the transfer to other measured lengths, and `--extract OUTPUT` to regenerate the cards and substitution file. [Measured errors, circuit results and limitations](device-simulation.md#re-centring-the-sg13g2-low-voltage-mosfets)

## Standard-cell timing libraries

Add `--extend-slews` to measure timing down to the fastest produced output edges and smallest receiver loads. Input capacitances count the charge until the output has settled. Add `--pin-charge-window ramp` to `cryo_liberty.py` to stop at the end of the input ramp. [Pin-capacitance controls](device-simulation.md#pin-charge-feedback-and-cell-wiring)

`cryo_pin_charge.py PART --pdk DIR` compares the two input capacitances with the transistors: `pins` with the kit's values, `stage` by the delay and the supply energy of a driver, `paths` on random paths of 5 to 12 cells and `design` on the register paths of a design that `cryo_design_timing.py` mapped. [Choice of the charge](device-simulation.md#which-charge-a-receiver-presents-to-its-driver)

`cryo_design_power.py --pdk DIR --library FILE --out DIR` compares sequential-cell power with a seeded transistor trace. Pass `--cell NAME` for one cell or `--accumulator DESIGN` for the mapped 12-bit accumulator. [Power measurements](device-simulation.md#counter-power-from-measured-switching-activity)

`cryo_design_timing.py --pdk DIR --design examples/data/sg13-cryo/accumulator.v --top accumulator --libraries OUTPUT --out DESIGN` synthesises the RTL with Yosys, reports register timing and power with OpenSTA and simulates the five worst 4.2 K register paths with distinct endpoints. Omit `--libraries` to generate the typical-process timing libraries first. For a local PicoRV32 source, pass `--design picorv32.v --top picorv32`. The example repairs overloaded nets across the selected libraries and reports OpenSTA violations and any lookup outside the critical path’s table axes. The 4.2 K path runs use the matching process substitutions under `--card-root`. [Design results](device-simulation.md#a-design-through-synthesis-and-timing)

`cryo_joint_lengths.py --pdk DIR --sections CALIBRATED --out TRIAL` fits one end-pocket profile per polarity on five measured gate lengths at 300 K, then compares all six lengths with the measurements and PSP. [Length dependence](device-simulation.md#transfer-of-the-process-description-across-gate-lengths)

`cryo_process.py --pdk DIR --sections TYPICAL --out OUTPUT` calibrates the slow, fast and mixed process shifts at 300 K and extracts cards over three temperatures. Pass `--calibrate-only` to inspect the threshold and drive shifts or `--extract-only` to reuse the saved sections. Select a generated directory with `cryo_liberty.py --process ss --card-dir OUTPUT/ss`. [Physical assumptions](device-simulation.md#process-corners)

`cryo_liberty.py --pdk DIR --out OUTPUT --threads 8` generates the typical PSP comparison and the 300, 77 and 4.2 K card libraries. Add `--counter` for OpenSTA and a matching transistor-level period sweep. Pass `--sta PATH` to select the OpenSTA executable. With `--monte-carlo 128 --seed 17`, the example measures inverter, NAND2 and NOR2 delay spread using the process mismatch model and independent card-instance offsets. The 4.2 K card run repeats the same draws with threshold and current-factor coefficients multiplied by 1.22 and 1.75. Set `--cold-mismatch-temperature`, `--cold-avt-scale` and `--cold-abeta-scale` to evaluate another specified point. [Cell tables, coverage and timing results](device-simulation.md#characterising-cells-to-liberty)

## Mismatch of a current mirror

`bandgap_monte_carlo.py`: a 50 uA current mirror whose transistors have
random threshold and gain mismatch (`agauss` in the parameters), 2000 runs
in parallel.

| Quantity | Monte Carlo | First-order estimate |
|---|---|---|
| Mean output current | 50.37 uA | 50.37 uA (nominal) |
| Standard deviation | 1.417 uA | 1.418 uA |

![Spread of the output current of a current mirror](../img/mismatch.svg)

## A MEMS resonator as a circuit element

`crystal_oscillator.py`: the Butterworth-Van Dyke circuit of a thin-film
bulk acoustic resonator, as [atomsim](https://developer.su3labs.com/atomsim/)
writes it from a field simulation.

| Quantity | Circuit | Closed form |
|---|---|---|
| Series resonance | 3.49251 GHz | 3.49254 GHz |
| Parallel resonance | 3.61050 GHz | 3.61052 GHz |
| Impedance at resonance, at anti-resonance | 0.523 ohm, 5214 ohm | |

## A board trace and its termination

`pcb_termination.py`: a 3.3 V logic output of 20 ohm drives 15 cm of 50 ohm
trace (1 ns) into a receiver input of 5 pF, with a 300 ps edge. Without the
input capacitance the receiver voltage follows the bounce diagram, which is
the check:

| Plateau at the receiver | Circuit | Bounce diagram |
|---|---|---|
| after the first arrival | 4.714 V | 4.714 V |
| after the second | 2.694 V | 2.694 V |
| after the third | 3.560 V | 3.560 V |

With the capacitance, three ways to end the trace:

| Board | Final level | Overshoot | Within 5 % after |
|---|---|---|---|
| No termination | 3.3 V | 51 % | 8.7 ns |
| 30 ohm in series at the driver | 3.3 V | none | 2.1 ns |
| 50 ohm to ground at the receiver | 2.36 V | 13 % | 3.8 ns |

![The voltage at the receiver for the three boards](../img/termination.svg)

The resistor at the receiver matches the trace but not the driver, so the
reflection of the input capacitance comes back once more from the driver;
it also divides the level, and it draws 47 mA from the output.

## The supply network of a chip

`power_grid.py`: a block of 2 mm x 2 mm draws 2 A from a 1 V supply through
the package (8 pH, 0.5 milliohm), 25 bumps (10 milliohm and 60 pH each,
landing on pads of 80 um) and the supply mesh of the top metals, a sheet of
25 milliohm per square: 120 x 120 nodes, each with its share of the current
(a hot spot takes 40 % of it on 9 % of the area) and of the 8 nF of the
block. With the bumps and the package that is 14 455 unknowns, and the
matrix goes to the factorisation for meshes. The ground net is taken as
ideal.

| Quantity | Value | Reference |
|---|---|---|
| Worst static drop on a mesh of 40 x 40 | 3.799 mV | 3.799 mV (the same equations assembled and solved by numpy; the two differ by 1e-5 nV at most) |
| Current through the 25 bumps together | 2 A | 2 A (the load) |
| Worst static drop, in the hot spot | 3.90 mV | 3.99 mV on the mesh of 60 x 60 |
| Most loaded bump | 188 mA | the average is 80 mA |
| Impedance of the supply as the load sees it at the hot spot, 1 MHz | 1.382 milliohm | 1.380 milliohm (the static drop there per ampere) |
| Peak of that impedance | 1.16 ohm at 551.1 MHz | 551.8 MHz (resonance of the 8 nF with the 10.4 pH of package and bumps) |
| First droop when the block wakes up (0.4 A to 2 A in 100 ps) | 59.9 mV | 57.7 mV (the current step times sqrt(L/C)) |
| Lowest supply on the mesh | 61.3 mV below 1 V, 508 ps after the wake-up | |
| Ringing after the wake-up | 551.1 MHz | 551.8 MHz |

![The supply mesh of a chip: static drop with the bumps as circles, the impedance at the hot spot, and the supply when the block wakes up](../img/power_grid.svg)

The static drop is small; the trouble of this supply is its resonance. The
package and the block form a tank with little loss, the impedance at 551 MHz
is eight hundred times the static one, and a current step makes the whole
block ring by 60 mV: the supply at the hot spot and the lowest supply on
the mesh move together. A design would add loss here (decoupling cells with
series resistance) before more metal.

The three static solutions, the two frequency sweeps and the transient take
a few seconds together. `scripts/bench_power_grid.py` times the mesh of
100 x 100 against ngspice ([features](../features.md)).

## A counter of a foundry kit's standard cells

`ihp_counter.py --pdk PDK_ROOT/ihp-sg13g2`: a synchronous counter of four
bits wired from the standard cells of the IHP SG13G2 open kit (130 nm
BiCMOS). The kit is not part of electronsim: the example needs it, with its
Verilog-A models compiled by OpenVAF ([compact models](compact-models.md)).
The netlist is three lines of the kit (its corner library, its cell library)
and a dozen of wiring: one flip-flop with reset per bit, bit 0 fed from its
inverted output, the others from an exclusive-or of their output with the
AND of the lower bits.

![A 4-bit counter made of the IHP SG13G2 standard cells: clock and outputs](../img/ihp_counter.svg)

| Quantity | Value | ngspice |
|---|---|---|
| Transistors (PSP 103.6), unknowns | 182, 643 | |
| Count in each of 18 clock periods at 1 GHz | 1, 2, ..., 15, 0, 1, 2 | the same |
| Delay from the clock to the last bit, rising and falling | 205.49 ps, 181.75 ps | 205.54 ps, 181.73 ps |
| Time for the 19 ns | about 2 s | 2.9 s |

The delays and the time of ngspice are from `scripts/compare_ihp.py` and
`scripts/bench_ihp_counter.py`, which run the same netlist in both programs.

## A MEMS gyroscope and its read-out on a board

`gyroscope_readout.py`: the gyroscope is `examples/data/gyroscope.cir`, the
reduced-order model that atomsim wrote from the field simulation of the
structure (`examples/gyroscope.py` there): two modes, six conductors, the
rotation rate as an input. Its formulas are `B` sources. Around it the
board: the bias of the proof mass through a filter, a differential drive at
the resonance, the traces to the package, two charge amplifiers (an
operational-amplifier model with 10 MHz of bandwidth, 3 pF at the input and
10 nV/rtHz), a synchronous demodulator and a 200 Hz low-pass filter.

| Quantity | Value | Reference |
|---|---|---|
| Drive resonance (10 V bias) | 24 764 Hz | |
| Scale factor at the demodulated output | 11.42 uV per rad/s | |
| The same at Q = 250, from a transient run in which the chip starts to turn | 2.833 uV per rad/s | 2.853 uV per rad/s (small-signal analysis) |
| Zero-rate offset from 5 fF of coupling between a drive trace and a sense trace | 3131 deg/s | 3135 deg/s (the coupling over the feedback capacitor, times the drive) |
| Zero-rate offset without that coupling | below 1e-6 deg/s | |

![The demodulated output when the chip starts to turn](../img/gyroscope_readout.svg)

The offset is the result a board designer needs: the two drive traces carry
opposite signals, so equal coupling to a sense trace cancels, and 5 fF of
imbalance is worth three thousand degrees per second in phase with the rate
signal.

The noise analysis splits the noise floor by origin. The resistor in the
loop of a mode is its Brownian force, so the mechanical noise is part of the
same analysis.

| Board | Noise floor | Structure | Feedback resistors | Amplifiers |
|---|---|---|---|---|
| 2 cm traces, 1 gigaohm feedback | 1.60 deg/s/rtHz | 0.051 | 0.66 | 1.46 |
| 10 cm traces | 4.12 deg/s/rtHz | 0.051 | 0.66 | 4.07 |
| 2 cm traces, 10 gigaohm feedback | 1.48 deg/s/rtHz | 0.051 | 0.21 | 1.46 |

The structure could resolve 0.05 deg/s/rtHz. The board sets thirty times
that: the voltage noise of the amplifiers is multiplied by the capacitance
of the traces over the 0.2 pF feedback capacitor, so the amplifier belongs
next to the sensor.

A resonance of quality factor Q is 1/Q wide, and the trapezoidal rule
shifts a frequency by `(2 pi / N)^2 / 12` at N steps per period. The
transient run therefore takes 200 steps per period and a quality factor of
250 (the quality factors are parameters of the model, `q0` and `q1`).

## Periodic circuits

`periodic_steady_state.py rc --fine` compares sine and square-drive harmonics
against the RC transfer function as the mesh is refined. `rectifier` compares
shooting with the ripple of a settled transient and `vdp` compares autonomous
shooting with a weakly nonlinear series and a tight transient. The reference
series is given in equations (3.1) and (3.2). [Abbasbandy, López and López-Ruiz](https://zaguan.unizar.es/record/171149/files/texto_completo.pdf)

`periodic_oscillators.py lc` and `ring` compare SG13G2 shooting with a fit
over the last 100 transient cycles. Set `IHP_PDK` and select `--model psp`
or `--model card --temperature 4.2`. The 101-stage example uses
`ring --stages 101`. `periodic_conversion.py ideal`, `sampler` and
`passive` exercise commutating gain, folded switch noise and the four-FET
kit mixer. `passive` compares two time meshes and, for the cards, 63 and
127 Fourier sidebands on the same fine orbit. With the calibrated flicker
tables the 63-band result misses the 1% per-source target.

`driven_clock_noise.py --model card --temperature 4.2 --steps 4096` measures
the final rising edge of four fan-out-of-four inverters. It gives the
integration bandwidth in the example and reports each device's fraction
of jitter variance. Use `--model psp --temperature 300` for the kit model.
`cryo_noise_cards.py` extracts terminal white noise and calibrates oxide traps
after the DC and charge extraction. Its `--compare` option sets the finished
cards of every length against the kit's PSP model at 300 K and equal drain current. Use `--bias-report` to compare the two white and flicker noise descriptions without the kit. [Card extraction](device-simulation.md#noise-of-the-130-nm-typical-cards)

`transient_noise.py` runs seeded ensembles and reports each result with its
standard error. `rc` checks kT/C at three temperatures, `spectra` a resistor
and a flicker spectrum, `hold` the sampled switched capacitor against
`sampled_noise`, `clock --model card --temperature 4.2` the edge jitter of the
clock buffer against `edge_jitter`, and `ring` the timing error a free-running
ring accumulates over 1 to 16 periods against its phase noise. `--fmax` limits
the flicker band of the ring runs.

`oscillator_phase_noise.py tank` checks the absolute resistor phase-noise
level at three temperatures. Its `lc` and `ring` cases use the SG13G2
circuits. `ring --stages 101` uses the iterated phase vector. `--impulses` compares the phase vector with positive and
negative charge pulses at 16 phases on each of two nodes.

`harmonic_balance.py rectifier` compares DC through the 25th output harmonic with a two-mesh shooting reference. The `amplifier` case checks DC through the fifth harmonic of a common-source stage. The `cubic` case checks both third-order mixing lines analytically. The `intercept` case measures the common-source input intercept at 300 and 4.2 K with a two-tone transient and a Hann window. These four cases use the devices and card in the repository. [Harmonic balance](analyses.md#harmonic-balance)

## Sun sensors

Run `python examples/sun_sensor.py quadrant` for the square-aperture angle transfer, electrical noise budget and transient ensemble. The `coarse` case uses the cosine response of a single diode. [Detector, circuits and published geometry](sun-sensor.md)

Run `python examples/pixel.py record` for the digital camera record and `python examples/pixel.py photon-transfer` for the variance–mean curve. [Pinned photodiode and column](pixel.md)

Run `python examples/thermopile_bridge.py` for a published thermopile measured in simulation as its authors measured it, and `python examples/horizon_sensor.py` for an Earth horizon sensor from its films to the error of its angle. [Thermopiles](thermopile.md)
