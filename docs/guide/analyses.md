# Analyses

## Operating point

`.op`, `ckt.op()`. Newton's method on the circuit equations with the voltage
limiting of SPICE on every junction and gate. When it does not converge from
the start (`itl1` iterations, 100), the search goes on as in SPICE, in the
order of ngspice:

| Method (`res.meta["method"]`) | What is stepped |
|---|---|
| `newton` | nothing: the iteration from the starting point |
| `gmin stepping` | a conductance from every node to ground, from 1e-3 S down to none |
| `device gmin stepping` | the conductance across the junctions of the devices, from 1e-3 S down to `gmin` |
| `source stepping` | the independent sources, from zero to their values |
| `pseudo-transient` | time: the sources ramp up with a capacitor from every node to ground, until the circuit is at rest |

The length of a step follows the iterations the one before took (`itl2`, 50,
is the most a step may take): it grows after an easy step, shrinks after a
hard one, and a step that fails is repeated from the last solution with a
shorter one. Every method ends with Newton's iteration on the circuit as it
is, so the answer of any of them passes the same test. The result gives the
method and the iterations of the whole search; a failure says where each
method stopped. `.options gminsteps=0` and `srcsteps=0` leave a method out;
a value above 1 asks for the fixed schedule of SPICE3 (that many decades of
conductance, that many equal steps of the sources).

A solution is accepted when two things hold: the last iteration changed
every unknown by less than its tolerance ([tolerances](#tolerances)), and
Kirchhoff's current law holds at it, the currents into every node summing
to less than `reltol` of the largest of them plus `abstol`. The second
keeps the search from ending far from a solution where a high gain makes
every step short. Where no iterate meets it (the current of a model has a
step there, or `abstol` is below what the model's arithmetic resolves) the
iteration comes to rest: the point is returned, and a warning names the node
and the current that is left. Some unknowns never stand still, because
rounding alone moves them by more than their tolerance: a current that is
the difference of two currents through large conductances (the wires and the
inner resistances of a compact model), or the voltage of the node between
two transistors that are off. The point is returned when their changes have
stopped becoming smaller and are no larger than the rounding of the
equations explains, and a warning names the unknown and how uncertain it is.

`.nodeset v(node)=value` picks among several operating points (a latch, a
flip-flop): its nodes are held at their voltages in a first pass and then
released, and the iteration ends at the solution next to them. Without it
a symmetric latch is found at its balance point.

The warnings of an analysis are in `ckt.warnings` after the run: an
iteration that came to rest, a node voltage that rounding alone can move by
more than its tolerance (conductances many orders of magnitude apart at one
node), and a solution with a transistor far outside the voltages of the
sources. The equations of a compact model can hold at voltages no circuit
reaches, so such a solution is checked with the other methods: one that ends
between the sources is returned instead, with a warning about the first, and
it stands without a warning only when a method that starts from the circuit
at rest (source stepping, the pseudo-transient) ends there too.

After `op()`, `res.devices` holds, for every transistor and diode, its bias,
currents, transconductances and capacitances: for a MOSFET `vgs vds vbs id
vth vdsat gm gds gmbs region cgs cgd cgb`.

A circuit with many nodes gives its signals at once:
`res.signals(names)` is an array with a row per name (the voltages of a
mesh, say, reshaped to a map), after any analysis.

## DC sweep

`.dc source start stop step [source2 start stop step]`,
`ckt.dc(source, start, stop, step, source2=(...))`. What is swept is an
independent source, a resistor (its name; the value is the one on its line,
before `m=` and `scale=`), or the temperature of the circuit, `temp`, in
degrees C, as in ngspice: `ckt.dc("temp", -40, 125, 5)`. With the temperature
the devices change and so do the values that are expressions of `temper`.
Other quantities are stepped with
[`.step`](netlists.md#steps). Each point starts from the solution of the previous one (`itl2` iterations). A point that does not
converge from there gets the whole search of an operating point; when that
fails too the sweep stops, and the message gives the value it stopped at and
the number of points before it. What was swept has its own value
again afterwards: an analysis that follows a `.dc` in the same netlist sees
the circuit as it is written.

## AC

`.ac dec|oct|lin points fstart fstop`, `ckt.ac(...)`. The circuit is
linearised at its operating point; the sources with an `ac` magnitude drive
it. Signals are complex. `ckt.ac(..., device="cuda:0")` (or `"vulkan:0"`,
`"metal:0"`) solves the frequencies as one batch on a GPU
(`electronsim.devices()` lists them); the answers are the same, and on a
CPU with many cores the CPU is the faster ([features](../features.md)).

The frequencies are those of ngspice, so that the two can be compared point
by point. `dec`: as many steps as whole `points` per decade fit between the
two ends, spread evenly, so that the last point is `fstop`
(`.ac dec 10 10k 5g` has 57 points with a ratio of 500000^(1/56) = 1.2641
between them; over whole decades the ratio is 10^(1/points)). `oct`: steps
of 2^(1/points) from `fstart`, up to the last one that is not above `fstop`
(`.ac oct 3 1k 10k` ends at 8 kHz). `lin`: `points` frequencies from
`fstart` to `fstop`.

## Transient

`.tran tstep tstop [tstart [tmax]] [uic]`, `ckt.tran(tstep, tstop, ...)`.
Trapezoidal integration with a variable step. The step follows the local
error, as in SPICE: what one step leaves in the charge at each node and in the
flux of each inductor, `h^3 q''' / 12`, may be `trtol` times `reltol` of the
largest charge the capacitances of the node have held before the step (plus the
charge of `vntol` on them, or the flux of `abstol`). The voltage of a node without a
capacitance is tested in the same way for itself, relative to the largest it
has had: the node between the switches of a converter changes on time. (ngspice
does not test it.) Steps land on every corner of a source waveform; after one,
and at the start, the integration restarts with a short backward-Euler step.
Its error is `h^2 q'' / 2`. It would stay in the circuit, and at the start only
`vntol` and `abstol` allow for it: a tank keeps its energy at any tolerance.
A switch without hysteresis gets a time point where its control enters the
transition and one where it leaves it, and one with hysteresis at its threshold.
`tmax` bounds the step (by default the smaller of `tstep` and a fiftieth of the
run). The result holds the time points the integrator chose.

The error of a run is larger than that of a step where the circuit remembers
it: a tank or a line made of many sections adds up the delays of all steps. At
the default tolerances a tank runs 1.6 % slow (14 steps per period), and a pulse
on a ladder of 50 sections is 10 % off after it has crossed it four times;
with `reltol=1e-6` the tank is 0.02 % slow and the pulse 0.4 % off. The error
falls as `reltol` to the power 2/3. `tmax` bounds it directly: at the angular
frequency `w` a step `h` is late by the part `(w h)^2 / 12` of itself, 0.03 %
with 100 steps per period.

The trapezoidal rule lets a current ring about its right value, from one step
to the next, where a charge settles within a step (the node between a coil and
a diode that has stopped to conduct, a small capacitance behind a small
resistance). The charges do not follow, and when the integrator sees the
difference it takes one step with Gear's rule, which ends the ringing.

At every time point the stored charges are the ones of the solution, and
their currents add up to zero at each node to the last digit. So a node without
a path for a current, a gate driven through a capacitor for example, keeps its
charge over any number of cycles, at any tolerance.

Select second-order Gear integration with `.options method=gear`. It uses two
accepted charge or flux values and their actual step lengths. The first
step and the first step after a source corner use backward Euler. For example,
`es.Circuit("R1 out 0 1k\nC1 out 0 1u ic=1\n.options method=gear").tran(1e-5, 1e-3, uic=True)`
discharges a capacitor for one time constant.

The run starts from the operating point with the sources at their value at
time zero. The nodes of `.ic` are held at their voltages in that operating
point and released when time starts, as in SPICE. With `uic` there is no
operating point. The capacitances are charged to the voltages of `.ic`, 0 V at
the nodes it does not name; a capacitor with an `ic=` of its own is charged to
that voltage, and only this capacitor; an inductor carries its `ic=` or
nothing. The first time point is the solution of the circuit with these
charges at time zero: the sources have their values, and capacitances in
parallel have shared their charges (20 fF with `ic=2.5` beside 20 fF without
start at 1.25 V, as in ngspice).

![An inverter: transfer curve and switching](../img/inverter.svg)

## Noise

`.noise v(out[,ref]) source dec|oct|lin points fstart fstop`,
`ckt.noise(output, source, ...)`. At each frequency the adjoint system gives
the transfer from every noise source to the output: thermal noise of
resistors and series resistances, shot noise of junction currents, flicker
noise (`kf`, `af`), channel noise of MOSFETs. Signals: `onoise` (output
density, V^2/Hz), `inoise` (referred to the input source), `gain2`, and
`onoise(device:kind)` for each source; `res.meta` holds the densities
integrated over the band. The frequencies of this sweep, and of `.sp`, are
steps of exactly 10^(1/points) (2^(1/points)) from `fstart`, with `fstop` as
the last point, so that the band is covered whole; ngspice takes the same
steps and leaves out the point at `fstop` when it is not one of them.

## Transfer function

`.tf v(out[,ref]) source`, `ckt.tf(output, source)`: the DC small-signal
gain, the resistance seen by the source and the resistance at the output.

The output can be a current, `.tf i(vsense) source`, `ckt.tf("i(vsense)",
source)`: that through a voltage source (one of 0 V in series with a branch
measures its current), an inductor or a controlled voltage source. The gain
is then a transconductance or a current gain, and the output resistance is
the one in series with that element, seen from it. (ngspice prints 1e20 for
the output resistance here unless the output is the input source itself.)

## Sensitivity

`.sens v(out[,ref])`, `ckt.sens(output)`: the derivative of the output at the
operating point with respect to every parameter of the elements, in units of
the output per unit of the parameter. `.sens v(out) ac dec|oct|lin points
fstart fstop`, `ckt.sens(output, sweep, points, fstart, fstop)`: the same for
the small-signal response, a complex number per frequency. The output can be a
current, `i(name)`, as for `.tf`.

```python
import electronsim as es

ckt = es.Circuit("""
V1 in 0 5
R1 in out 1k
R2 out 0 2k
RL out 0 10k
""")
s = ckt.sens("out")
for name in s.names:
    print(f"{name}: {s[name]:.6e} per unit, {s[name] * s.meta['values'][name] / 100:+.6f} V for 1 %")
```

```text
v1: 6.250000e-01 per unit, +0.031250 V for 1 %
r1: -1.171875e-03 per unit, -0.011719 V for 1 %
r2: 4.882813e-04 per unit, +0.009766 V for 1 %
rl: 1.953125e-05 per unit, +0.001953 V for 1 %
```

The names are those of ngspice: `r1` for the value of an element, `m1_w` for a
parameter of the device line, `q1:bf` for one of the model, `v1_acmag` and
`v1_acphase` for a source in the small-signal analysis. As there, a parameter
that is zero is left out, and a model parameter is that of the one device: the
sensitivity to a card that several devices share is the sum over them. An area
includes the multiplier `m` of the line. For a compiled model the list has the
real parameters that its card and its line give. A switch keeps the state it
has at the operating point, so its thresholds move nothing. A MOSFET parameter
that the card leaves to the process (`vto` from `tox`, `nsub`, ...) is not in
the list; the process parameters are. Formula sources, S-parameter
blocks and the cryogenic cards have none; for the parameters of a netlist
(`.param`), run the analysis with `ckt.with_params` on both sides.

One solution of the transposed equations gives all derivatives, so the work
does not grow with the solutions of the circuit but with the evaluations of
its elements. The small-signal sensitivities include the shift of the
operating point: the resistor that sets the current of a stage changes its
gain. (The AC sensitivities of ngspice 45.2 do not: it linearises the devices
at zero bias for them. Those of a linear circuit agree.)

## Poles and zeros

`.pz v(out[,ref]) source`, `ckt.pz(output, source)`: the poles and zeros of
the small-signal transfer function from an independent source to an output
voltage, at the operating point, in rad/s, with the gain at zero frequency.

```python
import electronsim as es

# two gain stages and a compensation capacitor between them
ckt = es.Circuit("""
Vin in 0 dc 0 ac 1
G1 0 a in 0 1m
R1 a 0 100k
C1 a 0 1p
G2 0 out a 0 -10m
R2 out 0 10k
C2 out 0 5p
Cc a out 2p
""")
pz = ckt.pz("v(out)", "vin")
print([f"{abs(p):.4g}" for p in pz.poles_hz], [f"{z.real:.4g}" for z in pz.zeros_hz], f"{pz.gain:.0f}")
```

```text
['7814', '1.907e+08'] ['7.958e+08'] -10000
```

The capacitor splits the poles (7.8 kHz and 191 MHz) and feeds forward: a
zero in the right half-plane at `gm2 / Cc`. `pz.at(frequencies)` is the
transfer function from the poles, the zeros and the gain; it agrees with the
AC analysis of the same circuit to eight digits.

A repeated root is listed as many times as it is repeated: a high-pass
ladder of order five has five zeros at the origin. With a zero at the origin
the gain at zero frequency is 0 and says nothing of the size of the
response, so the result also has `leading`: at low frequency the transfer
function tends to `leading * s**m`, with `m` zeros at the origin (without
one, `leading` is the gain). `pz.at` uses it, and the whole transfer function
is `leading * s**m * prod(1 - s/z) / prod(1 - s/p)` over the other zeros `z`
and the poles `p`. A natural frequency of the network that this output does
not see, or this input does not move, is neither a pole nor a zero of the
transfer function and is not listed.

The linearised circuit is `(G + s C) x = b u`, `y = c^T x`. Candidates for
the natural frequencies are the finite eigenvalues of that matrix pencil,
candidates for the zeros those of the pencil with the input and the output
added: both from the QZ algorithm on the balanced pencils and from the
eigenvalues of the shifted and inverted matrices at shifts spread over the
range found. Each candidate is polished on the circuit's own sparse matrix
by inverse iteration and dropped when no root is where it was, which removes
the eigenvalues at infinity that rounding makes finite. What a root is in
this transfer function is then read from the transfer function itself: the
number of turns of its phase around a small circle about the root is the
number of zeros less the number of poles inside (the argument principle),
which gives a repeated root its multiplicity and drops what cancels. The
zeros at the origin are counted the same way on a circle inside the smallest
pole. Sizes are relative throughout (a pole at 1 rad/s is found beside
conductances of 1e6 S), and the result is checked before it is returned: the
product over the poles and zeros has to agree with the response of the
circuit at points between the roots, and the analysis stops with a message
when it does not. A pole and a zero closer to each other than 1e-9 of their
size cannot be told apart in double precision and count as cancelled. A root
is as good as the matrix entries it comes from: 1 fF beside 1 uF at one node
is known to seven digits, and so is a pole that it makes. The eigenvalue steps work on dense matrices, so the
analysis is for circuits of up to a few thousand unknowns, and of lumped
elements: a transmission line, lossy or not, or an S-parameter block has no finite set of
poles.

## S-parameters

`ckt.sparameters(ports, sweep, points, fstart, fstop, z0=50)` gives the
scattering parameters of the circuit seen from its ports at the operating
point: each port is a node (against ground) or a pair of nodes, and every
port has the reference resistance `z0`. Each port is terminated in `z0` and
driven in turn; the result is `SParameters`, with `sp.s[k, i, j]`, entries
by name and a Touchstone writer:

```python
import electronsim as es

# third-order Butterworth low-pass, 1 GHz, 50 ohm
ckt = es.Circuit("""
C1 a 0 3.1831p
L1 a b 15.9155n
C2 b 0 3.1831p
""")
sp = ckt.sparameters(["a", "b"], "lin", 40, 0.1e9, 4e9)
k = abs(sp.frequency - 1e9).argmin()
print(round(float(abs(sp["s21"][k]) ** 2), 3))    # half the power at the cut-off
```

```text
0.5
```

A netlist names its ports itself: a voltage source written with
`portnum N [z0 R]` is an RF port, a source behind its reference resistance
(50 ohm unless `z0` says otherwise) in every analysis, and `.sp` gives the
S-parameters between the ports, each referred to its own `z0`:

```spice
amplifier between two 50 ohm ports
V1 in 0 dc 1 portnum 1
V2 out 0 dc 0 portnum 2
...
.sp dec 20 10meg 10g
```

`ckt.sparameters(None, sweep, points, fstart, fstop)` runs the same analysis
from Python. The table of the analysis has the signals `s11`, `s21`, ...;
with `--out` the command line also writes a Touchstone file when the ports
share one reference resistance.

### Noise parameters of a two-port

`.sp dec|oct|lin points fstart fstop 1` (the flag of ngspice), or
`ckt.sparameters(..., noise=True)`, also gives the noise parameters of a
two-port, port 1 its input: `nf`, the noise figure from a source of the
resistance `z0` (dB); `nfmin`, the one from the best source (dB); `sopt`, the
reflection coefficient of that source by the `z0` of port 1; and `rn`, the
equivalent noise resistance (ohm). A netlist with another number of ports gets its
S-parameters alone and a warning.

```python
import electronsim as es

# a 6 dB pad ahead of a transistor stage: the noise figure rises by 6 dB
stage = """
Vb b0 0 0.78
Rb b0 b 2k
Q1 c b 0 0 qn
Vc c0 0 3
Lc c0 c 5n
.model qn npn is=1e-16 bf=120 rb=20 cje=0.3p cjc=0.1p tf=5p
"""
pad = "R1 in m 16.61\nR2 m x 16.61\nR3 m 0 66.93\n"
alone = es.Circuit(stage + "C1 x b 100p\n").sparameters(["x", "c"], "lin", 1, 2e9, 2e9, noise=True)
padded = es.Circuit(stage + pad + "C1 x b 100p\n").sparameters(["in", "c"], "lin", 1, 2e9, 2e9, noise=True)
print(f"{alone['nf'][0]:.2f} dB (best source {alone['nfmin'][0]:.2f} dB), {padded['nf'][0]:.2f} dB")
```

```text
2.94 dB (best source 1.96 dB), 8.94 dB
```

Every noise source of the circuit counts, flicker noise included (ngspice
45.2 leaves flicker noise out of its `.sp`), except the reference resistances
of the ports. The source that the figures are relative to is at the
temperature of the circuit, as in ngspice; the standard noise figure is for a
source at 290 K, `.temp 16.85`. For another temperature of the circuit,
`F290 = 1 + (F - 1) T/290` with `T` the temperature of the circuit in kelvin
(`sp.noise["temperature"]`), and `Rn` scales by the same `T/290`; `sopt` does
not change. The Touchstone file written from the analysis has the noise
parameters after the S-parameters, for a source at 290 K as the format
defines them, and `YLIN` puts the stage with its noise into another circuit.

`sp.write("filter.s2p")` writes the file, `es.SParameters.read(path)` reads
one, and `sp.block(name, nodes, path)` writes it and returns the `YLIN` line
that puts the network in another circuit ([netlists](netlists.md#s-parameter-blocks)).
`es.SParameters(frequency, s, z0)` takes arrays from elsewhere, for example
the S-parameters a field solver computed.

## Tolerances

`reltol` (0.001), `vntol` (1 uV) and `abstol` (1 pA) bound the Newton
updates, `trtol` (7) scales the accepted time-step error, `gmin` (1e-12 S) is
the conductance across every junction: the SPICE options, with the SPICE
defaults. `chgtol` is read and not used: the smallest charge that counts is
that of `vntol` on the capacitance. In a DC solution `reltol` and `abstol` also bound what the
currents into a node may sum to ([operating point](#operating-point)).
`itl1` (100) and `itl2` (50) are the iterations of an operating point and of
one step of its search or one point of a DC sweep, `itl4` (10) those of a
time step. When they are not enough, the step is taken again with an eighth of
its length, and up to 100 iterations are allowed until the time has passed the
end of the step that failed. A time step also ends when rounding, and
not the iteration, moves the solution by more than its tolerance: a current is
then known to the smallest charge that counts, over the length of the step.

## Periodic steady state

`.pss [period|auto] [osc] [steps=N] [tstab=T] [phase=node] [method=gear|trap]`
finds the periodic state by shooting: Newton's method on the state at the
start of the period, which one period of integration must return to
(Aprille and Trick, Proc. IEEE 60, 1972). The period is integrated as a
transient is: steps chosen by the local error within `reltol`, `vntol` and
`trtol`, a step that does not converge taken again shorter, a time point on
every corner of a source. `steps` is the number of evenly spaced output
samples and the longest step is one output interval; the step control adds
points where the waveform needs them (`meta["points"]` counts them all).
Where it adds none, the orbit is a solution on equal steps: its error falls
as the square of `steps`, and the mean of every capacitor current over the
samples is zero to the rounding error, so mean supply currents balance. A
large `trtol` keeps the equal steps whatever `reltol` asks, for an
extrapolation from two values of `steps`.
The sensitivity of the end state is carried along the same steps. Above 200
unknowns GMRES solves the Newton equations with one linearised sweep per
matrix product.

The orbit is accepted when the Newton update of every unknown is within a
thousandth of the tolerance of a transient step (`reltol` times the largest
value of the unknown over the period, plus `vntol` or `abstol`), the usual
ratio of shooting methods. Where rounding or the step control keeps the
update from falling that far, it is accepted within the tolerance itself.
In either case the end of the period meets its start within that
tolerance (but see relaxation oscillators below). A Newton update is damped by halving; when no step along it
brings the orbit nearer to closing, as when the update of one conduction
mode points into another, the circuit runs on for one period, then two,
then four, as a transient would, and Newton resumes from there. A
free-running circuit runs from one rise of its phase node to the next,
which measures its period on the way. After 50 updates or 256 such
periods the analysis stops with the closure error. Switches with
hysteresis end the period in the state they began it in.

The period is integrated with the two-step backward differentiation
formula (`method=gear`). Its history runs across the start of the period,
where the orbit closes at both points of it, and across the corners of the
sources; where the first step behind a corner misses the tolerance, the
integration starts afresh there with a short backward-Euler step. The
formula damps the ringing the trapezoidal rule leaves on a node
that an ideal switch or diode has just released, which otherwise ends a
period on either side of its true value. Its own damping acts on a
resonator as a loss: with N steps a period a resonance loses (π/2)(2π/N)³
of its amplitude each period, the loss of a quality factor of
2 (N/2π)³ (135 000 at N = 256, 2100 at N = 64), and its frequency is low
by (2π/N)²/3 (200 ppm at N = 256). `method=trap` integrates with the
trapezoidal rule, which adds no loss and lowers the frequency by
(2π/N)²/12 (50 ppm at N = 256). Use it for crystal and other high-Q
oscillators, and refine `steps` for a frequency to parts per million.
It rings on the switch node of a hard-switched converter. The choice is
independent of `.options method`, which applies to `.tran`.

A relaxation oscillator with a comparator that switches within one step is
the hardest case for shooting, since each turn moves with the steps around
it, and with it the end of the period. After 30 updates the orbit of an
oscillator is therefore accepted when its start stands within the
tolerance of a transient step and its period within half an output
interval, whether or not the end meets the start. The accuracy of the
period follows `reltol` as in a transient. If the analysis stops with a
closure error, change `reltol` (1e-4 or below) or keep equal steps with a
large `trtol`.

```python
from electronsim import Circuit

rc = Circuit("V1 in 0 sin(0 1 1k)\nR1 in out 1k\nC1 out 0 100n")
r = rc.pss(steps=512)
print(r.period, 2*abs(r.harmonics("v(out)")[1]))
```

The result gives one period including its endpoint. A driven orbit starts on a whole number of periods: the first multiple of the period at or after `tstab` and the largest source delay, recorded in seconds in `meta["start_time"]`. Its time axis is therefore the time of the netlist less a whole number of periods, and a source edge at 0.3 periods appears at 0.3 periods of the orbit. With `tstab` the shooting starts from the end of a transient of that length, otherwise from the operating point. Fourier coefficients
use the samples before that endpoint and the negative-exponent transform
divided by the sample count. The peak amplitude of an interior positive
bin is twice its magnitude. `meta["mismatch"]` is the maximum closure
error scaled by the boundary signal magnitude with floors of 1 V and
1 mA. Refine `steps`, or tighten `reltol`, to check waveform accuracy
independently of closure.
For driven orbits, shooting includes intermediate source corners. When a switch crosses its control threshold, additional internal steps resolve the transition. A switch with hysteresis changes at the instant its control meets the threshold, and shooting finds that instant along with the orbit: where it depends on the state (a relaxation oscillator, a converter with hysteretic control) the sensitivity of the period includes its motion. The returned waveform and its FFT stay on the requested evenly spaced grid. A time-dependent formula
requires an explicit drive period.

For a free-running oscillator supply a period estimate or a startup duration, `oscillator=True`,
and initial energy using `.ic` or an element's `ic=`. A startup transient
locates rising crossings of the phase node (by default the external node
with the largest swing) through the middle of its swing, and the orbit
starts on the last of them. Where the node jumps through the middle of
its swing (faster than fifty swings per period, a relaxation oscillation),
the orbit starts instead on the level, in tenths of the swing, that the
node rises through most slowly: the end of a period that starts inside a
jump moves across the whole jump for the smallest error of the period.
Newton updates the period together with the start state. The default
startup lasts twenty estimated periods.
Delay lines, Touchstone blocks and bias-dependent Meyer gate capacitances
require history beyond the terminal-charge formulation and raise an error. Set
`capmod=1` on a level-1 MOS model to use its conserved terminal charges.
Meyer remains the default for compatibility with ngspice.

## Periodic AC, transfer and noise

A driven `.pss` supplies the bias for `.pac source sweep points start stop bands`,
`.ptf v(out[,ref]) sweep points start stop bands [k]` and
`.pnoise v(out[,ref]) source sweep points start stop [bands [k]] [time|fourier]`. The input
frequency is the sweep variable. The observed frequency is `f + k*f0`.
The signed sideband indices range from `-bands` to `+bands`. PAC drives
one independent source with unit amplitude. PTF gives the gain from each
independent source. PNoise returns one-sided output and input-referred
densities, squared gain and a contribution for each noise source.

```python
from electronsim import Circuit

ckt = Circuit("""Vrf rf 0 ac 1
Vlo lo 0 pulse(-1 1 0 5p 5p 495p 1n)
Bout out 0 v=v(rf)*v(lo)
.pss auto steps=512""")
pac = ckt.pac("vrf", "lin", 1, 1.01e9, 1.01e9, sidebands=3)
print(abs(pac["v(out)@-1"][0]))  # 10 MHz output
print(ckt.ptf("out", "lin", 1, 1.01e9, 1.01e9, 3, -1)["vrf"])
print(ckt.pnoise("out", "vrf", "lin", 1, 1.01e9, 1.01e9, 3, -1)["onoise"])
```

PAC and PTF solve the periodic envelope on every shooting-orbit sample. PAC, PTF, periodic noise, phase noise and the transient noise moment hold the instants at which a switch with hysteresis (`vh > 0`) changes. They stop with the name of the switch where the signal or the noise would move an instant, that is, where independent voltage sources, or controlled ones that follow them, do not set the control. A switch without hysteresis (`vh = 0`) changes along a smooth step, whose motion they include: use it for the gain of a pulse-width modulator. A cyclic second-order backward difference acts on the linearised charge. The carrier derivative is analytic. The sideband count selects the Fourier coefficients written out and does not truncate the solution: a gain is the same with one sideband requested as with twenty. Where the orbit has internal steps (source corners, switch transitions, points the step control added) the derivative uses the internal step lengths and wraps both charge histories at the seam. Harmonic projection weights each internal sample by its time interval. Direct source controls are evaluated on their waveform, while other controls use crossings estimated from a preliminary orbit. Refine the requested step count to check internal controls and high images. PTF uses the transposed periodic system and reports gain for each independent source.

With no sideband count, PNoise propagates the output sensitivity backwards through
the shooting step factors. A complex boundary condition relates successive periods
by the phase advance at the analysis frequency. At up to 200 MNA unknowns
the solver factors the dense two-history boundary. Above 200 it uses restarted
GMRES, applying the boundary with backward sweeps over the stored real step
factors. Request `method="dense"` or `method="gmres"` on `pnoise`,
`sampled_noise` or `edge_jitter` to compare them. The result records
`boundary` and `unknowns`. On the 64-stage 4.2 K FO4 chain, 1,024 steps and 24
samples per decade give 636.9 fs for the last rising edge over 100 kHz
to 500 MHz (261 unknowns, 97 MiB peak RSS on one CPU).
Run `examples/driven_clock_noise.py --stages 64 --temperature 4.2 --steps 1024`.
A third-order charge-derivative
defect correction reduces Gear discretisation error on steep switching edges.
White sources contribute the cycle mean of their instantaneous density times
squared sensitivity. Flicker amplitude modulates a stationary process. Its FFT
weights that process at each physical frequency up to the orbit grid's Nyquist
limit. Compiled spectra that follow a common power law across bias use the same
transform. The solver checks that law at the lower, geometric-mean and upper
frequencies and evaluates other spectra by direct summation. A folded flicker
singularity at zero frequency requires a physical low-frequency cutoff.

Fourier PNoise transforms the conductance and charge derivatives.
The charge derivative multiplies each harmonic row by its output angular
frequency. Supplying a sideband count selects Fourier PNoise for compatibility.
In Python, pass `method="time", output_band=k` to `pnoise` for output noise at
the selected mixing product using the time-domain adjoint. Refine the orbit
mesh and, for Fourier noise, the sideband count.

In the 1 GHz four-transistor mixer, the time-domain PSP noise figure is
10.248 dB at 300 K. The four induced gate sources together contribute
2.70e−23 V²/Hz of 4.14e−18 V²/Hz. The largest change in an individual
contribution from 2,048 to 8,192 steps is 0.997%. The Fourier calculation of
PSP induced gate noise remains unresolved through 63 sidebands because its
internal conductance switches by many orders of magnitude. The example
checks mesh convergence before reporting a noise figure. On the same
8,192-step grid the calibrated card mixer’s worst contribution at 63 Fourier
sidebands differs from the time solver by 2.07% at 300 K and 2.38% at 4.2 K.
With 127 sidebands the differences fall to 0.032% and 0.543%, respectively.

For a sampled output, `Circuit.sampled_noise(output, phase, sweep, points, fstart, fstop)`
computes the voltage spectrum observed once per period. Phase is a fraction
of a cycle. With `flicker_band=(low, high)`, the time-domain sampled solver
uses the same finite set of flicker poles as the stochastic transient.
Integrate from DC to half the clock frequency to include their full sampled
power. The two corners limit the pole distribution, so the lowest pole still
contributes below its corner.

`Circuit.edge_jitter(output, threshold, sweep, points, fstart, fstop,
edge="rising")` locates the first crossing of that polarity and integrates the
sampled voltage spectrum over the requested frequency interval, up to half the
clock frequency. The two orbit points bracketing the crossing also give its
slope. The metadata contain `rms_jitter` in seconds and `jitter_variances` in
s² per independent source. The variances add. Refine both the orbit and the
frequency integral. In the 100 MHz sampler example, the end-of-hold samples
recover kT/C within 0.01% on the 1 Hz to 50 MHz band. The continuously
observed voltage has power above 50 MHz. Integrating its spectrum to
50 MHz recovers 99.898% of kT/C, and extending to 150 MHz gives 99.966%.
`examples/driven_clock_noise.py` constructs the four-stage
fan-out-of-four buffer, including receiver transistor loads at every stage.
At 1 GHz its final rising edge has 263.2 fs of rms jitter with the kit's PSP
model at 300 K. At 300, 77 and 4.2 K the measurement-transfer cards give
251.8, 211.6 and 147.6 fs. The device-grid selection gives 206.7, 90.3 and 19.3 fs (100 kHz to 500 MHz, 4,096 steps).

## Transient noise

`.trannoise step stop [uic] [seed=N] [tstart=s] [fmin=Hz] [fmax=Hz]`
runs a fixed-step transient. Each independent one-sided white current density
S gives a Gaussian draw of variance S/(2 step). The sampled bandwidth is DC to
1/(2 step). Resolve waveform transitions and the circuit poles that contribute
to the measured noise. A deterministic implicit step from the noisy charge
history predicts the bias. A second implicit solve applies the same noise draw
through every Newton iteration. The first step uses backward Euler, followed
by BDF2. The stop time must be an integer multiple of the step.

For a flicker coefficient K in A², six independent Lorentzian processes per
decade have stationary variances K Δln(fc) and pole frequencies fc spaced
logarithmically between fmin and fmax. The exact sampled OU updates reproduce
K/f well inside that interval. The spectrum rounds off near its ends. The
defaults use the inverse record length for the lowest corner (capped at one
tenth of Nyquist for short records) and Nyquist for the highest. Compiled
sources are checked for white plus 1/f dependence or a single power law
with frequency exponent between zero and two. Pass `source` a list of
device:kind labels to excite a group together. Append `/white` or
`/flicker` to select one component of a mixed generator. Delayed lines
are unsupported.

```python
r = ckt.transient_noise(1e-12, 2e-9, seed=81, fmin=1e5)
b = ckt.noise_ensemble(32, 1e-12, 2e-9, signals=["v(out)"], seed=81)
```

The ensemble uses the CPU batch executor and consecutive generator seeds on a
fixed circuit. Each retained signal has shape (runs, points). Its `failed`
list identifies unsuccessful draws.

`ckt.transient_noise_moment(output, step, stop, fmin=low, reference=node)`
reports the variance of the final differential sample, in V². It starts at
the DC operating point, linearizes each accepted quiet time step and sums
the independent white and coloured innovations backwards from the sample.
Its `white(device:kind)` and `flicker(device:kind)` results include finite
record startup. Pass `seeds` and `source` to get the linearized voltage
perturbation for each corresponding nonlinear noise draw in `meta["samples"]`.
The initial capacitor voltages are deterministic and the initial flicker
states have stationary variance. Set `common_draws=True` in both calls
to keep each selected Gaussian innovation at the same step even if a
density crosses zero in only one of the trajectories. A `/white` or
`/flicker` selection limits which innovations the pair needs to draw. With the same seed,
`antithetic=True` reverses every injected noise current. The pair
then measures the even and odd parts of the nonlinear noise response.

`examples/transient_noise.py` compares ensembles with closed forms and with
the periodic analyses. Each figure is a mean over runs with its standard
error. A resistor on a capacitor holds 0.9937 ± 0.0110 of kT/C at 300, 77
and 4.2 K. A resistor's spectrum is 1.0008 ± 0.0017 of 4kTR between 1 and
80 kHz. A diode's flicker spectrum between 200 Hz and 20 kHz has 0.994 ± 0.009
of its level and a slope of −0.985 ± 0.009. The end-of-hold variance of the
switched capacitor is 0.962 ± 0.045 of the sampled-noise result. For the
clock buffer above, 32 seeded trajectories of 32 periods at 768 steps per period give 206.6 ± 5.3, 92.3 ± 1.8
and 20.1 ± 0.4 fs with the device-grid selection at 300, 77 and 4.2 K. Edge jitter on the same
mesh gives 203.8, 90.2 and 19.2 fs. Eight other seeds at 4.2 K average 19.1 ± 0.2 fs. With the measurement-transfer cards the clock gives 257.8 ± 3.8 fs against 250.6 fs at 300 K (80 runs, 2,048 steps), and 146.6 ± 2.1 fs against 147.9 fs at 4.2 K (48 runs, 1,024 steps).

The `ring` case measures timing error over one to sixteen periods. The
prediction integrates the generator's finite-band spectrum through the
window for that number of periods, shifted to each harmonic of the phase
projection. With 112 independent runs of the measurement-transfer cards,
the one-period measured/predicted variance ratios are 0.986 ± 0.015,
1.008 ± 0.013 and 1.010 ± 0.013 at 300, 77 and 4.2 K. The corresponding
sixteen-period ratios are 1.013 ± 0.072, 0.984 ± 0.044 and 0.998 ± 0.047.
With `--fmax 1e8` and the same 112 runs per temperature, the one-period
ratios are 0.988 ± 0.012, 0.997 ± 0.011 and 0.995 ± 0.012. Each uncertainty
is one standard error across trajectories.

The ring and clock cases start from fixed seeds, so their runs at different
temperatures and with different noise selections share their random numbers:
such rows are repeats of one sample, not independent samples. `--seed` sets
the first seed. With the device-grid selection at 77 K and `--fmax 1e8`,
3,584 runs on eight other seed ranges (`--seed 100303`, `200303`, ... `800303`
with `--runs 448`) give 0.9992 ± 0.0034 of the prediction after one period
and 0.979 ± 0.014 after sixteen. The example's default seeds give 0.983 ± 0.009
and 0.956 ± 0.036 with 448 runs. The `band` case checks the generator
alone in that band: the flicker current of a diode, averaged over 384 ps,
has 1.007 ± 0.007 of the variance of the modelled spectrum, and the
difference of adjacent windows 1.000 ± 0.002 (32,768 runs).

The kit's PSP model routes correlated drain and gate noise through an internal
current probe. Its compiled Jacobian retains the drain-current derivative,
while its large-signal residual omits that term. The stochastic corrector
uses the Jacobian column about the predicted probe current, including its
charge contribution. In `examples/transient_noise.py psp-probe`, exciting
only `igig` gives 0.977 ± 0.016 and 0.983 ± 0.016 of the ordinary AC drain
and gate current spectra over 50–500 MHz (16 runs, 25 ps). On the PSP ring,
256 trajectories give a one-period measured/predicted variance ratio of
0.9857 ± 0.0096 across the full band and 0.9955 ± 0.0108 with the 100 MHz
flicker cutoff. The PSP clock gives 263.8 ± 3.5 fs against 258.3 fs in
112 runs of 32 periods, with 768 steps per period.

## Oscillator phase noise

Follow a free-running `.pss` with `.phasenoise offset [offset ...]`.
The offsets are in Hz. The Python result gives `l` in dBc/Hz and
`l(device:source)` in linear single-sideband power per Hz. For example,

```python
from electronsim import Circuit

osc = Circuit("""L1 x 0 1n
C1 x 0 1p
R1 x 0 3162.27766
B1 x 0 i=(-1.1*v(x)+0.1333333333*v(x)**3)/3162.27766
.ic v(x)=1
.pss 200p osc steps=4096 phase=x""")
p = osc.phase_noise([1e5, 1e6, 1e7])
print(p["l"], p.meta["white_period_jitter"], p.meta["corner"])
print(p.ppv("v(x)"))  # time advance in seconds per coulomb at each instant
```

The eigenvalues and right modes of the two-history shooting map are
`multipliers` and `modes` in the result metadata. Algebraic and BDF history
modes are included. A reverse sweep through the transposed step factors
propagates the neutral left eigenvector. The simulator scales it once so
the cycle mean of `uᵀ C dx/dt` is one. `normalization_error` reports the
largest deviation around the entire cycle. Refine the mesh to check it.
The full eigendecomposition uses a dense boundary matrix. Above 200 circuit
unknowns the default instead iterates the transposed period map until the
scaled vector changes by less than 1e-10. This requires a stable cycle with a
simple dominant neutral multiplier. It returns that multiplier, the number
of sweeps in `adjoint_periods`, and an empty right-mode list. Select either
method explicitly with `.phasenoise 100k 1meg iterative` or Python
`phase_noise(offsets, method="dense")`.

For a one-sided white current density S the phase projection contributes
the cycle mean of `S (u_p-u_n)²` to the PSD of timing-error rate. For each
1/f source the solver takes the Fourier coefficients `a[k]` of the signed
amplitude `sqrt(K) (u_p-u_n)` over one cycle. At offset f its contribution
is the sum of `|a[k]|² / |f + k f0|` over the resolved positive and
negative harmonics, including zero. Compiled sources use the same projection
after a white-plus-1/f check at 1, 10 and 100 Hz. Near the carrier the
zero harmonic gives the 1/f³ region. The other harmonics add
`sum(|a[k]|² / |k f0|)` to the effective white floor W. At offsets
comparable to f0 the two translated frequencies are retained separately.
An offset exactly at a nonzero folded 1/f pole requires a finite-band
source model and raises an error.

The SSB spectrum is half the timing-rate PSD times `(f0/f)²`. Its
asymptotic corner is the sum of `|a[0]|²` divided by W. White period
jitter is `sqrt(T W/2)` and angular phase diffusion is `(2π f0)² W/4`
under the convention Var[φ(t)] = 2Dt. In the result metadata,
`projected_white` contains the white-source term alone.
`flicker_harmonics[k]` sums projected power across sources and both
signs of harmonic k. These coefficients also allow integration over a
specified source bandwidth, as in the seeded ring example.
[Demir, Mehrotra and Roychowdhury (2000)](https://doi.org/10.1109/81.847872),
[Demir (2002)](https://doi.org/10.1109/TCSI.2002.805707)

For a sinusoidal parallel tank with peak voltage A, phase is the polar
angle of voltage and scaled inductor current. Injecting charge dq changes
voltage by dq/C and angle by −sin(θ) dq/(CA). Squaring and averaging gives
1/(2C²A²). Multiplying by 4kT/R, dividing by the squared angular offset
and taking half the one-sided phase PSD gives kT/(RC²A²Δω²).

The LC example uses a winding resistivity ratio ρ(300 K)/ρ(4.2 K) of 5,
with linear interpolation of resistivity at 77 K. Using the skin-effect
dependence Rseries ∝ √ρ gives unloaded Q of 20, 31.7 and 44.7. This is
a winding-loss scenario for the 5 GHz tank. Patra et al. measured a
fivefold change of low-frequency winding resistance in a different stack,
with square-root loss scaling above 10 GHz. [Patra et al., Fig. 4](https://doi.org/10.1109/JEDS.2020.2986722)

`examples/oscillator_phase_noise.py` gives these single-sideband levels for the
SG13G2 LC and five-stage ring oscillators, with 8,192 and 32,768 steps.

| Oscillator | Noise | K | L at 100 kHz / 1 MHz / 10 MHz (dBc/Hz) | Corner (kHz) | White period jitter (fs) | 1 MHz resistor / channel / flicker (%) |
|---|---|---:|---|---:|---:|---|
| lc | grid | 300 | -100.09 / -120.21 / -140.22 | 3.01 | 2.784 | 54.16 / 45.40 / 0.44 |
| ring | grid | 300 | -46.84 / -76.72 / -105.68 | 3.22e+04 | 252.644 | 0.00 / 2.85 / 97.14 |
| lc | grid | 77 | -108.76 / -131.29 / -151.65 | 96.4 | 0.745 | 51.04 / 40.04 / 8.92 |
| ring | grid | 77 | -49.66 / -79.56 / -108.73 | 4.14e+04 | 112.211 | 0.00 / 2.23 / 97.77 |
| lc | grid | 4.2 | -123.11 / -147.15 / -167.87 | 206 | 0.115 | 42.01 / 40.83 / 17.15 |
| ring | grid | 4.2 | -61.16 / -91.06 / -120.17 | 3.84e+04 | 24.647 | 0.00 / 2.43 / 97.57 |
| lc | measured | 300 | -100.15 / -120.26 / -140.27 | 3.05 | 2.766 | 54.87 / 44.69 / 0.44 |
| ring | measured | 300 | -46.83 / -76.64 / -105.05 | 1.94e+04 | 325.483 | 0.00 / 4.75 / 95.25 |
| lc | measured | 77 | -103.96 / -128.05 / -148.78 | 210 | 1.030 | 24.18 / 58.19 / 17.63 |
| ring | measured | 77 | -49.33 / -78.76 / -105.28 | 6.33e+03 | 296.094 | 0.00 / 13.52 / 86.48 |
| lc | measured | 4.2 | -105.80 / -133.70 / -156.85 | 1.34e+03 | 0.387 | 1.90 / 40.40 / 57.70 |
| ring | measured | 4.2 | -49.29 / -78.85 / -105.91 | 8.3e+03 | 207.060 | 0.00 / 10.65 / 89.35 |

Use `--model card` for the measurement transfer and `--model grid` for the
device calculation. The 300 K PSP reference gives −100.00 / −120.09 /
−140.09 dBc/Hz (LC) and −47.66 / −77.48 / −106.00 dBc/Hz (ring).

At 10 MHz and 100 kHz, cooling improves the measured-description LC by
16.58 and 5.66 dB. The grid gives 27.66 and 23.02 dB. Gong et al. report about 11 and
3.7 dB improvement in normalized phase noise for their calibrated 40 nm LC
at the respective offsets.
At 4.2 K the transferred flicker contribution carries 58% of the 1 MHz
LC spectrum. The modeled winding loss and transistor shot suppression
still come from different technologies. The five-stage ring improves
by 0.85 and 2.45 dB with the transfer and 14.49 and 14.32 dB on
the grid. [Gong et al., Fig. 15 and Sec. V](https://doi.org/10.1109/TCSI.2022.3199997)

Take the predicted improvement as an upper limit. No measurement of a
comparable oscillator confirms it. At 10 MHz it is about 5 dB above that of
Gong et al. with the measured description, and more than 15 dB with the grid. Thermal noise alone would give about 18 dB, or 22 dB with the
higher tank Q. The earlier cold oscillators with short-channel pairs that
they cite reached at most 12 dB, and they assign the difference to shot
noise, with a Fano factor of 0.5 for their 40 nm pair. The card takes its
factors from nMOS transistors of 180 and 120 nm, 0.25 to 0.49 at 4 K and
0.2 to 0.8 V drain, and uses them for a 130 nm device of another technology.
The channel noise of the grid is thermal. Budget a cold oscillator with no
more than the measured 11 to 12 dB far from the carrier until there is a noise
measurement of the transistor in use at its temperature. [Gong et al., Sec. III and V](https://doi.org/10.1109/TCSI.2022.3199997)

The device-grid 101-stage ring (`ring --model grid --stages 101
--steps 16384`) took 168 s on one thread and 0.97 GB with the iterated phase
vector. Its normalization error was 8.5e-5 at 16,384 steps.

## Harmonic balance

`.hb f1 order1 [f2 order2] [guard=N] [tstab=T]` solves a driven circuit in the Fourier domain. Frequencies are in Hz. For each tone the result includes signed indices from minus to plus the given order. The frequency of a two-tone line is `k1*f1 + k2*f2`. The indices identify distinct mixing products even when their physical frequencies coincide. A source belongs to the tone it is a harmonic of: the tone it matches to rounding, or else the only one it is within 1e-9 of. Two tones may therefore be a hertz apart at gigahertz; a source that is within 1e-9 of both and equal to neither is refused. To obtain the physical spectrum of commensurate tones with the given initial phases, sum coefficients at coincident frequencies.

```python
from electronsim import Circuit

mixer = Circuit("""V1 a 0 sin(0 .04 100meg)
V2 x a sin(0 .03 110meg)
B1 out 0 i=.001*v(x)+.05*v(x)**3
R1 out 0 1k""")
r = mixer.hb([100e6, 110e6], [4, 4])
print(2*abs(r.coefficient("v(out)", 2, -1)))  # peak volts at 90 MHz
```

The unknowns are the harmonics of the MNA voltages and currents. The solver evaluates static currents, charges and their Jacobians on a uniform phase grid. FFTs give the residual `F[k] + j*2π*f[k]*Q[k]`. Newton uses matrix-free GMRES with a sparse factor of the mean conductance and charge Jacobians at each harmonic. Where a conductance changes by orders of magnitude within the cycle (a switch into a reactance, an amplifier far into compression) the mean no longer represents the circuit and GMRES stalls; the Newton equations are then solved directly, for up to 12 000 real unknowns (grid points times MNA unknowns), at a cost that grows with the cube of that number. The balance is solved when the preconditioned residual is below 10⁻¹³, or, where rounding keeps it above that, when the Newton update of every unknown is within a thousandth of `reltol` times its swing plus `vntol` or `abstol`. A solution that is not finite is refused. A delay line uses its exact propagation phase and a Touchstone multiport uses its ordinary AC stamp at the signed harmonic frequency. Bias-dependent Meyer gate capacitances require a history-dependent charge law and raise an error. A two-tone time-dependent behavioural drive needs separate source phases, which can be supplied using independent sources at the two tones.

Harmonic balance finds the periodic solution nearest its start, and starts from the operating point. A circuit that oscillates on its own and is locked to its drive (an injection-locked oscillator or divider) has two periodic solutions: the locked oscillation, and the forced response about the rest point with no oscillation, which is unstable. The start from the operating point finds the second. With `tstab=T` a one-tone analysis starts instead from the last period of a transient of that length (rounded up to whole periods, with steps of at most 1/256 of a period), and finds the state the circuit has settled in when `T` is long enough for the oscillation to build up and lock. Stability is not checked in either case; a transient shows it.

Coefficients use the same Fourier convention as shooting. A single positive-frequency coefficient and its complex conjugate form a real sinusoid with peak amplitude twice the coefficient magnitude. `guard` adds solved orders along each axis beyond the requested output range. For example, `.hb 1k 25 guard=102` solves orders −127 through +127 and reports −25 through +25. Increase the internal order until the output lines of interest converge, especially with sharp diode current pulses. `meta["mismatch"]` measures the largest preconditioned residual coefficient scaled by 1 V or 1 mA. The example compares with a second-order-extrapolated shooting reference. Its single-mesh checks (`--direct`) reach relative complex errors of 8.37×10⁻⁷ through order 25 for the rectifier and 4.82×10⁻⁷ through order five for the amplifier. The direct rectifier benchmark shifts the voltage reference by 0.75 V to resolve its nanovolt lines. [Runnable comparisons](../../examples/harmonic_balance.py)
