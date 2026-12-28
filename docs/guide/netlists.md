# Netlists

electronsim reads the SPICE netlist format. Names are case-insensitive.
Node `0` (or `gnd`) is ground. A line that starts with `+` continues the
line before it, and a line that ends with two backslashes goes on in the
next one. `*` in the first column makes a line a comment (so does `$`
there). A comment at the end of a line starts with `;`, with `//`, with `$`
after a blank or a comma, or with `$` directly after a number
(`1k$comment`); the `$X=.. $Y=..` annotations a layout extractor writes
after an element are comments.

## Numbers and expressions

Numbers take the SPICE suffixes `t g meg k m u n p f a` and `mil`; letters
after the suffix are ignored (`10pF`, `5V`). The exponent is written with
`e` or with `d` (`1d3`), and the micro sign stands for `u` (`1µ`). Two
forms are read as HSPICE reads them, with a warning, because ngspice reads
another value: `x` is mega (`1.5x` is 1.5e6; ngspice reads 1.5), and `amps`
is a unit (`20amps` is 20; ngspice reads the `a` as atto). A number with the
letter `a` alone is atto, as in ngspice and HSPICE (`5A` is 5e-18), with a
warning, because Xyce reads 5 amperes.

An expression goes in braces or quotes and may use parameters, the
functions of `.func` lines, `+ - * / % \ ** ^`, the comparisons
`== != <> < <= > >=`, `&& || !`, `? :`, and the functions `abs sqr sqrt exp ln
log log10 sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh
pow pwr pwrs min max floor ceil int nint sgn sign u uramp db limit if
ternary_fcn def`, with the constants `pi` and `e`.
`temper` is the circuit temperature in degrees C, the one that `.temp` or
`.options temp=` sets anywhere in the file (27 without them), as in ngspice
and HSPICE: a model card of a foundry kit may write
`tf='2.08e-13*((temper+273)/300)**0.7'`. A `.param temper=..` does not
replace it (the netlist gets a warning).

Expressions are evaluated as ngspice evaluates them. Operators of equal
precedence go from the left, powers too: `2**3**2` is 64. `\` is the
integer division (`7\2` is 3), `log` the natural logarithm, and `nint`
rounds a half to the even number. `x ** y` is the power of the signed `x`
when `y` is a whole number and `|x| ** y` otherwise (ngspice takes `|x|`
in both cases, so `(-2)**3` is -8 here and 8 there); `pow(x, y)` is the
power function of the C library and `pwr(x, y)` is `|x| ** y` (in the
formula of a source it has the sign of `x`: ngspice has both). Three
functions are HSPICE's: `sign(x, y)` is `|x|` with the sign of `y`, `db(x)`
is 20 log10 `|x|` with the sign of `x`, and `def(name)` is 1 when a
parameter of that name is defined. Where HSPICE gives a function another
meaning than ngspice (`pow` with a fractional exponent, the square root and
the logarithms of a negative number), the meaning of ngspice is used.

Braces and quotes inside an expression group as parentheses do: with `k` = 3,
`v(1)*{k+1}` is `v(1)*4`. ngspice 45 agrees in a value (`{k*{k+1}}` is 12) but
leaves the braces out in the formula of a source, where it computes
`v(1)*3+1`; the netlist gets a warning where that makes a difference.
Parentheses are read the same way by both.

A value that is not a number (`sqrt(-4)`, a division by zero) is an error
that names the expression and the operation. A parameter may have such a
value as long as nothing uses it.

```text
.param w=2u ratio=2.5
M2 out in vdd vdd pch w={w*ratio} l=0.5u
```

## Elements

| Element | Form |
|---|---|
| Resistor | `Rname n1 n2 value [parameters]`; the value may be a formula of voltages and currents of the circuit (`r = '1k * (1 + 0.1 * v(a, b))'`); or from its geometry and a model: `Rname n1 n2 model l=.. w=..` with `.model name r (rsh=..)` (`res` is PSpice's name of the type, as `cap` for `c`) ([parameters](#resistors-capacitors-and-inductors)) |
| Capacitor | `Cname n1 n2 value [ic=..] [parameters]`, or from its geometry and a model: `Cname n1 n2 model l=.. w=..` with `.model name c (cj=.. cjsw=..)` (area times `cj`, perimeter times `cjsw`) |
| Inductor | `Lname n1 n2 value [ic=..] [parameters]` |
| Coupling | `Kname L1 L2 k` (two inductors, linear: a line that names a core model is refused) |
| Voltage source | `Vname n+ n- [dc] value [ac mag [phase]] [waveform] [portnum N [z0 R]]` (with `portnum`: an RF port, the source behind `z0`) |
| Current source | `Iname n+ n- ... [m=..]` (current flows from n+ through the source to n-) |
| Voltage-controlled voltage source | `Ename n+ n- nc+ nc- gain [min=..] [max=..]` (the output kept between two values; the word `vcvs` may stand before the controlling nodes, as HSPICE writes it) |
| Voltage-controlled current source | `Gname n+ n- nc+ nc- gm [min=..] [max=..]` (also with the word `vccs`) |
| Current-controlled current source | `Fname n+ n- Vname gain` |
| Current-controlled voltage source | `Hname n+ n- Vname r` |
| Diode | `Dname anode cathode model [area] [pj=..] [m=..] [off]` (`pj`: the perimeter of the junction, for the side-wall terms; `off`: the search for the operating point starts with no voltage across it) |
| Bipolar transistor | `Qname c b e [s] model [area] [off]` (`off` as for the diode, for both junctions: it picks the state of a flip-flop) |
| MOSFET | `Mname d g s b model [w=..] [l=..] [ad= as= pd= ps=] [m=..]` |
| JFET, MESFET | `Jname d g s model [area] [m=..]` with `.model name njf\|pjf (...)`, `Zname d g s model [area] [m=..]` with `.model name nmf\|pmf (...)`; [models](../reference/models.md#jfet-model-name-njfpjf-) |
| Switch | `Sname n+ n- nc+ nc- model [on]` (controlled by a voltage), `Wname n+ n- Vname model [on]` (by the current through the voltage source `Vname`); [models](../reference/models.md#switch-model-name-sw-) |
| Source by formula | `Bname n+ n- V = expr`, `I = expr`, or `Q = expr` (a nonlinear charge) |
| Controlled source by formula | `Ename n+ n- value = {expr}` (also `vol =`), `Gname n+ n- value = {expr}` (also `cur =`) |
| Polynomial source | `Ename n+ n- poly(n) nc1+ nc1- ... p0 p1 ...`, the same for `G`; `Fname n+ n- poly(n) V1 ... p0 p1 ...`, the same for `H` |
| Tabulated source | `Ename n+ n- table {expr} = (x1, y1) (x2, y2) ...`, the same for `G` |
| Transmission line | `Tname p1+ p1- p2+ p2- z0=.. td=..` (or `f=.. nl=..`: `nl` wavelengths at `f`) |
| Lossy line | `Oname p1+ p1- p2+ p2- model` with `.model name ltra r=.. l=.. g=.. c=.. len=..`; also `Yname p1+ p1- p2+ p2- model [len=..]` with `.model name txl r=.. l=.. g=.. c=.. length=..` |
| Coupled lines | `Pname in1 .. inN ref1 out1 .. outN ref2 model [len=..]` with `.model name cpl r=.. l=.. g=.. c=.. length=..`, each matrix by its upper triangle |
| S-parameter block | `YLINname p1+ p1- p2+ p2- ... file="network.s2p"` (or a model: `.model name lin tstonefile="..."`) |
| Subcircuit instance | `Xname n1 n2 ... subckt [param=value ...]` |
| Compiled model | `Nname n1 n2 ... model [param=value ...]`: a device of a model whose type is a module of an OSDI library ([compact models](compact-models.md)) |

A `name=value` or a word on an element line that the element does not take
(`T1 ... r=5`, a misspelt `ix=` for `ic=`) is not used, and a warning names
the element, the word and the first line that has it.

Waveforms, with the parameters and the defaults of SPICE:

| Waveform | Left out or zero |
|---|---|
| `pulse(v1 v2 td tr tf pw per np)` | `tr`, `tf`: TSTEP; `pw`, `per`: TSTOP; `np` (the number of pulses): without end |
| `sin(vo va freq td theta phase)` | `freq`: 1/TSTOP |
| `exp(v1 v2 td1 tau1 td2 tau2)` | `tau1`, `tau2`: TSTEP; `td2`: `td1` + TSTEP |
| `pwl(t1 v1 t2 v2 ...) [r=time] [td=delay]` | `r`: the part from that time point to the last one is repeated without end (`r=0`: all of it); `td` delays the whole sequence |
| `sffm(vo va fm mdi fc td phasem phasec)` | `fm`: 5/TSTOP; `mdi`: 90; `fc`: 500/TSTOP |
| `am(vo vmo vma fm fc td phasem phasec)` | `vma`: 1; `fm`: 5/TSTOP; `fc`: 500/TSTOP |

TSTEP and TSTOP are the print step and the end of the transient analysis
that runs, so `pulse(0 1 1n 0 0 5n 10n)` has edges of one print step, as in
ngspice. An edge that is written is kept as written, however short. In the
other analyses (the operating point takes the value at time zero) a pulse
edge that is left out takes 1 fs, a width or a period that is left out has
no end, and a frequency that is left out is zero. `sffm` and `am` are zero
up to their delay. `sffm` takes its frequencies in the order of ngspice, the
modulation third and the carrier fifth; SPICE3, HSPICE, PSpice and Xyce write
them the other way round, so a modulation faster than the carrier gives a
warning. Of HSPICE's forms, `pu` is `pulse`, and `pl(v1 t1 v2 t2
...)` is a piecewise-linear source with each value before its time; `r`
without a value repeats the whole sequence. `trnoise`, `trrandom` and
`external` are not supported and are refused by name (noise in the time
domain is the analysis `.trannoise`).

### Resistors, capacitors and inductors

| Parameter | On | Meaning |
|---|---|---|
| `tc1`, `tc2` | R, C, L | temperature coefficients: the value carries `1 + tc1 dT + tc2 dT^2`, with `dT` the temperature of the element less the nominal temperature |
| `tc=first[, second]` | R | the same two coefficients in one parameter |
| `tce` | R | exponential coefficient (per cent per kelvin): the value carries `1.01^(tce dT)` instead of the polynomial |
| `m` | R, C, L | parallel copies: `r / m`, `c m`, `l / m` |
| `scale` | R, C, L | a factor on the value: `r scale`, `c scale`, `l scale` |
| `temp`, `dtemp` | R, C, L | the element's own temperature (degrees C), or its temperature above the circuit's; the value and the thermal noise of a resistor follow it |
| `noisy=0` (or `noise=0`) | R | a resistor without thermal noise |
| `ac` | R | the resistance in `.ac`, `.noise` and the other small-signal analyses about an operating point; the noise current keeps the density of the resistance of the operating point, as in ngspice |
| `l`, `w` | R, C | length and width for a [resistor model](../reference/models.md#resistor-model-name-r-) or a [capacitor model](../reference/models.md#capacitor-model-name-c-) |

These follow ngspice. A resistor written as a formula takes the same
parameters except `ac`, and makes the thermal noise of the conductance it
has at the operating point, `4 k T / R(v)` (in ngspice such a resistor is
noiseless).

### Optical diode input

```spice
Vlight power 0 100u ac 1
D1 anode cathode detector optical=power wavelength_nm=650
.model detector d (is=2p cjo=3p wavelength_nm=450:650:850 responsivity=.19:.41:.53)
```

One volt on the unloaded optical node represents one incident watt over the whole diode. Current flows from cathode to anode with magnitude responsivity times nonnegative optical power. A negative input gives darkness. Use a single `responsivity` in A/W for a broadband source of known effective responsivity. For a spectral table, the instance wavelength selects the linear interpolation in nm. The circuit reports the independent shot source as `photocurrent` and the junction source as `shot` in stationary, periodic, sampled and transient noise. Each time point uses its own light level.

The device simulator exports `bias_v` in increasing anode-to-cathode volts, `idark` in signed amperes and `capacitance` in farads. These curves replace the intrinsic DC and storage laws. The charge is the integral of the interpolated capacitance. A responsivity grid lists wavelengths within each bias row. Outside the bias grid, coefficients hold their endpoint values. Use the extracted bias interval and temperature for predictions. Area scales the electrical curves. The optical input already specifies total incident power. [Device characterisation](device-simulation.md#vertical-photodiodes)

### Formulas

A formula may use node voltages `v(a)` and `v(a, b)`, the currents of
voltage sources and inductors `i(vname)`, `time`, `temper`, `hertz`, the
parameters of `.param` and the functions of `.func`:

```text
.func sq(x) = x*x
B1 out 0 V = 2*v(in) + sq(v(ctl)) + 1k*i(vsense)
B2 a b I = 1m*tanh(3*v(a, b))
B3 n 0 Q = 1p*v(n) + 0.2p*v(n)**3
```

Operators: `+ - * / %`, `\` (integer division), `**` or `^`, comparisons,
`&&`, `||`, `!` and `c ? a : b`; a chain of powers goes from the left, as
everywhere (`2**3**2` is 64). Functions: `abs sqrt exp ln log log10 sin cos
tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh floor ceil int nint
sgn sign u u2 stp uramp eq0 ne0 gt0 lt0 ge0 le0 db pow pwr pwrs min max limit
if table pwl def`. `ln` and `log` are the natural logarithm. `x ** y` with an
integer `y` is the power of the signed `x`. The functions have the values
ngspice gives them in a B source: `eq0(x)` to `le0(x)` compare `x` with zero
(1 or 0), `pwr(x, y)` is `|x| ** y` with the sign of `x` (as `pwrs`), `u(x)`
is 1 above zero, 0 below and 0.5 at zero (`stp` is 0 there), `u2(x)` is `x`
kept between 0 and 1, and `pwl(x, x1, y1, x2, y2, ...)` continues its first
and its last segment outside its points, while `table` with the same arguments
keeps the end values. `sign(x, y)` is `|x|` with the sign of `y`, and `db(x)`
carries the sign of `x`. The derivatives Newton needs are exact (each formula
is differentiated when it is read), and `exp` continues linearly above an
argument of 100 so that a poor iterate cannot overflow.

`tc1 = ` and `tc2 = ` after the formula of a B source multiply its value by
1 + tc1 (T - Tnom) + tc2 (T - Tnom)^2.

`hertz` is the frequency of the point in the small-signal analyses `.ac`,
`.noise`, `.sp` and `.sens ... ac`, and zero at the operating point, in DC
sweeps and in a transient, as in ngspice: `R1 a b r = '100 + 1m*hertz'`. As
there, each frequency has its own operating point, solved with that value,
so a sweep takes longer than without `hertz`. (The noise analysis of
ngspice 45.2 takes the frequency of the point before.) The CPU does these
circuits: a GPU takes a sweep whose matrix is `G + j omega C`. `.pz`, PAC,
PTF, periodic noise and phase noise refuse a formula with `hertz`. A value
that depends on the frequency describes a filter only where its response is
that of a causal circuit; nothing checks this.

`Q = ...` gives the charge of a nonlinear capacitor; the simulator takes its
time derivative. A capacitor may be written the same way, `C1 a b q =
'1p*v(a, b) + 0.2p*v(a, b)**3'`.

A capacitance or an inductance may be a formula too:

```text
C1 a b c = '1p*(1 + 0.2*v(a, b)**2)'
C2 a b c = '1p*(1 + tanh(v(ctl)))'
L1 a b l = '1m/(1 + (i(l1)/10m)**2)'
```

The current of the capacitor is `C dv/dt` and the voltage of the inductor
`L di/dt`, as in ngspice: the formula gives the slope of the charge (of the
flux), not the charge over the voltage.

- A capacitance that depends on its own voltage alone (`v(a, b)`, or `v(a) -
  v(b)`) has a charge, the integral of the formula over the voltage, and the
  simulator integrates that charge in time. No charge is left over when the
  voltage has gone round and come back, whatever the time step. ngspice
  integrates `C(v) dv/dt` itself, which leaves a small direct current in
  proportion to the time step; the two agree as the steps become short. The same
  goes for an inductance that depends on its own current alone (`i(l1)` in
  the line of `l1`) and its flux. The formula needs a finite value at zero
  volts, where the integral starts; otherwise the next item applies.
- A capacitance that depends on anything else (a control voltage, a current,
  the time) has no charge that is a function of the voltages. The current
  that enters one terminal leaves the other at every instant, but a cycle of
  the two voltages can leave a charge behind: `C dv/dt` is not the derivative
  of `C v`, which would add `v dC/dt`. Where the device you describe has a
  charge, give that charge with `q = ` or `Q = `.

`m`, `scale`, `tc1`, `tc2`, `temp` and `dtemp` act as on an element with a
number for its value (as in Xyce; ngspice 45.2 divides the capacitance of a
formula by its temperature factor, where it multiplies that of a number).
Of `m` inductors in parallel each has its share of the current `i(l1)`. `ic
= ` is not used, with a warning.

`ddt(x)` is the derivative of `x` in time: `B1 out 0 V = 1u*ddt(v(in))`. It is
zero at the operating point, and `j omega` times the small signal of `x` in
the small-signal analyses. In a transient it is the second-order backward
difference over the last two steps (the first-order one after a corner of a
source), with the implicit solution of the circuit, so its argument may
depend on what the formula drives. ngspice 45.2 takes the difference one time
point late and gives zero in AC. The error of `x` counts in the choice of the
time step as that of a charge does; a node that a source sets to a formula
with `ddt()`, and a derivative of a derivative, do not, since they jump
wherever a slope does. The derivative appears among the signals as
`i(b1#ddt)`. There is no integral over time in a formula (`idt`, `sdt`):
feed a capacitor of 1 F with a current source, its voltage is the integral.

### Transmission lines

`T` is an ideal (lossless) line: a delay and a characteristic impedance. A
corner of a wave that enters one end, also one at t = 0, gets a time point
where it arrives at the other, so edges stay sharp over many reflections. A
corner that bends the wave by less than a tenth of `reltol` of the largest
one over a time step gets none: late reflections do not cost steps. A time
step much longer than the delay turns the line into a wire.

`O` is a line with losses, as in SPICE: resistance, inductance, conductance
and capacitance per length, and the length (`.model name ltra`; what is left
out is zero). It takes any losses with `l` and `c`, a line without inductance
(`r` and `c`, with or without `g`: an on-chip wire) and one of `r` and `g`
alone; one conductor with `r` and `l` only is refused, as in ngspice. Units
are those of the card: with `len` in metres the others are per metre. `Y`
with a `txl` model is the same line in the notation of ngspice's other model.

The small-signal analyses and the operating point solve the telegraph
equations of the line, `.noise` includes the thermal noise of its losses
(`onoise(o1:thermal)`, at the temperature of the circuit; ngspice has none),
and `.sens` gives the derivatives with respect to `o1_r`, `o1_l`, `o1_g`,
`o1_c` and `o1_len`. In time the line answers with an impulse after its delay
and a tail behind it, which a dozen or more decaying exponentials follow to
1e-6 (a line without inductance to 1e-5); the cost of a time step does not
grow with the time simulated. A wave does not arrive before the delay, the
corners of a wave get time points where they arrive, as on a `T` line, and the resistance at
the end of a transient is the one of the operating point. The time step is
the only setting: the words of the card that steer the convolution of SPICE
(`rel`, `abs`, `compactrel`, `compactabs`, `steplimit`, `mixedinterp`, ...)
are read and have no effect. `ic=` on the line is not used: a transient
starts from the operating point, or with `uic` from a line at rest.

The resistance is the same at all frequencies. That of a cable or of a board
trace with the skin effect grows with the root of the frequency: give such a line as a
Touchstone file.

`P` is a bundle of coupled lines, in ngspice's notation: the conductors at
one end and their reference, the same at the other end, and a `cpl` model
with the matrices per length. Each matrix is given by its upper triangle, row
by row; for a pair with 60 nH/m between the conductors and 15 pF/m from one to
the other:

```spice
P1 a1 a2 0 b1 b2 0 pair
.model pair cpl r=5 0 5 l=300n 60n 300n g=0 0 0 c=120p -15p 120p length=0.3
```

`c` and `g` are Maxwell's matrices, as a field solver writes them: on the
diagonal the sum of everything at a conductor, beside it *minus* what lies
between two conductors. A positive value beside the diagonal gives a warning.
`l` and `c` must be positive definite, and `r` and `g` must not give power;
other matrices are refused. A resistance beside the diagonal of `r` is that
of the common return. The references are used as they are written, and `r` may
be zero (ngspice takes both references as ground and raises small
resistances).

Without losses the bundle is taken apart into its modes, ideal lines of
their own delays. With losses the small-signal analyses and the operating
point solve the matrix equations, and the transient analysis uses one model of
delays and exponentials for all conductors: within a few 1e-5 of the
scattering matrix for up to three conductors, about 1e-4 for twelve. The model
is passive at every frequency. Finding it takes a second or two for eight
conductors, and the cost of a time step grows with the cube of their number.
Every reflection splits a corner between the modes, so in a bundle only those
corners get a time point that the step control would notice at the `reltol`
set. Noise is `onoise(p1:thermal)`; `.sens` has no derivatives with respect
to the matrices.

Poles and zeros, the periodic steady state by shooting and transient noise
refuse a line by name, coupled or not; harmonic balance takes both.

### S-parameter blocks

`YLIN` puts a network given by a Touchstone file (`.s1p`, `.s2p`, ...) in a
circuit: for example the S-parameters of a connector, a filter or a
photonic or MEMS device from a field solver. The small-signal analyses (AC,
noise, S-parameters) use the file itself, with linear interpolation between
its frequencies. The operating point and the transient analysis use a model
fitted to the file: every S-parameter is a sum of delays, each with a
rational function behind it (vector fitting, stable poles). A long channel
needs few poles that way, whatever its length: a wave that enters one end
arrives at the other after the delay, and its corners get time points there
as on a `T` line. A network that is short against its shortest wavelength
has no delays, only the rational function. For a file whose model has delays
the small-signal analyses interpolate, between the frequencies, only what the
model leaves of the file: a straight line between two points of a phase that
turns fast would lose amplitude. Outside the range of the file they use the
model.

`tol=` (default 1e-3) is the largest deviation from any S-parameter at any
frequency of the file that the fit aims for. The number of poles follows from
it: the fit grows until it is within `tol`, or until more poles do not bring
it closer, which is where the noise of a measured file begins. `order=`
limits the states behind one delay of one S-parameter (without it, half the
number of frequencies, and less for files of many hundred points, whose fit
then takes seconds). An order near the number of frequencies follows the
noise of a measured file, and what the model does between the frequencies,
and so in time, is then left to chance. When `tol` is not reached a warning
gives the largest deviation, its S-parameter and frequency, and the
root-mean-square one: that is the accuracy of the operating point and of the
transient.

The model of a passive file is passive at every frequency, also between and
beyond those of the file, so that passive elements around it cannot make it
oscillate. A file with a singular value above 1.001 is that of an active
network; its model is left as fitted, and a warning says that it is not
passive. The operating point uses the model at 0 Hz: give the file a row at
0 Hz when it matters (it is met to 1e-6 or so); otherwise the value is what
the model makes of the lowest frequencies. The periodic steady state
by shooting (`Circuit.pss`) and poles and zeros refuse the block by name;
harmonic balance takes it.

A file of a two-port may give noise parameters after its S-parameters, as the
measured files of transistors do: rows of the frequency, the minimum noise
figure (dB), the magnitude and angle of the best source reflection
coefficient, and the noise resistance over the reference resistance. `.noise`
and the noise parameters of `.sp` then have the noise of the block, as the
contribution `onoise(ylin1:noise)`: the correlated voltage and current source
at its input that give those noise figures for a source at 290 K, whatever
the temperature of the circuit. Between the frequencies their powers and
correlation are interpolated linearly; outside, the first or last point
holds. A block without noise parameters adds no noise, not even the thermal
noise of a lossy network, and transient noise has none of a block in either
case.

## Models and subcircuits

```text
.model nch nmos (vto=0.7 kp=110u lambda=0.04 tox=14n)
.subckt inverter in out vdd params: wn=2u wp=5u
M1 out in 0 0 nch w={wn} l=0.5u
M2 out in vdd vdd pch w={wp} l=0.5u
.ends
X1 a b vdd inverter wp=8u
```

Model types: `d`, `npn`, `pnp`, `nmos`, `pmos`, `cryoekv`, `sw`, `c`
([parameters](../reference/models.md)), and the modules of loaded OSDI
libraries ([compact models](compact-models.md)). Subcircuits nest, take parameters
with defaults, and may hold their own `.param` lines; a value given on the
instance line stands over a `.param` of that name in the body, which is how
process kits declare the parameters of their devices. The devices of an
instance are named `x1.m1`, its internal nodes `x1.node`.

A `.model` or a `.subckt` written inside a subcircuit is local to it: it is
used inside that subcircuit (and the subcircuits defined in it) and
nowhere else, and it stands over a definition of the same name outside.
The expressions of a model card are evaluated where the card is written: a
model of the netlist keeps its values when it is used in a subcircuit that
has a parameter of the same name as one in the card.

A MOSFET model may be given in bins, cards named `name.1`, `name.2`, ...
with `lmin`, `lmax`, `wmin` and `wmax`: an instance of `name` takes the
first card whose ranges hold its length and width (min <= value < max). A
card of a level that is not built in is refused with a message that names
the level, before anything is said about its other parameters.

`l` and `w` on the card of a MOSFET (levels 1 to 3) are the length and the
width of a transistor whose line does not give them; without either they are
100 µm. `.options scale` applies to the sizes on the element line only.

A name is defined once. Two elements of one name are an error (the name
of an element is its identity in the results). Of two `.model` cards or two
`.subckt` definitions of one name in the same place, the first is used, as
in ngspice, and a warning names the lines of both.

`m=` on an instance line is that many instances in parallel: every element
of the subcircuit is taken `m` times (times its own `m`), and the `m` of
nested instances multiply. This holds for resistors, capacitors, inductors,
diodes, transistors, switches, transmission lines, compiled models, current
sources and the controlled sources `G` and `F`, also those given by a
formula, a polynomial or a table. A subcircuit that declares a parameter `m`
of its own (on its `.subckt` line or in a `.param` line) gets the value as
that parameter instead, and uses it as it is written to. Two things are
refused inside an instance with `m`: a formula that uses the current
`i(...)` of an element of the same instance, and an S-parameter block.

A cryogenic MOSFET accepts `Mname d g s b model [w=..] [l=..] [m=..]`.
Use `.model cold CRYOEKV file="card.json"` to load an extracted card relative to the netlist base directory. A declaration such as `.model cold CRYOEKV (polarity=p vth0=0.45 length_um=0.25)` takes hand-written values. Numeric parameters can use expressions. Fields on the model line override the JSON values. [EKV parameters and dimensions](../reference/models.md#cryogenic-charge-based-mosfet)

The parameters of a model card are written `name=value` or, as SPICE2 wrote
them, `name value` (`.model q1 npn bf 20 rb 100`), with or without the
parentheses around the list.

In `.param`, `.subckt` and `.model` lines a value may be an expression
without quotes or braces as long as it has no blank outside parentheses:
`.param a=(b>0)*max(c,d) rz=rzspec/w-(postsim>0)*rqrc/w`. Files that are
not UTF-8 are read as Latin-1. A Ctrl-Z at the end of a file (DOS) is
skipped.

`temper` in an expression is the circuit temperature in degrees C, and so is
`temp`, the name Xyce, HSPICE and LTspice give it, unless the netlist defines
a parameter `temp`: `R1 a b 1k tc1=1m temp={temp+10}`.

## Directives

| Directive | Meaning |
|---|---|
| `.param name=value ...` (also `.parameter`, `.parameters`, and `.global_param` of Xyce) | parameters, in any order |
| `.func name(a, b) = expression` | a function for every expression of the block it is written in (the netlist, or a subcircuit) and of the subcircuits defined there; it stands before a built-in function of the same name. HSPICE's form `.param name(a, b) = 'expression'` is read too |
| `.include file` (also `.inc`, `.incl`), `.lib file section` | another file, or one section of a library; a file name with blanks goes in quotes |
| `.if (expression)`, `.elseif (expression)`, `.else`, `.endif` | lines kept or left out by the value of parameters, also inside a subcircuit (where the parameters of the instance decide); a single `=` compares too |
| `.osdi file` | load a library of compact models compiled from Verilog-A ([compact models](compact-models.md)) |
| `.global node ...` | nodes shared by all subcircuits |
| `.temp celsius ...`, `.options key=value ...` (also `.option`, `.opt`, `.opts`) | the circuit temperature (several: [steps](#steps)); `gmin reltol abstol vntol trtol itl1 itl2 itl4 gminsteps srcsteps tnom`, `solver`, and `scale` |
| `.ic v(node)=value ...`, `.nodeset v(node)=value ...` | initial conditions of a transient (held in its operating point, or with `uic` the voltages its capacitances start from); nodes held in a first pass of the operating point, to choose among several |
| `.op`, `.dc`, `.ac`, `.tran`, `.noise`, `.tf`, `.sens`, `.pz`, `.sp` | [analyses](analyses.md) |
| `.measure` (also `.meas`), `.four` | [numbers taken from the results](#measurements) |
| `.step` | [the analyses once for every value](#steps) of a parameter, the temperature, an element or a model |
| `.save v(node) i(source) ...` | what a transient (`.tran`, `ckt.tran`) keeps, instead of every signal at every time point: the memory of a large netlist and the size of its `tran.csv` follow from it. `v(a,b)` keeps both nodes, a name alone is a node, `v1#branch` is `i(v1)`; `.save all` keeps everything. A quantity that is no unknown of the circuit (`@m1[id]`, the current of a resistor) gives a warning. The other analyses keep every signal, and `.measure` and `.four` see every signal they name |
| `.print`, `.plot`, `.probe` | accepted; every signal is kept |
| `.end` | end of the netlist |

The lines of a netlist stand in any order: a `.ic`, `.nodeset`, `.noise`,
`.tf` or `.pz` line may come before the elements whose nodes it names, and
an option holds for the whole netlist wherever it is written.

`.options scale=1u` is the unit of the lengths on element lines, as in
HSPICE and ngspice: with it `M1 ... w=10 l=1` is a transistor of 10 um by
1 um. It applies to `w`, `l`, `pd` and `ps` of a MOSFET, with its square to
`ad` and `as`, and to `w` and `l` of a capacitor given by its geometry. The
lengths of a model card (`ld`) are not scaled. An option that is not used
gives a warning with its line.

Lines that electronsim does not act on (`.control` blocks besides their
`pre_osdi` lines, a `.step` over a `.data` table) are skipped with a
warning: `ckt.warnings` lists them, and after a run what the analyses had
to say of their solutions ([operating point](analyses.md#operating-point)).

`.options solver=` names the factorisation of the circuit matrix: `auto`
(the default) records the pivoting once and replays it, and gives a matrix
whose elimination is long (a mesh: a power grid, extracted interconnect) to
faer's supernodal LU; `program` and `supernodal` ask for one of the two;
`general` is faer's LU with pivoting at every factorisation, for a circuit
whose recorded pivots keep failing. The results agree to rounding; the
solutions of the small-signal analyses are refined once with any of them
([the linear solver](../features.md)).

The lines of an included file stand in the place of the `.include` line: a
file of `+` lines continues the statement written before the `.include`,
and a `.end` line in an included file (a model file that was written as a
whole netlist) ends nothing. A `.lib` call for a section the file does not
have is an error that lists the file's sections.

## Steps

`.step` runs the analyses of the netlist once for every value of something
in it, and so does a `.temp` line with several temperatures. The forms are
those of LTspice, PSpice and Xyce (ngspice has no `.step`):

| Line | Values |
|---|---|
| `.step [param] name start stop increment` | from `start` to `stop`; the last value is the last one that does not pass `stop`. The increment may be written without its sign when the values go down |
| `.step dec [param] name start stop points`, `.step oct ...` | that many per decade or octave |
| `.step [param] name list value ...` | those |
| `.temp value value ...` | the temperatures, in degrees C, as `.step temp list ...` |

`name` is a parameter, `temp` (the circuit temperature), an element or a
model:

| Name | What is stepped |
|---|---|
| `r1`, `c1`, `l1` | the value of the element |
| `v1`, `i1` | the DC value of the source. Its other values (an amplitude, a frequency) can be stepped as parameters |
| `m1:w`, `r1:tc1`, `x1:gain` | a parameter on the line of the element or subcircuit instance |
| `d1n4148:is`, or `d d1n4148(is)` with the type of the model before it | a parameter of a `.model` card of the netlist |

An element in a subcircuit is `x1.r1` (or `x1:r1`). A parameter after
`param` needs no `.param` line; the first value then stands for it outside
the steps.

Several lines give every combination, the first line running fastest, as in
Xyce. Everything that depends on a value follows it, because the netlist is
read again for each: other parameters, `.if` blocks, the measurements.

`ckt.run()` returns the results one step after the other, and `result.step`
says which values one belongs to:

```python
ckt = es.Circuit("""
.param r=1k
V1 in 0 pulse(0 1 0 1n 1n 1 2)
R1 in out {r}
C1 out 0 100n
.tran 1u 2m
.measure tran t50 WHEN v(out)=0.5
.step param r list 1k 2k 4k
""")
for res in ckt.run():
    print(res.step["r"], res.measures["t50"])   # 1000.0 6.93e-05, 2000.0 0.000138..., 4000.0 0.000277...
```

The steps are those of `run()` and of the command line. A method that asks
for one analysis, `ckt.op()` or `ckt.tran(...)`, and a Monte Carlo batch run
it once, with the values that the netlist has outside its steps: those of
its `.param` lines, and the first temperature of a `.temp` line. A step that
fails ends the run with an error that names its values. The steps run in
parallel on the processors of the machine (one after the other with
`--device`).

A sweep of the temperature inside one analysis, where each point starts from
the one before, is `.dc temp start stop step`
([DC sweep](analyses.md#dc-sweep)).

## Measurements

`.measure` takes numbers from the results of an analysis, `.four` the
harmonics of a transient. They are evaluated after every analysis of their
kind, whether the netlist's own line or a method of `Circuit` asked for it:

```python
ckt = es.Circuit("""
V1 in 0 pulse(0 1 0.1m 1n 1n 1.5m 4m)
R1 in out 1k
C1 out 0 100n
.measure tran trise TRIG v(out) VAL=0.1 RISE=1 TARG v(out) VAL=0.9 RISE=1
.measure tran late WHEN v(out)=2
""")
res = ckt.tran(1e-6, 3e-3, tmax=1e-6)
print(res.measures)       # {'trise': 0.0002197..., 'late': nan}
print(ckt.warnings)       # line 6: the measurement late failed: v(out) does not cross 2
```

`res.measures` is a dictionary, name to value, and `res.four` one of the
signals of `.four` to a `Fourier` object with `frequency`, `magnitude`,
`phase`, `normalized_magnitude`, `normalized_phase` and `thd`. The command
line prints them after the analysis and, with `--out`, writes
`tran.measure.csv` and `tran.four.csv` beside `tran.csv`.

The forms are those of the ngspice manual:

| Line | Value |
|---|---|
| `.measure tran name TRIG v(a) VAL=x RISE=n TARG v(b) VAL=y FALL=n` | the distance from the first event to the second; `AT=x` stands for an event |
| `.measure tran name WHEN v(a)=x RISE=n`, `WHEN v(a)=v(b)` | where it happens |
| `.measure tran name FIND v(c) WHEN v(a)=x`, `FIND v(c) AT=x` | the value of a signal there |
| `.measure tran name DERIV v(c) WHEN v(a)=x`, `DERIV v(c) AT=x` | its slope there, of the parabola through the three points around it |
| `.measure tran name AVG v(a) FROM=x TO=y` | also `RMS`, `INTEG`, `MIN`, `MAX`, `PP` (peak to peak), `MIN_AT`, `MAX_AT` (where the extreme is) |
| `.measure tran name param='expression'` | an expression of parameters and of other measurements |

The analysis is `tran`, `ac`, `dc`, `noise` or `sp`; without one the
measurement is taken in each of these. Events are counted with `RISE=`,
`FALL=` or `CROSS=` (either way), a number or `LAST`; without a count the
first crossing is taken. `FROM=`, `TO=` and, in a transient, `TD=` limit the
search. A number may be an expression in quotes and use the name of another
measurement, wherever that stands. In place of a signal an expression may be written, in
`par('...')`, in quotes, or as it is (`MAX v(a)*v(b)`); the names of the
sweep (`time`, `frequency`, the swept source) are signals too.

A signal is taken as straight lines between the points of the analysis, and
a window is cut exactly at its ends. (The average, the minimum and the
maximum of ngspice 45.2 go from point to point, so its averages differ by up
to one time step.) `INTEG` and `RMS` use Simpson's rule where the points are
evenly spaced and the trapezoidal rule elsewhere, as ngspice does. A signal
that starts at the value of a crossing counts as above it. When two sources
are swept, the events of the inner sweeps are counted on from one to the next.

In an AC or S-parameter analysis `vm(a)`, `vdb(a)`, `vp(a)`, `vr(a)` and
`vi(a)` are the magnitude, the magnitude in decibels, the phase in radians
(as in ngspice; other simulators use degrees), the real and the imaginary
part, and `im(v1)` and `sdb(2,1)` those of a current and of an S-parameter. `v(a)` alone is its real part, as in
ngspice, with a warning; in an expression the part has to be named.

A measurement that finds nothing to measure (no such crossing, a window
outside the sweep, a signal that does not exist) has no value: it is NaN in
Python, `null` in the JSON document and `failed` on the command line, and a
warning says why. `ERR` measurements and the optimiser's `goal=` are not
computed.

`.four 1k v(a) v(b)` interpolates the last period of the transient onto 200
equally spaced times and gives the mean and nine harmonics: peak
magnitudes, phases in degrees referred to a sine, and the total harmonic
distortion in percent, as ngspice's `.four`. An output may be an expression,
`name=par('v(a)-v(b)')`.

## Netlists written for Xyce

A netlist is read with the meanings of SPICE and ngspice. Three lines of a
Xyce netlist have another meaning there:

| Line | Here, and in ngspice | In Xyce | Write |
|---|---|---|---|
| `I1 0 1 5A`, `R2 2 0 1a` | 5e-18 A, 1e-18 ohm (`a` is atto), with a warning | 5 A, 1 ohm | `5`, `1` |
| `B1 4 0 V={log(v(2))}` | the natural logarithm | the logarithm to base 10 | `ln` or `log10` |
| `C1 1 0 40u ic=1` without `uic` | not used: the operating point decides | held in the operating point | `.tran ... uic` |

`.incl` is `.include`, as in both.

## Netlists written for Spectre

The Spectre netlist language is not read. A line of it (`simulator
lang=spectre`, `parameters rtop=1k`, `R1 (in out) resistor r=1k`,
`tran1 tran stop=10n`, `subckt half (a b)`) is refused with a message that
names the language and what shows it. `simulator lang=spice`, which heads the
SPICE part of a file written for Spectre, is passed over and the SPICE lines
after it are read; a line that starts with `//` is a comment.

## Errors

A message about a line of the netlist starts with where the line is:
`line 12: ...`, or `models/corner.lib, line 40: ...` for a line of an
included file. Text given to `Circuit(...)` without a title counts its own
lines.

An error in a `.param` line is reported at that line, also when another
parameter uses it; parameters that are defined by each other (a circular definition) are named.

A netlist that cannot be solved says why. A node with no DC path to ground
gives

```text
singular matrix at elimination step 3: v(x1.x2) cannot be determined (a node
without a DC path to ground, a loop of voltage sources or inductors, or a
cut-set of current sources)
```

and the usual remedy applies: a large resistor to ground.
