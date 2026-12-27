# Netlists

electronsim reads the SPICE netlist format. Names are case-insensitive, a
line that starts with `+` continues the previous one, `*` starts a comment
line and `;` a trailing comment. Node `0` (or `gnd`) is ground.

## Numbers and expressions

Numbers take the SPICE suffixes `t g meg k m u n p f a` and `mil`; letters
after the suffix are ignored (`10pF`, `5V`). An expression goes in braces or
quotes and may use parameters, `+ - * / ** ^`, comparisons, `? :`, and the
functions `abs sqrt exp ln log log10 sin cos tan asin acos atan atan2 sinh
cosh tanh pow min max floor ceil int sgn limit if`, with the constants `pi`
and `e`. `temper` is the circuit temperature in degrees C, the one that
`.temp` or `.options temp=` sets anywhere in the file (27 without them), as in
ngspice and HSPICE: a model card of a foundry kit may write
`tf='2.08e-13*((temper+273)/300)**0.7'`. A `.param temper=..` does not
replace it (the netlist gets a warning).

```text
.param w=2u ratio=2.5
M2 out in vdd vdd pch w={w*ratio} l=0.5u
```

## Elements

| Element | Form |
|---|---|
| Resistor | `Rname n1 n2 value [parameters]`; the value may be a formula of voltages and currents of the circuit (`r = '1k * (1 + 0.1 * v(a, b))'`); or from its geometry and a model: `Rname n1 n2 model l=.. w=..` with `.model name r (rsh=..)` ([parameters](#resistors-capacitors-and-inductors)) |
| Capacitor | `Cname n1 n2 value [ic=..] [parameters]`, or from its geometry and a model: `Cname n1 n2 model l=.. w=..` with `.model name c (cj=.. cjsw=..)` (area times `cj`, perimeter times `cjsw`) |
| Inductor | `Lname n1 n2 value [ic=..] [parameters]` |
| Coupling | `Kname L1 L2 k` |
| Voltage source | `Vname n+ n- [dc] value [ac mag [phase]] [waveform] [portnum N [z0 R]]` (with `portnum`: an RF port, the source behind `z0`) |
| Current source | `Iname n+ n- ...` (current flows from n+ through the source to n-) |
| Voltage-controlled voltage source | `Ename n+ n- nc+ nc- gain` |
| Voltage-controlled current source | `Gname n+ n- nc+ nc- gm` |
| Current-controlled current source | `Fname n+ n- Vname gain` |
| Current-controlled voltage source | `Hname n+ n- Vname r` |
| Diode | `Dname anode cathode model [area] [pj=..] [m=..] [off]` (`pj`: the perimeter of the junction, for the side-wall terms; `off`: the search for the operating point starts with no voltage across it) |
| Bipolar transistor | `Qname c b e [s] model [area]` |
| MOSFET | `Mname d g s b model [w=..] [l=..] [ad= as= pd= ps=] [m=..]` |
| JFET, MESFET | `Jname d g s model [area] [m=..]` with `.model name njf\|pjf (...)`, `Zname d g s model [area] [m=..]` with `.model name nmf\|pmf (...)`; [models](../reference/models.md#jfet-model-name-njfpjf-) |
| Switch | `Sname n+ n- nc+ nc- model [on]` (controlled by a voltage), `Wname n+ n- Vname model [on]` (by the current through the voltage source `Vname`); [models](../reference/models.md#switch-model-name-sw-) |
| Source by formula | `Bname n+ n- V = expr`, `I = expr`, or `Q = expr` (a nonlinear charge) |
| Controlled source by formula | `Ename n+ n- value = {expr}` (also `vol =`), `Gname n+ n- value = {expr}` (also `cur =`) |
| Polynomial source | `Ename n+ n- poly(n) nc1+ nc1- ... p0 p1 ...`, the same for `G`; `Fname n+ n- poly(n) V1 ... p0 p1 ...`, the same for `H` |
| Tabulated source | `Ename n+ n- table {expr} = (x1, y1) (x2, y2) ...`, the same for `G` |
| Transmission line | `Tname p1+ p1- p2+ p2- z0=.. td=..` (or `f=.. nl=..`: `nl` wavelengths at `f`) |
| S-parameter block | `YLINname p1+ p1- p2+ p2- ... file="network.s2p"` (or a model: `.model name lin tstonefile="..."`) |
| Subcircuit instance | `Xname n1 n2 ... subckt [param=value ...]` |
| Compiled model | `Nname n1 n2 ... model [param=value ...]`: a device of a model whose type is a module of an OSDI library ([compact models](compact-models.md)) |

Waveforms: `pulse(v1 v2 td tr tf pw per)`, `sin(vo va freq td theta phase)`,
`pwl(t1 v1 t2 v2 ...)`, `exp(v1 v2 td1 tau1 td2 tau2)`.

A `name=value` on the line of a resistor, capacitor, inductor, diode,
bipolar transistor or MOSFET that the element does not use is reported in
`ckt.warnings` by its name; it is not dropped silently.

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
voltage sources and inductors `i(vname)`, `time`, `temper`, the parameters
of `.param` and the functions of `.func`:

```text
.func sq(x) = x*x
B1 out 0 V = 2*v(in) + sq(v(ctl)) + 1k*i(vsense)
B2 a b I = 1m*tanh(3*v(a, b))
B3 n 0 Q = 1p*v(n) + 0.2p*v(n)**3
```

Operators: `+ - * / %`, `**` or `^`, comparisons, `&&`, `||`, `!` and
`c ? a : b`. Functions: `abs sqrt exp ln log log10 sin cos tan asin acos atan
atan2 sinh cosh tanh floor ceil int sgn u uramp db pow pwr pwrs min max limit
if table`. `ln` and `log` are the natural logarithm. `x ** y` with an integer
`y` is the power of the signed `x`; `pwr(x, y)` is `|x| ** y` and `pwrs`
keeps the sign of `x`. The derivatives Newton needs are exact (each formula
is differentiated when it is read), and `exp` continues linearly above an
argument of 100 so that a poor iterate cannot overflow.

`Q = ...` gives the charge of a nonlinear capacitor; the simulator takes its
time derivative. Time derivatives and integrals inside a formula (`ddt`,
`idt`) are not supported.

### Transmission lines and S-parameter blocks

`T` is an ideal (lossless) line: a delay and a characteristic impedance. A
corner of a wave that enters one end gets a time point where it arrives at
the other, so edges stay sharp over many reflections; a time step much
longer than the delay turns the line into a wire.

`YLIN` puts a network given by a Touchstone file (`.s1p`, `.s2p`, ...) in a
circuit: for example the S-parameters of a connector, a filter or a
photonic or MEMS device from a field solver. The AC, noise-free
small-signal and S-parameter analyses use the file itself, with linear
interpolation between its frequencies. The operating point and the transient
analysis use a rational function fitted to the file (vector fitting, stable
poles); `tol=` (default 1e-3) is the deviation the fit aims for and
`order=` (default 40) the largest number of states per port. A warning says
when the fit is worse than `tol`, and when the file is not passive. A block
adds no noise of its own.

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

A cryogenic MOSFET accepts `Mname d g s b model [w=..] [l=..] [m=..]`.
Use `.model cold CRYOEKV file="card.json"` to load an extracted card relative to the netlist base directory. A declaration such as `.model cold CRYOEKV (polarity=p vth0=0.45 length_um=0.25)` takes hand-written values. Numeric parameters can use expressions. Fields on the model line override the JSON values. [EKV parameters and dimensions](../reference/models.md#cryogenic-charge-based-mosfet)

In `.param`, `.subckt` and `.model` lines a value may be an expression
without quotes or braces as long as it has no blank outside parentheses:
`.param a=(b>0)*max(c,d) rz=rzspec/w-(postsim>0)*rqrc/w`. Files that are
not UTF-8 are read as Latin-1.

## Directives

| Directive | Meaning |
|---|---|
| `.param name=value ...` | parameters, in any order |
| `.func name(a, b) = expression` | a function for formulas |
| `.include file`, `.lib file section` | another file, or one section of a library |
| `.if (expression)`, `.elseif (expression)`, `.else`, `.endif` | lines kept or left out by the value of parameters, also inside a subcircuit (where the parameters of the instance decide) |
| `.osdi file` | load a library of compact models compiled from Verilog-A ([compact models](compact-models.md)) |
| `.global node ...` | nodes shared by all subcircuits |
| `.temp celsius`, `.options key=value ...` | temperature; `gmin reltol abstol vntol trtol itl1 itl4 tnom`, and `solver` |
| `.ic v(node)=value ...`, `.nodeset v(node)=value ...` | initial conditions of a transient; first guess of the operating point |
| `.op`, `.dc`, `.ac`, `.tran`, `.noise`, `.tf`, `.pz`, `.sp` | [analyses](analyses.md) |
| `.print`, `.plot`, `.save`, `.probe` | accepted; every signal is kept |
| `.end` | end of the netlist |

Lines that electronsim does not act on (`.measure`, `.four`, `.step`,
`.control` blocks besides their `pre_osdi` lines) are skipped with a
warning: `ckt.warnings` lists them.

`.options solver=` names the factorisation of the circuit matrix: `auto`
(the default) records the pivoting once and replays it, and gives a matrix
whose elimination is long (a mesh: a power grid, extracted interconnect) to
faer's supernodal LU; `program` and `supernodal` ask for one of the two;
`general` is faer's LU with pivoting at every factorisation, for a circuit
whose recorded pivots keep failing. The results agree to rounding
([the linear solver](../features.md)).

## Errors

A netlist that cannot be solved says why. A node with no DC path to ground
gives

```text
singular matrix at elimination step 3: v(x1.x2) cannot be determined (a node
without a DC path to ground, a loop of voltage sources or inductors, or a
cut-set of current sources)
```

and the usual remedy applies: a large resistor to ground.
