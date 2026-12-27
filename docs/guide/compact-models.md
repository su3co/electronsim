# Compact models from Verilog-A (OSDI)

The transistor models of integrated-circuit processes (PSP, BSIM-BULK,
BSIM-CMG for FinFETs, BSIM-SOI, HiSIM, HICUM, MEXTRAM, ...) are published as
Verilog-A. A compiler turns a Verilog-A model into a shared library with the
OSDI interface (the Open Source Device Interface), which is how ngspice
takes such models too. electronsim loads OSDI libraries of versions 0.3 and
0.4: every module of a library becomes a model type, and an `N` element is a
device of such a model.

```spice
inverter with compiled models
.osdi "models/psp103.osdi"
.model nch psp103va type=1 ...
.model pch psp103va type=-1 ...
Vdd vdd 0 1.2
Vin in 0 0.6
N1 out in 0 0 nch w=1u l=0.13u
N2 out in vdd vdd pch w=2u l=0.13u
.dc Vin 0 1.2 0.01
```

| | |
|---|---|
| Loading a library | `.osdi FILE` in the netlist (a path relative to the netlist, quoted when it has spaces); `pre_osdi FILE` in a `.control` block, as ngspice netlists have it; `--osdi FILE` on the command line; `osdi=[...]` in Python |
| A model | `.model name MODULE param=value ...`: the type is the name of a Verilog-A module of a loaded library |
| A device | `Nname n1 n2 ... model [param=value ...]`: the nodes are the module's terminals in its order (fewer may be given when the module allows it); `m=` is the number of devices in parallel |
| A card of a built-in model | `.model name nmos level=54 ...` on an `M` element, `npn level=9` on a `Q` element: a model of the module the [table of levels](#kits-written-for-built-in-models) names, when it is loaded |
| Parameters | of the model on the `.model` line, of the instance on the device line; a parameter of the instance may also be given on the model, as the default of its devices |
| Internal nodes | unknowns named `v(device#node)`; the nodes a model merges for its parameter values (a zero series resistance) do not appear |
| Operating point | the variables the model computes (`gm`, `vth`, ...) are listed with the operating point |
| Noise | the model's sources, by the names it gives them: `onoise(device:name)` |

`m=` on a device line is the number of devices in parallel, as everywhere in
SPICE: it sets the module's `$mfactor`, by which a compiled model scales its
currents, charges and noise. That also holds for a module with a parameter of
its own that is `m` but for its case (EKV 2.6 has `M`, which scales its
junctions and overlaps only): a netlist does not tell the two apart, the
multiplier takes the name, and a warning says so. Such a parameter can be
given on the `.model` line. A module that declares `m` in lower case has
taken the name: `m=` sets that parameter. This is ngspice's rule.

A parameter of the instance given on the `.model` line is passed to every
device of the model that does not give it itself, with libraries of both
versions of the interface (a library written by OpenVAF 23.5 does not copy
such a value from the model into the instance by itself). ngspice does the
same, except that it drops `m` on a `.model` line; here `m` on a `.model`
line names a parameter of the module, if it has one.

In every analysis of noise (`.noise`, the noise parameters of `.sp`, noise
around a periodic steady state, phase noise, noise in time) the model is
evaluated with `analysis("noise")` true, as Verilog-AMS has it.

A noise density that a model returns with a negative sign counts by its
magnitude, as in ngspice: the CMC resistor models r2_cmc and r3_cmc give
their flicker noise the sign of the current through the resistor.

A transient with `uic` starts from the charges that the models have at the
initial voltages (the models are evaluated there once, without limiting
towards an operating point).

`electronsim models LIBRARY.osdi` lists what a library holds: the modules,
their terminals, and every parameter with its unit and description
(`es.osdi_modules(path)` gives the same as a dict).

```text
$ electronsim models psp103.osdi
module PSP103VA: terminals D G S B; internal nodes ...
  parameters of the instance (..):
    L              real     Design length [m]
    ...
```

## Foundry libraries

The model files that a process design kit ships for ngspice are read as they
are. They rely on these parts of the netlist language:

- `.lib FILE SECTION` and `.include`, also inside a subcircuit;
- `.if (expression)`, `.elseif`, `.else`, `.endif`, which choose the device
  of a subcircuit by its parameters (the number of gate fingers, an RF
  variant);
- models defined inside a subcircuit whose parameters depend on the
  parameters of the instance and on the corner's global parameters;
- quoted expressions as parameter values (`as='max(w/ng,wmin)*(z1+z2)'`).

For the IHP SG13G2 open kit, whose MOSFETs are PSP 103 models:

```spice
.osdi "psp103.osdi"
.lib cornerMOSlv.lib mos_tt
XM1 d g 0 0 sg13_lv_nmos w=1u l=0.13u ng=1 m=1
```

The kit's standard cells run from its own netlist the same way
(`.include sg13g2_stdcell.spice`, then `X1 q qn clk d rb vdd 0
sg13g2_dfrbp_1`): [the counter example](examples.md) wires 182 of the kit's
transistors this way.

A whole number given as a real (`level = 103.6` in the kit's model cards) is
rounded to the nearest, as Verilog-A converts it.

## Kits written for built-in models

Many kits give their transistors for the models a SPICE has built in: an
`M` element with `.model NAME nmos level=54 ...` is BSIM4 in ngspice and
HSPICE, a `Q` element with `level=9` VBIC. electronsim has neither built
in. Such a card is a model of a compiled module instead, as soon as a
library that holds the module is loaded; the netlist of the kit stays as it
is:

```spice
.osdi "bsim4.osdi"
.lib "sky130.lib.spice" tt
X1 d g 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15
```

A table of levels says which module stands for which card:

| Card | Module | Set before the card's parameters |
|---|---|---|
| `nmos`, `pmos`, level 14 or 54 (BSIM4) | `bsim4va` | `type=1` or `-1`, `gidlmod=0`, `cvchargemod=0` |
| `npn`, `pnp`, level 4 or 9 (VBIC) | `vbic13`, `vbic13_4t`, `vbic13_5t`: of those loaded, the first with as many terminals as the line has nodes | `type=1` or `-1` |

`.osdi_level TYPE LEVEL MODULE [parameter=value ...]` adds a row, which
stands before the rows above: `.osdi_level nmos 68 hisim2_va type=1`, and
the same for `pmos` with `type=-1`, name a compiled HiSIM2 for the cards of
level 68. `TYPE` is `nmos`, `pmos`, `npn` or `pnp`.

What then happens to a card and its devices:

- The parameters of the card go to the module by name, after those of the
  row. One the module does not have is named in a warning and left out (the
  public Verilog-A BSIM4 has no `lintnoi`, VBIC none of ngspice's
  `vbe_max`, `vbc_max`, `vce_max`).
- A card without `tnom` was extracted at `.options tnom` (27 C), as for a
  built-in model. Verilog-A sources have defaults of their own: the public
  BSIM4 takes 25 C, 0.9 % of the current of a bare 2 nm card at 2 V on the
  gate and 3 V on the drain. A `tnom` of the row or of the card stands over
  this; an `N` element keeps the default of the source.
- The parameters of the device line go to the module as those of an `N`
  line do; `m=` is the number of devices in parallel. Here too one the
  module does not have is named in a warning and left out (`mulu0` on the
  lines of the gf180mcu kit: 1, except with the kit's mismatch switched on,
  whose spread of the mobility is then missing). One the module has for its model only
  (`geomod`, `rbodymod` in the Verilog-A BSIM4, which the built-in one takes
  on the line as well) is set for that device alone, over the card.
- On an `M` line the lengths `l w pd ps sa sb sd sc` are in the unit of
  `.options scale` and the areas `ad as` in its square, as for the built-in
  transistor.
- A `Q` line gives its nodes to the module in their order; without a
  substrate node the substrate is at ground, as in SPICE. The area factor
  is a number of devices in parallel.
- A model given in bins (`NAME.1`, `NAME.2`, ..., each with `lmin lmax wmin
  wmax`) is taken by the length and width of the device, `min <= value <
  max`, with the limits met but for rounding (a width of 0.42 in units of
  1e-6 m is in the bin that starts at 4.2e-7). A device that no bin holds
  takes one it is within 1 nm of, as one at the upper limit of the last bin
  does. (ngspice 45.2 gives every limit that margin, so that at a limit
  between two bins the order of the cards decides there. The cards of the
  two kits below meet at their limits, within 3e-4 of the current.)
- The width that chooses the bin is the total one; `.options wnflag=1` takes
  the width of one finger, `w/nf`, as HSPICE does and ngspice in its HSPICE
  mode (`set ngbehavior=hsa`), which the start-up file of the sky130 kit
  asks for: give the option with that kit. Bins and this option hold for the
  built-in level 1 model as well.

Without the library, the message that refuses the card names the module to
load.

The modules of the table are those of the public Verilog-A sources (BSIM4
4.8.0 and VBIC 1.3 of the
[VA-Models](https://github.com/dwarning/VA-Models) collection). What is
known of them against the built-in models of ngspice 45.2, on the kits'
own files:

- **sky130, gf180mcu (BSIM4).** Twelve transistors of each kit (both
  polarities, both voltages, four sizes) over the gate and drain voltage at
  -40, 27 and 125 C: the drain currents agree with ngspice's built-in BSIM4
  within 1.2e-4 (sky130) and 4.8e-4 (gf180mcu) of the range of each curve,
  their logarithm above 1 nA within 0.0002 and 0.0026 decades. The 1.8 V
  n-channel transistor of sky130, 1/0.15, with 0.9 V at the gate and 1.8 V
  at the drain: 48.3531 uA, ngspice 48.3529 uA.
- **The source as published refuses these cards.** It declares ranges for
  its parameters that kit cards are outside of (`binunit = 2`, a negative
  `ua`, ...), and a compiled model reports a value outside its range as an
  error, here and in ngspice. The numbers above are with the range
  declarations removed from the source before compiling.
- **Selectors.** That source takes 1 for `gidlmod` and `cvchargemod` when a
  card has none; BSIM4 itself takes 0. The rows of the table set 0, a card
  that gives them stands over it.
- **Versions.** The kits' cards are BSIM4 4.5, for which ngspice has that
  version's code; the Verilog-A source is 4.8.0. They differ where the
  versions do, in the stress of the isolation: with `sa=0.3 sb=0.3` on the
  sky130 transistor above the current is 35.00 uA here and 38.23 uA in
  ngspice. (On a card with that kit's stress parameters, stress lengths of
  0.3 um lower the current by 9.5 % in ngspice at `version=4.5`, by 14.2 %
  at `version=4.8.0`, and by 14.3 % with the compiled model.) The larger
  difference on gf180mcu is this one too: with `version = 4.8` in a copy of
  the kit's cards (and without `mulu0`, which ngspice's 4.8 does not know),
  ngspice agrees with the compiled model within 9e-5 of the range (the
  6 V transistor 1/0.7 at -40 C; the others within 1e-5) and 0.0001
  decades. A version in three parts (`version = 4.8.0`), as many
  cards write it, is read as the number the source expects, 4.80.
- **Channel noise with `tnoimod=1`.** sky130 cards ask for it, and the
  source as published gets it wrong. It works out the conductances by hand,
  only where `analysis("noise")` is true, with a derivative left from an
  older BSIM4 (`dsqrtPhis_dVb`): the noise of the channel comes out 1e4 times
  too large. Take them from the drain current instead, with these lines
  before the last `case (BSIM4tnoiMod)` of the source:

  ```verilog
  if (BSIM4tnoiMod == 1) begin
      Gm = BSIM4type * ddx(cdrain, V(gi));
      Gmb = BSIM4type * ddx(cdrain, V(bi));
      if (BSIM4mode >= 0) Gds = BSIM4type * ddx(cdrain, V(di));
      else                Gds = BSIM4type * ddx(cdrain, V(si));
  end
  ```

  The output noise of a common-source stage of that transistor then agrees
  with ngspice's built-in BSIM4 within 2e-5 from 1 kHz to 1 GHz, both
  without `lintnoi`. (ngspice 45.2 does not tell a compiled model that a
  noise analysis runs: with the source as published its channel has no
  thermal noise.)
- **`lintnoi`.** The source does not have this parameter, which sky130 cards
  set. It lowers their flicker noise: at 1 kHz the stage above has
  3.68 uV/sqrt(Hz) here and 1.53 uV/sqrt(Hz) in ngspice.
- **Fingers.** The sky130 transistor 2/0.15 with `nf=2` and 1.8 V at gate
  and drain: 1.00209 mA with `.options wnflag=1`, as ngspice in its HSPICE
  mode gives; 0.97663 mA, from the bin of the total width, without it.
- **VBIC.** The HBT of the IHP SG13G2 kit from the kit's own subcircuit
  (five nodes, level 9): at 0.8 V on the base the collector current is
  141.4319 uA, ngspice's built-in VBIC gives 141.4322 uA, the base current
  agrees to 1.8e-4; from 0.3 V to 1 V, above 1 nA, within 7e-4 and
  1.3e-3. The card uses `temper` in an expression, which has to
  be given as a parameter (`.param temper=27`).

## Compiling a model

[OpenVAF](https://openvaf.semimod.de) compiles Verilog-A to OSDI:

```bash
openvaf psp103.va          # writes psp103.osdi
```

Both the original OpenVAF (version 0.3 of the interface) and
OpenVAF-Reloaded (version 0.4) write libraries that electronsim loads. A kit
usually has a script for its own models (the IHP kit:
`libs.tech/verilog-a/openvaf-compile-va.sh`).

## Speed

The evaluation of the models is most of the work of a circuit of compiled
devices. From 48 devices on, the evaluations of one Newton iteration run on
up to eight threads (`ELECTRONSIM_THREADS` sets their number; 1 keeps to
one). On the counter of 182 transistors, with 128 hardware threads
available, `scripts/bench_ihp_counter.py` measures 4.3 s on one thread,
2.5 s on four, 1.8 s on eight and 2.2 s on sixteen (ngspice, which also
uses several: 2.9 s). The results do not depend on the number of threads:
every device computes from its own voltages into its own memory, and the
circuit's equations are assembled in one order.

## What has been checked

- **A foundry kit.** Circuits of the IHP SG13G2 open kit agree with ngspice,
  which loads the same libraries, within 0.03 % of the range of every
  signal: the transistors of both voltages in DC, with body bias, several
  fingers and at 85 C; inverters and a differential amplifier in DC,
  small-signal, transient and noise analyses; a ring of the kit's inverter
  cells (the period within 0.001 %) and its flip-flop (the delays within
  0.01 %); the RF transistor with the non-quasi-static model; the
  polysilicon resistors and the MOS varactor. The models are PSP 103.6,
  r3_cmc and MOSVAR, compiled by OpenVAF 23.5.0 and by OpenVAF-Reloaded,
  with the same results ([validation](../validation.md), `scripts/compare_ihp.py`).
- **The interface itself**, with two models written by hand against it (a
  diode with series resistance, charge storage, limiting and noise; a MOSFET
  of both polarities), which this repository builds as an OSDI library
  (`crates/osdi-testmodels`): each agrees with the built-in device of the
  same equations in the operating point, DC sweeps, small-signal and
  transient analyses and noise, and with ngspice on the same library file,
  for both versions of the interface.

Other model families (BSIM-BULK, BSIM-CMG, HICUM, ...) go through the same
interface and have not been run here: compare a few results against ngspice
before relying on one.

Not supported: array parameters, `.dc` sweeps of the temperature for these
devices (the temperature is that of `.temp` or `.options temp`), and
`$bound_step`.
