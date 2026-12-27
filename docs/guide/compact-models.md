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
taken the name: `m=` sets that parameter, and `$mfactor=` the multiplier.
This is ngspice's rule.

A parameter of the instance given on the `.model` line is passed to every
device of the model that does not give it itself, with libraries of both
versions of the interface (a library written by OpenVAF 23.5 does not copy
such a value from the model into the instance by itself). ngspice does the
same, except that it drops `m` on a `.model` line; here `m` on a `.model`
line names a parameter of the module, if it has one.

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
