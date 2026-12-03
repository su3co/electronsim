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

electronsim reads this kit's files down to the device line, where the
compiled module is needed.

## Compiling a model

[OpenVAF](https://openvaf.semimod.de) compiles Verilog-A to OSDI:

```bash
openvaf psp103.va          # writes psp103.osdi
```

## What has been checked

The interface was checked with two models written by hand against it (a
diode with series resistance, charge storage, limiting and noise; a MOSFET
of both polarities), which this repository builds as an OSDI library
(`crates/osdi-testmodels`):

- in electronsim, each of them agrees with the built-in device of the same
  equations in the operating point, DC sweeps, small-signal and transient
  analyses and noise, and a ring oscillator of five inverters has the same
  period within 0.2 % (`cargo test -p osdi-testmodels`);
- the same library file is loaded by ngspice, and the two programs agree on
  it, for a library of version 0.3 of the interface and for one of version
  0.4 (the OSDI rows of the [validation](../validation.md) table).

Models compiled by OpenVAF have not been run in this release: the netlist
side of a foundry kit is read (above), but no result of a PSP or BSIM model
has been compared yet. Until that is done, treat results of compiled
foundry models as unverified and compare a few against ngspice, which loads
the same library file.

Not supported: array parameters, `.dc` sweeps of the temperature for these
devices (the temperature is that of `.temp` or `.options temp`), and
`$bound_step`.
