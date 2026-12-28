# electronsim

**A SPICE circuit simulator in Rust, with a Python API.**

electronsim reads SPICE netlists and runs the analyses analog and
mixed-signal design relies on: operating point, DC sweeps, small-signal AC,
transient, noise and transfer function, and Monte Carlo batches in parallel.
It is one self-contained Rust library (netlist parser, device models, sparse
solver, analyses), a command-line program and a Python package.

![An inverter: transfer curve and switching](https://developer.su3labs.com/electronsim/docs/_assets/img/inverter.svg)

## Status

The current version is 0.1.3 ([changes](https://github.com/su3co/electronsim/blob/main/CHANGELOG.md)). Its results agree with ngspice 45 to
within 0.1 % of the signal range on twenty-seven circuits that cover every
device model, the formula sources, the transmission line, compiled models
and every analysis ([validation](https://developer.su3labs.com/electronsim/docs/validation/)). The built-in MOSFET
models are levels 1 to 3. The models that foundry kits use come as OSDI libraries
compiled from Verilog-A, which electronsim loads: circuits of the IHP SG13G2
open kit (PSP 103 transistors compiled by OpenVAF, the kit's own model files
and standard cells) agree with ngspice within 0.03 %, and a counter of 182
of its transistors runs in 2 s where ngspice takes 2.9 s
([compact models](https://developer.su3labs.com/electronsim/docs/compact-models/)). The kit's bipolar
transistors (VBIC) are not covered. Frequency sweeps,
and Monte Carlo batches of them, can run on a GPU to the accuracy of the CPU
(CUDA: NVIDIA; Vulkan: NVIDIA, AMD, Intel; Metal: Apple). A GPU does the
work of a few to a few tens of CPU threads there: it gains against few
cores, not against the many of a workstation, and the CPU stays the
default ([features](https://developer.su3labs.com/electronsim/docs/features/)).

`electronsim.device` simulates the transistor itself: a MOSFET in
cross-section (Poisson's equation and both continuity equations), from 300 K
down to 0.1 K in ordinary double precision, with Fermi-Dirac statistics,
dopant freeze-out, band tails and bias-dependent mobility. It also computes
interface-trap charge, quasi-static gate C-V and inversion subbands ([device simulation](https://developer.su3labs.com/electronsim/docs/device-simulation/)).

## Features

- **Netlists:** elements `R C L K V I E G F H B T O Y P D Q J Z M S W X N`, `.model`,
  nested `.subckt` with parameters, `.param` with expressions, `.func`,
  `.include`, `.lib`, `.if`/`.else`/`.endif`, `.ic`, `.nodeset`, `.options`,
  `.temp`.
- **Compact models from Verilog-A:** OSDI libraries (versions 0.3 and 0.4,
  as OpenVAF writes them and ngspice loads them) with `.osdi FILE`; their
  modules are model types and `N` elements their devices, with internal
  nodes, limiting, noise and operating-point variables.
- **Sources by formula:** `B` sources (a voltage, a current or a nonlinear
  charge), `value = {...}`, `POLY` and `TABLE` on controlled sources, and
  resistances, capacitances and inductances that are formulas, with exact
  derivatives; `ddt()` and the frequency (`hertz`) in a formula.
- **Lines and networks:** the ideal and the lossy transmission line, coupled
  lines, and blocks given by Touchstone files (`YLIN`): S-parameters from a field solver or an
  instrument, used as they are in small-signal analyses and through a fitted
  passive model of delays and rational functions in time.
- **Devices:** junction diode (series resistance, breakdown, charge storage),
  bipolar transistor (Gummel-Poon with Early effect, high-level injection,
  leakage, base-resistance modulation, transit times, junction capacitances
  and a substrate junction), MOSFET levels 1 to 3
  (body effect, channel-length modulation, short channels, Meyer gate
  capacitances, junction capacitances), JFET and MESFET (level 1),
  voltage- and current-controlled switches, coupled inductors,
  the four controlled sources.
- **Analyses:** `.op` (with gmin stepping, source stepping and a pseudo-transient), `.dc` (one or two
  sources, resistors or the temperature), `.ac`, `.tran` (trapezoidal, adaptive step, breakpoints), `.noise`
  (per-device contributions), `.tf`, `.sens` (sensitivity to every element and
  model parameter), `.pz` (poles and zeros of a transfer function), and `.sp`:
  the S-parameters between the RF ports of a circuit, with the noise
  parameters of a two-port, written as a Touchstone file. For circuits with a
  periodic state: `.pss` (shooting) and `.hb` (harmonic balance), with the
  transfer functions, noise, phase noise and jitter about it. `.step` and
  `.measure` lines are executed.
- **Device simulation:** `electronsim.device` (the crate
  `electronsim-device`): planar MOSFETs and layer stacks on a grid, every
  density kept as its logarithm so that 4 K and 0.1 K run without extended
  precision. Logarithmic currents resolve values below 10^-336 A, and
  band tails reproduce the observed saturation of subthreshold swing. Contact charges and the quasi-static capacitance matrix
  are available at each bias point.
- **Monte Carlo:** `gauss`, `agauss`, `unif`, `aunif` in parameters; batches
  run in parallel and come back as arrays over runs.
- **Solver:** sparse LU with Markowitz ordering that records its pivoting
  once and replays it for every Newton iteration and time step; a mesh (a
  power grid, extracted interconnect) goes to the supernodal LU of
  [faer](https://crates.io/crates/faer) instead, and a linear circuit keeps
  its factorisation between time steps.
- **Operating-point report:** bias, transconductances and capacitances of
  every transistor.

## Install

```bash
pip install electronsim
```

Wheels for Linux (x86-64 and arm64), macOS (Apple silicon and Intel) and
Windows (x86-64), for Python 3.10 and newer. The Linux wheels carry the CUDA
and Vulkan backends, the Windows wheel the Vulkan backend and the macOS
wheels the Metal backend; the drivers are opened at run time, so the same
wheel runs on a machine without a GPU.
CUDA needs an NVIDIA GPU of compute capability 8.0 or later (Ampere, Ada,
Hopper, Blackwell) and the driver of CUDA 13 (version 580 or later). The
package also installs the
`electronsim` command (`electronsim NETLIST.cir`, `electronsim info`).

```bash
python -c "import electronsim as es; print(es.__version__, es.devices())"
electronsim info
```

From source (Rust 1.99.1): `pip install maturin`, then `maturin develop
--release` in a checkout; `cargo build --release -p electronsim-cli` builds
the command alone. Both take `--features vulkan` for GPUs through Vulkan,
or `--features metal` for Apple GPUs, which need nothing to build, and
`--features cuda,vulkan` for NVIDIA GPUs through CUDA as well. The CUDA
build needs the CUDA 13 toolkit (for the driver interface; no compiler is
involved): the kernels are committed as PTX in `crates/electronsim-cuda/ptx`,
so a build does not need the kernel compiler ([contributing](CONTRIBUTING.md)).

## Example

```python
import electronsim as es

amp = es.Circuit("""
Vcc vcc 0 12
Vin in 0 dc 0 ac 1
Cin in b 10u
R1 vcc b 100k
R2 b 0 22k
Rc vcc c 4.7k
Re e 0 1k
Ce e 0 100u
Q1 c b e qn
.model qn npn (is=1e-14 bf=200 vaf=100)
""")

op = amp.op()
print({k: round(float(op[k]), 4) for k in ("v(b)", "v(c)", "v(e)")})
print(round(float(abs(amp.ac("lin", 1, 10e3, 10e3)["v(c)"][0])), 1))   # gain at 10 kHz
```

```text
{'v(b)': 2.0441, 'v(c)': 5.5374, 'v(e)': 1.3817}
235.2
```

The same netlist as a file runs from the command line:
`electronsim amplifier.cir --out results`.

## Links

- [Quick start](https://developer.su3labs.com/electronsim/docs/quickstart/)
- [Netlists](https://developer.su3labs.com/electronsim/docs/netlists/), [analyses](https://developer.su3labs.com/electronsim/docs/analyses/),
  [Monte Carlo](https://developer.su3labs.com/electronsim/docs/monte-carlo/)
- [Device models](https://developer.su3labs.com/electronsim/docs/models/)
- [Device simulation](https://developer.su3labs.com/electronsim/docs/device-simulation/): a transistor in
  cross-section down to 0.1 K
- [Validation against ngspice](https://developer.su3labs.com/electronsim/docs/validation/)
- [Examples](https://developer.su3labs.com/electronsim/docs/examples/): an inverter, mismatch of a current
  mirror, a MEMS resonator, reflections on a board trace, the supply mesh of
  a chip (static drop, impedance and droop on 14 400 nodes), and a MEMS
  gyroscope from atomsim with its read-out on a board
- [Features and roadmap](https://developer.su3labs.com/electronsim/docs/features/)
- [atomsim](https://developer.su3labs.com/atomsim/), the MEMS solver whose
  equivalent circuits electronsim simulates

MIT licence.
