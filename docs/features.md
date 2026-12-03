# Features and roadmap

Where electronsim 0.1.0 stands against the circuit simulators used in
integrated-circuit design (ngspice, Xyce, and the commercial SPICE engines):
**yes** (implemented and validated), **partly**, or **no**.

## Netlist language

| Capability | electronsim |
|---|---|
| SPICE elements `R C L K V I E G F H B T D Q M S X`, and `N` for compiled models | yes |
| `.model`, nested `.subckt` with parameters, `.param`, expressions | yes |
| `.include`, `.lib` sections, `.global`, `.temp`, `.options` | yes |
| `.if`, `.elseif`, `.else`, `.endif` | yes |
| Foundry model files for ngspice, read unmodified | partly: the IHP SG13G2 MOSFET library is read down to its devices; no compiled foundry model has been run yet |
| `.ic`, `.nodeset`, `uic` | yes |
| Behavioural sources (`B`), `value = {...}` on `E` and `G`, `POLY`, `TABLE`, `.func` | yes, with exact derivatives; no `ddt`/`idt` inside a formula (a charge is written `Q = ...`) |
| Ideal transmission line (`T`) | yes |
| S-parameter blocks from Touchstone files (`YLIN`) | yes: the file in small-signal analyses, a fitted rational model in the operating point and transient analyses; no noise of the block |
| Lossy and coupled lines (`O`, `U`, `P`, W-element), JFETs, MESFETs | no |
| `.measure`, `.four`, `.step`, `.control` scripts | no (the Python API takes their place) |
| Spectre and HSPICE dialects | no |

## Device models

| Capability | electronsim |
|---|---|
| Diode with charge storage and breakdown | yes |
| Bipolar transistor, Gummel-Poon | yes, without base-resistance modulation and bias-dependent transit time |
| MOSFET level 1 | yes |
| MOSFET levels 2, 3; BSIM3, BSIM4 built in | no |
| Compact models compiled from Verilog-A (OSDI 0.3 and 0.4: PSP, BSIM-BULK, BSIM-CMG, BSIM-SOI, HiSIM, HICUM, ...) | partly: the interface is implemented and agrees with ngspice on a hand-written OSDI library (DC, AC, transient, noise); models compiled by OpenVAF have not been run yet |
| Temperature dependence | partly: saturation currents, gain, mobility |

Foundry design kits describe their transistors with PSP or BSIM (bulk
CMOS) or BSIM-CMG (FinFET), as Verilog-A that OpenVAF compiles to an OSDI
library: running a kit is the first roadmap item.

## Analyses

| Capability | electronsim |
|---|---|
| Operating point with gmin and source stepping | yes |
| DC sweep, one or two sources | yes |
| AC | yes |
| Transient, trapezoidal, adaptive | yes |
| Gear integration | no |
| Noise with per-device contributions | yes |
| Transfer function | yes |
| S-parameters of a circuit (`.sp` between RF ports, or between named nodes from Python), written as a Touchstone file | yes: each port with its own reference resistance |
| Pole-zero | yes, for circuits of lumped elements up to a few thousand unknowns |
| Sensitivity, distortion | no |
| Periodic steady state, harmonic balance, envelope | no |
| Monte Carlo | yes, in parallel on CPU cores |
| Corners and parameter sweeps | through parameters and the Python API |

## Performance

| Capability | electronsim |
|---|---|
| Sparse LU with recorded pivoting, for the matrices of circuits | yes |
| Sparse LU by supernodes for meshes (power grids, extracted interconnect), from [faer](https://crates.io/crates/faer) | yes; the solver chooses from the pattern of the matrix, `.options solver=` overrides |
| A circuit of linear elements solves each time step once and keeps its factorisation while the step is unchanged | yes |
| Parallel batches | yes, one circuit per thread |
| Parallel device evaluation within one circuit | no |
| GPU | no |
| Fast-SPICE table models, partitioning | no |

### The linear solver

Every Newton iteration and every time step factorises a matrix with the
same pattern and new numbers. For the matrices of circuits (a few entries
per row, little fill-in) electronsim records one factorisation, pivot search
included, as a program of index arrays and replays it on the new numbers. It
was built for the GPU step too: one GPU thread per circuit can replay the
program, so a Monte Carlo batch of ten thousand samples costs one launch per
Newton iteration.

On a mesh the fill-in of the elimination forms dense blocks and the program
grows with the cube of their size. Such a matrix goes to faer's sparse LU,
which orders the columns for little fill-in and factorises the dense blocks
as blocks. The solver decides from the pattern alone: an approximate
minimum-degree ordering counts the updates an elimination takes, and above
128 per entry of the matrix the supernodal factorisation is taken.

`cargo run --release -p electronsim-core --example lu_bench` times the
factorisations on one thread (a resistor mesh with sources along one edge;
a chain of inverters with wire resistances). Refactorisation is the number
that counts:

| Circuit | Unknowns | Updates per entry | Recorded program | faer, its own choice | faer, supernodal | The solver takes |
|---|---|---|---|---|---|---|
| Mesh, 30 x 30 | 960 | 39 | 0.11 ms | 0.66 ms | 0.36 ms | the program |
| Mesh, 60 x 60 | 3 720 | 111 | 1.3 ms | 4.9 ms | 1.6 ms | the program |
| Mesh, 70 x 70 | 5 040 | 135 | 2.5 ms | 8.5 ms | 2.2 ms | supernodes |
| Mesh, 100 x 100 | 10 200 | 214 | 7.3 ms | 5.0 ms | 5.7 ms | supernodes |
| Mesh, 200 x 200 | 40 400 | 595 | 86 ms | 35 ms | 34 ms | supernodes |
| Chain, 1 000 inverters | 2 004 | 0.8 | 0.017 ms | 0.094 ms | | the program |
| Chain, 20 000 inverters | 40 004 | 0.8 | 0.41 ms | 2.2 ms | | the program |
| Chain, 100 000 inverters | 200 004 | 0.8 | 2.1 ms | 10.5 ms | | the program |

The first factorisation, paid once per circuit, is 158 ms for the chain of
100 000 inverters (the pivot search) and 56 ms for the mesh of 200 x 200
(faer's ordering; recording a program for that mesh would take 2.8 s). The
supernodal factorisation is not timed on the chains: it is made for dense
blocks and takes minutes on the long ones.

`python scripts/bench_power_grid.py` runs the supply mesh of the
[power grid example](guide/examples.md) at 100 x 100 nodes (10 055 unknowns)
in electronsim and in ngspice 45.2 with KLU, each from the text of the
netlist:

| Analysis | electronsim | ngspice with KLU |
|---|---|---|
| Operating point | 0.12 s | 0.21 s |
| 41 frequencies | 0.59 s | 0.76 s |
| 8 ns of the wake-up transient | 1.6 s | 20.4 s |

The two transients differ by 0.01 % of the range of the signal. The
transient is where a linear circuit gains: its matrix changes only with the
time step, so the step only halves or doubles and steps of equal length
share one factorisation.

## Roadmap

In the order planned:

1. Foundry models compiled by OpenVAF (PSP of the IHP SG13G2 kit, BSIM4,
   BSIM-CMG) run through the OSDI interface and checked against ngspice, so
   that open process design kits run.
2. The GPU engine for batches: Monte Carlo, corners and parameter sweeps of
   one topology on one GPU.
3. `.measure`, lossy and coupled lines.
4. Gear integration; periodic steady state; sensitivity.
5. Co-simulation with atomsim: a MEMS device as a circuit element with its
   mechanics solved alongside.
