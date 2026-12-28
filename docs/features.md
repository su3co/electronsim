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
| Lossy transmission line (`O` with an `ltra` model, `Y` with a `txl` model) | yes: r, l, g and c per length, constant over frequency; the telegraph equations in small-signal analyses, a fitted recursive convolution in time; its thermal noise |
| S-parameter blocks from Touchstone files (`YLIN`) | yes: the file in small-signal analyses, a fitted passive model of delays and rational functions in the operating point and transient analyses; the noise parameters of a two-port file in noise analyses, not in transient noise |
| Coupled lines (`P` with a `cpl` model) | yes: any number of conductors with the matrices r, l, g and c per length; modes without losses, the matrix equations in small-signal analyses, one fitted passive model in time; their thermal noise |
| Lines `U` and the W-element | no |
| `.measure`, `.four`, `.step`, `.control` scripts | no (the Python API takes their place) |
| HSPICE forms | partly: those the [netlist guide](guide/netlists.md) names (numbers such as `1.5x` and `1d3`, `$` comments, functions in `.param`, `.options scale`, `vcvs` and `vccs` with `min` and `max`, the waveforms `pu` and `pl`) |
| Spectre netlist language | no: a line of it is refused with a message that names the language |

## Device models

| Capability | electronsim |
|---|---|
| Diode with charge storage and breakdown | yes, with the level-1 equations of ngspice: the breakdown placed by its current (`bv`, `ibv`, `nbv`), high injection (`ik`, `ikr`), recombination (`isr`, `nr`), a side wall with its own current and capacitance (`jsw`, `ns`, `cjp`, `php`, `mjsw`, the perimeter `pj`) |
| Bipolar transistor, VBIC, HICUM, MEXTRAM built in | no. A VBIC card (level 4 or 9) is simulated with VBIC compiled from Verilog-A when that library is loaded ([how](guide/compact-models.md#kits-written-for-built-in-models)); a card of another level is refused, not read as Gummel-Poon |
| Resistor whose value is a formula of voltages; capacitor from its geometry and a model (`cj`, `cjsw`) | yes |
| Bipolar transistor, Gummel-Poon | yes, without base-resistance modulation and excess phase |
| JFET (`J`, level 1) and MESFET (`Z`, level 1 of Statz et al.) | yes, with the equations of ngspice; other levels are refused by their level |
| MOSFET level 1 | Meyer capacitances by default, conserved terminal charges with `capmod=1` |
| Cryogenic four-terminal MOSFET | `CRYOEKV` with JSON cards, charge-conserving transient, AC, and selectable grid or measurement-transferred channel and flicker noise for all committed library lengths and corners. Independent uniform and local meshes agree within 4.87% on the 4.2 K noise spectra at all 40 biases. [Cold circuits](guide/device-simulation.md#circuits-with-an-extracted-card) · [Mesh comparison](guide/device-simulation.md#42-k-spatial-convergence) |
| MOSFET levels 2 and 3 | yes, with the equations of ngspice (short and narrow channels, field-dependent mobility, velocity saturation, weak inversion) and exact derivatives; Meyer capacitances |
| BSIM3, BSIM4 built in | no. A BSIM4 card (level 14 or 54, also in bins of length and width) is simulated with BSIM4 compiled from Verilog-A when that library is loaded: the transistors of the sky130 and gf180mcu kits run from the kits' files, within 5e-4 of ngspice's built-in BSIM4 in the drain currents ([how, and what differs](guide/compact-models.md#kits-written-for-built-in-models)) |
| Three-dimensional silicon device simulation | Classical isothermal Poisson and drift–diffusion on tensor grids with CPU and double-precision Vulkan linear solvers, including interface traps, band tails, surface mobility and quasi-static contact capacitances. Extruding a planar MOSFET reproduces every signed capacitance entry within 2.30e−11 relative over the tested transfer curves. [Volume devices](guide/device-simulation.md#three-dimensional-devices) |
| Trench-isolated MOSFET and gate-all-around wire | Reducing active width from 1 µm to 150 nm lowers the simulated threshold by 25.1 mV at 300 K and 53.1 mV at 4.2 K. The gated wire with a 3.5 meV band tail gives 8.416 mV/dec at 0.1 K over a transfer with zero retried steps. [Device checks](guide/device-simulation.md#what-was-checked) |
| Compact models compiled from Verilog-A (OSDI 0.3 and 0.4: PSP, BSIM-BULK, BSIM-CMG, BSIM-SOI, HiSIM, HICUM, ...) | yes; checked against ngspice on the IHP SG13G2 open kit, whose transistors, resistors and varactors are PSP 103, r3_cmc and MOSVAR models compiled by OpenVAF (within 0.03 % in DC, small-signal, transient and noise analyses, [validation](validation.md)), and on a hand-written library; other model families go through the same interface and have not been run |
| Temperature dependence | the MOSFET levels 1 to 3 as in ngspice (gain, surface potential, threshold, junction currents, potentials and capacitances); diode and bipolar transistor: saturation currents, gain, junction potentials and capacitances, and the diode card's coefficients of breakdown, resistance, transit time and grading |

Foundry design kits describe their transistors with PSP or BSIM (bulk
CMOS) or BSIM-CMG (FinFET), as Verilog-A that OpenVAF compiles to an OSDI
library. One such kit runs: the IHP SG13G2 open kit, from its own model
files and its own standard cells ([compact models](guide/compact-models.md)),
except its bipolar transistors, which are VBIC models.

## Analyses

| Capability | electronsim |
|---|---|
| Operating point with gmin and source stepping | yes |
| DC sweep, one or two sources | yes |
| AC | yes |
| Transient, trapezoidal, adaptive | yes |
| Transient noise | fixed-step white and band-limited flicker generators, seeded CPU ensembles, individual generator selection, and the correlated current of compiled noise probes |
| Gear integration | yes, variable-step BDF2 |
| Noise with per-device contributions | yes |
| Transfer function | yes |
| S-parameters of a circuit (`.sp` between RF ports, or between named nodes from Python), written as a Touchstone file | yes: each port with its own reference resistance; noise figure, minimum noise figure, noise resistance and best source of a two-port |
| Pole-zero | yes, for circuits of lumped elements up to a few thousand unknowns |
| Sensitivity to every element and model parameter, at DC and over frequency (`.sens`) | yes, not to formula sources, coupled lines, S-parameter blocks and cryogenic cards |
| Distortion | no |
| Periodic steady state | Shooting for driven and autonomous charge-based lumped circuits |
| Periodic AC and transfer | driven-orbit sideband gains |
| Periodic noise | time-domain adjoint and Fourier folding with per-source spectra. The time-domain solver resolves induced gate noise in the switched PSP mixer and uses a matrix-free boundary solve above 200 circuit unknowns. [Driven periodic noise](guide/analyses.md#periodic-ac-transfer-and-noise) |
| Oscillator phase noise | dense modes or an iterated neutral adjoint, white and 1/f sources. Flicker folds from each resolved oscillation harmonic, including for compiled sources |
| Driven harmonic balance | yes, one or two tones, including intermodulation |
| Envelope analysis | no |
| Monte Carlo | yes, in parallel on CPU cores |
| Corners and parameter sweeps | through parameters and the Python API |

## Performance

| Capability | electronsim |
|---|---|
| Sparse LU with recorded pivoting, for the matrices of circuits | yes |
| Sparse LU by supernodes for meshes (power grids, extracted interconnect), from [faer](https://crates.io/crates/faer) | yes; the solver chooses from the pattern of the matrix, `.options solver=` overrides |
| Three-dimensional drift–diffusion | Sparse LU below 20,000 volume points and two-level GMRES on larger grids. Automatic device selection uses an eligible discrete double-precision Vulkan adapter for iterative grids from 48,000 points. On a 1,012,564-point wire the card and 16 CPU threads took 16.25 and 80.10 s end to end, with 347 requested-bias iterations on both. The one-minute host load went from 31.21 to 40.28. [Cost by solver stage](guide/device-simulation.md#cost-of-a-three-dimensional-bias-point) |
| A circuit of linear elements solves each time step once and keeps its factorisation while the step is unchanged | yes |
| Parallel batches | yes, one circuit per thread |
| Parallel device evaluation within one circuit | yes for compiled models: from 48 devices on, the evaluations of one Newton iteration run on up to eight threads (`ELECTRONSIM_THREADS`), with the same numbers as on one |
| Time step from the local error | yes: the third derivative of every node voltage (what the trapezoidal rule leaves behind), relative to the size the signal has had, with SPICE's `reltol` and `trtol` |
| GPU for circuit analyses | frequency sweeps and Monte Carlo batches of them, as batches of systems on a GPU with double precision (Vulkan: NVIDIA, AMD, Intel); verified against the CPU, and slower than the CPU of both machines it was measured on (below); circuit operating points and transients run on the CPU |
| Fast-SPICE table models, partitioning | no |

### The linear solver

Every Newton iteration and every time step factorises a matrix with the
same pattern and new numbers. For the matrices of circuits (a few entries
per row, little fill-in) electronsim records one factorisation, pivot search
included, as a program of index arrays and replays it on the new numbers.
The program is plain data, so the same replay runs on the cores of the CPU
for a batch and, one system per thread, on a GPU (below).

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

### Frequency sweeps on a GPU

The small-signal equations of lumped elements depend on the frequency as
`G + j w C`. A sweep, and a Monte Carlo batch of sweeps, is therefore a set
of systems with one pattern, and `device="vulkan:0"` (in `Circuit.ac`, in
`Circuit.monte_carlo` with `analysis="ac"`, `--device` on the command line)
gives them to a GPU: one thread per system fills its matrix, replays the
recorded factorisation and solves. `electronsim.devices()` lists the GPUs;
one needs double precision, which the Vulkan drivers of NVIDIA, AMD and
Intel GPUs have and Metal has not (an Apple GPU is listed with that note and
not used). A system whose recorded pivots do not hold comes back marked and
is solved on the CPU with a pivot search of its own; a circuit with a
transmission line or an S-parameter block, a mesh, and a factorisation of
more than 100 000 updates stay on the CPU altogether.

The GPU agrees with the CPU to rounding (tests of `electronsim-wgpu`, on an
NVIDIA RTX PRO 6000 and an AMD Radeon 8065S; the sweep test of the Python
package, with the wheels the release workflow builds, on these two and on an
NVIDIA GB10 under arm64 Linux). It is not faster than these machines' CPUs. `cargo run --release -p electronsim-wgpu --example
batch_bench` solves the same batches on both (an amplifier with a ladder
behind it at three sizes, then two meshes; samples times frequencies;
seconds, best of three, the GPU's with the transfer of the results):

| Unknowns | Updates of the factorisation | Systems | 128 CPU threads | RTX PRO 6000 | 32 CPU threads | Radeon 8065S |
|---|---|---|---|---|---|---|
| 20 | 19 | 400 000 | 0.007 | 0.031 | 0.012 | 0.055 |
| 210 | 209 | 100 000 | 0.012 | 0.031 | 0.032 | 0.089 |
| 2 010 | 2 009 | 10 000 | 0.011 | 0.049 | 0.035 | 0.049 |
| 146 (mesh) | 6 891 | 20 000 | 0.008 | 0.027 | 0.023 | 0.108 |
| 578 (mesh) | 93 329 | 10 000 | 0.030 | 0.285 | 0.100 | 0.579 |

By the time one thread takes per system, the RTX card does the work of 14
to 48 threads of its CPU and the integrated Radeon that of 6 to 23 threads
of its own: a machine with fewer cores than that and such a GPU gains from
`device=`, these two do not. The CPU is the default for circuit analyses.

### A circuit of foundry transistors

`scripts/bench_ihp_counter.py` times the counter of
`examples/ihp_counter.py`: 182 PSP 103 transistors of the IHP kit in its own
flip-flops and gates, 19 ns, 4183 time points at the default tolerances. On
a machine with 128 hardware threads, best of three, from the netlist to the
end of the transient (reading the kit's files included):

| | Time |
|---|---|
| electronsim, as it comes (eight threads for the models) | 1.8 to 2.3 s |
| electronsim, one thread | 4.3 s |
| electronsim, two threads | 3.1 s |
| electronsim, four threads | 2.5 s |
| electronsim, sixteen threads | 2.2 s |
| ngspice 45.2 (several threads for the models) | 2.9 s |

The two programs take the same number of time points here (4183 and 4036)
and agree on the counts and, within 0.03 %, on the delays
([validation](validation.md)). The evaluation of the models is most of the
work, which is why it runs on several threads; more than eight wait for one
another on a circuit of this size.

## Roadmap

In the order planned:

1. More of what foundry kits use: a VBIC bipolar transistor (the HBTs of the
   IHP kit), and the BSIM families through the OSDI interface checked
   against ngspice as PSP is.
2. Batches on a GPU beyond frequency sweeps: the device models evaluated
   there, so that operating points and transients of Monte Carlo batches run
   on it. The measurement below sets the bar: a GPU thread per system only
   matches some tens of CPU threads.
3. `.measure`.
4. Co-simulation with atomsim: a MEMS device as a circuit element with its
   mechanics solved alongside.

The ngspice manual describes experimental time-domain shooting for autonomous
circuits. Xyce documents harmonic balance for driven circuits with multiple
independent tones. [ngspice manual, §1.2.8](https://ngspice.sourceforge.io/docs/ngspice-43-manual.pdf#page=40) · [Xyce Users’ Guide, §7.7](https://xyce.sandia.gov/files/xyce/Xyce_Users_Guide_7.7.pdf#page=110)
