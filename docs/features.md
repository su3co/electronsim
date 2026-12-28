# Features and roadmap

Where electronsim 0.1.3 stands against the circuit simulators used in
integrated-circuit design (ngspice, Xyce, and the commercial SPICE engines):
**yes** (implemented and validated), **partly**, or **no**.

## Netlist language

| Capability | electronsim |
|---|---|
| SPICE elements `R C L K V I E G F H B T O Y P D Q J Z M S W X`, and `N` for compiled models | yes |
| `.model`, nested `.subckt` with parameters, `.param`, expressions | yes; the circuit temperature is `temper` or `temp` in an expression |
| `.global_param` (Xyce) | yes, read as `.param`: every parameter may depend on the temperature |
| `.include`, `.lib` sections, `.global`, `.temp`, `.options` | yes |
| `.if`, `.elseif`, `.else`, `.endif` | yes |
| Foundry model files for ngspice, read unmodified | partly: the IHP SG13G2 files with the kit's compiled models, and the transistors of sky130 and gf180mcu with BSIM4 compiled from Verilog-A ([compact models](guide/compact-models.md)) |
| `.ic`, `.nodeset`, `uic` | yes |
| Behavioural sources (`B`), `value = {...}` on `E` and `G`, `POLY`, `TABLE`, `.func` | yes, with exact derivatives; `ddt(x)`, `hertz` in the small-signal analyses; a resistance, capacitance or inductance given by a formula of voltages and currents; no `idt` |
| Ideal transmission line (`T`) | yes |
| Lossy transmission line (`O` with an `ltra` model, `Y` with a `txl` model) | yes: r, l, g and c per length, constant over frequency; the telegraph equations in small-signal analyses, a fitted recursive convolution in time; its thermal noise |
| S-parameter blocks from Touchstone files (`YLIN`) | yes: the file in small-signal analyses, a fitted passive model of delays and rational functions in the operating point and transient analyses; the noise parameters of a two-port file in noise analyses, not in transient noise |
| Coupled lines (`P` with a `cpl` model) | yes: any number of conductors with the matrices r, l, g and c per length; modes without losses, the matrix equations in small-signal analyses, one fitted passive model in time; their thermal noise |
| Lines `U` and the W-element | no |
| `.measure` for transient, AC, DC, noise and S-parameter analyses; `.four` | yes, with the forms of the ngspice manual, `DERIV` included; `ERR` no |
| `.step` over a parameter, the temperature, an element or a model, in the forms of LTspice, PSpice and Xyce; `.temp` with several temperatures | yes; not over the rows of a `.data` table, nor over the waveform of a source |
| `.control` scripts | no (the Python API takes their place) |
| HSPICE forms | partly: those the [netlist guide](guide/netlists.md) names (numbers such as `1.5x` and `1d3`, `$` comments, functions in `.param`, `.options scale`, `vcvs` and `vccs` with `min` and `max`, the waveforms `pu` and `pl`) |
| Spectre netlist language | no: a line of it is refused with a message that names the language |

## Device models

| Capability | electronsim |
|---|---|
| Diode with charge storage and breakdown | yes, with the level-1 equations of ngspice: the breakdown placed by its current (`bv`, `ibv`, `nbv`), high injection (`ik`, `ikr`), recombination (`isr`, `nr`), a side wall with its own current and capacitance (`jsw`, `ns`, `cjp`, `php`, `mjsw`, the perimeter `pj`) |
| Bipolar transistor, VBIC, HICUM, MEXTRAM built in | no. A VBIC card (level 4 or 9) is simulated with VBIC compiled from Verilog-A when that library is loaded ([how](guide/compact-models.md#kits-written-for-built-in-models)); a card of another level is refused, not read as Gummel-Poon |
| Resistor whose value is a formula of voltages; capacitor from its geometry and a model (`cj`, `cjsw`) | yes |
| Bipolar transistor, Gummel-Poon | yes, with the base resistance falling with the current and a substrate junction; the excess phase (`ptf`) acts in the analyses over frequency only |
| JFET (`J`, level 1) and MESFET (`Z`, level 1 of Statz et al.) | yes, with the equations of ngspice; other levels are refused by their level |
| MOSFET level 1 | Meyer capacitances by default, conserved terminal charges with `capmod=1` |
| Cryogenic four-terminal MOSFET | `CRYOEKV` with JSON cards, charge-conserving transient, AC, and selectable grid or measurement-transferred channel and flicker noise for all committed library lengths and corners. Independent uniform and local meshes agree within 4.63% on the 4.2 K noise spectra at all 40 biases. [Cold circuits](guide/device-simulation.md#circuits-with-an-extracted-card) · [Mesh comparison](guide/device-simulation.md#42-k-spatial-convergence) |
| MOSFET levels 2 and 3 | yes, with the equations of ngspice (short and narrow channels, field-dependent mobility, velocity saturation, weak inversion) and exact derivatives; Meyer capacitances |
| BSIM3, BSIM4 built in | no. A BSIM4 card (level 14 or 54, also in bins of length and width) is simulated with BSIM4 compiled from Verilog-A when that library is loaded: the transistors of the sky130 and gf180mcu kits run from the kits' files, within 5e-4 of ngspice's built-in BSIM4 in the drain currents ([how, and what differs](guide/compact-models.md#kits-written-for-built-in-models)) |
| Three-dimensional silicon device simulation | Classical isothermal Poisson and drift–diffusion on tensor grids with CPU and double-precision GPU linear solvers (CUDA, Vulkan), including interface traps, band tails, surface mobility and quasi-static contact capacitances. Extruding a planar MOSFET reproduces every signed capacitance entry within 2.37e−11 relative over the tested transfer curves. [Volume devices](guide/device-simulation.md#three-dimensional-devices) |
| Trench-isolated MOSFET and gate-all-around wire | Reducing active width from 1 µm to 150 nm lowers the simulated threshold by 26.1 mV at 300 K and 53.8 mV at 4.2 K. The gated wire with a 3.5 meV band tail gives 8.416 mV/dec at 0.1 K over a transfer with zero retried steps. [Device checks](guide/device-simulation.md#what-was-checked) |
| Compact models compiled from Verilog-A (OSDI 0.3 and 0.4: PSP, BSIM-BULK, BSIM-CMG, BSIM-SOI, HiSIM, HICUM, ...) | yes; checked against ngspice on the IHP SG13G2 open kit, whose transistors, resistors and varactors are PSP 103, r3_cmc and MOSVAR models compiled by OpenVAF (within 0.03 % in DC, small-signal, transient and noise analyses, [validation](validation.md)), and on a hand-written library; other model families go through the same interface and have not been run |
| Temperature dependence | the MOSFET levels 1 to 3 as in ngspice (gain, surface potential, threshold, junction currents, potentials and capacitances); diode and bipolar transistor: saturation currents, gain, junction potentials and capacitances, and the diode card's coefficients of breakdown, resistance, transit time and grading. Junctions carry current at any temperature above absolute zero, also below about 10 K, where their saturation current is smaller than the smallest double |

Foundry design kits describe their transistors with PSP or BSIM (bulk
CMOS) or BSIM-CMG (FinFET), as Verilog-A that OpenVAF compiles to an OSDI
library. One such kit runs: the IHP SG13G2 open kit, from its own model
files and its own standard cells ([compact models](guide/compact-models.md)),
except its bipolar transistors, which are VBIC models.

## Analyses

| Capability | electronsim |
|---|---|
| Operating point with gmin stepping (nodes, then devices), source stepping and a pseudo-transient, each with steps that follow the iterations | yes |
| DC sweep of one or two sources, resistors or the temperature | yes |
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
| Three-dimensional drift–diffusion | Sparse LU below 20,000 volume points and two-level GMRES on larger grids. Automatic device selection uses an eligible GPU (a CUDA device, else a discrete double-precision Vulkan adapter) for iterative grids from 48,000 points. On a 1,012,564-point wire the card through Vulkan and 16 CPU threads took 16.25 and 80.10 s end to end, with 347 requested-bias iterations on both. The one-minute host load went from 31.21 to 40.28. [Cost by solver stage](guide/device-simulation.md#cost-of-a-three-dimensional-bias-point) |
| A circuit of linear elements solves each time step once and keeps its factorisation while the step is unchanged | yes |
| Parallel batches | yes, one circuit per thread |
| Parallel device evaluation within one circuit | yes for compiled models: from 48 devices on, the evaluations of one Newton iteration run on up to eight threads (`ELECTRONSIM_THREADS`), with the same numbers as on one |
| Time step from the local error | yes, as in SPICE: what a step leaves in the charge at every node and the flux of every inductor, relative to the largest charge and flux there so far, with `reltol` and `trtol`; the first step and those after a corner too |
| GPU for circuit analyses | frequency sweeps and Monte Carlo batches of them, as batches of systems on a GPU, in double precision (CUDA: NVIDIA; Vulkan: NVIDIA, AMD, Intel) or in pairs of single-precision numbers refined in double precision (Metal: Apple); verified against the CPU; an NVIDIA or AMD GPU does the work of a few to a few tens of CPU threads, so it gains against few cores and not against many, and an Apple GPU that of a few (below); circuit operating points and transients run on the CPU |
| Fast-SPICE table models, partitioning | no |

### The linear solver

Every Newton iteration and every time step factorises a matrix with the
same pattern and new numbers. For the matrices of circuits (a few entries
per row, little fill-in) electronsim records one factorisation, pivot search
included, as a program of index arrays and replays it on the new numbers.
The program is plain data, so the same replay runs on the cores of the CPU
for a batch and, one system per thread, on a GPU (below).

The small-signal equations (frequency sweeps, noise, S-parameters, poles
and zeros, transfer functions) are solved once, with nothing after them
that would correct a solution, so each of their solutions is refined once:
the residual of the matrix as it was stamped is solved with the same
factors and added. The step answers a loss that no pivot rule sees. An
elimination ordered for sparsity removes the current of an inductor first,
which adds its admittance `1/(j w L)` to the capacitance at its nodes; where
that admittance is 10^4 to 10^6 times the larger, as in a ladder below its
cut-off, the capacitance keeps its leading digits only, and at a resonance
of quality factor Q the response depends on it Q times over. A ladder of
1000 sections at Q = 10^4 came out with seven digits; refined, the sweep
holds the closed form to 1e-11, the accuracy of an elimination that keeps
the inductor currents to the end. The refinement is one more substitution
and one product with the matrix per solution (Skeel 1980; Arioli, Demmel and
Duff 1989; what LAPACK's expert drivers and UMFPACK do).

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
of systems with one pattern, and `device="cuda:0"`, `device="vulkan:0"` or
`device="metal:0"` (in `Circuit.ac`, in `Circuit.monte_carlo` with
`analysis="ac"`, `--device` on the command line) gives them to a GPU: one
thread per system fills its matrix, replays the recorded factorisation,
solves and refines the solution once, as the CPU does, in double precision.

| Device string | GPUs | Kernels |
|---|---|---|
| `cuda:N` | NVIDIA, of compute capability 8.0 or later (Ampere, Ada, Hopper, Blackwell), with the driver of CUDA 13 (version 580 or later) | Rust compiled to PTX (cuda-oxide), crate `electronsim-cuda` |
| `vulkan:N` | AMD, NVIDIA and Intel, through a Vulkan driver with double precision | WGSL through wgpu, crate `electronsim-wgpu` |
| `metal:N` | Apple | WGSL through wgpu, in pairs of single-precision numbers (below), crate `electronsim-wgpu` |

`electronsim.devices()` and `electronsim info` list what a machine has. The
Linux wheels carry the CUDA and Vulkan backends, the Windows wheel the
Vulkan one and the macOS wheels the Metal one; the drivers are opened at run
time, so a wheel also runs on a machine without a GPU. The volume solve of
the device simulator needs double precision on the GPU and takes a CUDA or a
Vulkan device, not an Apple one.

The device named is the one used. A device string that names nothing usable
is refused with the string and the reason: an index past the devices of the
machine, no NVIDIA driver or one older than the kernels, a GPU older than
the kernels' target, a Vulkan driver without double precision, an interface
the build has not. What a device cannot take is solved on the CPU, to the
same accuracy, and said: a `RuntimeWarning` in Python, a warning of the
command. That is a system whose recorded pivots do not hold (it is solved
with a pivot search of its own), and the whole of a circuit with a
transmission line or an S-parameter block, of a large mesh, or with a
factorisation of more than 100 000 updates. All devices keep a dispatch
short (the systems go in chunks sized from the measured time of the chunk
before) and check that every chunk ran in full before its numbers are used.

A GPU is opened at its first use and kept for the calls that follow in the
same process: opening one takes a tenth to half a second, which a
sequence of short sweeps would otherwise pay each time. An idle process
therefore holds a few hundred megabytes of the GPU's memory until it exits
or calls `electronsim.release_gpus()`. Batches of several threads on one GPU
run one after another. A GPU that has reported an error is opened afresh for
the next call.

No GPU interface works in a process forked from one that has used it: the
copy has the memory of the driver but not its threads. The GPU is refused
there with that reason. With Python's `multiprocessing`, start the workers
with `spawn`.

The CUDA kernels are committed as PTX (`crates/electronsim-cuda/ptx`), so a
build needs no kernel compiler. `scripts/build_kernels.sh` rebuilds them
from `kernels/cuda` with the cuda-oxide toolchain (`cargo oxide`, Rust
1.99.1 with `rustc-dev`, CUDA 13), and `kernels/tools/check_artifacts.sh`
compares the committed PTX with a fresh build. The PTX targets `sm_80`, so
one file serves GPUs from Ampere to Blackwell. `ELECTRONSIM_PTX` and
`ELECTRONSIM_VOLUME_PTX` name another PTX file to load at run time without
relinking. The WGSL kernels need no build step.

#### Apple GPUs

Metal has no double precision. On `metal:N` the kernels carry every number
as the unevaluated sum of two single-precision numbers, which holds about 47
bits against the 53 of double precision, and factor and solve with those.
The residual `b - A x` is computed on the CPU in double precision and
solved for again until the correction is below 2^-27 of the solution (at
least once, as on the other devices) and every equation is satisfied to the
rounding of its own terms. A solution is therefore as accurate as the CPU's,
also at a sharp resonance, where single precision alone does not converge. A
system that does not settle is solved on the CPU, with the warning above.
The range of a single-precision number is not the range of the result: a
line that attenuates by 1e-280 is solved in stages and holds its digits to
the far end. Below that an entry loses digits, and below about 1e-290 it may
be returned as zero.

A shader compiler that reorders floating-point arithmetic would undo the
pairs. Metal's does by default, and the kernels are written so that it
cannot; a self-test when the GPU is opened measures the accuracy of a first
solution and refuses the GPU if it is that of single precision. The
environment variable `ELECTRONSIM_DOUBLE_WORD=1` selects the same kernels on
a Vulkan device, which is how they are tested on machines without an Apple
GPU.

#### Accuracy and speed

The GPUs agree with the CPU to rounding: tests of `electronsim-wgpu` on an
NVIDIA RTX PRO 6000 and, through Metal, on an Apple GPU of the M4 family,
tests of `electronsim-cuda` on the RTX card, the sweep test of the Python
package on both. An AMD Radeon 8065S and an NVIDIA GB10 under arm64 Linux
passed the same tests through Vulkan with the kernels as they were before
these refined their solutions. `cargo run --release -p
electronsim-cli --features cuda,vulkan --example batch_bench -- cuda:0
vulkan:0` solves the same batches on the CPU and on the devices named (an
amplifier with a ladder behind it at three sizes, then two meshes; samples
times frequencies; seconds, best of three, a GPU's with the transfer of the
results). With eight CPU threads and the RTX card:

| Unknowns | Updates of the factorisation | Systems | 8 CPU threads | CUDA | Vulkan |
|---|---|---|---|---|---|
| 20 | 19 | 400 000 | 0.047 | 0.043 | 0.053 |
| 210 | 209 | 100 000 | 0.139 | 0.018 | 0.050 |
| 2 010 | 2 009 | 10 000 | 0.143 | 0.081 | 0.099 |
| 146 (mesh) | 6 891 | 20 000 | 0.056 | 0.018 | 0.043 |
| 578 (mesh) | 93 329 | 10 000 | 0.214 | 0.236 | 0.329 |

Against all the threads of the two machines, before the kernels refined
their solutions (a refinement adds a residual and a second substitution to
every system, on the CPU and on the GPU alike), through Vulkan:

| Unknowns | Updates of the factorisation | Systems | 128 CPU threads | RTX PRO 6000 | 32 CPU threads | Radeon 8065S |
|---|---|---|---|---|---|---|
| 20 | 19 | 400 000 | 0.007 | 0.031 | 0.012 | 0.055 |
| 210 | 209 | 100 000 | 0.012 | 0.031 | 0.032 | 0.089 |
| 2 010 | 2 009 | 10 000 | 0.011 | 0.049 | 0.035 | 0.049 |
| 146 (mesh) | 6 891 | 20 000 | 0.008 | 0.027 | 0.023 | 0.108 |
| 578 (mesh) | 93 329 | 10 000 | 0.030 | 0.285 | 0.100 | 0.579 |

By the time one thread takes per system, the RTX card does the work of 14
to 48 threads of its CPU through Vulkan and the integrated Radeon that of 6
to 23 threads of its own; through CUDA the RTX card is 1.2 to 2.8 times as
fast as through Vulkan. A machine with fewer cores than that and such a GPU
gains from `device=`, a workstation with more cores does not.

An Apple GPU emulates double precision and shares the memory of its CPU. The
same batches on an Apple M4 family chip (GPU of 16 cores), with
`--features metal` and `metal:0`:

| Unknowns | Updates of the factorisation | Systems | 8 CPU threads | Metal |
|---|---|---|---|---|
| 20 | 19 | 400 000 | 0.056 | 0.072 |
| 210 | 209 | 100 000 | 0.135 | 0.189 |
| 2 010 | 2 009 | 10 000 | 0.136 | 0.551 |
| 146 (mesh) | 6 891 | 20 000 | 0.038 | 0.070 |
| 578 (mesh) | 93 329 | 10 000 | 0.188 | 0.394 |

It does the work of two to six of its CPU threads, so a Monte Carlo batch,
which runs on all the cores without `device=`, gains nothing there. A single
sweep does: without `device=`, `Circuit.ac` runs its frequencies one after
another on one core, and `metal:0` took between 0.3 and 0.85 of that time on
sweeps of 5000 to 200 000 frequencies over circuits of 12 to 2012 unknowns.
The CPU is the default for circuit analyses.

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
3. Co-simulation with atomsim: a MEMS device as a circuit element with its
   mechanics solved alongside.

The ngspice manual describes experimental time-domain shooting for autonomous
circuits. Xyce documents harmonic balance for driven circuits with multiple
independent tones. [ngspice manual, §1.2.8](https://ngspice.sourceforge.io/docs/ngspice-43-manual.pdf#page=40) · [Xyce Users’ Guide, §7.7](https://xyce.sandia.gov/files/xyce/Xyce_Users_Guide_7.7.pdf#page=110)
