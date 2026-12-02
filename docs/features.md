# Features and roadmap

Where electronsim 0.1.0 stands against the circuit simulators used in
integrated-circuit design (ngspice, Xyce, and the commercial SPICE engines):
**yes** (implemented and validated), **partly**, or **no**.

## Netlist language

| Capability | electronsim |
|---|---|
| SPICE elements `R C L K V I E G F H D Q M S X` | yes |
| `.model`, nested `.subckt` with parameters, `.param`, expressions | yes |
| `.include`, `.lib` sections, `.global`, `.temp`, `.options` | yes |
| `.ic`, `.nodeset`, `uic` | yes |
| Behavioural sources (`B`), `.func` | no |
| Transmission lines (`T`, `O`, `U`), JFETs, MESFETs | no |
| `.measure`, `.four`, `.step`, `.control` scripts | no (the Python API takes their place) |
| Spectre and HSPICE dialects | no |

## Device models

| Capability | electronsim |
|---|---|
| Diode with charge storage and breakdown | yes |
| Bipolar transistor, Gummel-Poon | yes, without base-resistance modulation and bias-dependent transit time |
| MOSFET level 1 | yes |
| MOSFET levels 2, 3; BSIM3, BSIM4 | no |
| BSIM-CMG, BSIM-SOI, PSP, HiSIM, EKV | no |
| Verilog-A models (OSDI, as compiled by OpenVAF) | no |
| Temperature dependence | partly: saturation currents, gain, mobility |

Foundry design kits describe their transistors with BSIM4 (bulk CMOS) or
BSIM-CMG (FinFET): running a kit is what the first roadmap item unlocks.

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
| Sensitivity, pole-zero, distortion | no |
| Periodic steady state, harmonic balance, envelope | no |
| Monte Carlo | yes, in parallel on CPU cores |
| Corners and parameter sweeps | through parameters and the Python API |

## Performance

| Capability | electronsim |
|---|---|
| Sparse LU with recorded pivoting | yes |
| Parallel batches | yes, one circuit per thread |
| Parallel device evaluation within one circuit | no |
| GPU | no |
| Fast-SPICE table models, partitioning | no |

The solver was built for the GPU step: a factorisation is recorded once as a
program of index arrays, which one GPU thread per circuit can replay. A
Monte Carlo batch of ten thousand samples then costs one launch per Newton
iteration.

## Roadmap

In the order planned:

1. BSIM4, then loading of compiled Verilog-A models (OSDI), so that open
   process design kits run.
2. The GPU engine for batches: Monte Carlo, corners and parameter sweeps of
   one topology on one GPU.
3. Behavioural sources, `.measure`, transmission lines.
4. Gear integration; periodic steady state.
5. Co-simulation with atomsim: a MEMS device as a circuit element with its
   mechanics solved alongside.
