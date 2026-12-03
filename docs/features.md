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
| S-parameters of a circuit (`.sp` between RF ports, or between named nodes from Python), written as a Touchstone file | yes: each port with its own reference resistance |
| Pole-zero | yes, for circuits of lumped elements up to a few thousand unknowns |
| Sensitivity, distortion | no |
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
