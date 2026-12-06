# Changelog

## Unreleased

- The Windows wheel carries the Vulkan backend for frequency sweeps on a GPU
  with double precision, as the Linux wheels do. It was CPU only.
- CI runs the Vulkan kernels: the Linux test runners have Mesa's software
  Vulkan driver, and the smoke test runs a frequency sweep on it and compares
  it with the CPU (`SMOKE_SOFTWARE_GPU=1` includes software devices, which it
  otherwise leaves out).
- The command ends quietly when the program reading its output stops early
  (`electronsim --help | head`), instead of with a panic and a Python
  traceback.

## 0.1.1

- A device string (`vulkan:0`) names the same GPU for as long as the program
  runs: the driver is asked for its devices once. 0.1.0 asked at every call.
  On an NVIDIA GB10 (arm64 Linux, driver 580) the Vulkan driver stops
  reporting the GPU after about a dozen such requests in one process, and
  `vulkan:0` then named the next device, the software one: the results
  stayed right and the sweeps became slow. Runs on the CPU, the default,
  were not affected.
- The command refuses an option it does not have, an option without its
  value and a second netlist (exit status 2, nothing runs). 0.1.0 passed
  over them: a misspelt `--param` ran the netlist with the value it has.
  `electronsim --help` prints the usage.

## 0.1.0

The first release: netlists with subcircuits, formulas and conditionals;
operating point, DC, AC, transient, noise, transfer function, poles and
zeros, S-parameters; Monte Carlo; diodes, bipolar transistors, MOSFETs and
compact models compiled from Verilog-A (OSDI); transmission lines and
Touchstone blocks; frequency sweeps on a GPU through Vulkan; the Python
package with the `electronsim` command.
