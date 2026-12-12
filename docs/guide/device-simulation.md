# Device simulation

`electronsim.device` simulates the transistor itself: the cross-section of a
MOSFET, or a stack of layers, with Poisson's equation and the continuity
equations of electrons and holes solved on a grid. It gives the current of
every contact at every bias point, from room temperature down to 0.1 K.

```python
import numpy as np
from electronsim import device

cold = device.mosfet(
    temperature=4.2,
    physics={"tail_width": 0.0035},
    bias=[{"drain": 0.05}] + device.sweep("gate", np.linspace(0, 1.2, 61)),
)
print(cold.swing())                     # 9.2 mV per decade below threshold
print(cold.log10_current("drain")[1])   # -41.2: the current at 0 V on the gate
print(cold.current("drain")[-1])        # 7.4e-5 A at 1.2 V
```

Lengths are in cm, densities in cm^-3, energies in eV, voltages in V and
temperatures in K. Currents are in amperes for the width of the device (1 um
unless `width` says otherwise), and per cm^2 for a stack.

## Why it runs cold

At 4.2 K the thermal voltage is 0.36 mV. A carrier density changes by a
factor of ten every 0.83 mV, the minority density of doped silicon is near
10^-1390 cm^-3, and a current below threshold is far under the smallest
double (10^-308). A simulator that stores densities as numbers needs 80- or
128-bit arithmetic for this and usually stops near 77 K.

Here every density is kept as its logarithm, the flux between two grid points
is written as a product of an exponential and a bounded factor, and each
equation is divided by its largest term. Nothing overflows or underflows in
ordinary double precision, and a current of 10^-337 A is still resolved:
`log10_current` returns its size where `current` can only say 0.

## The default transistor, from 300 K to 0.1 K

`examples/cryo_mosfet.py` sweeps the gate of the default n-channel transistor
(250 nm long, 2.5 nm of oxide, 5e17 cm^-3 in the substrate) at 50 mV on the
drain, 61 bias points on a grid of 3330 points:

```text
    T (K)  tail (meV)  log10 Id(0 V)  swing (mV/dec)  Id(1.2 V) (uA/um)  time (s)
    300.0         0.0           -8.9           70.98              74.25      2.10
     77.0         0.0          -24.3           17.52              74.01      2.14
      4.2         0.0         -336.6            0.95              73.91      3.53
    300.0         3.5           -8.9           71.01              74.33      2.04
     77.0         3.5          -24.0           17.52              74.09      2.20
      4.2         3.5          -41.2            9.20              74.11      2.68
      1.0         3.5          -41.2            9.21              74.12      3.07
      0.1         3.5          -41.2            9.21              74.12      3.98
```

Without band tails the swing follows the temperature, down to 0.95 mV per
decade at 4.2 K. Measured transistors do not do that: their swing stops
falling near 40 K. An exponential tail of states below each band edge
(`tail_width`, here 3.5 meV) reproduces it: the swing stays at 9.2 mV per
decade from 4.2 K to 0.1 K.

The current at 1.2 V is the same at every temperature because the mobility is
a constant in this version (see below): it is not what a real transistor
does when cooled.

## Structures

`device.mosfet(temperature, bias, **structure)` is a planar bulk MOSFET with
the contacts `source`, `drain`, `gate` and `body`:

| Name | Meaning | Default |
|---|---|---|
| `channel` | `"n"` or `"p"` | `"n"` |
| `gate_length` | distance between the junctions at the surface | 250e-7 |
| `oxide_thickness`, `oxide_permittivity` | the gate insulator | 2.5e-7, 3.9 |
| `substrate_doping` | doping of the substrate | 5e17 |
| `well_doping`, `junction_depth`, `lateral_spread` | source and drain | 1e20, 50e-7, 0.7 |
| `gate_barrier` | work function of the gate above the electron affinity of silicon (V) | doped polysilicon |
| `width` | width of the transistor | 1e-4 |
| `surface_spacing`, `junction_spacing`, `growth`, `coarsest` | the grid | |

`device.stack(temperature, layers, bias, top="top", bottom="bottom")` is a
stack of layers in one dimension, each `{"material": "silicon" | "oxide" |
"insulator", "thickness": ..., "donors": ..., "acceptors": ...}`: a
resistor, a junction diode, a MOS capacitor.

```python
diode = device.stack(
    300.0,
    [{"material": "silicon", "thickness": 2e-4, "acceptors": 1e17},
     {"material": "silicon", "thickness": 2e-4, "donors": 1e17}],
    device.sweep("p", np.linspace(0.3, 0.6, 7)),
    top="p", bottom="n",
)
print(diode.current("p"))   # A/cm^2
```

## Bias points

`bias` is a list of bias points solved in order, each the voltage of some
contacts by name. A contact a point leaves out stays where it was (0 V at
first). `device.sweep("gate", values, drain=0.05)` writes the points of a
sweep. Between two points the solver takes the whole step when it can and
halves it when it cannot; `result.points[k]["effort"]` says what each point
took.

## Physics

`physics` is a dictionary; what it leaves out keeps its default.

| Name | Meaning | Default |
|---|---|---|
| `statistics` | `"fermi"` (Fermi-Dirac) or `"boltzmann"` | `"fermi"` |
| `incomplete_ionization` | dopants freeze out; the dopant level moves to the band edge as the doping approaches the metallic density | on |
| `tail_width`, `tail_states`, `tail_mobile` | exponential band tails | 0 (none) |
| `electron_mobility`, `hole_mobility` | constant low-field mobilities, cm^2/(V s) | 400, 150 |
| `velocity_saturation` | the drift velocity saturates with the field along the current | on |
| `recombination` | Shockley-Read-Hall recombination when both carriers are solved | on |
| `band_gap`, `nc`, `nv`, `permittivity` | overrides of the silicon values at the temperature of the run | |

The gap, the densities of states, the permittivity and the saturation
velocities of silicon follow the temperature.

## What was checked

`cargo test --release -p electronsim-device` runs these against closed forms:

- a doped bar obeys Ohm's law to 1e-9;
- a junction diode follows the ideal law within 5 %;
- the charge of a MOS capacitor satisfies the first integral of Poisson's
  equation within 1 % at 300 K, 77 K, 4.2 K and 0.1 K, in accumulation,
  depletion and inversion;
- the swing of the transistor follows `ln(10) kT/q` times its body factor at
  300 K, 77 K, 4.2 K and 1 K, and a band tail holds it up;
- a cold transistor is swept into strong inversion at 4.2 K and 1 K.

It has not yet been compared with measured transistors or with another
device simulator.

## What it does not do yet

- The mobility is a constant: no dependence on temperature, doping or the
  field across the channel, so on-currents are not those of a real process.
- No quantum confinement in the inversion layer, no interface traps, no
  self-heating, no tunnelling or impact ionisation.
- Steady state only: no capacitances, small-signal, transient or noise.
- Silicon in two dimensions, on the CPU.

From Rust the same simulator is the crate `electronsim-device`
(`electronsim_device::spec::run` takes the specification as a struct,
`run_json` as JSON).
