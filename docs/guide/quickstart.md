# Quick start

```bash
pip install electronsim
```

The package holds the Python API used below and the `electronsim` command
([command line](../reference/cli.md)); there are wheels for Linux, macOS and
Windows, for Python 3.10 and newer.

| Wheel | GPU backends in it |
|---|---|
| Linux | CUDA (NVIDIA, driver for CUDA 13) and Vulkan (AMD, NVIDIA, Intel) |
| Windows | Vulkan (AMD, NVIDIA, Intel) |
| macOS | Metal (Apple), for frequency sweeps |

The drivers are opened at run time: a wheel also runs on a machine without a
GPU, and nothing has to be installed for a GPU beyond its own driver. CUDA
needs an NVIDIA GPU of compute capability 8.0 or later (Ampere, Ada, Hopper,
Blackwell) and the driver of CUDA 13 (version 580 or later). Vulkan computes
in double precision, so it needs a GPU whose driver offers it. An Apple GPU
has no double precision: `metal:0` reaches the accuracy of the CPU in
another way and does the work of a few CPU cores
([features](../features.md)).
`electronsim.devices()` and `electronsim info` list what a machine has; the
CPU is the default everywhere, and a GPU is used when it is named
(`device="cuda:0"`), or by the three-dimensional device simulator for large
grids ([device simulation](device-simulation.md)).

## A circuit

```python
import electronsim as es

ckt = es.Circuit("""
V1 in 0 dc 1 ac 1
R1 in out 1k
C1 out 0 1n
""")
print(ckt.nodes, ckt.devices)
```

```text
['0', 'in', 'out'] ['v1', 'r1', 'c1']
```

The text is a SPICE netlist without its title line. `es.Circuit.from_file`
reads a netlist file, whose first line is the title, as in every SPICE.

## Analyses

Each analysis is a method that returns a `Result`: signals by name over a
sweep.

```python
print(ckt.op()["v(out)"])

ac = ckt.ac("dec", 1, 1e3, 1e7)
print(ac.frequency, abs(ac["v(out)"]).round(4))
```

```text
1.0
[1.e+03 1.e+04 1.e+05 1.e+06 1.e+07] [1.     0.998  0.8467 0.1572 0.0159]
```

| Method | Returns signals over |
|---|---|
| `op()` | one point; `res.devices` holds the operating point of every transistor and diode |
| `dc(source, start, stop, step)` | the swept source, resistor or temperature (`"temp"`) |
| `ac(sweep, points, fstart, fstop)` | frequency (complex signals) |
| `tran(tstep, tstop)` | time, at the points the integrator chose |
| `noise(output, source, sweep, points, fstart, fstop)` | frequency: `onoise`, `inoise`, and one signal per noise source |
| `tf(output, source)` | `gain`, `input_resistance`, `output_resistance` |

Signals are named as in SPICE: `v(node)` and, for voltage sources and
inductors, `i(device)`.

## A transistor circuit

```python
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
print({k: float(f"{v:.4g}") for k, v in op.devices["q1"].items() if k in ("ic", "ib", "gm", "beta", "vce")})

n = amp.noise("v(c)", "vin", "dec", 1, 1e3, 1e5)
print((n["inoise"] ** 0.5 * 1e9).round(3))        # input-referred, nV per root hertz
```

```text
{'beta': 207.0, 'gm': 0.05318, 'ib': 6.647e-06, 'ic': 0.001376, 'vce': 4.156}
[0.398 0.396 0.396]
```

## Parameters

```python
ckt = es.Circuit(".param r=1k\nV1 in 0 1\nR1 in out {r}\nR2 out 0 1k\n")
print(ckt.op()["v(out)"], ckt.with_params(r=3e3).op()["v(out)"])
```

```text
0.5 0.25
```

Expressions go in braces. Parameters given to `Circuit(..., params={...})` or
`with_params` replace the values of `.param` lines.

## From the command line

```bash
electronsim amplifier.cir --out results     # runs the analyses in the file, writes CSV
electronsim mc mirror.cir --runs 10000      # Monte Carlo of its first analysis
```

Next: [netlists](netlists.md), [analyses](analyses.md),
[Monte Carlo](monte-carlo.md).
