# Analyses

## Operating point

`.op`, `ckt.op()`. Newton's method on the circuit equations with the voltage
limiting of SPICE on every junction and gate. When it does not converge from
the start, electronsim tries gmin stepping (a conductance from every node to
ground, removed decade by decade), then source stepping (the sources ramped
from zero); the result says which one succeeded. `.nodeset` gives a first
guess.

After `op()`, `res.devices` holds, for every transistor and diode, its bias,
currents, transconductances and capacitances: for a MOSFET `vgs vds vbs id
vth vdsat gm gds gmbs region cgs cgd cgb`.

A circuit with many nodes gives its signals at once:
`res.signals(names)` is an array with a row per name (the voltages of a
mesh, say, reshaped to a map), after any analysis.

## DC sweep

`.dc source start stop step [source2 start stop step]`,
`ckt.dc(source, start, stop, step, source2=(...))`. Each point starts from the
solution of the previous one.

## AC

`.ac dec|oct|lin points fstart fstop`, `ckt.ac(...)`. The circuit is
linearised at its operating point; the sources with an `ac` magnitude drive
it. Signals are complex. `ckt.ac(..., device="vulkan:0")` solves the
frequencies as one batch on a GPU with double precision
(`electronsim.devices()` lists them); the answers are the same, and on a
CPU with many cores the CPU is the faster ([features](../features.md)).

## Transient

`.tran tstep tstop [tstart [tmax]] [uic]`, `ckt.tran(tstep, tstop, ...)`.
Trapezoidal integration with a variable step: the step follows the local
error, estimated from the distance between the solution and its
extrapolation, and lands on every corner of a source waveform, after which it
restarts with a short backward-Euler step. `tmax` bounds the step (by default
the smaller of `tstep` and a fiftieth of the run). The result holds the time
points the integrator chose.

Select second-order Gear integration with `.options method=gear`. It uses two
accepted charge or flux values and their actual step lengths. The first
step and the first step after a source corner use backward Euler. For example,
`es.Circuit("R1 out 0 1k\nC1 out 0 1u ic=1\n.options method=gear").tran(1e-5, 1e-3, uic=True)`
discharges a capacitor for one time constant.

The run starts from the operating point with the sources at their value at
time zero; with `uic` it starts from `.ic` and the `ic=` of capacitors and
inductors instead.

![An inverter: transfer curve and switching](../img/inverter.svg)

## Noise

`.noise v(out[,ref]) source dec|oct|lin points fstart fstop`,
`ckt.noise(output, source, ...)`. At each frequency the adjoint system gives
the transfer from every noise source to the output: thermal noise of
resistors and series resistances, shot noise of junction currents, flicker
noise (`kf`, `af`), channel noise of MOSFETs. Signals: `onoise` (output
density, V^2/Hz), `inoise` (referred to the input source), `gain2`, and
`onoise(device:kind)` for each source; `res.meta` holds the densities
integrated over the band.

## Transfer function

`.tf v(out[,ref]) source`, `ckt.tf(output, source)`: the DC small-signal
gain, the resistance seen by the source and the resistance at the output.

## Poles and zeros

`.pz v(out[,ref]) source`, `ckt.pz(output, source)`: the poles and zeros of
the small-signal transfer function from an independent source to an output
voltage, at the operating point, in rad/s, with the gain at zero frequency.

```python
import electronsim as es

# two gain stages and a compensation capacitor between them
ckt = es.Circuit("""
Vin in 0 dc 0 ac 1
G1 0 a in 0 1m
R1 a 0 100k
C1 a 0 1p
G2 0 out a 0 -10m
R2 out 0 10k
C2 out 0 5p
Cc a out 2p
""")
pz = ckt.pz("v(out)", "vin")
print([f"{abs(p):.4g}" for p in pz.poles_hz], [f"{z.real:.4g}" for z in pz.zeros_hz], f"{pz.gain:.0f}")
```

```text
['7814', '1.907e+08'] ['7.958e+08'] -10000
```

The capacitor splits the poles (7.8 kHz and 191 MHz) and feeds forward: a
zero in the right half-plane at `gm2 / Cc`. `pz.at(frequencies)` is the
transfer function from the poles, the zeros and the gain; it agrees with the
AC analysis of the same circuit to eight digits.

The linearised circuit is `(G + s C) x = b u`. The poles are the finite
eigenvalues of that matrix pencil and the zeros those of the pencil with the
input and the output added; each candidate is then polished on the circuit's
own sparse matrix and kept only if the circuit has a root there, which
removes the eigenvalues at infinity that rounding makes finite. The
eigenvalue step works on dense matrices, so the analysis is for circuits of
up to a few thousand unknowns, and of lumped elements: a transmission line
or an S-parameter block has no finite set of poles.

## S-parameters

`ckt.sparameters(ports, sweep, points, fstart, fstop, z0=50)` gives the
scattering parameters of the circuit seen from its ports at the operating
point: each port is a node (against ground) or a pair of nodes, and every
port has the reference resistance `z0`. Each port is terminated in `z0` and
driven in turn; the result is `SParameters`, with `sp.s[k, i, j]`, entries
by name and a Touchstone writer:

```python
import electronsim as es

# third-order Butterworth low-pass, 1 GHz, 50 ohm
ckt = es.Circuit("""
C1 a 0 3.1831p
L1 a b 15.9155n
C2 b 0 3.1831p
""")
sp = ckt.sparameters(["a", "b"], "lin", 40, 0.1e9, 4e9)
k = abs(sp.frequency - 1e9).argmin()
print(round(float(abs(sp["s21"][k]) ** 2), 3))    # half the power at the cut-off
```

```text
0.5
```

A netlist names its ports itself: a voltage source written with
`portnum N [z0 R]` is an RF port, a source behind its reference resistance
(50 ohm unless `z0` says otherwise) in every analysis, and `.sp` gives the
S-parameters between the ports, each referred to its own `z0`:

```spice
amplifier between two 50 ohm ports
V1 in 0 dc 1 portnum 1
V2 out 0 dc 0 portnum 2
...
.sp dec 20 10meg 10g
```

`ckt.sparameters(None, sweep, points, fstart, fstop)` runs the same analysis
from Python. The table of the analysis has the signals `s11`, `s21`, ...;
with `--out` the command line also writes a Touchstone file when the ports
share one reference resistance.

`sp.write("filter.s2p")` writes the file, `es.SParameters.read(path)` reads
one, and `sp.block(name, nodes, path)` writes it and returns the `YLIN` line
that puts the network in another circuit ([netlists](netlists.md#transmission-lines-and-s-parameter-blocks)).
`es.SParameters(frequency, s, z0)` takes arrays from elsewhere, for example
the S-parameters a field solver computed.

## Tolerances

`reltol` (0.001), `vntol` (1 uV) and `abstol` (1 pA) bound the Newton
updates, `trtol` (7) scales the accepted time-step error, `gmin` (1e-12 S) is
the conductance across every junction: the SPICE options, with the SPICE
defaults.
