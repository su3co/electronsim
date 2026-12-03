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

## DC sweep

`.dc source start stop step [source2 start stop step]`,
`ckt.dc(source, start, stop, step, source2=(...))`. Each point starts from the
solution of the previous one.

## AC

`.ac dec|oct|lin points fstart fstop`, `ckt.ac(...)`. The circuit is
linearised at its operating point; the sources with an `ac` magnitude drive
it. Signals are complex.

## Transient

`.tran tstep tstop [tstart [tmax]] [uic]`, `ckt.tran(tstep, tstop, ...)`.
Trapezoidal integration with a variable step: the step follows the local
error, estimated from the distance between the solution and its
extrapolation, and lands on every corner of a source waveform, after which it
restarts with a short backward-Euler step. `tmax` bounds the step (by default
the smaller of `tstep` and a fiftieth of the run). The result holds the time
points the integrator chose.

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
