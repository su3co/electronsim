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

## Tolerances

`reltol` (0.001), `vntol` (1 uV) and `abstol` (1 pA) bound the Newton
updates, `trtol` (7) scales the accepted time-step error, `gmin` (1e-12 S) is
the conductance across every junction: the SPICE options, with the SPICE
defaults.
