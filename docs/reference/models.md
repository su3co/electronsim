# Device models

The parameters each `.model` accepts, with their defaults. Unknown
parameters are ignored with a warning (`ckt.warnings`).

## Diode: `.model name d (...)`

| Parameter | Meaning | Default |
|---|---|---|
| `is` | saturation current (A) | 1e-14 |
| `n` | emission coefficient | 1 |
| `rs` | series resistance (ohm) | 0 |
| `cjo` | zero-bias junction capacitance (F) | 0 |
| `vj` | junction potential (V) | 1 |
| `m` | grading coefficient | 0.5 |
| `tt` | transit time (s) | 0 |
| `fc` | forward-bias depletion coefficient | 0.5 |
| `bv`, `ibv` | breakdown voltage (V) and current (A) | none, 1e-3 |
| `eg`, `xti` | energy gap (eV), temperature exponent of `is` | 1.11, 3 |
| `kf`, `af` | flicker noise | 0, 1 |

Current: `i = is (exp(v / (n vt)) - 1)`; below `-bv` the reverse exponential
of breakdown. Charge: the depletion charge of the junction, linearised beyond
`fc vj`, plus `tt` times the current.

## Bipolar transistor: `.model name npn|pnp (...)`

| Parameter | Meaning | Default |
|---|---|---|
| `is` | transport saturation current (A) | 1e-16 |
| `bf`, `br` | forward and reverse current gain | 100, 1 |
| `nf`, `nr` | emission coefficients | 1, 1 |
| `vaf`, `var` | Early voltages (V) | infinite |
| `ikf`, `ikr` | knee currents of high-level injection (A) | infinite |
| `ise`, `ne`, `isc`, `nc` | leakage saturation currents and coefficients | 0, 1.5, 0, 2 |
| `rb`, `re`, `rc` | series resistances (ohm) | 0 |
| `cje`, `vje`, `mje` | base-emitter junction capacitance | 0, 0.75, 0.33 |
| `cjc`, `vjc`, `mjc` | base-collector junction capacitance | 0, 0.75, 0.33 |
| `cjs`, `vjs`, `mjs` | collector-substrate capacitance | 0, 0.75, 0 |
| `tf`, `tr` | forward and reverse transit times (s) | 0 |
| `xtb`, `eg`, `xti` | temperature dependence | 0, 1.11, 3 |
| `fc`, `kf`, `af` | as for the diode | 0.5, 0, 1 |

The Gummel-Poon equations of SPICE: the transport current `(i_be - i_bc) /
q_b` with the base charge `q_b` of the Early effect and of high-level
injection, the two junction currents with their leakage terms, and the
diffusion charge `tf i_be / q_b`. Read but not modelled: `irb`, `rbm`, `xtf`,
`vtf`, `itf`, `ptf` (a netlist that sets them gets a warning).

## MOSFET: `.model name nmos|pmos (level=1 ...)`

| Parameter | Meaning | Default |
|---|---|---|
| `vto` | zero-bias threshold voltage (V) | 0 |
| `kp` | transconductance parameter (A/V^2) | 2e-5, or `u0 cox` |
| `gamma` | body-effect parameter (V^0.5) | 0, or from `nsub` |
| `phi` | surface potential (V) | 0.6, or from `nsub` |
| `lambda` | channel-length modulation (1/V) | 0 |
| `tox` | oxide thickness (m); enables the gate capacitances | none |
| `u0`, `nsub` | mobility (cm^2/V/s), substrate doping (1/cm^3) | 600, none |
| `ld` | lateral diffusion (m): `leff = l - 2 ld` | 0 |
| `cgso`, `cgdo`, `cgbo` | overlap capacitances (F/m) | 0 |
| `cj`, `mj`, `cjsw`, `mjsw`, `pb` | junction capacitances per area and perimeter | 0, 0.5, 0, 0.5, 0.8 |
| `cbd`, `cbs` | zero-bias junction capacitances (F), instead of `cj` | 0 |
| `is`, `js` | bulk junction saturation current (A), density (A/m^2) | 1e-14, 0 |
| `rd`, `rs` | series resistances (ohm) | 0 |
| `fc`, `kf`, `af` | as for the diode | 0.5, 0, 1 |

Instance parameters: `w`, `l`, `ad`, `as`, `pd`, `ps`, `m`.

The Shichman-Hodges equations: with `vgst = vgs - vto - gamma (sqrt(phi -
vbs) - sqrt(phi))` and `beta = kp w / leff`,

- saturation (`vds >= vgst`): `id = beta/2 vgst^2 (1 + lambda vds)`
- linear: `id = beta vds (vgst - vds/2) (1 + lambda vds)`

and the device is symmetric in drain and source. Gate capacitances follow
Meyer's model, integrated with the mean of two time points, as in SPICE.

Other levels are rejected with a message rather than approximated.

## Switch: `.model name sw (...)`

| Parameter | Meaning | Default |
|---|---|---|
| `ron`, `roff` | on and off resistance (ohm) | 1, 1e12 |
| `vt` | threshold of the control voltage (V) | 0 |
| `vh` | half-width of the transition (V) | 1e-3 |

The conductance moves smoothly (in its logarithm) from off to on as the
control voltage crosses `vt - vh` to `vt + vh`: a switch that Newton's method
can follow, without hysteresis.
