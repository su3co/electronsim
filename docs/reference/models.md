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
| `bv`, `ibv`, `nbv` | breakdown voltage (V), the current there (A; times the multiplier `m` of the device), and the emission coefficient of the breakdown | none, 1e-3, `n` |
| `ik` (or `ikf`), `ikr` | knee currents of high injection, forward and reverse (A, times the area) | none |
| `isr`, `nr` | recombination in the depletion region: saturation current (A, times the area) and emission coefficient; the current carries the factor `((1 - v/vj)^2 + 0.005)^(m/2)` | 0, 2 |
| `jsw`, `ns` | side wall: saturation current per metre of the perimeter `pj` of the device, and its emission coefficient | 0, `n` |
| `cjp` (or `cjsw`), `php`, `mjsw`, `fcs` | side wall: zero-bias capacitance per metre of perimeter, its potential, grading and forward-bias coefficient | 0, 1, 0.33, 0.5 |
| `eg`, `xti` | energy gap (eV), temperature exponent of `is` | 1.11, 3 |
| `tnom` (or `tref`) | temperature at which the values of the card hold (degrees C) | that of the circuit |
| `tcv` (or `tbv1`) | temperature coefficient of the breakdown voltage: `bv - tcv dT` (V/K), or `bv (1 - tcv dT)` (1/K) with `tlev` 1 or 2 | 0 |
| `trs1` (or `trs`), `trs2`, `ttt1`, `ttt2`, `tm1`, `tm2` | first- and second-order temperature coefficients of `rs`, `tt` and `m`: `x (1 + c1 dT + c2 dT^2)`; the grading coefficient stops at 0.9 | 0 |
| `tlev` | 0 or 1: the saturation currents move with the constant `eg` of the card; 2: with the gap `eg - gap1 T^2 / (T + gap2)` taken at both temperatures | 0 |
| `gap1`, `gap2` | the coefficients of that gap (eV/K, K); with `tlev=2`, `eg` is the gap at 0 K and defaults to 1.16 | 7.02e-4, 1108 |
| `tlevc` | 0: junction potentials and capacitances follow the energy gap; 1: they are linear, `cjo (1 + cta dT)`, `vj - tpb dT`, `cjp (1 + ctp dT)`, `php - tphp dT` | 0 |
| `cta` (or `ctc`), `ctp`, `tpb` (or `tvj`), `tphp` | the coefficients of `tlevc=1` (1/K for the capacitances, V/K for the potentials) | 0 |
| `kf`, `af` | flicker noise | 0, 1 |
| `level` | 1 | 1 |

Current: the level-1 equations of ngspice. Bottom of the junction: `is
(exp(v / (n vt)) - 1)`, plus the recombination current, bent at the knee
currents (`i / (1 + sqrt(i / ik))`); the side wall with its own exponential.
In reverse the breakdown is an exponential with `nbv vt` that starts from
the voltage at which the current at `-bv` is `ibv`. Charge: the depletion
charges of bottom and side wall, each linearised beyond `fc vj`, plus `tt`
times the current.

A broad breakdown (a large `nbv`) leaks below `bv` as in ngspice, which is
what the leakage of such a card was fitted with. Its exponential starts
inside `-3 n vt`, where SPICE changes from the junction's exponential to the
breakdown's, and ngspice's current jumps there (and with `tt` the stored
charge). Here the jump is taken out over the next `3 n vt` (a cubic step:
the current is continuous and rises steadily), and the current is ngspice's
beyond `-6 n vt`.

Temperature (`dT` is the temperature of the device less `tnom`), as in
ngspice. The saturation currents `is`, `jsw` and `isr` carry `(T / Tnom)^(xti
/ n) exp((T / Tnom - 1) eg / (n vt))` with their own emission coefficients.
The junction potentials follow the energy gap of silicon, `vj(T) = vj T /
Tnom - vt(T) (3 ln(T / Tnom) + eg(Tnom) / vt(Tnom) - eg(T) / vt(T))` with
`eg(T) = 1.16 - 7.02e-4 T^2 / (T + 1108)`, and the capacitances the
potentials, `cjo(T) = cjo (1 + m (4e-4 (T - Tnom) - vj(T) / vj + 1))`: 7 to
14 % between -40 and 125 degrees C. The coefficients of the table act on
top. The linear coefficients of `tlevc=1` are counted from `tnom`; ngspice
45 counts them from 27 degrees C whatever the nominal temperature of the
card, so the two differ for a card with another `tnom`. Other values of
`tlev` and `tlevc` are refused.

Level. The built-in diode is the junction diode of SPICE, level 1. A card
of another level is another model (level 3 with geometry scaling in ngspice
and HSPICE, JUNCAP200 as level 200 and diode_cmc as level 2002 in Xyce): it
is refused by its level, not run with the level-1 equations. A model that is
published as Verilog-A can be compiled and used as an `N` device.

## Bipolar transistor: `.model name npn|pnp (...)`

| Parameter | Meaning | Default |
|---|---|---|
| `is` | transport saturation current (A) | 1e-16 |
| `bf`, `br` | forward and reverse current gain | 100, 1 |
| `nf`, `nr` | emission coefficients | 1, 1 |
| `vaf`, `var` | Early voltages (V) | infinite |
| `ikf`, `ikr` | knee currents of high-level injection (A) | infinite |
| `nk` | exponent of the high-level injection in the base charge (also `nkf`) | 0.5 |
| `ise`, `ne`, `isc`, `nc` | leakage saturation currents and coefficients | 0, 1.5, 0, 2 |
| `rb`, `re`, `rc` | series resistances (ohm) | 0 |
| `rbm` | base resistance at high current (ohm) | `rb` |
| `irb` | base current at which the base resistance is half-way from `rb` to `rbm` (A) | none: it follows the base charge |
| `cje`, `vje`, `mje` | base-emitter junction capacitance | 0, 0.75, 0.33 |
| `cjc`, `vjc`, `mjc` | base-collector junction capacitance | 0, 0.75, 0.33 |
| `xcjc` | fraction of `cjc` at the internal base; the rest is between the base terminal and the internal collector | 1 |
| `cjs`, `vjs`, `mjs` | capacitance of the substrate junction (`cjs` also `ccs`, `csub`) | 0, 0.75, 0 |
| `iss`, `ns` | saturation current (A) and emission coefficient of the substrate junction | 0, 1 |
| `subs` | where the substrate junction is: 1 at the collector (vertical), -1 at the base (lateral) | 1 for `npn`, -1 for `pnp` |
| `tf`, `tr` | forward and reverse transit times (s) | 0 |
| `xtf`, `vtf`, `itf` | rise of `tf` with the current and the base-collector voltage (-, V, A) | 0, infinite, 0 |
| `ptf` | excess phase at 1 / (2 pi `tf`) (degrees) | 0 |
| `xtb`, `eg`, `xti` | temperature dependence | 0, 1.11, 3 |
| `fc`, `kf`, `af` | as for the diode | 0.5, 0, 1 |

The Gummel-Poon equations of SPICE: the transport current `(i_be - i_bc) /
q_b` with the base charge `q_b` of the Early effect and of high-level
injection, the two junction currents with their leakage terms, and the
diffusion charge of the forward transit time,

```text
q = tf (1 + xtf (i_be / (i_be + itf))^2 exp(v_bc / (1.44 vtf))) i_be / q_b
```

(`itf = 0`: no current dependence; `vtf` not given: no voltage dependence;
`itf` scales with the area). With `xtf` the transit frequency falls again
above its peak, as measured transistors do. With a base resistance, `xcjc`
below 1 moves that part of the base-collector capacitance outside `rb`, which
shortens the time constant `rb cjc` of the base.

With `rbm` the base resistance falls with the current, as `rbm + (rb - rbm) /
q_b`, or with `irb` by the current crowding of the base:

```text
r = rbm + 3 (rb - rbm) (tan z - z) / (z tan^2 z),   z = (sqrt(1 + 14.59025 i_b / irb) - 1) / (2.4317 sqrt(i_b / irb))
```

The small-signal analyses take the slope of the current through it, so that
they agree with small steps of the operating point. ngspice takes the
resistance itself there, and differs by up to 8 % in the base current of a
transistor with `rb=150 rbm=20`. For the same reason the conductance of a
substrate junction that conducts (`iss`) is part of the small-signal
equations; ngspice leaves it out.

`ptf` delays the transport current by `ptf pi / 180 tf` in the analyses over
frequency (`ac`, `sp`, `noise`, stability and sensitivities), as in ngspice.
The analyses in time, the periodic ones and `pz` run without the delay, and a
netlist that sets `ptf` gets a warning that says so.

Temperature: the saturation currents and the gain (`xtb`) as in SPICE, and
the three junctions as for the diode: the potentials `vje`, `vjc` and `vjs`
follow the energy gap, and the capacitances `cje`, `cjc` and `cjs` the
potentials.

## JFET: `.model name njf|pjf (...)`

`Jname d g s model [area] [m=..]`: the level-1 JFET of SPICE.

| Parameter | Meaning | Default |
|---|---|---|
| `vto` | threshold (pinch-off) voltage (V), negative for both channel types | -2 |
| `beta` | gain factor (A/V^2) | 1e-4 |
| `lambda` | channel-length modulation (1/V) | 0 |
| `b` | doping-tail parameter (1: the square law) | 1 |
| `rd`, `rs` | series resistances (ohm) | 0 |
| `cgs`, `cgd`, `pb`, `fc` | zero-bias gate junction capacitances (F), gate potential (V), forward coefficient | 0, 0, 1, 0.5 |
| `is`, `n` | saturation current (A) and emission coefficient of each gate junction | 1e-14, 1 |
| `kf`, `af` | flicker noise | 0, 1 |
| `nlev`, `gdsnoi` | channel thermal noise equation (below) | not set, 1 |
| `tnom`, `tcv` or `vtotc`, `bex` or `betatce`, `eg`, `xti` | temperature dependence | circuit's, 0, 0, 1.11, not applied |

The drain current of Shichman and Hodges, with `vgst = vgs - vto`:

```text
id = beta (1 + lambda vds) vds (2 vgst - vds)     vds < vgst
id = beta (1 + lambda vds) vgst^2                 vds >= vgst
```

and with `b` below 1 the doping tail of Parker and Skellern as ngspice has
it in its level 1. With the drain below the source the two change places.
Each gate junction is a diode with a depletion capacitance of grading 0.5.
`area` scales `beta`, `is`, `cgs` and `cgd` up and `rd`, `rs` down. A card
of another level (`level=2`, the model of Parker and Skellern) is refused.

Temperature, as ngspice: `vto + vtotc (T - Tnom)` (or `vto - tcv (T -
Tnom)`), `beta 1.01^(betatce (T - Tnom))` (or `beta (T/Tnom)^bex`), `is
exp((T/Tnom - 1) eg / (n vt))` (times `(T/Tnom)^xti` when the card gives
`xti`), and the gate potential and capacitances as for the diode.

Noise: the thermal noise of `rd` and `rs`, flicker noise `kf |id|^af / f`, and
the thermal noise of the channel. Without `nlev`:

```text
4 k T (2/3) (gm + gch (1 + 2 a) / (1 + a)),   a = gch / (gm + gch)
```

with `gch` the conductance of the channel (the output conductance without
the part of `lambda`). This is `4 k T (2/3) gm` in saturation, as SPICE, and
Nyquist's `4 k T gch` at zero drain voltage; for the square law it is
`4 k T (2/3) 2 beta vgst (1 + a + a^2) / (1 + a)`. ngspice's default,
`4 k T (2/3) gm` at every bias, gives no channel noise at zero drain
voltage; `nlev=0`, `1` or `2` selects it. `nlev=3` is ngspice's `4 k T (2/3)
gdsnoi beta vgst (1 + a + a^2) / (1 + a)`, `a = 1 - vds / vgst`, which is
half the square-law value unless `gdsnoi=2`.

## MESFET: `.model name nmf|pmf (...)`

`Zname d g s model [area] [m=..]`: the level-1 MESFET of SPICE (Statz et al.).

| Parameter | Meaning | Default |
|---|---|---|
| `vto` | pinch-off voltage (V) | -2 |
| `beta` | gain factor (A/V^2) | 2.5e-3 |
| `b` | doping-tail extending parameter (1/V) | 0.3 |
| `alpha` | saturation-voltage parameter (1/V) | 2 |
| `lambda` | channel-length modulation (1/V) | 0 |
| `rd`, `rs` | series resistances (ohm) | 0 |
| `cgs`, `cgd`, `pb` | zero-bias gate capacitances (F) and gate potential (V, above 0.5) | 0, 0, 1 |
| `is` | saturation current of each gate junction (A) | 1e-14 |
| `kf`, `af` | flicker noise | 0, 1 |

```text
id = beta vgst^2 / (1 + b vgst) (1 + lambda vds) (1 - (1 - alpha vds / 3)^3)     vds < 3 / alpha
id = beta vgst^2 / (1 + b vgst) (1 + lambda vds)                                 vds >= 3 / alpha
```

The gate capacitances are those of Statz's gate charge (a depletion charge
on the larger of `vgs` and `vgd`, `cgd` times the smaller). As in SPICE they
are capacitances, not charges of their own voltages: a transient integrates
them with the mean of two time points, and the periodic analyses, which
need a terminal charge, refuse the device when `cgs` or `cgd` is set (as
they refuse a level-1 MOSFET with Meyer capacitances). As in
ngspice the model does not follow the temperature (its junctions are at 27
degrees C), and the area of the line is the area factor (ngspice 45 reads
only `area=..` on a `Z` line). Other levels are refused. The channel's
thermal noise is the two-limit form of the JFET (ngspice: `4 k T (2/3) gm`
at every bias).

## MOSFET: `.model name nmos|pmos (level=1 ...)`

| Parameter | Meaning | Default |
|---|---|---|
| `vto` | zero-bias threshold voltage (V) | 0, or from the process parameters |
| `kp` | transconductance parameter (A/V^2) | 2e-5, or `u0 cox` |
| `gamma` | body-effect parameter (V^0.5) | 0, or from `nsub` |
| `phi` | surface potential (V) | 0.6, or from `nsub` |
| `nlev`, `gdsnoi` | channel thermal and flicker noise selector (0 to 3), and a factor on the thermal noise of selector 3 | see below, 1 |
| `l`, `w` | length and width of a transistor whose line does not give them (m; `.options scale` does not apply) | 1e-4, 1e-4 |
| `lambda` | channel-length modulation (1/V) | 0 |
| `capmod` | 0 for Meyer capacitances, 1 for conserved terminal charges | 0 |
| `tox` | oxide thickness (m); enables the gate capacitances | none |
| `u0`, `nsub` | mobility (cm^2/V/s), substrate doping (1/cm^3) | 600, none |
| `tpg`, `nss` | gate material (1: doped opposite to the substrate, -1: as the substrate, 0: aluminium), surface-state density (1/cm^2) | 1, 0 |
| `ld` | lateral diffusion (m): `leff = l - 2 ld` | 0 |
| `cgso`, `cgdo`, `cgbo` | overlap capacitances (F/m) | 0 |
| `cj`, `mj`, `cjsw`, `mjsw`, `pb` | junction capacitances per area and perimeter | 0, 0.5, 0, 0.5, 0.8 |
| `cbd`, `cbs` | zero-bias junction capacitances (F), instead of `cj` | 0 |
| `is`, `js` | bulk junction saturation current (A), density (A/m^2) | 1e-14, 0 |
| `rd`, `rs` | series resistances (ohm) | 0 |
| `rsh` | sheet resistance of drain and source (ohm per square): the series resistances are `rsh nrd` and `rsh nrs` when `rd`, `rs` are not given | 0 |
| `tnom` | temperature at which the parameters were measured (C) | that of the circuit |
| `fc`, `kf`, `af` | as for the diode | 0.5, 0, 1 |

Instance parameters: `w`, `l`, `ad`, `as`, `pd`, `ps`, `m`, and the squares
`nrd`, `nrs` (1) of the sheet resistance.

Process parameters. With `tox`, a card may leave out electrical parameters
and give the process instead, as in SPICE: `kp = u0 cox`, and with `nsub`,
`phi = 2 vt ln(nsub / ni)` (`ni` = 1.45e10 /cm^3), `gamma = sqrt(2 eps_si q
nsub) / cox` and `vto = vfb + gamma sqrt(phi) + phi` (signed with the channel
type), where the flat-band voltage `vfb` is the work-function difference of
the gate (`tpg`) and the substrate less `q nss / cox`. They are derived at
the nominal temperature. Parameters of the other levels (`xj`, `delta`,
`nfs`, `vmax`, `theta`, `eta`, `kappa`, ...) do nothing in level 1: a card
that sets them gets a warning. [Levels 2 and 3](#mosfet-levels-2-and-3) have
them; any other level is refused by its number.

Temperature (the equations of ngspice's level 1, with `T` and `Tnom` in
kelvin and `eg(T) = 1.16 - 7.02e-4 T^2 / (T + 1108)`):

- `kp(T) = kp (Tnom / T)^1.5`
- `phi(T) = (T / Tnom) (phi - f(Tnom)) + f(T)`, with `f(T) = -2 vt (1.5
  ln(T / 300.15) - eg(T) / (2 vt) + 1.1150877 / (2 vt(300.15)))`
- `vto(T) = vto + (eg(Tnom) - eg(T)) / 2 ± (phi(T) - phi) / 2 ± gamma
  (sqrt(phi(T)) - sqrt(phi))` (+ for an n-channel device)
- the bulk junctions: `is(T) = is exp(eg(Tnom) / vt(Tnom) - eg(T) / vt(T))`
  (and `js`), `pb(T)` as `phi(T)`, and the capacitances `cbd`, `cbs`, `cj`,
  `cjsw` with the factor `1 + mj (4e-4 (T - 300.15) - (pb(T) - pb0) / pb0)`
  of the diode, referred to `Tnom`.

The Shichman-Hodges equations: with `vgst = vgs - vto - gamma (sqrt(phi -
vbs) - sqrt(phi))` and `beta = kp w / leff`,

- saturation (`vds >= vgst`): `id = beta/2 vgst^2 (1 + lambda vds)`
- linear: `id = beta vds (vgst - vds/2) (1 + lambda vds)`

and the device is symmetric in drain and source. Gate capacitances follow
Meyer's model by default for compatibility with ngspice (its `DEVqmeyer`):
from half the surface potential below the threshold the gate-channel
capacitance rises to `2/3 cox` at the threshold, and it is divided between
source and drain by the weights used above the threshold, with a saturation
voltage of at least 25 mV, so that the two halves are equal without drain
voltage and nothing jumps at the threshold. Its transient
stamp uses the mean of two successive capacitances. With `capmod=1`, the
gate carries the inversion and depletion charges, and linear Ward–Dutton
partition assigns inversion charge to drain and source. Overlap charges
enter both terminals with opposite signs. AC, shooting and harmonic
balance differentiate the same terminal charges used in transients.
[Ward and Dutton (1978)](https://doi.org/10.1109/JSSC.1978.1051123)

Channel thermal noise (one-sided PSD of the drain current, `4kT` times a
conductance), with `Vov` the overdrive measured from the conducting source and
`α = max(0, 1 − |Vds| / Vov)`:

| `nlev` | Conductance | At `Vds = 0` | In saturation |
|---|---|---|---|
| not given | `(2/3) β (1 + λ|Vds|) Vov (1+α+α²)/(1+α)` | `gds` (Nyquist) | `(2/3) gm` |
| 3 | `(2/3) β Vov (1+α+α²)/(1+α) gdsnoi` (ngspice) | `gds` | `(2/3) gm / (1 + λ Vds)` |
| 0, 1, 2 | `(2/3) |gm|` (SPICE2, the ngspice default) | 0 | `(2/3) gm` |

The default is a deliberate difference from ngspice, whose default is the
SPICE2 form: that form gives a channel without drain voltage (a switch that is
on, a sampler, a MOS resistor) no noise at all, where it is a conductance in
thermal equilibrium. The default here is right in both limits and equal to
ngspice's default in saturation. The internal drain and source series
resistors have their own `4kT/R` sources (`thermal rd`, `thermal rs`).

Flicker noise of a single device: for selectors 0 and 1, `kf |Id|^af / (f Cox
A)` with `A = Leff²` for 0 and `A = W Leff` for 1; for selectors 2 and 3 and
without a selector (the ngspice default), `kf gm² / (f^af Cox W Leff)`.
Parallel copies (`m`) contribute independent noise. When `tox` is absent the
flicker calculation uses a 100 nm oxide, as ngspice does. Explicit selectors
follow the ngspice MOS1 equations.
[ngspice MOS1 source](https://github.com/imr/ngspice/blob/ngspice-45.2/src/spicelib/devices/mos1/mos1noi.c)

## MOSFET, levels 2 and 3

`.model name nmos|pmos (level=2 ...)` is the Grove-Frohman model of SPICE and
`level=3` its semi-empirical short-channel model, with the equations of
ngspice (`mos2load.c`, `mos3load.c`; Vladimirescu and Liu, *The simulation of
MOS integrated circuits using SPICE2*, UCB/ERL M80/7, 1980). They take the
parameters of level 1 (level 3 has no `lambda`) and:

| Parameter | Level | Meaning | Default |
|---|---|---|---|
| `xj` | 2, 3 | depth of the source and drain junctions (m): short-channel threshold | 0 |
| `delta` | 2, 3 | narrow-channel effect on the threshold | 0 |
| `nfs` | 2, 3 | fast surface states (1/cm^2): weak inversion | 0 (none) |
| `vmax` | 2, 3 | saturation velocity of the carriers (m/s) | 0 (none) |
| `ucrit`, `uexp` | 2 | critical field (V/cm) and exponent of the mobility | 1e4, 0 |
| `neff` | 2 | charge coefficient of the drain depletion layer, with `vmax` | 1 |
| `theta` | 3 | mobility against the gate voltage (1/V) | 0 |
| `eta` | 3 | threshold against the drain voltage | 0 |
| `kappa` | 3 | field factor of the channel-length modulation | 0.2 |
| `wd`, `xw`, `xl` | 3 | width lost at each side, and what the masks add to width and length (m) | 0 |
| `delvto` | 3 | shift of the threshold (V) | 0 |

`tox` is 100 nm and `mjsw` 0.33 when they are not given. Without `lambda`, and
always in level 3, `nsub` gives the channel-length modulation by the depletion
layer at the drain. A parameter of the other level does nothing and gives a
warning, as does `utra`. The gate capacitances are Meyer's (`capmod=1` belongs
to level 1), and the junctions, the series resistances, the temperature laws
and the noise selectors are those of level 1.

Currents agree with ngspice 45.2 in the linear region, saturation and weak
inversion, for either channel, from -40 to 125 degrees C. Where the two differ, on purpose:

- The conductances are the exact derivatives of the current. Those of ngspice
  are approximate in a channel with `vmax` or with a channel-length modulation
  from `nsub` (its `gm` is 1 to 13 % off the slope of its own current in the cards
  tried), so small-signal gains and noise differ by as much from ngspice, while the
  slope of the transfer curves of both programs agrees with the gains given here.
- The saturation voltage of level 2 with `vmax` is always the root of its
  equation. The closed solution in ngspice misses it when the velocity limits the
  current only a little and then leaves `vmax` out. It also takes a root below
  the source for a gate just below the threshold, which makes a current where
  there is none.
- Without a noise selector the channel has the noise of level 1's default: the
  `(2/3) gm` of ngspice in saturation, and Nyquist's `4 k T gds` without drain
  voltage, where ngspice has none.

## Cryogenic charge-based MOSFET

Use `.model name CRYOEKV (file="card.json" ...)` or give the parameters on the model line. Quoted file names preserve case. Unknown EKV fields raise an error.

| Parameters | Units and meaning | Defaults |
|---|---|---|
| `polarity` | Channel polarity, `n` or `p` | n |
| `width_um`, `length_um` | Extraction width and gate length, µm | 1, unspecified |
| `vth0`, `vth_linear`, `vth_gap` | Cold threshold and linear and band-gap temperature shifts, V, in polarity-normalized coordinates | 0.45, −0.12, −0.05 |
| `slope`, `slope_room`, `tail_ev` | Cold and 300 K slope factors, tail energy (eV) | 1.15, 1.15, 0.002 |
| `beta0`, `phonon`, `phonon_power` | Cold transport prefactor (A/V²), relative room-temperature phonon rate and exponent | 0.004, 1, 1.5 |
| `coulomb`, `theta`, `theta_phonon`, `roughness` | Screened impurity coefficient, cold and temperature-dependent surface terms (V⁻¹), quadratic surface term (V⁻²) | 0.5, 0.5, 0.5, 1 |
| `clm`, `clm_thermal`, `clm_voltage` | Dimensionless cold and additional room-temperature length modulation of the drift current, and the drain-field crossover voltage (V) | 0, 0, 0.2 |
| `velocity`, `dibl` | Longitudinal velocity saturation (V⁻¹) and drain-induced barrier lowering (V/V) | 1, 0.02 |
| `cox_wl`, `overlap` | Total channel oxide capacitance and gate overlap per end, F at the extraction width | 3.5e−15, 1e−16 |
| `kf` | Gate-referred flicker voltage PSD at 1 Hz for the extraction width (V²/Hz) | 0 |

The circuit sets the temperature with `.temp` in °C. The model uses kelvin internally. Instance `w` and `l` use metres. The multiplier is `s = m × w / (width_um × 1e−6)`, with `m=1` and the extraction width by default. Current, charge and thermal-noise power scale by `s`. An explicit `l` requires a known, matching `length_um`. Legacy cards without geometry use a 1 µm reference width and accept an instance with omitted length. Supply the actual dimensions when importing measured curves.

AC stamps δId and jωδQ at the operating point. The transient integrates the four terminal charges. The one-sided channel thermal PSD is 4kT times the channel mobility times the mean mobile charge divided by length squared. In normalized EKV charge coordinates the spatial mean is (qs+qd)/2 + (qs−qd)²/[6(1+qs+qd)]. It yields 4kT gds at zero drain bias and the long-channel 2/3 charge factor at strong-inversion pinch-off. The independent flicker PSD is gm² kf/(s f) with the instance gm. Supply a measured kf for the process and operating conditions.

The portable Verilog-A module uses integer polarity +1 for nMOS and −1 for pMOS. Its instance terminals are D, G, S, B. Pass the numeric model fields from the JSON card. Compiling the source and checking the resulting library through OSDI requires OpenVAF. [Verilog-A source](../../examples/data/cryo-ekv/cryo_ekv.va) · [Circuit examples](../guide/device-simulation.md#circuits-with-an-extracted-card)

## Capacitor: `.model name c (...)`

For `Cname n1 n2 model l=.. w=..`: the capacitance is `cj (w - narrow) (l -
short) + 2 cjsw (w - narrow + l - short)`, times the `scale` and the
multiplier `m` of the device.

| Parameter | Meaning | Default |
|---|---|---|
| `cj` | capacitance per area (F/m^2) | 0 |
| `cjsw` | capacitance per length of the perimeter (F/m) | 0 |
| `defw`, `defl` | width and length of a device that gives none (m) | 10 um, 0 |
| `narrow`, `short` | what etching takes from the width and the length (m) | 0 |
| `cap` | the capacitance itself, instead of the geometry (F) | none |
| `tc1`, `tc2` | temperature coefficients (1/K, 1/K^2) | 0 |
| `tnom` | temperature at which the values hold (degrees C) | that of the circuit |

## Resistor: `.model name r (...)`

The semiconductor resistor of SPICE. For `Rname n1 n2 model l=.. w=..` the
resistance is `rsh (l - 2 short) / (w - 2 narrow)`, times the `scale` and
divided by the multiplier `m` of the device (ngspice's code and HSPICE take
the lost dimension off both ends, as here; ngspice's manual prints it once).
A value on the line (`Rname n1 n2 model 2k`, in either order) is used
instead of the geometry, with the temperature coefficients of the model.

| Parameter | Meaning | Default |
|---|---|---|
| `rsh` | sheet resistance (ohm per square) | 0 |
| `defw` | width of a device that gives none (m) | 10 um |
| `narrow` (or `dw`), `short` (or `dlr`) | what etching takes from each side of the width and each end of the length (m) | 0 |
| `r` (or `res`) | the resistance of a device that gives neither a value nor a length (ohm) | none |
| `tc1`, `tc2`, `tce` | temperature coefficients, as on the [resistor's line](../guide/netlists.md#resistors-capacitors-and-inductors), which has the last word | 0 |
| `tnom` | temperature at which the values hold (degrees C) | that of the circuit |

Read but not modelled: `kf`, `af`, `lf`, `wf`, `ef` (the flicker noise of
the resistor) and `bv_max` (a netlist that sets them gets a warning).

## Switch: `.model name sw (...)`

| Parameter | Meaning | Default |
|---|---|---|
| `ron`, `roff` | on and off resistance (ohm) | 1, 1e12 |
| `vt` | threshold of the control voltage (V) | 0 |
| `vh` | hysteresis half-width (V) | 0 |
| `it`, `ih` | in `.model name csw (...)`, the model of a current-controlled switch: threshold and hysteresis half-width of the control current (A) | 0, 0 |

A voltage-controlled switch `Sname n+ n- nc+ nc- model` takes a `sw` model, a
current-controlled one `Wname n+ n- Vname model` a `csw` model and follows the
current through the voltage source `Vname`.

With a positive `vh` (a `csw` model: `ih` of zero or more) the switch has a
state, as in SPICE: a control above `vt+vh` turns it on, a control below
`vt−vh` turns it off, and between the two it stays as it is. `on` at the end
of its line makes it start conducting (`off`, the default, open).

- In a transient analysis a time step starts in the state of the last accepted
  time point. A control that passes the threshold in the course of a step
  changes the state at the end of that step, once the point is accepted, and
  the step is cut to end at the crossing (found from the last two points of
  the control): the switch changes on time and not a step late. The path
  of a control is not straight; at the end of such a step a control within
  `reltol` of the threshold has reached it.
- The point at which a switch changes is a corner, as those of a source: the
  next step is a short backward-Euler step, and no step is judged by the
  voltages before it (a capacitor between open switches floats, and its
  voltages to ground jump).
- A start from initial conditions (`uic`) has no solution at time zero: a
  switch comes in the state of its line and follows its control in the first
  step.
- A control that jumps past the threshold at the start of a step, because
  another switch has just changed, changes the state within that step, so
  that the switch conducts from the instant of the jump. The freewheeling
  switch of a converter, controlled by its own voltage, takes the inductor
  current over in the step in which the main switch has opened. (The rule: on
  the straight line from the accepted point to the solution of the step, the
  crossing lies in the first half of the step.) A switch that undoes such a
  change within the same step keeps the state of the last accepted point for
  that step.
- In an operating point and a DC sweep the state follows the control: outside
  the window whatever the line says, inside it the state of the line (in a
  sweep: of the point before).
- A circuit in which the switch undoes its own state has no DC solution (a
  relaxation oscillator: the switch discharges the node it senses). `.op` and
  `.dc` stop there and name the switch. A transient analysis starts with the
  switch in the state of its line and lets it change from time zero on.

With `vh=0` (the default) a voltage-controlled switch has no state: the
logarithm of its conductance is a smooth step of half-width 1 mV about the
threshold, `ln g = ln goff + (ln gon − ln goff) (1/2 + 3x/4 − x³/4)` with
`x = (control − vt) / width` held within −1 and 1. A negative `vh` (or `ih`)
selects the same step with the half-width |vh| (|ih|). ngspice switches
abruptly at `vt` when `vh=0`; a small positive `vh` gives that.
Two complementary switches that carry an inductor current, as in a half
bridge, need a small positive `vh`: at `vh=0` both stand near
`sqrt(ron roff)` in the middle of the transition, and the current drives the
node between them far beyond the supplies for that moment.
