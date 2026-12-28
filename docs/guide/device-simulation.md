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
print(cold.swing())                     # 9.1 mV per decade below threshold
print(cold.log10_current("drain")[1])   # -40.8 at 0 V on the gate
print(cold.current("drain")[-1])        # 1.21e-4 A at 1.2 V
```

Lengths are in cm, densities in cm^-3, energies in eV, voltages in V and
temperatures in K. Currents are in amperes for the width of the device (1 um
unless `width` says otherwise), and per cm^2 for a stack.

## Rectangular cross-sections

`device.regions(temperature, bias, *, x, y, width, regions, contacts, interfaces=[], physics={}, controls={})`
accepts named contacts on a two-dimensional tensor grid. Lengths and the
out-of-plane width are in cm. Currents and charges include that width.

| Input | Meaning |
|---|---|
| `x`, `y` | Increasing mesh lines, or a dictionary with `spacing`, `max_spacing` and optional `growth`. The graded grid includes both ends of every rectangle and segment. Explicit lines must already contain those coordinates. |
| `regions` | Ordered rectangles with `x=[left,right]`, `y=[top,bottom]` and `material` of `silicon`, `oxide`, `insulator` or `void`. An insulator requires relative `permittivity`. Material replaces earlier cells. Each silicon rectangle replaces both nodal dopant densities, including on its boundary. Set `add=True` to sum implants. |
| `donors`, `acceptors` | A density in cm⁻³, a Gaussian implant or a bilinear table. The Gaussian uses `peak * exp(-((y-center_y)/depth)² - (distance(x,window)/straggle)²)`, with zero distance inside the two-ended window. A table supplies ascending `x`, `y` and flattened `values` with x varying fastest. It must cover its rectangle. |
| `contacts` | Each has a distinct `name` and two points `from` and `to` on one exposed edge. Silicon takes an ohmic contact. A gate takes an insulating edge and `barrier` in V, the work function relative to silicon's electron affinity. |
| `interfaces` | A Si/insulator segment with `from`, `to`, signed `fixed_charge` in elementary charges/cm² and `velocity` in cm/s. Equal electron and hole capture velocities give the midgap SRH surface rate. |
| `controls.floating` | One list per DC bias and corresponding transient plateau. An empty list drives all terminals. A named ohmic terminal finds its open-circuit voltage in DC and draws zero total current during the transient. Leave at least one ohmic reference driven. Read the solved voltages with `voltage(name)` or `transient()["bias"]`. |

See `examples/cryo_mosfet.py --bipolar` for a three-contact Gummel sweep.

`python examples/pixel.py transfer --high 3.3 --width 1e-7` releases the
floating diffusion of a pinned photodiode and reports charge at the end of
the high gate pulse and again after the gate returns low. The buried implant,
channel and n+ diffusion have separate carrier integrals. A second pair of
integrals divides the silicon at the low-gate potential saddle. Charge on
the diffusion side includes electrons under the gate and the charge that
reaches the ohmic metal. Comparing this total with the loss on the storage
side checks conservation while retaining gate feedthrough in the voltage
trace. `python examples/pixel.py capacitance` gives the independent small-signal
gain from the terminal admittance. [Pixel geometry, transfer and sampled readout](pixel.md)

The same fields, capacitance, optical modulation, noise and transient controls
apply to a region-built device.

## Why it runs cold

At 4.2 K the thermal voltage is 0.36 mV. A carrier density changes by a
factor of ten every 0.83 mV, the minority density of doped silicon is near
10^-1390 cm^-3, and a current below threshold is far under the smallest
positive double (about 5 × 10^-324).

Here every density is kept as its logarithm, the flux between two grid points
is written as a product of an exponential and a bounded factor, and each
equation is divided by its largest term. At 4.2 K the default transfer
curve reaches a drain current below 10^-336 A. Its magnitude is available
through `log10_current` even when `current` rounds to zero.

## The default transistor, from 300 K to 0.1 K

`examples/cryo_mosfet.py` sweeps the gate of the default n-channel transistor
(250 nm long, 2.5 nm of oxide, 5e17 cm^-3 in the substrate) at 50 mV on the
drain, 61 bias points on a grid of 3330 points:

```text
    T (K)  tail (meV)  log10 Id(0 V)  swing (mV/dec)  Id(1.2 V) (µA/µm)
    300.0         0.0           -9.0           71.23              56.60
     77.0         0.0          -24.0           17.27              99.47
      4.2         0.0         -336.7            0.95             122.51
    300.0         3.5           -9.0           71.25              56.65
     77.0         3.5          -23.8           17.51              99.60
      4.2         3.5          -40.8            9.14             120.51
      1.0         3.5          -40.8            9.13             121.54
      0.1         3.5          -40.8            9.12             121.83
```

Without band tails, the swing follows the temperature down to 0.95 mV per
decade at 4.2 K. A 3.5 meV tail holds the swing near 9 mV per decade
from 4.2 K to 0.1 K. The table uses the default surface mobility model.
To reproduce curves from the constant-mobility solver, set
`physics={"mobility_model": "constant"}`.

## Structures

`device.mosfet(temperature, bias, **structure)` is a planar bulk MOSFET with
the contacts `source`, `drain`, `gate` and `body`:

| Name | Meaning | Default |
|---|---|---|
| `polarity` (alias `channel`) | `"n"` or `"p"` | `"n"` |
| `gate_length` | nominal distance between surface junctions before adding pockets | 250e-7 |
| `oxide_thickness`, `oxide_permittivity` | the gate insulator | 2.5e-7, 3.9 |
| `substrate_doping` | doping of the substrate | 5e17 |
| `channel_doping`, `implant_depth` | Optional surface channel doping in cm⁻³; its difference from the substrate decays as exp(−(depth/implant_depth)²). The 1/e depth is in cm. | uniform substrate, 30e−7 |
| `pocket_doping`, `pocket_reach`, `pocket_depth` | Additional body-type dopants (cm⁻³) in a Gaussian centred at each nominal surface junction. Lateral and vertical 1/e widths are in cm. | 0, 25e−7, 30e−7 |
| `well_doping`, `junction_depth`, `lateral_spread` | source and drain | 1e20, 50e-7, 0.7 |
| `gate_barrier` | work function of the gate above the electron affinity of silicon (V) | doped polysilicon |
| `width` | width of the transistor | 1e-4 |
| `surface_spacing`, `junction_spacing`, `growth`, `coarsest` | the graded grid | |
| `overlap_divisions` | Minimum subdivisions of the graded x intervals across each gate overlap and one junction spacing to either side, and of the silicon y intervals touching the first two junction spacings below the surface. Powers of two give nested local meshes during continuation. | 1 |
| `mesh_window` | Optional local subdivisions for a surface region. Set `x=[xmin,xmax]` and `depth` in cm, and a positive integer `divisions`. Pass a list of windows to keep surrounding subdivisions and increase the resolution within a smaller region. Each tensor axis retains its original lines and uses the largest applicable subdivision count. | omitted |
| `mesh_divisions` | Positive integer subdivisions of every cell in both directions, including the oxide. The original lines and contacts are preserved. | 1 |

`device.soi(temperature, bias, **structure)` builds a film with contacts
`source`, `drain`, `gate` and `back`. The source provides the reference
potential for the unsolved carrier. The classical depleted-film small-signal
front-threshold shift is approximately −Cseries/Cfront per volt of back bias,
where Cseries includes the silicon film and buried oxide in series.

| SOI option | Meaning | Default |
|---|---|---|
| `film_thickness`, `buried_oxide` | silicon and buried SiO₂ thickness (cm) | 7e-7, 25e-7 |
| `back_barrier` | back-plane work function above the Si electron affinity (V) | midgap |
| `mosfet` | front oxide, lateral geometry, doping and polarity from the MOSFET table | bulk defaults with a midgap gate |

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

A layer takes `spacing`, the grid spacing at both of its faces, and
`max_spacing`, the largest inside, both in cm. The defaults are a fiftieth
of the thickness, at most 1 nm, and a tenth of it. Beside a p-n junction the
default cells are also no longer than the Debye length at 300 K, from the
junction to its widest depletion layer (breakdown, or 100 V). The
capacitance then follows the closed form of an abrupt junction within 0.1 to
0.4%, and the slope of 1/C² within 2.5%. The Debye length falls with the
square root of the temperature. For the capacitance of a cold junction, or
of a cold MOS capacitor between inversion and accumulation, set
`max_spacing` to a Debye length or less.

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
| `mobility_model` | `"constant"`, `"bulk"`, or `"surface"`. Bulk includes the [lattice, dopants and carriers](#low-field-mobility). Surface adds transverse-field scattering to lateral transport. | `"surface"` |
| `electron_mobility`, `hole_mobility` | low-field mobilities for the constant model, cm²/(V s) | 400, 150 |
| `surface_scatterers` | sheet density of charged scatterers at a planar Si/insulator interface, cm⁻² | 0 |
| `interface_traps` | `donor` and `acceptor` bands. Each accepts `uniform`, `edge` (cm⁻² eV⁻¹), and the exponential edge `width` (eV). | absent |
| `quantum` | solve normal inversion subbands self-consistently with Poisson and transport | false |
| `saturation_velocity_scale` | positive multiplier on both carrier saturation velocities at the local temperature | 1 |
| `velocity_saturation` | the drift velocity saturates with the field along the current | on |
| `generation` | Uniform pair rate (cm⁻³ s⁻¹), spatial distribution or Beer absorption as described below. Enables both continuity equations. | 0 |
| `recombination` | Shockley-Read-Hall recombination when both carriers are solved | on |
| `band_gap`, `nc`, `nv`, `permittivity` | overrides of the silicon values at the temperature of the run | |

The gap, the densities of states, the permittivity and the saturation
velocities of silicon follow the temperature.

Donor traps peak at the valence edge and carry positive charge when empty.
Acceptor traps peak at the conduction edge and carry negative charge when
occupied. Their occupations follow the local hole and electron quasi-Fermi
potentials, respectively. For example, `{"acceptor": {"uniform": 2e12,
"edge": 2e14, "width": 0.0035}}` specifies a constant background and an
edge band with a 3.5 meV decay width. The solver integrates the sheet
charge over the actual interface length. The independent
`surface_scatterers` option controls momentum scattering. For a perfectly
pure finite section, the bulk mobility ceiling uses the section depth as
the limiting flight length and its lowest box-mode momentum.

The quantum option solves the one-dimensional effective-mass Schrödinger
equation along each planar interface normal. Bound states in the
substrate minority band populate a two-dimensional DOS. Unbound carriers
use the bulk DOS above the escape edge. Electrons fill the subbands of all
six valleys on (100) silicon: two valleys have the mass 0.916 across the
interface and 2 × 0.19 along it, four have 0.19 across and 4 × 0.417 along.
A thick film therefore tends to the classical result. Holes have a single
heavy band of mass 0.49, which holds fewer states than the bulk valence
band: a hole film too thick for confinement (100 nm) still shifts by 34 mV
at 300 K, and the threshold of a p-channel device with it. The model uses a
hard wall at each oxide interface. A bulk substrate has a reflecting back
boundary. A subnanometre surface mesh resolves the charge peak. Cells deeper
in the well should stay below about 1 nm at 300 K: a 20 nm film shifts by
4.6 mV on the default grid of `device.soi`, 5.6 mV with `mesh_divisions=2`
and 5.8 mV in closed form. Quantum sweeps take additional iterations while
the subband energies and Poisson potential settle.

## Low-field mobility

Lattice vibrations, ionised dopants, carriers of the other kind and neutral dopants each add a scattering rate. The first three follow Klaassen's model with his constants for phosphorus and boron. Donors and acceptors scatter electrons with different strength, all carriers screen them, and electrons and holes scatter each other. [Klaassen (1992)](https://doi.org/10.1016/0038-1101(92)90325-7), [his open summary](https://in4.iue.tuwien.ac.at/pdfs/sisdep1991/pdfs/Klaassen_2.pdf), [the constants](https://www.osti.gov/servlets/purl/1871374)

Four parts are not Klaassen's:

- His formulas use T/300 K for the energy of the carriers, so a metal would scatter without limit towards zero temperature. The solver uses `hypot(3kT, E_F)` over its value at 300 K, with the Fermi energy at the local density. Nothing changes at 300 K, and degenerate silicon keeps its mobility when cold.
- In a mobile band tail wider than kT, its width takes the place of kT. Carriers spread over the tail, however cold it is, and the swing then levels off as [measured in 28 nm films](https://arxiv.org/abs/1903.05409) at 4 K. Below 1 K [some transistors](https://arxiv.org/abs/2410.09276) become steeper again, which this does not describe.
- The ratio between a repelling and an attracting centre is held at its smallest 300 K value, about 0.1. The published fit turns negative below about 75 K.
- Neutral dopants scatter by [Sclar's formula](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-33.pdf), Eqs. 2.11–2.13. The rate is multiplied by the part of the dopant level that is left at that doping, which ends at the metallic density. This weight was chosen with the data below in view. No constant was fitted to them.

`python examples/silicon_mobility.py` compares the result with measurements. At 300 K the bulk resistivity stays within 10% of the [standard relation](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-64.pdf) from 10¹⁴ to 10²⁰ cm⁻³, except +17% for boron at 3·10¹⁸. At 3·10²⁰ it is 37% (n) and 24% (p) too high. Away from 300 K the reference is 269 readings of [phosphorus](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-33.pdf) (Fig. 8) and [boron](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-47.pdf) (Fig. 6). The table gives the RMS error in resistivity.

| Doping | 74 to 150 K | 150 to 250 K | 250 to 500 K |
|---|---:|---:|---:|
| 1.2·10¹⁴ to 5.6·10¹⁶ cm⁻³ | 20.5% | 8.5% | 10.8% |
| 2·10¹⁷ to 3.2·10¹⁸ cm⁻³ | 31.3% | 17.9% | 8.7% |

The largest cold errors are near 3·10¹⁷ cm⁻³, where the calculated resistivity is about 1.5 times the measured one below 150 K. At 1.5 K, [phosphorus at 3.5·10¹⁹ to 1.6·10²⁰ cm⁻³](https://arxiv.org/abs/cond-mat/0506045) measures 1.04, 0.63, 0.51 and 0.44 mΩ cm. The solver gives 1.46, 0.92, 0.62 and 0.52.

In an inversion layer the surface terms of Lombardi's model are added. Takagi's electrons at 300 K, [as replotted](https://arxiv.org/abs/cond-mat/0411340), were not used in any choice. The RMS error in mobility is 6.8% on 2·10¹⁶ cm⁻³ and 15.1% on 3·10¹⁷. On 2.4·10¹⁸ it is 45.5%: near threshold the measured mobility falls to 156 cm²/(V s) and the calculated one is 1.77 times that. The scattering of a thin, weakly screened layer by its dopants is stronger than this bulk model says.

## Charges, capacitances and mobility

| Result method | Quantity at each bias |
|---|---|
| `charge(contact)` | Gauss-law charge of the electrode, C for the specified device width or C/cm² for a stack. For an ohmic contact this is the charge on its metal, which leaves out the carriers it has supplied; a `RuntimeWarning` says so. `ohmic_contacts` lists them. |
| `capacitance()` | matrix `dQ[i]/dV[j]` in contact order, shape `(points, contacts, contacts)`, with the carriers that each contact supplies |
| `capacitance(contact)`, `capacitance(contact, drive)` | diagonal gate C-V curve or signed mutual entry, F or F/cm² |
| `effective_mobility(carrier)` | mobile-charge weighted lateral low-field mobility on the central silicon column, cm²/(V s) |
| `effective_field(carrier)` | mobile-charge weighted magnitude of the local normal field on that column, V/cm |

The carrier argument accepts `"electron"` (default) or `"hole"`. In JSON
the mobility and field arrays have that order. The `charges` vector and
both axes of `capacitance` follow `terminals`.

Each capacitance is a quasi-static response at the bias point, the limit of
Im(Y)/ω at low frequency. The row of a gate is the derivative of its charge.
The row of an ohmic contact is the charge that it supplies while the bias
changes, divided among the contacts as in Ward and Dutton's partition: a
long channel in saturation takes its gate charge 40:60 from drain and
source. Each column adds to zero, and at equilibrium the matrix is
symmetric. The solver factors the coupled Jacobian once and solves one
right-hand side per contact, and one transposed system per ohmic contact.

Where charge in the device is exchanged too slowly for a limit at zero
frequency, the rows of the ohmic contacts are NaN, with a `RuntimeWarning`.
That is so at 4.2 K under drain bias, where the dopants at the edge of the
wells are frozen out. The row of the gate stays. `controls.frequencies`
gives the capacitance at a frequency there, as `admittance().imag / (2πf)`.

```python
cv = device.stack(
    4.2,
    [{"material": "oxide", "thickness": 2.5e-7},
     {"material": "silicon", "thickness": 1.5e-5, "acceptors": 5e17}],
    device.sweep("top", np.linspace(0, 0.8, 5)),
    physics={"quantum": True},
    controls={"carriers": "none", "capacitance": True},
)
print(cv.capacitance("top") * 1e6)  # µF/cm² versus gate voltage
```

`controls.capacitance` defaults to false. With `carriers="none"`, an
unsolved carrier follows its specified reference or the first ohmic
contact. For a single connected silicon slab with one ohmic reservoir, the solver
eliminates the equilibrium quasi-Fermi levels exactly, even when both
continuity equations are requested.

## Transfer figures

Use a monotone gate sweep at fixed drain, source and body or back voltages.
`result.figures(threshold_current, window)` returns signed endpoint
`on_current` and `off_current` (A), their base-10 log magnitudes,
`threshold_cc`, `threshold_gm` (V), and `swing_mv_dec`. A missing crossing
is JSON null. Constant-current thresholds and window endpoints interpolate
in log current. The linear maximum-gm intercept includes the −Vds/2
correction. The `gm` and `gm_over_id` arrays use interval secants and
midpoint current in order from off to on, indexed by `vgs_mid`.

`result.threshold()`, `result.transconductance()`, `result.gm_over_id()`,
`result.swing(window=(low, high))` and `result.dibl(high_result)` select
individual quantities. `device.temperature_sweep(spec, temperatures,
high_vds=...)` returns one row per temperature, including DIBL (V/V) when
a second drain bias is supplied. Rust exposes the same extraction in
`electronsim_device::metrics`.

## Frequency response and gate steps

| Control or result | Meaning |
|---|---|
| `controls.frequencies` | Increasing positive frequencies in Hz. Each planar or volume DC bias gets a spectrum. |
| `result.frequencies()` | Frequency grid in Hz shared by all bias points. |
| `result.charge_response(contact, drive)` | Complex Gauss-law electrode charge per applied volt in F (F/cm² for stacks). With no arguments, returns the full matrix at each frequency and bias. For an ohmic contact this is the charge on its metal alone; `admittance().imag / (2πf)` is the capacitance with the carriers. |
| `result.admittance(contact, drive)` | Complex short-circuit terminal current per applied volt, including displacement and carrier injection. JSON encodes complex numbers as real/imaginary pairs. |
| `result.gate_capacitance(gate, drive)` | Imaginary gate current per angular frequency and applied volt. |
| `result.cutoff_frequency()` | First downward crossing of unit short-circuit current gain, interpolated in log frequency and log gain. NaN if the grid misses the crossing. |
| `physics.interface_traps.time_constant` | Default interface occupation time in seconds. Zero gives instantaneous occupation. |
| `controls.transient` | `{"duration": 2e-10, "tolerance": 2e-5}`. For a planar section or classical isothermal volume, the first bias is the DC initial condition. Subsequent bias vectors are ideal steps, each held for the specified number of seconds. Tolerance is the local potential error in volts. |
| `controls.waveform` | Hold sequence from one initial DC bias. Each dictionary has `duration` in seconds, optional `bias` updates and optional `floating` contact names. Set `ramp=True` for a linear slew from the preceding voltage. Each accepted sample reports the actual terminal voltages. |
| `controls.carrier_probes` | Mapping of names to rectangles (`x`, `y` in cm). `transient()["carrier_counts"][name]` contains electron and hole numbers in two columns at every accepted time. The integral clips silicon control volumes to the rectangle. Read the DC integrals with `carrier_counts(name)`. |
| `result.transient()` | Accepted times, voltages, Gauss-law charges, instantaneous terminal currents and cumulative transferred charges. For each terminal, `transferred` includes the initial displacement impulse and equals the Gauss charge change plus cumulative conducting-reservoir charge (`injected`). |

At equilibrium, subtracting nearly equal carrier fluxes at a cold contact
can lose the sign of its small conductance. The planar AC solver computes
terminal current from the complex power summed over the finite-volume
branches. Each resistive contribution to a diagonal is a conductance times
a squared voltage drop. At 4.2 K and 0.4 V gate the short nMOS has a 1 Hz
drain conductance of 5.6151, 5.9299 and 6.0187 aS on meshes with one, two
and four subdivisions. Across the four terminals of the nMOS and pMOS,
both gate biases and three temperatures (300, 77 and 4.2 K), the largest
relative difference from the independently computed one-sided noise
divided by 4kT is 1.69 × 10⁻¹¹.
The transport equations use a rounded value of k in eV/K. Using that same
thermal voltage to convert the noise to conductance reduces the largest
difference across the 144 comparisons to 5.43 × 10⁻¹⁴.

At each frequency the forward calculation factors the complex continuity
and Poisson system for all terminal drives. Noise uses a separate adjoint
factorization with the same symbolic ordering. All contact drives share
the factors and can solve concurrently in the Rayon worker pool. The
adjoint solves through the transposed factors so that the numerical
pivots are selected in forward order. Both solves scale branch coefficients by row in logarithms
and retain the rounding remainder of each branch voltage difference
when correcting the current residual. Under bias the adjoint
also scales each Poisson unknown by its local displacement admittance,
which resolves the coupling between charge and current at low frequency.
The `charge_response` matrix in each spectrum gives the complex electrode charge per volt.
The rows of the gates approach the static capacitance matrix at low frequency; the whole matrix is
the limit of Im(Y)/ω. At an insulating gate
the current is entirely displacement current. An ohmic reservoir also supplies mobile
charge, and its total current includes conduction. Time evolution uses variable-step
BDF2 with backward Euler at each voltage jump and a step-doubling estimate of local error.
Both dynamic analyses restore the transport unknowns of a one-reservoir capacitor by
default. Explicit carrier selections still apply. Dynamic analyses currently use
classical isothermal transport.

## Spatial fields

Request `controls={"fields": True}` for every DC bias, or `{"fields": [0, 2]}` for selected zero-based indices. Every device builder accepts the request. A calibrated cross-section uses `grid_spectrum(..., fields=[0])` after settling the access drops and refining the grid. Coordinates in cm are shared by the selected points in `result.axes`, in x, y, z order. The Rust JSON has one flat array per scalar in each requested point's `fields`, with x varying fastest. A planar JSON result carries an empty z axis.

| Entry in `result.fields(point)` | Meaning |
| --- | --- |
| `potential` | Electrostatic potential in V on the section (y,x) or volume (z,y,x), including insulators. |
| `electron_density`, `hole_density` | Carrier number per cm³ in silicon. Sheet reservoirs give their box-averaged number density. |
| `log_electron_density`, `log_hole_density` | Natural logarithms, preserving finite values below the density underflow limit. |
| `electron_quasi_fermi`, `hole_quasi_fermi` | Electron and hole quasi-Fermi potentials in V, using the solver's electrical sign. |
| `electric_field` | Three components of −∇ψ in V/cm. At an interior node the adjacent edge slopes are interpolated to the node. Boundary slopes use one edge. A planar section has zero transverse component. |
| `generation`, `recombination` | Applied optical pair generation and signed net SRH recombination in cm⁻³ s⁻¹. Negative SRH recombination represents thermal generation. Region-built electrostatic sections can evaluate the initial pair rate with electron and hole potentials fixed by separate reference reservoirs. |
| `charge_density` | Net Poisson charge in C/cm³, including trapped, ionized and fixed interface charge distributed over the adjoining silicon box. |
| `silicon_volume`, `transport_volume` | Silicon box weights in cm³ (cm³ per cm² for a stack). The transport weight excludes the imposed reservoirs and is zero when transport is disabled. |

Missing values are JSON null and NumPy NaN. Multiply charge density by silicon volume and sum with `np.nansum` to compare space charge with the negative sum of electrode charges. The integral of q(G−R) over the transport boxes equals the sum of conventional electron currents into all contacts, and the negative of the corresponding hole sum. Read the components with `result.carrier_current(contact, "electron", point)` or `"hole"`. In a selective reverse-biased photodiode either collecting contact measures the pair current. A biased conductor can also carry current injected at one contact and collected at another.

## Carrier generation

A nonnegative `physics.generation` number creates that many pairs per cm³ per second in silicon. An object sums a uniform `rate`, a list of `regions`, a `profile` and `illumination`. A region accepts `rate` and optional `x`, `y`, `z` bounds in cm. Set `y` to the two faces of a layer to illuminate that layer. The calculation integrates partial silicon boxes at region boundaries. A profile contains flat `values` in electrical node order (x fastest, then y, then z). Optional increasing `axes` in x, y, z order specify a user mesh covering the device. The solver uses multilinear interpolation there.

```python
light = {"illumination": {"face": "y-", "spectrum": [
    {"wavelength_nm": 650, "photon_flux": 1e14},
    {"wavelength_nm": 850, "irradiance": .001}],
    "transmission": [[600, .85], [900, .91]]}}
r = device.stack(300, layers, [{"top": .2}], physics={"generation": light},
                 controls={"frequencies": [1e3, 1e8], "noise": {}})
```

Each bin supplies integrated incident photons/(cm² s) or W/cm². A face is `x-`, `x+`, `y-`, `y+`, or either z face of a volume. The default transmission is one. A wavelength table specifies the fraction entering silicon. Each ray traverses silicon by Beer's law, integrating absorption over each half-cell. Set `illumination.absorption` (also the `device.photodiode` keyword `absorption`) to select silicon data.

| Value | Coefficient used in each optical bin |
|---|---|
| `"auto"` (default) | Green at 249–473 K and 250–1450 nm, Franta elsewhere within its range. A bin outside both ranges raises an error. |
| `"green"` | Table 1 band-to-band absorption at 300 K, scaled by (T/300 K) to the power 300 K × Cα using equations 9–10. Interpolation is linear in log absorption between wavelengths. [Green (2008)](https://doi.org/10.1016/j.solmat.2008.06.009) |
| `"franta"` | Float-zone silicon dispersion model, 300–1100 nm and 10–300 K. Interpolation is linear in log absorption over wavelength and temperature. [Franta et al. (2017)](https://doi.org/10.1016/j.apsusc.2017.02.021) |
| `[[nm, alpha], ...]` | User data at the solve temperature. Give increasing wavelengths and nonnegative coefficients in cm⁻¹. Coefficients are interpolated linearly, and each bin must lie inside the table. |

At the 249 K handover, α changes by −7.1% at 450 nm, +3.3% at 650 nm, −25.5% at 850 nm and −21.9% at 1100 nm. An explicit source keeps a temperature sweep on one model within its range. At 295 K, Green differs from Schinke's independent measurement (in the tabulation of refractiveindex.info) by −10.8%, −1.9%, +2.0% and −7.2% at these wavelengths. [Schinke et al. (2015)](https://doi.org/10.1063/1.4923379)

At 78 K and 1080 nm, the photoluminescence measurement gives approximately 0.008 cm⁻¹ (read from Fig. 4, about 15% per vertical pixel). Franta gives 0.061 cm⁻¹. Extrapolating Green for this comparison gives 0.0096 cm⁻¹, closer at this wavelength. At 1100 nm the photoluminescence line reads about 0.0010 cm⁻¹, and the transmission data of MacFarlane et al. drawn beside it about 0.002 to 0.003. Franta gives 0.035 and the extrapolated Green 0.0030 cm⁻¹, three times the photoluminescence value and within the older transmission data. A user-supplied table can carry a measured cold absorption edge into the simulation. [Nguyen et al. (2014), Fig. 4](https://doi.org/10.1063/1.4862912)


| Control or result | Meaning |
|---|---|
| `controls.light` | Dimensionless multiplier of the generation profile. `dc` defaults to 1. A transient accepts `levels` (one per bias plateau after the first) or `sine` with offset, amplitude, frequency in Hz and optional phase in radians. With one DC bias these waveforms run at fixed contact voltages. The transient records the scale at each accepted time. |
| `result.optical_response(contact)` | Complex terminal current per unit change of the multiplier at each bias and frequency. Units are A or A/cm² for stacks. |
| `result.noise(contact, source="generation")` | One-sided pair-creation shot noise. Each local Poisson source uses the difference between electron and hole adjoint weights, preserving their correlation. |

## Vertical photodiodes

`device.photodiode(temperature, layers, bias, wavelength_nm=..., area_cm2=...)` solves a dark stack and a separate monochromatic stack for each wavelength. Layer doping and thickness use the stack units. Bias is anode minus cathode in V. The p-type end is the anode. Set `face="y-"` for illumination of the first layer, or `"y+"` for the last. Set `irradiance` in W/cm² and optionally supply the surface transmission table. Repeat the call at each temperature of interest.

| Result | Units and axes |
|---|---|
| `dark_current`, `capacitance` | A and F versus bias, with C from the dark terminal Im(Y)/ω at the first frequency |
| `responsivity`, `quantum_efficiency` | Dark-subtracted A/W and collected carriers per incident photon versus bias and wavelength |
| `ac_responsivity`, `noise` | Complex A/W and illuminated terminal A²/Hz, with frequency as the last axis |
| `bandwidth` | First −3 dB crossing relative to the first frequency, in Hz. Choose a frequency grid spanning the passband and roll-off. A missing crossing gives NaN. |
| `model(name)` | SPICE diode card for this area and temperature, using the sampled DC and capacitance curves |

At −0.5 V and 850 nm the default 10.4 µm stack gives QE 0.416 with Green and 0.492 with Franta. The Green absorbed fraction at that thickness is 0.426. In a
voltage-clamped dark-current check, the circuit solver's junction conductance
`gmin` adds `gmin × V` to the terminal current. At −0.5 V, a 1 pS conductance
adds −0.5 pA, which can dominate the simulated cryogenic leakage. Use
`.options gmin=0` for a direct comparison of a voltage-clamped diode
with its extracted dark-current table.

## Terminal noise

| Control or result | Meaning |
|---|---|
| `controls.noise` | Pass `{}` with `controls.frequencies` to request one-sided spectra at each bias and frequency. Uses the classical isothermal AC system. |
| `result.noise(contact, other)` | Short-circuit current cross-spectrum E[Iᵢ Iⱼ*] in A²/Hz. One contact selects an autospectrum. With no contacts the last two axes are the full contact matrix. Stack noise refers to 1 cm² of area. |
| `result.noise(source=...)` | Select `electron_diffusion`, `hole_diffusion`, `bulk_recombination`, `interface_traps`, `band_edge_traps` or `oxide_traps`. |
| `controls.noise.spatial` | Store a matrix per grid node. `result.noise(spatial=True)` has axes (bias, frequency, y, x, contact, contact) in a section and (bias, frequency, z, y, x, contact, contact) in a volume. An edge contributes half to each end. |
| `result.gate_referred_noise()` | Total drain noise divided by squared gate-to-drain admittance, in V²/Hz. An undefined gain gives NaN. |
| `physics.interface_traps.acceptor.level`, `donor.level` | An optional discrete level with `density` in cm⁻² and `depth` in eV inward from its band edge. Uses the shared interface occupation time constant. |
| `physics.interface_traps.acceptor.edge_time_constant`, `donor.edge_time_constant` | Optional relaxation time in s for each exponential edge DOS. An explicit value puts its noise in `band_edge_traps`. Omit it to use the shared kinetics and the `interface_traps` spectrum. The same times apply to AC and transient occupancy. |
| `controls.noise.oxide_traps` | Dilute uniform DOS `density` (cm⁻³ eV⁻¹), `depth` and attenuation length `lambda` (cm), surface time `tau0` (s), and `carrier` (`electron` by default or `hole`). |

The impedance-field calculation solves a transposed complex Jacobian per contact and frequency. Local diffusion is 4kT times the edge conductivity. For a biased edge the conductivity uses the logarithmic mean of the two directional Scharfetter–Gummel rates, including the Fermi-gas diffusion enhancement. The zero-bias limit is continuous. An SRH capture or release changes both carrier populations in the same box. Interface occupation has variance f(1−f). Near-interface oxide charge is projected onto the silicon interface, with independent fluctuations and τ(z) = τ₀ exp(z/λ). Its depth integral gives a finite band of flicker noise. This dilute oxide source omits its own feedback on the DC charge and AC capacitance. Process-specific trap densities and kinetics must come from the device under study.

## Self-heating

| Control or result | Meaning |
|---|---|
| `controls.thermal.contacts` | Map of electrode names to resistance to the temperature bath in K/W (K cm²/W for a stack). Zero fixes an electrode at the bath temperature. Other surfaces are adiabatic. |
| `controls.thermal.thin_film` | Use the silicon film conductivity fit when true. The default uses high-purity bulk silicon. |
| `controls.thermal.interface_resistivity` | Si/insulator boundary resistance times area (K cm²/W). Positive values allow a temperature jump across each interface. Zero, the default, gives a continuous temperature. |
| `result.lattice_temperature()` | Temperature in K with axes (bias, y, x). Void nodes are NaN. At an interface the array reports the silicon-side temperature. |
| `result.heat()` | Per-bias terminal electrical power, lattice dissipation and heat flow to each sink in W (W/cm² for stacks), outer iterations, and mean front-interface temperature under the gate when present. |

The steady heat equation shares the electrical grid. Dissipation comes from each carrier's
flux times its quasi-Fermi voltage drop and from recombination. The outer iteration updates
the local carrier statistics, band gap, dopant ionization, scattering and saturation velocities.
Permittivity for Poisson's equation is fixed at the bath value. This classical DC calculation
uses a prescribed bath and covers lattice temperatures of 1–573 K. A device at rest stays at the
bath temperature: a heating below the last digit of that temperature is not iterated.

Bulk silicon uses log interpolation of the published high-purity conductivity table. Every insulating cell uses vitreous SiO₂ thermal conductivity, including a layer with custom electrical permittivity. The thin-film silicon fit was calibrated for a 6 nm film and
extrapolated by its authors at low temperature. The 1 K point of the bulk silicon table is
also an extrapolation. A finite boundary conductance couples the two material temperatures through the interface length times device width. The oxide side conducts along the interface independently. Electrode resistances apply to the full device width. To use an area-specific source or drain value, divide it by the physical area of that contact. Contact resistances and boundary scattering depend on the process.
[Bulk silicon, p. 394](https://doi.org/10.1063/1.3253100) ·
[Vitreous SiO₂](https://doi.org/10.1103/PhysRevB.4.2029) ·
[Thin-film silicon, Eq. 6](https://arxiv.org/abs/2309.04199)

## Compact MOSFET extraction

One geometry-specific card fits transfer current, output current and quasi-static gate capacitance across temperatures. The evaluator in `electronsim_core::models::cryo_ekv` uses the EKV inversion-charge relation, a band-tail voltage floor and Ward–Dutton charge partition. Threshold and mobility coefficients describe the supplied geometry. The band-tail interpolation and scattering coefficients are approximations used by this implementation. [Enz, Krummenacher and Vittoz](https://doi.org/10.1007/BF01239381) · [Sallese et al.](https://doi.org/10.1016/S0038-1101(02)00336-2) · [Ghibaudo et al.](https://doi.org/10.1016/j.sse.2020.107820)

| Python API | Inputs and results |
|---|---|
| `result.extraction_curve(current=True, capacitance=False)` | Exports the run temperature in K, terminal voltage rows in drain, gate, source, body order and the requested measurements. The SOI back gate occupies the body column. Request `controls.capacitance` in the simulation to export Cgg. |
| `device.extract_ekv(curves, initial=..., width_um=..., length_um=...)` | Accepts measured arrays in the same format. Each curve has `temperature`, `volts`, and one or both of signed `id` in A and `cgg` in F. Set `initial={"polarity": "p"}` for a p-channel device. The width (default 1 µm) sets the current classification in A/µm. Supply the gate length in µm to enable instance length checks. Both dimensions travel with the card. |
| `floor_current`, `weak_current` | By default, the fit uses weak-current data from 1e−15 through 1e−7 A/µm and strong-current data above that. Positive and negative drain biases use the same magnitude thresholds. |
| `weak_scale`, `relative_scale`, `fit_gm_over_id` | MPFIT minimizes scaled residuals. Default scales are 0.3 decade for weak current and 0.1 for fractional errors in strong current and Cgg. Optionally include fractional error in interval gm/Id from adjacent transfer points. |
| `fit_gds`, `gds_scale` | Fit channel-length modulation to adjacent output samples above the current floor where the positive secant conductance is below 10% of the DC chord conductance. The default residual scale is 0.2. The fit needs saturation data at multiple drain and gate voltages. |
| Fit result | `card` is serializable as JSON. Each `residuals` entry gives the curve, point, quantity, measured value, prediction and unscaled error. `standard_errors` reports local one-sigma estimates from the linearized covariance and residual scatter. An active bound or drop in numerical rank can yield `None`. Also inspect `converged`, `termination` and `iterations`. |
| `device.evaluate_ekv(card, temperature, volts)` | Returns signed drain current, natural logarithm of its magnitude, four charges, `did_dv` in S, `dq_dv` in F, `noise_conductance` in S, `white_drain_noise` in A²/Hz and `flicker_drain_noise_1hz` in A²/Hz at 1 Hz for each bias row. All terminal arrays use D, G, S, B order. Exactly zero drain bias gives `ln_abs_id=None`. |

Supply several drain biases, a range of gate voltages, and multiple temperatures to distinguish the temperature and field coefficients. Derived gm/Id samples share current measurements, so formal errors can understate uncertainty in a measured data set. The example generates the default bulk nMOS, bulk pMOS and SOI nMOS cards. It refines gate spacing in weak inversion before fitting to resolve current decades at 4.2 K. Run `python examples/cryo_extract.py OUTPUT_DIR`. [Extraction example](../../examples/cryo_extract.py) · [Fitted cards](../../examples/data/cryo-ekv)

For each shipped card, the table gives the largest error across the 300, 77 and 4.2 K extraction curves. RMS values are calculated separately at each temperature.

| Card | Strong-current RMS | Weak-current maximum (decade) | gm/Id RMS | gm/Id maximum | Cgg RMS |
|---|---:|---:|---:|---:|---:|
| Bulk nMOS | 9.86% | 0.257 | 8.58% | 25.09% | 10.93% |
| Bulk pMOS | 10.38% | 0.223 | 7.65% | 20.59% | 14.33% |
| SOI nMOS | 8.21% | 0.345 | 7.34% | 21.86% | 9.52% |

Between the fitted curves the cards are less accurate, mostly just above threshold when cold. `python examples/cryo_extract.py examples/data/cryo-ekv --check` compares each card with its device at drain voltages of 0.2 and 0.8 V and gate voltages of 0.4, 0.5, 0.7 and 1.0 V, none of them fitted. The first number is the RMS current error from 0.1 to 10 µA/µm, the second the RMS error above that.

| Card | 300 K | 77 K | 4.2 K | Largest single error |
|---|---:|---:|---:|---|
| Bulk nMOS | 4.80% / 4.63% | 18.46% / 7.60% | 15.61% / 9.96% | −26% at 77 K, 0.325 V gate |
| Bulk pMOS | 3.59% / 2.29% | 11.81% / 6.41% | 11.32% / 5.34% | +38% at 4.2 K, 0.325 V gate |
| SOI nMOS | 3.05% / 5.85% | 17.68% / 6.44% | 8.04% / 7.86% | −19% at 77 K, 0.700 V gate |

At |Vgs| = |Vds| = 0.8 V, independent centered 0.1 mV grid perturbations and compact drain derivatives agree within 18.2%. Across all qualifying saturation intervals, the 20% target fails at several gate and drain biases. The table gives relative RMS errors for those intervals.

| 250 nm device | 300 K | 77 K | 4.2 K |
|---|---:|---:|---:|
| Bulk nMOS | 13.2% | 35.8% | 68.7% |
| Bulk pMOS | 9.2% | 17.0% | 21.4% |
| SOI nMOS | 42.6% | 40.8% | 86.9% |

### Noise of the 130 nm typical cards

All six library lengths per polarity carry both noise descriptions in TT, SS,
FF, SF and FS. For devices beyond the typical 130 nm extraction, the grid
white ratio scales the local thermal floor, and gate-referred grid flicker
scales inversely with active gate area. The measured selection uses the 300 K
PSP spectrum of each length and corner, 130 nm included, at the drain current
that the card carries at each bias of the table. A current source or a mirror
sets the current of an analogue transistor, and its noise follows that current.
The gate voltage does not have to agree: the long cards overestimate the
threshold by several hundred millivolts ([gate lengths](#transfer-of-the-process-description-across-gate-lengths)),
so at one gate voltage the kit can carry a hundred times the current of the
card. White drain noise is matched as a current spectrum and flicker as a gate
voltage, so the flicker current follows the transconductance of the card. Below
the lowest gate voltage of the table its ratio is held, which is a
moderate-inversion value for the shortest devices. Cold devices share the short-channel
Fano table and use their own current and transconductance for the flicker
transfer. This assumes the same suppression at longer lengths. Reproduce
each polarity with `cryo_noise_cards.py --transfer-family DIR --pdk KIT --pol P`.


The optional JSON `noise` table has temperature (K), drain magnitude (V) and
gate-to-source voltage (V, polarity normalised) axes. The last axis varies
fastest. `white_ratio` scales the EKV thermal spectrum and `gate_flicker` is
the 1 Hz input-referred density in V²/Hz at the reference width. Evaluation
uses log-density interpolation, clamps at the end knots and exchanges source
and drain when the bias reverses. At zero drain bias the white ratio is one.
Tables without a measured body-bias dimension use the zero-body-bias correction.
Cards without a table use their original thermal source and scalar `kf`.

The example runs the calibrated 10 µm wide sections at 4.2, 77 and 300 K,
embeds both access resistors through the complex terminal admittance and
adds their thermal noise. White channel noise comes from electron and hole
diffusion on the grid. The oxide-trap calibration uses one effective density
per gate bias, shared across drain biases and temperatures. It absorbs the
bias dependence of the PSP noise into an effective trap population. It is
not an independent determination of the oxide DOS. The maximum absolute
calibration residuals at 300 K were 2.032 dB (n) and 2.631 dB (p)
at the five gate voltages from 0.4 to 1.2 V, three drain voltages from 0.05
to 1.2 V and six frequencies from 1 Hz to 100 kHz. Use
`examples/cryo_noise_cards.py --sections DIR --pdk KIT --out GRID --pol n --temperature 300`
for each polarity and temperature, then `--apply-to CARD_DIR --pdk KIT --out GRID --pol n`
for each polarity.

`examples/cryo_noise_cards.py --pdk KIT --pol n --compare` sets the finished
cards of all six lengths against the kit's PSP model at 300 K and equal drain
current. With the measured selection (`noisemod=1`), the warm white correction
is PSP's white drain-current PSD at the card's drain current, divided by the
EKV thermal PSD, and the flicker is the kit's gate-referred coefficient. Both
agree at the biases of the table. Between them (gate 0.5 to 1.1 V, drain 0.1
to 0.9 V) the white noise differs by up to 0.71 dB (nMOS) and 0.66 dB (pMOS),
and the flicker noise by up to 1.43 and 1.32 dB. At 0.3 V gate, below the
table, the white noise differs by up to 1.35 and 0.78 dB and the flicker noise
by up to 1.89 and 1.06 dB, most at the shortest lengths. The white ratio is one at zero drain bias and interpolates
in log space to the first calibrated point at 50 mV. This gives exactly
4kT gd0 at equilibrium for either polarity, including pMOS for which the
kit itself includes an excess. The stand-alone include accepts
`.param sg13_noisemod=0` after the include to select the original grid.
On that grid the warm white card/PSP ratios are 0.66–1.17 (n) and
0.41–0.75 (p).

The measured white model below 100 K uses
`F (2q |Id| + 4kT gds² |Vds/Id|)`, with the differential conductance taken
at the drain end after source/drain exchange. At zero bias it uses 4kT gd0.
The 180 nm nMOS data set fixes the temperature and drain dependence at
0.8 V gate. The 120 nm nMOS data set supplies the relative gate dependence
and the bias dependence above 0.2 V drain. Linear interpolation in bias and
temperature joins the Fano factors. The outermost value extends beyond each
axis. Between 100 and 300 K a linear blend of the predicted PSD and the
PSP-calibrated thermal PSD reaches the kit at 300 K. The 130 nm card uses
these data for both polarities. A cold SG13G2 measurement and an independent
cold pMOS or gate-length law remain open. [Ohmori and Amakawa, EDTM 2023,
Sec. IV.E and Fig. 7](https://doi.org/10.1109/EDTM55494.2023.10103124) ·
[Ohmori and Amakawa, TED 2021, Eqs. 2 and 4 and Fig. 6](https://doi.org/10.1109/TED.2021.3059720)

The measured flicker table scales the 300 K gate-referred coefficient of the
kit, taken at the card's drain current, by the ratio of Kiene's 4.2 K and room-temperature fits at matched |Id/gm|.
The reference devices are 1 µm wide, 40 nm long bulk nMOS and pMOS at
gate voltage equal to drain voltage. Each fit uses the flat-band PSD times
`(1 + Ω |Id/gm|)²`. The log ratio varies linearly with temperature between
4.2 and 300 K. At 77 K this is an interpolation assumption. The source
measures the ratio at 10 Hz. Applying it to the entire flicker band and to
other geometries transfers the broadband 1/f background. Individual
random-telegraph peaks require separate data. [Kiene et al., Fig. 7(f,h)
and Eq. 3](https://arxiv.org/abs/2405.17685)

At 4.2 K and 0.8 V gate, 1.2 V drain, the typical nMOS grid gives only
0.00534 times full shot noise. Its diffusion sources omit injection partition
noise and hot-carrier transport in short saturated channels. The cold flicker
coefficient carries the room-temperature trap population and Fermi occupancy
to low temperature. The 1/f approximation uses the low-frequency level.
Cold minority-carrier and displacement responses can depart from it near
cutoff. Spatial refinement also changes some strong-inversion cold source
densities appreciably. Cold circuit tables quantify the model response.
At a gate and drain bias of 0.8 and 0.1 V, the nMOS grid gives
S/(2qI + 4kTgds) of 0.370, 0.160 and 0.00787 at 300, 100 and 4.2 K. Its
white noise falls with temperature as thermal noise does. Ohmori and
Amakawa measured white noise dominated by shot noise from 300 K down to
3 K, which depends on temperature far less. Measured low-frequency noise
also depends on geometry and polarity. [Ohmori and Amakawa](https://doi.org/10.1109/EDTM55494.2023.10103124), [Kiene et al.](https://arxiv.org/abs/2405.17685)

#### 4.2 K spatial convergence

Doubling the uniform subdivisions from four to eight changes six white PSDs
and eight oxide coefficients by more than 5%, across ten of the 40 bias points.
The comparison uses the 1 Hz white PSD at every bias and gate-referred oxide noise
at six frequencies for each finite drain voltage. At zero drain the DC
transconductance vanishes. Finer meshes near the surface replace both
of the uniform ones at those points. Across all 220 spectral values, the largest
absolute change on the final mesh pairs is 4.63%, in pMOS oxide noise at
50 mV drain and 0.8 V gate magnitude. The largest nMOS change is 4.34%.

Signed changes below are 100 × (fine/coarse − 1), at terminal voltage
magnitudes. A dash means that a value passes the 5% limit. All bias
points omitted from the table pass on the two uniform meshes.

| MOS | Drain (V) | Gate (V) | White | Oxide 1 Hz | 10 Hz | 100 Hz | 1 kHz | 10 kHz | 100 kHz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n | 0.6 | 0.4 | +10.11% | — | +13.87% | — | — | — | — |
| n | 0.6 | 1.2 | +7.19% | — | — | — | — | — | — |
| n | 1.2 | 0.4 | — | — | — | +29.78% | +14.04% | — | — |
| n | 1.2 | 1.2 | +8.35% | — | — | — | — | — | — |
| p | 0.05 | 0.4 | — | — | — | — | — | — | +5.65% |
| p | 0.6 | 0.4 | — | — | — | +7.40% | −5.77% | — | — |
| p | 0.6 | 1 | −9.07% | — | — | — | — | — | — |
| p | 1.2 | 0.4 | — | — | — | — | +8.49% | +11.50% | — |
| p | 1.2 | 1 | −7.83% | — | — | — | — | — | — |
| p | 1.2 | 1.2 | +7.07% | — | — | — | — | — | — |

The strong-inversion points need a finer mesh in the contact overlaps, and
the weak-inversion ones along the channel. The local checks below use eight
uniform subdivisions. Window coordinates are `xmin xmax depth` in nm. Each
row gives the signed white change and the largest absolute oxide change over
six frequencies.

| MOS | Drain, gate magnitudes (V) | Local subdivisions, coarse → fine | White change | Maximum oxide change |
|---|---|---|---:|---:|
| n | 0.6, 0.4 | Overlap 16, window `78 183 8` at 16 → 32 | +0.69% | 2.17% |
| n | 0.6, 1.2 | Overlap 8 → 16 | −3.84% | 0.93% |
| n | 1.2, 0.4 | Overlap 16, window `78 183 8` at 32, surface `100 182 0.4` at 32 → 64 | −0.10% | 1.57% |
| n | 1.2, 1.2 | Overlap 8 → 16 | −4.34% | 0.83% |
| p | 0.05, 0.4 | Overlap 16, window `78 153 8` at 16 → 32 | +0.08% | 0.07% |
| p | 0.6, 0.4 | Overlap 16, window `78 153 8` at 16 → 32 | −0.52% | 1.52% |
| p | 0.6, 1 | Overlap 8 → 16 | −0.64% | 0.11% |
| p | 1.2, 0.4 | Overlap 16, window `78 153 8` at 16 → 32 | −0.49% | 2.68% |
| p | 1.2, 1 | Overlap 8 → 16 | −1.98% | 0.35% |
| p | 1.2, 1.2 | Overlap 16 → 32 | −0.42% | 0.06% |

Use `python examples/cryo_noise_cards.py --sections DIR --pdk KIT --temperature 4.2 --pol P --mesh-divisions M --out GRID`
with P set to n or p and M to 4 or 8. Add `--batch-drains` to share all 20
points across the Rayon pool before writing that polarity’s four rows.
Simultaneous bias points each allocate a complete system. The four
terminal drives at one bias share its factors. A six-frequency run used 13.0 GiB
of peak host memory with a 32-fold window and 25.5 GiB with the 64-fold surface.
To refine one point, set `--drain D --gate G` and write it to a separate
directory with the desired overlap or window subdivisions.
`--pol P --temperature 4.2 --out GRID --merge-points POINTS` then
replaces those individual gate entries in complete rows. Apply this to
the two independently extracted grids before running `--check-mesh`. Set
`RAYON_NUM_THREADS` to the available worker count. Compare the two output directories
with `python examples/cryo_noise_cards.py --pol P --temperature 4.2 --check-mesh COARSE FINE`.
The command reports each signed change above 5% and exits with status 1 when any value exceeds the limit.

The solver itself was checked on the cross-section extracted before the present
mobility model, at 1.2 V drain and 0.4 V gate. Tightening the DC tolerance
from 10⁻⁶ to 10⁻¹⁰ changed the 1 Hz white PSD by less than 2.63 × 10⁻¹³
relative and the oxide values by less than 3.46 × 10⁻¹². Compensated residual
corrections of the adjoint, twelve in forward order or 24 in transposed
order, gave the same white and oxide PSD. With five uncompensated ones a
1,233 × 537 mesh lost 19% of the white noise.

## Re-centring the SG13G2 low-voltage MOSFETs

The example reads the signed drain currents and recorded terminal biases in the kit's IC-CAP MDM files. The nominal 233, 300 and 398 K filenames correspond to −40, 27 and 125 °C in their headers. The typical PSP comparison includes each DUT's layout dimensions, finger count, junction areas and perimeters. Errors use fractional current above 100 nA/µm and decades below that. Measured currents below 10 pA per DUT or opposite to the applied drain bias are excluded and counted.

Run `python examples/cryo_recenter.py --pdk DIR --calibrate OUTPUT` for the physical calibration. At 27 °C, the 10 µm long DUT sets substrate doping, a gate-work-function offset and surface-scatterer density. The 130 nm DUT adds a Gaussian channel implant 30 nm deep, effective length, junction depth, gate overlap and equal source/drain access resistances. The long-device doping and work function are shared with the short device. The oxide thicknesses are 2.65 nm (n) and 2.45 nm (p), from TGOXPW and TGOXNW in the process specification. The mobility law uses its published coefficients. The initial fit uses room-temperature transfers at 50 mV and 1.2 V drain bias and zero and 0.6 V reverse body bias. The short pMOS is refined on zero and 1.2 V reverse body bias, retaining the turn-on samples and the supply endpoint. The validation includes every recorded transfer and output sweep on the same two DUTs at all three temperatures.

`device.calibrate_mosfet(section, kelvin, volts, currents, knobs)` fits the bounded physical parameters with rmpfit. A section contains a MOSFET `structure`, `physics`, a gate `barrier_shift` (V) and `access_ohm_um` per terminal. Each knob specifies a name (`parameter`), initial value, bounds (`min`, `max`) and an absolute finite-difference `step`. The optional `length_offsets_cm` array gives one drawn-length difference per bias. Each difference is added to the common fitted electrical gate length before solving that geometry. During fitting the measured current sets the voltage drop at each contact. `device.grid_current(section, kelvin, volts)` independently solves both contact drops at each external D,G,S,B voltage row. `device.grid_spectrum(section, kelvin, volts, frequencies, noise=None)` returns intrinsic terminal admittances and spectra at the loaded biases. It interpolates the potentials to successively finer grids and solves the load line on each one. Independent bias points share the Rayon worker pool. The extraction example embeds the access resistors and their thermal noise at the external terminals.

The W = 10 µm, L = 0.13 µm devices give the following measured / grid values at |Vds| = 1.2 V and zero body bias. Threshold uses 100 nA/µm, swing spans 1–100 nA/µm, and on-current uses |Vgs| = 1.2 V. The colder and hotter rows use the 27 °C fit unchanged.

| Device | Nominal K | Threshold magnitude (V) | Swing (mV/dec) | On-current magnitude (µA/µm) |
|---|---:|---:|---:|---:|
| nMOS | 233 | .324 / .363 | 63.5 / 56.3 | 481 / 417 |
| nMOS | 300 | .268 / .300 | 78.8 / 73.0 | 443 / 400 |
| nMOS | 398 | .177 / .195 | 105 / 101 | 390 / 373 |
| pMOS | 233 | .355 / .360 | 63.5 / 59.7 | 204 / 179 |
| pMOS | 300 | .291 / .300 | 79.5 / 76.7 | 193 / 167 |
| pMOS | 398 | .193 / .204 | 107 / 104 | 180 / 151 |

On the 300 K inversion-polarity transfers, the strong-current RMS error (%) and weak-current RMS error (decades) are 21.94 / .542 (n) and 13.21 / .200 (p). Typical PSP gives 16.38 / .221 and 13.39 / .158 on those same points. For the output sweeps the grid gives 19.99 / .583 and 10.99 / .157, against 14.60 / .136 and 17.27 / .224 for PSP. At opposite gate polarity the grid weak errors reach 5.18 and 5.38 decades against .353 and .205 for PSP. Validation reports counts and both gate ranges separately. The 300 K long-device output errors meet the 10% / .3-decade targets.

At 27 °C and zero body bias, the measured nMOS threshold at 50 mV drain bias rises from 264 mV (10 µm long) to 321 mV (130 nm). At 1.2 V it rises from 225 to 268 mV. Raising the drain bias thus lowers the short-device threshold by 53 mV, compared with 36 mV in the laterally uniform channel-implant fit. This supports testing a pocket of counterdoping near each junction. These transfers alone do not identify its profile. The pMOS threshold at 50 mV instead falls from 583 to 342 mV with decreasing length. At that drain bias removing the fitted pMOS access resistance raises the short-device on-current from 21.5 to 23.1 µA/µm, past the measured 21.9. A change in access resistance alone cannot be inferred from the high-drain on-current deficit. With both contacts ideal, the high-drain current is 172 µA/µm. Disabling velocity saturation gives 283 µA/µm and adding quantum confinement gives 111 µA/µm, each with the original contacts. The measurement is 193 µA/µm. These tests distinguish the directions of the corrections but do not determine a high-field mobility coefficient.

The room-temperature pocket fit reached 3.35 × 10¹⁸ cm⁻³ with a lateral 1/e width of 15.1 nm and a fixed 30 nm depth. The effective gate length and junction depth reached their lower bounds of 100 nm and 20 nm. Its high-drain threshold is 289 mV (21 mV high), swing is 83.8 mV/dec (6.3% high) and on-current is 456 µA/µm against 443 measured. The errors at 233 and 300 K improve, but the 398 K strong-transfer error rises from 21.4% to 32.6%. The timing libraries use the laterally uniform nMOS profile. Its effective length and overlap also reached their lower bounds of 100 and 2 nm, and its access resistance reached zero. The pMOS 15 nm implant trial gave 14.48% / .198 decade on the 300 K transfers. The selected 30 nm trial gave 13.21% / .200 decade. It met both threshold and swing targets, matched the PSP strong-transfer error and improved on both output errors. Its weak-transfer error remains above PSP's .158 decade. Its overlap and effective length reached their lower bounds of 2 and 70 nm, with 79 Ω·µm of access resistance per terminal. These bounds and the on-current deficit limit the physical interpretation of the fit. The long sections are identical across trials. To reproduce the three candidates, run `--profile-trials OUTPUT` after `--calibrate OUTPUT`.

| Short-device trial | K | Inversion transfer, % / decades | Inversion output, % / decades | Opposite-gate transfer, decades |
|---|---:|---:|---:|---:|
| Selected nMOS | 233 | 26.02 / 1.185 | 27.02 / .999 | 9.381 |
| Selected nMOS | 300 | 21.94 / .542 | 19.99 / .583 | 5.184 |
| Selected nMOS | 398 | 21.38 / .200 | 16.68 / .235 | 1.355 |
| nMOS pocket | 233 | 20.97 / .677 | 23.96 / .511 | 7.894 |
| nMOS pocket | 300 | 18.37 / .283 | 15.43 / .236 | 4.212 |
| nMOS pocket | 398 | 32.63 / .392 | 27.76 / .270 | 1.102 |
| Selected pMOS | 233 | 19.84 / .747 | 16.70 / .201 | 8.932 |
| Selected pMOS | 300 | 13.21 / .200 | 10.99 / .157 | 5.381 |
| Selected pMOS | 398 | 9.80 / .096 | 8.61 / .111 | 2.100 |

Run `python examples/cryo_recenter.py --pdk DIR --extract OUTPUT` after calibration to extract one card per polarity and drawn standard-cell length. A 3 meV mobile band tail and the peak and integrated in-gap density of localized edge states come from published 28 nm bulk nMOS measurements. Each exponential has a peak of 3.99 × 10¹³ cm⁻² eV⁻¹ and a decay energy of 12.53 meV. Transferring the parameters across processes and reflecting the states about the valence edge for pMOS are assumptions. The kit's lowest measurement temperature is 233 K. [Beckers, Jazaeri and Enz, Fig. 4](https://arxiv.org/abs/2309.13667)

| Polarity | Grid temperature (K) | Threshold magnitude (V) | Swing (mV/dec) | On-current magnitude (µA/µm) |
|---|---:|---:|---:|---:|
| nMOS | 300 / 77 / 4.2 | .300 / .485 / .535 | 73.0 / 24.1 / 20.7 | 400 / 456 / 484 |
| pMOS | 300 / 77 / 4.2 | .300 / .480 / .528 | 76.7 / 27.3 / 22.8 | 167 / 222 / 257 |

In a measured 160 nm bulk nMOS, cooling from 300 to 4 K raised threshold from 0.40 to 0.55 V, reduced swing from 87.0 to 22.8 mV/dec and raised on-current from 1.5 to 2.0 mA at 1.8 V. The SG13 grid gives a larger threshold shift (+235 mV against +150), a similar swing reduction (3.53× against 3.82×) and a smaller on-current increase (1.21× at 1.2 V against 1.33×). The same paper’s 1.6 µm-long pMOS gives about 40 mV/dec at 4 K. Length, bias and extraction conventions differ. This comparison uses no cold data for fitting. At 4.2 K the compact cards give 15.6 / 17.3 mV/dec and 512 / 258 µA/µm (n / p). [Incandela et al., Table III and Fig. 14](https://doi.org/10.1109/JEDS.2018.2821763)

At 77 K, measurements on the 130 nm SKY130 process also show larger maximum on-current for an 8 µm nMOS and a 2 µm pMOS at 1.85 V. The SG13 short-device grids give increases of 14% and 33% at 1.2 V. [Beall et al., Fig. 2](https://doi.org/10.1088/1748-0221/21/11/P11014)

### Transfer of the process description across gate lengths

After calibration, `--check-lengths OUTPUT` changes the grid gate length by the change in drawn length. This preserves the electrical-length offset, work function, doping profile, oxide, mobility and contact resistances. The nearest 10 µm-wide measurements for 150, 180, 250, 500, 700 and 1000 nm are respectively 150, 180, 180, 500, 500 and 1200 nm. The table compares identical inversion-polarity biases for the grid and typical PSP. Each entry gives strong-current RMS error (%) / weak-current RMS error (decades). The command also reports opposite-polarity leakage, exclusions and sample counts.

| Nominal K | Measured L (nm) | MOS | Grid transfer | PSP transfer | Grid output | PSP output |
|---:|---:|---|---:|---:|---:|---:|
| 233 | 130 | n | 26.02 / 1.185 | 19.97 / 0.283 | 27.02 / 0.999 | 25.90 / 0.269 |
| 233 | 130 | p | 19.84 / 0.747 | 14.57 / 0.244 | 16.70 / 0.201 | 18.52 / 0.299 |
| 233 | 180 | n | 59.32 / 2.735 | 13.35 / 0.219 | 67.09 / 2.514 | 14.65 / 0.102 |
| 233 | 180 | p | 53.42 / 2.386 | 21.26 / 0.298 | 59.03 / 1.994 | 24.53 / 0.361 |
| 300 | 130 | n | 21.94 / 0.542 | 16.38 / 0.221 | 19.99 / 0.583 | 14.60 / 0.136 |
| 300 | 130 | p | 13.21 / 0.200 | 13.39 / 0.158 | 10.99 / 0.157 | 17.27 / 0.224 |
| 300 | 150 | n | 34.72 / 0.946 | 31.60 / 0.409 | 40.57 / 0.925 | 26.09 / 0.300 |
| 300 | 150 | p | 38.36 / 1.033 | 21.76 / 0.221 | 41.42 / 0.975 | 25.37 / 0.329 |
| 300 | 180 | n | 56.52 / 1.856 | 24.55 / 0.299 | 64.10 / 1.794 | 22.24 / 0.221 |
| 300 | 180 | p | 52.99 / 1.651 | 22.92 / 0.235 | 58.31 / 1.556 | 26.29 / 0.323 |
| 300 | 500 | n | 78.18 / 3.774 | 41.84 / 0.355 | 83.85 / 3.705 | 53.31 / 0.350 |
| 300 | 500 | p | 68.23 / 2.591 | 10.43 / 0.230 | 75.22 / 2.450 | 13.42 / 0.265 |
| 300 | 1200 | n | 81.77 / 4.309 | 34.13 / 0.384 | 85.97 / 4.179 | 50.47 / 0.357 |
| 300 | 1200 | p | 69.93 / 2.793 | 5.06 / 0.193 | 74.58 / 2.549 | 5.41 / 0.181 |
| 398 | 130 | n | 21.38 / 0.200 | 36.82 / 0.263 | 16.68 / 0.235 | 25.58 / 0.164 |
| 398 | 130 | p | 9.80 / 0.096 | 8.35 / 0.288 | 8.61 / 0.111 | 8.77 / 0.079 |
| 398 | 180 | n | 50.39 / 1.216 | 58.54 / 0.425 | 57.75 / 1.163 | 56.65 / 0.396 |
| 398 | 180 | p | 51.19 / 1.194 | 15.48 / 0.351 | 56.36 / 1.146 | 18.68 / 0.154 |

The laterally uniform channel implant increasingly overestimates the threshold as length grows. At 500 nm and 300 K the nMOS threshold at 1.2 V drain bias is 424 mV in the grid versus 199 mV measured, with 127 versus 255 µA/µm on-current. The short-device implant extends across the entire longer channel, while the independently calibrated 10 µm section uses the background doping. The measurements constrain the missing length dependence but do not determine a unique lateral dopant profile. The cold cards inherit this systematic error.

#### Joint fit with a held-out gate length

The joint trial uses the long-device background doping and fitted work function for each polarity. It replaces the uniform channel implant with Gaussian pockets at both ends, with a fixed vertical 1/e depth of 30 nm. At the recorded room temperature of 300.15 K, 160 transfer points per polarity span five lengths and both weak and strong inversion. The fit adjusts peak concentration, lateral reach, one electrical-length offset and equal source/drain access resistances. The 180 nm geometry, 233 K and 398 K never enter the objective. The table uses every recorded inversion-polarity transfer and output sweep in validation. Entries give strong-current RMS (%) / weak-current RMS (decades). [Joint calibration example](../../examples/cryo_joint_lengths.py)

| K | L (nm) | MOS | Pocket transfer | PSP transfer | Pocket output | PSP output |
|---:|---:|---|---:|---:|---:|---:|
| 233 | 130 | n | 39.59 / 0.650 | 19.97 / 0.283 | 31.85 / 0.449 | 25.90 / 0.269 |
| 233 | 130 | p | 25.91 / 0.658 | 14.57 / 0.244 | 22.92 / 0.107 | 18.52 / 0.299 |
| 233 | 180 | n | 30.82 / 0.884 | 13.35 / 0.219 | 29.39 / 0.671 | 14.65 / 0.102 |
| 233 | 180 | p | 24.97 / 0.778 | 21.26 / 0.298 | 25.36 / 0.077 | 24.53 / 0.361 |
| 233 | 10000 | n | 19.05 / 0.518 | 9.09 / 0.299 | 21.46 / 0.438 | 13.48 / 0.256 |
| 233 | 10000 | p | 3.75 / 1.340 | 4.76 / 0.214 | 4.43 / 0.091 | 5.18 / 0.107 |
| 300 | 130 | n | 38.31 / 0.149 | 16.38 / 0.221 | 28.84 / 0.160 | 14.60 / 0.136 |
| 300 | 130 | p | 18.62 / 0.130 | 13.39 / 0.158 | 17.04 / 0.090 | 17.27 / 0.224 |
| 300 | 150 | n | 27.22 / 0.203 | 31.60 / 0.409 | 24.33 / 0.238 | 26.09 / 0.300 |
| 300 | 150 | p | 14.15 / 0.205 | 21.76 / 0.221 | 12.98 / 0.132 | 25.37 / 0.329 |
| 300 | 180 | n | 22.06 / 0.350 | 24.55 / 0.299 | 20.35 / 0.369 | 22.24 / 0.221 |
| 300 | 180 | p | 16.79 / 0.208 | 22.92 / 0.235 | 17.20 / 0.031 | 26.29 / 0.323 |
| 300 | 500 | n | 17.80 / 0.095 | 41.84 / 0.355 | 15.78 / 0.126 | 53.31 / 0.350 |
| 300 | 500 | p | 12.16 / 0.361 | 10.43 / 0.230 | 15.49 / 0.115 | 13.42 / 0.265 |
| 300 | 1200 | n | 9.33 / 0.162 | 34.13 / 0.384 | 9.45 / 0.183 | 50.47 / 0.357 |
| 300 | 1200 | p | 5.13 / 0.394 | 5.06 / 0.193 | 5.94 / 0.075 | 5.41 / 0.181 |
| 300 | 10000 | n | 8.77 / 0.244 | 4.46 / 0.197 | 12.98 / 0.260 | 8.74 / 0.167 |
| 300 | 10000 | p | 1.69 / 0.595 | 3.46 / 0.161 | 1.77 / 0.034 | 3.64 / 0.132 |
| 398 | 130 | n | 46.86 / 0.225 | 36.82 / 0.263 | 40.19 / 0.143 | 25.58 / 0.164 |
| 398 | 130 | p | 13.96 / 0.059 | 8.35 / 0.288 | 13.49 / 0.072 | 8.77 / 0.079 |
| 398 | 180 | n | 17.06 / 0.090 | 58.54 / 0.425 | 17.74 / 0.122 | 56.65 / 0.396 |
| 398 | 180 | p | 11.20 / 0.032 | 15.48 / 0.351 | 11.62 / 0.018 | 18.68 / 0.154 |
| 398 | 10000 | n | 10.51 / 0.134 | 7.69 / 0.222 | 10.27 / 0.117 | 6.79 / 0.173 |
| 398 | 10000 | p | 2.31 / 0.208 | 4.10 / 0.640 | 1.84 / 0.010 | 4.27 / 0.175 |

The nMOS fit converged in 17 iterations at 8.54 × 10¹⁷ cm⁻³, 76.4 nm lateral reach, 73.2 nm electrical length at drawn 130 nm and the lower bound of zero access resistance. At the held-out 180 nm length and 300 K, the strong-transfer error falls from 56.52% to 22.06%, below the 24.55% of PSP. At 130 nm the weak-transfer error improves from 0.542 to 0.149 decades, versus 0.221 for PSP. The strong-transfer error grows from 21.94% to 38.31%, versus 16.38% for PSP, and the supply on-current falls from 400 to 313 µA/µm against 443 measured. With no access resistance left to remove, the pocket model lacks nMOS drive at 180 nm (323 against 402 µA/µm) and below.

The pMOS fit converged in 13 iterations at 9.78 × 10¹⁷ cm⁻³, 36.1 nm lateral reach, 63.2 nm electrical length at drawn 130 nm and zero access resistance. At 180 nm and 300 K the strong transfer/output errors fall from 52.99%/58.31% to 16.79%/17.20%. At 130 nm and 300 K they worsen from 13.21%/10.99% to 18.62%/17.04%, and on-current falls from 167 to 148 µA/µm against 193 measured. Three pMOS strong-inversion errors exceed the 1.5× PSP bound, all at 130 nm. Across both polarities, 13 of the 48 inversion sweep groups exceed that bound and 8 exceed 0.5 decade in weak inversion. Both 130 nm sections also regress in strong inversion. The existing typical and process cards remain the basis for the ten timing libraries.

The measured low-drain nMOS threshold falls from 321 mV at 130 nm to 226 mV at 500 nm, then rises to 264 mV at 10 µm. The pMOS threshold magnitudes at those lengths are 342, 350 and 583 mV. The curves constrain this length dependence more strongly than the shape of either pocket. At each fitted section we perturbed the four parameters by their finite-difference steps and evaluated the same 160 weighted current residuals. After normalizing each sensitivity vector to unit length, the dot products for pocket concentration and lateral reach are 0.987 (nMOS) and 0.991 (pMOS). A higher concentration can therefore compensate locally for a shorter reach.

### Standard cells

Run `python examples/cryo_recenter.py --pdk DIR` to compare the extracted cards and typical PSP in the kit's unchanged cells. The substitution scales the transistor by total width, corrects threshold for measured finger-width dependence, and adds area and perimeter junction charge, Miller fringe capacitance and empirical gate current. The corrections come from the 300 K transistor and junction fixtures and the process specification. Their temperature dependence below 233 K is unmeasured. [Substitution file and provenance](../../examples/data/sg13-cryo)

| Cell and model | K | Falling / rising delay or clock-to-Q3 (ps) | Static supply current (pA, input low / high or counter reset) | Supply energy (fJ per transition or increment) |
|---|---:|---:|---:|---:|
| Inverter, PSP | 300 | 24.76 / 28.57 | 35.62 / 70.82 | 5.44 |
| Inverter, card | 300 | 22.71 / 31.13 | 19.14 / 52.14 | 5.09 |
| NAND2, PSP | 300 | 44.35 / 31.35 | 56.07 / 141.64 | 6.15 |
| NAND2, card | 300 | 39.13 / 34.57 | 61.62 / 104.27 | 5.74 |
| Counter, PSP / card | 300 | 193.65 / 160.01 | 2376 / 1815 | 174.74 / 139.82 |
| Inverter, card | 77 | 20.33 / 24.54 | 18.20 / 44.36 | 5.03 |
| NAND2, card | 77 | 33.58 / 27.06 | 60.68 / 88.72 | 5.68 |
| Counter, card | 77 | 127.93 | 1649 | 133.45 |
| Inverter, card | 4.2 | 18.97 / 21.40 | 18.20 / 44.36 | 4.99 |
| NAND2, card | 4.2 | 30.36 / 23.53 | 60.68 / 88.72 | 5.64 |
| Counter, card | 4.2 | 110.56 | 1649 | 131.66 |

The inverter and NAND drive 5 fF at 1.2 V with 20 ps input edges. Delay uses the half-supply crossings, and switching energy integrates VDD current over two full periods. The NAND’s other input is held high. Static high inputs are tied to VDD. The four-bit counter uses the original 1 GHz clock, reset, and 2 fF on each bit. Its energy averages 16 increments and its delay averages the clock edges on which Q3 changes. All three card temperatures count correctly through wraparound. At 4.2 K, typical PSP gives inverter and NAND output minima of 1.163 and 1.200 V. Neither produces a falling transition. The PSP counter operating point does not converge.

## Characterising cells to Liberty

`python examples/cryo_liberty.py --pdk DIR --out OUTPUT --threads 8` measures the typical PSP library at its reference temperature (25 °C) and writes card libraries at 300, 77 and 4.2 K. Use `--cells inv_1 nand2_1 dfrbp_1` to select cells, `--temperature 77` to select a card temperature or `--model psp --temperature 300` for PSP at exactly 300 K. Each corner has a named operating condition and a Celsius nominal temperature. Beside each Liberty file, a compressed CSV contains the measured and reference values at each table coordinate. The JSON gives per-cell and pooled percentiles, throughput, omissions and the sequential event inventory. New state-resolved energy coordinates have no directly comparable kit value in the CSV. In the same output directory, the 300 K card report also compares common points with the measured 25 °C PSP library. [Generator](../../examples/cryo_liberty.py)

`electronsim.liberty.read` and `write` use a small, dependency-free parser. The group tree preserves the order of repeated arcs, conditions, unknown fields, table templates, numeric text and the initial license comment. The complete 84-cell kit library round-trips through this representation. The characteriser takes pin functions, arc types, conditions, table axes, thresholds, units and slew derating from this tree. Its input is a reference topology, one SPICE cell file and a model include.

| Quantity | Measurement |
|---|---|
| Delay and output slew | Drive a linear input ramp at each specified input slew and output load. Measure input-to-output propagation at the library thresholds and output slew between its two slew thresholds. Evaluate all sensitising side-input and stored states consistent with the arc condition. Write the largest delay and largest slew independently. |
| Pin capacitance | Integrate the driven input-source current from the start of the edge until the output has settled, subtract the current at rest before and after it (the mean over one time step, which the alternation of the trapezoidal rule does not reach), divide by voltage swing and average across input states at the first slew/load corner. Store separate rising and falling values and their mean. With `--pin-charge-window ramp`, stop at the end of the drive ramp. |
| Static power | For each reachable input and stored state, multiply the supply voltage by the total current delivered by VDD and the high input sources. For sequential cells, establish the stored state with a clock and solve DC again from that state. |
| Internal switching energy | Integrate the VDD energy across the transition, remove initial and final static power over their respective intervals, then subtract Cload·VDD² for a charging output. A discharging output has no load-charge term. Average the signed energies of sensitising states. Input-pin power groups use the input transition direction. |
| Setup, hold and recovery | Bisect the data or asynchronous-release offset about the active clock edge. An edge-triggered cell must switch in the correct direction within 110% of its unconstrained clock-to-Q delay. For a closing latch, check that the captured bit holds after the data changes. |
| Removal and minimum pulse width | Removal must preserve the reset state through the clock. Pulse widths use the interval between the reference input thresholds on two full-swing ramps, with the rising and falling slopes derived independently. SG13G2 uses half-supply crossings for both. Bisect until the expected state is retained, within 10% of its rail. Test the shortest admissible full-swing pulse directly. |

The native batch releases the Python interpreter lock, parses each circuit once, and shares a DC solution across points with the same initial input voltages. A single 1–32-thread pool distributes cells, states and table points. A failed experiment names its cell, arc and quantity in the report. An incomplete timing group is omitted from the output library.

### Comparison with the typical library

Pass `--extend-slews` to characterise the fast edges produced by the library itself. After measuring the reference grid, the generator adds a slew point at half the fastest measured positive output transition at minimum load when that transition falls below the first knot. It also adds the lightest measured positive receiver capacitance when needed. A second transistor sweep measures the new propagation and constraint coordinates, then checks coverage again. The CSV comparison retains the kit's original row and column indices. The extended points and their coordinates are in the Liberty tables.

At 1.20 V and 25 °C, all 84 reference cells produced measurements. The run made 125,754 initial-state and transient solves, including constraint bisections, in 1,953.61 s on 16 threads of a machine that had other work (64/s). Planning and dispatch took 48.87 s, the native batch took 1,903.87 s and result reduction took 0.87 s. This timing ends before writing the output files. The output of a flip-flop or a latch settles under its load before the measured edge. Relative errors below use absolute differences from the kit's nonzero reference values. The distribution pools points, so cells with more arcs contribute more observations. The JSON also reports each cell separately.

| Quantity | Compared points | Median absolute error | 95th percentile |
|---|---:|---:|---:|
| Delay, both edges | 25,039 | 2.60% | 11.36% |
| Output slew, both edges | 25,039 | 1.60% | 14.45% |
| Pin capacitance, both edges | 400 | 10.10% | 29.89% |
| State leakage | 626 | 5.81% | 8.95% |
| Internal energy | 20,069 | 58.63% | 217.70% |
| All sequential constraints | 2,364 | 5.43% | 62.14% |
| Minimum pulse width (included above) | 156 | 0.99% | 26.80% |

Both delay polarities meet the 5% median and 15% tail targets. For slew, the rising 95th percentile is 12.83% and the falling one is 15.51%. Capacitance depends on the integration window and output feedback. For the inverter's rising input, integrating until the output settles gives 3.75 fF, integrating the input ramp gives 2.99 fF and the kit gives 2.92 fF. The whole-library 5% capacitance target remains unmet.

The inverter at 18.6 ps input slew and 1 fF load gives 4.279 and −1.246 fJ on rising and falling outputs. The corresponding kit values are 1.518 and 1.549 fJ. A complete cycle gives 3.033 versus 3.068 fJ. The agreement of the cycle total does not extend to the assignment of energy to each edge. The supplied SPICE view identifies itself as schematic. The snapshot supplies the typical Liberty file and process specification, but does not identify the reference characterisation simulator, extraction deck, per-pin charge window or energy allocation. The calculations here include the devices' declared junction geometry and omit extracted interconnect. Those differences can affect the comparison, and their individual contributions are unknown.

The two integrated clock gates use the transparent and held phases of the Liberty state table. Setup and hold challenge the enable at the closing clock edge. A short clock pulse must propagate when the gate is enabled, and a short transparent phase must capture a changed enable. On the dual-control scan flip-flop the conditioning waveform uses the specified priority for simultaneous set/reset. Non-sequential constraints sweep their release order with the clock held inactive. Its clock-to-output delays agree with the kit at 3.68% median / 7.08% P95. Its set/reset release-to-release hold and setup constraints have P95 errors of 104.89% and 48.80%. Clock-gate delays have P95 errors below 4.5%, while enable-hold P95 errors are 455% and 225%. Relative errors in short constraints are particularly sensitive to the pass criterion.

For a three-state enable, a 1 MΩ pull precharges the output to the opposite rail. The external capacitance is the tabulated load less the declared output pin capacitance. For disable, a midpoint voltage clamp measures the loss of drive current between the conducting and high-impedance states. Delay and slew use the library threshold fractions of that current swing. The kit gives no clamp or turn-off current criterion. For the three buffer drives, enable delay differs by 21.42% median / 41.04% P95 and disable delay by 67.58% / 800.51%. The three inverter drives have rise-only enable and disable tables, with delay errors of 4.18% / 32.69% and 38.55% / 49.70% respectively. The kit's disable slew and delay tables are identical and almost independent of load. The measured discharge-current slew is a separate quantity.

The typical PSP file retains every cell and timing arc. Eleven leakage conditions contradict the reachable outputs of the reset latch or scan flip-flops. They are listed in the report. Both antenna power edges now converge after enforcing current and stored-charge continuity at the diode breakdown crossover. Their seven slew points differ from the reference by roughly 482% in the median. The 77 and 4.2 K predictions rely on the extrapolated cards and room-temperature parasitic assumptions. The lowest supplied SG13G2 device measurement is 233 K.

### Pin charge, feedback and cell wiring

Across the 199 **input** pins of the typical PSP library, 95.0% of ramp-integrated capacitances are below the kit. The signal keeper’s bidirectional terminal is excluded here. The table compares the mean of rise and fall with the kit’s pin capacitance, giving equal weight to every pin. For the switching-only control, an edge with no output-switching state uses all reachable states.

| States included | Integration interval | Median signed error | Median absolute error | P95 absolute error |
|---|---|---:|---:|---:|
| All | Input ramp | −13.41% | 13.41% | 26.71% |
| Switching | Input ramp | −10.61% | 10.83% | 26.45% |
| All | Through settling | −1.30% | 10.04% | 33.65% |
| Switching | Through settling | +17.27% | 18.03% | 34.95% |

Delayed feedback charge accounts for much of the systematic deficit. Selecting switching states alone leaves most of it. Using the middle reference slew and load (329.4 ps, 64.8 fF) gives a 12.18% median absolute error during the ramp and 10.48% through settling. None meets the 5% median absolute target.

The kit includes schematic SPICE and CDL, LEF pin rectangles, routed GDS and layer capacitance estimates. We followed each input from its LEF port onto connected GDS metal polygons through vias and contacted gate poly. Summing merged metal area times `CPERSQDIST` and exposed perimeter times `EDGECAPACITANCE` gives a median 0.063 fF, compared with a 0.451 fF ramp deficit. The correlation between this metal estimate and the deficit is 0.38. The MUX4 select S0 deficit is 1.89 fF while its metal estimate is 0.059 fF. Adding the metal estimate to settled charge gives 9.46% median absolute error. These area and edge terms omit coupling to particular neighbouring signals. The remaining difference needs the reference measurement convention and an extracted cell netlist to apportion. [IHP GDS layer definitions](https://raw.githubusercontent.com/IHP-GmbH/IHP-Open-PDK/main/ihp-sg13g2/libs.tech/klayout/tech/sg13g2.lyp)

Repeating the correction with the input-source currents from separate DC state solutions gives median absolute errors of 13.41% over the ramp and 10.25% through settling. The default is the settled charge, for the reasons [below](#which-charge-a-receiver-presents-to-its-driver). The libraries of the tables in this guide have it. The following control substitutes the ramp charge and its rise/fall ranges in the same libraries, on the same two mapped designs. Entries are periods in ps. OpenSTA found no maximum-load or maximum-slew violations with either charge.

| Generated library | PicoRV32, settled | PicoRV32, ramp | Accumulator, settled | Accumulator, ramp |
|---|---:|---:|---:|---:|
| card_300K | 4606.36 | 4238.01 | 1539.86 | 1433.39 |
| card_4p2K | 3012.97 | 2811.61 | 960.48 | 901.67 |
| card_77K | 3526.84 | 3275.48 | 1149.67 | 1075.38 |
| card_ff_4p2K | 2020.84 | 1913.87 | 665.48 | 633.94 |
| card_ff_77K | 2345.20 | 2206.81 | 786.98 | 745.47 |
| card_ss_4p2K | 5603.73 | 5180.63 | 1733.41 | 1606.69 |
| card_ss_77K | 5875.97 | 5430.29 | 1865.75 | 1727.61 |
| psp_298p15K | 5733.44 | 5251.82 | 1868.46 | 1718.56 |
| psp_ff_233p15K | 3808.42 | 3543.13 | 1233.77 | 1148.29 |
| psp_ss_398p15K | 9188.48 | 8348.94 | 2960.66 | 2699.67 |

The typical PSP PicoRV32 period moves from 5,251.82 ps with the ramp charge to 5,733.44 ps with the settled one, against the kit’s 5,480.45 ps. The sign of its error changes with the integration window. Mapping the processor against the ramp-charge libraries gives 8,353 cells, also without load and slew violations. In that netlist STA gives the five transistor paths at 4.2 K too short, by 1.66–1.95% at typical, 2.19–2.37% at slow and 1.46–1.78% at fast. In the regression fixture a 2 fF input to ground plus 1 fF of feedback on an inverting output gives 4 fF of settled input charge per volt. The input charge does not enter the measured delays and slews. Against the kit, the median rising / falling delay errors of the typical PSP library are 2.33% / 2.90% and its median rising / falling slew errors are 1.21% / 1.94%. [Buffered design and transistor checks](#a-design-through-synthesis-and-timing)

### Which charge a receiver presents to its driver

A timing table takes one capacitance per input. The library states the charge that enters the pin until the output has settled, over the voltage swing. `--pin-charge-window ramp` stops at the end of the input ramp, before most of the charge that a switching output sends back. The numbers below come from `cryo_pin_charge.py`. [Comparison](../../examples/cryo_pin_charge.py)

The settled charge is the default for these reasons:

- It is the energy that the input costs its driver. A capacitor of the settled value in place of the cell takes 2.6% more energy per cycle in the median, at 300 K and at 4.2 K. One of the ramp value takes 10.7% and 8.5% less.
- It belongs to the cell. Measured at the middle slew and load of the tables instead of the first, it changes by −0.4 to +1.2% (5th to 95th percentile of the pins at 300 K). The ramp charge changes by −0.3 to +32.7%, and is 2.1% larger on the rising than on the falling edge in the median.
- The kit's typical library is on that level. The settled PSP values of its 199 inputs are 1.3% below the kit's in the median, the ramp values 13.4%.
- The delay of a short path comes out closer to that of its transistors, as the table shows. On long paths in the cold it does not.

It is not the better load for the delay of the driver itself. Much of the returned charge arrives after the driver has crossed half the supply. The ramp value gives that delay within 1% in the median and the settled one 3 to 5% too long. On a path this makes up for part of another error: the tables are measured with straight input ramps and are too fast for the curved edges of a real net. The smaller path error of the settled charge is in part this compensation.

The table gives the library's delay against a transient of the same transistors, in percent. The driver column is the median over 420 loads of an inverter. The short paths have 5 to 12 cells drawn at random, with 0.5 to 30 fF of wire and up to four further gate inputs on each net, 640 edges per row (median, 5th to 95th percentile in brackets). The long ones are the five slowest register paths of PicoRV32, of 32 to 34 cells, with transistor cells on every net.

| Model | Driver, settled / ramp | Short paths, settled | Short paths, ramp | PicoRV32, settled | PicoRV32, ramp |
|---|---:|---:|---:|---:|---:|
| PSP, 25 °C | +4.5 / +0.9 | −5.1 (−7.7 to −2.3) | −10.3 (−13.1 to −7.0) | not run | not run |
| Card, 300 K | +3.8 / +0.7 | −4.6 (−7.4 to −1.6) | −8.7 (−11.7 to −5.6) | +4.6 to +5.0 | −4.1 to −3.7 |
| Card, 77 K | +3.0 / +0.6 | −3.0 (−5.7 to +0.5) | −6.5 (−9.5 to −2.8) | +4.9 to +5.3 | −2.7 to −2.4 |
| Card, 4.2 K | +2.7 / +0.6 | −1.6 (−4.5 to +3.0) | −4.4 (−7.8 to +0.4) | +5.5 to +5.8 | −1.8 to −1.4 |

With the settled charge no short path is off by more than 9.4%. With the ramp charge 55% of them are more than 10% fast with PSP, 24% with the card at 300 K, 3% at 77 K and none at 4.2 K. On the long paths the settled charge is on the slow side and the ramp charge on the fast side. The two errors are of similar size at 300 K, and at 4.2 K the ramp charge is closer by a factor of more than three. The tables take the slowest state of the other inputs of each cell, which adds delay to a path that does not meet it.

Keep the default for setup checks, for power and for comparisons with a kit's library. Choose `ramp` for the delay of a driver by itself, or for the best estimate of long paths in the cold, and leave a margin, since its error is on the fast side. In a hold check the longer delays of the settled charge are the optimistic side: check hold with the `ramp` libraries as well. Neither charge was compared with transistors for hold.

### Timing with the cold cards

The typical card libraries now contain all 84 cells at 300, 77 and 4.2 K. The 300 K library took 125,754 solves. Those at 77 and 4.2 K took 165,243 and 165,081 with the added slew points. All omit the same 11 unreachable leakage states as PSP. The original 130 nm-only card libraries included 75 cells. Six additional kit cells contain a transistor drawn at a length outside the 130 nm extraction. They are `decap_4`, `decap_8`, `dlygate4sd2_1`, `dlygate4sd3_1`, `o21ai_1` and `sighold`. The length-specific wrapper now selects a separate extracted card for each of these geometries. For the matched delay points, changing from 25 °C PSP to the 300 K cards costs 7.14% median / 19.93% P95 on rising delays and 7.80% / 21.02% on falling delays. Rising-slew differences are 12.88% / 21.75% and falling-slew differences 2.10% / 19.15%.

With the length-specific cards, all six additional cells run at 300, 77 and 4.2 K. The 300 K delay comparison below uses PSP at exactly 300 K, identical schematics, input slews and loads. The two decaps and the signal keeper have no propagation arcs. The longer delay gate exceeds the typical-cell delay differences on both edges. So does the rising-delay tail of the O21AI.

| Cell | Points per edge | Rising delay median / P95 error | Falling delay median / P95 error |
|---|---:|---:|---:|
| dlygate4sd2_1 | 49 | 8.03% / 17.31% | 2.76% / 10.85% |
| dlygate4sd3_1 | 49 | 23.69% / 35.89% | 12.30% / 26.97% |
| o21ai_1 | 196 | 10.97% / 24.17% | 7.21% / 10.12% |

Each entry below gives **rising delay (ps) / output slew (ps) / mean state leakage (pW)**. All five drive 1 fF at 1.2 V with 18.6 ps input slew. The XOR uses A with B low. The flip-flop uses CLK to Q. Leakage averages the published state-group values. The PSP column uses exactly 300 K.

| Cell and arc | PSP 300 K | Card 300 K | Card 77 K | Card 4.2 K |
|---|---:|---:|---:|---:|
| `inv_1` A→Y | 19.41 / 10.99 / 63.87 | 19.07 / 11.43 / 42.77 | 16.61 / 8.64 / 37.54 | 15.15 / 7.69 / 37.54 |
| `nand2_1` A→Y | 22.15 / 14.10 / 81.37 | 22.41 / 14.56 / 65.53 | 18.99 / 10.56 / 60.00 | 17.17 / 9.21 / 59.99 |
| `nor2_1` A→Y | 43.87 / 28.94 / 83.14 | 40.68 / 27.30 / 73.34 | 30.02 / 18.34 / 67.97 | 25.40 / 14.74 / 67.94 |
| `xor2_1` A→X | 69.51 / 31.47 / 184.31 | 59.08 / 28.90 / 148.01 | 48.55 / 19.39 / 135.57 | 42.95 / 15.57 / 135.47 |
| `dfrbp_1` CLK→Q | 181.13 / 18.60 / 558.70 | 147.60 / 15.14 / 449.47 | 116.35 / 9.97 / 406.51 | 99.07 / 8.15 / 406.48 |

| `dfrbp_1`, rising D and CLK, 18.6 ps slew on each | PSP 300 K | Card 300 K | Card 77 K | Card 4.2 K |
|---|---:|---:|---:|---:|
| Setup (ps) | 120.75 | 86.18 | 66.76 | 56.12 |
| Hold (ps) | −42.69 | −41.09 | −35.77 | −32.85 |

### Four-bit counter in OpenSTA

Add `--counter` to run OpenSTA and the matching transistor netlist. The example accepts `--sta PATH`, otherwise searches for `sta` and skips the timing-tool comparison if unavailable. It links four resettable flip-flops, a buffer, two AND gates and three XOR gates. Both descriptions use a 50 ps rail-to-rail clock ramp (30 ps from 20% to 80%), 2 fF on every output bit and an ideal clock net. STA measures the maximum clock-to-Q3 delay and the worst setup-limited register-to-register period with reset inactive. The transient measures the slower Q3 transition at 1 GHz, then bisects the period to a bracket narrower than 1 ps. A passing period must count correctly on all 18 edges, including carry and wraparound. [Structural Verilog](../../examples/data/sg13-cryo/counter4.v) · [Timing comparison](../../examples/cryo_counter_timing.py)

| Model | Clock→Q3, STA / transient (ps) | Minimum period, STA (ps) | Transient failing / passing period (ps) | Absolute error, delay / period |
|---|---:|---:|---:|---:|
| PSP 300 K | 205.96 / 205.50 | 618.75 | 591.54 / 592.41 | 0.22% / 4.45% |
| Card 300 K | 171.33 / 170.80 | 507.44 | 481.73 / 482.61 | 0.31% / 5.15% |
| Card 77 K | 134.85 / 134.54 | 387.59 | 371.93 / 372.81 | 0.23% / 3.97% |
| Card 4.2 K | 115.25 / 115.25 | 325.80 | 313.96 / 314.83 | 0.01% / 3.48% |

OpenSTA read all generated corners without library warnings. All eight comparisons meet the 10% target against the corresponding transistor model. Period errors use the passing edge of the transient bracket. Agreement here tests the Liberty representation of each circuit model; cold silicon timing remains unmeasured.

### Counter power from measured switching activity

A sequential cell's characterisation report lists each reachable input edge, its initial pin and stored state, the outputs that switch, and the unloaded supply energy at the first slew. The supply integral removes leakage using DC solutions conditioned into the states on either side of the edge. In the opaque slow 4.2 K latch a rising data edge draws 0.915 fJ. Taking the mean current at the end of the transient as leakage gives 0.913 fJ for the same edge. A hidden edge has its own input-pin energy. A visible edge has zero input-pin energy. Each switching output carries its share of the unloaded event plus the change in internal energy when its load is attached. Charging the external load is accounted for in switching power. The generated conditional groups cover clock, data, scan and asynchronous controls on both clock phases.

OpenSTA reads measured pin activity over 16 counter increments at 1 GHz and 12 accumulator cycles at 125 MHz. Both fixtures drive 2 fF on each output. A seeded input sequence exercises the mapped 12-bit accumulator and its word is checked each cycle. Supply integration and VCD annotation use the same interval. Entries are OpenSTA / transistor energy in fJ per cycle.

| Library | Counter | Difference | Accumulator | Difference |
|---|---:|---:|---:|---:|
| card_300K | 151.83 / 139.82 | +8.59% | 678.87 / 668.97 | +1.48% |
| card_4p2K | 142.52 / 131.66 | +8.24% | 629.83 / 620.05 | +1.58% |
| card_77K | 144.58 / 133.45 | +8.34% | 642.78 / 631.25 | +1.83% |
| card_ff_4p2K | 181.31 / 168.42 | +7.66% | 806.94 / 800.24 | +0.84% |
| card_ff_77K | 185.19 / 171.63 | +7.90% | 827.39 / 815.55 | +1.45% |
| card_ss_4p2K | 111.20 / 102.54 | +8.44% | 485.84 / 475.69 | +2.13% |
| card_ss_77K | 112.45 / 103.69 | +8.44% | 491.46 / 482.22 | +1.92% |
| psp_298p15K | 189.33 / 174.71 | +8.37% | 843.26 / 830.10 | +1.59% |
| psp_ff_233p15K | 236.35 / 218.34 | +8.25% | 1047.20 / 1034.87 | +1.19% |
| psp_ss_398p15K | 149.27 / 138.85 | +7.50% | 668.55 / 661.66 | +1.04% |

All ten counters and all ten accumulators meet the 15% target. The largest differences are 8.59% on the typical 300 K counter and 2.13% on the slow 4.2 K accumulator. The kit typical tables give 375.15 fJ when driven by the typical PSP counter trace, against 174.71 fJ from its transistor transient.

The individual-cell test uses 32 clock cycles at 125 MHz, seed 17, a 50 ps full input ramp and a 2 fF load on each output. A single randomly selected input can change in either clock phase. The expected stored and output states are checked against the transient. The event sum evaluates the groups for the actual sequence and adds external charging energy. OpenSTA uses the VCD-derived activity and duty at each pin. These marginal activities lose the correlation between a particular input edge and the stored bit.

| 300 K card cell | OpenSTA (fJ) | Event sum (fJ) | Transistor (fJ) | OpenSTA difference |
|---|---:|---:|---:|---:|
| dfrbp_1 | 28.06 | 29.59 | 29.37 | -4.47% |
| dfrbp_2 | 30.28 | 31.80 | 31.54 | -4.00% |
| dfrbpq_1 | 26.22 | 27.74 | 27.56 | -4.87% |
| dfrbpq_2 | 27.17 | 28.68 | 28.49 | -4.64% |
| dlhq_1 | 33.29 | 32.48 | 32.50 | +2.45% |
| dlhr_1 | 32.36 | 31.63 | 31.47 | +2.83% |
| dlhrq_1 | 25.71 | 24.97 | 24.77 | +3.80% |
| dllr_1 | 33.42 | 32.58 | 32.19 | +3.82% |
| dllrq_1 | 27.29 | 25.73 | 25.51 | +6.98% |
| lgcp_1 | 32.19 | 30.68 | 30.81 | +4.46% |
| sdfbbp_1 | 29.36 | 28.56 | 27.65 | +6.19% |
| sdfrbp_1 | 32.20 | 33.43 | 32.89 | -2.08% |
| sdfrbp_2 | 34.76 | 35.97 | 35.35 | -1.68% |
| sdfrbpq_1 | 29.02 | 30.28 | 29.74 | -2.41% |
| sdfrbpq_2 | 30.34 | 31.60 | 30.99 | -2.13% |
| slgcp_1 | 33.31 | 29.95 | 30.30 | +9.92% |

All 16 typical 300 K cells pass the 10% OpenSTA target. The largest difference is 9.92% on the scan clock gate. Evaluating the groups on each known event agrees with integrated supply energy within 3.30% on every cell. OpenSTA averages rise and fall energy against the pin’s transition density. Conditioning an output group on its previous logic level leaves just one physical direction. Both directional tables therefore contain the same measured conditional energy. In an integrated clock gate the external gated-clock pin exposes the stored enable during the opaque phase. These conditions use activity on observable nets. [Sequential power example](../../examples/cryo_design_power.py)

Across all ten libraries, 151 of the 160 individual-cell OpenSTA comparisons meet the 10% target. The nine misses all occur on the scan clock gate, `slgcp_1`. Its largest error is +11.32% at fast 77 K. The direct event sum follows every cell transient within 3.97%. Each library contains the full 1,764 reachable event records across its sequential cells.

| Library | Cells within 10% | Largest OpenSTA error | Largest absolute event-sum error |
|---|---:|---:|---:|
| card_300K | 16/16 | +9.92% | 3.30% |
| card_4p2K | 15/16 | +10.60% | 2.70% |
| card_77K | 15/16 | +10.53% | 2.97% |
| card_ff_4p2K | 15/16 | +10.92% | 1.79% |
| card_ff_77K | 15/16 | +11.32% | 2.18% |
| card_ss_4p2K | 15/16 | +10.47% | 2.70% |
| card_ss_77K | 15/16 | +10.33% | 2.83% |
| psp_298p15K | 15/16 | +10.80% | 3.21% |
| psp_ff_233p15K | 15/16 | +11.26% | 2.65% |
| psp_ss_398p15K | 15/16 | +10.49% | 3.97% |

### Process corners

The kit names its timing files slow (1.08 V, 125 °C) and fast (1.32 V, −40 °C). The Liberty headers give the operating conditions. The local kit supplies no characterisation deck identifying the exact model include. An inverter sweep tested TT, SS, FF, SF and FS at each reference voltage and temperature. At the slow point, SS gave the lowest median errors on both edges (3.05% rise, 4.81% fall, versus 22.77% and 22.65% for TT). At the fast point, FF also gave the lowest values (3.04% and 4.00%, versus 17.58% and 12.40% for TT). The full-library comparisons use these matching sections. Select them with `cryo_liberty.py --process ss` or `--process ff`. The mixed SF and FS processes use the nominal 1.20 V supply and the typical file's axes because the kit supplies no mixed Liberty reference.

All three full PSP libraries contain 84 cells. Each has 25,039 matched delay values, 25,039 slews, 400 pin capacitances, 2,364 constraints and 626 static-power values. The entries below are the median / 95th percentile absolute percentage differences from the matching kit Liberty. The energy comparison has 20,069 matched points at each corner, all in cells without storage. The state-resolved groups of the sequential cells have no counterpart in the kit. The slow and fast files omit the same 11 unreachable leakage states as typical.

| Quantity | SS, 1.08 V / 125 °C | TT, 1.20 V / 25 °C | FF, 1.32 V / −40 °C |
|---|---:|---:|---:|
| Delay | 2.52 / 11.45 | 2.60 / 11.36 | 2.63 / 11.00 |
| Slew | 1.07 / 14.88 | 1.60 / 14.45 | 2.01 / 13.53 |
| Pin capacitance | 9.61 / 32.20 | 10.10 / 29.89 | 10.23 / 26.61 |
| Constraints | 5.92 / 68.04 | 5.43 / 62.14 | 6.35 / 82.62 |
| Internal energy | 59.97 / 191.85 | 58.63 / 217.70 | 49.26 / 197.08 |
| Static power | 1.04 / 3.62 | 5.81 / 8.95 | 3.31 / 6.39 |

The delay and slew distributions meet the 5% median and 15% P95 targets at all three operating points. Capacitance misses the 5% target at all three.

`cryo_process.py --pdk DIR --sections TYPICAL --out OUTPUT` transfers the four PSP process shifts to the calibrated nMOS and pMOS sections. At 300 K, the 130 nm × 10 µm devices use |VDS| = 1.20 V. Threshold is measured at 100 nA/µm and on-current at |VGS| = 1.20 V. The calibration matches the **absolute corner-minus-typical** shift of each quantity, retaining the measured typical-process calibration and its residual errors.

The oxide thickness and external access resistance follow the corner-to-typical ratios of `toxo` and `rsw1`. An effective surface-implant density represents changes to PSP's surface-potential and electrostatic terms (`dphib*` and `ctl`). A multiplier of the silicon saturation velocity represents the residual change in high-field drive, including mobility and velocity terms (`themuo`, `thesat*` and width dependence). These two fitted quantities describe the 130 nm DUT and cannot uniquely identify changes to a fabricated implant or transport coefficient. The external junction area and perimeter capacitances follow `cjorbot`, `cjorsti` and `cjorgat`. The per-side Miller estimate scales inversely with `toxovo`. The gate leakage and the empirical narrow-width threshold correction retain their typical calibrations.

The 300 K comparisons below list PSP / physical grid at the same biases. The largest threshold-shift discrepancy is 0.66 mV. The largest on-current-shift discrepancy is 0.10 µA/µm, or 0.21% of that PSP shift.

| Process | MOS | Δ threshold magnitude (mV) | Δ on-current magnitude (µA/µm) | Grid current error vs target | Effective implant (cm⁻³) | Velocity factor |
|---|---|---:|---:|---:|---:|---:|
| ff | n | -57.71 / -57.43 | +101.47 / +101.47 | -0.000% | 1.23e+18 | 1.167 |
| ff | p | -71.35 / -70.89 | +58.16 / +58.16 | -0.000% | 1.25e+18 | 1.398 |
| fs | n | -28.81 / -28.67 | +49.03 / +49.13 | +0.022% | 1.32e+18 | 1.083 |
| fs | p | +39.54 / +39.30 | -21.78 / -21.78 | -0.000% | 1.7e+18 | 0.907 |
| sf | n | +34.53 / +34.21 | -51.65 / -51.65 | +0.000% | 1.51e+18 | 0.912 |
| sf | p | -35.52 / -35.28 | +26.97 / +26.97 | -0.000% | 1.4e+18 | 1.171 |
| ss | n | +68.64 / +67.98 | -96.89 / -96.83 | +0.020% | 1.61e+18 | 0.836 |
| ss | p | +78.69 / +78.18 | -41.69 / -41.68 | +0.001% | 1.86e+18 | 0.813 |

All lengths and temperatures use the same physical changes. No cold SG13G2 process-corner device or timing measurements are available. The cold distributions are extrapolations. [Extraction example](../../examples/cryo_process.py)

A compact extraction can stop in a local minimum that loses most of the drive on cooling. The extractor therefore retries a corner fit from the nominal card of the same length when a supply endpoint misses by more than 10%, and keeps the lower weighted residual across the original observations. One of the 48 corner fits used the second start. Across the six cold libraries, all 84 cells have the same 1,199 propagation, transition and constraint tables as their kit references. Each library omits only the same 11 unreachable leakage states.

Across the eight 130 nm corner devices, the largest compact-card error relative to its own grid is 5.41 mV in threshold and 3.64% in on-current at 300 K. At 77 K the corresponding maxima are 2.15 mV and 5.25%, and at 4.2 K they are 6.50 mV and 7.78%. Comparing the cells at exactly 300 K gives the following median / P95 absolute delay differences (%) between card and PSP at the same process and voltage. Each edge uses all reference slews and loads. The largest P95 is 38.51%, for the falling delay of the FS inverter.

| Process | Cell | Points per edge | Rise median / P95 | Fall median / P95 |
|---|---|---:|---:|---:|
| FF | inv_1 | 49 | 6.87 / 22.21 | 6.39 / 30.73 |
| FF | nand2_1 | 98 | 6.64 / 21.84 | 8.22 / 25.97 |
| FF | dfrbp_1 | 147 | 8.50 / 22.20 | 10.23 / 24.10 |
| FS | inv_1 | 49 | 11.81 / 26.01 | 6.13 / 38.51 |
| FS | nand2_1 | 98 | 10.66 / 25.94 | 9.20 / 32.49 |
| FS | dfrbp_1 | 147 | 9.71 / 24.38 | 12.44 / 28.76 |
| SF | inv_1 | 49 | 8.85 / 22.00 | 2.38 / 11.36 |
| SF | nand2_1 | 98 | 8.84 / 19.11 | 2.05 / 13.67 |
| SF | dfrbp_1 | 147 | 7.88 / 17.07 | 10.64 / 19.23 |
| SS | inv_1 | 49 | 11.63 / 22.76 | 2.97 / 11.57 |
| SS | nand2_1 | 98 | 11.59 / 22.70 | 4.08 / 15.83 |
| SS | dfrbp_1 | 147 | 8.72 / 17.18 | 12.54 / 17.91 |

### Threshold and current-factor mismatch

The kit supplies one-sigma coefficients of 3.9 and 2.2 mV·µm for the nMOS and pMOS threshold offsets, and 0.005 and 0.0033 µm for their relative current-factor variations. Each standard deviation scales with the inverse square root of the total device area, including parallel multiplicity. On a `CRYOEKV` instance, `delvto` shifts the threshold magnitude in volts and positive `factuo` multiplies the current factor. The Monte Carlo substitution draws both independently for every transistor. The kit PSP mismatch section also varies width and length by 4 and 2 nm RMS, respectively. Fixed-length cold cards retain their extracted geometry.

The table gives the sample standard deviation of rising / falling propagation delay, in ps, over 128 draws (seed 17). Each cell uses the first unconditional combinational timing arc, the middle tabulated input slew of 329.4 ps and output load of 64.8 fF. At 300 K, rising-edge spread is smaller for all three card cells than for PSP. The two cold card cases share the same random draws. The first holds the room-temperature coefficients fixed. The second multiplies the threshold coefficient by 1.22 and the current-factor coefficient by 1.75 for both polarities.

| Cell | PSP 300 K (ps) | Card 300 K (ps) | Card 4.2 K, kit coefficients (ps) | Card 4.2 K, scaled coefficients (ps) |
|---|---:|---:|---:|---:|
| Inverter | 5.94 / 6.69 | 3.95 / 6.25 | 2.93 / 5.95 | 4.02 / 7.60 |
| NAND2 | 6.02 / 9.01 | 3.98 / 8.96 | 2.96 / 8.02 | 4.06 / 10.20 |
| NOR2 | 8.51 / 6.92 | 5.28 / 6.42 | 3.74 / 5.99 | 4.97 / 7.68 |

In 40 nm bulk CMOS, ’t Hart et al. found that Pelgrom area scaling persists at 4.2 K. Section IV-B reports average increases of 22% in the threshold coefficient and 75% in the current-factor coefficient over three geometries and both polarities. Applying those ratios to the 130 nm SG13G2 coefficients is a cross-process extrapolation. The example applies the chosen multipliers only at the specified temperature. [’t Hart et al., Section IV-B](https://pure.tudelft.nl/ws/portalfiles/portal/71537207/09015956.pdf#page=5) · [Monte Carlo example](../../examples/cryo_mismatch.py)

### A design through synthesis and timing

The offline example is a 12-bit enabled sample accumulator with asynchronous reset. Yosys maps against the typical kit library restricted to cells usable in every selected library, including every reference propagation and constraint table. The resulting 87 cells occupy 1,339.03 µm² by their Liberty areas, including 12 flip-flops and eight O21AI gates. OpenSTA reads the same structural netlist at every operating point. The table uses a 50 ps full clock ramp, ideal clocks, no external output loads and no wire parasitics. Each row reports hold and power at its own minimum register-to-register setup period. Non-clock primary inputs have 0.10 transitions per cycle and 50% duty. OpenSTA propagates this activity, so these are workload assumptions.

| Library | VDD (V) | T (K) | Minimum period (ps) | Hold slack (ps) | Switching (µW) | Leakage (nW) |
|---|---:|---:|---:|---:|---:|---:|
| Kit TT | 1.20 | 298.15 | 1787.44 | 258.57 | 180.24 | 15.854 |
| PSP TT | 1.20 | 298.15 | 1868.46 | 237.60 | 198.97 | 14.949 |
| Card TT | 1.20 | 300.00 | 1539.86 | 209.40 | 189.91 | 13.030 |
| Card TT | 1.20 | 77.00 | 1149.67 | 158.06 | 239.68 | 11.919 |
| Card TT | 1.20 | 4.20 | 960.48 | 133.59 | 281.66 | 11.916 |
| Kit SS | 1.08 | 398.15 | 2811.48 | 405.19 | 86.89 | 70.895 |
| Card SS | 1.08 | 4.20 | 1733.41 | 228.56 | 112.85 | 6.880 |
| Card SS | 1.08 | 77.00 | 1865.75 | 241.23 | 107.07 | 6.880 |
| PSP SS | 1.08 | 398.15 | 2960.66 | 372.13 | 96.15 | 70.158 |
| Kit FF | 1.32 | 233.15 | 1183.04 | 175.92 | 354.35 | 35.374 |
| Card FF | 1.32 | 4.20 | 665.48 | 95.33 | 543.55 | 19.616 |
| Card FF | 1.32 | 77.00 | 786.98 | 111.09 | 466.90 | 19.626 |
| PSP FF | 1.32 | 233.15 | 1233.77 | 158.93 | 386.05 | 34.275 |

At each 4.2 K corner the critical path runs from the launch register through 13 combinational cells to the capture D pin. The transient drives the launch register with two clock pulses, holds each shared side net at a consistent sensitising value, and adds the capacitance of every off-path and capture input. The next on-path transistor input supplies its own load. The measured interval includes clock-to-Q. The setup period above also includes the capture setup constraint.

| 4.2 K process | OpenSTA clock-to-D (ps) | Transistor clock-to-D (ps) | Transistor vs OpenSTA |
|---|---:|---:|---:|
| TT | 904.40 | 861.17 | -4.78% |
| SS | 1613.00 | 1543.33 | -4.32% |
| FF | 628.30 | 584.45 | -6.98% |

All three paths meet the 10% cross-check against their transistor models. These results assume the room-temperature physical process shifts persist on cooling. SG13G2 has no cold silicon timing data for this comparison. [Synthesis and timing example](../../examples/cryo_design_timing.py)

PicoRV32 maps to 8,398 cells on 155,995.27 µm², including 1,597 flip-flops and 241 added buffers. Pass a local copy of the ISC-licensed RTL with `--design picorv32.v --top picorv32`. After technology mapping, synthesis sizes overloaded drivers and divides larger loads among buffers using sink capacitance and driver slew tables from every selected library. A common netlist allows a direct comparison across supply and temperature. The accumulator requires no repairs.

OpenSTA reports **zero maximum capacitance and maximum slew violations in all thirteen libraries**. With the cold timing tables extended, every propagation and capture-setup lookup on the period-setting path is inside its measured axes in both designs.

| Library | Minimum period (ps) | Out-of-range lookups |
|---|---:|---|
| typ_1p20V_25C | 5480.45 | 0 |
| psp_298p15K | 5733.44 | 0 |
| card_300K | 4606.36 | 0 |
| card_77K | 3526.84 | 0 |
| card_4p2K | 3012.97 | 0 |
| slow_1p08V_125C | 8754.29 | 0 |
| card_ss_4p2K | 5603.73 | 0 |
| card_ss_77K | 5875.97 | 0 |
| psp_ss_398p15K | 9188.48 | 0 |
| fast_1p32V_m40C | 3649.79 | 0 |
| card_ff_4p2K | 2020.84 | 0 |
| card_ff_77K | 2345.20 | 0 |
| psp_ff_233p15K | 3808.42 | 0 |

At typical supply the PSP period is 4.62% longer than the kit period. Substituting the kit’s input capacitances and their rise/fall ranges into the PSP library shortens its period from 5,733.44 to 5,416.61 ps on the same netlist, 1.16% below the kit’s. The input charge accounts for 316.83 ps, and the timing tables at matched loads for −63.84 ps.

The five worst register paths end at the same five distinct pins in each 4.2 K process corner. Entries give OpenSTA and transistor clock-to-D in ps. The largest difference is 3.42% at slow process. Reconvergent side inputs connect to their upstream transistor net when the other side inputs keep the arc sensitised for either logic value.

| Endpoint | Typical | Slow | Fast |
|---|---:|---:|---:|
| `_14244_/D` | 2950 / 2861.39 | 5472 / 5299.68 | 1985 / 1940.97 |
| `_14243_/D` | 2931 / 2833.92 | 5431 / 5245.47 | 1973 / 1922.37 |
| `_14242_/D` | 2888 / 2801.79 | 5354 / 5184.76 | 1944 / 1901.54 |
| `_14241_/D` | 2835 / 2741.37 | 5254 / 5075.66 | 1909 / 1860.46 |
| `_14240_/D` | 2791 / 2707.34 | 5176 / 5010.94 | 1879 / 1837.52 |

## Circuits with an extracted card

Place the two bulk JSON cards beside this netlist and run a DC sweep. Circuit temperatures use degrees Celsius, so this example uses a 4.2 K bath.

```spice
Cold inverter
.temp -268.95
.model nch CRYOEKV file="bulk-n.json"
.model pch CRYOEKV file="bulk-p.json"
Vdd vdd 0 0.8
Vin in 0 0
Mn out in 0 0 nch w=1u l=250n
Mp out in vdd vdd pch w=1u l=250n
.dc Vin 0 0.8 0.001
.end
```

From Python, append `device.ekv_model("nch", fit["card"])` to a circuit's netlist on its own line. Operating-point metadata includes `id`, its terminal derivatives `gm`, `gds` and `gmbs`, and `qd`, `qg`, `qs` and `qb`. At nonzero drain bias, `ln_abs_id` resolves off currents below the linear floating-point range. A wider instance scales current and all four charges. An explicit instance length must match the card. [Parameter reference](../reference/models.md#cryogenic-charge-based-mosfet)

The example uses a 0.8 V supply, 1 µm-wide devices and 5 fF of external load on each of five ring stages. Gain is the inverter’s small-signal gain at the unity crossing. Ring energy integrates supply power over three settled periods and divides by the 30 stage transitions. The 1 K row extrapolates the cards below their lowest extraction temperature. [Runnable circuits](../../examples/cryo_inverter.py)

| T (K) | Circuit switching point (V) | Device-grid switching point (V) | Gain (V/V) | Static current at switch (µA) | Ring (GHz) | Energy per stage transition (fJ) |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 0.32745 | 0.32866 | −74.6 | 11.60 | 1.121 | 3.76 |
| 77 | 0.36510 | 0.36300 | −187.0 | 9.27 | 2.121 | 3.60 |
| 4.2 | 0.37297 | 0.37150 | −181.2 | 14.95 | 2.864 | 3.64 |
| 1 | 0.37274 | — | −179.1 | 15.54 | 2.899 | 3.64 |

The 10 µA current mirror at 4.2 K gives 10.269 µA, incremental current gain 0.998 and input noise 1.64e−25 A²/Hz. A 20 µA differential pair with two 20 kΩ loads gives 0.600 V at both drains, differential gain 7.46 and input noise 1.22e−18 V²/Hz. Both spectra are at 1 kHz with the 250 nm cards’ default thermal noise. Circuit gain, delay and noise are predictions of the fitted cards. The two grids give inverter gains of −83.1, −188.0 and −223.6 at their unity crossings.

### Three-dimensional devices

| Entry point | Geometry and units |
|---|---|
| `device.extruded_mosfet(T, bias, planes=N, **structure)` | Planar MOSFET with N active-width planes, optional oxide on both sides using `trench_width` and `trench_depth` in cm. The default trench depth is the junction depth. |
| `device.wire(T, bias, **structure)` | Rectangular silicon nMOS wire with an outer oxide and gate on four faces. Set `width`, `height`, `gate_length`, `extension`, `spacing` and `oxide_thickness` in cm. |
| `controls.linear_solver` | `auto` uses sparse LU below 20,000 volume grid points and on planar sections. Volumes at or above that threshold use restarted GMRES. Where GMRES stalls (768 iterations without reaching the tolerance), sparse LU takes over for the rest of the run on the CPU, provided its factors are estimated below 8 GB; `Result.solver_fallback` and a `RuntimeWarning` say so. Set `lu` or `gmres` to select explicitly for the DC, quasi-static and transient Jacobians. With `gmres`, and where LU would be too large, a run stops with an error after four stalled solves. |
| `controls.patch_size` | Nodes per axis of a spatial GMRES patch (default 8). Smaller patches reduce the band-factor storage and increase the number of coarse unknowns. |
| `controls.device` | The default `auto` selects CPU for planar grids, explicit LU and volumes below 48,000 grid points. At or above that size, iterative transport tries the first eligible GPU: a CUDA device of compute capability 8.0 or later, else a discrete double-precision Vulkan adapter. A machine with no eligible GPU, including one with only integrated or software Vulkan adapters and no CUDA device, runs on the CPU. A small card falls back to the CPU when any required binding, dispatch or combined buffer allocation exceeds its limits. A large card runs the solve when its buffers fit. If opening the adapter or using it fails, the solver retries on the CPU. An explicit `cuda:N` or `vulkan:N` propagates errors, and a string that names no device of this build is refused with the string and the forms the build takes. With `profile=True`, `result.run_profile()` records the final `device` and the `device_reason` for a fallback. |
| `controls.profile`, `result.linear_profile()` | Per-bias assembly (including the first stamp pattern), symbolic analysis, numeric factorization and solve times in seconds, with Newton and Krylov counts. `stalled_solves` counts the GMRES solves that did not reach the tolerance. `device_submissions` and `device_host_waits` count actual submissions and synchronous fences, including diagnostic readbacks when enabled. `result.run_profile()` also times construction, equilibrium, each accepted or retried ramp step, observables and teardown. Step and linear times break down the enclosing stages. |
| `controls.frequencies`, `controls.noise` | The same Hz grid and noise specification as for a section. `admittance()`, `charge_response()` and `noise()` return full complex terminal matrices in S, F and A²/Hz. |
| `result.run_profile()` | `ac_seconds` includes preparation of the small-signal state, branch stamps, forward solves and terminal responses. `noise_seconds` measures the adjoint and source projections. Both are subdivisions of `observables_seconds`. |
| `controls.transient`, `result.transient()` | The same pulse train and contact-ordered arrays as for a planar section. The real transient Jacobian uses the selected backend and the live automatic device budget. |
| `result.run_profile()["transient"]` | Wall seconds within observables, final backend and fallback reason, accepted and rejected steps, and a `linear` profile including all full and half-step trials. |
| `result.grid` | Returns (nx, ny, nz) for a volume. Currents are in A and capacitances in F for the complete device. |

For automatic selection, the planner counts all live matrix buffers and the largest readback. On a Vulkan adapter it allows three quarters of the remaining device-local heap budget when reported, or one quarter of the local heap size when only capacity is available. Without heap information it allows at most one storage binding or 256 MiB, whichever is smaller. On a CUDA device it allows three quarters of the memory the driver reports free. Allocation errors can still occur when another application claims memory after the check.

The box face areas and semiconductor volumes enter the same logarithmic
transport equations as the cross-section. Interface traps use the areas of
the exposed silicon faces. Tangential transport uses the nearest interface
normal for surface mobility. At each frequency the complex operator stamps displacement
and carrier flux on edges in all three directions, carrier storage in each box,
and trap charge on silicon–oxide faces. The transpose solve projects the
independent white and flicker sources onto each terminal. At equilibrium,
a reciprocal network with a single intrinsic noise mechanism has a real
integrated thermal cross-spectrum. Local source contributions retain their phase.
Under bias the terminal admittance sums branch currents across each contact
region, where internal currents cancel by Kirchhoff’s law.

#### Cost of a volume transient

The wire gate steps from 0.40 to 0.42 V at 300 K and 10 mV drain. Each mesh evolves through the first 50 fs with a 20 µV local potential error limit. The CPU and card runs use the same 16 host CPUs and restarted GMRES. Transient time includes dynamic state preparation and all full and half steps, including rejected trials. The separate DC operating points are outside this interval. The load columns give the one-minute host load average before and after each run.

| Points | Accepted / rejected, CPU | Accepted / rejected, card | Krylov iterations, CPU / card | Transient seconds, CPU / card | CPU load | Card load |
|---:|---:|---:|---:|---:|---:|---:|
| 720 | 17 / 3 | 17 / 3 | 4,183 / 4,183 | 0.42 / 3.99 | 63 → 63 | 63 → 63 |
| 3,078 | 17 / 2 | 17 / 2 | 8,307 / 8,303 | 2.39 / 48.76 | 51 → 49 | 63 → 51 |
| 6,897 | 17 / 1 | 17 / 1 | 10,647 / 10,634 | 7.22 / 61.43 | 50 → 50 | 49 → 50 |
| 18,688 | 18 / 0 | 18 / 0 | 11,093 / 11,100 | 60.85 / 58.04 | 44 → 59 | 50 → 44 |
| 85,852 | 20 / 0 | 20 / 0 | 14,110 / 14,108 | 485.92 / 164.53 | 50 → 66 | 57 → 50 |

The 85,852-point transient was 2.95 times faster on the card. Both backends performed 290 linear solves. The solve phase took 425.76 s on the CPU and 70.45 s on the card. Building the preconditioners took 19.21 and 53.41 s, respectively.

Run `python examples/cryo_volume.py transient-cost --device cpu --solver gmres --spacing-nm 3 1.5 1 0.75 0.43` with `RAYON_NUM_THREADS=16`. For the matching Vulkan run pass the adapter instead, for example `--device vulkan:0`. `python examples/cryo_volume.py transient --device vulkan:0` checks the reference pulse and capacitance integral on an explicitly selected adapter.

#### Cost of volume AC and noise

One 300 K wire at 0.65 V gate and 10 mV drain, three terminal excitations,
and two frequencies (1 Hz and 1 MHz). The CPU run used four worker threads.
AC includes both forward factorizations, solves and charge responses. Noise
adds the transposed solves and white source projections. Whole-run time also
includes grid setup and DC. The complex solver runs on the CPU at all sizes.

| Grid | Points | AC (s) | Noise (s) | Whole run (s) | 1-minute load before → after |
|---|---:|---:|---:|---:|---:|
| 20 × 6 × 6 | 720 | 0.012 | 0.008 | 0.100 | 36.9 → 36.9 |
| 38 × 9 × 9 | 3,078 | 0.089 | 0.065 | 0.505 | 36.9 → 36.9 |
| 73 × 16 × 16 | 18,688 | 1.957 | 1.770 | 12.696 | 36.9 → 36.2 |
| 111 × 23 × 23 | 58,719 | 24.102 | 23.821 | 61.774 | 36.2 → 28.5 |

Run `python examples/cryo_volume.py spectrum-cost --device cpu --spacing-nm 3 1.5 .75 .5` with `RAYON_NUM_THREADS=4` to repeat these rows.

#### Cost of a three-dimensional bias point

The large-volume solver uses restarted GMRES with one coarse degree of freedom
per active field on each 8 × 8 × 8 patch. A coarse solve communicates between
patches. Sparse LU solves on the patches correct the remaining residual and
can run in parallel. `RAYON_NUM_THREADS` sets the available worker count.

With a GPU build, pass `--device cuda:0` or `--device vulkan:0` to any
volume example. The two run the same kernels, in Rust compiled to PTX for
CUDA and in WGSL for Vulkan, on the same plan of patches, fronts and tiles.
DC assembly uses the same logarithmic host equations on every backend. The
adapter stores the assembled operator in compressed rows. Patch and coarse
matrices use bandwidth ordering and band LU without pivoting. A zero or
nonfinite pivot terminates the solve. For small direct systems, approximate minimum degree orders the pivots.
On coupled tensor grids the solver also tries geometric nested dissection
and keeps the order with the smaller symbolic elimination cost. Independent
fronts eliminate concurrently. Large parents assemble their children's
Schur complements in tiles, factor a shared diagonal panel and distribute
the trailing update. Non-frontal direct systems use a band factor.
Each Newton correction carries its right-hand side through factorization,
then reads the solution and pivot status together. The host profile includes
that time in `solve_seconds`. Capacitance drives share factors and a batched
substitution. The capacitance solve corrects
its compensated residual. For GMRES the card applies the coarse correction
and the patch factors, using precomputed triangular diagonal blocks on
suitable bands. Two passes of classical Gram–Schmidt use workgroups across
the vector for each dot product and update. The rotated Hessenberg system,
basis and convergence decisions stay on the adapter.

Each factor or backsolve includes its readback in one submission and fence.
A backsolve estimates a restart budget from the preceding right-hand side.
On exhaustion it continues once with the remaining budget, preserving the
solution, tolerance and original ceiling of 24 restarts.

On a CUDA device the factors live in one buffer, so the limit of four
factor bindings does not apply: the factors must fit the card's memory. The
host reads the status word of the iteration after every fourth Krylov
column and after the residual column, where the Vulkan adapter decides on
the card with indirect dispatches, and it reads solutions straight from the
device vectors: the plan of a CUDA device has no readback buffer.

To record per-dispatch counters on a particular adapter, run
`python examples/cryo_volume.py cost --device vulkan:0 --solver gmres --target 100000 --kernel-timing timestamp`.
Use `isolated` to measure submit-through-fence time for each dispatch and
to cross-check the GPU timestamps. Drivers without timestamp queries use
submit-through-fence timing. The reported operand bytes count algorithmic
loads and stores, including cache hits. Ordinary runs keep profiling off.

Isolated measurements on the original 31 × 22 × 3 direct grid gave
11.054 s for band factorization, 0.392 s for substitution and 0.022 s for
scatter over equilibrium, the requested bias and capacitances. The band
updates account for 45.17 GB of modeled operands, or 4.09 GB/s across
the fenced dispatches. With tiled frontal elimination and geometric
ordering, factor work took 0.186 s for 2.69 GB of operands (14.47 GB/s).
Substitution took 0.0830 s and scatter took 0.00246 s. In ordinary mode
the three bias increments, including capacitances, used 25 submissions
and 25 host waits over 17 Newton iterations. The initial Poisson and
equilibrium solves added nine submissions and waits.

On the requested bias at 1,012,564 points, distributed Arnoldi reduced
isolated submit-to-fence time from 37.89 s to 0.308 s for 347 iterations.
Modeled operand throughput rose from 7.85 to 1,415 GB/s. Coarse
substitution took 4.67 s before the changes and 3.27 s after them, at
1.29 and 0.63 GB/s. The block triangular solves reduce the number of
operands, but dependencies across coarse bands still limit parallelism.

The cost example reports allocated buffer sizes in bytes.
`device.volume_solver_bytes(spec)` sums the resident Poisson and
coupled buffers and adds the larger of their synchronous readbacks (none on
a CUDA device). For iterative
wire grids the planner counts repeated patch shapes and sizes the coarse
graph from grid dimensions. Bounds on mandatory storage skip finer meshes
whose buffers would exceed the budget or the adapter's binding limits.
The remaining candidates are checked because bandwidth ordering can give
different widths on adjacent grids.

On the tested card, `cost --device vulkan:0 --solver gmres --largest-gib 16`
selected 3,481,740 points in 0.82 s. The previous driver took 625 s to
select the same grid. The eight-node patch plan includes 15,070,373,864
bytes of resident buffers and 44,517,548 bytes of transient readback,
14.08 GiB in total. Peak host RSS on this grid was 7.16 GiB with the card
and 27.81 GiB on the CPU. At 5,013,288 points the eight-node coupled patch
factors alone need 11,940,973,728 bytes. Including the coarse LU raises this to
12,024,346,512 bytes. The solver currently provides four factor bindings
of up to 2,147,483,632 bytes each on the tested adapter. Keeping eight-node
patches at this size would require six factor bindings and a 20.43 GiB
solver budget, calculated with the same patch and coarse ordering.
With `--target 5013288 --patch-size 6`, the card solved the 522 × 98 × 98
wire with four factor bindings. The observed 15,595,724,392 resident bytes
and 64,418,252-byte readback matched the 14.58 GiB plan. Peak host RSS was
10.40 GiB. The requested bias took 368 Krylov iterations and 114.18 s in
GMRES. The whole run took 569.60 s with one-minute host load averages of
102.83 at the start and 108.61 at the end.

Run `python examples/cryo_volume.py cost --device DEVICE --solver gmres --target N`
in a fresh process for each row. The wire geometry preserves interfaces,
so the point count can differ from the target. The run finds equilibrium
at 300 K, applies 1 mV to the drain, and reports assembly, symbolic
analysis, numeric setup and GMRES separately. `whole run` includes driver
startup and the observables. Use `/usr/bin/time -v` to measure host RSS.
For the automatic choice, the 16-thread CPU and card took 1.185 and
1.296 s at 40,000 points and 1.533 and 1.376 s at 48,069. This brackets
the 48,000-point selection threshold. The 11,368-point cost example
selects the CPU in automatic mode; explicit adapter selection is available
for both LU and GMRES.

At `cab0fd6`, the card and 16-thread CPU runs used the same reserved host
cores. Each pair used the 1 mV bias described above. The last column gives
the one-minute host load before and after the pair.

| Points | Whole card / CPU (s) | Requested GMRES card / CPU (s) | Card / CPU iterations | Relative drain-current error | One-minute load before / after |
|---:|---:|---:|---:|---:|---:|
| 11,368 | 0.96 / 0.32 | 0.28 / 0.09 | 235 / 235 | 7.11e-15 | 35.83 / 35.83 |
| 99,144 | 2.24 / 7.06 | 0.66 / 3.29 | 267 / 267 | 7.11e-15 | 35.83 / 35.14 |
| 301,158 | 5.20 / 24.41 | 1.39 / 10.03 | 310 / 310 | 7.11e-15 | 35.14 / 32.49 |
| 605,052 | 9.34 / 48.82 | 2.91 / 22.13 | 373 / 373 | 0 | 32.49 / 31.21 |
| 1,012,564 | 16.25 / 80.10 | 4.20 / 35.90 | 347 / 347 | 7.11e-15 | 31.21 / 40.28 |
| 1,910,539 | 31.60 / 122.08 | 8.74 / 60.46 | 339 / 339 | 7.11e-15 | 40.28 / 38.47 |
| 3,481,740 | 76.70 / 404.73 | 18.66 / 196.47 | 362 / 362 | 0 | 38.37 / 38.41 |

An independent repeat at `e521ca8` on the same card model, with the host's
one-minute load between 30 and 34, gave 15.64 s on the card against
57.76 s on 16 CPU threads at 1,012,564 points (requested GMRES 4.19 and
24.10 s), and 69.43 s against 229.91 s at 3,481,740 points, the card run
including the `--largest-gib 16` grid choice. Iteration counts and drain
currents were the same as in the table. The CPU rows depend on how busy
the host is; the card rows hardly do.

For the direct parity sweeps, both the CPU process and the card's host
process were pinned to the same single core. The six ordinary cases took
10.85 s on the card and 22.61 s on the CPU. The twelve saturation cases
took 95.98 s and 243.59 s, respectively. The host’s one-minute load average fell from 140.99 to 134.34 during the ordinary
pair and to 100.47 during saturation. Across the two card sweeps the
largest relative errors were 2.28e−11 in current and 2.20e−11 in capacitance.

On the software Vulkan adapter, 99,144 points took 267 bias iterations
with eight-node patches and 256 with six-node patches. The latter reduces
factor storage from 273.3 to 161.6 MB. The million-point wire exceeds
that adapter's 134,217,728-byte binding limit for the Arnoldi basis
(256,147,584 bytes).

In the earlier CPU crossover measurement on one thread, forcing LU and GMRES on the same 11,368-point grid took
0.87 and 0.98 s, respectively. At 99,144 points LU took 44.30 s and
6.07 GiB, while GMRES took 11.68 s and 0.94 GiB. Their drain currents
agreed within 7.2e−15 relative at that size. The automatic policy switches
to GMRES at 20,000 volume points, inside this measured interval. Planar
devices default to LU.

### Confined electron orbitals

| Interface | Meaning |
|---|---|
| `device.confined_states((x,y,z), band, region=None, states=4, masses=(.19,.916,.19), silicon=None, interface_valleys=False)` | Solve a conduction edge in eV on increasing grid axes in cm. Supply the band in (z,y,x) order and optional silicon flags per cell in the same axis order. Each pair of region bounds places hard walls, also between nodes. The default region spans the grid. |
| `result.levels()` | Energies in eV, indexed by bias and orbital. |
| `interface_valleys=True`, `result.valley_splittings()` | Treat the lower y wall as a flat Si/SiO₂ interface. Return the splitting in eV on (bias,orbital). The same option on a gate-defined dot requires the wall at the physical interface. `sites=True` on the result returns the localized-site splittings. |
| `result.wavefunctions()`, `result.axes` | Real envelopes on (bias,state,z,y,x), zero on and outside a wall. Their squared magnitude integrates to one with the physical box volumes. The axes are in (x,y,z) order. |

The two silicon Δ valleys along the (100) interface normal, y, have the same envelope. Each spatial orbital is returned once. The box-integrated Hamiltonian uses the square root of the node volumes to form a symmetric matrix. Shift-invert Lanczos uses sparse Cholesky below the spectrum, two passes of reorthogonalization, locking and a direct Hamiltonian residual. In a homogeneous rectangular box with an additive potential, a transverse basis rotation reduces the same sparse inverse to independent line factors. General layouts factor the lower triangle of the positive-definite shifted Hamiltonian. For closely spaced higher levels, Lanczos expands the Krylov space on restart and can rotate the locked subspace before checking the full residual of each eigenpair.

For a flat interface, the intervalley gap is Δᵥ = 2|V|R² ∫ |∂ψ/∂y|² dA at the silicon wall. The code estimates the normal derivative from the first interior silicon plane and its distance to the wall. Refine the mesh on the scale of the vertical confinement. Each orbital, or localized linear combination on a double dot, has its own boundary probability. We use |V| = 2160 meV Å, Ruskov et al.'s footnote 55 extrapolation of the Friesen tight-binding coupling to a 3 eV Si/SiO₂ band offset. We use their R ≈ 0.1 nm interface length (Appendix C3). The gap varies as R². [Ruskov et al., Eqs. 23–28](https://doi.org/10.1103/PhysRevB.98.245424) · [Friesen et al.](https://doi.org/10.1103/PhysRevB.75.115318)

#### CPU eigensolve cost

A nonseparable oscillator with xz and xy cross terms exercises sparse Cholesky. Each row uses one CPU worker and six states. Seconds measure the Rust orbital solve. Peak resident memory covers the native process, and load is the one-minute host load before and after each run. The public `cryo_dot.py cost --mesh N` case uses the same Hamiltonian and also times conversion through the Python interface.

| Nodes per axis | Interior points | States | Seconds | Peak RSS (MiB) | Host load |
|---:|---:|---:|---:|---:|---|
| 11 | 729 | 6 | 0.044 | 5.2 | 41.1 → 41.1 |
| 17 | 3,375 | 6 | 0.098 | 9.2 | 41.1 → 41.1 |
| 25 | 12,167 | 6 | 0.409 | 28.4 | 41.1 → 41.1 |
| 33 | 29,791 | 6 | 5.025 | 97.8 | 41.1 → 40.6 |
| 41 | 59,319 | 6 | 15.236 | 256.6 | 40.6 → 39.9 |
| 61 | 205,379 | 6 | 108.670 | 1486.2 | 39.9 → 49.2 |

### Gate-defined MOS dots

| Option or result | Meaning |
|---|---|
| `device.quantum_dot(T, bias, double=False, **structure)` | CPU empty-dot Poisson solve at each bias followed by electron orbitals. A single dot has a `plunger`; a double dot has `left`, `right` and central `barrier`. Both have `barrier_left`, `barrier_right`, `lead_left`, `lead_right`, and ohmic `source` and `drain`. |
| `fixed_interface_charge`, `flatband_offset` | Signed fixed charge in units of +e/cm² on Si/oxide faces and common work-function correction in V. Both default to zero. Each metal imposes applied voltage minus `gate_barrier` minus `flatband_offset`. |
| `device.calibrate_dot_offset(T, bias, transition=n, bracket=(lo,hi), **structure)` | Find the common metal offset in V for addition of electron n at equal lead potentials. The tolerance is a chemical potential in eV (default 10 µeV). For n>1 the default is an adaptive pair-Hartree island. |
| Gate dimensions (cm) | `plunger_length`, `gate_width`, outer `barrier_length`, central `center_length`, intergate `gap`, `lead_length`. Set `common_top=True` on a single dot to tie the accumulating and plunger footprints into one top gate named `plunger`. |
| `gate_layers` | Optional replacement for the coplanar pattern. List dielectric slabs upward from silicon. Each has a positive `thickness` (cm) and `gates` on its top face. Choose `material="sio2"` (εᵣ=3.9) or `"al2o3"` (9.0), or set `permittivity` to a positive relative permittivity. An explicit value overrides the material default. Each gate has a terminal `name`, optional [min,max] bounds `x` and `z` (cm, default full span), and optional upward `metal_thickness` (cm). Joining rectangles with one name makes a stepped electrode. Distinct electrodes must be disjoint. |
| Cross-section and mesh (cm) | `oxide_thickness`, silicon `depth`, transverse `margin`, in-plane `spacing`, `vertical_spacing`. Positive y points into silicon. Exposed edges are insulating. Set `gate_barrier` in eV and end `contact_doping` in cm⁻³. |
| `edge_refinement` | Positive integer multiplier of the interval counts. Enabling it grades each interval with a cosine toward gate edges, material interfaces and walls in all three directions. Omit it for uniform subdivisions between geometric boundaries. |
| `gate_layers[].dielectric_regions` | Optional rectangular dielectric footprints spanning this slab, each with relative `permittivity` and optional `x` and `z` bounds. Uncovered cells use the layer dielectric. |
| `region`, `states` | Optional pairs of hard-wall coordinates in (x,y,z) and the number of orbital states. The default region extends between outer barrier centers across the silicon. By default this region also excludes mobile charge. Outside it each reservoir follows the quasi-Fermi potential of the lead on its side of the dot. |
| `reservoir`, `reservoir_gap` | Default `"bulk"` uses volume carrier statistics. `"sheet"` uses one parabolic 2D subband at the silicon surface conduction edge, with two normal valleys and two spins. The doped ohmic ends retain their neutral bulk carrier density. An optional pair of x coordinates in cm sets the mobile-charge exclusion independently of the orbital walls. |
| `screening_load`, `result.screening_response()` | On a single dot, load a fixed number of electrons with the normalized orbital or occupied island shape, solve nonlinear Poisson, and differentiate there. Returns the same probe's curvature in eV and contact derivatives at zero and specified load. This diagnostic leaves the reported island energies at their original screening reference. |
| `result.potential()` | Empty-dot potential in V on (bias,z,y,x). |
| `result.lever_arms(contact=None)` | Dimensionless orbital-weighted unit-voltage responses on (bias,site,contact). A named contact selects its column. |
| `result.charging_energies()` | Matrix in eV on (bias,site,site). Diagonal entries are the Hartree cost for two electrons sharing one envelope. Off-diagonals are the mutual cost. |
| `island={"electrons": N, "multiplicity": 4}` | Optional fixed-number island on a single dot. Set `states` large enough to converge the occupied density as well as to hold N+1 electrons. Multiplicity counts the independent spin and valley copies of each spatial orbital. |
| `result.dot_capacitances(island=False)` | Single-dot contact equivalents in F on (bias, contact). Each is αᵢe/U with U in eV. Set `island=True` to use the addition energy and projected transition responses. Shell filling then also affects the inferred capacitances. The insulating substrate boundary contributes zero. |
| `island.adaptive_basis`, `result.island_energy_bounds()` | Enrich the initial orbitals with occupied states of the current Hartree Hamiltonian. The result gives the full-grid variational energy gap in eV at N−1, N and N+1. |
| `result.island_total_energies()`, `result.addition_energies()` | Ground-state energies in eV at N−1, N, N+1 in that order, and their second difference at each bias. |
| `result.island_electron_counts()`, `result.island_lever_arms(contact=None)` | Electrons per box on (bias,z,y,x) and the dimensionless response of the N→N+1 chemical potential on (bias,contact). |
| `island.metal_disk` | Optional ideal conducting disk with `center=[x,y,z]` and `radius` in cm. Its y coordinate must coincide with a silicon grid plane. Signed excess charge redistributes until the disk is equipotential. |
| `result.tunnel_couplings()` | The magnitude of the double-dot tunnelling matrix element in eV. The two lowest states must span the two sites. |

The `threshold --dot angus` and `threshold --dot lim` cases in `examples/cryo_dot.py` solve each peak from a new fixed-number chemical potential at its own gate voltage. Use `--offset-delta` for a voltage perturbation and `--occupancy` to vary the Angus reference electron count. The perturbed Angus example reports both the original pair of transitions and the occupied diamond enclosing the fixed 1.24 V gate. `yang-threshold` uses all gates tied at threshold, then computes the valley splitting from the orbital in the compensated Poisson well. Its field is the silicon-side normal field averaged over the lateral orbital probability.

The nonlinear Poisson solve includes the mobile carriers in the reservoirs. Its converged Jacobian propagates both electrode voltages and changes in reservoir chemical potential. The same factorization gives the screened potential of each orbital charge while all electrodes are held fixed. For a double dot, diagonalizing position along the channel in the lowest pair gives the localized charges. At zero detuning the tunnel matrix element equals half the bonding–antibonding splitting.

The occupied island uses a zero-temperature ensemble Hartree approximation in the requested spatial basis. A positive density matrix P has trace N and eigenvalues bounded by the multiplicity. Minimization includes orbital mixing and fractional occupation. Its energy is Tr(PH₀) + (1−1/N) qᵀGq/2, where q integrates the density over each box and G is the screened response of the empty-dot Poisson solution. The pair factor counts N(N−1)/2 pairs and eliminates self-interaction for one electron. An energy-gap bound checks convergence within the basis. With a named contact and `between=(i,j)`, `island_lever_arms` takes the negative secant of E(N+1)−E(N) between two fully rebuilt biases that differ only at that electrode. The default transition lever arm weights each contact's unit potential by q(N+1)−q(N), holding the basis and screening kernel fixed. Changes in reservoir screening or in the truncated basis with gate voltage can affect finite-bias slopes. The metallic option solves the fixed-charge equipotential condition in the same Green function.

With `adaptive_basis=True`, each occupation has its own variational space. After minimization, the solver diagonalizes H₀ + (1−1/N)Gq on the spatial grid. Filling its lowest eigenvalues gives the minimum of the linearized functional over all admissible density matrices. The difference from the current linearized energy bounds the remaining error in the convex pair-Hartree functional at fixed N. The solver adds these occupied orbitals to its space until the gap is at most 0.2 µeV. This bounds basis truncation on the chosen mesh. Mesh, material and many-body model errors require separate checks.

### Charge stability and sequential tunnelling

| Function | Inputs and results |
|---|---|
| `device.stability_diagram(result, left, right, point=0, degeneracy=2)` | Absolute left and right plunger voltage axes. Returns integer occupations on (right,left,site), with the left site first. Uses the two localized orbitals and fills the ordered spin and valley states at each site. At a tie it returns the first minimizing configuration in ascending (left,right) count order. |
| `device.diamonds(result, gate, drain, rates=(Γs,Γd), point=0, degeneracy=2)` | Single-dot current (A) and differential conductance (S) in a dictionary on (drain,gate) axes. Voltages are absolute. The source and remaining gates stay at the reference bias. Rates in s⁻¹ are scalars or one per spatial orbital. |
| `device.sequential_tunnelling(levels, U, T, gate, drain, rates=..., alpha_gate=1., alpha_drain=0., source=0.)` | Same master equation for a supplied orbital spectrum (eV at zero gate and drain), Hartree cost (eV), and bath temperature (K). |
| Spin and valley options (all three functions) | Pass `magnetic_field` in T, `g_factor` (default 2), and optional `valley_splitting` in eV. The spin energies are ±gμB B/2. For an interface-enabled dot, diamonds and stability maps split each unsplit orbital or site into levels at ±Δᵥ/2 before the Zeeman shift. An explicit scalar or one value per orbital or site overrides the computed gap. For supplied spectra and dots without the interface model, the input energy labels the lower valley and the upper valley adds the offset. |
| `result.exchange_energy(detuning=None, point=0)` or `device.exchange_energy(result, detuning=None, point=0)` | Triplet minus lowest singlet energy in eV for two electrons. Scalar or array detuning is the **total** left minus right site energy in eV. Omitting detuning uses the computed site energies. The tunnel coupling and all three Coulomb integrals come from the selected double-dot bias. |

The interaction energy for charges (l,r) is U_LL l(l−1)/2 + U_RR r(r−1)/2 + U_LR lr. The first addition to an empty site costs its computed orbital energy. The stability map minimizes the sum of orbital and interaction energies at a common reservoir Fermi level. Electrostatic parameters remain fixed at the specified expansion point. Choose a new reference solve when the gate sweep changes the confinement appreciably.

Sequential transport uses a thermal canonical distribution within each fixed electron number. Orbital occupations and lead Fermi functions set the up and down rates of a stationary charge master equation. Positive current counts electrons going from source to drain. A symmetric drain difference with step 10⁻⁴ kT/e gives differential conductance. Without splitting options the default is one copy in direct transport and two in stability and diamonds. Supplying a field, including 0 T, selects a spin doublet. Supplying a valley splitting, including 0 eV, selects two spin doublets. Explicit `degeneracy` counts total copies and must accommodate complete doublets or quartets when resolving those states. Each split copy inherits the spatial orbital’s tunnel rates. The spectrum and the supplied copies determine the available charge sectors. The model assumes rapid orbital relaxation and weak tunnelling (ℏΓ ≪ kT). `python examples/cryo_dot.py maps --output cryo_dot.png` plots both diagrams with Matplotlib.

For the Hubbard exchange, the (1,1) triplet defines zero energy. The singlet basis (2,0), (1,1), (0,2) has diagonal entries U_LL−U_LR+δ, 0 and U_RR−U_LR−δ. Both off-diagonal matrix elements have magnitude √2 t. Inside the (1,1) region, this gives the exchange gap between the two spin configurations. Past a charge transition the lowest singlet becomes predominantly doubly occupied.

## What was checked

A rectangular n/i/p diode and a Gaussian-junction MOSFET on the fixed
builders' grids reproduce terminal currents, capacitances, optical response
and noise to rounding. A depleted 0.5 µm by 1 µm surface with midgap capture
at 5 cm/s generates 2.097e−17 A against 2.134e−17 A from q ni s A/2.
A 300 K illuminated junction floats at 0.33486122 V, within 6 pV of bisection
on the independently driven current. During 1 ns of release following a
−0.2 V reset, its largest cumulative charge error is 4.14e−30 C, or
4.69e−6 of the charge injected into that terminal.

The bipolar example has an emitter, base and collector at 1e18, 1e17 and
1e16 cm⁻³. With a 0.45 µm base and a p+ side tap, the simulated collector
current at 0.5 V is 1.681 nA. The short-base expression gives 1.717 nA
using the 0.344 µm neutral width. Current gain is 22.0 against 24.4 from
the ratio of emitter and base Gummel numbers. At 0.9 V the measured gain
falls to 8.01. A one-dimensional high-injection estimate gives 7.29.
It uses charge neutrality at the emitting edge, `n (n + NA) = ni² exp(VBE/VT)`,
and integrates electron drift and diffusion through the neutral base,
giving `q Dn [2n − NA ln(1+n/NA)] / WB` for the current density.
At 0.9 V the ideal collector current is 2.63 mA against 0.424 mA in the
simulation. Series voltage loss and current crowding at the side contact
affect both currents. Removing the p+ tap makes the absorbing side contact collect
more electrons and lowers the 0.5 V gain to 10.8. The one-dimensional
estimate excludes that current. For a 0.1 µm base and 1e19 cm⁻³ emitter,
the depletion layers overlap by 14.5 nm at 0.5 V and 1 V on the collector.
The neutral-base expression then has no positive width. The Gummel-number
relations are the textbook's. The high-injection closed form is derived here. [Hu, *Modern Semiconductor Devices*, §§8.2–8.4, especially Eq. 8.2.9 and Fig. 8–8](https://www.chu.berkeley.edu/wp-content/uploads/2020/01/Chenming-Hu_ch8-2.pdf)

![Base and collector currents versus forward bias and the resulting gain at 1 V collector bias](../img/bipolar-gummel.png)

For the pinned pixel, `python examples/pixel.py transfer --refine 2 --width 1e-7 --flux 1e12`
starts with 6718.992 electrons at 300 K. After the pulse and 100 ns settling,
the storage side retains 0.000015 electron. Independently counting the
diffusion-side carriers and terminal conduction gives 6718.992 collected
electrons, with a balance error of 0.000262 electron. Integrating the
100 kHz diffusion capacitance over the measured 0.57725 V swing gives
the transferred charge within 0.028%. At 2 ns, lag depends strongly on
the mesh around the gate entrance. For a 2.5 V pulse and 2 ns settling,
refinement factors 1, 1.5 and 2 give 86.76%, 78.83% and 70.49% residual
charge in the dark-loaded well.

- An exported photodiode reproduces the dark stack current, optical gain and terminal capacitance at three reverse biases and three wavelengths.

A 77 K p-i-n diode with an interior illuminated slice delivered 1.76235 mA/cm², within 5×10⁻¹³ relative to q∫(G−R) dV. Gauss integration was checked on stacks, planar and extruded transistors, SOI, a wire and a dot with fixed interface charge.

An illuminated uniform bar holds the low-injection excess density Gτ. Reverse-biased p-i-n stacks collect pairs at 300, 77 and 4.2 K. The low-frequency optical response agrees with a DC intensity difference, and the illuminated junction current gives the full shot-noise limit.

For a 1 µm n⁺ emitter on a 49 µm p base at 0.5 V reverse bias, integrating the optical profile against the three-region collection probability gives the reference quantum efficiency. The depletion region collects every pair. In each neutral region the probability satisfies D P″ = P/τ, with P=0 at an ohmic surface and P=1 at the depletion edge. From 450 to 1000 nm the largest relative difference was 0.017% at 300 K and 0.033% at 77 K using constant mobilities and fully ionized dopants. [H. J. Hovel, *Solar Cells*, Semiconductors and Semimetals 11 (1975)](https://doi.org/10.1016/S0080-8784(08)62358-3)

With a narrow generation slice next to the p side of a fully depleted 20 µm p-i-n absorber, a step from dark gave a 5.21 ns 10–90% rise. The full-layer drift time was 5.45 ns. Fourier transformation of the measured step increments gave 66.89 MHz at −3 dB against 66.65 MHz from the small-signal solve. The transit comparison depends on where the light is absorbed. In a 30 µm undepleted base the late photocurrent decayed in 45.93 ns against 46.16 ns from the lowest diffusion mode.

In `examples/cryo_dot.py threshold` the Angus 30→31 transition at 1.20 V fixes the common offset at +0.54724 V. At that bias the addition energy is 5.852 meV, the plunger response is 0.491 and the contact total rises from 26.42 to 27.38 aF against about 40 aF measured. Lim's first transition near 1.193 V fixes +0.86391 V. At the measured second transition near 1.349 V the calculated μ₂ is −33.44 meV. The uncalibrated addition energies at Lim’s two gates were 20.04 and 14.88 meV.

The table compares the calibrated geometry with the measured diamonds. Model peak spacings come from independent transitions in plunger voltage. Experimental lever arms and total capacitances use both diamond tips. The biased lead is the source. The remaining contacts contribute the difference between the total, plunger and biased lead. [Angus et al.](https://doi.org/10.1021/nl070949k) · [Lim et al.](https://doi.org/10.1088/0957-4484/22/33/335704)

| Diamond | Addition (meV) | Plunger lever arm | Plunger (aF) | Biased lead (aF) | Total (aF) | Period (mV) |
|---|---:|---:|---:|---:|---:|---:|
| Angus near 1.24 V, model | 5.69 | 0.488 | 13.73 | 2.52 | 28.15 | 11.67 |
| Angus near 1.24 V, measured | 3.37–3.50 | 0.237–0.245 | 11.24 | 6.55–6.78 | 45.82–47.48 | 14.26 |
| Lim first, model | 16.441 | 0.312 | 3.045 | 1.569 | 9.745 | 52.11 |
| Lim first, measured | 8.41–10.80 | 0.054–0.069 | 1.03 | 4.27–4.87 | 14.84–19.06 | 155.81 |
| Lim second, model | 13.195 | 0.317 | 3.882 | 1.987 | 12.235 | 39.59 |
| Lim second, measured | 4.69–5.40 | 0.056–0.064 | 1.91 | 9.49–9.89 | 29.68–34.16 | 83.72 |

At the fixed 1.24 V experimental gate, changing the Angus offset by −50 or +50 mV gives 11.62 mV for N=41 and 12.31 mV for N=27. Following the original N=34 pair as it moves gives 11.48 and 11.94 mV. Assuming 25 or 35 electrons at calibration gives 11.97 or 11.57 mV near 1.24 V.

`python examples/cryo_dot.py yang-threshold` sets all six metal voltages to 0.625 V for the first-electron threshold. A common correction of +0.52047 V gives a residual of −0.0052 meV. With the other metals held at threshold the first addition costs 11.55 meV, the plunger response is 0.1725 and the first period is 61.50 mV. Yang report a plunger response near 0.16 and roughly 20 meV for the first addition at a different barrier setting. For spectroscopy, compensating B and C1 together gives a calculated silicon field of 25.37–45.87 MV/m and an orbital valley gap of 2.042–3.807 meV over the measured plunger sweep. The calculated slope is 2.721 meV/V against 0.653 from the measured markers. The unknown experimental gate trajectories and the flat-interface approximation both affect this comparison. [Yang et al., Fig. 1, Fig. 4 and Supplementary Notes 1 and 4](https://arxiv.org/abs/1302.0983)

A planar 5 nm oxide capacitor tested at signed sheet densities of ±4.5×10¹¹ cm⁻² remains flat throughout silicon at the predicted gate shifts ∓0.1043949703 V. Its maximum silicon potential error was below 4×10⁻¹⁸ V.

`python examples/cryo_dot.py valley` compares a triangular inversion layer to 14 measured markers from Yang et al., Fig. 4c. The vertical fields come from the authors' TCAD model, whose interface charge was calibrated to their measured 0.625 V threshold. Across 26.64–29.89 MV/m the model gives 2.758–3.095 meV and the measured gaps span 0.324–0.765 meV. The calculated slope is 0.1033 meV/(MV/m) against 0.1295 from the markers. On the measured gate axis this gives 0.521 meV/V against the published 0.640 meV/V. The flat-interface model overestimates the absolute gap with the literature coupling. There is no fitted energy offset. At 29.894 MV/m, reducing the first Si spacing from 0.2 to 0.1 to 0.05 nm gives 3.0660, 3.0951 and 3.1024 meV. The triangular-well derivative gives 3.1048 meV analytically. [Yang et al., Nature Communications 4, 2069 (2013)](https://doi.org/10.1038/ncomms3069)

`cryo_dot.py spin` resolves the four conductance peaks of one orbital at 2 T with g=1.8 and a 0.35 meV valley splitting. All four landed on the predicted sampled gates at 0.1 K. Tests compare split-state transport with an explicit spectrum and check the double-dot ground-state count. `cryo_dot.py exchange` compares the singlet matrix with the trigonometric solution of its characteristic cubic across 101 detunings. For t=36.442 µeV, on-site U=19.4094 meV and mutual U=2.98752 meV, J(0)=0.323469 µeV. The largest discrepancy was 2.74×10⁻¹⁶ eV. An independent six-state Fock-space test includes asymmetric site energies and both charge transitions.

`python examples/cryo_dot.py harmonic` compares six orbital energies on three meshes to the anisotropic harmonic oscillator. `splitting` matches even and odd wavefunctions across finite square wells and the central barrier. `cost` measures six states of a nonseparable potential using sparse Cholesky. The `rotated` case compares six levels against the eigenfrequencies of the mass-weighted spring matrix. Its maximum errors were 2.583%, 1.126% and 0.630% at 21, 31 and 41 nodes per axis. The maximum harmonic error on 121 nodes per axis was 0.0707%, with observed orders 2.016 and 2.006. The double-well splitting was 2.39215 meV against 2.39031 meV. The Python tests check a degenerate triplet, normalization, oxide walls and a sub-box that cuts an edge. A 48-state nonseparable box test checks orthogonality and applies the finite-difference Hamiltonian independently to every returned orbital.

The grounded-sphere test gives 13.8674 meV for a 4 nm Gaussian inside a 32 nm sphere, against 13.8040 meV analytically (0.459%). `examples/cryo_dot.py barrier` sweeps the middle gate at equal plunger voltages and tests log-linearity over more than two decades. The single-dot lever arms are also checked against independently re-solved plunger and ohmic bias perturbations.

At 4.2 K and 0.19 V on both plungers, `cryo_dot.py refinement` scales the subdivisions in all three directions at fixed metal positions. Base spacings are 7 nm laterally and 5 nm vertically. Multipliers 2, 3 and 4 give grids of 49×11×17, 73×16×25 and 97×21×33. The two finest differ by at most 4.13% of the finest coupling. The estimates extrapolate linearly in the square of the nominal mesh spacing. The two extrapolations show how sensitive the estimate is to that assumption.

| Central gate (V) | t₂ (µeV) | t₃ (µeV) | t₄ (µeV) | Richardson 2/3 (µeV) | Richardson 3/4 (µeV) | Fine change (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.08 | 150.473 | 166.016 | 172.756 | 178.449 | 181.422 | 3.90155 |
| 0.055 | 38.8024 | 43.3433 | 45.2103 | 46.976 | 47.6107 | 4.1296 |
| 0.03 | 9.81176 | 10.9017 | 11.3215 | 11.7736 | 11.8614 | 3.70867 |
| 0 | 1.98088 | 2.13911 | 2.19259 | 2.26569 | 2.26135 | 2.43914 |
| -0.035 | 0.332868 | 0.34075 | 0.341043 | 0.347056 | 0.341419 | 0.0857611 |
| -0.07 | 0.0610075 | 0.0585209 | 0.0568151 | 0.0565317 | 0.0546218 | 3.00245 |

A uniform gated sheet with 1 nm oxide gave 3.04033 µF/cm² from a two-bias gate flux at 4.2, 1 and 0.1 K. The independent series combination uses 3.45313 µF/cm² oxide and 25.4326 µF/cm² quantum capacitance.

The floating-disk test places a 20 nm metal disk between Si and SiO₂. It gives 11.032 aF against 10.875 aF from 8εr with the mean permittivity (1.44%). The island tests check fixed charge, the second energy difference, the rigid-orbital limit and the lever-arm sum. With 12 orbitals, `cryo_dot.py island` gives 11.278, 10.643, 15.659, 12.289 and 15.250 meV for N = 16, 8, 4, 2 and 1. The series is nonmonotonic. At N=1 the two-electron state relaxes, lowering the addition energy by 9.5% from the frozen U of 16.846 meV.

`cryo_dot.py measured` represents Angus sample 2 at 1.20 V on the common gate and 0.43/0.37 V on the barriers. Its lithographic dot is 35 × 65 nm with 5 nm gate oxide. The model assumes 25 nm wide, 15 nm thick lower fingers with 3 nm AlOx (εᵣ=9). The common gate descends between them. The oxide now surrounds the lower metal and the exterior dielectric is vacuum. At N=30 and 64 orbitals the sheet-reservoir model gives 8.14 meV and projected α=.535. Enriching from 8 and 16 states gives 6.06380 and 6.06377 meV. The converged projected α is .493 and the total is 26.42 aF, of which 13.02 aF goes to the common gate. The measured range is 2–4 meV, with α=.30 at 1.20 V. At that gate voltage the paper reports about 12 aF to the common gate and 40 aF total. This leaves 13.40 aF modelled versus roughly 28 aF measured for all other electrodes combined. In the original bulk/full-slab geometry, enriching the basis alone changes 7.214 meV to 5.433 meV. `--angus-states` varies the starting basis. [Angus et al., Nano Letters 7, 2051 (2007)](https://doi.org/10.1021/nl070949k)

Lim's 30 × 60 nm dot uses a 10 nm gate-to-dot distance. The plunger descends onto the inner barrier shoulders. The 15 nm lower metal, 5 nm oxide coating and 2.45 V lead biases are assumptions. The rigid U is 24.41 meV and the plunger response is .331. Adding the measured .10 meV valley-orbit gap gives 24.51 meV for the third electron. Fig. 1c gives approximately 8–11 and 4–6 meV, and the Fig. 2b scale gives α≈.13. Allowing charge relaxation gives 19.914 and 13.837 meV for the second and third additions, including the .10 meV valley offset for the third, with projected responses .321 and .315. For the rigid orbital the equivalent capacitances are 6.56 aF total, 2.17 aF to P and 1.43/1.40 aF to the two reservoirs. The first calculated lateral gap is 4.30 meV. Lim's area-based estimate of the mean orbital spacing is 0.7 meV. The first two measured diamond widths imply effective plunger capacitances of about 1.0 and 1.9 aF. With one-sided bias the slopes constrain the driven lead and the sum of the other grounded electrodes. [Lim et al., Nanotechnology 22, 335704 (2011)](https://doi.org/10.1088/0957-4484/22/33/335704)

`cryo_dot.py capacitance --control bulk` reproduces the earlier bulk-reservoir and full-oxide-slab calculation. Use `sheet` for a direct density-of-states comparison, `loaded` or `bulk-loaded` for differential screening, `wall` to extend the orbital domain, `reach` to move the reservoir edge with it, and `near` to bring the reservoir up to the inner barrier edge. `metal` changes lower metal thickness, `profile` compares bridging with draping, and `coat` and `matched-grid` compare dielectric coverage on the same mesh. These comparisons use the default gate work-function offset. At the prescribed electron number the calculated chemical potentials are well below the reservoir, so the spatial charge distribution can differ from that at the observed transition.

The `stability` example locates triple points from adjacent integer charge regions and compares their separation and period with the inverse plunger lever-arm matrix applied to the mutual and on-site charging energies. Both coordinates agree within two grid steps. The `diamonds` example finds the last blocked row of the N=1 diamond at 0.1 K. With two spin copies it gives 16.776 mV for a 16.846 meV addition energy. With one copy it gives 21.869 mV for 21.948 meV, including the orbital spacing.

The `transport` example checks absolute conductance against Eqs. (6.3)–(6.8) of Beenakker. The resolved-level peak and both peaks of the spin doublet agree within 1.6×10⁻⁹ in relative conductance. The doublet extrema occur at opposite shifts of 0.348 kT on a 0.004 kT grid, against ln(2)/2 = 0.34657. For a dense ladder the computed conductance approaches the classical x/sinh(x) shape and its phase-space peak height. At ΔE/kT = 0.05 the worst relative difference is 0.838%. [Beenakker, Phys. Rev. B 44, 1646 (1991)](https://doi.org/10.1103/PhysRevB.44.1646)

`python examples/cryo_volume.py transient --device cpu` compares a 40 nm MOSFET with its three-plane extrusion during a 100 mV gate step at 50 mV drain. All 45 accepted times agree exactly. Maximum entrywise differences are 5.70×10⁻¹² in current and 5.68×10⁻¹² in transferred charge. A separate 20 mV step on a gate-all-around wire transfers 2.41814×10⁻¹⁹ C by 20 ps, within 0.0016% of the integral of its independently sampled static gate capacitance. The test suite checks the return edge, each terminal’s displacement and reservoir injection, and automatic fallback after a transient allocation exceeds the live budget. On a uniform 77 K silicon bar, the individual dielectric and ohmic transfers agree with CΔV and GΔVt to 4.33×10⁻¹² relative for a 20 mV edge. A 20 ps pulse on the 250 nm MOSFET has identical accepted times but reaches 1.49×10⁻⁸ relative error in its late body current.

On five wire meshes from 720 to 85,852 points, CPU and hardware Vulkan GMRES produced identical accepted times. Across all terminals and times of the 50 fs traces, the largest relative differences were 9.003×10⁻¹³ in current and 9.001×10⁻¹⁴ in transferred charge, within the 2×10⁻¹¹ Krylov tolerance. On the 720-point wire the card's 20 ps gate transfer also agreed with the static C-V integral within 0.0017%. [Transient costs and host load](#cost-of-a-volume-transient)

`python examples/cryo_volume.py spectrum --device cpu` compares 0.6 µm extrusions against width-scaled 1 µm planar nMOS and pMOS sections. It checks every terminal pair at 1 Hz and 1 MHz, at equilibrium and 50 mV drain magnitude, at 300, 77 and 4.2 K. The entrywise relative limit is 2.3e−11 at 300 and 77 K, including charge response, diffusion, oxide and total current noise. At 4.2 K it is 2.3e−10, because rounding reaches 1e−10 in the terms of the depleted drain at any solver tolerance. At equilibrium each terminal also satisfies the independent SI Nyquist check at that tolerance. The volume bar test uses the analytic conductance qμnA/L on a nonuniform cross-section. The gate-all-around example halves the nominal spacing from 1.5 to 0.75 nm at 0.65 V gate and 10 mV drain. The white drain PSD changes by 2.69% at both frequencies against a 5% mesh criterion.

`python examples/cryo_noise_limits.py resistor` checks a uniform constant-mobility silicon bar at 300 and 4.2 K on 9, 17 and 33 nodes, from equilibrium through 100 mV. Its one-sided terminal noise follows 4kT/R. `transistor` compares the saturated noise of a 2 µm Boltzmann MOSFET at 0.9 V gate and 0.8 V drain with the conductance measured at the same gate and zero drain. At 300 K the factors γ on the three meshes are 0.66545, 0.66425 and 0.66394. At 4.2 K they are 0.69409, 0.68821 and 0.68528. The finest cold mesh gives a saturated differential conductance of 0.00321 times the zero-drain value.

`shot` biases the same transistor below threshold at 0.3 V drain: 0 and 0.1 V gate at 300 K and 0.2 V gate at 77 K. There the drain current crosses the source barrier by diffusion, and its white noise is full shot noise 2qI ([Sarpeshkar, Delbrück and Mead 1993](https://doi.org/10.1109/101.261888)). The finest mesh gives S/(2qI) = 0.99979 and 0.99581 at 300 K and 0.99992 at 77 K. The three meshes converge toward 1.

`examples/cryo_volume.py parity` compares the full drain transfer and signed
contact capacitance entries at 300, 77 and 4.2 K. The largest relative errors
over five gate biases on the 31 × 22 × 3 grid are 6.57e−14 in drain current
and 2.37e−11 in capacitance. Each signed derivative uses its own planar
reference, including screened-body terms as small as 10⁻²⁹ F. The direct
solve uses one compensated residual correction for each drive contact.
A second extraction compares a 0.37 µm wide, four-plane pMOS against a
1 µm planar reference after dividing both results by width. Its maximum
relative errors are 5.96e−14 in current and 1.56e−11 in capacitance.
`examples/cryo_volume.py parity --saturation` repeats the comparison at 0.6 and
1.2 V drain (gates 0.4, 0.8 and 1.2 V) on five planes of a 0.6 µm device,
for both polarities with the constant and the surface mobility model. The
largest relative errors are 2.23e−11 in current and 1.30e−11 in capacitance. With the
software Vulkan adapter, all six ordinary and all twelve saturation rows
pass the same comparisons. Maximum current and capacitance errors were
8.97e−14 and 2.04e−11 on the ordinary sweep, and 3.20e−11 and 1.19e−11
in saturation.

With eight host threads on the discrete card, the maximum relative errors
in current and capacitance were 8.97e−14 and 2.63e−11 across the six
ordinary cases, and 2.28e−11 and 1.37e−11 across the twelve saturation
cases.

The 30 nm gate surrounds an 8 nm square wire with 1 nm of oxide. At 300 K
the simulated swing is 60.20 mV/dec, 0.69% above the 59.79 mV/dec estimate
from its 2.45 nm electrostatic natural length. At 4.2 K, the swing is
0.897 mV/dec with zero tail width and 8.415 mV/dec with a 3.5 meV tail.
The same tail gives 8.416 mV/dec at 0.1 K. All slopes use the drain-current
window from 10⁻¹³ to 10⁻¹⁰ A at 10 mV drain bias. The 106-point 0.1 K
transfer took zero retried steps from −0.25 to 0.80 V on the gate. Run
`python examples/cryo_volume.py wire --curve wire.csv` for all four curves. Save a second file with `--device vulkan:0`
and run `wire --compare-curves cpu.csv gpu.csv`. Including the refined
swing points, 433 signed currents above 10⁻³⁰ A agree with the CPU
within 1.60e−10 relative on the discrete card and 7.47e−11 on the software
Vulkan adapter. All 619 points have zero retries on both adapters.

The isolated nMOS has a 250 nm gate and two 50 nm side trenches. The
threshold uses a drain current of 100 nA × W/L at 50 mV drain bias. Run
`python examples/cryo_volume.py width --planes 9 --solver lu`.

| Active width (µm) | Threshold at 300 K (V) | Threshold at 4.2 K (V) |
|---:|---:|---:|
| 1.00 | 0.16837 | 0.27301 |
| 0.50 | 0.16164 | 0.24863 |
| 0.22 | 0.14913 | 0.22480 |
| 0.15 | 0.14226 | 0.21925 |

Narrowing the device from 1 µm to 150 nm lowers its threshold by 26.1 mV
at 300 K and 53.8 mV at 4.2 K. Over the interval from 1 µm to 220 nm,
the simulated room-temperature drop is 19.2 mV. Red circles in the IMEC
0.13 µm nMOS data give roughly 69 mV over the corresponding mask widths.
The simulation reproduces the direction and about one quarter of that
drop. The cold column is a prediction for the simulated geometry.
[IMEC/ESA report, p. 18, Fig. 8a](https://escies.org/download/webDocumentFile?id=842)

The nested-mesh regression doubles the number of intervals on both axes and
preserves the contact list. The library regression checks equilibrium and both
noise selections for all 60 committed transistor cards. All 40 operating points at 4.2 K meet the 5% limit on the mesh pairs in the
[cold grid comparison](#42-k-spatial-convergence).

- The kit's five-stage ring and cross-coupled LC oscillator were checked against long transients with PSP at 300 K and the cards at 300, 77 and 4.2 K. On the 300 K cards, charge pulses at 16 phases on each of two nodes agreed with the oscillator phase vector within 0.058% for the ring and 0.0075% for the LC. [Periodic analyses](analyses.md#oscillator-phase-noise)

- State-resolved internal energy passes the 10% OpenSTA check on all 16 typical 300 K sequential cells. The ten counters and ten whole accumulators pass their 15% target. [Power measurements](#counter-power-from-measured-switching-activity)
- On the buffered PicoRV32, all thirteen libraries pass maximum load and slew checks. The five worst endpoints at each 4.2 K process corner agree with transistor delay within 3.42%.
- Ten generated libraries match all 1,199 propagation, transition and constraint tables in each applicable 84-cell reference. One 87-cell netlist runs against those ten and the three kit references. Its 4.2 K critical path agrees with transistor timing within 6.98% at the three process corners. [Design results](#a-design-through-synthesis-and-timing)
- The 84-cell typical Liberty library round-trips, and a hand-written RC fixture recovers its input capacitance and output rise time at two loads using the reference units. Kit-conditional regressions cover gated clocks, asynchronous set/reset, three-state drivers and the corner reference operating points. [Library measurements](#characterising-cells-to-liberty)

The Rust device and core tests, Python tests and extraction example cover the following cases.

- At 300 K the SG13 inverter and NAND2 delays agree with typical PSP within 11.8%. The counter is 17.4% faster, outside the 15% target. Static currents agree within a factor of 1.86. The short-device physical calibration misses the full-transfer current targets. The 77 K and 4.2 K cell comparisons are extrapolations.
- Synthetic multi-temperature I–V and C–V recover all 20 compact parameters within 1%. The 250 nm cards were fitted for 10% RMS in strong inversion and 0.3 decade at every weak-current point down to 1e−15 A/µm. On the fitted curves the nMOS card meets both. At 4.2 K the pMOS card reaches 10.4% and the SOI card 0.345 decade. All three cards meet the interval gm/Id target at 300 K. Individual cold intervals exceed 10%. Although the inverter gains meet the 20% gate, output conductance close to the saturation knee can still be five times too high (SOI card, 1.2 V gate, 4.2 K).
- Four-terminal circuit DC sweeps agree with the evaluator to 1e−9 relative for both polarities. AC tests exercise all 16 charge derivatives, source/drain reversal interchanges charge and its derivatives, and integrated terminal currents recover the four charge changes. Channel noise gives 4kT gds at zero drain bias. The example circuits converge at 4.2 K and 1 K with default solver tolerances.
- With the example exponential edge band and a 100 µs relaxation time, the 10 Hz edge-plus-oxide gate-voltage spectrum is 3.85e−10 V²/Hz at 300 K and 2.25e−13 V²/Hz at 4.2 K, both at 0.1 V above the constant-current threshold. The cold/warm ratio is 0.000584. Most of the edge states are filled at the cold bias. The measured bulk NMOS shows comparable levels at matched overdrive. Trap kinetics and densities in the example are illustrative. [Kiene et al., Figs. 7–8](https://arxiv.org/abs/2405.17685)
- The 24 example sweeps took zero retried steps. The 0.1 K SOI sweep with a 3.5 meV tail went from 1,222 factorisations to 420. Median elapsed time over three pinned runs went from 13.61 s to 2.29 s.

- At 300 K the extracted 130 nm gate-referred 1/f spectra are within 2.63 dB of the kit PSP spectra at the calibration biases. Between the biases of the tables the measured selection has white noise within 0.71 dB of the kit at equal drain current, over all lengths. Cold white and flicker transfers use published measurements in other technologies.
- The typical 130 nm nMOS and pMOS input-referred flicker spectra match the warm PSP calibration grid within 2.03 and 2.63 dB, respectively.
- Noise checks cover 4kT/R at 300 and 4.2 K, zero-drain-bias transistor noise, the strong-inversion long-channel saturation factor of 2/3 and ideal forward diode shot noise. A discrete trap reproduces its Lorentzian charge plateau and corner. Uniform oxide traps in a 1 µm channel give a gate-referred PSD within 1% of the number-fluctuation expression from 1 Hz to 10 kHz at 300 K. With the same bias and oxide parameters, the predicted gate-referred flicker PSD falls by a factor of eleven at 4.2 K. Measurements of 40 nm bulk NMOS showed much less change at matched overdrive. [Kiene et al.](https://arxiv.org/abs/2405.17685)
- A constant-mobility resistor obeys Ohm's law to 1e-9. A junction diode follows the ideal law within 5%.
- Classical MOS charge satisfies the first integral of Poisson's equation within 1% from 300 K down to 0.1 K.
- Room-temperature electron mobility agrees within 13.4% at ten measured fields spanning 0.1–1 MV/cm. The comparison uses sheet charge to determine effective field. [Takagi et al. (1994)](https://doi.org/10.1109/16.337449), [measurements reproduced in Sano, Fig. 4(b)](https://arxiv.org/abs/2604.22155).
- At 1 mV drain bias, the peak effective electron mobility in inversion rises from 471 to 2587 cm²/(V s) between 300 K and 4.2 K. The ratio of 5.50 lies between the measured ratios of about 4.5 and 6.9 for two conventional bulk devices. Inversion starts when the central surface electron density reaches the substrate doping. [Wong et al., Fig. 4, STD](https://in4.iue.tuwien.ac.at/pdfs/sispad2023/SISPAD2023_P-14.pdf) · [Thomas, Fig. 5.19, (100)](https://warwick.ac.uk/fac/sci/physics/research/condensedmatt/silicon/papers/theses/stephen_thomas_phd_thesis.pdf)
- At 300 K, the hole mobility is within 6% of the measured (100) curve over the plotted 0.10–0.95 MV/cm range, using the hole sheet-charge coefficient 1/3. [Takagi et al., Fig. 2](https://doi.org/10.1109/16.337449)
- A uniform trap band gives 85.46 mV/decade at 300 K against 83.63 from the depletion-plus-trap capacitance formula. At 4.2 K a 3.5 meV exponential edge band produces a local 9.13 mV/decade. A separate 1 µeV edge-band test with constant mobility gives 41.9, 41.3 and 40.5 mV/decade over 0.340–0.345 V at 4.2, 1 and 0.1 K. Deep-subthreshold slopes depend on the sampled gate interval.
- A classical 30 nm oxide capacitor reaches 98.77% of oxide capacitance in accumulation and 98.92% in inversion at 300 K. The depletion value agrees with the series formula within 0.03%. The rows of the gate of a biased transistor agree with independent charge differences, and the columns of the matrix add to zero. A junction of 10¹⁷ and 10¹⁶ cm⁻³ agrees with the capacitance of its depletion layer within 0.12% from 0 to 5 V in reverse. A 10 µm channel in saturation takes 38.6% and 26.7% of its oxide capacitance from source and drain, against 6/15 and 4/15 for a gradual channel.
- At a sheet density of 1e10 cm⁻², confinement shifts the gate voltage by 69.6 mV at 300 K and 106.3 mV at 4.2 K. The silicon takes 60.2 and 93.6 mV of it, where the subbands of all six valleys in a triangular well give 62.8 and 95.9 mV. Charge peaks at 1.27 nm at both temperatures, compared with 1.36 and 1.29 nm. Quantized transistor transport reaches inversion at 300, 77, 4.2, 1 and 0.1 K.
- Flat silicon films of 5, 10, 20 and 100 nm between two oxides shift by 36.32, 13.33, 5.68 and 0.94 mV at 300 K. The square well gives 36.36, 13.38, 5.83 and 1.07 mV. At 77 K films of 5 and 20 nm shift by 19.89 and 3.36 mV against 19.90 and 3.38 mV.
- In a 7 nm depleted film on 25 nm of buried oxide, the computed back-gate factors are −0.09146 at 300 K and −0.09130 at 4.2 K. A 5 nm film gives a 16.30 meV ground-state shift against the square-well estimate of 16.42 meV.

- Both channel polarities reproduce hand-interpolated constant-current and maximum-gm thresholds, gm/Id, swing and DIBL. The temperature-sweep test compares extracted values with independent runs at both drain biases.
- The low-frequency electrode charge response of a gate reproduces the static capacitance within 1%, and Im(Y)/ω the whole matrix. A finite trap time of 100 µs produces dispersion around 1.59 kHz. A 10 mV gate step transfers 5.705 and 6.432 nC/cm² at 300 K and 4.2 K respectively, in agreement with the static gate-charge differences. The cold test includes minority densities below 10⁻³⁰⁰ cm⁻³.
- A silicon/oxide stack carrying a prescribed heat flux reproduces the analytical interface temperature jump to relative error below 1e-9.
- The lattice heat balance passes at bath temperatures of 1, 4.2 and 300 K. In an 11 nm SOI film on 145 nm of buried oxide with source, drain and back held at 4.2 K, the calculated mean channel rise is 38.7 K at 0.100 mW/µm and 83.6 K at 0.500 mW/µm. The corresponding experimental rises are about 44 and 169 K. For the 10 µm-wide device, assigning each 45 nm-long source/drain contact 35,556 K/W, the back 488 K/W, and each internal Si/oxide interface 2e-4 K cm²/W gives rises of 41.3, 116.7 and 215.6 K at 0.1, 0.5 and 1 mW/µm. The measurements are 44, 169 and 255 K. The middle point misses the 25% target. The source/drain value uses an independently published UTBB contact resistivity. Its extrapolation to 4.2 K and the contact footprint are process assumptions. [Costa et al.](https://doi.org/10.29292/jics.v15i2.194) · [Triantopoulos et al., Fig. 5(a)](https://doi.org/10.1109/TED.2019.2919924)

## What it does not do yet

Region masks and contact segments are axis-aligned. An open DC voltage
requires a conducting path. An isolated gate requires an independent
initial charge condition.

The photodiode circuit card models junction charge and low-frequency optical gain over its characterised bias range. Use the device AC response for carrier transit and diffusion roll-off. Each table represents the extraction temperature.

Spatial fields are sampled at settled DC bias points. The transient API records terminal waveforms and carrier counts over named rectangular apertures. At a dielectric interface, the reported nodal electric field averages the adjacent slopes. Use the potential drop on each side for a one-sided interface field.

The optional illumination `aperture` contains one interval in cm for each transverse axis, in axis order. Each incident half-cell receives the fraction within the aperture.

The face illumination model assumes straight rays, transparent insulators and one pair per absorbed photon. Interference, multiple reflections and parasitic optical loss require an external generation map.

The complex volume forward and adjoint solves use CPU sparse LU. The GPU volume GMRES and its preconditioner (CUDA and Vulkan) accept real coefficients and lack complex transposed solves. An explicit GPU can solve the real DC, quasi-static and transient systems. Volume electrothermal transport remains open. An occupancy datum fixes one common offset for a specified interface charge and gate geometry. It cannot independently determine the interface charge and metal work functions. The ideal sheet neglects finite subband depth, higher subbands and reservoir exchange. The occupied island uses linear reservoir screening and omits correlation and orbital-specific exchange. The valley calculation treats a single flat interface with a common phase. It omits atomic steps, interface disorder and interorbital valley mixing. The Yang threshold example uses a reduced electrode footprint. The experimental compensation waveforms on B and C1 are unavailable. The example moves those gates together to hold the first transition at the reservoir. Separate reservoir gates are tied and the SET sensor is represented by a biased metal. The fixed-number island still uses an orbital multiplicity, without resolving individual spin and valley occupations. Spin-orbit coupling, orbital magnetic effects, spin dynamics, microscopic exchange integrals and cotunnelling remain open. Charge stability uses the localized ground orbital on each site and neglects coherent many-body mixing. Sequential transport omits lifetime broadening and excited-state relaxation dynamics.

The CPU device solver covers two-dimensional sections, extruded planar devices and rectangular silicon wires. Open areas
include raised source/drain and metal interconnect thermal meshes, process-specific cold validation, multiband quantum wells, thermoelectric transport in the drift–diffusion equations ([ohmic films have it](thermopile.md)), gate-induced drain leakage, oxide tunnelling, impact ionisation, mobility-fluctuation noise and a process-calibrated model of excess cryogenic flicker noise.

The measured-length joint pocket fit improves the 180 nm holdout, but its 130 nm strong-current errors still exceed the previous fits. [Joint calibration](#joint-fit-with-a-held-out-gate-length)

The compact card represents a single drawn length. SG13 extraction includes two body biases, while the default 250 nm cards use zero body bias. Its depletion factor and surface-field mobility approximate the variation with inversion charge. A separate SOI back-interface channel, accumulation C–V, junction capacitances and distributed access resistances remain outside its equations. SG13G2 corners, narrow-device cold width dependence, cold mismatch coefficients, junction dynamics and process-specific flicker noise require additional measurements. The SG13 wrapper models integrated layout charge and gate leakage empirically. The Verilog-A source accompanies the cards. Its compiled OSDI parity check awaits an OpenVAF build.

The scan clock gate exceeds the 10% individual-cell power target at nine of ten libraries, reaching +11.32% at fast 77 K. OpenSTA uses per-pin activity and duty, and the event-by-event transistor comparison gives the remaining difference after allowing for correlations. [Counter energy measurements](#counter-power-from-measured-switching-activity)

Design timing assumes ideal clocks and zero wire parasitics. The six cold libraries cover the critical-path loads and slews on the accumulator and PicoRV32. Other loads and drive patterns require a fresh check of the table bounds. [PicoRV32 measurements](#a-design-through-synthesis-and-timing)

From Rust the same simulator is the crate `electronsim-device`. Use
`electronsim_device::spec::run` for a typed specification or `run_json`
for JSON.
