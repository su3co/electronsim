# From thin films to an Earth horizon sensor

A thermopile turns absorbed heat into a voltage. A thin membrane carries thermocouples in series between a cold frame and a warm absorber. This page draws such a detector from its films, compares one with a published device, and puts it into a sensor that finds the edge of the Earth. [Published bridge](../../examples/thermopile_bridge.py), [horizon sensor](../../examples/horizon_sensor.py), [silicon beside measurements](../../examples/silicon_seebeck.py)

```sh
python examples/silicon_seebeck.py
python examples/thermopile_bridge.py            # --vary for the unstated dimensions
python examples/horizon_sensor.py               # --designs, --checks
```

## Heat and current in films

`electronsim.thermoelectric` solves the temperature and the potential together on a plan view of thin films. Each film conducts heat, stores it and, if it conducts, carries the current I = g(ΔV + ∫S dT). Peltier and Thomson heat follow from the same Seebeck coefficient S, so the energy balance closes to rounding. The surroundings take heat through held frames, a gas or radiation.

```python
from electronsim import thermoelectric as te

n, p = te.polysilicon("n"), te.polysilicon("p")
bar = te.Sheet(te.lines([0, 200e-6], 5e-6), [0, 4e-6])     # grid lines in metres
bar.film(n, 0.7e-6)
bar.hold((0, 0, 0, 4e-6), 300.)                            # box: x0, x1, y0, y1
bar.hold((200e-6, 200e-6, 0, 4e-6), 310.)
bar.terminal("cold", (0, 0, 0, 4e-6), voltage=0.)
bar.terminal("hot", (200e-6, 200e-6, 0, 4e-6))             # open
print(bar.solve().terminals["hot"])                        # voltage, current, resistance, noise in V²/Hz
```

`solve` returns the steady state, the response in time (`times`, `scale`) and the response to modulated heat (`frequencies`). The Johnson noise is that of each piece of conductor at its own temperature.

Limits: the temperature is uniform through the films at each point. Conducting films that share a grid point are in contact, without contact resistance. The conductors are ohmic. Junctions and fields belong to the [device solver](device-simulation.md), which has no thermoelectric term.

## Materials

| Material | Values at 300 K | Origin |
|---|---|---|
| `silicon(donors=, acceptors=)` | Seebeck computed and fitted, see below; resistivity from the standard relation | [NBS SP 400-64](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-64.pdf), Tables 9 and 12 |
| `polysilicon("n")` | −118 µV/K, 9.6 µΩ m, 31.9 W/(m K) | [Zhou et al. 2013](https://doi.org/10.1088/0960-1317/23/6/065026), Table 2 and section 3.2 |
| `polysilicon("p")` | 137 µV/K, 15.9 µΩ m, 33.6 W/(m K) | the same |
| `aluminium()` | −1.8 µV/K, 0.03 µΩ m, 237 W/(m K) | design values in the same paper, Table 1 |
| `oxide()` | 1.25 W/(m K), 1.63 MJ/(m³ K) | [Baltes and Paul 1996](https://sensors.myu-group.co.jp/sm_pdf/SM254.pdf), Table 2; [von Arx et al. 1998](https://sensors.myu-group.co.jp/sm_pdf/SM349.pdf) |
| `nitride()` | 2.3 W/(m K), 2.2 MJ/(m³ K) | values quoted by [Mehmood et al. 2019](https://www.mdpi.com/1424-8220/19/8/1860) and von Arx et al. |
| `nitrogen(T)` | 0.0260 W/(m K) at one atmosphere | [NIST fluid tables](https://webbook.nist.gov/chemistry/fluid/) |

Films differ between processes. For CMOS polysilicon Baltes and Paul measured −111 to −120 µV/K (n), 190 to 330 µV/K (p) and 17 to 28 W/(m K). Published nitride films run from about 1.5 to 5.5 W/(m K). Use the values of your own process where you have them.

The Seebeck coefficient of single-crystal silicon has two parts. The diffusive part is computed from the solver's bands, statistics and ionisation. It is a third to a half below the measurements, because lattice vibrations that flow with the heat drag the carriers along. `phonon_drag` adds this as an empirical term, fitted to the crystals of Geballe and Hull (1955) and three p-type crystals of Ohishi et al. (2015), both read from later papers that replot them.

| Measurement (bulk crystals) | Points | In the fit | RMS deviation | Largest |
|---|---:|---|---:|---:|
| n, 1.7·10¹⁴ to 2.7·10¹⁹ cm⁻³, 200 and 300 K | 16 | yes | 2.6% | −6.7% |
| n, 2.8·10¹⁴ cm⁻³, 136 to 301 K | 9 | yes | 1.5% | −2.7% |
| n, 2.7·10¹⁹ cm⁻³, 220 to 312 K | 4 | yes | 0.9% | 1.4% |
| p, 8.1·10¹⁴ cm⁻³, 144 to 303 K | 12 | yes | 4.9% | −7.0% |
| p, 1.9·10¹⁴ to 1.2·10²⁰ cm⁻³, 300 K | 8 | yes | 13.8% | 24.7% |
| n, 6·10¹⁹ cm⁻³, 300 to 450 K (Sadhu) | 7 | no | 11.6% | −14.3% |
| n, 1.1·10¹⁹ to 1.3·10²⁰ cm⁻³ (Bennett) | 13 | no | 19.4% | 53.7% |
| n, 1.1·10¹⁸ to 6.8·10¹⁹ cm⁻³ (Ohishi) | 3 | no | 13.6% | 20.7% |
| n, 3·10¹⁴ to 9·10¹⁹ cm⁻³ (Brinson) | 8 | no | 22.3% | 47.7% |

The experiments disagree with one another by similar amounts. Films thinner than the path of the vibrations lose the drag: use `drag=False`. The computed part then gives 592 µV/K for a couple of 6·10¹⁸ (p) and 9·10¹⁸ cm⁻³ (n) in 70 nm silicon, [measured at 570 and 590](https://arxiv.org/abs/2207.00535).

The solver's own mobility gives a resistivity within 4% of the standard relation below 10¹⁵ cm⁻³, half of it near 10¹⁸ and 10¹⁹, and 1.5 times it at 10²⁰ for phosphorus. `silicon` therefore takes the standard value at 300 K and only the change with temperature from the solver.

## A published detector

Foote, Jones and Caillat built a strip of silicon nitride 1.5 mm long, 71 µm wide and 0.6 µm thick with eleven thermocouples of Bi-Te and Bi-Sb-Te, and tested it in vacuum. They state the films, their resistivity and their Seebeck coefficients. The example repeats their four measurements on the simulated strip. One number is set: the nitride conductivity, 1.67 W/(m K), so that the electrical responsivity agrees. [Paper](https://dataverse.jpl.nasa.gov/api/access/datafile/28789), [conductance estimates](https://dataverse.jpl.nasa.gov/api/access/datafile/42784)

| Quantity | Simulated | Published |
|---|---:|---:|
| Electrical responsivity, junctions 20 K warm | 2,230 V/W (set) | 2,230 V/W |
| Resistance | 39.2 kΩ | 40 kΩ |
| Couple's Seebeck coefficient from the Joule–Peltier balance | 303 µV/K | 300 µV/K |
| Response time | 104 ms | 99 ms |
| Thermal conductance | 1.50 µW/K | 1.5 µW/K |
| Noise | 25.5 nV/√Hz | 26 to 28 nV/√Hz |
| Absorptivity implied by the infrared responsivity | 0.59 | 0.5 |

The films measured alone give 289 µV/K per couple. The paper's method gives 300 and the simulation of that method 303. The method assigns half of the Joule heat to the junctions, but the warm lines radiate and only 48% arrives. Without radiation the simulated method gives 294.

The absorptivity differs for a similar reason. The paper divides the infrared by the electrical responsivity, as if every absorbed watt reached the junctions. Light warms the whole strip, and what lands near the ends leaves without passing them. In the simulation evenly absorbed heat gives 0.88 of the electrical responsivity.

![The bridge from above, and its temperature under light and under current](../img/thermopile-bridge.png)

The paper does not state the length of the lines (300 µm, read from its drawing), the thickness of the gold link (0.2 µm assumed) or the heat capacities. With 280 to 320 µm, 0.05 to 0.4 µm, a lower film conductivity or less radiation, and the nitride set again each time, the response time stays between 102 and 107 ms and the absorptivity between 0.57 and 0.63. The nitride conductivity itself moves between 1.5 and 2.2 W/(m K), so this device does not measure it.

## A detector for the horizon

`Thermopile` draws a rectangular membrane with an absorber in the middle and couples from one, two or four sides. `figures` gives the responsivity, resistance, noise and time constant.

The detector of the example is a design of this page: a 1 mm membrane of oxide and nitride, a 0.6 mm absorber on an aluminium plate, and 80 couples of 0.7 µm polysilicon. The absorptance of 0.7 is assumed.

| | Sealed in nitrogen | Open to space | Commercial, 0.61 mm, nitrogen |
|---|---:|---:|---:|
| Responsivity (V/W) | 48.8 | 71.4 | 40.7 to 60.3 |
| Resistance (kΩ) | 67.2 | 67.2 | 40 to 80 |
| Noise (nV/√Hz) | 33.4 | 33.4 | 25.6 to 36.2 |
| Time constant (ms) | 8.8 | 12.4 | 18 |
| D* (10⁸ cm √Hz/W) | 0.88 | 1.28 | 0.69 to 1.44 |
| Responsivity against temperature (%/K) | +0.22 | +0.30 | −0.04 |

The last column is the [data sheet of a thermopile of the same size](https://www.lasercomponents.com/fileadmin/user_upload/home/Datasheets/dexter-research/singleelements.pdf), not a model of it. The gas in the first column fills 0.4 mm below the membrane and 1 mm above it, both assumed. The temperature coefficient comes from the polysilicon model and has the wrong sign for the commercial part: supply measured curves of the films before relying on it.

From 8 µm to 2 µm cells the responsivity changes by 0.01% and the time constant by 0.2%.

`--designs` changes one thing at a time. The hot junctions sit 8 µm outside the plate, and about half of the temperature drops across that strip.

| Open to space | V/W | kΩ | ms | NEP (nW/√Hz) |
|---|---:|---:|---:|---:|
| The detector above | 71.4 | 67.2 | 12.4 | 0.467 |
| Insulated plate over the junctions | 83.7 | 75.9 | 8.7 | 0.424 |
| Legs 0.3 µm thick | 141 | 157 | 18.9 | 0.361 |
| Both | 165 | 177 | 16.1 | 0.329 |
| Both, 12 couples a side in place of 20 | 139 | 106 | 22.2 | **0.302** |
| Both, 1.4 mm membrane | 299 | 347 | 36.9 | 0.254 |

On the same membrane the last-but-one row lowers the noise-equivalent power by 35%. Its thermal fluctuations alone would allow 0.025 nW/√Hz.

## Readout

A differential pair of Level-1 transistors reads the detector. As it is, its flicker noise gives 287 nV/√Hz at 1 Hz. Switches that swap the inputs and outputs at 2 kHz move the flicker noise away, and periodic noise analysis gives 34.2 nV/√Hz with a detector that has 33.4 of its own. The switches are ideal apart from their resistance, and charge injection is not included.

## The angle

Three detectors look at space, at the Earth and at the limb between them, each through a 3.5 mm lens with a field of 9.8° and a filter for the carbon dioxide band near 15 µm. The limb reading divided by the difference of the other two gives the angle. The radiance of the limb was measured from rockets [in August](https://ntrs.nasa.gov/api/citations/19680023978/downloads/19680023978.pdf) and [in December 1966](https://ntrs.nasa.gov/api/citations/19690005014/downloads/19690005014.pdf). Above 60 km, where the tables end, it is taken to fall to nothing at 80 km.

![Temperature of the membrane, measured limb radiance and the two errors of the angle](../img/horizon-sensor.png)

From 400 km the Earth puts 1.16 µW on a detector open to space, which gives 83 µV. The limb channel is half lit when its axis is 1.0° above the hard horizon.

| Error of one angle | |
|---|---:|
| Noise in 5 Hz, open to space | 0.012° (42 arcsec) |
| Noise in 5 Hz, sealed in nitrogen | 0.017° (62 arcsec) |
| Season unknown, August / December | −0.034° / +0.045° |

The atmosphere limits this sensor, not its detector. A 5 km change of the limb's height at 700 km altitude moves the horizon by 0.096° here, against the [published ±0.1°](https://ntrs.nasa.gov/api/citations/20040081275/downloads/20040081275.pdf).

A thermopile sensor with the same field flew on the MicroMAS satellite. Its data sheet gives a resolution below 0.25°, and [its users simulated](https://doi.org/10.2514/1.A34010) an error of the nadir direction of 0.18° rms. Those numbers contain mounting, altitude and motion, which this example leaves out, so they are a scale and not a test. The optics here are ideal: no stray light, no emission from the lens or filter, and equal detectors in all three channels.

A thermopile is slow for a scanning sensor. Swept over the limb at one turn a second behind a 1.5° field, this one finds the crossing 3.2° late, with 0.7° of noise.

`Figures.record()` returns the detector as plain numbers for an optical model.
