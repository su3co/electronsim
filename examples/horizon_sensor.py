"""An Earth horizon sensor from the films of its thermopile to the error of its angle.

A static sensor of the kind flown on small satellites: three thermopiles, each
behind a lens that gives it a field of about ten degrees, look at space, at the
Earth and at the limb between them in the 15 µm band of carbon dioxide. The
limb reading, between the other two, tells how far the horizon has moved.

python examples/horizon_sensor.py                 the detector, the readout and the angle error
python examples/horizon_sensor.py --designs       other detectors for the same sensor
python examples/horizon_sensor.py --checks         the grid, and the published effect of the limb's height
python examples/horizon_sensor.py --plot horizon.png
"""
import argparse

import numpy as np

from electronsim import Circuit, thermoelectric as te
from electronsim.thermopile import Thermopile, crossing

um = 1e-6
EARTH, ALTITUDE = 6371e3, 400e3          # m
# Limb radiance measured from rockets in the band 615 to 715 1/cm (14.0 to 16.3 µm), W/(m² sr), against tangent
# height in km: averages near 58° N in August and 57° N in December 1966 (NASA TN D-4741 Table IV, TN D-4905 Table II).
HEIGHT = np.arange(10., 61., 5.)
LIMB = dict(summer=np.array([5.91, 5.97, 5.92, 5.62, 4.96, 4.02, 2.92, 1.90, 1.10, 0.57, 0.26]),
            winter=np.array([4.51, 4.46, 4.15, 3.80, 3.19, 2.36, 1.72, 1.15, 0.70, 0.51, 0.35]))
DARK = 80.                               # km: where the radiance is taken to have fallen to nothing (the tables end at 60 km)
# The sensor: the field of one fine channel of the flown unit; lens and filter are design choices.
FIELD = np.radians(9.8)                  # full width at half maximum
APERTURE = 3.5e-3                        # m, lens diameter
TRANSMISSION = 0.7                       # lens and band filter together
ABSORPTANCE = 0.7                        # of the oxide and nitride absorber in the band
BANDWIDTH = 5.                           # Hz, noise bandwidth of a reading
GAS = (400*um, 1e-3)                     # m: nitrogen below the membrane (the etched wafer) and above it (the cap)
FLOWN = dict(field="about 10°", resolution="< 0.25°", accuracy="0.18° rms (simulated by its users)", limb="±0.1° for ±5 km of limb height at 700 km")
CARD = ".model nch nmos(level=1 capmod=1 nlev=3 vto=.65 kp=100u gamma=.45 phi=.75 lambda=.035 tox=7n cgso=1e-10 cgdo=1e-10 kf=2e-26 af=1)"


def detector(sealed=True, bath=300., couples=20, width=8*um, thickness=0.7*um, membrane=1000*um, absorber=600*um, clear=8*um, cell=8*um, over=False):
    """A thermopile of n and p polysilicon on an oxide and nitride membrane, its absorber over an aluminium plate.
    The hot straps end `clear` before the plate, which would short them; with `over` an insulated plate covers them."""
    table = [bath-20., bath, bath+20.]
    n, p, metal = te.polysilicon("n", table), te.polysilicon("p", table), te.aluminium(table)
    strap = 8*um
    plate = te.Material("insulated plate", metal.conductivity, metal.capacity, temperature=table) if over else metal
    return Thermopile(membrane=(membrane, membrane), absorber=(absorber, absorber), films=[(te.oxide(), 0.6*um), (te.nitride(), 0.3*um)],
                      a=(n, thickness, width), b=(p, thickness, width), strap=(metal, 0.5*um), couples=couples, sides=4, gap=4*um,
                      leg_length=(membrane-absorber)/2+(clear if over else -strap-clear), strap_length=strap, absorber_films=[(plate, 0.5*um)],
                      emissivity=1.0, exchange=float(te.nitrogen(bath))*(1/GAS[0]+1/GAS[1]) if sealed else 0., bath=bath, cell=cell)


def radiance(height, season):
    """The limb radiance at a tangent height in km: the lowest measured value below the tables, a straight fall to nothing above them."""
    if season == "mean":
        return .5*(radiance(height, "summer")+radiance(height, "winter"))
    return np.interp(height, np.append(HEIGHT, DARK), np.append(LIMB[season], 0.), left=LIMB[season][0], right=0.)


def seen(boresight, season, field=FIELD, points=241):
    """The radiance averaged over a Gaussian field whose axis lies `boresight` radians from nadir, in W/(m² sr),
    and the solid angle of the field in sr."""
    sigma = field/np.sqrt(8*np.log(2))
    u = np.linspace(-3*sigma, 3*sigma, points)
    weight = np.exp(-(u[:, None]**2+u[None, :]**2)/(2*sigma**2))
    out = []
    for b in np.atleast_1d(boresight):
        nadir = np.arccos(np.clip(np.cos(b+u[:, None])*np.cos(u[None, :]), -1., 1.))
        height = ((EARTH+ALTITUDE)*np.sin(nadir)-EARTH)/1e3
        height[nadir > np.pi/2] = np.inf
        out.append(np.sum(weight*radiance(height, season))/weight.sum())
    return np.array(out), 2*np.pi*sigma**2


def readout(resistance, chop=2e3, steps=256):
    """The input noise in V/√Hz at 1 Hz of a chopped differential pair that reads a source of `resistance`,
    the source's own noise at 300 K included, and the same without chopping."""
    half, load = .5/chop, 10e3
    core = f"""{CARD}
.temp 26.85
Vdd vdd 0 3.3
Vcm cm 0 1.2
Vs s cm dc 0 ac 1
Rs s in {resistance}
M1 d1 a t 0 nch w=100u l=1u
M2 d2 b t 0 nch w=100u l=1u
It t 0 200u
R1 vdd d1 {load}
R2 vdd d2 {load}
Eout out 0 op on 1
C1 op on {1/(2*np.pi*200.*2*load)}
"""
    plain = Circuit(core+"Va a in 0\nVb b cm 0\nVp op d2 0\nVn on d1 0\n").noise("out", "vs", "dec", 10, .1, 1e3)
    edge = half/200
    chopped = Circuit(core+f"""Vc1 c1 0 pulse(0 1 0 {edge} {edge} {half-edge} {2*half})
Vc2 c2 0 pulse(1 0 0 {edge} {edge} {half-edge} {2*half})
S1 in a c1 0 sw
S2 cm b c1 0 sw
S3 in b c2 0 sw
S4 cm a c2 0 sw
S5 d2 op c1 0 sw
S6 d1 on c1 0 sw
S7 d1 op c2 0 sw
S8 d2 on c2 0 sw
.model sw sw(ron=100 roff=1e12 vt=.5 vh=0)
.pss {2*half} steps={steps}
""").pnoise("out", "vs", "dec", 10, .1, 1e3)
    at = lambda result: float(np.sqrt(np.interp(1., result.frequency, result["inoise"])))
    return at(chopped), at(plain)


def angles(figures, noise, bandwidth=BANDWIDTH):
    """From a detector's figures and the noise of a channel (V/√Hz): the signals, the slope and the angle errors."""
    horizon = np.arcsin(EARTH/(EARTH+ALTITUDE))
    boresight = horizon+np.radians(np.linspace(-9., 11., 201))
    solid = seen(boresight[:1], "mean")[1]
    watts = TRANSMISSION*np.pi*APERTURE**2/4*solid
    share = {season: seen(boresight, season)[0]/radiance(0., season) for season in ("summer", "winter", "mean")}
    earth = {season: figures.responsivity*watts*radiance(0., season) for season in share}        # volts of the Earth channel
    k = int(np.argmin(abs(share["mean"]-.5)))
    slope = np.gradient(share["mean"], boresight)[k]
    # the limb reading between the two references: x = (limb - space)/(earth - space), each with its own noise
    rms = noise*np.sqrt(bandwidth)*np.sqrt(1.5)/earth["mean"]
    found = {season: np.interp(share[season][k], share["mean"][::-1], boresight[::-1])-boresight[k] for season in ("summer", "winter")}
    return dict(boresight=boresight, share=share, earth=earth, at=boresight[k], horizon=horizon, slope=slope, power=watts*radiance(0., "mean"),
                noise_angle=rms/abs(slope), season=found)


def describe(name, f):
    print(f"{name:34s} {f.responsivity:7.1f} V/W {f.resistance/1e3:7.1f} kΩ {f.noise*1e9:6.1f} nV/√Hz {f.time_constant*1e3:6.1f} ms"
          f"  NEP {f.nep*1e9:6.3f} nW/√Hz  D* {f.detectivity*100/1e8:5.2f}e8 cm√Hz/W")


def draw(solution, a, path):
    """The membrane's temperature, the measured limb, and the two errors of the angle against where the limb channel points."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    ink, soft, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": soft, "axes.titlecolor": ink,
                         "xtick.color": soft, "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": .6})
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3), width_ratios=(1.12, 1, 1), constrained_layout=True)
    s = solution.sheet
    heat = LinearSegmentedColormap.from_list("heat", ("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"))
    ax[0].grid(False)
    image = ax[0].pcolormesh(s.x*1e3, s.y*1e3, solution.rise/np.nanmax(solution.rise), cmap=heat, shading="gouraud", rasterized=True)
    ax[0].set(aspect="equal", xlabel="mm", ylabel="mm", title="Temperature rise, relative to the highest")
    fig.colorbar(image, ax=ax[0], shrink=.85).outline.set_visible(False)
    for season, color, label in (("summer", blue, "August, 58° N"), ("winter", orange, "December, 57° N")):
        ax[1].plot(HEIGHT, LIMB[season], "o-", color=color, lw=2, ms=5, mec="white", mew=1, label=label)
    ax[1].set(xlabel="tangent height (km)", ylabel="W/(m² sr) from 14.0 to 16.3 µm", ylim=(0, 6.6), title="Measured radiance of the limb")
    ax[1].legend(frameon=False, labelcolor=ink)
    above = np.degrees(a["boresight"]-a["horizon"])
    use = abs(above-np.degrees(a["at"]-a["horizon"])) <= 6
    slope = abs(np.gradient(a["share"]["mean"], a["boresight"]))
    season = .5*np.degrees(abs(a["share"]["summer"]-a["share"]["winter"])/slope)
    noise = np.degrees(a["noise_angle"])*abs(a["slope"])/slope*np.sqrt((1+a["share"]["mean"]**2+(1-a["share"]["mean"])**2)/1.5)
    ax[2].plot(above[use], season[use], color=blue, lw=2, label="season unknown (half the difference)")
    ax[2].plot(above[use], noise[use], color=orange, lw=2, label=f"noise in {BANDWIDTH:g} Hz")
    ax[2].set(xlabel="axis of the limb channel from the hard horizon (°)", ylabel="error of the angle (°)", ylim=(0, None), title="What limits the angle")
    ax[2].legend(frameon=False, labelcolor=ink)
    fig.savefig(path, dpi=200)
    print("wrote", path)


def main(plot=None):
    print("the detector, per watt falling on its absorber")
    figures = {name: detector(sealed).figures(absorptance=ABSORPTANCE) for name, sealed in (("sealed in nitrogen", True), ("open to space", False))}
    for name, f in figures.items():
        describe(name, f)
    print(f"{'a commercial 0.61 mm thermopile':34s}    40.7 to 60.3 V/W, 40 to 80 kΩ, 25.6 to 36.2 nV/√Hz, 18 ms, D* 0.69 to 1.44e8 (its data sheet; nitrogen)")
    f = figures["sealed in nitrogen"]
    chopped, plain = readout(f.resistance)
    print(f"readout at 1 Hz with a source of {f.resistance/1e3:.0f} kΩ: {plain*1e9:.0f} nV/√Hz as it is, {chopped*1e9:.1f} nV/√Hz chopped at 2 kHz;"
          f" the detector alone {f.noise*1e9:.1f}")
    out = {}
    for name, f in figures.items():
        noise = np.hypot(f.noise, np.sqrt(max(chopped**2-4*te.BOLTZMANN*300.*figures['sealed in nitrogen'].resistance, 0.)))
        out[name] = a = angles(f, noise)
        print(f"{name}: {a['power']*1e6:.2f} µW from the Earth gives {a['earth']['mean']*1e6:.1f} µV; the limb channel is half lit {np.degrees(a['at']-a['horizon']):+.2f}° from the hard horizon"
              f" and changes by {abs(a['slope'])*np.radians(1)*100:.1f} % of that per degree")
        print(f"   noise in {BANDWIDTH:g} Hz: {np.degrees(a['noise_angle'])*3600:.1f} arcsec ({np.degrees(a['noise_angle']):.4f}°);"
              f" summer limb read with the mean curve {np.degrees(a['season']['summer']):+.3f}°, winter {np.degrees(a['season']['winter']):+.3f}°")
    print("the flown sensor: field", FLOWN["field"], "resolution", FLOWN["resolution"], "accuracy", FLOWN["accuracy"], "; published limb effect", FLOWN["limb"])
    # the temperature of the sensor: the same detector 20 K colder and warmer
    cold, warm = (detector(True, bath).figures(absorptance=ABSORPTANCE, frequencies=()) for bath in (280., 320.))
    f = figures["sealed in nitrogen"]
    print(f"sealed, 280 to 320 K: responsivity {100*(warm.responsivity-cold.responsivity)/(40*f.responsivity):+.3f} %/K, resistance {100*(warm.resistance-cold.resistance)/(40*f.resistance):+.3f} %/K")
    cold, warm = (detector(False, bath).figures(absorptance=ABSORPTANCE, frequencies=()) for bath in (280., 320.))
    f = figures["open to space"]
    print(f"open,   280 to 320 K: responsivity {100*(warm.responsivity-cold.responsivity)/(40*f.responsivity):+.3f} %/K, resistance {100*(warm.resistance-cold.resistance)/(40*f.resistance):+.3f} %/K")
    # a scanning head with the same detector behind a 1.5° field, sweeping the limb at one turn a second
    f = figures["open to space"]
    narrow = np.radians(1.5)
    sweep = out["open to space"]["horizon"]+np.radians(np.linspace(6., -6., 241))[::-1]
    level, solid = seen(sweep, "mean", narrow)
    scene = TRANSMISSION*np.pi*APERTURE**2/4*solid*level[::-1]
    c = crossing(np.arange(sweep.size)*(sweep[1]-sweep[0]), scene, 2*np.pi, f.responsivity, f.time_constant, np.hypot(f.noise, 5e-9), 1/(4*f.time_constant))
    print(f"scanning at one turn a second with a 1.5° field: the crossing is found {np.degrees(c['lag']):.2f}° late (rate × time constant {np.degrees(2*np.pi*f.time_constant):.2f}°),"
          f" noise {np.degrees(c['noise_angle']):.3f}°")
    if plot:
        draw(figures["open to space"].solution, out["open to space"], plot)
    return figures, out


def designs():
    """Other detectors for the same sensor, open to space: what each change does to the angle noise."""
    print("open to space, noise of the angle in 5 Hz with a 5 nV/√Hz readout")
    for name, settings in (("the detector above", {}), ("12 couples a side", dict(couples=12)), ("24 couples a side", dict(couples=24)),
                           ("legs 4 µm wide", dict(width=4*um)), ("legs 0.3 µm thick", dict(thickness=0.3*um)), ("membrane 1.4 mm", dict(membrane=1400*um)),
                           ("straps 4 µm from the plate", dict(clear=4*um)), ("plate over the junctions", dict(over=True)),
                           ("plate over, 0.3 µm legs", dict(over=True, thickness=0.3*um)), ("plate over, 0.3 µm legs, 12 couples", dict(over=True, thickness=0.3*um, couples=12)),
                           ("plate over, 0.3 µm legs, 1.4 mm", dict(over=True, thickness=0.3*um, membrane=1400*um))):
        f = detector(False, **settings).figures(absorptance=ABSORPTANCE)
        a = angles(f, np.hypot(f.noise, 5e-9))
        describe(name, f)
        print(f"{'':34s} angle noise {np.degrees(a['noise_angle'])*3600:6.1f} arcsec; conductance {f.conductance*1e6:.1f} µW/K; fluctuation limit {f.fluctuation_nep*1e9:.3f} nW/√Hz")


def checks():
    for cell in (8*um, 4*um, 2*um):
        f = detector(False, cell=cell).figures(absorptance=ABSORPTANCE)
        print(f"cells of {cell/um:g} µm: {f.responsivity:.3f} V/W, {f.resistance/1e3:.3f} kΩ, {f.time_constant*1e3:.3f} ms", flush=True)
    edge = [np.degrees(np.arcsin((EARTH+height)/(EARTH+700e3))) for height in (40e3, 45e3)]
    print(f"5 km of limb height from 700 km: {edge[1]-edge[0]:.3f}° (published: about 0.1°)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--designs", action="store_true")
    parser.add_argument("--checks", action="store_true")
    parser.add_argument("--plot")
    args = parser.parse_args()
    designs() if args.designs else checks() if args.checks else main(args.plot)
