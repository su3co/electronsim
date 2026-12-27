"""A published thermopile, drawn film by film and measured the way its authors measured it.

The detector is the bismuth-telluride thermopile on a silicon-nitride bridge of
Foote, Jones and Caillat (IEEE Trans. Electron Devices 45, 1896 (1998), type 1
of their arrays): a strip of nitride 1.5 mm long and 71 µm wide held at its two
ends, eleven thermocouples of Bi-Te and Bi-Sb-Te lines, tested in vacuum.

python examples/thermopile_bridge.py            the measurements, beside the published ones
python examples/thermopile_bridge.py --fit      set the nitride's conductivity again from the electrical responsivity
python examples/thermopile_bridge.py --vary     what the dimensions that the paper leaves out do to the result
python examples/thermopile_bridge.py --plot bridge.png
"""
import argparse

import numpy as np

from electronsim import thermoelectric as te

um = 1e-6
BATH = 300.
COUPLES = 11
# Stated in the paper: the bridge, the films, the measured resistivity and Seebeck coefficient of the two materials.
LENGTH, WIDTH, NITRIDE = 1500*um, 71*um, 0.63*um
LINE_WIDTH, LINE_THICKNESS = 3*um, 1*um
P_FILM, N_FILM = (2.2e-5, 153e-6), (1.3e-5, -136e-6)            # Ω m, V/K
LORENZ = 6e-8            # W Ω/K²: the authors' estimate of the films' thermal conductivity over their electrical one, per kelvin
EMISSIVITY = 0.5         # of each face; the authors' radiation estimate and their absorptivity
# Not stated: read from the drawing, or assumed.
LINE = 300*um            # from the frame to the contacts: a fifth of the bridge in the drawing
GOLD = 0.2*um            # the link between the two groups of lines
FILM_CAPACITY = 1.25e6   # J/(m³ K) of both telluride films, three k per atom at the density of the crystals
# The one value set on a measurement (--fit): with it the electrical responsivity comes out as measured.
NITRIDE_CONDUCTIVITY = 1.67

MEASURED = dict(resistance=40e3, seebeck=300e-6, electrical=2230., infrared=1100., time=99e-3, noise=(26e-9, 28e-9), detectivity=1.4e9,
                fill=0.95, pitch=75*um)


def bridge(conductivity=NITRIDE_CONDUCTIVITY, current=None, flux=None, step=(10*um, 1.6*um), emissivity=EMISSIVITY, gold=GOLD, line=LINE, lorenz=LORENZ):
    """The bridge as a sheet: with a current fed through it, or with heat absorbed evenly (W/m²)."""
    rim, pad = 8*um, 4*um
    gap = (WIDTH-COUPLES*LINE_WIDTH)/(COUPLES+1)
    nitride = te.nitride(conductivity)
    p = te.Material("Bi-Sb-Te", lorenz*BATH/P_FILM[0], FILM_CAPACITY, 1/P_FILM[0], P_FILM[1])
    n = te.Material("Bi-Te", lorenz*BATH/N_FILM[0], FILM_CAPACITY, 1/N_FILM[0], N_FILM[1])
    link = te.Material("gold", 315., 2.49e6, 4.1e7, 0.)
    low = [gap+k*(LINE_WIDTH+gap) for k in range(COUPLES)][::-1]          # line 0 at the top
    ends = [-rim, -rim+3*um, 0., line, line+pad, LENGTH-line-pad, LENGTH-line, LENGTH, LENGTH+rim-3*um, LENGTH+rim]
    steps = [1.5*um, 1.5*um, step[0], 2*um, step[0], 2*um, step[0], 1.5*um, 1.5*um]
    x = np.unique(np.concatenate([te.lines(ends[k:k+2], steps[k]) for k in range(9)]).round(12))
    y = te.lines([0., WIDTH]+[v for bottom in low for v in (bottom, bottom+LINE_WIDTH)], step[1])
    s = te.Sheet(x, y, bath=BATH)
    s.film(nitride, NITRIDE)
    for k, bottom in enumerate(low):
        s.film(p if k % 2 == 0 else n, LINE_THICKNESS, (-rim, line+pad, bottom, bottom+LINE_WIDTH))
        s.film(n if k % 2 == 0 else p, LINE_THICKNESS, (LENGTH-line-pad, LENGTH+rim, bottom, bottom+LINE_WIDTH))
    for k in range(0, COUPLES-1, 2):
        hot, cold = (low[k+1], low[k]+LINE_WIDTH), (low[k+2], low[k+1]+LINE_WIDTH)
        s.film(link, gold, (line, line+pad)+hot).film(link, gold, (LENGTH-line-pad, LENGTH-line)+hot)
        s.film(link, gold, (-rim, -rim+3*um)+cold).film(link, gold, (LENGTH+rim-3*um, LENGTH+rim)+cold)
    s.film(link, gold, (line, LENGTH-line, low[-1], low[-1]+LINE_WIDTH))
    s.hold((-rim, 0., 0., WIDTH)).hold((LENGTH, LENGTH+rim, 0., WIDTH))
    s.radiate(2*emissivity, (0., LENGTH, 0., WIDTH))
    s.terminal("minus", (LENGTH+rim, LENGTH+rim, low[0], low[0]+LINE_WIDTH), voltage=0.)
    s.terminal("plus", (-rim, -rim, low[0], low[0]+LINE_WIDTH), **({} if current is None else dict(current=current)))
    if flux:
        s.absorb((0., LENGTH, 0., WIDTH), flux=flux)
    s.probe("junction", line+pad/2, WIDTH/2).probe("middle", LENGTH/2, WIDTH/2)
    return s


def released(solution, times=(0., 1e-7), **settings):
    """The open detector from the temperatures of `solution` on: its voltage at `times` after the heating stops."""
    out = bridge(**settings).solve(times=times, scale=np.zeros(len(times)), initial=solution.temperature, substeps=4 if len(times) > 2 else 1)
    return out.voltage["plus"]


def root(f, a, b, tolerance):
    """Where f crosses zero between a and b (false position with halved weights)."""
    fa, fb = f(a), f(b)
    if fa*fb > 0:
        raise ValueError("no crossing between the two ends")
    for _ in range(40):
        c = b-fb*(b-a)/(fb-fa)
        fc = f(c)
        if abs(fc) < tolerance:
            break
        if fc*fb < 0:
            a, fa = b, fb
        else:
            fa /= 2
        b, fb = c, fc
    return c


def with_current(current, **settings):
    """A current that cools the junctions on the bridge: the voltage across the detector while it flows,
    the voltage right after it stops (positive for a warm bridge), and the solution."""
    solution = bridge(current=-current, **settings).solve()
    return -solution.terminals["plus"]["voltage"], released(solution, **settings)[1], solution


def measure(decay=True, **settings):
    """The paper's four measurements on the simulated detector."""
    out = {}
    dark = bridge(**settings).solve()
    out["resistance"] = dark.terminals["plus"]["resistance"]
    out["noise"] = np.sqrt(dark.terminals["plus"]["noise"])
    # 1. the Seebeck coefficient: the current at which Joule heat and Peltier cooling leave the trace flat, S = V/(2 N T)
    balance = root(lambda i: with_current(i, **settings)[1], 20e-6, 100e-6, 1e-8)
    out["balance_current"] = balance
    out["seebeck"] = with_current(balance, **settings)[0]/(2*COUPLES*BATH)
    # 2. the electrical responsivity: a current that leaves the bridge 20 K warm, the voltage right after over I V/2 - I N S T
    warm = root(lambda i: with_current(i, **settings)[1]/(COUPLES*out["seebeck"])-20., balance, 2.5*balance, 1e-3)
    across, after, solution = with_current(warm, **settings)
    out["warm_current"], out["hottest"] = warm, float(np.nanmax(solution.rise))
    out["electrical"] = after/(warm*across/2-warm*COUPLES*out["seebeck"]*BATH)
    out["conductance"] = COUPLES*out["seebeck"]/out["electrical"]
    # 3. infrared: a small flux absorbed evenly over the bridge
    area = LENGTH*WIDTH
    light = bridge(flux=1e-6/area, **settings).solve()
    out["absorbed"] = light.terminals["plus"]["voltage"]/1e-6
    out["shares"] = {k: light.balance[k]/light.balance["absorbed"] for k in ("fixed", "radiation")}
    out["rise"] = {k: float(light.rise[light.sheet._probes[k]])/1e-6 for k in ("junction", "middle")}
    out["solution"] = light
    # 4. the response time: the decay after the shutter closes, read where it has fallen to 1/e
    if decay:
        times = np.linspace(0., .3, 61)
        trace = released(light, times, **settings)
        trace[0] = light.terminals["plus"]["voltage"]
        out["time"] = float(np.interp(np.exp(-1.), (trace/trace[0])[::-1], times[::-1]))
        out["capacity"] = out["time"]*out["conductance"]
    return out


def fit(**settings):
    """The nitride conductivity at which the electrical responsivity is the measured one."""
    return root(lambda k: measure(decay=False, conductivity=k, **settings)["electrical"]-MEASURED["electrical"], 1.2, 2.6, 2.)


def report(out, conductivity):
    m = MEASURED
    absorptivity = m["infrared"]/(m["fill"]*out["absorbed"])
    johnson = out["noise"]
    rows = [
        ("resistance (kΩ)", out["resistance"]/1e3, m["resistance"]/1e3, "predicted"),
        ("Seebeck coefficient of a couple by the Joule-Peltier balance (µV/K)", out["seebeck"]*1e6, m["seebeck"]*1e6, "predicted; the films give 289"),
        ("electrical responsivity at 20 K (V/W)", out["electrical"], m["electrical"], "set: the nitride conductivity"),
        ("thermal conductance N S / R (µW/K)", out["conductance"]*1e6, 1.5, "follows from the two above"),
        ("response time (ms)", out["time"]*1e3, m["time"]*1e3, "predicted"),
        ("heat capacity, time × conductance (µJ/K)", out["capacity"]*1e6, 0.15, "predicted"),
        ("Johnson noise (nV/√Hz)", johnson*1e9, 27., "predicted; measured 26 to 28"),
        ("absorptivity that the infrared responsivity implies", absorptivity, 0.5, "the paper counts every absorbed watt as junction heat"),
        ("D* (1e9 cm √Hz/W)", m["infrared"]*np.sqrt(LENGTH*m["pitch"])*100/johnson/1e9, m["detectivity"]/1e9, "with the measured responsivity"),
    ]
    print(f"nitride conductivity {conductivity:.2f} W/(m K)")
    print(f"{'':70s}{'simulated':>10s}{'published':>10s}")
    for name, simulated, published, note in rows:
        print(f"{name:70s}{simulated:10.4g}{published:10.4g}   {note}")
    print(f"balance at {out['balance_current']*1e6:.1f} µA; 20 K at {out['warm_current']*1e6:.1f} µA, hottest point {out['hottest']:.1f} K above the frame")
    print(f"per watt absorbed evenly: {out['absorbed']:.0f} V/W, {out['absorbed']/out['electrical']:.3f} of the electrical responsivity;"
          f" junctions {out['rise']['junction']*1e-6:.3f} K/µW, middle {out['rise']['middle']*1e-6:.3f} K/µW;"
          f" {100*out['shares']['fixed']:.0f} % leaves through the ends, {100*out['shares']['radiation']:.0f} % as radiation")


def vary():
    """The unstated dimensions changed one at a time, the nitride set again each time; then the same strip without radiation."""
    for name, change in (("lines 280 µm", dict(line=280*um)), ("lines 320 µm", dict(line=320*um)), ("gold 0.05 µm", dict(gold=0.05*um)), ("gold 0.4 µm", dict(gold=0.4*um)),
                         ("Lorenz number 2.44e-8", dict(lorenz=2.44e-8)), ("emissivity 0.35", dict(emissivity=0.35))):
        k = fit(**change)
        out = measure(conductivity=k, **change)
        print(f"{name:24s} nitride {k:.2f} W/(m K), {out['resistance']/1e3:.1f} kΩ, {out['seebeck']*1e6:.0f} µV/K, {out['time']*1e3:.0f} ms,"
              f" absorptivity {MEASURED['infrared']/(MEASURED['fill']*out['absorbed']):.2f}")
    for emissivity in (EMISSIVITY, 0.):
        out = measure(decay=False, emissivity=emissivity)
        share = COUPLES*(P_FILM[1]-N_FILM[1])*BATH/(out["balance_current"]*out["resistance"])
        print(f"emissivity {emissivity:g} at the same nitride: the balance reads {out['seebeck']*1e6:.0f} µV/K; {100*share:.0f} % of the Joule heat reaches the junctions")


def plot(out, path):
    """The bridge from above, and why light and current do not give the same answer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    ink, soft, colors = "#191919", "#666666", ("#e7e7e7", "#257de0", "#f47230", "#191919")
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.titlelocation": "left", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": soft, "axes.titlecolor": ink,
                         "xtick.color": soft, "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False})
    light = out["solution"]
    s = light.sheet
    warm = bridge(current=-out["warm_current"]).solve()
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.8), height_ratios=(1, 1.7), sharex=True, constrained_layout=True)
    names = ["nitride", "Bi-Sb-Te", "Bi-Te", "gold"]
    kind = np.zeros(s.shape)
    for material in s.materials:
        kind[s.thickness(material) > 0] = names.index(material.name)
    ax[0].pcolormesh(s.x/um, s.y/um, kind, cmap=ListedColormap(colors), vmin=-.5, vmax=3.5, rasterized=True)
    ax[0].set(ylabel="across (µm)")
    ax[0].set_title("The bridge from above, drawn wider than it is", pad=22)
    ax[0].legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)], ncols=4, frameon=False, loc="lower left", bbox_to_anchor=(-.01, .97), labelcolor=ink, handlelength=1, borderaxespad=.2)
    row = int(np.argmin(abs(s.y-WIDTH/2)))
    ax[1].axvspan(LINE/um, (LINE+4*um)/um, color="#c2c2c2", lw=0); ax[1].axvspan((LENGTH-LINE-4*um)/um, (LENGTH-LINE)/um, color="#c2c2c2", lw=0)
    # each to the temperature of the junctions, which is what the voltage reads
    for solution, color, label in ((light, colors[1], "heat absorbed evenly, as from a scene"), (warm, colors[2], "heat of a current through the lines, as in the electrical test")):
        ax[1].plot(s.x/um, solution.rise[row]/solution.rise[row][int(np.argmin(abs(s.x-LINE-2*um)))], color=color, lw=2, label=label)
    ax[1].set(xlabel="along the bridge (µm)", ylabel="temperature rise over\nthat of the junctions", ylim=(0, None), title="Temperature along the middle (grey: the junctions)")
    ax[1].grid(color="#e7e7e7", lw=.6)
    ax[1].legend(frameon=False, labelcolor=ink, loc="lower center")
    fig.savefig(path, dpi=200)
    print("wrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--vary", action="store_true")
    parser.add_argument("--plot")
    args = parser.parse_args()
    if args.vary:
        vary()
        raise SystemExit
    conductivity = fit() if args.fit else NITRIDE_CONDUCTIVITY
    result = measure(conductivity=conductivity)
    report(result, conductivity)
    if args.plot:
        plot(result, args.plot)
