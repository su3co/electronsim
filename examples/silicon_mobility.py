"""The low-field mobility of silicon beside measurements.

Bulk: the resistivity at 300 K from 1e14 to 1e20 dopants per cm³, its change
from 74 to 500 K, and metallic silicon at 1.5 K. Inversion layers: electrons
at 300 K on three substrate dopings. The sources are in
data/silicon-mobility.json. No constant of the solver was fitted to them.

python examples/silicon_mobility.py
"""
import json
from pathlib import Path

import numpy as np

from electronsim import _core, device, thermoelectric as te

DATA = json.loads((Path(__file__).parent/"data/silicon-mobility.json").read_text())
DOPANT = {"n": "donors", "p": "acceptors"}


def resistivity(carrier, density, kelvin):
    """Ohm cm at rising temperatures."""
    raw = json.loads(_core.thermoelectric_silicon(json.dumps({DOPANT[carrier]: density, "temperature": list(kelvin)})))
    return 100/np.array(raw["electrical"])


def rms(ratio):
    return 100*np.sqrt(np.mean(np.log(ratio)**2))


def room():
    print("300 K, resistivity over the standard relation (NBS SP 400-64)")
    for density in 10.**np.arange(14, 20.6, .5):
        n, p = (resistivity(c, density, [300.])[0]/te.silicon_resistivity(density, c)/100 for c in "np")
        print(f"  {density:.1e} cm⁻³   n {n:.2f}   p {p:.2f}")


def temperature():
    bands = (("below 150 K", 0, 150), ("150 to 250 K", 150, 250), ("above 250 K", 250, 1e3))
    print("\nresistivity over the measured one, mean in each range of temperature\n"+" "*18+"points"+"".join(f"{b[0]:>14s}" for b in bands))
    every = []
    for carrier in "np":
        for density, points in DATA[carrier]["points"].items():
            kelvin, measured = np.array(points).T
            level, back = np.unique(kelvin, return_inverse=True)
            ratio = resistivity(carrier, float(density), level)[back]/measured
            every += [(float(density), t, r) for t, r in zip(kelvin, ratio)]
            means = [ratio[(kelvin >= a) & (kelvin < b)] for _, a, b in bands]
            print(f"  {carrier} {float(density):.1e} cm⁻³{len(kelvin):8d}"+"".join(f"{np.exp(np.log(m).mean()):14.2f}" if len(m) else f"{'':>14s}" for m in means))
    every = np.array(every)
    for name, use in (("up to 1e17 cm⁻³", every[:, 0] < 1e17), ("above 1e17 cm⁻³", every[:, 0] > 1e17)):
        rows = [every[use & (every[:, 1] >= a) & (every[:, 1] < b), 2] for _, a, b in bands]
        print(f"  rms, {name:16s}"+"".join(f"{rms(r):13.1f}%" for r in rows)+f"   all {rms(every[use, 2]):.1f}%")


def metal():
    print("\n1.5 K, phosphorus, mΩ cm")
    for density, measured in DATA["metal"]["points"]:
        print(f"  {density:.1e} cm⁻³   measured {1e3*measured:.2f}   calculated {1e3*resistivity('n', density, [1.5])[0]:.2f}")


def inversion():
    print("\n300 K, electrons in an inversion layer, calculated over measured mobility")
    for name, gates in (("2e16", np.arange(-.1, 3.701, .05)), ("3e17", np.arange(.3, 3.801, .05)), ("2.4e18", np.arange(1.2, 2.801, .025))):
        doping = float(name)
        depth = max(4e-5, 3*np.sqrt(2*11.7*8.854e-14/(1.602e-19*doping)))
        run = device.mosfet(300., device.sweep("gate", gates, drain=.01), gate_length=20e-4, oxide_thickness=5e-7, substrate_doping=doping, depth=depth)
        field, mobility = run.effective_field()/1e3, run.effective_mobility()
        order = np.argsort(field)
        e, measured = np.array(DATA["inversion"]["points"][name]).T
        ratio = np.exp(np.interp(np.log(e), np.log(field[order]), np.log(mobility[order])))/measured
        print(f"  {name:>6s} cm⁻³   rms {100*np.sqrt(np.mean((ratio-1)**2)):4.1f}%   "+"   ".join(f"{e[k]:.0f} kV/cm {ratio[k]:.2f}" for k in np.unique(np.linspace(0, len(e)-1, 5).round().astype(int))))


if __name__ == "__main__":
    room()
    temperature()
    metal()
    inversion()
