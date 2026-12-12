"""A MOSFET from room temperature to 0.1 K: the transfer curve of the device
itself, solved in cross-section.

    python examples/cryo_mosfet.py

The current below threshold falls far under the smallest double when cold
(its logarithm is still exact), and the swing follows the temperature until
the band tails stop it: with tails 3.5 meV wide it stays near 9 mV per decade
below about 40 K, as measured transistors do.
"""

import time

import numpy as np

from electronsim import device

GATE = np.linspace(0.0, 1.2, 61)
CASES = [(300.0, 0.0), (77.0, 0.0), (4.2, 0.0), (300.0, 3.5e-3), (77.0, 3.5e-3), (4.2, 3.5e-3), (1.0, 3.5e-3), (0.1, 3.5e-3)]


def curve(temperature, tail_width):
    """The drain current of the default 250 nm n-channel transistor (1 um
    wide) against its gate voltage, at 50 mV on the drain."""
    return device.mosfet(temperature, [{"drain": 0.05}] + device.sweep("gate", GATE), physics={"tail_width": tail_width})


def run():
    rows = []
    for temperature, tail in CASES:
        start = time.perf_counter()
        r = curve(temperature, tail)
        rows.append(dict(temperature=temperature, tail=tail, off=float(r.log10_current("drain")[1]), swing=r.swing(), on=float(r.current("drain")[-1]), seconds=time.perf_counter() - start, result=r))
    return rows


if __name__ == "__main__":
    print("    T (K)  tail (meV)  log10 Id(0 V)  swing (mV/dec)  Id(1.2 V) (uA/um)  time (s)")
    for row in run():
        print(f"{row['temperature']:9.1f}  {row['tail'] * 1e3:10.1f}  {row['off']:13.1f}  {row['swing']:14.2f}  {row['on'] * 1e6:17.2f}  {row['seconds']:8.2f}")
