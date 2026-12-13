"""Compare the SG13G2 low-voltage transistors with the kit's IC-CAP measurements.

    python examples/cryo_recenter.py --pdk DIR
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from electronsim import Circuit
from electronsim.mdm import measurements


def psp_current(pdk, library, measurement, curve):
    """Simulate the recorded biases, including measured junction areas and perimeters."""
    v = curve["volts"]
    axis = 1 if np.ptp(v[:, 1]) else 0
    sweep = v[:, axis]
    terminals = ("d", "g", "s", "b")
    instance = " ".join(f"{k}={val:.15g}" for k, val in measurement.instance.items())
    model = pdk/"libs.tech/ngspice/models/cornerMOSlv.lib"
    body = (f'.lib "{model}" mos_tt\n.temp {measurement.temperature-273.15:.12g}\n'
            f'Xd d g s b sg13_lv_{measurement.polarity}mos {instance}\n')

    def circuit(row):
        sources = "".join(f"V{n} {n} 0 {x:.15g}\n" for n, x in zip(terminals, row))
        return Circuit(body + sources, osdi=[str(library)])

    # The kit's ordinary DC files have linear sweeps. Keep arbitrary recorded
    # lists exact if a later measurement uses them.
    if len(sweep)>1 and np.allclose(np.diff(sweep), (sweep[-1]-sweep[0])/(len(sweep)-1), rtol=1e-9, atol=1e-13):
        result = circuit(v[0]).dc("v"+terminals[axis], sweep[0], sweep[-1], (sweep[-1]-sweep[0])/(len(sweep)-1))
        np.testing.assert_allclose(result.sweep, sweep, atol=1e-12, rtol=1e-10)
        return -result["i(vd)"]
    return np.array([-circuit(row).op()["i(vd)"] for row in v])


def errors(curve, predicted, width_um):
    """Accumulate squared strong fractional and weak log errors with their counts."""
    measured = curve["id"]
    v = curve["volts"]
    # Instrument offsets and gate/junction leakage can dominate near zero.
    # Apply the floor and sign check to measurements only.
    usable = (abs(measured) >= 1e-11) & (measured*(v[:, 0]-v[:, 2]) > 0)
    strong = usable & (abs(measured) > 1e-7*width_um)
    weak = usable & ~strong
    sign_error = weak & (predicted*measured <= 0)
    valid_log = weak & ~sign_error
    log_error = np.log10(abs(predicted[valid_log])) - np.log10(abs(measured[valid_log]))
    return np.array([np.sum((predicted[strong]/measured[strong]-1)**2), strong.sum(),
                     log_error@log_error, valid_log.sum(), sign_error.sum(), (~usable).sum()])


def baseline(pdk):
    library = pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    if not library.is_file():
        print("Skipping PSP comparison. The kit needs libs.tech/ngspice/osdi/psp103.osdi.")
        return
    totals = defaultdict(lambda: np.zeros(6))
    for pol in ("n", "p"):
        for m in measurements(pdk, pol):
            t = round(m.temperature)
            if t not in (233, 300, 398):
                continue
            kind = "transfer" if "~dc_idvg~" in m.path.name else "output"
            for curve in m.curves:
                predicted = psp_current(pdk, library, m, curve)
                totals[pol, t, m.width_um, m.length_um, kind] += errors(curve, predicted, m.width_um)
    print("MOS K W_um L_um sweep   strong_RMS  Nstrong  weak_RMS_dec  Nweak  wrong_sign  excluded")
    combined = defaultdict(lambda: np.zeros(6))
    def report(key, values):
        sq, ns, log_sq, nw, wrong, excluded = values
        print(*key, f"{np.sqrt(sq/ns):.3%}" if ns else "n/a", int(ns),
              f"{np.sqrt(log_sq/nw):.4f}" if nw else "n/a", int(nw), int(wrong), int(excluded))
    for (pol,t,w,l,kind), values in sorted(totals.items()):
        report((pol,t,f"{w:g}",f"{l:g}",kind), values)
        combined[pol,t,kind] += values
    for key, values in sorted(combined.items()):
        report((*key[:2], "all", "all", key[2]), values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdk", type=Path, required=True, help="the ihp-sg13g2 kit folder")
    args = parser.parse_args()
    pdk = args.pdk.resolve()
    if (pdk/"libs.doc/meas/MOS").is_dir():
        baseline(pdk)
    else:
        print("Skipping SG13G2 comparison. The kit's MOS measurements are absent.")
