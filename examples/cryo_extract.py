"""Extract one geometry-specific compact card from DC and C-V at three temperatures.

Run as python examples/cryo_extract.py OUTPUT_DIR. The three files are JSON
cards accepted by electronsim.device.evaluate_ekv. Overwrites those cards.
With --check, OUTPUT_DIR holds the cards: each is compared with its device on
bias curves that the fit did not use.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from electronsim import device


def curves_for(kind):
    run = device.soi if kind == "soi" else device.mosfet
    geometry = {} if kind == "soi" else {"polarity": kind}
    sign = -1 if kind == "p" else 1
    curves = []
    for t in (300., 77., 4.2):
        for vd in (0.01, 0.05, 0.5):
            gates = np.linspace(-0.6 if t == 300 else 0., 1.2, 81)
            def transfer(v):
                return run(t, device.sweep("gate", sign*v, drain=sign*vd), **geometry)
            pilot = transfer(gates)
            # A 15 mV step spans many decades at 4 K. Resolve both sides
            # of threshold with a new solve at each interpolated gate voltage.
            log_id = pilot.log10_current("drain")
            finite = np.isfinite(log_id)
            extra = np.interp(np.linspace(-15.1, -5., 51), log_id[finite], gates[finite])
            gates = np.unique(np.r_[gates, extra])
            curves.append(transfer(gates).extraction_curve())
        for vg in (0.35, 0.55, 0.8, 1.2):
            output = run(t, device.sweep("drain", sign*np.linspace(.01, .8, 17), gate=sign*vg), **geometry)
            curves.append(output.extraction_curve())
        cv = run(t, device.sweep("gate", sign*np.linspace(-.4, 1.2, 21)), controls={"capacitance": True}, **geometry)
        curves.append(cv.extraction_curve(current=False, capacitance=True))
    return curves


def errors(curves, fit):
    for t in sorted({c["temperature"] for c in curves}, reverse=True):
        residuals = [r for r in fit["residuals"] if curves[r["curve"]]["temperature"] == t]
        def values(quantity):
            return np.array([r["residual"] for r in residuals if r["quantity"] == quantity])
        gm = []
        for curve in curves:
            if curve["temperature"] != t or "id" not in curve:
                continue
            volts = np.asarray(curve["volts"])
            if np.ptp(volts[:, 0]) != 0:
                continue
            # Use the interval gm divided by the mean current, as in Result.figures().
            use = np.abs(curve["id"]) >= 1e-15
            use = use[:-1] & use[1:] & (np.diff(volts[:, 1]) != 0) & (np.diff(curve["id"]) != 0)
            model = device.evaluate_ekv(fit["card"], t, volts)
            d_model = np.diff([p["ln_abs_id"] for p in model])[use]
            current = np.abs(curve["id"])
            d_ref = np.log(current[1:][use]/current[:-1][use])
            gm.extend(np.tanh(d_model/2)/np.tanh(d_ref/2)-1)
        weak, strong, cv = (values(k) for k in ("weak_current", "strong_current", "gate_capacitance"))
        rms = lambda v: np.sqrt(np.mean(np.square(v)))
        print(f"{t:5.1f} K   {rms(strong):8.2%}   {rms(weak):8.3f}   {max(abs(weak)):8.3f}   "
              f"{rms(gm):8.2%}   {max(np.abs(gm)):8.2%}   {rms(cv):8.2%}")


def check(kind, card):
    """Relative errors above 1e-7 A/um on curves between the fitted ones."""
    run = device.soi if kind == "soi" else device.mosfet
    geometry = {} if kind == "soi" else {"polarity": kind}
    sign = -1 if kind == "p" else 1
    for t in (300., 77., 4.2):
        sweeps = [device.sweep("gate", sign*np.linspace(.3, 1.2, 37), drain=sign*vd) for vd in (.2, .8)]
        sweeps += [device.sweep("drain", sign*np.linspace(.01, .8, 17), gate=sign*vg) for vg in (.4, .5, .7, 1.)]
        curves = [run(t, sweep, **geometry).extraction_curve() for sweep in sweeps]
        volts, current = np.vstack([c["volts"] for c in curves]), np.concatenate([c["id"] for c in curves])
        strong = np.abs(current) > 1e-7
        volts, current = volts[strong], current[strong]
        error = np.array([p["id"] for p in device.evaluate_ekv(card, t, volts)])/current-1
        worst, near = np.argmax(np.abs(error)), np.abs(current) < 1e-5
        rms = lambda e: np.sqrt(np.mean(e**2))
        print(f"{t:5.1f} K   {rms(error[near]):8.2%}   {rms(error[~near]):8.2%}   {error[worst]:+8.2%} at "
              f"{abs(volts[worst, 1]):.3f} V gate and {abs(volts[worst, 0]):.2f} V drain", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--check", action="store_true", help="compare the cards in OUTPUT_DIR with curves that were not fitted")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for kind, filename in [("n", "bulk-n.json"), ("p", "bulk-p.json"), ("soi", "soi-n.json")]:
        if args.check:
            print(filename, "   RMS from 0.1 to 10 uA/um   RMS above   largest")
            check(kind, json.loads((args.output_dir/filename).read_text()))
            continue
        curves = curves_for(kind)
        fit = device.extract_ekv(curves, length_um=0.25, fit_gm_over_id=True, initial={"polarity": "p" if kind == "p" else "n"})
        if not fit["converged"]:
            raise RuntimeError(fit["termination"])
        run = device.soi if kind == "soi" else device.mosfet
        sign = -1 if kind == "p" else 1
        geometry = {} if kind == "soi" else {"polarity": kind}
        for t in (300., 77., 4.2):
            for vg in (.45, .65, .95):
                bias = device.sweep("drain", sign*np.linspace(.05, 1.2, 24), gate=sign*vg)
                curves.append(run(t, bias, **geometry).extraction_curve())
        fit = device.extract_ekv(curves, length_um=.25, fit_gm_over_id=True, fit_gds=True, weak_scale=.12 if kind == "n" else .3, initial=fit["card"])
        if not fit["converged"]:
            raise RuntimeError(fit["termination"])
        (args.output_dir/filename).write_text(json.dumps(fit["card"], indent=2)+"\n")
        print(filename, "   strong RMS   weak RMS   weak max   gm/Id RMS   gm/Id max    Cgg RMS", flush=True)
        errors(curves, fit)
