"""Compare the SG13G2 low-voltage transistors with the kit's IC-CAP measurements.

    python examples/cryo_recenter.py --pdk DIR
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np
from electronsim import Circuit, device
from electronsim.mdm import measurements, read_mdm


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



def reference_files(pdk, pol, kelvin):
    # The same wide devices have both short and long sweeps at all four
    # temperatures. Match the DUT identifier as nominal dimensions can repeat.
    codes = ("S541_5","S540_2") if pol == "n" else ("S549_5","S548_2")
    folder = pdk/f"libs.doc/meas/MOS/SG13_{pol}mosXm1Y3"
    return [read_mdm(next(folder.glob(f"*_{code}~dc_idvg~{kelvin}K.mdm"))) for code in codes]


def knob(name, initial, low, high, step):
    return dict(parameter=name, initial=initial, min=low, max=high, step=step)


def calibrate_geometry(m, long_section=None):
    pol = m.polarity
    long = m.length_um > 1.
    # Process specification rev. 1.2, TGOXPW for nMOS and TGOXNW for pMOS.
    # LEFF is the electrical junction-to-junction distance of the grid.
    length = 10. if long else (.14 if pol == "n" else .10)
    structure = dict(polarity=pol, width=m.width_um*1e-4, gate_length=length*1e-4,
                     oxide_thickness=(2.65 if pol == "n" else 2.45)*1e-7,
                     surface_spacing=.2e-7, junction_spacing=2e-7, growth=1.32, coarsest=.07)
    # Beckers, Jazaeri & Enz, arXiv:2309.13667, Eq. 1 and Fig. 4.
    # Match the peak and in-gap integral of their localized Gaussian
    # with the solver's exponential. Extending the nMOS values to this
    # oxide and reflecting them about the valence edge for pMOS are assumptions.
    sigma = .010
    band = dict(edge=1e12/(sigma*np.sqrt(2*np.pi)), width=sigma*np.sqrt(np.pi/2))
    edge = "acceptor" if pol == "n" else "donor"
    section = dict(structure=structure, physics=dict(tail_width=.003, interface_traps={edge: band}))
    if long:
        knobs = [knob("substrate_doping", 3e17, 1e16, 3e18, 5e15),
                 knob("barrier_shift", 0., -.45, .45, .002),
                 knob("surface_scatterers", 1e10, 0., 1e12, 1e10)]
    else:
        section["barrier_shift"] = long_section["barrier_shift"]
        section["physics"] = long_section["physics"]
        structure["substrate_doping"] = long_section["structure"]["substrate_doping"]
        knobs = [knob("channel_doping", 1.4e18, 1e17, 5e18, 1e16),
                 knob("gate_length", length*1e-4, (.10 if pol == "n" else .07)*1e-4,
                      (.19 if pol == "n" else .13)*1e-4, 1e-7)]
        knobs.extend([knob("junction_depth", 50e-7, 20e-7, 100e-7, 1e-7),
                      knob("overlap", 10e-7, 2e-7, 27e-7, .5e-7),
                      knob("access_ohm_um", 20., 0., 180., 2.)])
    volts, currents = [], []
    for c in m.curves:
        v = c["volts"]
        if abs(v[0, 0]) not in (.05, 1.2) or abs(v[0, 3]) not in (0., .6):
            continue
        sg = 1 if pol == "n" else -1
        # Uniformly sample the inversion branch. Exclude the opposite
        # gate polarity where gate-induced drain leakage can dominate.
        use = (sg*v[:, 1] >= 0) & (sg*v[:, 1] <= 1.2) & (sg*c["id"] >= 1e-10)
        indices = np.flatnonzero(use)[::3]
        volts.extend(v[indices])
        currents.extend(c["id"][indices])
    fit = device.calibrate_mosfet(section, m.temperature, volts, currents, knobs)
    if not fit["converged"]:
        raise RuntimeError(f'{m.path.name}: {fit["termination"]}')
    key = "long" if long else "short"
    print(pol, key, fit["termination"], fit["iterations"], "iterations, chi-square", fit["chi_square"], flush=True)
    return fit["section"]


def calibrate(pdk, pol):
    long_device, short_device = reference_files(pdk, pol, 300)
    long_section = calibrate_geometry(long_device)
    return {"long": long_section, "short": calibrate_geometry(short_device, long_section)}


def transfer_figures(vg, ids, width, sign):
    """|Vth| at 100 nA/µm, swing from 1 to 100 nA/µm, |Ion| at 1.2 V."""
    gate = sign*vg
    log_i = np.log10(np.maximum(sign*ids/width, 1e-300))
    def crossing(level):
        up = np.flatnonzero((log_i[:-1] < level) & (log_i[1:] >= level))
        if not len(up):
            return float("nan")
        j = up[-1]
        return np.interp(level, log_i[j:j+2], gate[j:j+2])
    threshold = crossing(-7)
    return threshold, 500*(threshold-crossing(-9)), np.interp(1.2, gate, sign*ids/width)*1e6


def validate(pdk, pol, sections):
    """Predict the warm sweeps at their recorded external biases, without refitting."""
    sign = 1 if pol == "n" else -1
    totals = defaultdict(lambda: np.zeros(6))
    tasks = []
    for t in (300, 233, 398):
        for ref in reference_files(pdk, pol, t):
            dut = ref.path.name.split("~")[1]
            for path in sorted(ref.path.parent.glob(f"*~{dut}~dc_idv*~{t}K.mdm")):
                m = read_mdm(path)
                for c in m.curves:
                    tasks.append((t, m, c))

    def simulate(task):
        t, m, curve = task
        section = sections["long" if m.length_um > 1 else "short"]
        return device.grid_current(section, m.temperature, curve["volts"])

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        for (t, m, curve), ids in zip(tasks, pool.map(simulate, tasks)):
            v = curve["volts"]
            transfer = np.ptp(v[:, 1]) > 0
            kind = "transfer" if transfer else "output"
            totals[t,m.length_um,kind] += errors(curve, ids, m.width_um)
            if transfer and v[0, 3] == 0 and abs(v[0, 0]) == 1.2:
                a = transfer_figures(v[:, 1], curve["id"], m.width_um, sign)
                b = transfer_figures(v[:, 1], ids, m.width_um, sign)
                print(pol, t, m.length_um, "measured / grid |Vth| V, swing mV/dec, |Ion| µA/µm",
                      " ".join(f"{x:.5g}/{y:.5g}" for x,y in zip(a,b)), flush=True)
    for (t,l,kind), (ss,ns,sw,nw,wrong,excluded) in sorted(totals.items()):
        print(pol,t,l,kind,f"strong {np.sqrt(ss/ns):.2%} weak {np.sqrt(sw/nw):.3f} dec",
              "counts", int(ns), int(nw), "wrong sign", int(wrong), "excluded", int(excluded))


def cold_curves(section):
    """IV at external bias and zero-drain quasi-static Cgg of the calibrated grid."""
    structure = section["structure"]
    sign = 1 if structure["polarity"] == "n" else -1
    width = structure["width"]*1e4
    jobs = [(t,vd,body,None) for t in (300.,77.,4.2)
            for vd,body in ((.05,0.),(.6,0.),(1.2,0.),(1.2,-.6))]
    jobs.extend((t,None,0.,gate) for t in (300.,77.,4.2) for gate in (.45,.75,1.2,None))

    def simulate(job):
        t, vd, body, gate = job
        if vd is None and gate is None:
            vg = sign*np.linspace(-.25, 1.2, 21)
            # The boundary condition is gate voltage minus gate barrier.
            # At Vds=0 there is no channel current or series voltage drop.
            bias = device.sweep("gate", vg-section["barrier_shift"])
            run = device.mosfet(t, bias, physics=section["physics"],
                                controls={"capacitance": True}, **structure)
            curve = run.extraction_curve(current=False, capacitance=True)
            for row, external in zip(curve["volts"], vg):
                row[1] = float(external)
            return curve

        def solve(samples):
            v = np.zeros((len(samples), 4))
            v[:, 0] = sign*(samples if vd is None else vd)
            v[:, 1] = sign*(samples if gate is None else gate)
            v[:, 3] = sign*body
            return v, device.grid_current(section, t, v)

        if vd is None:
            v, current = solve(np.linspace(.01, 1.2, 25))
        else:
            gates = np.linspace(-.4 if t == 300. else 0., 1.2, 49)
            v, current = solve(gates)
            log_i = np.log10(np.maximum(sign*current/width, 1e-300))
            # Refine each current decade, retaining the forward solves rather
            # than interpolating currents through the sharp cold threshold.
            levels = np.linspace(-15., -5., 41)
            extra = np.unique(np.interp(levels, np.maximum.accumulate(log_i), gates))
            extra = np.setdiff1d(extra, gates)
            if len(extra):
                x, y = solve(extra)
                order = np.argsort(np.r_[gates,extra])
                v, current = np.vstack((v,x))[order], np.r_[current,y][order]
        return dict(temperature=t, volts=v.tolist(), id=current.tolist())

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(simulate, jobs))


def extract_card(curves, pol):
    """Fit the 10 µm-wide reference with the standard cells' drawn length."""
    start = dict(polarity=pol, vth0=.5, tail_ev=.003, beta0=.04 if pol=="n" else .015,
                 cox_wl=1.7e-14, overlap=2e-15, dibl=.02)
    fit = device.extract_ekv(curves, initial=start, width_um=10., length_um=.13, fit_gm_over_id=True)
    if not fit["converged"]:
        raise RuntimeError(fit["termination"])
    # Strong drain coupling in a short channel can leave no output secant
    # below the extractor's 10% incremental/chord conductance criterion.
    try:
        fit = device.extract_ekv(curves, initial=fit["card"], width_um=10., length_um=.13,
                                 fit_gm_over_id=True, fit_gds=True)
    except RuntimeError as err:
        if "fit_gds needs saturation output intervals" not in str(err):
            raise
        print(pol, "No qualifying saturation secants. Retaining the current and Cgg fit.")
    if not fit["converged"] and fit["termination"] == "maximum number of iterations reached":
        fit = device.extract_ekv(curves, initial=fit["card"], width_um=10., length_um=.13,
                                 fit_gm_over_id=True, fit_gds=True)
    if not fit["converged"]:
        raise RuntimeError(fit["termination"])
    sign = 1 if pol == "n" else -1
    for c in curves:
        v = np.asarray(c["volts"])
        t = c["temperature"]
        if np.ptp(v[:,0]) or abs(v[0,0])!=1.2 or v[0,3]!=0.:
            continue
        ids = np.array([x["id"] for x in device.evaluate_ekv(fit["card"],t,v)])
        grid = transfer_figures(v[:,1], np.asarray(c["id"]), 10., sign)
        card = transfer_figures(v[:,1], ids, 10., sign)
        print(pol,t,"grid/card |Vth| V, swing mV/dec, |Ion| µA/µm",
              " ".join(f"{a:.5g}/{b:.5g}" for a,b in zip(grid,card)))
        for quantity in ("strong_current","weak_current","gm_over_id","gate_capacitance","output_conductance"):
            rows = [r["residual"] for r in fit["residuals"] if r["quantity"]==quantity and
                    curves[r["curve"]]["temperature"]==t]
            if rows:
                print(pol,t,quantity,"RMS",f"{np.sqrt(np.mean(np.square(rows))):.5g}",len(rows),"samples")
    return fit["card"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdk", type=Path, required=True, help="the ihp-sg13g2 kit folder")
    parser.add_argument("--calibrate", type=Path, metavar="DIR", help="fit the grid at 300 K and save its cross-sections in DIR")
    parser.add_argument("--extract", type=Path, metavar="DIR", help="read section-n/p.json from DIR and fit 300/77/4.2 K cards there")
    args = parser.parse_args()
    pdk = args.pdk.resolve()
    if (pdk/"libs.doc/meas/MOS").is_dir():
        if args.extract:
            for pol in ("n", "p"):
                section = json.loads((args.extract/f"section-{pol}.json").read_text())["short"]
                card = extract_card(cold_curves(section), pol)
                (args.extract/f"{pol}mos.json").write_text(json.dumps(card, indent=2)+"\n")
        elif args.calibrate:
            args.calibrate.mkdir(parents=True, exist_ok=True)
            for pol in ("n", "p"):
                sections = calibrate(pdk, pol)
                (args.calibrate/f"section-{pol}.json").write_text(json.dumps(sections, indent=2)+"\n")
                validate(pdk, pol, sections)
        else:
            baseline(pdk)
    else:
        print("Skipping SG13G2 comparison. The kit's MOS measurements are absent.")
