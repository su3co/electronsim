"""Compare the SG13G2 low-voltage transistors with the kit's IC-CAP measurements.

    python examples/cryo_recenter.py --pdk DIR

The default compares unchanged standard cells at 300, 77 and 4.2 K.
Use --baseline for the typical PSP measurements, --calibrate OUTPUT for
the warm device fit and holdouts, and --extract OUTPUT for the cold cards.
"""
import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np
from electronsim import Circuit, device
from electronsim.mdm import capacitance_sweep, measurements, read_mdm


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
    short_section = calibrate_geometry(short_device, long_section)
    if pol == "p":
        short_section = refine_profile(short_device, short_section)
    return {"long": long_section, "short": short_section}


def refine_profile(m, section, *, pocket=False, implant_nm=30.):
    """Refit the short section over the measured reverse-body-bias span at 27 °C."""
    from copy import deepcopy
    section = deepcopy(section)
    g = section["structure"]
    nmos = m.polarity == "n"
    if pocket:
        g["channel_doping"] = None
        knobs = [knob("pocket_doping", 3e18, 1e17, 1e19, 4e16),
                 knob("pocket_reach", 35e-7, 12e-7, 80e-7, .5e-7)]
    else:
        g["implant_depth"] = implant_nm*1e-7
        knobs = [knob("channel_doping", g["channel_doping"], 1e17, 5e18, 1e16)]
    knobs += [knob("gate_length", g["gate_length"], (.10 if nmos else .07)*1e-4,
                   (.19 if nmos else .13)*1e-4, 1e-7),
              knob("junction_depth", g["junction_depth"], 20e-7, 100e-7, 1e-7),
              knob("overlap", g["overlap"], 2e-7, 27e-7, .5e-7),
              knob("access_ohm_um", section["access_ohm_um"], 0., 180., 2.)]
    sign = 1 if nmos else -1
    volts, ids = [], []
    for c in m.curves:
        v = c["volts"]
        if abs(v[0,0]) not in (.05, 1.2) or abs(v[0,3]) not in (0., 1.2):
            continue
        current = sign*c["id"]
        usable = np.flatnonzero((sign*v[:,1] >= 0) & (current >= 1e-11))
        if not len(usable):
            continue
        # Keep the turn-on region and the nominal supply point on each curve.
        on = usable[np.argmin(abs(v[usable,1]-sign*1.2))]
        turn_on = usable[(current[usable] >= 1e-9) & (current[usable] < 2e-6)]
        idx = np.unique(np.r_[usable[::3], usable[-1], on, turn_on])
        volts.extend(v[idx])
        ids.extend(c["id"][idx])
    fit = device.calibrate_mosfet(section, m.temperature, volts, ids, knobs)
    if not fit["converged"]:
        raise RuntimeError(f'{m.path.name}: {fit["termination"]}')
    print(m.polarity, "profile", fit["termination"], "chi-square", fit["chi_square"], flush=True)
    return fit["section"]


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


# Drawn lengths in the SG13G2 low-voltage standard-cell schematics (nm).
CELL_LENGTHS = {"n": (130, 150, 180, 500, 700, 1000),
                "p": (130, 150, 250, 500, 700, 1000)}


def section_at_length(short, length_um):
    """Keep the calibrated electrical-minus-drawn length offset, in cm."""
    structure = short["structure"].copy()
    structure["gate_length"] += (length_um - .13)*1e-4
    return dict(short, structure=structure)


def length_measurements(pdk, pol):
    wide = [m for m in measurements(pdk, pol)
            if np.isclose(m.width_um, 10.) and m.instance["ng"] == 1
            and round(m.temperature) in (233, 300, 398)]
    measured = {round(m.length_um, 6) for m in wide if round(m.temperature) == 300}
    nearest = {min(measured, key=lambda l: (abs(l-nm/1000), l)) for nm in CELL_LENGTHS[pol]}
    return [m for m in wide if round(m.length_um, 6) in nearest]


def validate(pdk, pol, sections, *, lengths=False, files=None, workers=None):
    """Predict the warm sweeps at their recorded external biases, without refitting."""
    sign = 1 if pol == "n" else -1
    totals = defaultdict(lambda: np.zeros(6))
    tasks = []
    if files is None and lengths:
        files = length_measurements(pdk, pol)
    elif files is None:
        files = []
        for t in (300, 233, 398):
            for ref in reference_files(pdk, pol, t):
                dut = ref.path.name.split("~")[1]
                files.extend(read_mdm(path) for path in sorted(ref.path.parent.glob(f"*~{dut}~dc_idv*~{t}K.mdm")))
    for m in files:
        for c in m.curves:
            tasks.append((round(m.temperature), m, c))

    def simulate(task):
        t, m, curve = task
        section = (section_at_length(sections["short"], m.length_um) if lengths
                   else sections["long" if m.length_um > 1 else "short"])
        return device.grid_current(section, m.temperature, curve["volts"])

    library = pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    with ThreadPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as pool:
        for (t, m, curve), ids in zip(tasks, pool.map(simulate, tasks)):
            v = curve["volts"]
            transfer = np.ptp(v[:, 1]) > 0
            kind = "transfer" if transfer else "output"
            predictions = {"grid": ids}
            if (t == 300 or lengths) and library.is_file():
                predictions["PSP"] = psp_current(pdk, library, m, curve)
            inversion = sign*(v[:, 1]-v[:, 2]) >= 0
            for region, mask in (("inversion", inversion), ("opposite", ~inversion)):
                if np.any(mask):
                    subset = dict(volts=v[mask], id=curve["id"][mask])
                    for model, currents in predictions.items():
                        totals[t,m.length_um,kind,region,model] += errors(subset, currents[mask], m.width_um)
            if transfer and v[0, 3] == 0 and abs(v[0, 0]) == 1.2:
                a = transfer_figures(v[:, 1], curve["id"], m.width_um, sign)
                b = transfer_figures(v[:, 1], ids, m.width_um, sign)
                print(pol, t, m.length_um, "measured / grid |Vth| V, swing mV/dec, |Ion| µA/µm",
                      " ".join(f"{x:.5g}/{y:.5g}" for x,y in zip(a,b)), flush=True)
    for (t,l,kind,region,model), (ss,ns,sw,nw,wrong,excluded) in sorted(totals.items()):
        strong = f"{np.sqrt(ss/ns):.2%}" if ns else "n/a"
        weak = f"{np.sqrt(sw/nw):.3f}" if nw else "n/a"
        print(pol,t,l,kind,region,model,"strong",strong,"weak",weak,"dec",
              "counts", int(ns), int(nw), "wrong sign", int(wrong), "excluded", int(excluded))


def cold_curves(section, *, workers=None):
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

    with ThreadPoolExecutor(max_workers=workers or min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(simulate, jobs))


def extract_card(curves, pol, length_um=.13, *, retry_from=None):
    """Fit the 10 µm-wide reference with the standard cells' drawn length."""
    start = dict(polarity=pol, vth0=.5, tail_ev=.003, beta0=.04 if pol=="n" else .015,
                 cox_wl=1.7e-14, overlap=2e-15, dibl=.02)
    def converge(initial, *, gds):
        # Restart a budget-limited fit from its returned state, with exactly
        # the same observations, weights and convergence criteria.
        for _ in range(7):
            fit=device.extract_ekv(curves,initial=initial,width_um=10.,length_um=length_um,
                                   fit_gm_over_id=True,fit_gds=gds)
            if fit["converged"]:
                return fit
            if fit["termination"]!="maximum number of iterations reached":
                break
            initial=fit["card"]
        raise RuntimeError(fit["termination"])

    def solve(initial):
        fit=converge(initial,gds=False)
        # Strong drain coupling can leave no qualifying saturation secants.
        try:
            return converge(fit["card"],gds=True)
        except RuntimeError as err:
            if "fit_gds needs saturation output intervals" not in str(err):
                raise
            print(pol, "No qualifying saturation secants. Retaining the current and Cgg fit.")
            return fit

    fit=solve(start)
    if retry_from is not None:
        def on_current(r):
            v=curves[r["curve"]]["volts"][r["point"]]
            return r["quantity"]=="strong_current" and abs(v[0])==1.2 and v[1]==v[0] and v[2:]==[0.,0.]
        # A locally converged but poorly identified mobility law can lose most
        # of the drive on cooling. Retry from the nominal-process card when a
        # supply endpoint exceeds the extractor's 10% relative residual scale.
        if any(on_current(r) and abs(r["residual"])>.1 for r in fit["residuals"]):
            alternative=solve(retry_from)
            def objective(result):
                scales={"weak_current":.3,"output_conductance":.2}
                return sum((r["residual"]/scales.get(r["quantity"],.1))**2 for r in result["residuals"])
            if objective(alternative)<objective(fit):
                print(pol, "Selected the lower-residual fit from the same-length typical card.")
                fit=alternative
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


def layout_capacitances(pdk, pol, card, ratios=None):
    """Charge-equivalent 27 °C parasitics over the 1.2 V switching range."""
    folder = pdk/f"libs.doc/meas/MOS/SG13_{pol}mosXm1Y3"
    sign = 1 if pol=="n" else -1

    def average(path, direction):
        geometry, v, cap = capacitance_sweep(path)
        v = direction*v
        order = np.argsort(v)
        v, cap = v[order], cap[order]
        if v[0]>0. or v[-1]<1.2:
            raise ValueError(f"{path}: incomplete voltage range")
        x = np.r_[0.,v[(v>0.) & (v<1.2)],1.2]
        y = np.interp(x, v, cap)
        return geometry, np.sum((y[:-1]+y[1:])*np.diff(x))/(2*1.2)

    layout, measured = [], []
    for kind in ("area","perim"):
        geom, cap = average(next(folder.glob(f"*~c_bd_{kind}~300K.mdm")), -sign)
        layout.append([geom["ad"],geom["pd"]])
        measured.append(cap)
    area, sidewall = np.linalg.solve(layout,measured)
    if min(area,sidewall)<0:
        raise ValueError("unphysical junction capacitance")
    # The process specification lists the per-side Miller capacitance per
    # unit width. Include only the portion absent from the extracted overlap.
    miller = .36e-9 if pol=="n" else .35e-9
    if ratios:
        area *= ratios["cjorbot"]
        if ratios["cjorsti"] != ratios["cjorgat"]:
            raise ValueError("the measured perimeter does not separate STI and gate edges")
        sidewall *= ratios["cjorsti"]
        miller /= ratios["toxovo"]
    fringe = max(0., miller - card["overlap"]/(card["width_um"]*1e-6))
    return area, sidewall, fringe


def gate_leakage(measurement):
    """Extract per-width gate current in both field directions at 300 K."""
    sign = 1 if measurement.polarity=="n" else -1
    curves = [c for c in measurement.curves if c["volts"][0,3]==0.]
    v = sign*np.vstack([c["volts"] for c in curves])
    ig = sign*np.concatenate([c["ig"] for c in curves])
    vgs, vgd = v[:,1]-v[:,2], v[:,1]-v[:,0]
    # One end sees most of the oxide field in each selected window. Fit
    # amplitude and exponent in log current at biases above instrument noise.
    branches = [(vgs, ig, (vgs>=.8) & (np.abs(vgd)<=.4)),
                (-vgd, -ig, (-vgd>=.6) & (np.abs(vgs)<=.2))]
    coeffs = []
    for voltage,current,window in branches:
        use = window & (current>=2e-12)
        if use.sum()<3:
            raise ValueError("insufficient gate-current measurements")
        exponent, intercept = np.polyfit(np.log(voltage[use]/1.2),
                                         np.log(current[use]/measurement.instance["w"]), 1)
        if exponent<=1.:
            raise ValueError("unresolved gate-current exponent")
        coeffs.append((np.exp(intercept), exponent))
    return coeffs


def width_shift(pdk, pol):
    """Fit width-dependent threshold offsets at 27 °C, anchored at the 10 µm DUT."""
    sign = 1 if pol=="n" else -1
    folder = pdk/f"libs.doc/meas/MOS/SG13_{pol}mosXm1Y3"
    rows = defaultdict(list)
    for path in sorted(folder.glob("*~dc_idvg~300K.mdm")):
        m = read_mdm(path)
        if not np.isclose(m.length_um,.13) or m.instance["ng"]!=1:
            continue
        for c in m.curves:
            v = c["volts"]
            if v[0,3]==0:
                vt = transfer_figures(v[:,1],c["id"],m.width_um,sign)[0]
                if np.isfinite(vt):
                    rows[m.width_um,abs(v[0,0])].append(vt)
    widths, shifts = [], []
    for (width,vd), values in rows.items():
        if width!=10. and (10.,vd) in rows:
            widths.append(width)
            shifts.append(np.median(values)-np.median(rows[10.,vd]))
    # An edge region occupies a decreasing fraction of the width. A finite
    # length scale keeps the empirical threshold correction bounded at small W.
    if len(set(widths))<2:
        raise ValueError("width calibration needs the wide DUT and at least two other widths")
    w, y = np.asarray(widths), np.asarray(shifts)
    best = None
    for edge in np.geomspace(.05,10.,101):
        x = edge/(w+edge)-edge/(10.+edge)
        amplitude = (x@y)/(x@x)
        error = np.sum((amplitude*x-y)**2)
        if best is None or error<best[0]:
            best = error, amplitude, edge
    return best[1:]


def card_filename(pol, nm):
    return f"{pol}mos.json" if nm == 130 else f"{pol}mos-{nm}nm.json"


def substitution(pdk, cards, layout_ratios=None, *, mismatch=False, mismatch_scales=(1.,1.)):
    """A standalone SPICE include with a distinct model for each drawn length."""
    if mismatch:
        if len(mismatch_scales)!=2 or not all(np.isfinite(x) and x>=0 for x in mismatch_scales):
            raise ValueError("Mismatch requires two finite nonnegative coefficient scales")
        threshold_scale,current_factor_scale=mismatch_scales
    lines = ["* SG13G2 LV cold substitution from calibrated device grids and 300 K layout C-V"]
    if any(card.get("noisemod")==1 for family in cards.values() for card in family.values()):
        lines.append(".param sg13_noisemod=1")
    for pol, lengths in cards.items():
        _, short = reference_files(pdk,pol,300)
        forward, reverse = gate_leakage(short)
        sign = 1 if pol=="n" else -1
        amplitude, edge = width_shift(pdk,pol)
        instances = {}
        if mismatch:
            params=(pdk/"libs.tech/ngspice/models/sg13g2_moslv_mismatch.lib").read_text()
            def coefficient(key):
                m=re.search(rf"^\s*\.param\s+sg13g2_lv_{pol}mos_{key}_mm\s*=\s*([-+.\deE]+)",
                            params,re.I|re.M)
                if not m:
                    raise ValueError(f"Missing {pol}MOS mismatch coefficient {key}")
                return float(m[1])
            avt=threshold_scale*coefficient("delvto")
            abeta=current_factor_scale*coefficient("factuo")
        for nm, card in sorted(lengths.items()):
            if card["polarity"] != pol or abs(card["length_um"]*1000-nm) > 1e-9:
                raise ValueError(f"{pol}MOS {nm} nm card has incompatible reference geometry")
            name = f"sg13_cryo_{pol}_{nm}"
            area, sidewall, fringe = layout_capacitances(pdk, pol, card, (layout_ratios or {}).get(pol))
            parameters = dict(card)
            threshold = parameters.pop("vth0")
            selection=" noisemod={sg13_noisemod}" if parameters.pop("noisemod",0)==1 else ""
            lines.append(device.ekv_model(name,parameters).removesuffix(")") + selection + f" vth0={{{threshold}+dwth}})")
            instances[nm] = [f"Mc d g s b {name} w={{w}} l={{l}} m={{m}}"]
            if mismatch:
                instances[nm][0]+=" delvto={delvto+dv_mm} factuo={factuo*gain_mm}"
            if fringe:
                instances[nm].extend(f"Cg{end} g {end} {{m*w*{fringe:.12g}}}" for end in ("d","s"))
        lines.append(f".subckt sg13_lv_{pol}mos d g s b w=1u l=.13u ng=1 m=1 ad=0 as=0 pd=0 ps=0")
        if mismatch:
            lines[-1]+=" delvto=0 factuo=1"
            lines.append(f".param dv_mm={{agauss(0,{avt:.12g}/sqrt(m*w*l*1e12),1)}}")
            lines.append(f".param gain_mm={{agauss(1,{abeta:.12g}/sqrt(m*w*l*1e12),1)}}")
        # The default model also enforces its reference length. An unmatched
        # instance therefore fails the same geometry check as a bare EKV device.
        for i,nm in enumerate(n for n in instances if n != 130):
            lines.append(f".{'if' if i==0 else 'elseif'} (abs(l/{nm}n-1)<=1e-12)")
            lines.extend(instances[nm])
        if len(instances)>1:
            lines.append(".else")
        lines.extend(instances[130])
        if len(instances)>1:
            lines.append(".endif")
        # Count shared and outer diffusion regions if no layout was supplied.
        lines.extend([".param wf={w/ng} ind={floor(ng/2)} ed={ng-2*ind}",
                      f".param dwth={{{amplitude:.12g}*({edge:.12g}/(wf*1e6+{edge:.12g})-{edge/(10.+edge):.12g})}}",
                      ".param ins={ng-1-ind} es={2-ed}",
                      ".param ld={ed*.34u+ind*.38u} ls={es*.34u+ins*.38u}"])
        for end,inner,outer in (("d","ind","ed"),("s","ins","es")):
            a = f"if(a{end}>0,a{end},wf*l{end})"
            perimeter = f"if(p{end}>0,p{end},2*(wf*({inner}+{outer})+l{end}))"
            lines.append(f"Cj{end} {end} b {{m*({area:.12g}*{a}+{sidewall:.12g}*{perimeter})}}")
            field = f"({sign}*v(g,{end})/1.2)"
            # Each branch returns the gate current to its own channel end.
            # Both coefficients are in A/m at 1.2 V across the oxide.
            lines.append(f"Big{end} g {end} I={{m*w*{sign}*("
                         f"{forward[0]:.12g}*max(0,{field})^{forward[1]:.12g}-"
                         f"{reverse[0]:.12g}*max(0,-{field})^{reverse[1]:.12g})}}")
        lines.append(".ends")
    return "\n".join(lines)+"\n"


def supply_energy(result, start, end, events, vdd=1.2):
    # Include both interpolated endpoints even on an adaptive time mesh.
    inside = result.time[(result.time>start) & (result.time<end)]
    times = np.r_[start,inside,end]
    if result.time[-1] < end:
        raise ValueError("transient ended before the energy window")
    current = np.interp(times, result.time, result["i(vdd)"])
    return -vdd*np.sum((current[1:]+current[:-1])*np.diff(times)/2)/events


def cells(pdk, model, temperature, name, card_directory):
    from ihp_counter import netlist, crossings, counts, clock_to_output, VDD, PERIOD
    if model == "PSP":
        models = f'.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt'
        osdi = [pdk/"libs.tech/ngspice/osdi/psp103.osdi"]
    else:
        models = f'.include "{card_directory}/sg13_lv.spice"'
        osdi = []
    temp = f".temp {temperature-273.15:.12g}\n"
    if name == "counter":
        circuit, periods = netlist(pdk, models=models)
        bench = Circuit(temp+circuit,osdi=osdi)
        static = -bench.op()["i(vdd)"]
        print(model,temperature,name,"reset static A",f"{static:.5g}",flush=True)
        res = bench.tran(5e-12, (periods+1)*PERIOD)
        outputs = [res[f"v(q{k})"] for k in range(4)]
        seen = counts(res.time, outputs, periods)
        delays = clock_to_output(res.time, res["v(clk)"], outputs[-1])
        energy = supply_energy(res, 1.25*PERIOD, 17.25*PERIOD, 16)
        good = seen == [(k+1)%16 for k in range(periods)]
        mean_delay = float(np.mean(delays))*1e12 if len(delays) else float("nan")
        print(model,temperature,name,"mean clk-to-Q3 ps",mean_delay,
              "fJ/increment",energy*1e15,"correct",good,"counts",*seen,flush=True)
        return dict(delay_ps=np.array([mean_delay]), static_a=np.array([static]), energy_j=energy, counts=seen)
    lib = pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"
    pins = "y a" if name == "inv_1" else "y a vdd"
    circuit = f'{models}\n.include "{lib}"\n{temp}Vdd vdd 0 {VDD}\nXcell {pins} vdd 0 sg13g2_{name}\nCload y 0 5f\n'
    # A rail-held high input draws its gate current from VDD as well.
    static = [-Circuit(circuit+f"Va a {rail} 0\n",osdi=osdi).op()["i(vdd)"] for rail in ("0","vdd")]
    print(model,temperature,name,"static A, input low/high",*(f"{i:.5g}" for i in static),flush=True)
    res = Circuit(circuit+"Va a 0 pulse(0 1.2 0.25n 20p 20p .48n 1n)\n",osdi=osdi).tran(2e-12,2.25e-9)
    def delay(rising):
        inputs = crossings(res.time, res["v(a)"], rising=not rising)
        outputs = crossings(res.time, res["v(y)"], rising=rising)
        following = outputs[(outputs>inputs[0]) & (outputs<inputs[0]+.5*PERIOD)] if len(inputs) else []
        if not len(following):
            raise ValueError(f"missing 50% crossing, output range {min(res['v(y)']):.4g} to {max(res['v(y)']):.4g} V")
        return (following[0]-inputs[0])*1e12
    delays = np.array([delay(False),delay(True)])
    energy = supply_energy(res,.15e-9,2.15e-9,4)
    print(model,temperature,name,"tPHL/tPLH ps",*(f"{x:.4g}" for x in delays),
          "fJ/transition",f"{energy*1e15:.4g}",flush=True)
    return dict(delay_ps=delays, static_a=np.array(static), energy_j=energy)


def benchmark_cells(pdk, card_directory):
    lib = pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    if not (pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice").is_file():
        print("Skipping cell comparison. The standard-cell SPICE library is absent.")
        return
    for temperature in (300.,77.,4.2):
        references = {}
        for model in ("card","PSP"):
            if model == "PSP" and not lib.is_file():
                print("Skipping PSP comparison. The PSP 103 OSDI library is absent.")
                continue
            for name in ("inv_1","nand2_1","counter"):
                try:
                    result = cells(pdk, model, temperature, name, card_directory)
                    if temperature==300. and model=="card":
                        references[name] = result
                    elif temperature==300. and name in references:
                        card = references[name]
                        delay_error = max(abs(card["delay_ps"]/result["delay_ps"]-1))
                        ratio = card["static_a"]/result["static_a"]
                        print(name,"300 K worst delay error",f"{delay_error:.2%}",
                              "static factor",f"{max(np.maximum(ratio,1/ratio)):.3f}")
                except (RuntimeError, ValueError) as err:
                    print(model,temperature,name,"failed:",err,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdk", type=Path, required=True, help="the ihp-sg13g2 kit folder")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--baseline", action="store_true", help="compare all recorded warm sweeps with typical PSP")
    actions.add_argument("--calibrate", type=Path, metavar="DIR", help="fit the grid at 300 K and save its cross-sections in DIR")
    actions.add_argument("--check-lengths", type=Path, metavar="DIR",
                         help="check the same process at the nearest measured standard-cell lengths")
    actions.add_argument("--extract", type=Path, metavar="DIR", help="read section-n/p.json from DIR and fit 300/77/4.2 K cards there")
    actions.add_argument("--profile-trials", type=Path, metavar="DIR",
                         help="compare short-device implant profiles starting from the calibrated sections in DIR")
    args = parser.parse_args()
    pdk = args.pdk.resolve()
    if not (args.extract or args.calibrate or args.baseline or args.profile_trials or args.check_lengths):
        benchmark_cells(pdk, Path(__file__).resolve().parent/"data/sg13-cryo")
    elif (pdk/"libs.doc/meas/MOS").is_dir():
        if args.check_lengths:
            for pol in ("n", "p"):
                sections = json.loads((args.check_lengths/f"section-{pol}.json").read_text())
                validate(pdk, pol, sections, lengths=True)
        elif args.profile_trials:
            for pol, name, settings in (("n", "pocket", {"pocket": True}),
                                        ("p", "15nm", {"implant_nm": 15.}),
                                        ("p", "30nm", {"implant_nm": 30.})):
                sections = json.loads((args.profile_trials/f"section-{pol}.json").read_text())
                m = reference_files(pdk, pol, 300)[1]
                start = calibrate_geometry(m, sections["long"])
                sections["short"] = refine_profile(m, start, **settings)
                (args.profile_trials/f"trial-{pol}-{name}.json").write_text(json.dumps(sections, indent=2)+"\n")
                validate(pdk, pol, sections)
        elif args.extract:
            cards = {}
            for pol in ("n", "p"):
                section = json.loads((args.extract/f"section-{pol}.json").read_text())["short"]
                cards[pol] = {}
                for nm in CELL_LENGTHS[pol]:
                    print(f"Extracting {pol}MOS at {nm} nm", flush=True)
                    curves = cold_curves(section_at_length(section, nm/1000))
                    card = extract_card(curves, pol, nm/1000)
                    (args.extract/card_filename(pol, nm)).write_text(json.dumps(card, indent=2)+"\n")
                    cards[pol][nm] = card
            (args.extract/"sg13_lv.spice").write_text(substitution(pdk,cards))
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
