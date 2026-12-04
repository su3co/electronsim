#!/usr/bin/env python3
"""Compare electronsim with ngspice on circuits of the IHP SG13G2 open kit,
whose transistors, resistors and varactors are Verilog-A models (PSP 103,
r3_cmc, MOSVAR) compiled to OSDI by OpenVAF, and whose diodes and
capacitors are built-in models.

    python scripts/compare_ihp.py --pdk PDK_ROOT/ihp-sg13g2 [--osdi DIR] [--json OUT.json]

`--pdk` is the folder of the kit (github.com/IHP-GmbH/IHP-Open-PDK) that
holds `libs.tech` and `libs.ref`. `--osdi` is the folder with the compiled
libraries (`psp103.osdi`, `psp103_nqs.osdi`, `r3_cmc.osdi`, `mosvar.osdi`);
by default the one the kit's own script writes
(`libs.tech/verilog-a/openvaf-compile-va.sh`, into `libs.tech/ngspice/osdi`).
Both programs load the same library files and read the kit's model files as
they are. Needs `ngspice` on the PATH.

Each case is a netlist body, one analysis and the signals to compare; the
largest deviation of each signal is reported relative to the signal's range.
Two cases compare a number instead: the period of a ring oscillator and the
delay of a flip-flop. Both programs iterate to a tight tolerance (`.options
reltol=1e-6`): ngspice checks only the node voltages of OSDI devices, and at
its default tolerance a sweep point of it differs from its own operating
point by up to 1e-3.

The last case is the counter of `examples/ihp_counter.py` (182 transistors
in the kit's own flip-flops and gates) at the default tolerances of both
programs: the counts must be equal, the delays from the clock to the last
bit are compared, and the time each program takes is printed.

Not in the kit's reach here: its bipolar transistors, which are VBIC models
(level 9) built into ngspice; electronsim says so when it meets one.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import time

import numpy as np

import electronsim as es

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import ihp_counter  # noqa: E402

TIGHT = ".options reltol=1e-6\n"


def cases(pdk):
    models = pdk / "libs.tech/ngspice/models"
    cells = pdk / "libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"
    lv = f'.lib "{models}/cornerMOSlv.lib" mos_tt\n'
    hv = f'.lib "{models}/cornerMOShv.lib" mos_tt\n'
    res = f'.lib "{models}/cornerRES.lib" res_typ\n'
    cap = f'.lib "{models}/cornerCAP.lib" cap_typ\n'
    dio = f'.lib "{models}/cornerDIO.lib" dio_tt\n'
    esd = hv + dio + f'.include "{models}/sg13g2_esd.lib"\n'
    std = lv + f'.include "{cells}"\n'
    inv = "Vdd vdd 0 1.2\nXn out in 0 0 sg13_lv_nmos w=0.74u l=0.13u ng=1\nXp out in vdd vdd sg13_lv_pmos w=1.12u l=0.13u ng=1\nCl out 0 5f\n"
    ring = "Vdd vdd 0 1.2\n" + "".join(f"X{k} n{(k + 1) % 5} n{k} vdd 0 sg13g2_inv_1\nC{k} n{k} 0 2f\n" for k in range(5)) + ".ic v(n0)=0 v(n1)=1.2 v(n2)=0 v(n3)=1.2 v(n4)=0\n"
    ota = (
        "Vdd vdd 0 1.2\nVcm inp 0 dc 0.7 ac 0.5\nVcn inn 0 dc 0.7 ac -0.5\nIb vdd nb 20u\n"
        "Xb nb nb 0 0 sg13_lv_nmos w=4u l=0.5u ng=2\nXt tail nb 0 0 sg13_lv_nmos w=8u l=0.5u ng=4\n"
        "X1 a inp tail 0 sg13_lv_nmos w=10u l=0.26u ng=4\nX2 out inn tail 0 sg13_lv_nmos w=10u l=0.26u ng=4\n"
        "X3 a a vdd vdd sg13_lv_pmos w=6u l=0.5u ng=2\nX4 out a vdd vdd sg13_lv_pmos w=6u l=0.5u ng=2\nCl out 0 200f\n"
    )
    dff = (
        "Vdd vdd 0 1.2\nVck clk 0 pulse(0 1.2 0.5n 50p 50p 0.95n 2n)\nVd d 0 pulse(0 1.2 1.2n 50p 50p 1.95n 4n)\nVr rb 0 1.2\n"
        "Xff q qn clk d rb vdd 0 sg13g2_dfrbp_1\nCq q 0 3f\nCqn qn 0 3f\n"
    )
    return [
        dict(name="nmos 1.2 V: transfer characteristic", libs=["psp103"], body=lv + "Vd d 0 1.2\nVg g 0 0.6\nXM1 d g 0 0 sg13_lv_nmos w=1u l=0.13u ng=1 m=1\n", ng="dc Vg 0 1.2 0.02", es=("dc", dict(source="vg", start=0, stop=1.2, step=0.02)), signals=["i(vd)"]),
        dict(name="nmos 1.2 V: output characteristic", libs=["psp103"], body=lv + "Vd d 0 1.2\nVg g 0 0.8\nXM1 d g 0 0 sg13_lv_nmos w=1u l=0.13u ng=1 m=1\n", ng="dc Vd 0 1.2 0.02", es=("dc", dict(source="vd", start=0, stop=1.2, step=0.02)), signals=["i(vd)"]),
        dict(name="nmos 1.2 V: body bias, four fingers, 85 C", libs=["psp103"], body=lv + ".options temp=85\nVd d 0 0.6\nVg g 0 0.6\nVb b 0 -0.3\nXM1 d g 0 b sg13_lv_nmos w=4u l=0.26u ng=4 m=2\n", ng="dc Vg 0 1.2 0.02", es=("dc", dict(source="vg", start=0, stop=1.2, step=0.02)), signals=["i(vd)", "i(vb)"]),
        dict(name="pmos 1.2 V: transfer characteristic", libs=["psp103"], body=lv + "Vs s 0 1.2\nVd d 0 0\nVg g 0 0.6\nXM1 d g s s sg13_lv_pmos w=1u l=0.13u ng=1 m=1\n", ng="dc Vg 0 1.2 0.02", es=("dc", dict(source="vg", start=0, stop=1.2, step=0.02)), signals=["i(vd)"]),
        dict(name="nmos 3.3 V: transfer characteristic", libs=["psp103"], body=hv + "Vd d 0 3.3\nVg g 0 1.5\nXM1 d g 0 0 sg13_hv_nmos w=1u l=0.45u ng=1 m=1\n", ng="dc Vg 0 3.3 0.05", es=("dc", dict(source="vg", start=0, stop=3.3, step=0.05)), signals=["i(vd)"]),
        dict(name="pmos 3.3 V: output characteristic", libs=["psp103"], body=hv + "Vs s 0 3.3\nVd d 0 0\nVg g 0 1.5\nXM1 d g s s sg13_hv_pmos w=1u l=0.4u ng=1 m=1\n", ng="dc Vd 0 3.3 0.05", es=("dc", dict(source="vd", start=0, stop=3.3, step=0.05)), signals=["i(vd)"]),
        dict(name="inverter: transfer curve", libs=["psp103"], body=lv + "Vin in 0 0.6\n" + inv, ng="dc Vin 0 1.2 0.01", es=("dc", dict(source="vin", start=0, stop=1.2, step=0.01)), signals=["v(out)", "i(vdd)"]),
        dict(name="inverter: switching", libs=["psp103"], body=lv + "Vin in 0 pulse(0 1.2 50p 20p 20p 200p 500p)\n" + inv, ng="tran 1p 1n", es=("tran", dict(tstep=1e-12, tstop=1e-9)), signals=["v(out)"]),
        dict(name="inverter: frequency response", libs=["psp103"], body=lv + "Vin in 0 dc 0.57 ac 1\n" + inv, ng="ac dec 10 1meg 1000g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e12)), signals=["v(out)"]),
        dict(name="inverter: noise", libs=["psp103"], body=lv + "Vin in 0 dc 0.57 ac 1\n" + inv, ng="noise v(out) vin dec 5 1k 100g", es=("noise", dict(output="v(out)", source="vin", sweep="dec", points=5, fstart=1e3, fstop=1e11)), signals=["onoise"]),
        dict(name="differential amplifier: operating point", libs=["psp103"], body=lv + ota, ng="op", es=("op", {}), signals=["v(out)", "v(a)", "v(tail)", "v(nb)"]),
        dict(name="differential amplifier: frequency response", libs=["psp103"], body=lv + ota, ng="ac dec 10 1k 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e3, fstop=1e11)), signals=["v(out)"]),
        dict(name="differential amplifier: noise", libs=["psp103"], body=lv + ota, ng="noise v(out) vcm dec 5 10 10g", es=("noise", dict(output="v(out)", source="vcm", sweep="dec", points=5, fstart=10, fstop=1e10)), signals=["onoise"]),
        dict(name="ring of five library inverters: period", libs=["psp103"], body=std + ring, ng="tran 1p 1.5n uic", es=("tran", dict(tstep=1e-12, tstop=1.5e-9, uic=True)), signals=["v(n0)"], period=0.6),
        dict(name="library flip-flop: clock to output", libs=["psp103"], body=std + dff, ng="tran 2p 6n", es=("tran", dict(tstep=2e-12, tstop=6e-9)), signals=["v(q)"], delay=("v(clk)", "v(q)", 0.6)),
        dict(name="rf nmos (non-quasi-static model): frequency response", libs=["psp103", "psp103_nqs"], body=lv + "Vd dd 0 1.2\nRl dd d 500\nVg g 0 dc 0.7 ac 1\nXM1 d g 0 0 sg13_lv_nmos w=10u l=0.13u ng=4 m=1 rfmode=1\n", ng="ac dec 10 10meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e7, fstop=1e11)), signals=["v(d)", "i(vg)"]),
        dict(name="polysilicon resistors: current against voltage", libs=["r3_cmc"], body=res + "V1 a 0 1\nXr1 a b 0 rsil w=0.5u l=5u\nV2 b 0 0\nXr2 a c 0 rppd w=0.5u l=5u\nV3 c 0 0\nXr3 a d 0 rhigh w=0.5u l=5u\nV4 d 0 0\n", ng="dc V1 -2 2 0.05", es=("dc", dict(source="v1", start=-2, stop=2, step=0.05)), signals=["i(v2)", "i(v3)", "i(v4)"]),
        dict(name="polysilicon resistors: frequency response", libs=["r3_cmc"], body=res + "V1 a 0 dc 0.5 ac 1\nXr1 a b 0 rhigh w=0.5u l=20u\nC1 b 0 50f\n", ng="ac dec 10 1meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e11)), signals=["v(b)"]),
        dict(name="MOS varactor: admittance in depletion", libs=["psp103", "mosvar"], body=hv + "V1 g 0 dc -1 ac 1\nXv g w g 0 sg13_hv_svaricap w=3.74u l=0.3u Nx=4\nV2 w 0 0\n", ng="ac dec 10 1meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e11)), signals=["i(v2)"]),
        dict(name="MOS varactor: admittance in accumulation", libs=["psp103", "mosvar"], body=hv + "V1 g 0 dc 1 ac 1\nXv g w g 0 sg13_hv_svaricap w=3.74u l=0.3u Nx=4\nV2 w 0 0\n", ng="ac dec 10 1meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e11)), signals=["i(v2)"]),
        dict(name="MIM capacitor: frequency response", libs=[], body=cap + "V1 a 0 dc 1 ac 1\nR1 a b 1k\nXc b 0 cap_cmim w=7u l=7u\n", ng="ac dec 10 1meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e11)), signals=["v(b)"]),
        dict(name="RF MIM capacitor: frequency response", libs=[], body=cap + "V1 a 0 dc 1 ac 1\nR1 a b 1k\nXc b 0 0 cap_rfcmim w=10u l=10u\n", ng="ac dec 10 1meg 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e11)), signals=["v(b)"]),
        dict(name="antenna diodes: current against voltage", libs=[], body=dio + "V1 a 0 0.3\nXd1 0 a dantenna w=1u l=1u\nV2 a b 0\nXd2 b 0 dpantenna w=1u l=1u\n", ng="dc V1 -1.5 0.7 0.05", es=("dc", dict(source="v1", start=-1.5, stop=0.7, step=0.05)), signals=["i(v1)", "i(v2)"]),
        dict(name="ESD diodes at a pad: current against voltage", libs=["psp103"], body=esd + "Vdd vdd 0 3.3\nV1 pad 0 1\nXe1 vdd pad 0 diodevdd_2kv\nXe2 vdd pad 0 diodevss_2kv\n", ng="dc V1 -0.6 3.9 0.1", es=("dc", dict(source="v1", start=-0.6, stop=3.9, step=0.1)), signals=["i(v1)"]),
        dict(name="substrate tap: current against voltage", libs=["r3_cmc"], body=res + "V1 a 0 1\nXr a 0 ptap1 r=262 A=0.6e-12 Perim=3.2e-6\n", ng="dc V1 -1 1 0.1", es=("dc", dict(source="v1", start=-1, stop=1, step=0.1)), signals=["i(v1)"]),
    ]


def run_ngspice(case, tmp, osdi):
    out = tmp / "out.txt"
    kind = case["es"][0]
    names = ["onoise_spectrum" if kind == "noise" else s for s in case["signals"]]
    if case.get("delay"):
        names = [case["delay"][0], case["delay"][1]]
    load = "".join(f"pre_osdi {osdi / (lib + '.osdi')}\n" for lib in case["libs"])
    plot = "setplot noise1\n" if kind == "noise" else ""
    net = f"* {case['name']}\n{case['body']}{TIGHT}\n.control\n{load}set wr_singlescale\n{case['ng']}\n{plot}wrdata {out} {' '.join(names)}\n.endc\n.end\n"
    path = tmp / "case.cir"
    path.write_text(net)
    r = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=1800)
    if not out.exists():
        raise RuntimeError(f"ngspice failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    d = np.loadtxt(out, ndmin=2)
    out.unlink()
    n = len(names)
    if kind == "ac":   # scale, then (re, im) per signal
        return d[:, 0], [d[:, 1 + 2 * i] + 1j * d[:, 2 + 2 * i] for i in range(n)]
    return d[:, 0], [d[:, 1 + i] for i in range(n)]


def crossings(t, v, level, rising=True):
    """Times at which v crosses `level` in one direction."""
    s = v - level
    k = np.where((s[:-1] < 0) & (s[1:] >= 0) if rising else (s[:-1] > 0) & (s[1:] <= 0))[0]
    return t[k] + (t[k + 1] - t[k]) * (-s[k]) / (s[k + 1] - s[k])


def compare(case, tmp, osdi):
    x_ng, y_ng = run_ngspice(case, tmp, osdi)
    kind, kw = case["es"]
    ckt = es.Circuit(case["body"] + TIGHT, osdi=[str(osdi / (lib + ".osdi")) for lib in case["libs"]])
    res = getattr(ckt, kind)(**kw)
    if case.get("period"):
        # the period of the oscillation, from the last rising crossings of half the supply
        name = case["signals"][0]
        mine, theirs = crossings(res.sweep, res[name], case["period"]), crossings(x_ng, y_ng[0], case["period"])
        assert len(mine) >= 3 and len(theirs) >= 3, "the ring does not oscillate"
        pm, pt = np.diff(mine)[-1], np.diff(theirs)[-1]
        return [(f"period ({pm * 1e12:.2f} ps, ngspice {pt * 1e12:.2f} ps)", float(abs(pm - pt) / pt))]
    if case.get("delay"):
        a, b, level = case["delay"]
        def delay(t, clk, q):
            edges = crossings(t, clk, level)
            sw = np.sort(np.concatenate([crossings(t, q, level), crossings(t, q, level, rising=False)]))
            return np.array([sw[sw > e][0] - e for e in edges if np.any((sw > e) & (sw < e + 1e-9))])
        dm, dt = delay(res.sweep, res[a], res[b]), delay(x_ng, y_ng[0], y_ng[1])
        assert len(dm) == len(dt) and len(dm) >= 2, f"the flip-flop switches {len(dm)} times here and {len(dt)} times in ngspice"
        return [(f"delay ({', '.join(f'{d * 1e12:.2f}' for d in dm)} ps, ngspice {', '.join(f'{d * 1e12:.2f}' for d in dt)} ps)", float(np.max(np.abs(dm - dt) / dt)))]
    rows = []
    for name, ref in zip(case["signals"], y_ng):
        got = res[name]
        if kind == "noise":
            got = np.sqrt(got)      # ngspice writes the density in V/rtHz
        if kind == "op":
            ref = np.atleast_1d(ref)[-1]
            err, scale = abs(got - ref), max(abs(ref), 1e-12)
        elif kind == "tran":
            g = np.interp(x_ng, res.sweep, got)
            err, scale = np.max(np.abs(g - ref)), max(np.ptp(ref), 1e-12)
        else:
            n = min(len(got), len(ref))
            assert np.allclose(res.sweep[:n], x_ng[:n], rtol=1e-6, atol=1e-12), "the sweeps differ"
            err, scale = np.max(np.abs(got[:n] - ref[:n])), max(np.ptp(np.abs(ref)), np.max(np.abs(ref)) * 1e-3, 1e-30)
        rows.append((name, float(err / scale)))
    return rows


def counter(pdk, osdi, tmp, bits=4):
    """The counter example in both programs at their default tolerances."""
    body, periods = ihp_counter.netlist(pdk, bits)
    tstop = (periods + 1) * ihp_counter.PERIOD
    lib = osdi / "psp103.osdi"
    t0 = time.perf_counter()
    res = es.Circuit(body, osdi=[str(lib)]).tran(5e-12, tstop)
    mine = time.perf_counter() - t0
    out, net = tmp / "counter.txt", tmp / "counter.cir"
    signals = " ".join(["v(clk)"] + [f"v(q{k})" for k in range(bits)])
    net.write_text(f"* counter\n{body}\n.control\npre_osdi {lib}\nset wr_singlescale\ntran 5p {tstop}\nwrdata {out} {signals}\n.endc\n.end\n")
    t0 = time.perf_counter()
    r = subprocess.run(["ngspice", "-b", str(net)], capture_output=True, text=True, timeout=3600)
    theirs = time.perf_counter() - t0
    if not out.exists():
        raise RuntimeError(f"ngspice failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    d = np.loadtxt(out, ndmin=2)
    tn, clk, qn = d[:, 0], d[:, 1], [d[:, 2 + k] for k in range(bits)]
    qs = [res[f"v(q{k})"] for k in range(bits)]
    seen, ref = ihp_counter.counts(res.time, qs, periods), ihp_counter.counts(tn, qn, periods)
    assert seen == ref == [(p + 1) % 2**bits for p in range(periods)], f"the counts differ: {seen} here, {ref} in ngspice"
    dm, dt = ihp_counter.clock_to_output(res.time, res["v(clk)"], qs[-1]), ihp_counter.clock_to_output(tn, clk, qn[-1])
    assert len(dm) == len(dt) and len(dm) >= 1
    transistors = sum(1 for n in res.names if n.endswith("#noi)"))
    note = f"{transistors} transistors, {periods + 1} ns: {mine:.1f} s and {len(res.time)} time points, ngspice {theirs:.1f} s and {len(tn)}"
    return [(f"delay ({', '.join(f'{x * 1e12:.2f}' for x in dm)} ps, ngspice {', '.join(f'{x * 1e12:.2f}' for x in dt)} ps)", float(np.max(np.abs(dm - dt) / dt)))], note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdk", required=True, help="the folder ihp-sg13g2 of the kit")
    ap.add_argument("--osdi", help="the folder with the compiled libraries (default: libs.tech/ngspice/osdi of the kit)")
    ap.add_argument("--only", help="run the cases whose name holds this text")
    ap.add_argument("--json")
    a = ap.parse_args()
    pdk = Path(a.pdk).expanduser().resolve()
    osdi = Path(a.osdi).expanduser().resolve() if a.osdi else pdk / "libs.tech/ngspice/osdi"
    missing = [n for n in ("psp103", "psp103_nqs", "r3_cmc", "mosvar") if not (osdi / f"{n}.osdi").exists()]
    if missing:
        sys.exit(f"no {', '.join(m + '.osdi' for m in missing)} in {osdi}: compile the kit's Verilog-A models with OpenVAF (libs.tech/verilog-a/openvaf-compile-va.sh)")
    version = subprocess.run(["ngspice", "--version"], capture_output=True, text=True).stdout.split("\n")[1].strip()
    print(f"electronsim {es.__version__} against {version}, IHP SG13G2, OSDI {es.osdi_modules(str(osdi / 'psp103.osdi'))['osdi']}")
    report, worst = [], 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases(pdk):
            if a.only and a.only not in case["name"]:
                continue
            try:
                rows = compare(case, Path(tmp), osdi)
            except Exception as e:  # noqa: BLE001
                print(f"  {case['name']:<52} ERROR {str(e)[:300]}")
                report.append(dict(case=case["name"], error=str(e)))
                worst = float("inf")
                continue
            for name, dev in rows:
                print(f"  {case['name']:<52} {name:<12} {100 * dev:9.5f} %")
                report.append(dict(case=case["name"], signal=name, deviation=dev))
                worst = max(worst, dev)
        name = "counter of library cells, default tolerances"
        if not a.only or a.only in name:
            try:
                rows, note = counter(pdk, osdi, Path(tmp))
                for label, dev in rows:
                    print(f"  {name:<52} {label:<12} {100 * dev:9.5f} %")
                    report.append(dict(case=name, signal=label, deviation=dev, note=note))
                    worst = max(worst, dev)
                print(f"  {'':<52} {note}")
            except Exception as e:  # noqa: BLE001
                print(f"  {name:<52} ERROR {str(e)[:300]}")
                report.append(dict(case=name, error=str(e)))
                worst = float("inf")
    print(f"largest deviation: {100 * worst:.4f} %")
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
