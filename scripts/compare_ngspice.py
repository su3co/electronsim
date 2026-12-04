#!/usr/bin/env python3
"""Compare electronsim with ngspice on a set of circuits.

    python scripts/compare_ngspice.py [--json OUT.json]

Each case is a netlist body, one analysis and the signals to compare. ngspice
runs in batch mode and writes the signals with `wrdata`; electronsim runs the
same body through its Python API. The largest deviation of each signal is
reported relative to the signal's range. Needs `ngspice` on the PATH.

Three cases are the supply network of `examples/power_grid.py`: a mesh of
100 x 100 nodes, whose matrix electronsim gives to the sparse LU for meshes,
and one of 40 x 40 on which that factorisation is asked for with
`.options solver=general` (the transient of the large one takes ngspice
twenty seconds with KLU: `scripts/bench_power_grid.py` runs it).

The OSDI cases load a library into both programs: the two models
written by hand in `crates/osdi-testmodels`, as a library of version 0.3 of
the interface and as one of version 0.4 (build them first:
`cargo build --release -p osdi-testmodels -p osdi-testmodels-v04`). They are
skipped when a library is not built, or when the installed ngspice does not
read that version.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import electronsim as es

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import power_grid  # noqa: E402

MODELS = """
.model dm d (is=2e-14 n=1.1 rs=2 cjo=3p vj=0.8 m=0.4 tt=5n bv=40 ibv=1m)
.model qn npn (is=2e-15 bf=150 br=3 vaf=80 ikf=0.08 ise=2e-13 ne=1.7 rb=120 rc=15 re=1 cje=2p vje=0.8 mje=0.35 cjc=1p vjc=0.7 mjc=0.3 tf=0.4n tr=20n)
.model nch nmos (level=1 vto=0.7 kp=110u gamma=0.45 phi=0.7 lambda=0.04 tox=14n cgso=0.25n cgdo=0.25n cgbo=0.1n cj=0.5m mj=0.5 cjsw=0.3n mjsw=0.33 pb=0.8 is=1e-14)
.model pch pmos (level=1 vto=-0.9 kp=45u gamma=0.5 phi=0.7 lambda=0.05 tox=14n cgso=0.25n cgdo=0.25n cgbo=0.1n cj=0.6m mj=0.5 cjsw=0.35n mjsw=0.33 pb=0.8 is=1e-14)
"""

# models of the OSDI test library (a diode with series resistance, a square-law MOSFET);
# both programs iterate to a tight tolerance: ngspice checks only node voltages for OSDI devices
OSDI_MODELS = """
.model dosdi es_diode is=2e-14 n=1.1 rs=2 cj0=3p tt=5n kf=1e-14
.model nosdi es_mos type=1 vto=0.7 kp=110u lambda=0.04 cgso=0.25n cgdo=0.25n
.model posdi es_mos type=-1 vto=-0.9 kp=45u lambda=0.05 cgso=0.25n cgdo=0.25n
.options reltol=1e-6
"""
INVERTER = "Vdd vdd 0 3.3\nN1 out in 0 0 nosdi w=2u l=0.5u\nN2 out in vdd vdd posdi w=5u l=0.5u\nCl out 0 30f\n"


def osdi_library(stem="osdi_testmodels"):
    root = Path(__file__).resolve().parents[1]
    for profile in ("release", "debug"):
        for name in (f"lib{stem}.so", f"lib{stem}.dylib", f"{stem}.dll"):
            if (root / "target" / profile / name).is_file():
                return root / "target" / profile / name
    return None


class NotLoaded(Exception):
    """ngspice does not read the OSDI library (its version of the interface)."""


CASES = [
    dict(name="diode dc sweep", body="V1 in 0 1\nR1 in a 100\nD1 a 0 dm\n", ng="dc V1 -2 2 0.05", es=("dc", dict(source="v1", start=-2, stop=2, step=0.05)), signals=["v(a)"]),
    dict(name="bjt amplifier operating point", body="Vcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b 100k\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\n", ng="op", es=("op", {}), signals=["v(b)", "v(c)", "v(e)"]),
    dict(name="bjt amplifier frequency response", body="Vcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b 100k\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\n", ng="ac dec 10 10 100meg", es=("ac", dict(sweep="dec", points=10, fstart=10, fstop=100e6)), signals=["v(c)"]),
    dict(name="nmos output characteristics", body="Vd d 0 1\nVg g 0 2\nVb b 0 -0.5\nM1 d g 0 b nch w=10u l=1u\n", ng="dc Vd 0 3.3 0.05", es=("dc", dict(source="vd", start=0, stop=3.3, step=0.05)), signals=["i(vd)"]),
    dict(name="cmos inverter transfer curve", body="Vdd vdd 0 3.3\nVin in 0 0\nM1 out in 0 0 nch w=2u l=0.5u\nM2 out in vdd vdd pch w=5u l=0.5u\n", ng="dc Vin 0 3.3 0.02", es=("dc", dict(source="vin", start=0, stop=3.3, step=0.02)), signals=["v(out)"]),
    dict(name="common-source amplifier frequency response", body="Vdd vdd 0 3.3\nVin in 0 dc 1.0 ac 1\nRd vdd out 20k\nM1 out in 0 0 nch w=20u l=1u ad=20p as=20p pd=24u ps=24u\nCl out 0 50f\n", ng="ac dec 10 1k 10g", es=("ac", dict(sweep="dec", points=10, fstart=1e3, fstop=1e10)), signals=["v(out)"]),
    dict(name="rlc step response", body="V1 in 0 pulse(0 1 1n 1n 1n 1 2)\nR1 in a 20\nL1 a out 1u\nC1 out 0 100p\n", ng="tran 0.05n 60n", es=("tran", dict(tstep=0.05e-9, tstop=60e-9)), signals=["v(out)"]),
    dict(name="diode rectifier with a filter", body="V1 in 0 sin(0 5 1meg)\nD1 in out dm\nR1 out 0 1k\nC1 out 0 1n\n", ng="tran 2n 4u", es=("tran", dict(tstep=2e-9, tstop=4e-6)), signals=["v(out)"]),
    dict(name="cmos inverter switching", body="Vdd vdd 0 3.3\nVin in 0 pulse(0 3.3 0.2n 0.1n 0.1n 1n 2.4n)\nM1 out in 0 0 nch w=2u l=0.5u ad=2p as=2p pd=6u ps=6u\nM2 out in vdd vdd pch w=5u l=0.5u ad=5p as=5p pd=12u ps=12u\nCl out 0 30f\n", ng="tran 5p 5n", es=("tran", dict(tstep=5e-12, tstop=5e-9)), signals=["v(out)"]),
    dict(name="bjt switching", body="Vcc vcc 0 5\nVin in 0 pulse(0 3 2n 1n 1n 20n 60n)\nRb in b 4.7k\nRc vcc c 1k\nQ1 c b 0 qn\n", ng="tran 0.1n 60n", es=("tran", dict(tstep=0.1e-9, tstop=60e-9)), signals=["v(c)"]),
    dict(name="transmission line: step into a mismatched line", body="V1 in 0 pulse(0 1 0 10p 10p 1 2)\nRs in a 25\nT1 a 0 b 0 z0=50 td=1n\nRl b 0 100\n", ng="tran 10p 8n 0 10p", es=("tran", dict(tstep=10e-12, tstop=8e-9, tmax=10e-12)), signals=["v(a)", "v(b)"]),
    dict(name="transmission line: frequency response with a reactive load", body="V1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\nC1 b 0 1p\n", ng="ac dec 50 10meg 10g", es=("ac", dict(sweep="dec", points=50, fstart=10e6, fstop=10e9)), signals=["v(a)", "v(b)"]),
    dict(name="formula sources: product, cubic and limiter", body="V1 a 0 1\nV2 b 0 0.7\nB1 m 0 V = v(a)*v(b) + 0.1*v(a)*v(a)*v(a)\nR1 m 0 1k\nB2 0 l I = 1m*tanh(3*v(a))\nR2 l 0 1k\n", ng="dc V1 -2 2 0.05", es=("dc", dict(source="v1", start=-2, stop=2, step=0.05)), signals=["v(m)", "v(l)"]),
    dict(name="polynomial sources (E and F with POLY)", body="V1 a 0 1\nV2 b 0 2\nE1 o 0 poly(2) a 0 b 0 0.5 1 2 0.1 0.2 0.3\nR1 o 0 1k\nVs a s 0\nRs s 0 1k\nF1 0 f poly(1) Vs 1m 2 300\nRf f 0 1k\n", ng="dc V1 -1 1 0.05", es=("dc", dict(source="v1", start=-1, stop=1, step=0.05)), signals=["v(o)", "v(f)"]),
    dict(name="S-parameters: LC network between a 50 and a 75 ohm port", body="V1 in 0 dc 0 ac 1 portnum 1 z0 50\nR1 in mid 25\nC1 mid 0 10p\nL1 mid out 20n\nV2 out 0 dc 0 portnum 2 z0 75\n", ng="sp dec 20 10meg 3g",
         es=("sp", dict(sweep="dec", points=20, fstart=10e6, fstop=3e9)), signals=["s11", "s21", "s12", "s22"]),
    dict(name="S-parameters: common-source amplifier", body="Vdd vdd 0 3.3\nV1 in 0 dc 1.0 portnum 1\nCg in g 1n\nRb g bias 100k\nVb bias 0 1.0\nM1 d g 0 0 nch w=40u l=0.5u ad=40p as=40p pd=42u ps=42u\nLd vdd d 20n\nRd vdd d 300\nCo d out 1n\nV2 out 0 dc 0 portnum 2\n", ng="sp dec 20 10meg 10g",
         es=("sp", dict(sweep="dec", points=20, fstart=10e6, fstop=10e9)), signals=["s11", "s21", "s12", "s22"]),
    dict(name="OSDI diode: dc sweep", osdi=True, body="V1 in 0 1\nR1 in a 100\nN1 a 0 dosdi\n", ng="dc V1 -2 2 0.05", es=("dc", dict(source="v1", start=-2, stop=2, step=0.05)), signals=["v(a)"]),
    dict(name="OSDI diode: frequency response", osdi=True, body="V1 in 0 dc 0.8 ac 1\nR1 in a 100\nN1 a 0 dosdi\n", ng="ac dec 10 10k 10g", es=("ac", dict(sweep="dec", points=10, fstart=1e4, fstop=1e10)), signals=["v(a)"]),
    # ngspice 42 integrates this one wrongly (its output leaves the supply range by orders of
    # magnitude); ngspice 45 gives the curve of the built-in diode, as electronsim does
    dict(name="OSDI diode: turn-off with stored charge", osdi=True, ngspice_min=45, body="V1 in 0 pulse(5 -5 20n 1n 1n 100n 200n)\nR1 in a 1k\nN1 a 0 dosdi\n", ng="tran 0.2n 80n", es=("tran", dict(tstep=0.2e-9, tstop=80e-9)), signals=["v(a)"]),
    dict(name="OSDI diode: noise", osdi=True, body="V1 in 0 dc 2 ac 1\nR1 in out 1k\nN1 out 0 dosdi\nC1 out 0 10p\n", ng="noise v(out) v1 dec 5 10 100meg", es=("noise", dict(output="v(out)", source="v1", sweep="dec", points=5, fstart=10, fstop=100e6)), signals=["onoise"]),
    dict(name="OSDI inverter: transfer curve", osdi=True, body="Vin in 0 0\n" + INVERTER, ng="dc Vin 0 3.3 0.02", es=("dc", dict(source="vin", start=0, stop=3.3, step=0.02)), signals=["v(out)"]),
    dict(name="OSDI inverter: frequency response", osdi=True, body="Vin in 0 dc 1.55 ac 1\n" + INVERTER, ng="ac dec 10 1k 100g", es=("ac", dict(sweep="dec", points=10, fstart=1e3, fstop=1e11)), signals=["v(out)"]),
    dict(name="OSDI inverter: switching", osdi=True, body="Vin in 0 pulse(0 3.3 0.2n 0.1n 0.1n 1n 2.4n)\n" + INVERTER, ng="tran 5p 5n", es=("tran", dict(tstep=5e-12, tstop=5e-9)), signals=["v(out)"]),
    dict(name="power grid, 100 x 100: static voltages", body=power_grid.netlist(100), ng="op", es=("op", {}), signals=[f"v({power_grid.hot_node(100)})", "v(n0_0)", "v(n50_50)"]),
    dict(name="power grid, 100 x 100: impedance", body=power_grid.netlist(100), ng="ac dec 10 1meg 10g", es=("ac", dict(sweep="dec", points=10, fstart=1e6, fstop=1e10)), signals=[f"v({power_grid.hot_node(100)})", "v(n0_0)"]),
    dict(name="power grid, 40 x 40: wake-up", body=power_grid.netlist(40), es_only=".options solver=general\n", ng="tran 5p 6n", es=("tran", dict(tstep=5e-12, tstop=6e-9)), signals=[f"v({power_grid.hot_node(40)})", "v(n0_0)"]),
    dict(name="formula source in a feedback loop (transient)", body="V1 in 0 sin(0 1 1meg)\nR1 in x 1k\nC1 x 0 100p\nB1 y 0 V = 2*v(x) - 0.5*v(x)*v(x)*v(x)\nR2 y z 2k\nC2 z 0 50p\nG1 x 0 cur = '0.1m*v(z)'\n", ng="tran 2n 4u", es=("tran", dict(tstep=2e-9, tstop=4e-6)), signals=["v(x)", "v(z)"]),
]


def run_ngspice(case, tmp, library=None):
    out = tmp / "out.txt"
    kind = case["es"][0]
    # ngspice names an S-parameter S_2_1, and keeps the noise densities (V/rtHz) in a plot of their own
    names = [f"S_{s[1]}_{s[2]}" if kind == "sp" else "onoise_spectrum" if kind == "noise" else s for s in case["signals"]]
    load = f"pre_osdi {library}\n" if library else ""
    plot = "setplot noise1\n" if kind == "noise" else ""
    net = f"* {case['name']}\n{case['body']}{MODELS}{OSDI_MODELS if library else ''}\n.control\n{load}set wr_singlescale\n{case['ng']}\n{plot}wrdata {out} {' '.join(names)}\n.endc\n.end\n"
    path = tmp / "case.cir"
    path.write_text(net)
    r = subprocess.run(["ngspice", "-b", str(path)], capture_output=True, text=True, timeout=300)
    if library and "couldn't be loaded" in r.stdout + r.stderr:
        raise NotLoaded((r.stdout + r.stderr).strip().splitlines()[0])
    if not out.exists():
        raise RuntimeError(f"ngspice failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    d = np.loadtxt(out, ndmin=2)
    out.unlink()
    kind = case["es"][0]
    if kind in ("ac", "sp"):   # scale, then (re, im) per signal
        return d[:, 0], [d[:, 1 + 2 * i] + 1j * d[:, 2 + 2 * i] for i in range(len(case["signals"]))]
    return d[:, 0], [d[:, 1 + i] for i in range(len(case["signals"]))]


def compare(case, tmp, library=None):
    x_ng, y_ng = run_ngspice(case, tmp, library)
    kind, kw = case["es"]
    ckt = es.Circuit(case["body"] + case.get("es_only", "") + MODELS + (OSDI_MODELS if library else ""), osdi=[library] if library else ())
    res = ckt.sparameters(None, **kw) if kind == "sp" else getattr(ckt, kind)(**kw)
    rows = []
    for name, ref in zip(case["signals"], y_ng):
        got = res[name]
        if kind == "noise":
            got = np.sqrt(got)      # ngspice writes the density in V/rtHz
        if kind == "op":
            ref = np.atleast_1d(ref)[-1]
            err, scale = abs(got - ref), max(abs(ref), 1e-12)
        elif kind == "tran":
            # compare on ngspice's time points
            g = np.interp(x_ng, res.sweep, got)
            err, scale = np.max(np.abs(g - ref)), max(np.ptp(ref), 1e-12)
        else:
            n = min(len(got), len(ref))
            sweep = res.frequency if kind == "sp" else res.sweep
            assert np.allclose(sweep[:n], x_ng[:n], rtol=1e-6, atol=1e-12), "the sweeps differ"
            err, scale = np.max(np.abs(got[:n] - ref[:n])), max(np.ptp(np.abs(ref)), np.max(np.abs(ref)) * 1e-3, 1e-12)
        rows.append((name, float(err / scale)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    version = subprocess.run(["ngspice", "--version"], capture_output=True, text=True).stdout.split("\n")[1].strip()
    print(f"electronsim {es.__version__} against {version}")
    found = re.search(r"ngspice-(\d+)", version)
    major = int(found.group(1)) if found else 0
    report = []
    worst = 0.0
    # the OSDI cases run once per version of the interface that is built
    libraries = [(v, osdi_library(stem)) for v, stem in (("0.3", "osdi_testmodels"), ("0.4", "osdi_testmodels_v04"))]
    for v, lib in libraries:
        if lib is None:
            print(f"  (the OSDI {v} cases are skipped: build the test libraries with `cargo build --release -p osdi-testmodels -p osdi-testmodels-v04`)")
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as libdir:
        # ngspice takes a library by a name that ends in .osdi; one copy for the whole run
        # (a loaded library must not be written over)
        copies = []
        for v, lib in libraries:
            if lib is not None:
                copy = Path(libdir) / f"testmodels-{v}.osdi"
                copy.write_bytes(lib.read_bytes())
                copies.append((v, copy))
        unread = set()
        runs = []
        for case in CASES:
            if case.get("osdi"):
                runs += [({**case, "name": case["name"].replace("OSDI", f"OSDI {v}")}, copy, v) for v, copy in copies]
            else:
                runs.append((case, None, None))
        for case, library, v in runs:
            if v in unread:
                continue
            if case.get("ngspice_min", 0) > major:
                print(f"  ({case['name']} is skipped: it is compared with ngspice {case['ngspice_min']} or later)")
                continue
            try:
                rows = compare(case, Path(tmp), library)
            except NotLoaded as e:
                print(f"  (the OSDI {v} cases are skipped: {e})")
                unread.add(v)
                continue
            except Exception as e:  # noqa: BLE001
                print(f"  {case['name']:<46} ERROR {e}")
                report.append(dict(case=case["name"], error=str(e)))
                worst = float("inf")
                continue
            for name, dev in rows:
                print(f"  {case['name']:<46} {name:<8} deviation {100 * dev:8.4f} % of range")
                report.append(dict(case=case["name"], signal=name, deviation=dev))
                worst = max(worst, dev)
    if a.json:
        Path(a.json).write_text(json.dumps(dict(ngspice=version, electronsim=es.__version__, cases=report), indent=1))
    print(f"largest deviation: {100 * worst:.4f} %")
    diode_conductance()
    return 0 if worst < 0.02 else 1


def diode_conductance():
    """One number of ngspice that electronsim does not reproduce: the
    small-signal conductance of a diode with a recombination current, which
    in ngspice is not the slope of its own DC curve (its derivative of the
    depletion-width factor leaves out a term). Prints the three numbers."""
    model = ".model dr d (is=1e-15 n=1 isr=1e-11 nr=2 vj=0.7 m=0.4 cjo=1p ik=5m)\n.options reltol=1e-9 abstol=1e-18 gmin=1e-15\n"
    bias, h = 0.2, 1e-4

    def ngspice(body, analysis, complex_=False):
        with tempfile.TemporaryDirectory() as tmp:
            out, net = Path(tmp) / "out.txt", Path(tmp) / "case.cir"
            net.write_text(f"* diode\n{body}{model}\n.control\nset wr_singlescale\n{analysis}\nwrdata {out} i(v1)\n.endc\n.end\n")
            subprocess.run(["ngspice", "-b", str(net)], capture_output=True, text=True, timeout=300)
            d = np.loadtxt(out, ndmin=2)
        return d[:, 1] + 1j * d[:, 2] if complex_ else d[:, 1]

    i = ngspice(f"V1 a 0 {bias}\nD1 a 0 dr\n", f"dc v1 {bias - h} {bias + h} {h}")
    slope = -(i[2] - i[0]) / (2 * h)
    body = f"V1 a 0 dc {bias} ac 1\nD1 a 0 dr\n"
    theirs = -ngspice(body, "ac lin 1 1k 1k", complex_=True)[0].real
    mine = -es.Circuit(body + model).ac("lin", 1, 1e3, 1e3)["i(v1)"][0].real
    print(f"a diode with a recombination current at {bias} V: the slope of ngspice's DC curve is {slope:.4e} S, its small-signal conductance {theirs:.4e} S; electronsim's small-signal conductance is {mine:.4e} S")


if __name__ == "__main__":
    sys.exit(main())
