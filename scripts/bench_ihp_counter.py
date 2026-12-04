#!/usr/bin/env python3
"""Time the counter of `examples/ihp_counter.py` (IHP SG13G2 standard cells,
PSP 103 transistors compiled by OpenVAF) with several numbers of threads for
the model evaluations, and in ngspice when it is installed.

    python scripts/bench_ihp_counter.py --pdk PDK_ROOT/ihp-sg13g2 [--osdi DIR] [--bits 4] [--threads 1,2,4,8,16]

Each electronsim run is a process of its own (the number of threads is read
once, from `ELECTRONSIM_THREADS`). Times are the best of three, from the
text of the netlist to the end of the transient analysis (reading the kit's
files included) and of the transient analysis alone. ngspice runs the same
netlist with the same library and its own threads; its time is that of its
process.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))
import ihp_counter  # noqa: E402

ONE_RUN = """
import sys, time
sys.path.insert(0, {examples!r})
import electronsim as es
import ihp_counter
body, periods = ihp_counter.netlist({pdk!r}, {bits})
best, whole = 1e9, 1e9
for _ in range(3):
    t0 = time.perf_counter()
    ckt = es.Circuit(body, osdi={osdi!r})
    t1 = time.perf_counter()
    res = ckt.tran(5e-12, (periods + 1) * ihp_counter.PERIOD)
    t2 = time.perf_counter()
    best, whole = min(best, t2 - t1), min(whole, t2 - t0)
print(best, whole, len(res.time), sum(1 for n in res.names if n.endswith("#noi)")))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdk", required=True)
    ap.add_argument("--osdi")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--threads", default="1,2,4,8,16")
    a = ap.parse_args()
    pdk = str(Path(a.pdk).expanduser().resolve())
    osdi = ihp_counter.osdi_libraries(pdk, a.osdi)
    code = ONE_RUN.format(examples=str(HERE.parent / "examples"), pdk=pdk, bits=a.bits, osdi=osdi)
    print(f"counter of {a.bits} bits, {os.cpu_count()} hardware threads")
    for n in [None] + [int(x) for x in a.threads.split(",")]:
        env = dict(os.environ)
        env.pop("ELECTRONSIM_THREADS", None)
        if n is not None:
            env["ELECTRONSIM_THREADS"] = str(n)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout.split()
        label = "as it comes" if n is None else f"{n} thread{'s' if n > 1 else ''}"
        print(f"  electronsim, {label:<12} {float(out[1]):6.2f} s, of which the transient {float(out[0]):6.2f} s   ({out[3]} transistors, {out[2]} time points)")
    if shutil.which("ngspice"):
        body, periods = ihp_counter.netlist(pdk, a.bits)
        with tempfile.TemporaryDirectory() as tmp:
            net = Path(tmp) / "counter.cir"
            net.write_text(f"* counter\n{body}\n.control\npre_osdi {osdi[0]}\ntran 5p {(periods + 1) * ihp_counter.PERIOD}\n.endc\n.end\n")
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                subprocess.run(["ngspice", "-b", str(net)], capture_output=True, text=True, check=True)
                best = min(best, time.perf_counter() - t0)
        print(f"  ngspice                   {best:6.2f} s")


if __name__ == "__main__":
    main()
