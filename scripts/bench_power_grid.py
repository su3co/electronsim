#!/usr/bin/env python3
"""Time the supply mesh of `examples/power_grid.py` in electronsim and, when
it is installed, in ngspice.

    python scripts/bench_power_grid.py [N]        # a mesh of N x N nodes, 100 by default

Three analyses run on the same netlist: the operating point, 41 frequencies,
and 8 ns of the wake-up. Each time is that of the whole run from the text of
the netlist (reading it included); ngspice runs once with KLU, its solver
for large circuits, as a process of its own. The last line is the largest
difference of the two transients at the hot spot, relative to the range of
the signal.
"""

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import electronsim as es

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import power_grid  # noqa: E402

ANALYSES = (
    ("operating point", "op", lambda c: c.op()),
    ("41 frequencies", "ac dec 10 1meg 10g", lambda c: c.ac("dec", 10, 1e6, 1e10)),
    ("8 ns of the wake-up", "tran 5p 8n", lambda c: c.tran(5e-12, 8e-9)),
)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    body, node = power_grid.netlist(n), f"v({power_grid.hot_node(n)})"
    print(f"supply mesh of {n} x {n} nodes, {len(es.Circuit(body).op().names)} unknowns")
    ngspice = shutil.which("ngspice")
    with tempfile.TemporaryDirectory() as tmp:
        for label, line, run in ANALYSES:
            t = time.perf_counter()
            res = run(es.Circuit(body))
            mine = time.perf_counter() - t
            if not ngspice:
                print(f"  {label:<22} electronsim {mine:7.2f} s")
                continue
            out = Path(tmp) / "out.txt"
            net = Path(tmp) / "grid.cir"
            net.write_text(f"* supply mesh\n{body}.options klu\n.control\nset wr_singlescale\n{line}\nwrdata {out} {node}\n.endc\n.end\n")
            t = time.perf_counter()
            subprocess.run([ngspice, "-b", str(net)], capture_output=True, text=True, check=True)
            theirs = time.perf_counter() - t
            print(f"  {label:<22} electronsim {mine:7.2f} s   ngspice with KLU {theirs:7.2f} s")
            if line.startswith("tran"):
                d = np.loadtxt(out, ndmin=2)
                dev = abs(np.interp(d[:, 0], res.time, res[node]) - d[:, 1]).max() / np.ptp(d[:, 1])
                print(f"  the two transients differ by {100 * dev:.4f} % of the range of the signal")


if __name__ == "__main__":
    main()
