#!/usr/bin/env python3
"""A synchronous counter made of the standard cells of the IHP SG13G2 open
kit (130 nm BiCMOS), every transistor a PSP 103 model compiled from
Verilog-A.

    python examples/ihp_counter.py --pdk PDK_ROOT/ihp-sg13g2 [--osdi DIR] [--bits 4] [--plot counter.png]

The kit is not part of electronsim: get it from
github.com/IHP-GmbH/IHP-Open-PDK and compile its Verilog-A models with
OpenVAF (`libs.tech/verilog-a/openvaf-compile-va.sh` writes them to
`libs.tech/ngspice/osdi`, which is where this script looks unless `--osdi`
names another folder).

The counter is the kit's own cells wired as a textbook incrementer: one
flip-flop with reset per bit (`sg13g2_dfrbp_1`), bit 0 fed from its inverted
output, the others from an exclusive-or of their output with the AND of all
lower bits. It is reset, then clocked at 1 GHz; the script reads the count
in the middle of every period and reports the delay from the clock to the
last bit. The netlist electronsim gets is the kit's files as they are: the
corner library, the cell library, and these few lines.
"""

import argparse
import time
from pathlib import Path

import numpy as np

import electronsim as es

VDD = 1.2
PERIOD = 1e-9


def netlist(pdk, bits=4, periods=None, *, models=None, period=PERIOD, clock_ramp=50e-12, load=2e-15, vdd=VDD):
    """The counter of `bits` bits for `periods` clock periods (two more than a full round by default)."""
    pdk = Path(pdk)
    periods = periods or 2**bits + 2
    lines = [
        models or f'.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt',
        f'.include "{pdk}/libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"',
        f"Vdd vdd 0 {vdd}",
        # the reset is let go a quarter of a period before the first rising edge
        f"Vrst rb 0 pwl(0 0 {0.25 * period} 0 {0.25 * period + 50e-12} {vdd})",
        f"Vclk clk 0 pulse(0 {vdd} {0.5 * period} {clock_ramp} {clock_ramp} {0.5 * period - clock_ramp} {period})",
    ]
    for k in range(bits):
        lines.append(f"Xff{k} q{k} qn{k} clk d{k} rb vdd 0 sg13g2_dfrbp_1")
        lines.append(f"Cq{k} q{k} 0 {load}")
    # the carries: c1 = q0, c2 = q0 q1, ...
    lines.append("Xbuf0 d0 qn0 vdd 0 sg13g2_buf_1")
    carry = "q0"
    for k in range(1, bits):
        lines.append(f"Xx{k} d{k} q{k} {carry} vdd 0 sg13g2_xor2_1")
        if k + 1 < bits:
            lines.append(f"Xa{k} c{k + 1} {carry} q{k} vdd 0 sg13g2_and2_1")
            carry = f"c{k + 1}"
    return "\n".join(lines) + "\n", periods


def osdi_libraries(pdk, osdi=None):
    folder = Path(osdi) if osdi else Path(pdk) / "libs.tech/ngspice/osdi"
    lib = folder / "psp103.osdi"
    if not lib.exists():
        raise SystemExit(f"no psp103.osdi in {folder}: compile the kit's Verilog-A models with OpenVAF (libs.tech/verilog-a/openvaf-compile-va.sh)")
    return [str(lib)]


def counts(time_, outputs, periods):
    """The number the outputs spell in the middle of each clock-low half period (after the edge has settled)."""
    out = []
    for p in range(periods):
        t = (p + 1.25) * PERIOD
        out.append(sum((np.interp(t, time_, q) > VDD / 2) << k for k, q in enumerate(outputs)))
    return out


def crossings(t, v, level=VDD / 2, rising=None):
    """Times at which `v` crosses `level` (between two time points: on the straight line through them)."""
    s = v - level
    up, down = (s[:-1] < 0) & (s[1:] >= 0), (s[:-1] >= 0) & (s[1:] < 0)
    k = np.where(up if rising else down if rising is False else up | down)[0]
    return t[k] + (t[k + 1] - t[k]) * (-s[k]) / (s[k + 1] - s[k])


def clock_to_output(time_, clk, q, level=VDD/2):
    """Delays from the rising clock edges to the changes of `q` that follow them."""
    edges = crossings(time_, clk, level, rising=True)
    sw = crossings(time_, q, level)
    return np.array([sw[sw > e][0] - e for e in edges if np.any((sw > e) & (sw < e + 0.5 * PERIOD))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdk", required=True, help="the folder ihp-sg13g2 of the kit")
    ap.add_argument("--osdi", help="the folder with psp103.osdi (default: libs.tech/ngspice/osdi of the kit)")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--plot", help="write the waveforms to this image")
    a = ap.parse_args()
    body, periods = netlist(a.pdk, a.bits)
    t0 = time.perf_counter()
    ckt = es.Circuit(body, osdi=osdi_libraries(a.pdk, a.osdi))
    res = ckt.tran(5e-12, (periods + 1) * PERIOD)
    seconds = time.perf_counter() - t0
    outputs = [res[f"v(q{k})"] for k in range(a.bits)]
    seen = counts(res.time, outputs, periods)
    devices = sum(1 for n in res.names if n.endswith("#noi)"))
    print(f"{a.bits}-bit counter of IHP SG13G2 cells: {devices} PSP 103 transistors, {len(res.names)} unknowns, {periods + 1} ns in {len(res.time)} time points, {seconds:.1f} s")
    print("count in each period:", " ".join(str(c) for c in seen))
    want = [(p + 1) % 2**a.bits for p in range(periods)]
    assert seen == want, f"the counter should read {want}"
    d = clock_to_output(res.time, res["v(clk)"], outputs[-1])
    print(f"clock to the last bit: {', '.join(f'{x * 1e12:.1f}' for x in d)} ps")
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.plot(res.time * 1e9, res["v(clk)"] + 1.5 * a.bits, lw=0.8, color="0.5", label="clk")
        for k, q in enumerate(outputs):
            ax.plot(res.time * 1e9, q + 1.5 * (a.bits - 1 - k), lw=1.0, label=f"q{k}")
        ax.set_xlabel("time (ns)")
        ax.set_yticks([])
        ax.legend(loc="upper right", ncol=a.bits + 1, fontsize=8, frameon=False)
        ax.set_title(f"{a.bits}-bit counter of IHP SG13G2 standard cells, PSP 103 models")
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print("wrote", a.plot)


if __name__ == "__main__":
    main()
