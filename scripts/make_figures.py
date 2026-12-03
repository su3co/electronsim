#!/usr/bin/env python3
"""Draw the figures of the documentation, once per theme.

    python scripts/make_figures.py

Writes `docs/img/<name>.svg` (light page) and `<name>_dark.svg`. Every curve
is computed here; the comparison figure also runs ngspice.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": dict(paper="#ffffff", ink="#16191f", ink2="#3d424d", grid="#dfe2e7", accent="#7a3fa0", accent2="#b4531f"),
    "dark": dict(paper="#0c0e12", ink="#eceef2", ink2="#a9afbb", grid="#232831", accent="#c79bf2", accent2="#ffa06b"),
}


def style(t):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 11, "figure.facecolor": t["paper"], "axes.facecolor": t["paper"], "savefig.facecolor": t["paper"],
        "axes.edgecolor": t["ink2"], "axes.labelcolor": t["ink"], "xtick.color": t["ink"], "ytick.color": t["ink"], "text.color": t["ink"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.8, "legend.frameon": False, "svg.fonttype": "path",
    })


def compute():
    import bandgap_monte_carlo
    import cmos_inverter
    import compare_ngspice as cn
    import electronsim as es

    d = {"inv": cmos_inverter.run()}
    ckt = es.Circuit(bandgap_monte_carlo.NETLIST)
    d["mc"] = -ckt.monte_carlo(4000, "op", signals=["i(vout)"], seed=7)["i(vout)"][:, 0]
    # two comparison cases with their ngspice curves
    with tempfile.TemporaryDirectory() as tmp:
        for key, name in (("ac", "bjt amplifier frequency response"), ("tran", "cmos inverter switching")):
            case = next(c for c in cn.CASES if c["name"] == name)
            x, y = cn.run_ngspice(case, Path(tmp))
            kind, kw = case["es"]
            res = getattr(es.Circuit(case["body"] + cn.MODELS), kind)(**kw)
            d[key] = (x, y[0], res.sweep, res[case["signals"][0]])
    import gyroscope_readout
    import pcb_termination

    d["lines"], _ = pcb_termination.run()
    d["gyro"], _ = gyroscope_readout.run()
    return d


def draw(d, theme):
    t = THEMES[theme]
    style(t)
    suffix = "_dark" if theme == "dark" else ""

    inv = d["inv"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.0))
    a.plot(inv["dc"].sweep, inv["dc"]["v(out)"], color=t["accent"])
    a.set_xlabel("input (V)")
    a.set_ylabel("output (V)")
    tr = inv["tran"]
    b.plot(tr.time * 1e9, tr["v(in)"], color=t["ink2"], lw=1.2, label="input")
    b.plot(tr.time * 1e9, tr["v(out)"], color=t["accent"], label="output")
    b.set_xlabel("time (ns)")
    b.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / f"inverter{suffix}.svg", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.hist(d["mc"] * 1e6, bins=50, color=t["accent"])
    ax.set_xlabel(r"mirror output current ($\mu$A)")
    ax.set_ylabel("runs")
    fig.savefig(OUT / f"mismatch{suffix}.svg", bbox_inches="tight")
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.0))
    x, y, xs, ys = d["ac"]
    a.semilogx(xs, 20 * np.log10(np.abs(ys)), color=t["accent"], label="electronsim")
    a.semilogx(x[::4], 20 * np.log10(np.abs(y[::4])), "o", ms=3.5, mfc="none", color=t["accent2"], label="ngspice")
    a.set_xlabel("frequency (Hz)")
    a.set_ylabel("gain (dB)")
    a.legend()
    x, y, xs, ys = d["tran"]
    b.plot(xs * 1e9, ys, color=t["accent"], label="electronsim")
    b.plot(x[::12] * 1e9, y[::12], "o", ms=3.5, mfc="none", color=t["accent2"], label="ngspice")
    b.set_xlabel("time (ns)")
    b.set_ylabel("output (V)")
    fig.tight_layout()
    fig.savefig(OUT / f"ngspice{suffix}.svg", bbox_inches="tight")
    plt.close(fig)

    # a board trace with three ways to end it
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for (label, (x, y)), c in zip(d["lines"].items(), (t["ink2"], t["accent"], t["accent2"])):
        ax.plot(x * 1e9, y, color=c, label=label, lw=1.5)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("voltage at the receiver (V)")
    ax.set_xlim(0, 12)
    ax.legend(fontsize=9)
    fig.savefig(OUT / f"termination{suffix}.svg", bbox_inches="tight")
    plt.close(fig)

    # the demodulated output of the gyroscope read-out when the chip starts to turn
    g = d["gyro"]
    rest = g["output"][(g["time"] > 0.025) & (g["time"] < 0.03)].mean()
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(g["time"] * 1e3, (g["output"] - rest) * 1e6, color=t["accent"])
    ax.axvline(30, color=t["ink2"], lw=1.0, ls="--")
    ax.text(30.6, 1.0, "the chip starts to turn\nat 2 rad/s", fontsize=9, color=t["ink2"], va="bottom")
    ax.set_xlabel("time (ms)")
    ax.set_ylabel(r"demodulated output ($\mu$V)")
    ax.set_xlim(20, 60)
    fig.savefig(OUT / f"gyroscope_readout{suffix}.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = compute()
    for theme in THEMES:
        draw(d, theme)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
