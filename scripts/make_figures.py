#!/usr/bin/env python3
"""Draw the figures of the documentation, once per theme.

    python scripts/make_figures.py [--pdk PDK_ROOT/ihp-sg13g2 [--osdi DIR]]

Writes `docs/img/<name>.svg` (light page) and `<name>_dark.svg`. Every curve
is computed here; the comparison figure also runs ngspice. The figure of the
counter made of a foundry kit's cells (`examples/ihp_counter.py`) is drawn
only when the kit is named: it is not part of this repository.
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
        # the same file for the same curves: no random identifiers (and no date, see `save`)
        "svg.hashsalt": "electronsim",
    })


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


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
    import power_grid

    d["grid"], _ = power_grid.run()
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
    save(fig, f"inverter{suffix}.svg")

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.hist(d["mc"] * 1e6, bins=50, color=t["accent"])
    ax.set_xlabel(r"mirror output current ($\mu$A)")
    ax.set_ylabel("runs")
    save(fig, f"mismatch{suffix}.svg")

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
    save(fig, f"ngspice{suffix}.svg")

    # a board trace with three ways to end it
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for (label, (x, y)), c in zip(d["lines"].items(), (t["ink2"], t["accent"], t["accent2"])):
        ax.plot(x * 1e9, y, color=c, label=label, lw=1.5)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("voltage at the receiver (V)")
    ax.set_xlim(0, 12)
    ax.legend(fontsize=9)
    save(fig, f"termination{suffix}.svg")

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
    save(fig, f"gyroscope_readout{suffix}.svg")

    # the supply mesh of a chip: where the supply is lowest, its impedance, and the droop at wake-up
    g = d["grid"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.4, 3.3), gridspec_kw={"width_ratios": [1.0, 1.05, 1.05]})
    a.grid(False)
    im = a.imshow(g["drop"].T * 1e3, origin="lower", extent=(0, 2, 0, 2), cmap="magma" if theme == "dark" else "magma_r", interpolation="bilinear")
    bx, by = np.meshgrid(g["bumps"] * 1e3, g["bumps"] * 1e3)
    a.plot(bx.ravel(), by.ravel(), "o", ms=3.2, mfc="none", mew=0.9, color=t["ink"])
    a.set_xlabel("x (mm)")
    a.set_ylabel("y (mm)")
    a.set_xticks([0, 1, 2])
    a.set_yticks([0, 1, 2])
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    cb.set_label("static drop (mV)")
    cb.outline.set_edgecolor(t["ink2"])
    b.loglog(g["frequency"], g["impedance"] * 1e3, color=t["accent"])
    b.set_xlabel("frequency (Hz)")
    b.set_ylabel(r"impedance at the hot spot (m$\Omega$)")
    c.plot(g["time"] * 1e9, g["v"], color=t["accent"], label="hot spot")
    c.plot(g["time"] * 1e9, g["lowest"], color=t["accent2"], lw=1.1, label="lowest on the mesh")
    c.set_xlabel("time (ns)")
    c.set_ylabel("supply (V)")
    c.set_ylim(top=1.08)
    c.legend(fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout()
    save(fig, f"power_grid{suffix}.svg")


def counter(pdk, osdi):
    """The counter of the IHP kit's cells: the clock and the four outputs."""
    import electronsim as es
    import ihp_counter

    body, periods = ihp_counter.netlist(pdk, 4)
    res = es.Circuit(body, osdi=ihp_counter.osdi_libraries(pdk, osdi)).tran(5e-12, (periods + 1) * ihp_counter.PERIOD)
    assert ihp_counter.counts(res.time, [res[f"v(q{k})"] for k in range(4)], periods) == [(p + 1) % 16 for p in range(periods)]
    for theme, t in THEMES.items():
        style(t)
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        ax.grid(False)
        rows = [("clk", res["v(clk)"], t["ink2"])] + [(f"q{k}", res[f"v(q{k})"], t["accent"] if k % 2 == 0 else t["accent2"]) for k in range(4)]
        for row, (name, v, color) in enumerate(rows):
            base = 1.6 * (len(rows) - 1 - row)
            ax.plot(res.time * 1e9, v + base, color=color, lw=1.1)
            ax.text(-0.25, base + 0.6, name, ha="right", va="center", fontsize=10)
        ax.set_xlim(0, res.time[-1] * 1e9)
        ax.set_xlabel("time (ns)")
        ax.set_yticks([])
        fig.tight_layout()
        save(fig, f"ihp_counter{'_dark' if theme == 'dark' else ''}.svg")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdk", help="the folder ihp-sg13g2 of the IHP kit: also draws the counter of its cells")
    ap.add_argument("--osdi", help="the folder with the kit's compiled models")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = compute()
    for theme in THEMES:
        draw(d, theme)
    if a.pdk:
        counter(a.pdk, a.osdi)
    print("wrote", sorted(p.name for p in OUT.iterdir()))
