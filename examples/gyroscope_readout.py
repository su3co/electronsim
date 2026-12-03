"""A MEMS gyroscope and its read-out on a board.

The gyroscope is `data/gyroscope.cir`: the reduced-order model that atomsim
wrote from the field simulation of the structure (two modes, six
conductors, the rotation rate as an input). Around it, the board: the bias
of the proof mass through a filter, a differential drive at the resonance,
the traces to the package (their capacitance to ground, and 5 fF of coupling
between one drive trace and one sense trace), two charge amplifiers
(operational-amplifier macromodel with finite bandwidth, input capacitance
and input noise), and a synchronous demodulator with a low-pass filter.

The example answers what the board does to the sensor:

* the scale factor at the demodulated output, from the small-signal analysis
  and again from a transient run in which the chip starts to turn;
* the zero-rate offset that the unbalanced trace coupling leaves;
* the noise floor, and which part of it is the structure, the feedback
  resistors and the amplifiers (whose share grows with the trace length).

    python examples/gyroscope_readout.py
"""

from pathlib import Path

import numpy as np

import electronsim as es

HERE = Path(__file__).resolve().parent
KT4 = 4 * 1.380649e-23 * 300.15
DRIVE, BIAS = 0.05, 10.0             # drive amplitude on each electrode (V), proof-mass bias (V)
CF, RF = 0.2e-12, 1e9                # feedback of a charge amplifier
C_TRACE = 2.6e-12                    # 2 cm of trace to ground
C_CROSS = 5e-15                      # coupling between a drive trace and the neighbouring sense trace
EN = 10e-9                           # input voltage noise of an amplifier (V/rtHz)
F_FILTER = 200.0                     # corner of the low-pass filter after the demodulator (Hz)


def board(fd, rate="dc 0", c_trace=C_TRACE, c_cross=C_CROSS, rf=RF, q=1000.0):
    r_filter = 1 / (2 * np.pi * F_FILTER * 100e-9)
    return f"""
.include data/gyroscope.cir
* operational amplifier: 100 dB, 10 MHz, 3 pF at the input, {EN * 1e9:g} nV/rtHz (the noise of Rn)
.subckt opamp inn inp out
Cin inn inp 3p
Rn inn nx {EN * EN / KT4}
Gm 0 p1 inp nx 1m
R1 p1 0 100meg
C1 p1 0 15.9p
Eo out 0 p1 0 1
.ends
* bias of the proof mass, filtered
Vbias vb 0 dc {BIAS}
Rb vb tm 1meg
Cb tm 0 100n
* drive oscillator and its inverse, through the traces to the package
Vd d 0 dc 0 ac {DRIVE} sin(0 {DRIVE} {fd})
Ed di 0 d 0 -1
Rtp d dp 5
Ctp dp 0 {c_trace}
Rtn di dn 5
Ctn dn 0 {c_trace}
* sense traces, and the coupling of one of them to the drive trace beside it
Csp sp 0 {c_trace}
Csn sn 0 {c_trace}
Cx dp sp {c_cross}
* charge amplifiers and their difference
Xap sp 0 op opamp
Cfp op sp {CF}
Rfp op sp {rf}
Xan sn 0 on opamp
Cfn on sn {CF}
Rfn on sn {rf}
Es s 0 op on 1
* demodulation with the drive reference, then a two-pole low-pass filter
Vref ref 0 sin(0 1 {fd})
Bm m 0 V = v(s)*v(ref)
Rl1 m l1 {r_filter}
Cl1 l1 0 100n
El l1b 0 l1 0 1
Rl2 l1b out {r_filter}
Cl2 out 0 100n
* the rotation of the chip about z
Vw wz 0 {rate}
X1 tm tm dp dn sp sn 0 0 wz gyro q0={q} q1={q}
"""


def circuit(fd, **kw):
    return es.Circuit(board(fd, **kw), base_dir=HERE)


def drive_resonance(**kw):
    """The frequency at which the drive mode moves most (its velocity is the
    current of the loop of mode 0 inside the model)."""
    ac = circuit(24.8e3, **kw).ac("lin", 2001, 24.5e3, 25.0e3)
    return float(ac.frequency[np.argmax(abs(ac["i(x1.v0q)"]))])


def small_signal(fd, **kw):
    """Complex amplitude of the difference of the amplifier outputs at the
    drive frequency, per rad/s and at zero rate."""
    zero = circuit(fd, **kw).ac("lin", 1, fd, fd)["v(s)"][0]
    one = circuit(fd, rate="dc 1", **kw).ac("lin", 1, fd, fd)["v(s)"][0]
    return one - zero, zero


def noise(fd, **kw):
    """Rate noise density (rad/s/rtHz) after demodulation, total and by
    origin. A voltage density S at the carrier is sqrt(2 S) / (scale factor)
    in rate."""
    per_rate, _ = small_signal(fd, **kw)
    n = circuit(fd, **kw).noise("v(s)", "vd", "lin", 1, fd, fd)
    part = lambda *keys: sum(float(n[k][0]) for k in n.names if any(k.startswith(f"onoise({key}") for key in keys))  # noqa: E731
    rate = lambda s: float(np.sqrt(2 * s) / abs(per_rate))  # noqa: E731
    return {
        "total": rate(float(n["onoise"][0])),
        "structure": rate(part("x1.r0:", "x1.r1:")),
        "feedback resistors": rate(part("rfp:", "rfn:")),
        "amplifiers": rate(part("xap.", "xan.")),
    }


Q_TRANSIENT = 250.0     # quality factor of the transient run: the drive then settles in 20 ms


def turn(fd, rate=2.0, t_turn=0.03, t_stop=0.06, points=200):
    """Transient run: the drive starts at t = 0, the chip starts to turn at
    `t_turn`. Returns the time, the demodulated output, and its change per
    rad/s. A resonance of quality factor Q is 1/Q wide, and the trapezoidal
    rule shifts a frequency by (2 pi / points)^2 / 12, so the run takes
    `points` time steps per period: 200 keep the shift at a fiftieth of the
    width here."""
    ckt = circuit(fd, rate=f"pwl(0 0 {t_turn} 0 {t_turn + 1e-3} {rate})", q=Q_TRANSIENT)
    tr = ckt.tran(1 / (fd * points), t_stop)
    t, out = tr.time, tr["v(out)"]
    before = out[(t > t_turn - 0.005) & (t < t_turn)].mean()
    after = out[t > t_stop - 0.005].mean()
    return t, out, float(after - before) / rate


def run(transient=True):
    fd = drive_resonance()
    per_rate, zero = small_signal(fd)
    # the reference has unit amplitude: the demodulator halves the in-phase part
    sf = abs(per_rate) / 2
    phase = per_rate / abs(per_rate)
    offset = (zero / phase).real / abs(per_rate)             # in rad/s
    rows = [("drive resonance", fd, None, "Hz"),
            ("scale factor at the demodulated output (small-signal analysis)", sf, None, "V s/rad")]
    out = {"fd": fd, "scale_factor": sf}
    if transient:
        # the same comparison in time, with a lower quality factor so that the drive settles quickly
        fq = drive_resonance(q=Q_TRANSIENT)
        t, v, sf_t = turn(fq)
        ref = abs(small_signal(fq, q=Q_TRANSIENT)[0]) / 2
        rows.append((f"scale factor at Q = {Q_TRANSIENT:g}: transient run, the chip starts to turn (small-signal value as reference)", abs(sf_t), ref, "V s/rad"))
        out.update(time=t, output=v)
    rows.append(("zero-rate offset from 5 fF of unbalanced trace coupling (Cx / Cf times the drive, as reference)", abs(offset) * 180 / np.pi, (C_CROSS / CF) * DRIVE / abs(per_rate) * 180 / np.pi, "deg/s"))
    balanced, zero_b = small_signal(fd, c_cross=0.0)
    rows.append(("zero-rate offset without the coupling", abs((zero_b / phase).real / abs(balanced)) * 180 / np.pi, None, "deg/s"))
    deg = 180 / np.pi
    for label, kw in (("2 cm traces", {}), ("10 cm traces", {"c_trace": 13e-12}), ("2 cm traces, 10 gigaohm feedback", {"rf": 1e10})):
        n = noise(fd, **kw)
        rows.append((f"noise floor, {label}", n["total"] * deg, None, "deg/s/rtHz"))
        for k in ("structure", "feedback resistors", "amplifiers"):
            rows.append((f"    of which {k}", n[k] * deg, None, "deg/s/rtHz"))
    return out, rows


if __name__ == "__main__":
    _, rows = run()
    for name, value, ref, unit in rows:
        if ref is None:
            print(f"{name:<98} {value:>11.5g} {unit}")
        else:
            print(f"{name:<98} {value:>11.5g} {unit}   reference {ref:.5g} ({100 * (value - ref) / ref:+.1f} %)")
