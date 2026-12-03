"""Signal integrity of a board trace: reflections and how to end a line.

A 3.3 V logic output (20 ohm) drives 15 cm of 50 ohm trace (1 ns) to a
receiver input (5 pF). The edge takes 300 ps, much less than the trip along
the trace, so the trace is a transmission line and the receiver sees the
reflections. Three boards are compared: nothing at either end, a series
resistor at the driver, and a resistor to ground at the receiver.

For a purely resistive case (no receiver capacitance) the voltages follow
the bounce diagram exactly, which is the check of this example.

    python examples/pcb_termination.py
"""

import numpy as np

import electronsim as es

VDD, R_DRIVER, Z0, TD = 3.3, 20.0, 50.0, 1e-9
RISE, C_IN = 300e-12, 5e-12


def board(series=0.0, parallel=None, c_in=C_IN):
    """Driver (a step source behind its output resistance), an optional
    series resistor, the trace, the receiver input and an optional resistor
    to ground there."""
    end = f"Rterm rx 0 {parallel}\n" if parallel else ""
    load = f"Cin rx 0 {c_in}\n" if c_in else ""
    return f"""
Vdrv d 0 pulse(0 {VDD} 0.2n {RISE} {RISE} 20n 40n)
Rdrv d a {R_DRIVER + series}
T1 a 0 rx 0 z0={Z0} td={TD}
Rleak rx 0 1g
{load}{end}"""


def measure(netlist, t_stop=14e-9):
    tr = es.Circuit(netlist).tran(10e-12, t_stop, tmax=10e-12)
    t, v = tr.time, tr["v(rx)"]
    final = float(v[-1])
    peak = float(v.max())
    # the time after which the receiver stays within 5 % of its final level
    outside = np.nonzero(abs(v - final) > 0.05 * abs(final))[0]
    settled = float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else float(t[-1])
    return {"time": t, "v": v, "final": final, "overshoot": (peak - final) / final, "settled": settled}


def bounce(n, series=0.0):
    """Receiver voltage of an open line after the n-th arrival of the wave
    (resistive ends, no capacitance): the bounce diagram."""
    rs = R_DRIVER + series
    first, gamma_s = VDD * Z0 / (Z0 + rs), (rs - Z0) / (rs + Z0)
    return sum(2 * first * gamma_s**k for k in range(n))


def run():
    rows, curves = [], {}
    # the check: no capacitance, the plateaus of the bounce diagram
    tr = es.Circuit(board(c_in=0.0)).tran(10e-12, 8e-9, tmax=10e-12)
    for n in (1, 2, 3):
        at = 0.2e-9 + RISE + (2 * n - 1) * TD + 0.5e-9
        rows.append((f"open line, plateau {n} at the receiver (bounce diagram as reference)", float(np.interp(at, tr.time, tr["v(rx)"])), bounce(n), "V"))
    for label, kw in (("no termination", {}), ("series 30 ohm at the driver", {"series": Z0 - R_DRIVER}), ("50 ohm to ground at the receiver", {"parallel": Z0})):
        m = measure(board(**kw))
        curves[label] = (m["time"], m["v"])
        rows.append((f"{label}: final level", m["final"], None, "V"))
        rows.append((f"{label}: overshoot", 100 * m["overshoot"], None, "%"))
        rows.append((f"{label}: within 5 % after", m["settled"] * 1e9, None, "ns"))
    return curves, rows


if __name__ == "__main__":
    _, rows = run()
    for name, value, ref, unit in rows:
        if ref is None:
            print(f"{name:<76} {value:>9.4g} {unit}")
        else:
            print(f"{name:<76} {value:>9.4g} {unit}   reference {ref:.4g} ({100 * (value - ref) / ref:+.3f} %)")
