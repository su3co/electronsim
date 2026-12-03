"""The supply network of a chip: static voltage drop, impedance and droop.

A block of 2 mm x 2 mm draws 2 A from a 1 V supply. The supply reaches it
through the package (an inductance and a resistance), 25 bumps (each a
resistance and an inductance, landing on a pad of 80 um) and the supply mesh
of the top metals, taken as a sheet of 25 milliohm per square: a mesh of
N x N nodes whose neighbours are joined by that resistance, whatever N is.
Every node draws its share of the current (a hot spot takes 40 % of it on
9 % of the area) and holds its share of the 8 nF of the block (gates, wells
and decoupling cells). The ground net is taken as ideal: a ground mesh of
the same make doubles the numbers.

Three questions of a supply sign-off are answered on the mesh of 120 x 120
nodes (14 400 nodes: the matrix goes to the sparse LU for meshes):

* the static drop: where the supply is lowest, and what the most loaded bump
  carries;
* the impedance of the supply as the load sees it (the voltage at the hot
  spot per ampere of load current), and its peak where the capacitance of
  the block resonates with the inductance of the package;
* the droop when the block wakes up (its current rises from 20 % to 100 % in
  100 ps), and the ringing that follows.

The checks: on a mesh of 40 x 40 the static solution is compared with the
same equations assembled and solved by numpy; the bumps together carry the
current of the load; the impedance at low frequency is the static drop per
ampere; the peak of the impedance and the ringing sit at the resonance of
the lumped inductance and capacitance, and the first droop is the current
step times sqrt(L/C).

    python examples/power_grid.py
"""

import numpy as np

import electronsim as es

VDD = 1.0
SIDE = 2e-3                              # the block (m)
R_SHEET = 0.025                          # the supply mesh as a sheet (ohm per square)
BUMPS, BUMP_PITCH, PAD = 5, 400e-6, 80e-6
R_BUMP, L_BUMP = 0.010, 60e-12           # one bump with its via through the package
R_PKG, L_PKG = 0.5e-3, 8e-12             # the package plane to the decoupling on the board
C_DIE = 8e-9                             # 2 nF per mm^2
I_TOTAL = 2.0
HOT_CENTRE, HOT_SIDE, HOT_SHARE = (0.6e-3, 1.4e-3), 0.6e-3, 0.4
IDLE = 0.2                               # share of the current before the block wakes up
T_WAKE, T_RISE = 1e-9, 100e-12
N = 120

L_TOTAL = L_PKG + L_BUMP / BUMPS**2
F_RES = 1 / (2 * np.pi * np.sqrt(L_TOTAL * C_DIE))


def layout(n):
    """Per node of the mesh: its position, its current, and the bump whose
    pad covers it (-1 for none)."""
    h = SIDE / n
    x = (np.arange(n) + 0.5) * h
    xx, yy = np.meshgrid(x, x, indexing="ij")
    hot = (abs(xx - HOT_CENTRE[0]) <= HOT_SIDE / 2) & (abs(yy - HOT_CENTRE[1]) <= HOT_SIDE / 2)
    current = np.where(hot, I_TOTAL * HOT_SHARE / hot.sum(), I_TOTAL * (1 - HOT_SHARE) / (~hot).sum())
    bump = -np.ones((n, n), dtype=int)
    centres = SIDE / 2 + (np.arange(BUMPS) - (BUMPS - 1) / 2) * BUMP_PITCH
    for a, xb in enumerate(centres):
        for b, yb in enumerate(centres):
            pad = (abs(xx - xb) <= PAD / 2) & (abs(yy - yb) <= PAD / 2)
            if not pad.any():
                pad = np.hypot(xx - xb, yy - yb) == np.hypot(xx - xb, yy - yb).min()
            bump[pad] = a * BUMPS + b
    return xx, yy, current, bump


def netlist(n):
    """The supply network on a mesh of n x n nodes. Every load draws its
    full current in the static solution, its share of 1 A in the
    small-signal analysis (a node voltage is then an impedance), and the
    wake-up waveform in time."""
    _, _, current, bump = layout(n)
    lines = [f"Vdd vdd 0 {VDD}", f"Rpkg vdd pk {R_PKG}", f"Lpkg pk pkg {L_PKG}"]
    for k in range(BUMPS**2):
        lines.append(f"Lb{k} pkg p{k} {L_BUMP}")
    c = C_DIE / n**2
    for i in range(n):
        for j in range(n):
            node = f"n{i}_{j}"
            if i + 1 < n:
                lines.append(f"Rx{i}_{j} {node} n{i + 1}_{j} {R_SHEET}")
            if j + 1 < n:
                lines.append(f"Ry{i}_{j} {node} n{i}_{j + 1} {R_SHEET}")
            lines.append(f"C{i}_{j} {node} 0 {c}")
            full = current[i, j]
            lines.append(f"I{i}_{j} {node} 0 dc {full} ac {full / I_TOTAL} pulse({IDLE * full} {full} {T_WAKE} {T_RISE} {T_RISE} 1 2)")
            if bump[i, j] >= 0:
                # the resistance of a bump is shared by the nodes under its pad
                lines.append(f"Rb{i}_{j} p{bump[i, j]} {node} {R_BUMP * (bump == bump[i, j]).sum()}")
    return "\n".join(lines) + "\n"


def static(n):
    """The drop at full load at every node (V), the currents of the bumps
    (A) and the number of unknowns."""
    op = es.Circuit(netlist(n)).op()
    v = op.signals([f"v(n{i}_{j})" for i in range(n) for j in range(n)]).reshape(n, n)
    bumps = op.signals([f"i(lb{k})" for k in range(BUMPS**2)])
    return VDD - v, bumps, len(op.names)


def static_numpy(n):
    """The same static equations assembled here and solved by numpy: the
    node voltages of the mesh and that of the package plane (the inductances
    are shorts)."""
    _, _, current, bump = layout(n)
    m = n * n + 1
    g, rhs = np.zeros((m, m)), np.zeros(m)

    def conductance(a, b, r):
        g[a, a] += 1 / r
        g[b, b] += 1 / r
        g[a, b] -= 1 / r
        g[b, a] -= 1 / r

    for i in range(n):
        for j in range(n):
            a = i * n + j
            rhs[a] = -current[i, j]
            if i + 1 < n:
                conductance(a, a + n, R_SHEET)
            if j + 1 < n:
                conductance(a, a + 1, R_SHEET)
            if bump[i, j] >= 0:
                conductance(a, m - 1, R_BUMP * (bump == bump[i, j]).sum())
    g[m - 1, m - 1] += 1 / R_PKG
    rhs[m - 1] += VDD / R_PKG
    return VDD - np.linalg.solve(g, rhs)[:-1].reshape(n, n)


def hot_node(n):
    h = SIDE / n
    return f"n{int(HOT_CENTRE[0] / h + 1e-6)}_{int(HOT_CENTRE[1] / h + 1e-6)}"


def impedance(n):
    """The voltage at the centre of the hot spot per ampere of load current,
    from 1 MHz to 10 GHz, and again in fine steps around its peak."""
    ckt, node = es.Circuit(netlist(n)), f"v({hot_node(n)})"
    wide = ckt.ac("dec", 20, 1e6, 1e10)
    f0 = wide.frequency[abs(wide[node]).argmax()]
    fine = ckt.ac("lin", 81, 0.8 * f0, 1.25 * f0)
    return wide.frequency, abs(wide[node]), fine.frequency, abs(fine[node])


def wake_up(n, t_stop=8e-9):
    """The supply at the centre of the hot spot when the block wakes up:
    time, voltage, and the lowest voltage on the whole mesh at each time."""
    tr = es.Circuit(netlist(n)).tran(5e-12, t_stop)
    nodes = tr.signals([f"v(n{i}_{j})" for i in range(n) for j in range(n)])
    return tr.time, tr[f"v({hot_node(n)})"], nodes.min(axis=0)


def minimum(t, v, t0, t1):
    """The time of the lowest value of `v` between `t0` and `t1` (the vertex
    of the parabola through the lowest sample and its neighbours)."""
    inside = np.nonzero((t >= t0) & (t <= t1))[0]
    k = inside[v[inside].argmin()]
    a, b, _ = np.polyfit(t[k - 1:k + 2] - t[k], v[k - 1:k + 2], 2)
    return t[k] - b / (2 * a)


def run(n=N):
    rows = []
    # the check against numpy, on a mesh small enough for a dense solution
    drop, _, _ = static(40)
    ref = static_numpy(40)
    rows.append(("worst static drop, mesh of 40 x 40 (numpy as reference)", drop.max() * 1e3, ref.max() * 1e3, "mV"))
    rows.append(("largest difference of the two solutions over the mesh", abs(drop - ref).max() * 1e9, None, "nV"))
    # the static drop
    xx, yy, _, _ = layout(n)
    drop, bumps, unknowns = static(n)
    worst = np.unravel_index(drop.argmax(), drop.shape)
    rows.append((f"unknowns of the mesh of {n} x {n}", unknowns, None, ""))
    rows.append(("current through the bumps together (the load as reference)", bumps.sum(), I_TOTAL, "A"))
    rows.append((f"worst static drop, at x = {xx[worst] * 1e3:.2f} mm, y = {yy[worst] * 1e3:.2f} mm", drop.max() * 1e3, None, "mV"))
    coarse, _, _ = static(n // 2)
    rows.append((f"the same on the mesh of {n // 2} x {n // 2}", coarse.max() * 1e3, None, "mV"))
    rows.append((f"most loaded bump (the average is {I_TOTAL / BUMPS**2 * 1e3:.0f} mA)", bumps.max() * 1e3, None, "mA"))
    # the impedance of the supply as the load sees it at the hot spot
    f, z, f_fine, z_fine = impedance(n)
    i, j = (int(c / (SIDE / n) + 1e-6) for c in HOT_CENTRE)
    rows.append(("impedance at 1 MHz (the static drop there per ampere as reference)", z[0] * 1e3, drop[i, j] / I_TOTAL * 1e3, "mohm"))
    peak = z_fine.argmax()
    rows.append(("peak of the impedance", z_fine[peak] * 1e3, None, "mohm"))
    rows.append(("frequency of the peak (resonance of the lumped L and C as reference)", f_fine[peak] / 1e6, F_RES / 1e6, "MHz"))
    # the droop
    t, v, lowest = wake_up(n)
    idle = VDD - v[0]
    rows.append(("drop at the hot spot before the block wakes up", idle * 1e3, None, "mV"))
    step = (1 - IDLE) * I_TOTAL
    rows.append(("first droop at the hot spot (the current step times sqrt(L/C) as reference)", (v[0] - v.min()) * 1e3, step * np.sqrt(L_TOTAL / C_DIE) * 1e3, "mV"))
    rows.append(("lowest supply on the mesh after it wakes up", (VDD - lowest.min()) * 1e3, None, "mV below 1 V"))
    rows.append(("reached after the wake-up by", (t[lowest.argmin()] - T_WAKE) * 1e12, None, "ps"))
    # the ringing: the time between the first two minima of the supply at the hot spot
    first = minimum(t, v, T_WAKE, T_WAKE + 0.75 / F_RES)
    second = minimum(t, v, first + 0.5 / F_RES, first + 1.5 / F_RES)
    rows.append(("ringing after the wake-up (resonance of the lumped L and C as reference)", 1e-6 / (second - first), F_RES / 1e6, "MHz"))
    centres = SIDE / 2 + (np.arange(BUMPS) - (BUMPS - 1) / 2) * BUMP_PITCH
    return {"x": xx, "y": yy, "drop": drop, "bumps": centres, "frequency": f, "impedance": z, "time": t, "v": v, "lowest": lowest}, rows


if __name__ == "__main__":
    _, rows = run()
    for name, value, ref, unit in rows:
        if ref is None:
            print(f"{name:<74} {value:>10.5g} {unit}")
        else:
            print(f"{name:<74} {value:>10.5g} {unit}   reference {ref:.5g} ({100 * (value - ref) / ref:+.2f} %)")
