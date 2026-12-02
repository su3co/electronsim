"""A CMOS inverter: transfer curve, switching threshold and delay.

    python examples/cmos_inverter.py
"""

import numpy as np

import electronsim as es

NETLIST = """
Vdd vdd 0 3.3
Vin in 0 pulse(0 3.3 0.2n 50p 50p 1n 2.2n)
M1 out in 0 0 nch w=2u l=0.5u
M2 out in vdd vdd pch w=5u l=0.5u
Cl out 0 30f
.model nch nmos (vto=0.7 kp=110u lambda=0.04 tox=14n cgso=0.25n cgdo=0.25n)
.model pch pmos (vto=-0.9 kp=45u lambda=0.05 tox=14n cgso=0.25n cgdo=0.25n)
"""


def run():
    ckt = es.Circuit(NETLIST)
    dc = ckt.dc("vin", 0.0, 3.3, 0.01)
    vout = dc["v(out)"]
    threshold = float(np.interp(1.65, vout[::-1], dc.sweep[::-1]))
    gain = float(np.max(np.abs(np.gradient(vout, dc.sweep))))
    tr = ckt.tran(5e-12, 2.2e-9)
    t, vi, vo = tr.time, tr["v(in)"], tr["v(out)"]

    def crossing(v, after, rising):
        i = np.where((t[1:] > after) & ((v[:-1] < 1.65) == rising) & ((v[1:] >= 1.65) == rising))[0][0]
        return t[i] + (t[i + 1] - t[i]) * (1.65 - v[i]) / (v[i + 1] - v[i])

    tphl = crossing(vo, 0.2e-9, False) - crossing(vi, 0.0, True)
    tplh = crossing(vo, 1.2e-9, True) - crossing(vi, 1.0e-9, False)
    return dict(threshold=threshold, gain=gain, tphl=tphl, tplh=tplh, dc=dc, tran=tr)


if __name__ == "__main__":
    r = run()
    print(f"switching threshold   {r['threshold']:.3f} V")
    print(f"peak voltage gain     {r['gain']:.1f}")
    print(f"delay high-to-low     {r['tphl'] * 1e12:.1f} ps")
    print(f"delay low-to-high     {r['tplh'] * 1e12:.1f} ps")
