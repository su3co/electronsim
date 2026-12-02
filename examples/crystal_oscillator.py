"""A MEMS resonator as a circuit element: Butterworth-Van Dyke model.

The series R-L-C branch and the static capacitance of a resonator (as
`atomsim.circuits.bvd_netlist` writes them from a field simulation) in a
SPICE netlist: the impedance curve with its series and parallel resonance.

    python examples/crystal_oscillator.py
"""

import numpy as np

import electronsim as es

# an AlN thin-film resonator of 100 x 100 um (see atomsim/examples/fbar.py)
RM, LM, CM, C0 = 0.523, 3.581e-8, 5.799e-14, 8.441e-13

NETLIST = f"""
.subckt fbar p n
C0 p n {C0}
Rm p x1 {RM}
Lm x1 x2 {LM}
Cm x2 n {CM}
.ends
I1 0 a ac 1
X1 a 0 fbar
* a DC path to ground for the node (the resonator is a capacitor at DC)
Rb a 0 1g
"""


def run():
    ckt = es.Circuit(NETLIST)
    fs = 1 / (2 * np.pi * np.sqrt(LM * CM))
    fp = fs * np.sqrt(1 + CM / C0)
    ac = ckt.ac("lin", 4001, 0.98 * fs, 1.02 * fp)
    z = np.abs(ac["v(a)"])            # 1 A into the resonator: the voltage is its impedance
    f = ac.frequency
    return dict(fs=float(f[np.argmin(z)]), fp=float(f[np.argmax(z)]), fs_exact=fs, fp_exact=fp, zmin=float(z.min()), zmax=float(z.max()), q=2 * np.pi * fs * LM / RM)


if __name__ == "__main__":
    r = run()
    print(f"series resonance     {r['fs'] / 1e9:.5f} GHz   (1 / 2 pi sqrt(Lm Cm) = {r['fs_exact'] / 1e9:.5f})")
    print(f"parallel resonance   {r['fp'] / 1e9:.5f} GHz   ({r['fp_exact'] / 1e9:.5f})")
    print(f"impedance            {r['zmin']:.3f} ohm at resonance, {r['zmax']:.0f} ohm at anti-resonance")
    print(f"quality factor       {r['q']:.0f}")
