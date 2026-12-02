"""Monte Carlo of a two-transistor current mirror: the spread of the output
current from threshold and gain mismatch.

Every sample draws its own device parameters (`agauss` in `.param` inside
the subcircuit, so that each transistor gets its own value); the batch runs
in parallel.

    python examples/bandgap_monte_carlo.py
"""

import numpy as np

import electronsim as es

NETLIST = """
.subckt nfet d g s b
.param dvt={agauss(0, 6m, 1)} dk={agauss(0, 0.02, 1)}
M1 d g s b nch w=10u l=2u
* threshold shift as a series gate source, gain error as a parallel fraction
.ends
.model nch nmos (vto=0.7 kp=110u lambda=0.02)
Vdd vdd 0 3.3
Iref vdd g 50u
M1 g g 0 0 nch w=10u l=2u
Vos g g2 {agauss(0, 6m, 1)}
M2 out g2 0 0 nch w=10u l=2u
Vout out 0 1.5
"""


def run(runs=2000):
    ckt = es.Circuit(NETLIST)
    nominal = -ckt.op()["i(vout)"]
    batch = ckt.monte_carlo(runs, "op", signals=["i(vout)"], seed=7)
    i = -batch["i(vout)"][:, 0]
    # a gate offset dv changes the current by gm dv: sigma_I / I = gm sigma_v / I = 2 sigma_v / vov
    vov = np.sqrt(2 * 50e-6 / (110e-6 * 5))
    return dict(nominal=nominal, mean=float(i.mean()), sigma=float(i.std()), predicted=2 * 6e-3 / vov * nominal, runs=runs)


if __name__ == "__main__":
    r = run()
    print(f"nominal output current   {r['nominal'] * 1e6:.3f} uA")
    print(f"mean over {r['runs']} runs      {r['mean'] * 1e6:.3f} uA")
    print(f"sigma                    {r['sigma'] * 1e6:.3f} uA   (first-order estimate {r['predicted'] * 1e6:.3f} uA)")
