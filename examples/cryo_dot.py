"""Silicon dot benchmarks. Run with --help for the available benchmarks."""
import argparse
import itertools
import math
import os
import time

import numpy as np

from electronsim import device

# hbar²/(2m_e), in eV cm².
KINETIC = 3.80998211e-16
MASSES = np.array([.19, .916, .24])


def harmonic(n, coupled=False):
    quanta = np.array([.003, .00387, .00483])
    lengths = np.sqrt(2*KINETIC/(MASSES*quanta))
    scaled = np.linspace(-4.5, 4.5, n)
    axes = [scaled*length for length in lengths]
    x, y, z = scaled[None,None,:], scaled[None,:,None], scaled[:,None,None]
    band = (quanta[0]*x*x + quanta[1]*y*y + quanta[2]*z*z)/2
    if coupled:
        band += .0004*x*z + .0002*x*y
    start = time.perf_counter()
    r = device.confined_states(axes, band, masses=MASSES, states=6)
    seconds = time.perf_counter()-start
    ideal = sorted(sum(quanta*(np.array(v)+.5)) for v in itertools.product(range(6), repeat=3))[:6]
    levels = r.levels()[0]
    error = np.max(abs(levels/ideal-1))
    print(f"{n=} interior={(n-2)**3} states=6 seconds={seconds:.4f} levels_meV={levels*1000}", flush=True)
    if not coupled:
        print(f"harmonic max relative error {error:.7g}")
    return error


def double_well():
    # In the centre barrier the even and odd solutions are cosh and sinh.
    # Propagate their logarithmic derivative across one well, then match
    # the derivative -kappa of the decaying exterior solution.
    a, width, barrier = 2.5e-7, 7.5e-7, .04
    kinetic = KINETIC/MASSES[0]

    def matching(e, odd):
        k, decay = math.sqrt(e/kinetic), math.sqrt((barrier-e)/kinetic)
        t = math.tanh(decay*a)
        slope = decay/t if odd else decay*t
        return (slope+decay)*math.cos(k*width)+(decay*slope/k-k)*math.sin(k*width)

    def root(odd):
        lo, hi = 0., min(barrier, math.pi**2*kinetic/width**2)
        for _ in range(60):
            mid = (lo+hi)/2
            if matching(mid, odd) > 0:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    x = np.linspace(-45e-7, 45e-7, 361)
    # Interfaces fall on grid points. Integrate each potential step over its box.
    h = x[1]-x[0]
    overlap = sum(np.maximum(0., np.minimum(x+h/2, right)-np.maximum(x-h/2, left))
                  for left, right in [(-a-width,-a), (a,a+width)])
    well = barrier*(1-overlap/h)
    s = np.linspace(-4.5, 4.5, 17)
    axes = [x] + [s*math.sqrt(2*KINETIC/(mass*q)) for mass,q in zip(MASSES[1:], [.012,.015])]
    band = well[None,None,:]+.006*s[None,:,None]**2+.0075*s[:,None,None]**2
    levels = device.confined_states(axes, band, states=2, masses=MASSES).levels()[0]
    even, odd = root(False), root(True)
    split = levels[1]-levels[0]
    print(f"exact even/odd {even*1000:.7f} {odd*1000:.7f} meV; splitting {split*1000:.7f} vs {(odd-even)*1000:.7f} meV")
    error = abs(split/(odd-even)-1)
    assert error < .02, error
    return error


def barrier_sweep():
    volts = np.array([.08, .055, .03, 0., -.035, -.07])
    bias = dict(left=.19, right=.19, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07)
    r = device.quantum_dot(4.2, [dict(bias, barrier=v) for v in volts], double=True)
    coupling = r.tunnel_couplings()*1000
    slope, intercept = np.polyfit(volts, np.log(coupling), 1)
    fit = slope*volts+intercept
    r2 = 1-np.sum((fit-np.log(coupling))**2)/np.sum((np.log(coupling)-np.log(coupling).mean())**2)
    print("barrier (V)    t (meV)")
    for v,t in zip(volts,coupling):
        print(f"{v:9.3f}    {t:.8g}")
    error = abs(r.lever_arms().sum(axis=-1)-1).max()
    print(f"log slope {slope:.5f} /V, R² {r2:.7f}, span {np.log10(coupling[0]/coupling[-1]):.5f} decades, lever sum error {error:.3g}")
    assert np.all(np.diff(coupling)<0) and coupling[0]/coupling[-1]>100 and r2>.99 and error<1e-10


def measured_dot():
    """Angus et al., Nano Letters (2007), Fig. 4b, DOI 10.1021/nl070949k.
    Effective coplanar metal footprints. The common top gate also accumulates
    both reservoirs. The SEM bound on barrier width is <30 nm; use 25 nm.
    """
    for h,hy in [(4,1.5),(3,1.)]:
        result = device.quantum_dot(.1, [dict(plunger=1.2, barrier_left=.43, barrier_right=.37)],
            common_top=True, plunger_length=35e-7, gate_width=65e-7, gap=0., barrier_length=25e-7,
            oxide_thickness=5e-7, depth=24e-7, margin=12e-7, lead_length=20e-7,
            spacing=h*1e-7, vertical_spacing=hy*1e-7)
        print(f"{result.grid} U={1000*result.charging_energies()[0,0,0]:.5g} meV "
              f"alpha={result.lever_arms('plunger')[0,0]:.6g}. Measured 2–4 meV and 0.30.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["harmonic","splitting","cost","barrier","measured"])
    parser.add_argument("--mesh", type=int, nargs="+")
    args = parser.parse_args()
    if args.case == "harmonic":
        meshes = args.mesh or [31, 61, 121]
        errors = [harmonic(n) for n in meshes]
        for i in range(1,len(meshes)):
            print("observed order", math.log(errors[i-1]/errors[i])/math.log((meshes[i]-1)/(meshes[i-1]-1)))
        if not args.mesh:
            assert errors[-1] < .001
    elif args.case == "splitting":
        double_well()
    elif args.case == "barrier":
        barrier_sweep()
    elif args.case == "measured":
        measured_dot()
    else:
        for n in args.mesh or [11, 17, 25]:
            load = os.getloadavg()[0] if hasattr(os, "getloadavg") else math.nan
            harmonic(n, coupled=True)
            print(f"one-minute load {load:g} -> {os.getloadavg()[0]:g}" if hasattr(os, "getloadavg") else "load unavailable")


if __name__ == "__main__":
    main()
