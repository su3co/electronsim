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


def stability():
    """Locate three-region junctions on the sampled plunger plane."""
    b = dict(left=.19, right=.19, barrier=.055, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07)
    r = device.quantum_dot(4.2, [b], double=True)
    a = np.column_stack([r.lever_arms(g)[0] for g in ("left","right")])
    u = r.charging_energies()[0]
    offset = np.array([b["left"],b["right"]])+np.linalg.solve(a,r.points[0]["site_energies"])
    pair = np.linalg.solve(a,[u[0,1],u[0,1]])
    period = np.linalg.solve(a,u[:,0])
    expected = np.array([offset, offset+pair, offset+period])
    low, high = expected.min(axis=0)-.003, expected.max(axis=0)+.003
    left, right = [np.linspace(lo,hi,501) for lo,hi in zip(low,high)]
    q = device.stability_diagram(r,left,right)
    labels = 3*q[:,:,0]+q[:,:,1]
    corners = np.stack([labels[:-1,:-1], labels[:-1,1:], labels[1:,:-1], labels[1:,1:]])
    found = []
    for triple in [(0,1,3),(1,3,4),(3,4,6)]:
        mask = np.logical_and.reduce([(corners==label).any(axis=0) for label in triple])
        rows,cols = np.where(mask)
        assert rows.size, f"missing triple point {triple}"
        found.append(np.array([(left[cols]+left[cols+1]).mean(),(right[rows]+right[rows+1]).mean()])/2)
    for name,delta,ideal in [("pair",found[1]-found[0],pair),("period",found[2]-found[0],period)]:
        print(f"triple {name}: sampled {delta*1000} mV, analytic {ideal*1000} mV")
        assert np.all(abs(delta-ideal)<=2*np.array([left[1]-left[0],right[1]-right[0]]))
    return q


def transport_limits():
    """Beenakker, Phys. Rev. B 44, 1646, Eqs. (6.3)–(6.8)."""
    q = 1.602176634e-19
    temp = 4.2
    kt = 8.617333262e-5*temp
    rates = (1e6,2e6)
    prefactor = q*(np.prod(rates)/sum(rates))/kt
    u = 50*kt
    x = np.array([-4.,-2.,-1.,0.,np.log(2.)/2,1.,2.,4.])
    def measure(levels, gate, g=1):
        return device.sequential_tunnelling(levels,u,temp,gate,[0.],rates=rates,degeneracy=g)["conductance"][0]
    quantum = measure([0.,40*kt],-x*kt)
    spin = measure([0.],-x*kt,2)
    mirrored = measure([0.],u+x*kt,2)
    for name, measured, exact in [
        ("resolved",quantum,prefactor/(4*np.cosh(x/2)**2)),
        ("twofold",spin,prefactor/(1.5+np.exp(-x)+.5*np.exp(x))),
        ("second twofold",mirrored,prefactor/(1.5+np.exp(-x)+.5*np.exp(x)))]:
        error = max(abs(measured/exact-1))
        print(f"{name} maximum relative line-shape / height error {error:.3g}")
        assert error<2e-7
    # Locate the extrema separately from evaluating the analytic peak shape.
    eps = np.linspace(-.6,.6,301)
    for center,sign in [(0.,1),(u,-1)]:
        peak = eps[np.argmax(measure([0.],center-kt*eps,2))]
        print(f"measured peak shift {peak:.4f} kT; exact {sign*np.log(2.)/2:.6f} kT")
        assert abs(peak-sign*np.log(2.)/2)<.0021
    classical_shape = np.divide(x,np.sinh(x),out=np.ones_like(x),where=x!=0)
    for n,spacing in [(201,.12),(401,.08),(641,.05)]:
        levels = (np.arange(n)-n//2)*spacing*kt
        classical = measure(levels,(n//2)*u-x*kt)
        height = prefactor/(2*spacing)
        error = max(abs(classical/(height*classical_shape)-1))
        print(f"classical delta/kT={spacing:g}, peak {classical[x==0][0]:.8g} S vs {height:.8g} S, worst relative error {error:.6g}")
    assert error<.01


def diamond_height():
    bias = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)
    r = device.quantum_dot(.1,[bias])
    e0,e1 = r.levels()[0,:2]
    u = r.charging_energies()[0,0,0]
    ap,ad = (r.lever_arms(c)[0,0] for c in ("plunger","drain"))
    for copies,expected in [(2,u),(1,u+e1-e0)]:
        # Scan the gate interval around the tip of the N=1 diamond. At
        # its last blocked row some gate still suppresses the current.
        tip = bias["plunger"]+(e0+(1-ad)*expected)/ap
        gate = np.linspace(tip-.10*expected/ap,tip+.10*expected/ap,121)
        drain = np.linspace(.98*expected,1.02*expected,81)
        out = device.diamonds(r,gate,drain,rates=(1e6,1e6),degeneracy=copies)
        floor = out["current"].min(axis=1)
        threshold = .05*1.602176634e-19*1e6
        conducting = np.where(floor>threshold)[0]
        assert conducting.size and conducting[0]>0
        j = conducting[0]
        height = np.interp(threshold,floor[j-1:j+1],drain[j-1:j+1])
        print(f"N=1 diamond ({copies} copies) {height*1000:.6g} mV; addition energy {expected*1000:.6g} meV")
        assert abs(height/expected-1)<.01


def plot_maps(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, SymLogNorm

    double = device.quantum_dot(4.2, [dict(left=.19, right=.19, barrier=.055, lead_left=.16, lead_right=.16,
                                          barrier_left=.07, barrier_right=.07)], double=True)
    plunger = np.linspace(.115,.23,241)
    charge = device.stability_diagram(double,plunger,plunger)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    colors = ["#f2f1e7","#cee1d3","#a4c9bd","#d4e5ed","#b9d7e3","#87b9cd","#c8cbe5","#afaed6","#928ec5"]
    ax.pcolormesh(plunger,plunger,3*charge[...,0]+charge[...,1],cmap=ListedColormap(colors),vmin=-.5,vmax=8.5,shading="nearest")
    for l,r in itertools.product(range(3),repeat=2):
        row,col = np.where(np.all(charge==[l,r],axis=2))
        if len(row)>100:
            ax.text(plunger[col].mean(),plunger[row].mean(),f"({l}, {r})",ha="center",va="center",fontsize=9)
    ax.set(title="Double-dot ground state",xlabel="Left plunger (V)",ylabel="Right plunger (V)")
    single = device.quantum_dot(1.,[dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)])
    gate = np.linspace(.09,.32,241)
    drain = np.linspace(-.035,.035,161)
    out = device.diamonds(single,gate,drain,rates=(1e7,1e7))
    g = abs(out["conductance"])*1e9
    image = bx.pcolormesh(gate,drain*1000,g,cmap="magma",norm=SymLogNorm(.03,vmin=0,vmax=g.max()),shading="nearest")
    bx.set(title="Single-dot Coulomb diamonds",xlabel="Plunger (V)",ylabel="Drain bias (mV)")
    fig.colorbar(image,ax=bx,label="|dI/dV$_D$| (nS)")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["harmonic","splitting","cost","barrier","measured","stability","transport","diamonds","maps"])
    parser.add_argument("--mesh", type=int, nargs="+")
    parser.add_argument("--output", default="cryo_dot.png", help="figure path for maps (requires matplotlib)")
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
    elif args.case == "maps":
        plot_maps(args.output)
    elif args.case == "stability":
        stability()
    elif args.case == "diamonds":
        diamond_height()
    elif args.case == "transport":
        transport_limits()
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
