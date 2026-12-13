"""Shooting benchmarks for an RC filter, a slow rectifier and a free oscillator."""
import argparse
from time import perf_counter

import numpy as np
from electronsim import Circuit


def rc(fine):
    # A symmetric square drive with finite, resolved edges. Its Fourier
    # coefficients are the ideal square's times the transform of a box.
    rise = 1/16
    for wave in ("sin(0 1 1)", f"pulse(-1 1 0 {rise} {rise} {0.5-rise} 1)"):
        ckt = Circuit(f"V1 in 0 ac 1 {wave}\nR1 in out 1\nC1 out 0 1")
        ks = [1] if wave.startswith("sin") else [1, 3, 5]
        drive = [-0.5j] if len(ks)==1 else [
            -2j/(np.pi*k)*np.sinc(k*rise)*np.exp(-1j*np.pi*k*rise) for k in ks]
        exact = np.array([a*ckt.ac("lin",1,k,k)["v(out)"][0] for a,k in zip(drive,ks)])
        for n in ([8192, 16384, 32768, 131072, 524288, 1048576] if fine else [128,256]):
            r = ckt.pss(steps=n)
            error = abs(r.harmonics("v(out)")[ks]/exact-1)
            print(wave, n, "relative harmonic errors", *error, flush=True)


def rectifier_circuit():
    return Circuit("""Vin in 0 sin(0 1 1k)
Rin in a 10
D1 a out rect
.model rect d(is=1n n=1)
Rload out 0 1meg
C1 out 0 1u
.options method=gear reltol=1e-8 vntol=1e-11 abstol=1e-15
""")


def rectifier(steps):
    ckt = rectifier_circuit()
    start = perf_counter()
    r = ckt.pss(1e-3,steps=steps)
    shoot_s = perf_counter()-start
    start = perf_counter()
    tr = ckt.tran(1e-3/steps, 1.0, tstart=0.9979, tmax=1e-3/steps)
    transient_s = perf_counter()-start
    v = r["v(out)"]
    reference = np.interp(0.999+r.time,tr.time,tr["v(out)"])
    preceding = np.interp(0.998+r.time,tr.time,tr["v(out)"])
    ripple = np.ptp(reference)
    print("rectifier",steps,"iterations",r.meta["iterations"],"mismatch",r.meta["mismatch"],
          "ripple V",ripple,"reference settling / ripple",max(abs(preceding-reference))/ripple,
          "error / ripple",max(abs(v-reference))/ripple,"seconds shooting/transient",shoot_s,transient_s,
          "speedup",transient_s/shoot_s,flush=True)


def crossings(t, v, level):
    i = np.flatnonzero((v[:-1]<level) & (v[1:]>=level))
    return t[i]+(level-v[i])/(v[i+1]-v[i])*(t[i+1]-t[i])


def van_der_pol(steps):
    for eps in (0.1,1):
        ckt = Circuit(f"L1 x 0 1\nC1 x 0 1\nB1 x 0 i={eps}*(v(x)**3/3-v(x))\n.ic v(x)=1\n")
        start = perf_counter()
        r = ckt.pss(6.3,steps=steps,oscillator=True,phase="x")
        elapsed = perf_counter()-start
        if eps==0.1:
            # Abbasbandy, López and López-Ruiz, Eqs. (3.1) and (3.2).
            a = 2+eps**2/96-1033*eps**4/552960+1019689*eps**6/55738368000
            w = 1-eps**2/16+17*eps**4/3072+35*eps**6/884736
            period = 2*np.pi/w
        else:
            start = perf_counter()
            tr = ckt.tran(0.001,150,tstart=120,tmax=0.001,uic=True)
            print("van der Pol transient seconds",perf_counter()-start,flush=True)
            a = max(tr["v(x)"])
            period = np.diff(crossings(tr.time,tr["v(x)"],0)).mean()
        print("van der Pol",eps,"period",r.period,"reference",period,"peak",max(r["v(x)"]),
              "reference",a,"iterations",r.meta["iterations"],"shooting seconds",elapsed,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("rc","rectifier","vdp"))
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--fine",action="store_true")
    args = p.parse_args()
    if args.case=="rc":
        rc(args.fine)
    elif args.case=="rectifier":
        rectifier(args.steps)
    else:
        van_der_pol(args.steps)
