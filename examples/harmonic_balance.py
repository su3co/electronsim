"""Compare harmonic balance with shooting, cubic mixing and a two-tone transient."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from electronsim import Circuit
from periodic_steady_state import rectifier_circuit

CARD=Path(__file__).resolve().parent/"data/cryo-ekv/bulk-n.json"
F1,F2=100e6,110e6


def amplifier(temp,amplitude,two):
    second=f"sin(0 {amplitude} {F2})" if two else "0"
    return Circuit(f"""Vdd vdd 0 1.2
Vbias b 0 0.48
V1 mid b sin(0 {amplitude} {F1})
V2 g mid {second}
Rload vdd out 1k
Cload out 0 250f
Mn out g 0 0 nch
.model nch CRYOEKV file="{CARD}"
.temp {temp-273.15}
.options reltol=1e-9 vntol=1e-12 abstol=1e-16""")


def compare_shooting(case,steps,direct):
    c,f,h,guard=(rectifier_circuit(),1e3,25,102) if case=="rectifier" else (amplifier(300,0.06,False),F1,5,10)
    start=perf_counter()
    hb=c.hb(f,h,guard=guard)
    hb_seconds=perf_counter()-start
    start=perf_counter()
    if direct:
        bench=c
        offset=0.
        if case=="rectifier":
            # The physical output is about 0.75 V with sub-mV ripple.
            # Translate the source and load reference together. The linear
            # capacitor's DC charge changes by a constant; dQ/dt is identical.
            offset=0.75
            net=c.netlist.replace("Vin in 0","Vin in ref").replace("Rload out 0","Rload out ref")
            bench=Circuit(net+f"\nVref ref 0 {-offset}\n",title=False)
        ref=bench.pss(1/f,steps=steps).harmonics("v(out)")[:h+1]
        ref[0]+=offset
    else:
        # BDF2 has an O(h²) phase error. Combine two independent meshes to
        # resolve weak harmonics using the original circuit reference.
        coarse=c.pss(1/f,steps=steps//2).harmonics("v(out)")[:h+1]
        fine=c.pss(1/f,steps=steps).harmonics("v(out)")[:h+1]
        ref=(4*fine-coarse)/3
    shoot_seconds=perf_counter()-start
    computed=np.array([hb.coefficient("v(out)",k) for k in range(h+1)])
    print(case,"HB / shooting seconds",hb_seconds,shoot_seconds,"updates",hb.meta["iterations"],"scaled residual",hb.meta["mismatch"],flush=True)
    print("shooting mesh sizes",[steps] if direct else [steps//2,steps],flush=True)
    for k in range(6):
        print(k,"magnitude",abs(ref[k]),"relative complex error",abs(computed[k]/ref[k]-1),flush=True)
    print("all reported orders 0 through",h,"guard",guard,"worst relative error",max(abs(computed/ref-1)),
          "all-bin max absolute error V",max(abs(computed-ref)),flush=True)


def cubic():
    a,b=0.04,0.03
    c=Circuit(f"""V1 a 0 sin(0 {a} {F1})
V2 x a sin(0 {b} {F2})
B1 out 0 i=0.001*v(x)+0.05*v(x)**3
R1 out 0 1k""")
    r=c.hb([F1,F2],[4,4])
    for indices,expected in (((2,-1),1000*0.05*3*a*a*b/4),((-1,2),1000*0.05*3*a*b*b/4)):
        peak=2*abs(r.coefficient("v(out)",*indices))
        print("cubic",indices,"peak V",peak,"exact",expected,"error dB",20*np.log10(peak/expected))


def intercept(temp):
    for amplitude in (0.001,0.002):
        c=amplifier(temp,amplitude,True)
        start=perf_counter()
        r=c.hb([F1,F2],[4,4])
        a,b=(2*abs(r.coefficient("v(out)",*k)) for k in ((1,0),(2,-1)))
        hb_seconds=perf_counter()-start
        start=perf_counter()
        # Four beat periods put the IM3 and fundamentals four Hann bins
        # apart. Discard initial settling before resampling the adaptive trace.
        duration=4/(F2-F1)
        ts=1e-7+np.arange(131072)*duration/131072
        h=1/(F2*2048)
        tr=c.tran(h,ts[0]+duration,tstart=ts[0]-2*h,tmax=h)
        y=np.interp(ts,tr.time,tr["v(out)"])
        window=0.5-0.5*np.cos(2*np.pi*np.arange(len(ts))/len(ts))
        line=lambda f: 2*abs(np.dot(window*y,np.exp(-2j*np.pi*f*ts)))/sum(window)
        ta,tb=line(F1),line(2*F1-F2)
        at=20*np.log10(amplitude)+10*np.log10(a/b)
        reference=20*np.log10(amplitude)+10*np.log10(ta/tb)
        print(temp,"K peak input",amplitude,"fundamental/IM3 V",a,b,"transient",ta,tb,
              "IIP3 dBV peak",at,reference,"difference dB",at-reference,
              "HB / transient seconds",hb_seconds,perf_counter()-start,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case",choices=("rectifier","amplifier","cubic","intercept"))
    cli.add_argument("--steps",type=int,default=32768)
    cli.add_argument("--direct",action="store_true",help="compare with a single shooting mesh (use --steps 262144 for the rectifier)")
    args=cli.parse_args()
    if args.case in ("rectifier","amplifier"):
        compare_shooting(args.case,args.steps,args.direct)
    elif args.case=="cubic":
        cubic()
    else:
        for t in (300,4.2):
            intercept(t)
