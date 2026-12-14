"""Compare shooting and a 100-cycle transient fit for SG13G2 oscillators."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from electronsim import Circuit
from periodic_steady_state import crossings

CARDS = Path(__file__).resolve().parent / "data" / "sg13-cryo"


def tank_q(temp):
    # Patra et al., JEDS 8, 448 (2020), Fig. 4: top copper has five
    # times the conductivity at 4 K. In the skin-effect limit its series
    # resistance varies as sqrt(rho). Interpolate resistivity at 77 K.
    rho_ratio=np.interp(temp,[4.2,300.],[.2,1.])
    return 20./np.sqrt(rho_ratio)


def oscillator(pdk, model, temp, kind, stages=5):
    models = (f'.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt'
              if model=="psp" else f'.include "{CARDS}/sg13_lv.spice"')
    osdi = [pdk/"libs.tech/ngspice/osdi/psp103.osdi"] if model=="psp" else []
    if model=="grid":
        models+="\n.param sg13_noisemod=0"
    body = [models, f".temp {temp-273.15:.12g}", "Vdd dd 0 1.2"]
    if kind=="lc":
        # Parallel equivalent of winding loss at resonance, R = Q sqrt(L/C).
        for node,other in (("a","b"),("b","a")):
            body += [f"L{node} dd {node} 1n", f"C{node} {node} dd 1p",
                     f"R{node} dd {node} {tank_q(temp)*np.sqrt(1e3):.12g}",
                     f"X{node} {node} {other} tail 0 sg13_lv_nmos w=10u l=0.13u"]
        body += ["Itail tail 0 1m",".ic v(dd)=1.2 v(a)=1.23 v(b)=1.17 v(tail)=0.6"]
        estimate, node = 2e-10, "a"
    else:
        body += [f'.include "{pdk}/libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"']
        for k in range(stages):
            body += [f"X{k} o{k} n{(k-1)%stages} dd 0 sg13g2_inv_1",
                     f"R{k} o{k} n{k} 10",f"C{k} n{k} 0 5f"]
        # One travelling edge. Starting from many edges can excite a
        # different mode of a long ring.
        body += [".ic v(dd)=1.2 "+" ".join(f"v(n{k})={1.2 if k%2==0 else 0}" for k in range(stages))]
        estimate, node = stages*40e-12, "n0"
    return Circuit("\n".join(body),osdi=osdi),estimate,node


def measure(pdk,model,temp,kind,steps,stages,method):
    c,estimate,node = oscillator(pdk,model,temp,kind,stages)
    start = perf_counter()
    if method!="transient":
        r = c.pss(estimate,steps=steps,oscillator=True,phase=node,tstab=16*estimate)
        v = r[f"v({node})"]
        amplitude = np.ptp(v)/2
        print(kind,model,temp,"unknowns",len(r.names),"matrix_free",r.meta["matrix_free"],
              "updates",r.meta["iterations"],"mismatch",r.meta["mismatch"],"frequency",r.frequency,
              "amplitude",amplitude,"shooting seconds",perf_counter()-start,flush=True)
        if method=="shooting":
            return
        estimate = r.period
    start = perf_counter()
    if method=="transient":
        startup = c.tran(estimate/128,16*estimate,tmax=estimate/128,uic=True)
        v = startup[f"v({node})"]
        late = v[len(v)//2:]
        t = crossings(startup.time,v,(max(late)+min(late))/2)
        estimate = np.diff(t[-3:]).mean()
    h = estimate/(max(512, min(steps,4096)) if stages==5 else steps)
    tr = c.tran(h,145*estimate,tstart=20*estimate,tmax=h,uic=True)
    v = tr[f"v({node})"]
    a = np.ptp(v)/2
    t = crossings(tr.time,v,(v.max()+v.min())/2)
    if len(t)<101:
        raise ValueError(f"transient has only {len(t)} crossings in the fit window")
    period = np.polyfit(np.arange(101),t[-101:],1)[0]
    print("transient frequency",1/period,"amplitude",a,"seconds",perf_counter()-start,flush=True)
    if method=="both":
        print("relative frequency and amplitude errors",r.frequency*period-1,amplitude/a-1,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("lc","ring"))
    p.add_argument("--model",choices=("psp","card","grid"),default="card")
    p.add_argument("--temperature",type=float,default=300)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--stages",type=int,default=5)
    p.add_argument("--method",choices=("shooting","transient","both"),default="both")
    args = p.parse_args()
    if "IHP_PDK" not in os.environ:
        print("Skipped: set IHP_PDK to the SG13G2 kit directory.")
    else:
        measure(Path(os.environ["IHP_PDK"]).resolve(),args.model,args.temperature,args.kind,
                args.steps,args.stages,args.method)
