"""Oscillator PPV, impulse checks, Leeson's tank limit and cold CMOS noise."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from electronsim import Circuit
from periodic_conversion import K, CARDS
from periodic_oscillators import oscillator
from periodic_steady_state import crossings

OFFSETS = [1e5,1e6,1e7]


def tank(temp,steps):
    # The resistor sets Q=100. A cubic noiseless conductance cancels the
    # loss and stabilizes the limit cycle at approximately one volt peak.
    c = Circuit(f""".temp {temp-273.15}
C1 x 0 1p
L1 x 0 1n
R1 x 0 3162.277660168
B1 x 0 i=(-1.1*v(x)+0.13333333333333*v(x)**3)/3162.277660168
.ic v(x)=1
.pss 200p osc phase=x steps={steps}
.phasenoise 100k 1meg 10meg""")
    r,p = c.run()
    amp = np.ptp(r["v(x)"])/2
    exact = 10*np.log10(K*temp/(3162.277660168*(1e-12*amp*2*np.pi*np.array(OFFSETS))**2))
    print("tank",temp,"peak V",amp,"normalization",p.meta["normalization_error"],"dBc/Hz",*p["l"],
          "error dB",*(p["l"]-exact),flush=True)


def kit(pdk,model,temp,kind,steps,impulses,stages=5):
    c,estimate,node = oscillator(pdk,model,temp,kind,stages)
    # Compute PSS once, then use precisely that orbit for the noise.
    cards = f"\n.pss {estimate} osc phase={node} tstab={16*estimate} steps={steps}\n.phasenoise 100k 1meg 10meg"
    bench=Circuit(c.netlist+cards,osdi=c.osdi,title=False)
    start=perf_counter()
    r,p=bench.run()
    noise_seconds=perf_counter()-start
    white=p.meta["white_period_jitter"]
    supply=-1.2*np.mean(r["i(vdd)"][:-1])
    if kind=="lc":
        # The individual tank branches end on the supply, so their common
        # mode DC potential comes from Vdd through the inductors.
        assert supply>0
    fom = p["l"]-20*np.log10(r.frequency/np.array(OFFSETS))+10*np.log10(supply/1e-3)
    contributions=sorted(((float(p[k][1]),k) for k in p.names[1:]),reverse=True)
    print(kind,model,temp,"steps",steps,"frequency",r.frequency,"normalization",p.meta["normalization_error"],
          "L",*p["l"],"corner",p.meta["corner"],"white jitter",white,"W",supply,"FoM",*fom,
          "top linear L at 1 MHz",contributions[:3],flush=True)
    shares={}
    for density,key in contributions:
        kind_name=key.rsplit(":",1)[-1].removesuffix(")")
        shares[kind_name]=shares.get(kind_name,0.)+density
    print("1 MHz source shares (%)",{k:100*v/sum(shares.values()) for k,v in shares.items()},flush=True)
    print("phase vector",p.meta["phase_method"],"adjoint periods",p.meta["adjoint_periods"],
          "seconds PSS plus phase noise",noise_seconds,flush=True)
    if kind=="ring" and model=="card":
        import json
        # Abidi (2006), Eq. 33, symmetric square-law inverter estimate.
        vt=np.mean([abs(json.loads((CARDS/f"{pol}mos.json").read_text())["vth0"]) for pol in ("n","p")])
        estimate_l=2*K*temp/(supply/1.2)*((4/3)/(1.2-vt)+1/1.2)*(r.frequency/1e6)**2
        print("Abidi at 1 MHz",10*np.log10(estimate_l),"difference dB",p["l"][1]-10*np.log10(estimate_l),flush=True)
    if impulses:
        start=perf_counter()
        check_impulses(c,r,p,node,[node,"b" if kind=="lc" else "n2"],kind)
        print("seconds PSS plus phase noise, impulse transients",noise_seconds,perf_counter()-start,flush=True)


def check_impulses(c,r,p,phase,nodes,kind):
    period=r.period
    h=period/3000
    level=r[f"v({phase})"][0]
    # Establish the same rising crossing in an independent, settled
    # transient. Use its measured period when scheduling each impulse.
    settling = 100 if kind=="lc" else 40
    wait = 100 if kind=="lc" else 16
    tr=c.tran(h,settling*period,tstart=(settling-8)*period,tmax=h,uic=True)
    cross=crossings(tr.time,tr[f"v({phase})"],level)
    period=np.diff(cross).mean()
    start=cross[-1]
    width=period/2000
    charge=1e-16 if kind=="lc" else 2e-18
    ppv=np.asarray(p.meta["ppv"])
    phases=(np.arange(16)+0.37)/16
    for node in nodes:
        k=p.meta["ppv_names"].index(f"v({node})")
        predicted=np.interp(phases,np.arange(len(ppv))/len(ppv),ppv[:,k],period=1)
        errors=[]
        for angle,u in zip(phases,predicted):
            t=start+angle*period-width/2
            after=[]
            for sign in (1,-1):
                # Triangle pulse of known area. Both runs take the same
                # source breakpoints, which cancel their timing error.
                test=Circuit(c.netlist+f"\nIpert 0 {node} pulse(0 {sign*2*charge/width} {t} {width/2} {width/2} 0 1)\n",
                             title=False,osdi=c.osdi)
                tr=test.tran(h,start+(wait+0.8)*period,tstart=start+(wait-4)*period,tmax=h,uic=True)
                after.append(crossings(tr.time,tr[f"v({phase})"],level)[-3:])
            measured=np.mean(after[1]-after[0])/(2*charge)
            errors.append(abs(measured/u-1))
            print("impulse",node,angle,"s/C predicted",u,"measured",measured,"relative",errors[-1],flush=True)
        print("maximum impulse error",node,max(errors),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("tank","lc","ring"))
    p.add_argument("--model",choices=("psp","card","grid"),default="card")
    p.add_argument("--temperature",type=float,default=300)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--impulses",action="store_true")
    p.add_argument("--stages",type=int,default=5,help="inverters in the ring")
    args=p.parse_args()
    if args.kind=="tank":
        for temp in (300,77,4.2):
            tank(temp,args.steps)
    elif os.environ.get("IHP_PDK"):
        kit(Path(os.environ["IHP_PDK"]).resolve(),args.model,args.temperature,args.kind,args.steps,args.impulses,args.stages)
    else:
        print("Skipped: set IHP_PDK to the SG13G2 kit directory.")
