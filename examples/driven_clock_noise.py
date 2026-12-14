"""Threshold-crossing jitter of a four-stage SG13G2 fan-out-of-four clock buffer."""
import argparse
import os
from pathlib import Path

from electronsim import Circuit

CARDS = Path(__file__).resolve().parent/"data"/"sg13-cryo"


def chain(temp, model, steps, stages=4):
    if stages<1:
        raise ValueError("stages must be positive")
    kit=Path(os.environ["IHP_PDK"]).resolve()
    models=(f'.include "{CARDS}/sg13_lv.spice"' if model!="psp" else
            f'.lib "{kit}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt')
    osdi=[] if model!="psp" else [kit/"libs.tech/ngspice/osdi/psp103.osdi"]
    if model=="grid":
        models+="\n.param sg13_noisemod=0"
    net=[models,f'.include "{kit}/libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"',
         f".temp {temp-273.15:.12g}","Vdd dd 0 1.2","Vclk q0 0 pulse(0 1.2 0 20p 20p 480p 1n)"]
    for i in range(1,stages+1):
        net.append(f"Xbuf{i} q{i} q{i-1} dd 0 sg13g2_inv_1")
        for k in range(4 if i==stages else 3):
            net.append(f"Xload{i}_{k} load{i}_{k} q{i} dd 0 sg13g2_inv_1")
    if stages>4:
        # Seed the DC solve with the stable rail of each inverter for q0=0.
        net.append(".nodeset v(dd)=1.2")
        for i in range(1,stages+1):
            high=i%2
            net.append(f".nodeset v(q{i})={1.2*high}")
            for k in range(4 if i==stages else 3):
                net.append(f".nodeset v(load{i}_{k})={1.2*(1-high)}")
    # Fill the longer pipeline with the driven waveform before shooting.
    warmup=f" tstab={(stages+7)//8}n" if stages>4 else ""
    return Circuit("\n".join(net+[f".pss auto steps={steps}{warmup}"]),osdi=osdi)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("card","grid","psp"),default="card")
    p.add_argument("--temperature",type=float,default=300.)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--stages",type=int,default=4)
    p.add_argument("--method",choices=("time","dense","gmres"),default="time")
    p.add_argument("--points",type=int,default=24,help="frequency samples per decade")
    args=p.parse_args()
    c=chain(args.temperature,args.model,args.steps,args.stages)
    r=c.edge_jitter(f"q{args.stages}",.6,"dec",args.points,1e5,5e8,method=args.method)
    print("boundary",r.meta["boundary"],"MNA unknowns",r.meta["unknowns"],flush=True)
    var=r.meta["jitter_variances"]
    total=sum(var.values())
    shares=sorted(((v/total,k) for k,v in var.items()),reverse=True)
    print(args.model,args.temperature,args.steps,"rms fs",r.meta["rms_jitter"]*1e15,
          "crossing ps",r.meta["sample_phase"]*1000,"slope V/ns",r.meta["slope"]*1e-9,
          "source variance fractions",shares[:8])

    devices={}
    for source,variance in var.items():
        name=source.rsplit(":",1)[0]
        devices[name]=devices.get(name,0.)+variance/total
    print("device fractions of jitter variance",sorted(devices.items(),key=lambda d:-d[1]))
