"""Threshold-crossing jitter of a four-stage SG13G2 fan-out-of-four clock buffer."""
import argparse
import os
from pathlib import Path

from electronsim import Circuit

CARDS = Path(__file__).resolve().parent/"data"/"sg13-cryo"


def chain(temp, model, steps):
    kit=Path(os.environ["IHP_PDK"]).resolve()
    models=(f'.include "{CARDS}/sg13_lv.spice"' if model!="psp" else
            f'.lib "{kit}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt')
    osdi=[] if model!="psp" else [kit/"libs.tech/ngspice/osdi/psp103.osdi"]
    if model=="grid":
        models+="\n.param sg13_noisemod=0"
    net=[models,f'.include "{kit}/libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"',
         f".temp {temp-273.15:.12g}","Vdd dd 0 1.2","Vclk q0 0 pulse(0 1.2 0 20p 20p 480p 1n)"]
    for i in range(1,5):
        net.append(f"Xbuf{i} q{i} q{i-1} dd 0 sg13g2_inv_1")
        for k in range(4 if i==4 else 3):
            net.append(f"Xload{i}_{k} load{i}_{k} q{i} dd 0 sg13g2_inv_1")
    return Circuit("\n".join(net+[f".pss auto steps={steps}"]),osdi=osdi)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=("card","grid","psp"),default="card")
    p.add_argument("--temperature",type=float,default=300.)
    p.add_argument("--steps",type=int,default=2048)
    p.add_argument("--points",type=int,default=24,help="frequency samples per decade")
    args=p.parse_args()
    c=chain(args.temperature,args.model,args.steps)
    r=c.edge_jitter("q4",.6,"dec",args.points,1e5,5e8)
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
