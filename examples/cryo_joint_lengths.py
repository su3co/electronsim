"""Fit a common end-pocket profile to wide SG13G2 devices, then test the holdouts.

    python examples/cryo_joint_lengths.py --pdk DIR --sections CALIBRATED --out TRIAL
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from electronsim import device
from electronsim.mdm import measurements
from cryo_recenter import knob, validate


LENGTHS=(.13,.15,.18,.5,1.2,10.)
HOLDOUT=.18


def fit(sections,files,pol):
    section=deepcopy(sections["short"])
    g=section["structure"]
    g["channel_doping"]=None
    # Keep the measured long-device background, oxide and flat-band shift.
    # The two pockets add to it only near each junction.
    g["substrate_doping"]=sections["long"]["structure"]["substrate_doping"]
    g["pocket_depth"]=30e-7
    v_train=[];i_train=[];offsets=[]
    sign=1 if pol=="n" else -1
    temperatures=set()
    for m in sorted(files,key=lambda m:m.length_um):
        length=round(m.length_um,6)
        if round(m.temperature)!=300 or length==HOLDOUT or "~dc_idvg~" not in m.path.name:
            continue
        temperatures.add(m.temperature)
        for curve in m.curves:
            volts=curve["volts"]
            if abs(volts[0,0]) not in (.05,1.2) or abs(volts[0,3]) not in (0.,1.2):
                continue
            current=sign*curve["id"]
            good=np.flatnonzero((sign*volts[:,1]>=0)&(sign*volts[:,1]<=1.2)&(current>=1e-11))
            # Include the turn-on and supply points for every training geometry.
            # Equal representation prevents the longest measured sweep dominating.
            for region in (good[current[good]<=1e-7*m.width_um],good[current[good]>1e-7*m.width_um]):
                if len(region):
                    idx=region[np.unique(np.linspace(0,len(region)-1,min(4,len(region))).round().astype(int))]
                    v_train.extend(volts[idx])
                    i_train.extend(curve["id"][idx])
                    offsets.extend([(length-.13)*1e-4]*len(idx))
    if len(set(offsets))!=len(LENGTHS)-1 or len(temperatures)!=1:
        raise ValueError("Expected five training geometries at one temperature")
    knobs=[knob("pocket_doping", 2.5e18, 1e17, 8e18, 2e16),
           knob("pocket_reach", 25e-7, 8e-7, 80e-7, .4e-7),
           knob("gate_length", g["gate_length"], .06e-4, .19e-4, .6e-7),
           knob("access_ohm_um", section["access_ohm_um"], 0., 200., 1.5)]
    result=device.calibrate_mosfet(section,temperatures.pop(),v_train,i_train,knobs,length_offsets_cm=offsets)
    result.update(training_points=len(i_train),training_lengths_um=[l for l in LENGTHS if l!=HOLDOUT],holdout_um=HOLDOUT)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("pdk","sections","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--polarity",nargs="+",choices=("n","p"),default=["n","p"])
    ap.add_argument("--threads",type=int,choices=range(1,17),default=4)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for pol in args.polarity:
        sections=json.loads((args.sections/f"section-{pol}.json").read_text())
        pdk=args.pdk.resolve()
        files=[m for m in measurements(pdk,pol) if np.isclose(m.width_um,10) and m.instance["ng"]==1
               and round(m.length_um,6) in LENGTHS and round(m.temperature) in (233,300,398)]
        result=fit(sections,files,pol)
        print(pol,{k:v for k,v in result.items() if k!="section"},flush=True)
        (args.out/f"joint-{pol}.json").write_text(json.dumps(result,indent=2)+"\n")
        validate(pdk,pol,{"short":result["section"]},lengths=True,files=files,workers=args.threads)


if __name__=="__main__":
    main()
