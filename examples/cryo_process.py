"""Transfer the SG13G2 PSP corner shifts to the calibrated physical sections.

    python examples/cryo_process.py --pdk DIR --sections TYPICAL --out OUTPUT

Use --calibrate-only to inspect the 300 K threshold and on-current shifts.
Each output directory holds a process-specific substitution for cryo_liberty.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np
from electronsim import Circuit, device
from cryo_recenter import (CELL_LENGTHS, card_filename, cold_curves, extract_card, knob,
                           section_at_length, substitution)


PROCESSES = ("ss", "ff", "sf", "fs")


def multipliers(path, process, pol):
    body = re.search(rf"^\s*\.lib\s+mos_{process}\s*$([\s\S]*?)^\s*\.endl\b",
                     path.read_text(), re.M | re.I)
    if not body:
        raise ValueError(f"missing mos_{process} in {path}")
    pairs = re.findall(rf"^\s*\.param\s+sg13g2_lv_{pol}mos_(\w+)\s*=\s*([-+.\deE]+)",
                       body[1], re.M | re.I)
    return {key.lower():float(value) for key,value in pairs}


def grid_transfer(section):
    sign=1 if section["structure"]["polarity"]=="n" else -1
    voltage=sign*np.linspace(0.,1.2,121)
    volts=np.column_stack((np.full(121,sign*1.2),voltage,np.zeros((121,2))))
    return sign*voltage, sign*device.grid_current(section,300.,volts)


def psp_transfer(pdk, pol, process):
    sign=1 if pol=="n" else -1
    models=pdk/"libs.tech/ngspice/models/cornerMOSlv.lib"
    net=f'''.lib "{models}" mos_{process}
.temp 26.85
Vg g 0 0
Vd d 0 {sign*1.2}
Xd d g 0 0 sg13_lv_{pol}mos w=10u l=130n
'''
    c=Circuit(net,osdi=[pdk/"libs.tech/ngspice/osdi/psp103.osdi"])
    r=c.dc("vg",0.,sign*1.2,sign*.005)
    return sign*r.sweep, -sign*r["i(vd)"]


def threshold(curve, current):
    vg,ids=curve
    mask=ids>0
    log_i=np.log(ids[mask])
    if not (log_i[0]<np.log(current)<log_i[-1]) or np.any(np.diff(log_i)<0):
        # Drain or gate leakage can turn the first few off samples around.
        j=np.flatnonzero((ids[:-1]<current) & (ids[1:]>=current))
        if len(j)!=1 or ids[j[0]]<=0:
            raise ValueError("threshold is not bracketed by a unique positive-current interval")
        a=j[0]
        return np.interp(np.log(current),np.log(ids[a:a+2]),vg[a:a+2])
    return np.interp(np.log(current),log_i,vg[mask])


def corner_section(pdk, pol, process, typical, grid_tt, psp_tt):
    sign=1 if pol=="n" else -1
    path=pdk/"libs.tech/ngspice/models/cornerMOSlv.lib"
    tt=multipliers(path,"tt",pol)
    values=multipliers(path,process,pol)
    ratios={k:values[k]/tt[k] for k in ("toxo","toxovo","rsw1","cjorbot","cjorsti","cjorgat")}
    base=deepcopy(typical)
    base["structure"]["oxide_thickness"]*=ratios["toxo"]
    base["access_ohm_um"]*=ratios["rsw1"]
    psp=psp_transfer(pdk,pol,process)
    # The two turn-on targets straddle the reported 100 nA/µm threshold
    # on the 10 µm-wide DUT. Ion is the absolute corner-minus-typical shift.
    currents=[.8e-6,1.2e-6]
    gates=[threshold(grid_tt,i)+threshold(psp,i)-threshold(psp_tt,i) for i in currents]
    ion=grid_tt[1][-1]+psp[1][-1]-psp_tt[1][-1]
    volts=[[sign*1.2,sign*g,0.,0.] for g in [*gates,1.2]]
    doping=base["structure"]["channel_doping"]
    # Effective surface implant represents the change in surface potential.
    # The high-field velocity accounts for the remaining drive shift.
    knobs=[knob("channel_doping",doping,.05*doping,5*doping,.005*doping),
           knob("saturation_velocity_scale",1.,.15,5.,.005)]
    fit=device.calibrate_mosfet(base,300.,volts,sign*np.array([*currents,ion]),knobs)
    if not fit["converged"]:
        raise RuntimeError(fit["termination"])
    section=fit["section"]
    measured=grid_transfer(section)
    def shift(a,b):
        return dict(threshold_mv=1000*(threshold(a,1e-6)-threshold(b,1e-6)),
                    ion_ua_um=(a[1][-1]-b[1][-1])*1e5, ion_ratio=a[1][-1]/b[1][-1])
    report=dict(psp=shift(psp,psp_tt),grid=shift(measured,grid_tt), ratios=ratios,
                current_error_pct=100*(measured[1][-1]/ion-1))
    report["threshold_error_mv"]=report["grid"]["threshold_mv"]-report["psp"]["threshold_mv"]
    return section,report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdk",type=Path,required=True)
    ap.add_argument("--sections",type=Path,help="directory of calibrated typical sections")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--process",nargs="+",choices=PROCESSES,default=PROCESSES)
    stage=ap.add_mutually_exclusive_group()
    stage.add_argument("--calibrate-only",action="store_true")
    stage.add_argument("--extract-only",action="store_true",help="read the saved corner sections and shifts from OUTPUT")
    ap.add_argument("--threads",type=int,choices=range(1,33),metavar="N",default=4)
    args=ap.parse_args()
    pdk=args.pdk.resolve()
    if not (pdk/"libs.tech/ngspice/osdi/psp103.osdi").is_file():
        print("Skipping corner extraction. The SG13G2 PSP kit is required.")
        return
    if not args.extract_only and args.sections is None:
        ap.error("--sections is required for calibration")
    if not args.extract_only:
        for pol in ("n","p"):
            typical=json.loads((args.sections/f"section-{pol}.json").read_text())["short"]
            grid_tt=grid_transfer(typical)
            psp_tt=psp_transfer(pdk,pol,"tt")
            for corner in args.process:
                directory=args.out/corner
                directory.mkdir(parents=True,exist_ok=True)
                section,report=corner_section(pdk,pol,corner,typical,grid_tt,psp_tt)
                for key,data in (("section",section),("shifts",report)):
                    (directory/f"{key}-{pol}.json").write_text(json.dumps(data,indent=2)+"\n")
                print(corner,pol,json.dumps(report),flush=True)
    if args.calibrate_only:
        return
    for corner in args.process:
        directory=args.out/corner
        def extract(job):
            pol,nm=job
            base=json.loads((directory/f"section-{pol}.json").read_text())
            section=section_at_length(base,nm/1000)
            # Parallelize independent lengths within one bounded worker pool.
            # The grid sweeps of an individual fit run sequentially.
            try:
                nominal=Path(__file__).resolve().parent/"data/sg13-cryo"/card_filename(pol,nm)
                card=extract_card(cold_curves(section,workers=1),pol,nm/1000,
                                  retry_from=json.loads(nominal.read_text()))
            except (RuntimeError,ValueError) as err:
                raise RuntimeError(f"{corner} {pol}MOS {nm} nm: {err}") from err
            from cryo_noise_cards import transfer_noise
            reference=json.loads((nominal.parent/card_filename(pol,130)).read_text())
            transfer_noise(pdk,reference,card,pol,nm,corner)
            (directory/card_filename(pol,nm)).write_text(json.dumps(card,indent=2)+"\n")
            return pol,nm,card
        jobs=[(p,nm) for p,lengths in CELL_LENGTHS.items() for nm in lengths]
        cards={p:{} for p in CELL_LENGTHS}
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            for pol,nm,card in pool.map(extract,jobs):
                cards[pol][nm]=card
        scales={p:json.loads((directory/f"shifts-{p}.json").read_text())["ratios"] for p in cards}
        (directory/"sg13_lv.spice").write_text(substitution(pdk,cards,scales))


if __name__=="__main__":
    main()
