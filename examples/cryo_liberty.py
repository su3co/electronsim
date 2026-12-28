"""Characterize SG13G2 standard cells at the reference and extrapolated cold corners.

    python examples/cryo_liberty.py --pdk DIR --out DIR --threads 8
    python examples/cryo_liberty.py --pdk DIR --out DIR --cells inv_1 nand2_1 --temperature 77

Each Liberty file is accompanied by the measured points, per-cell error
distributions and any missing arcs. Pass --counter to run the timing comparison.
"""
import argparse
import csv
import gzip
import json
from collections import defaultdict, deque
from dataclasses import asdict, replace
from pathlib import Path
import shutil

import numpy as np

from electronsim import liberty
from electronsim.characterize import characterize


def distribution(records):
    groups=defaultdict(list)
    for r in records:
        quantity=r.timing_type if r.quantity.endswith("_constraint") else r.quantity
        if np.isfinite(r.reference) and r.reference!=0:
            error=100*abs(r.value-r.reference)/abs(r.reference)
            for cell in ("ALL",r.cell):
                groups[cell,quantity].append(error)
    return [{"cell":c,"quantity":k,"points":len(v),"median_pct":float(np.median(v)),
             "p95_pct":float(np.percentile(v,95))} for (c,k),v in sorted(groups.items())]


# Supply and temperature for measurement come from the selected Liberty.
REFERENCE = {"tt":"typ_1p20V_25C", "ss":"slow_1p08V_125C", "ff":"fast_1p32V_m40C",
             "sf":"typ_1p20V_25C", "fs":"typ_1p20V_25C"}  # Mixed processes use the nominal supply and axes.


def library_name(model, process, t):
    corner = "" if process=="tt" else "_"+process
    return f"sg13g2_stdcell_{model}{corner}_{t:g}K".replace(".", "p")


def corners(pdk, model, temperatures, reference_k, *, counter=False, process="tt", card_dir=None):
    models=pdk/"libs.tech/ngspice/models"
    diode=f'\n.include "{models}/diodes.lib"' if (models/"diodes.lib").is_file() else ""
    if model in ("psp","both"):
        osdi=pdk/"libs.tech/ngspice/osdi/psp103.osdi"
        if osdi.is_file():
            warm = temperatures if model=="psp" and temperatures else [reference_k]
            if counter and process=="tt" and not temperatures and 300. not in warm:
                warm = [*warm, 300.]
            for t in warm:
                yield "psp",t,f'.lib "{models}/cornerMOSlv.lib" mos_{process}'+diode,[osdi]
        else:
            print("Skipping PSP. The kit has no compiled psp103.osdi.")
    if model in ("card","both"):
        if card_dir is None:
            card_dir = Path(__file__).resolve().parent/"data/sg13-cryo"
            if process!="tt":
                card_dir = card_dir/process
        models=card_dir.resolve()/"sg13_lv.spice"
        if not models.is_file():
            raise FileNotFoundError(f"Missing {process} substitution: {models}")
        for t in (temperatures or [300.,77.,4.2]):
            yield "card",t,f'.include "{models}"'+diode,[]


def compare_psp(records, path):
    # Multiple arcs may share a pin and condition. Keep reference order within
    # identical keys just as the Liberty reader does.
    keys = ("cell", "pin", "arc", "when", "timing_type", "quantity", "row", "column")
    values = defaultdict(deque)
    with gzip.open(path, "rt", newline="") as source:
        for row in csv.DictReader(source):
            values[tuple(row[k] for k in keys)].append(float(row["value"]))
    matched = []
    for record in records:
        key = tuple(str(getattr(record, k)) for k in keys)
        if values[key]:
            matched.append(replace(record, reference=values[key].popleft()))
    return distribution(matched)


def save(out, library, report, threads, psp_points=None):
    name=library.label
    liberty.write(library,out/(name+".lib"))
    records=report.pop("records")
    if records:
        with gzip.open(out/(name+".csv.gz"),"wt",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(asdict(records[0])))
            w.writeheader()
            for record in records: w.writerow(asdict(record))
    report["threads"]=threads
    report["cells"]=len(library.groups("cell"))
    report["distributions"]=distribution(records)
    if psp_points and psp_points.is_file():
        report["psp_comparison"] = dict(source=psp_points.name, distributions=compare_psp(records, psp_points))
    (out/(name+".json")).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"{name}: {report['cells']} cells, {report['runs']} solves in {report['seconds']:.2f} s "
          f"({report['runs']/report['seconds']:.1f}/s)",flush=True)
    for row in report["distributions"]:
        if row["cell"]=="ALL":
            print(f"  {row['quantity']:20} {row['points']:6} points  "
                  f"median {row['median_pct']:7.2f}%  p95 {row['p95_pct']:7.2f}%")
    for cell,reasons in report["errors"].items():
        print(f"  {cell}: {len(reasons)} omissions. {reasons[0]}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdk",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--cells",nargs="+",help="short or complete cell names")
    ap.add_argument("--temperature",nargs="+",type=float,help="kelvin, default 300, 77 and 4.2 for cards")
    ap.add_argument("--threads",type=int,default=4,choices=range(1,33),metavar="N")
    ap.add_argument("--model",choices=("both","card","psp"),default="both")
    ap.add_argument("--process",choices=REFERENCE,default="tt",help="select the process; mixed corners use the typical supply and reference axes")
    ap.add_argument("--card-dir",type=Path,help="directory of the selected process substitution")
    ap.add_argument("--sta",help="OpenSTA executable (default: sta on PATH)")
    ap.add_argument("--monte-carlo",type=int,metavar="N",help="measure mismatch delay spread for combinational cells")
    ap.add_argument("--cold-mismatch-temperature",type=float,default=4.2,metavar="K",
                    help="also measure scaled card mismatch at this temperature (default 4.2 K)")
    ap.add_argument("--cold-avt-scale",type=float,default=1.22,help="cold threshold-mismatch coefficient multiplier")
    ap.add_argument("--cold-abeta-scale",type=float,default=1.75,help="cold current-factor mismatch coefficient multiplier")
    ap.add_argument("--seed",type=int,default=17,help="first Monte Carlo sample seed")
    ap.add_argument("--pin-charge-window",choices=("settled","ramp"),default="settled",
                    help="integrate input charge until the output has settled or over the input ramp alone")
    ap.add_argument("--counter",action="store_true",help="compare counter STA and transistor timing")
    ap.add_argument("--extend-slews",action="store_true",help="measure timing down to the fastest output edge and lightest receiver")
    args=ap.parse_args()
    pdk=args.pdk.resolve()
    folder=pdk/"libs.ref/sg13g2_stdcell"
    ref=folder/"lib"/f"sg13g2_stdcell_{REFERENCE[args.process]}.lib"
    spice=folder/"spice/sg13g2_stdcell.spice"
    if not ref.is_file() or not spice.is_file():
        print("Skipping SG13G2 characterization. The selected reference Liberty and SPICE cell files are required.")
        return
    reference=liberty.read(ref)
    temps=args.temperature
    if temps and not all(np.isfinite(t) and t>0 for t in temps):
        ap.error("temperature must be positive and finite")
    args.out.mkdir(exist_ok=True,parents=True)
    cells=["sg13g2_"+c.removeprefix("sg13g2_") for c in args.cells] if args.cells else None
    if args.monte_carlo is not None:
        from cryo_mismatch import run
        run(args,pdk,reference,spice,cells)
        return
    sta=shutil.which(args.sta or "sta")
    reference_k = float(reference.attr("nom_temperature")) + 273.15
    if not sta and (args.counter or args.sta):
        print("Skipping timing-tool checks. OpenSTA was not found.")
    for model,t,include,osdi in corners(pdk,args.model,temps,reference_k,counter=args.counter,process=args.process,card_dir=args.card_dir):
        name=library_name(model,args.process,t)
        lib,report=characterize(reference,spice,include,t,osdi=osdi,cells=cells,threads=args.threads,name=name,pin_charge_window=args.pin_charge_window,extend_slews=args.extend_slews)
        warm_name = library_name("psp",args.process,t)
        if args.process=="tt" and not (args.out/(warm_name+".csv.gz")).is_file():
            warm_name = library_name("psp",args.process,reference_k)
        psp_points = args.out / (warm_name + ".csv.gz") if model == "card" and t == 300. else None
        save(args.out,lib,report,args.threads,psp_points)
        if sta:
            from cryo_counter_timing import compare, run_sta
            if args.counter:
                compare(pdk,args.out.resolve(),lib,include,osdi,t,sta)
            else:
                run_sta(sta,args.out.resolve(),lib,"")
                print("  OpenSTA read the library.")


if __name__=="__main__":
    main()
