"""Cell delay spread from seeded, independent per-transistor process-kit mismatch."""
import json
import os
from pathlib import Path

import numpy as np
from electronsim import Circuit
from electronsim.characterize import Conditions, _headers
from cryo_design_path import side_states
from cryo_recenter import CELL_LENGTHS, card_filename, substitution
from ihp_counter import crossings


def measure_cell(cell,cfg,headers,include,osdi,t,runs,seed):
    """Use a sensitised combinational arc at the centre of its reference table."""
    for output in cell.groups("pin"):
        if output.attr("direction")!="output" or not output.attr("function"):
            continue
        arcs=[arc for arc in output.groups("timing") if arc.groups("cell_rise") and
              arc.attr("timing_type","combinational")=="combinational" and not arc.attr("when")]
        if arcs:
            break
    else:
        raise ValueError(f"{cell.label} has no unconditional combinational propagation arc")
    arc=arcs[0]
    src=arc.attr("related_pin")
    for out_up in (0,1):
        sides=next(side_states(cell,src,output.label,1,out_up),None)
        if sides is not None:
            break
    else:
        raise ValueError(f"Cannot sensitise {cell.label} from {src} to {output.label}")
    axes={key:values[len(values)//2] for key,values in cfg.axes(arc.groups("cell_rise")[0])}
    slew=axes["input_net_transition"]
    load=axes["total_output_net_capacitance"]*cfg.cap
    up,down=cfg.ramp(slew,"rise"),cfg.ramp(slew,"fall")
    levels={pin:("vdd" if bit else "0") for pin,bit in sides.items()}
    levels.update({src:"in",output.label:"out","VDD":"vdd","VSS":"0"})
    pins=" ".join(levels.get(p,"unused_"+p) for p in headers[cell.label.lower()])
    hold=max(1e-9,20*max(up,down))
    net=f""".temp {t-273.15:.12g}
{include}
Vdd vdd 0 {cfg.vdd:g}
Vin in 0 PULSE(0 {cfg.vdd:g} {hold:.12g} {up:.12g} {down:.12g} {hold:.12g} {8*hold:.12g})
Xdut {pins} {cell.label}
Cload out 0 {load:.12g}
"""
    batch=Circuit(net,osdi=osdi).monte_carlo(runs,"tran",signals=["v(out)","v(in)"],seed=seed,
                                             tstep=1e-12,tmax=2e-12,tstop=4*hold)
    if any(batch.failed):
        raise RuntimeError(f"{cell.label} Monte Carlo sample failed: {next(x for x in batch.failed if x)}")
    delays={"rise":[],"fall":[]}
    for vin,vout in zip(batch["v(in)"],batch["v(out)"]):
        for rising in (False,True):
            driven=rising==bool(out_up)
            direction="rise" if rising else "fall"
            launch=crossings(batch.sweep,vin,cfg.levels["rise" if driven else "fall"][0],rising=driven)
            crossing=crossings(batch.sweep,vout,cfg.levels[direction][1],rising=rising)
            if len(launch)!=1 or len(crossing)!=1:
                raise ValueError(f"{cell.label} sample has an ambiguous {direction} delay")
            delays[direction].append(float((crossing[0]-launch[0])*1e12))
    return dict(cell=cell.label,source=src,output=output.label,side_pins=sides,slew_ps=slew*cfg.time*1e12,
                load_ff=load*1e15,edges={d:dict(mean_ps=float(np.mean(x)),sigma_ps=float(np.std(x,ddof=1)))
                                        for d,x in delays.items()})


def run(args,pdk,reference,spice,cells):
    if args.monte_carlo<2 or args.seed<0:
        raise ValueError("Monte Carlo requires at least two samples and a nonnegative seed")
    cold=args.cold_mismatch_temperature
    scales=args.cold_avt_scale,args.cold_abeta_scale
    if not np.isfinite(cold) or cold<=0 or not all(np.isfinite(x) and x>=0 for x in scales):
        raise ValueError("Select a positive finite mismatch temperature and finite nonnegative coefficient scales")
    # Circuit.monte_carlo uses the native Rayon pool for independent draws.
    os.environ["RAYON_NUM_THREADS"]=str(args.threads)
    cfg=Conditions(reference)
    headers=_headers(spice)
    selected=cells or ["sg13g2_inv_1","sg13g2_nand2_1","sg13g2_nor2_1"]
    models=pdk/"libs.tech/ngspice/models"
    inputs=[("psp",[300.]),("card",args.temperature or list(dict.fromkeys((300.,cold))))]
    for kind,temps in inputs:
        if args.model not in ("both",kind):
            continue
        if kind=="psp":
            module=pdk/"libs.tech/ngspice/osdi/psp103.osdi"
            if not module.is_file():
                print("Skipping PSP mismatch. The compiled model is absent.")
                continue
            osdi=[module]
            include=f'.lib "{models}/cornerMOSlv.lib" mos_{args.process}_mismatch'
            cases=[(t,include,(1.,1.),"") for t in temps]
        else:
            osdi=[]
            folder=args.card_dir or Path(__file__).resolve().parent/"data/sg13-cryo"
            if not args.card_dir and args.process!="tt":
                folder=folder/args.process
            cards={p:{nm:json.loads((folder/card_filename(p,nm)).read_text()) for nm in lengths}
                   for p,lengths in CELL_LENGTHS.items()}
            ratios={p:json.loads((folder/f"shifts-{p}.json").read_text())["ratios"]
                    for p in cards} if args.process!="tt" else None
            def card_include(suffix,coefficients):
                wrapper=args.out/f"sg13_{args.process}{suffix}_mismatch.spice"
                wrapper.write_text(substitution(pdk,cards,ratios,mismatch=True,mismatch_scales=coefficients))
                return f'.include "{wrapper.resolve()}"'
            base=card_include("",(1.,1.))
            cases=[(t,base,(1.,1.),"") for t in temps]
            if cold in temps:
                # Keep the random draws paired. Only the two Pelgrom coefficients change.
                tag=f"_avt{scales[0]:g}_abeta{scales[1]:g}"
                cases.append((cold,card_include(tag,scales),scales,tag))
        for t,include,coefficients,tag in cases:
            include+=f'\n.include "{models}/diodes.lib"\n.include "{spice}"'
            rows=[measure_cell(reference.group("cell",name),cfg,headers,include,osdi,t,args.monte_carlo,args.seed)
                  for name in selected]
            report=dict(model=kind,process=args.process,temperature_k=t,runs=args.monte_carlo,seed=args.seed,cells=rows,
                        threshold_coefficient_scale=coefficients[0],current_factor_coefficient_scale=coefficients[1])
            path=args.out/f"{kind}_{args.process}_{t:g}K{tag}.mismatch.json"
            path.write_text(json.dumps(report,indent=2)+"\n")
            print(f"{path}: {args.monte_carlo} samples per cell",flush=True)
