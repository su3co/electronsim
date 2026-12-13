"""Compare traced OpenSTA power with integrated SG13G2 supply energy.

Pass a generated --library, --pdk and --out. Use --accumulator DIR to check
the 12-bit accumulator mapped by cryo_design_timing.py, or --cell NAME to
check a single sequential cell. With neither option, check all sequential cells.
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess

import numpy as np

from electronsim import Circuit, liberty
from electronsim.characterize import Cell, Conditions, _headers, logic
from cryo_liberty import corners, library_name, REFERENCE
from cryo_recenter import supply_energy
from ihp_counter import crossings


def traced_power(out, top, scopes, result, start, end, cfg, clock, period, library, sta):
    lines=["$timescale 1fs $end",f"$scope module {top} $end"]
    initial=[]
    events=[]
    count=0
    for instance,pins in scopes.items():
        if instance:
            lines.append(f"$scope module {instance} $end")
        for pin,node in pins.items():
            signal=result[f"v({node.lower()})"]
            ident=f"n{count}"
            count+=1
            lines.append(f"$var wire 1 {ident} {pin} $end")
            bit=int(np.interp(start,result.time,signal)>=cfg.vdd/2)
            initial.append(f"{bit}{ident}")
            for t in crossings(result.time,signal,cfg.vdd/2):
                if start<t<=end:
                    bit=1-bit
                    events.append((round((t-start)*1e15),f"{bit}{ident}"))
        if instance:
            lines.append("$upscope $end")
    lines+=["$upscope $end","$enddefinitions $end","#0","$dumpvars",*initial,"$end"]
    for t,value in sorted(events):
        lines.extend([f"#{t}",value])
    lines.append(f"#{round((end-start)*1e15)}")
    (out/"activity.vcd").write_text("\n".join(lines)+"\n")
    # The full-ramp duration describes the same source on the transistor bench.
    constraints=[f"create_clock -name clk -period {period/cfg.time:.12g} [get_ports {clock}]"]
    for edge in ("rise","fall"):
        slew=50e-12/cfg.ramp(1.,edge)
        constraints.extend([f"set_clock_transition -{edge} {slew:.12g} [get_clocks clk]",
                            f"set_input_transition -{edge} {slew:.12g} [all_inputs -no_clocks]"])
    (out/"power.tcl").write_text("\n".join(["read_liberty $::env(ES_LIBRARY)","read_verilog circuit.v",f"link_design {top}",
                  *constraints,f"set_load {2e-15/cfg.cap:.12g} [all_outputs]",f"read_vcd -scope {top} activity.vcd",
                  "report_activity_annotation","report_power -digits 9"])+"\n")
    proc=subprocess.run([sta,"-no_init","-no_splash","-exit","power.tcl"],cwd=out,env=dict(os.environ,ES_LIBRARY=str(library)),
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/"sta.log").write_text(proc.stdout)
    if proc.returncode or re.search(r"^\s*(Error|Warning)\b",proc.stdout,re.M|re.I):
        raise ValueError(f"OpenSTA failed, see {out/'sta.log'}")
    if not re.search(r"^unannotated\s+0\b",proc.stdout,re.M):
        raise ValueError(f"Incomplete activity annotation, see {out/'sta.log'}")
    watts=float(re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)",proc.stdout,re.M)[1])
    return watts*period*1e15


def event_energy(fixture,src,state,q,after,q_next):
    """Evaluate the groups selected by one known transition at the fixture load."""
    before=fixture.full(state,q)
    final=fixture.full(after,q_next)
    toggles=[p for p in fixture.outputs if before[p]!=final[p]]
    cfg=fixture.c
    input_edge="rise" if after[src] else "fall"
    slew=50e-12/cfg.ramp(1.,input_edge)
    total=0.
    for owner in [src,*toggles]:
        arcs=[a for a in fixture.cell.group("pin",owner).groups("internal_power")
              if a.attr("related_pin",owner)==src and logic(a.attr("when","1"),before)]
        if len(arcs)!=1:
            raise ValueError(f"{fixture.cell.label}/{owner}: {len(arcs)} energy groups for {src} in {before}")
        edge="rise" if final[owner] else "fall"
        tab=arcs[0].groups(edge+"_power")[0]
        axes=cfg.axes(tab)
        rows=tab.rows()
        if not axes:
            value=rows[0][0]
        elif len(axes)==1:
            value=np.interp(slew,axes[0][1],np.ravel(rows))
        else:
            values=[np.interp(2e-15/cfg.cap,axes[1][1],row) for row in rows]
            value=np.interp(slew,axes[0][1],values)
        total+=value*cfg.energy
        if owner!=src and final[owner]:
            total+=2e-15*cfg.vdd**2
    return total


def single_cell(fixture, period, cycles, rng):
    cell=fixture.cell
    inputs=[p.label for p in cell.groups("pin") if p.attr("direction")=="input"]
    outputs=[p.label for p in cell.groups("pin") if p.attr("direction")=="output"]
    seq,clock=fixture.seq,fixture.clock
    state={p:0 for p in inputs}
    controls={seq.attr(k).strip("!'"):seq.attr(k).isidentifier() for k in ("clear","preset") if seq.attr(k)}
    state.update({p:int(not active) for p,active in controls.items()})
    waves={pin:[(0,bit)] for pin,bit in state.items()}
    # Keep data and both asynchronous controls clear of clock edges. One
    # randomly selected pin can change in each phase, including the opaque phase.
    q=0
    expected=[]
    energy=0.
    for i in range(cycles+2):
        for phase in (0,1):
            waves[clock].append(((i+.25+.5*phase)*period,1-phase))
            updated=dict(state,**{clock:1-phase})
            following=fixture.successor(state,q,updated)
            if 1<=i<=cycles:
                energy+=event_energy(fixture,clock,state,q,updated,following)
            q,state=following,updated
            expected.append(((i+.43+.5*phase)*period,sum(int(fixture.full(state,q)[p])<<b for b,p in enumerate(outputs))))
            if rng.random()<.25:
                continue
            pin=rng.choice([p for p in inputs if p!=clock])
            bit=1-state[pin]
            if pin in controls and bit==controls[pin] and any(state[p]==v for p,v in controls.items() if p!=pin):
                continue
            updated=dict(state,**{pin:bit})
            following=fixture.successor(state,q,updated)
            if 1<=i<=cycles:
                energy+=event_energy(fixture,pin,state,q,updated,following)
            q,state=following,updated
            waves[pin].append(((i+.49+.5*phase)*period,bit))
    scopes={"":{p:p for p in inputs+outputs},"dut":{p:p for p in inputs+outputs}}
    ports=", ".join(["input "+p for p in inputs]+["output "+p for p in outputs])
    rtl=f"module sample({ports});\n  {cell.label} dut ("+", ".join(f".{p}({p})" for p in inputs+outputs)+");\nendmodule\n"
    return "sample",clock,outputs,scopes,{"dut":cell.label},waves,rtl,expected,energy*1e15/cycles


def accumulator(folder,period,cycles,rng):
    module=json.loads((folder/"mapped.json").read_text())["modules"]["accumulator"]
    scopes={"":{}}
    for name,p in module["ports"].items():
        for i,bit in enumerate(p["bits"]):
            port=f"{name}[{i}]" if len(p["bits"])>1 else name
            scopes[""][port]=f"n{bit}"
    types={}
    for instance,cell in module["cells"].items():
        types[instance]=cell["type"]
        scopes[instance]={p:f"n{bits[0]}" for p,bits in cell["connections"].items()}
    waves={p:[(0,0)] for p in scopes[""] if not p.startswith("sum")}
    waves["reset_n"].append((.75*period,1))
    expected=[]
    total=valid=sample=0
    for i in range(cycles+2):
        waves["clk"].extend([((i+.25)*period,1),((i+.75)*period,0)])
        if i and valid:
            total=(total+sample)&4095
        expected.append(((i+.9)*period,total))
        sample,valid=rng.randrange(4096),rng.randrange(2)
        for p,value in [("valid",valid)]+[(f"sample[{b}]",(sample>>b)&1) for b in range(12)]:
            if waves[p][-1][1]!=value:
                waves[p].append(((i+.8)*period,value))
    outputs=[f"sum[{b}]" for b in range(12)]
    return "accumulator","clk",outputs,scopes,types,waves,(folder/"mapped.v").read_text(),expected,None


def compare(out, fixture, cfg, headers, models, osdi, kelvin, period, cycles, library, sta):
    top,clock,outputs,scopes,types,waves,rtl,expected,event_sum=fixture
    out.mkdir(parents=True,exist_ok=True)
    (out/"circuit.v").write_text(rtl)
    lines=[f".temp {kelvin-273.15:.12g}",models,f"Vdd vdd 0 PWL(0 0 300p {cfg.vdd})"]
    for i,(pin,pwl) in enumerate(waves.items()):
        node=scopes[""][pin]
        prev=pwl[0][1]
        points=["0 0",f"300p {prev*cfg.vdd:.12g}"]
        for t,bit in pwl[1:]:
            points.extend((f"{t-25e-12:.12g} {prev*cfg.vdd:.12g}",f"{t+25e-12:.12g} {bit*cfg.vdd:.12g}"))
            prev=bit
        lines.append(f"Vin{i} {node} 0 PWL("+" ".join(points)+")")
    for inst,name in types.items():
        nodes=dict(scopes[inst],VDD="vdd",VSS="0")
        lines.append(" ".join(["X"+inst,*[nodes[p] for p in headers[name]],name]))
    for i,pin in enumerate(outputs):
        lines.append(f"Cload{i} {scopes[''][pin]} 0 2f")
    deck="\n".join(lines)+"\n"
    (out/"circuit.spice").write_text(deck)
    start,end=period,(cycles+1)*period
    sim=Circuit(deck,osdi=osdi).tran(10e-12,end,tmax=15e-12)
    for t,value in expected:
        if start<t<end:
            word=sum((int(np.interp(t,sim.time,sim[f"v({scopes[''][p]})"])>=cfg.vdd/2)<<i) for i,p in enumerate(outputs))
            if word!=value:
                raise ValueError(f"{top} at {t:g} s produced {word}, expected {value}")
    energy=supply_energy(sim,start,end,cycles,cfg.vdd)*1e15
    sta_energy=traced_power(out,top,scopes,sim,start,end,cfg,clock,period,library,sta)
    row=dict(cycles=cycles,period_ns=period*1e9,sta_fj=sta_energy,transistor_fj=energy,error_pct=100*(sta_energy/energy-1))
    if event_sum is not None:
        row["event_sum_fj"]=event_sum
    (out/"energy.json").write_text(json.dumps(row,indent=2)+"\n")
    return row


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ("pdk","library","out"):
        ap.add_argument("--"+flag,type=Path,required=True)
    group=ap.add_mutually_exclusive_group()
    group.add_argument("--accumulator",type=Path)
    group.add_argument("--cell")
    ap.add_argument("--sta",default="sta")
    ap.add_argument("--cycles",type=int,default=32)
    ap.add_argument("--seed",type=int,default=17)
    args=ap.parse_args()
    sta=shutil.which(args.sta)
    if not sta:
        print("Skipping power comparison. OpenSTA is required.")
        return
    if args.cycles<1:
        ap.error("--cycles must be positive")
    pdk=args.pdk.resolve()
    path=args.library.resolve()
    lib=liberty.read(path)
    cfg=Conditions(lib)
    t=round(float(lib.attr("nom_temperature"))+273.15,6)
    model,process=next((m,c) for m in ("card","psp") for c in REFERENCE if library_name(m,c,t)==lib.label)
    _,_,include,osdi=next(corners(pdk,model,[t],t,process=process))
    spice=pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"
    models=include+f'\n.include "{spice}"'
    headers=_headers(spice)
    rng=random.Random(args.seed)
    period=8e-9
    if args.accumulator:
        items=[("accumulator",accumulator(args.accumulator,period,args.cycles,rng))]
    else:
        cells=([lib.group("cell","sg13g2_"+args.cell.removeprefix("sg13g2_"))] if args.cell else
               [c for c in lib.groups("cell") if c.groups("ff") or c.groups("latch") or c.attr("clock_gating_integrated_cell")])
        items=[(c.label,single_cell(Cell(c,cfg,headers[c.label],include,spice,t-273.15),period,args.cycles,random.Random(args.seed))) for c in cells]
    for name,fixture in items:
        row=compare(args.out/lib.label/name,fixture,cfg,headers,models,osdi,t,period,args.cycles,path,str(Path(sta).resolve()))
        print(f"{name}: {row['sta_fj']:.2f} / {row['transistor_fj']:.2f} fJ per cycle ({row['error_pct']:+.2f}%)",flush=True)


if __name__=="__main__":
    main()
