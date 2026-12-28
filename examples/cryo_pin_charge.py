"""Compare the two input capacitances of a timing library with the transistors they stand for.

    python examples/cryo_pin_charge.py pins --pdk DIR --model psp --temperature 298.15
    python examples/cryo_pin_charge.py stage --pdk DIR --temperature 300
    python examples/cryo_pin_charge.py paths --pdk DIR --temperature 300
    python examples/cryo_pin_charge.py design --pdk DIR --mapped DESIGN --top picorv32 --library A.lib B.lib

"settled" counts the charge into the pin until the output has settled, "ramp" up to the end of the input ramp.
pins compares both with the kit's own values, between the two directions and between two table corners.
stage replaces a receiver by a capacitor of either value and compares its driver's delay, edge and supply energy.
paths times random paths of 5 to 12 cells from the library's tables and by a transient of the same cells.
design does so for the slowest register paths of a design that cryo_design_timing.py mapped, with OpenSTA.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import shutil

import numpy as np

from electronsim import Circuit, _core, liberty
from electronsim.characterize import Cell, Conditions, _headers, characterize, logic
from cryo_liberty import REFERENCE, corners
from ihp_counter import crossings

WINDOWS = "settled", "ramp"
VDD = 1.2
# Cells on a path with the input that switches and the levels that let it through.
ON_PATH = [("inv_1","A",{}),("inv_2","A",{}),("inv_4","A",{}),("buf_1","A",{}),("buf_2","A",{}),
           ("nand2_1","A",{"B":1}),("nand2_1","B",{"A":1}),("nor2_1","A",{"B":0}),("nor2_1","B",{"A":0}),
           ("nand3_1","B",{"A":1,"C":1}),("nor3_1","B",{"A":0,"C":0}),("and2_1","A",{"B":1}),("or2_1","B",{"A":0}),
           ("a21oi_1","A1",{"A2":1,"B1":0}),("o21ai_1","A1",{"A2":0,"B1":1})]
OFF_PATH = ["inv_1","inv_2","buf_1","nand2_1","nor2_1","xor2_1","mux2_1","a21oi_1","nand3_1","dfrbp_1"]
RECEIVERS = ["inv_1","inv_4","buf_1","nand2_1","nor2_1","a21oi_1","mux2_1"]


def spread(v):
    v=100*np.asarray(v)
    return f"{np.median(v):+6.1f}% ({np.percentile(v,5):+6.1f} to {np.percentile(v,95):+6.1f})"


class Kit:
    def __init__(self,pdk,model,kelvin,threads):
        folder=pdk/"libs.ref/sg13g2_stdcell"
        self.cells=folder/"spice/sg13g2_stdcell.spice"
        self.reference=liberty.read(folder/"lib"/f"sg13g2_stdcell_{REFERENCE['tt']}.lib")
        self.headers=_headers(self.cells)
        self.kelvin,self.threads=kelvin,threads
        _,_,self.include,self.osdi=next(corners(pdk,model,[kelvin],kelvin))
        self.functions={}
        for cell in self.reference.groups("cell"):
            pins=cell.groups("pin")
            self.functions[cell.label.removeprefix("sg13g2_")]=(
                [p.label for p in pins if p.attr("direction")=="input"],
                {p.label:p.attr("function") for p in pins if p.attr("direction")=="output"})

    def libraries(self,names):
        return {w:characterize(self.reference,self.cells,self.include,self.kelvin,osdi=self.osdi,threads=self.threads,
                               cells=["sg13g2_"+c for c in names],pin_charge_window=w)[0] for w in WINDOWS}

    def instance(self,name,cell,nets):
        fixed={"VDD":"vdd","VSS":"0"}
        return " ".join([f"x{name}",*(nets.get(p,fixed.get(p,f"{name}_{p}")) for p in self.headers["sg13g2_"+cell]),"sg13g2_"+cell])

    def transient(self,body,stop,step):
        head=f"* cells\n{self.include}\n.include \"{self.cells}\"\n.temp {self.kelvin-273.15:.12g}\nvdd vdd 0 {VDD}\n"
        return Circuit(head+body,osdi=self.osdi).tran(step,stop,tmax=step)


def pins(kit):
    """Both input charges of every cell at the first and at the middle corner of its tables."""
    cfg=Conditions(kit.reference)
    plans,refs=[],[]
    for group in kit.reference.groups("cell"):
        cell=Cell(group,cfg,kit.headers[group.label],kit.include,kit.cells,kit.kelvin-273.15)
        places=[(cell.slew0,cell.load0)]
        if cell.lut:
            (slews,loads),_=cell.lut[0]
            places.append((slews[1][len(slews[1])//2],loads[1][len(loads[1])//2]))
        for pin in cell.inputs:
            for state,q in cell.all_states():
                for k,(slew,load) in enumerate(places):
                    ref=cell.transition(state,q,pin,next(iter(cell.outputs),None),slew,load)
                    refs.append((len(plans),pin,"fall" if state[pin] else "rise",k,ref))
        plans.append(cell)
    data=json.loads(_core.characterize_batch(json.dumps([p.bench for p in plans]),list(map(str,kit.osdi)),kit.threads))
    found=defaultdict(list)
    for i,pin,edge,k,ref in refs:
        values=plans[i].quantities(data[i],ref)
        for w,key in zip(WINDOWS,("settled_capacitance","capacitance")):
            found[w,plans[i].cell.label,pin,edge,k].append(values[key])
    mean={k:np.mean(v) for k,v in found.items()}
    direction=lambda cell,pin: kit.reference.group("cell",cell).group("pin",pin).attr("direction")
    names=[n for n in sorted({k[1:3] for k in mean}) if direction(*n)=="input"]
    for w in WINDOWS:
        value=lambda n,edge,k=0: mean[w,*n,edge,k]
        kit_value=lambda n: float(kit.reference.group("cell",n[0]).group("pin",n[1]).attr("capacitance"))
        middle=[n for n in names if (w,*n,"rise",1) in mean]
        print(f"  {w:8s} {len(names)} pins"
              f"\n    against the kit's value     {spread([(value(n,'rise')+value(n,'fall'))/2/kit_value(n)-1 for n in names])}"
              f"\n    rising against falling      {spread([value(n,'rise')/value(n,'fall')-1 for n in names])}"
              f"\n    middle against first corner {spread([value(n,e,1)/value(n,e)-1 for n in middle for e in ('rise','fall')])}",flush=True)


def stage(kit):
    """Delay, edge and supply energy of a driver with a cell as its load, and with either capacitance."""
    libraries=kit.libraries(RECEIVERS)
    jobs=[]
    for cell in RECEIVERS:
        inputs,outputs=kit.functions[cell]
        for pin in inputs:
            others=[p for p in inputs if p!=pin]
            for bits in product((0,1),repeat=len(others)):
                levels={p:("vdd" if b else "0") for p,b in zip(others,bits)}
                for driver,slew,load in product(("inv_1","inv_2","inv_4"),(20e-12,100e-12),(2e-15,20e-15)):
                    jobs.append((cell,pin,levels,list(outputs),driver,slew,load))

    def measure(driver,slew,end):
        t0,half,ramp=1e-10,1.5e-9,slew/.6
        body=(f"vdr drv 0 {VDD}\nvin in 0 pwl(0 0 {t0} 0 {t0+ramp} {VDD} {t0+half} {VDD} {t0+half+ramp} 0)\n"
              +kit.instance("d",driver,{"A":"in","Y":"n","VDD":"drv"})+f"\ncw n 0 1f\n{end}\n")
        r=kit.transient(body,t0+2*half,1e-12)
        t,v,i=(np.asarray(x) for x in (r.time,r["v(n)"],r["i(vdr)"]))
        out={}
        for edge,start in (("fall",t0),("rise",t0+half)):
            part=(t>=start-1e-12)&(t<start+half)
            at=lambda level: crossings(t[part],v[part],level*VDD,rising=edge=="rise")[-1]
            out[edge]=at(.5)-start-ramp/2,abs(at(.8)-at(.2))
        return out,-VDD*np.sum(np.diff(t)*(i[1:]+i[:-1])/2)

    def compare(job):
        cell,pin,levels,outputs,driver,slew,load=job
        real,energy=measure(driver,slew,kit.instance("r",cell,{pin:"n",**levels})+"".join(f"\ncl{o} r_{o} 0 {load}" for o in outputs))
        bare=measure(driver,slew,"")[1]
        result={}
        for w in WINDOWS:
            group=libraries[w].group("cell","sg13g2_"+cell).group("pin",pin)
            cap={e:float(group.attr(e+"_capacitance"))*1e-12 for e in ("rise","fall")}
            runs={e:measure(driver,slew,f"cr n 0 {cap[e]:.12g}") for e in cap}
            for e in cap:
                result.setdefault((w,"delay"),[]).append(runs[e][0][e][0]/real[e][0]-1)
                result.setdefault((w,"edge"),[]).append(runs[e][0][e][1]/real[e][1]-1)
            result[w,"energy"]=[(np.mean([r[1] for r in runs.values()])-bare)/(energy-bare)-1]
        return result

    with ThreadPoolExecutor(kit.threads) as pool:
        results=list(pool.map(compare,jobs))
    print(f"  {len(jobs)} loads of an inverter, a capacitor against the cell")
    for w in WINDOWS:
        for quantity,name in (("delay","driver's delay"),("edge","driver's edge"),("energy","energy the load takes")):
            print(f"    {w:8s} {name:22s} {spread([x for r in results for x in r[w,quantity]])}",flush=True)


class Tables:
    """Delay of a path from the tables of a library, with the input capacitances as its loads."""
    def __init__(self,library,names):
        cfg=Conditions(library)
        self.tables,self.load={},{}
        for name in names:
            for pin in library.group("cell","sg13g2_"+name).groups("pin"):
                if pin.attr("direction")=="input":
                    self.load[name,pin.label]={e:float(pin.attr(e+"_capacitance")) for e in ("rise","fall")}
                for arc in pin.groups("timing"):
                    if arc.attr("timing_type","combinational")=="combinational":
                        for q in ("cell_rise","cell_fall","rise_transition","fall_transition"):
                            for table in arc.groups(q):
                                self.tables.setdefault((name,arc.attr("related_pin"),q),(np.asarray(table.rows()),*(x[1] for x in cfg.axes(table))))

    def lookup(self,name,pin,quantity,slew,load):
        values,slews,loads=self.tables[name,pin,quantity]
        along=[np.interp(load,loads,row) for row in values]
        return np.interp(slew,slews,along)

    def path(self,stages,edges,slew,last):
        delay=0.
        for k,(cell,pin,_,wire,fanout) in enumerate(stages):
            edge=edges[k+1]
            load=wire+sum(self.load[c,p][edge] for c,p,_ in fanout)
            load+=self.load[stages[k+1][:2]][edge] if k+1<len(stages) else last
            delay+=self.lookup(cell,pin,"cell_"+edge,slew,load)
            slew=self.lookup(cell,pin,edge+"_transition",slew,load)
        return delay*1e-9


def random_path(rng,kind,functions):
    """Cells of a path: only small ones on 1 fF wires, no fanout, up to 2, or 1 to 4 further inputs on each net."""
    wires=((1.,1.),(.5,3.),(1.,10.),(5.,30.))[kind]
    stages=[]
    for _ in range(int(rng.integers(5,13))):
        cell,pin,side=ON_PATH[rng.integers(len(ON_PATH))] if kind else ON_PATH[(0,5,6)[rng.integers(3)]]
        fanout=[]
        for _ in range(int((0,0,rng.integers(0,3),rng.integers(1,5))[kind])):
            other=OFF_PATH[rng.integers(len(OFF_PATH))]
            inputs=functions[other][0]
            load="D" if other=="dfrbp_1" else inputs[rng.integers(len(inputs))]
            levels={p:int(rng.integers(2)) for p in inputs if p!=load}
            if other=="dfrbp_1":
                levels.update(CLK=0,RESET_B=1)
            fanout.append((other,load,levels))
        stages.append((cell,pin,side,1e-3*float(np.exp(rng.uniform(*np.log(wires)))),fanout))
    return stages


def paths(kit,count,seed):
    names=sorted({c for c,_,_ in ON_PATH}|set(OFF_PATH))
    tables={w:Tables(library,names) for w,library in kit.libraries(names).items()}
    rng=np.random.default_rng(seed)
    jobs=[]
    for i in range(count):
        stages=random_path(rng,i%4,kit.functions)
        jobs+=[(i%4,stages,(.05,.1,.03)[i%3],up) for up in (1,0)]
    last=5e-3                                       # pF on the output of the last cell

    def compare(job):
        kind,stages,slew,up=job
        level,edges=up,["rise" if up else "fall"]
        for cell,pin,side,_,_ in stages:
            level=int(logic(next(iter(kit.functions[cell][1].values())),{**side,pin:level}))
            edges.append("rise" if level else "fall")
        ideal={w:t.path(stages,edges,slew,last) for w,t in tables.items()}
        start,ramp=2e-10,slew/.6*1e-9
        body=[f"vin n0 0 pwl(0 {VDD*(1-up)} {start} {VDD*(1-up)} {start+ramp} {VDD*up})"]
        for k,(cell,pin,side,wire,fanout) in enumerate(stages):
            rails=lambda levels: {p:("vdd" if v else "0") for p,v in levels.items()}
            body.append(kit.instance(k,cell,{pin:f"n{k}",next(iter(kit.functions[cell][1])):f"n{k+1}",**rails(side)}))
            body.append(f"cw{k} n{k+1} 0 {wire+(last if k+1==len(stages) else 0)}p")
            for j,(other,load,levels) in enumerate(fanout):
                body.append(kit.instance(f"{k}f{j}",other,{load:f"n{k+1}",**rails(levels)}))
                body+=[f"c{k}f{j}{o} {k}f{j}_{o} 0 3f" for o in kit.functions[other][1]]
        r=kit.transient("\n".join(body)+"\n",start+ramp+2*max(ideal.values())+3e-10,1e-12)
        arrival=crossings(np.asarray(r.time),np.asarray(r[f"v(n{len(stages)})"]),VDD/2,rising=edges[-1]=="rise")[-1]
        measured=arrival-start-ramp/2
        return [kind,*(ideal[w]/measured-1 for w in WINDOWS)]

    with ThreadPoolExecutor(kit.threads) as pool:
        rows=np.array(list(pool.map(compare,jobs)))
    kinds=("inverters and NANDs, 1 fF","no fanout, 0.5 to 3 fF","fanout to 2, 1 to 10 fF","fanout 1 to 4, 5 to 30 fF","all paths")
    print(f"  {len(rows)} path edges, tables against transistors")
    for k,name in enumerate(kinds):
        part=rows if k==4 else rows[rows[:,0]==k]
        for j,w in enumerate(WINDOWS,1):
            print(f"    {name:26s} {w:8s} {spread(part[:,j])}, largest {100*max(part[:,j],key=abs):+.1f}%, beyond 10%: {np.mean(abs(part[:,j])>.1):4.0%}",flush=True)


def design(pdk,mapped,top,libraries,out,sta):
    from cryo_design_path import transient_path
    from cryo_design_timing import measure
    from cryo_liberty import library_name
    for k,path in enumerate(libraries):
        library=liberty.read(path)
        kelvin=round(float(library.attr("nom_temperature"))+273.15,6)
        model=next(m for m in ("card","psp") if library_name(m,"tt",kelvin)==library.label)
        _,_,include,osdi=next(corners(pdk,model,[kelvin],kelvin))
        work=out/str(k)
        work.mkdir(parents=True,exist_ok=True)
        for name in ("mapped.v","mapped.json"):
            shutil.copyfile(mapped/name,work/name)
        row=measure(sta,work,path.resolve(),top,"clk",.1)
        print(f"{path}: period {row['setup_period_ps']:.1f} ps, violations {row['violations']}",flush=True)
        for rank in range(len(json.loads((work/library.label/"path.json").read_text())["checks"])):
            p=transient_path(work,path,pdk,top,model=include,osdi=osdi,rank=rank,fanout_cells=True)
            print(f"  {p['endpoint']} {p['cells']} cells: OpenSTA {p['sta_ps']:.1f} ps, transistors {p['transistor_ps']:.1f} ps, "
                  f"{100*(p['sta_ps']/p['transistor_ps']-1):+.2f}%",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part",choices=("pins","stage","paths","design"))
    ap.add_argument("--pdk",required=True,type=Path)
    ap.add_argument("--model",choices=("card","psp"),default="card")
    ap.add_argument("--temperature",nargs="+",type=float,default=[300.,77.,4.2],help="kelvin")
    ap.add_argument("--threads",type=int,default=4,choices=range(1,33),metavar="N")
    ap.add_argument("--count",type=int,default=320,help="random paths, each with a rising and a falling input")
    ap.add_argument("--seed",type=int,default=1)
    ap.add_argument("--mapped",type=Path,help="output directory of cryo_design_timing.py")
    ap.add_argument("--top",default="picorv32")
    ap.add_argument("--library",nargs="+",type=Path,default=[],help="timing libraries of the mapped cells")
    ap.add_argument("--out",type=Path,default=Path("cryo-pin-charge"))
    ap.add_argument("--sta",default="sta")
    args=ap.parse_args()
    pdk=args.pdk.resolve()
    if not (pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice").is_file():
        print("Skipping the comparison. Supply the SG13G2 standard-cell kit.")
        return
    if args.model=="psp" and not (pdk/"libs.tech/ngspice/osdi/psp103.osdi").is_file():
        print("Skipping PSP. The kit has no compiled psp103.osdi.")
        return
    if args.part=="design":
        sta=shutil.which(args.sta)
        if not sta or not args.mapped or not args.library:
            ap.error("design needs OpenSTA, --mapped and --library")
        design(pdk,args.mapped.resolve(),args.top,args.library,args.out.resolve(),str(Path(sta).resolve()))
        return
    for kelvin in args.temperature:
        print(f"{args.model}, {kelvin:g} K",flush=True)
        kit=Kit(pdk,args.model,kelvin,args.threads)
        if args.part=="paths":
            paths(kit,args.count,args.seed)
        else:
            dict(pins=pins,stage=stage)[args.part](kit)


if __name__=="__main__":
    main()
