"""Map one Verilog design to the common SG13G2 cells and time the same netlist at each corner.

    python examples/cryo_design_timing.py --pdk DIR --design FILE.v --top NAME --libraries DIR

Without --libraries, generate the typical PSP and card libraries in the output directory.
The clock port defaults to clk. Power uses 0.10 transitions per cycle on non-clock inputs.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from electronsim import liberty
from electronsim.characterize import Conditions
from cryo_liberty import REFERENCE, library_name
from cryo_design_path import path_edges


def library_paths(pdk, folder, generate, threads):
    kit=pdk/"libs.ref/sg13g2_stdcell/lib"/f"sg13g2_stdcell_{REFERENCE['tt']}.lib"
    psp_temperature=float(liberty.read(kit).attr("nom_temperature"))+273.15
    paths=[kit]
    for model,temperatures in (("psp",[psp_temperature]),("card",[300.,77.,4.2])):
        selected=[folder/(library_name(model,"tt",t)+".lib") for t in temperatures]
        missing=[t for t,path in zip(temperatures,selected) if not path.is_file()]
        if generate and missing:
            subprocess.run([sys.executable,str(Path(__file__).with_name("cryo_liberty.py")),
                            "--pdk",str(pdk),"--out",str(folder),"--model",model,
                            "--threads",str(threads),"--temperature",*map(str,missing)],check=True)
        for path in selected:
            if not path.is_file():
                raise FileNotFoundError(f"Missing generated timing library: {path}")
        paths.extend(selected)
    for process in ("ss","ff","sf","fs"):
        if process in ("ss","ff"):
            kit_corner=kit.with_name(f"sg13g2_stdcell_{REFERENCE[process]}.lib")
            if kit_corner.is_file():
                paths.append(kit_corner)
        paths.extend(sorted(folder.glob(f"sg13g2_stdcell_*_{process}_*K.lib")))
    return paths


def timing_tables(cell):
    # An arc may survive with just one measured transition. Such a cell would
    # create an optimistic path if synthesis used it for the missing edge.
    tables=Counter()
    quantities={"cell_rise","cell_fall","rise_transition","fall_transition","rise_constraint","fall_constraint"}
    for pin in cell.groups("pin"):
        for arc in pin.groups("timing"):
            context=tuple("".join(arc.attr(k,"").split()) for k in ("related_pin","timing_type","timing_sense","when"))
            for g in arc.items:
                if g.name in quantities:
                    tables[(pin.label,*context,g.name)]+=1
    return tables


def synthesis(out, yosys, design, top, paths):
    reference=liberty.read(paths[0])
    from cryo_design_buffer import LoadLimits,repair
    limits=LoadLimits()
    limits.include(reference)
    expected={c.label:timing_tables(c) for c in reference.groups("cell")}
    common={c.label for c in reference.groups("cell") if c.attr("dont_use","false").lower()!="true"}
    for path in paths[1:]:
        lib=liberty.read(path)
        limits.include(lib)
        common.intersection_update(c.label for c in lib.groups("cell") if c.label in expected and
                                   c.attr("dont_use","false").lower()!="true" and expected[c.label]<=timing_tables(c))
    reference.items=[g for g in reference.items if g.name!="cell" or g.label in common]
    liberty.write(reference,out/"common.lib")
    area={g.label:float(g.attr("area")) for g in reference.groups("cell")}
    # Tcl variables keep filenames and module names separate from Yosys commands.
    script=out/"synth.tcl"
    script.write_text("""yosys read_verilog -sv $::env(ES_RTL)
yosys hierarchy -check -top $::env(ES_TOP)
yosys synth -flatten -top $::env(ES_TOP) -noabc
yosys dfflibmap -liberty common.lib
yosys abc -liberty common.lib
yosys clean
yosys rename -enumerate
yosys write_verilog -noattr -noexpr mapped.v
yosys write_json mapped.json
""")
    env=dict(os.environ, ES_RTL=str(design.resolve()),ES_TOP=top)
    with (out/"synthesis.log").open("w") as log:
        proc=subprocess.run([yosys,"-c","synth.tcl"],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Yosys failed. See {out/'synthesis.log'}")
    netlist=json.loads((out/"mapped.json").read_text())
    module=netlist["modules"][top]
    if repair(module,limits,area):
        (out/"mapped.json").write_text(json.dumps(netlist))
        with (out/"synthesis.log").open("a") as log:
            subprocess.run([yosys,"-p","read_json mapped.json; write_verilog -noattr -noexpr mapped.v"],
                           cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True)
    cells=Counter(c["type"] for c in module["cells"].values())
    missing=cells.keys()-common
    if missing:
        raise ValueError(f"Mapped cells absent from timing libraries: {sorted(missing)}")
    return sum(cells.values()),sum(area[name]*n for name,n in cells.items()),dict(cells)


def path_excursions(lib, cfg, path, clock_slew, edges):
    """Check propagation and capture axes on the path that sets the period."""
    points=path["source_path"]
    excursions=[]
    def check(src,dst,tables,values,types=None):
        ranges=set()
        pin=lib.group("cell",dst["cell"]).group("pin",dst["pin"].split("/")[-1])
        for arc in pin.groups("timing"):
            if arc.attr("related_pin")!=src["pin"].split("/")[-1]:
                continue
            if types and arc.attr("timing_type","combinational") not in types:
                continue
            for name in tables:
                for tab in arc.groups(name):
                    for var,axis in cfg.axes(tab):
                        ranges.add((var,axis[0],axis[-1]))
        for var,lo,hi in sorted(ranges):
            x=values[var]
            if x<lo or x>hi:
                excursions.append(dict(pin=dst["pin"],axis=var,value=x,lower=lo,upper=hi))
    clk=path["source_clock_path"][-1]
    for i,dst in enumerate(points[::2]):
        src=points[2*i-1] if i else clk
        slew=src["slew"]/cfg.time if i else float(clock_slew[path["source_clock_edge"]])
        edge="rise" if edges[dst["pin"]] else "fall"
        check(src,dst,("cell_"+edge,edge+"_transition"),
              dict(input_net_transition=slew,total_output_net_capacitance=dst["capacitance"]/cfg.cap))
    edge="rise" if edges[points[-1]["pin"]] else "fall"
    setup="setup_"+("rising" if path["target_clock_edge"]=="rise" else "falling")
    check(path["target_clock_path"][-1],points[-1],(edge+"_constraint",),
          dict(constrained_pin_transition=points[-1]["slew"]/cfg.time,
               related_pin_transition=float(clock_slew[path["target_clock_edge"]])),(setup,))
    return excursions


def measure(sta, out, path, top, clk, activity):
    lib=liberty.read(path)
    cfg=Conditions(lib)
    work=out/lib.label
    work.mkdir(exist_ok=True)
    # Recreate the ideal clock at the setup limit, then check hold and power at that period.
    script=work/"time.tcl"
    script.write_text("""read_liberty $::env(ES_LIBRARY)
read_verilog $::env(ES_NETLIST)
link_design $::env(ES_TOP)
proc design_clock {period} {
  create_clock -name design_clock -period $period [get_ports $::env(ES_CLK)]
  set_clock_transition -rise $::env(ES_RISE) [get_clocks design_clock]
  set_clock_transition -fall $::env(ES_FALL) [get_clocks design_clock]
}
design_clock [expr {1e-8 / $::env(ES_TIME)}]
set regpath [list -from [all_registers -clock_pins] -to [all_registers -data_pins]]
set setup [lindex [find_timing_paths {*}$regpath -path_delay max] 0]
if {$setup eq ""} {error "No register-to-register setup path"}
set period [expr {1e-8 - [$setup slack]}]
delete_clock [get_clocks design_clock]
design_clock [expr {$period / $::env(ES_TIME)}]
set hold [lindex [find_timing_paths {*}$regpath -path_delay min] 0]
if {$hold eq ""} {error "No register-to-register hold path"}
puts "PERIOD_SECONDS $period"
puts "HOLD_SLACK_SECONDS [$hold slack]"
set ranks [list -group_path_count 5 -endpoint_path_count 1 -sort_by_slack]
report_checks {*}$regpath {*}$ranks -path_delay max -format json -fields {slew capacitance input_pin net} > path.json
report_checks {*}$regpath {*}$ranks -path_delay max -fields {input_pin} -digits 9 -no_line_splits > path.txt
foreach rule {max_capacitance max_slew} {
  report_check_types -$rule -violators -digits 9 -no_line_splits > ${rule}.txt
}
set_power_activity -input_ports [all_inputs -no_clocks] -activity $::env(ES_ACTIVITY) -duty 0.5 -clock design_clock
report_power -digits 9
""")
    slew={edge:str(50e-12/cfg.ramp(1.,edge)) for edge in ("rise","fall")}
    env=dict(os.environ,ES_LIBRARY=str(path),ES_NETLIST=str(out/"mapped.v"),ES_TOP=top,ES_CLK=clk,
             ES_TIME=str(cfg.time),ES_RISE=slew["rise"],ES_FALL=slew["fall"],ES_ACTIVITY=str(activity))
    proc=subprocess.run([sta,"-no_init","-no_splash","-exit","time.tcl"],cwd=work,env=env,
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=proc.stdout
    (work/"sta.log").write_text(log)
    if proc.returncode or re.search(r"^\s*(Error|Warning)\b",log,re.M|re.I):
        raise RuntimeError(f"OpenSTA reported a problem. See {work/'sta.log'}")
    powers=re.search(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",log,re.M)
    if not powers:
        raise ValueError(f"Missing power result in {work/'sta.log'}")
    def seconds(label):
        return float(re.search(rf"^{label} (\S+)",log,re.M)[1])
    violations={name:sum("(VIOLATED)" in line for line in (work/(name+".txt")).read_text().splitlines())
                for name in ("max_capacitance","max_slew")}
    path_info=json.loads((work/"path.json").read_text())["checks"][0]
    return dict(library=lib.label,voltage=cfg.vdd,temperature_k=float(lib.attr("nom_temperature"))+273.15,
                setup_period_ps=1e12*seconds("PERIOD_SECONDS"),hold_slack_ps=1e12*seconds("HOLD_SLACK_SECONDS"),
                power_w=dict(zip(("internal","switching","leakage","total"),map(float,powers.groups()))),
                violations=violations,table_excursions=path_excursions(lib,cfg,path_info,slew,path_edges((work/"path.txt").read_text())),
                startpoint=path_info["startpoint"],endpoint=path_info["endpoint"])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdk",required=True,type=Path)
    ap.add_argument("--design",required=True,type=Path)
    ap.add_argument("--top",required=True)
    ap.add_argument("--clock",default="clk")
    ap.add_argument("--out",type=Path,default=Path("cryo-design"))
    ap.add_argument("--card-root",type=Path,default=Path(__file__).resolve().parent/"data/sg13-cryo",
                    help="matching substitution directory, with per-process subdirectories")
    ap.add_argument("--libraries",type=Path,help="directory containing the generated timing libraries")
    ap.add_argument("--threads",type=int,choices=range(1,33),metavar="N",default=4)
    ap.add_argument("--yosys")
    ap.add_argument("--sta")
    ap.add_argument("--activity",type=float,default=.1,help="non-clock primary input transitions per cycle")
    args=ap.parse_args()
    pdk=args.pdk.resolve()
    yosys=shutil.which(args.yosys or "yosys")
    sta=shutil.which(args.sta or "sta")
    if not yosys or not sta:
        print("Skipping design timing. Both Yosys and OpenSTA are required.")
        return
    if not (pdk/"libs.ref/sg13g2_stdcell/lib"/f"sg13g2_stdcell_{REFERENCE['tt']}.lib").is_file():
        print("Skipping design timing. Supply the SG13G2 standard-cell kit.")
        return
    if not (pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice").is_file():
        print("Skipping design timing. Supply the SG13G2 transistor cell schematics.")
        return
    if not args.libraries and not (pdk/"libs.tech/ngspice/osdi/psp103.osdi").is_file():
        print("Skipping library generation. The SG13G2 PSP OSDI model is required.")
        return
    if not args.design.is_file():
        ap.error(f"Verilog source is missing: {args.design}")
    if not 0.<=args.activity<=2.:
        ap.error("activity must be between zero and two transitions per cycle")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    libs=args.libraries.resolve() if args.libraries else out/"libraries"
    paths=library_paths(pdk,libs,args.libraries is None,args.threads)
    count,area,cells=synthesis(out,str(Path(yosys).resolve()),args.design,args.top,paths)
    report=dict(top=args.top,cell_count=count,area_um2=area,cell_counts=cells,
                input_transitions_per_cycle=args.activity,clock_full_ramp_ps=50.,corners=[])
    print(f"{count} cells, {area:.2f} µm²",flush=True)
    for path in paths:
        row=measure(str(Path(sta).resolve()),out,path,args.top,args.clock,args.activity)
        report["corners"].append(row)
        print(f"{row['library']} period {row['setup_period_ps']:.2f} ps, hold {row['hold_slack_ps']:.2f} ps",flush=True)
        counts=row["violations"]
        print(f"  OpenSTA: {counts['max_capacitance']} max capacitance, {counts['max_slew']} max slew violations")
        print("  Period uses a lookup outside the tables" if row["table_excursions"] else "  Period lies inside the timing tables")
        process=next((c for c in REFERENCE if path.stem==library_name("card",c,4.2)),None)
        if process:
            from cryo_design_path import transient_path
            card_dir=args.card_root if process=="tt" else args.card_root/process
            card=card_dir.resolve()/"sg13_lv.spice"
            checks=json.loads((out/row["library"]/"path.json").read_text())["checks"]
            paths_checked=[]
            for rank,check in enumerate(checks):
                try:
                    delay=transient_path(out,path,pdk,args.top,model=f'.include "{card}"',rank=rank)
                    print(f"  {process.upper()} path {rank+1} to {delay['endpoint']}: STA {delay['sta_ps']:.2f} ps, "
                          f"transient {delay['transistor_ps']:.2f} ps",flush=True)
                except (ValueError,RuntimeError) as error:
                    delay=dict(startpoint=check["startpoint"],endpoint=check["endpoint"],error=str(error))
                    print(f"  {process.upper()} path {rank+1} to {delay['endpoint']}: {error}",flush=True)
                paths_checked.append(delay)
            row["critical_paths"]=paths_checked
            row["critical_path"]=paths_checked[0]
    (out/"design.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
