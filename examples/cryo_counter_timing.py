"""Compare a generated Liberty counter with its transistor-level implementation."""
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from electronsim import Circuit
from electronsim.characterize import Conditions

from ihp_counter import netlist, clock_to_output, crossings, PERIOD, VDD
from cryo_recenter import supply_energy


COUNTER_CELLS = {"sg13g2_dfrbp_1","sg13g2_buf_1","sg13g2_and2_1","sg13g2_xor2_1"}
VERILOG = Path(__file__).resolve().parent/"data/sg13-cryo/counter4.v"
RAMP = 50e-12
LOAD = 2e-15


def run_sta(sta, out, lib, commands):
    script=out/(lib.label+".tcl")
    script.write_text("read_liberty $::env(ES_LIBRARY)\n"+commands)
    env=dict(os.environ, ES_LIBRARY=str(out/(lib.label+".lib")), ES_COUNTER=str(VERILOG),
             ES_ACTIVITY=str(out/(lib.label+".vcd")))
    proc=subprocess.run([sta,"-no_init","-no_splash","-exit",str(script)],env=env,
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/(lib.label+".sta.log")).write_text(proc.stdout)
    if proc.returncode or re.search(r"^\s*(Error|Warning)(?:\s|:)",proc.stdout,re.M|re.I):
        raise RuntimeError(f"OpenSTA reported a problem. See {lib.label}.sta.log")
    return proc.stdout


def activity_vcd(path, result, start, end, vdd):
    """Record all counter nets over one complete count, including glitches."""
    # OpenSTA annotates instance pins by hierarchy. Emit those pins as well
    # as the top ports, using the connections in the exact structural design.
    lines = ["$timescale 1fs $end", "$scope module counter4 $end"]
    ports = ["clk","reset_b","q0","q1","q2","q3"]
    signals = []
    def declare(pin,net):
        ident = f"n{len(signals)}"
        lines.append(f"$var wire 1 {ident} {pin} $end")
        signals.append((net,ident))
    for port in ports:
        declare(port,port)
    for instance,mapping in re.findall(r"^\s*sg13g2_\w+\s+(\w+)\s*\((.*)\);",VERILOG.read_text(),re.M):
        lines.append(f"$scope module {instance} $end")
        for pin,net in re.findall(r"\.(\w+)\((\w+)\)",mapping):
            declare(pin,net)
        lines.append("$upscope $end")
    events = []
    initial = []
    for name,ident in signals:
        signal = result["v("+("rb" if name=="reset_b" else name)+")"]
        bit = int(np.interp(start,result.time,signal)>=vdd/2)
        initial.append(f"{bit}{ident}")
        for t in crossings(result.time,signal,vdd/2):
            if start<t<=end:
                bit=1-bit
                events.append((round((t-start)*1e15),f"{bit}{ident}"))
    lines += ["$upscope $end", "$enddefinitions $end", "#0", "$dumpvars", *initial, "$end"]
    for t,value in sorted(events):
        lines.extend([f"#{t}",value])
    lines.append(f"#{round((end-start)*1e15)}")
    path.write_text("\n".join(lines)+"\n")


def transistor(pdk, models, osdi, kelvin, period, *, vdd=VDD, vcd=None):
    body,n=netlist(pdk,models=models,period=period,clock_ramp=RAMP,load=LOAD,vdd=vdd)
    # At a few kelvin the transistors switch so steeply that the operating
    # point can take more than the default 100 iterations.
    circuit=Circuit(f".temp {kelvin-273.15:.12g}\n.options itl1=1000\n"+body,osdi=osdi)
    result=circuit.tran(min(period/100,5e-12),(n+1)*period)
    outputs=[result[f"v(q{k})"] for k in range(4)]
    # Sample just before the next rising clock ramp. All 18 increments,
    # including carry through bit 3 and wraparound, must be correct.
    samples=(np.arange(n)+1.49)*period
    counts=sum(2**k*(np.interp(samples,result.time,v)>vdd/2) for k,v in enumerate(outputs))
    passed=np.array_equal(counts,(np.arange(n)+1)%16)
    delay=None
    if passed and (period==PERIOD or vcd is not None):
        edges=clock_to_output(result.time,result["v(clk)"],outputs[-1],vdd/2)
        if len(edges)<2:
            raise ValueError("clock-to-Q3 measurement requires both transition directions")
        delay=float(max(edges))
    energy=None
    if passed and vcd is not None:
        start,end=1.25*period,17.25*period
        activity_vcd(vcd,result,start,end,vdd)
        energy=supply_energy(result,start,end,16,vdd)
    return passed,delay,energy


def compare(pdk,out,lib,models,osdi,kelvin,sta):
    if not COUNTER_CELLS.issubset(c.label for c in lib.groups("cell")):
        run_sta(sta,out,lib,"")
        print("OpenSTA read the library. Counter cells are absent from this selection.")
        return
    cfg=Conditions(lib)
    slew=lambda edge: RAMP*(cfg.levels[edge][3]-cfg.levels[edge][2])/cfg.vdd/cfg.derate/cfg.time
    # Keep a complete, correct count for power even when a slow corner
    # cannot operate at the nominal 1 GHz comparison clock.
    clock_period=PERIOD
    for _ in range(6):
        ok,delay,energy=transistor(pdk,models,osdi,kelvin,clock_period,vdd=cfg.vdd,vcd=out/(lib.label+".vcd"))
        if ok:
            break
        clock_period*=2
    else:
        raise ValueError("counter failed every reference clock period")
    period=clock_period/cfg.time
    commands=f"""read_verilog $::env(ES_COUNTER)
link_design counter4
create_clock -name clk -period {period:.12g} [get_ports clk]
set_clock_transition -rise {slew('rise'):.12g} [get_clocks clk]
set_clock_transition -fall {slew('fall'):.12g} [get_clocks clk]
set_case_analysis 1 [get_ports reset_b]
set_load {LOAD/cfg.cap:.12g} [get_ports {{q0 q1 q2 q3}}]
set_output_delay -clock clk 0 [get_ports q3]
puts CLOCK_TO_Q3
report_checks -to [get_ports q3] -path_delay max -digits 8
puts REGISTER_PERIOD
report_checks -to [all_registers -data_pins] -path_delay max -digits 8
report_clock_min_period
unset_case_analysis [get_ports reset_b]
read_vcd -scope counter4 $::env(ES_ACTIVITY)
report_activity_annotation
report_power -digits 9
"""
    log=run_sta(sta,out,lib,commands)
    output,register=log.split("REGISTER_PERIOD")
    arrival=re.search(r"^\s*([-+.\d]+)\s+data arrival time",output,re.M)
    slack=re.search(r"^\s*([-+.\d]+)\s+slack",register,re.M)
    if not arrival or not slack:
        raise ValueError(f"missing counter timing path in {lib.label}.sta.log")
    sta_delay=float(arrival[1])*cfg.time
    sta_period=(period-float(slack[1]))*cfg.time
    total=re.search(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)",log,re.M)
    annotated=re.search(r"Annotated ([1-9]\d*) pin activities",log,re.I)
    if not total or not annotated or not re.search(r"^unannotated\s+0\b",log,re.M):
        raise ValueError(f"missing annotated power report in {lib.label}.sta.log")
    powers={k:float(v) for k,v in zip(("internal","switching","leakage","total"),total.groups())}
    low,high=2.01*RAMP,clock_period
    if transistor(pdk,models,osdi,kelvin,low,vdd=cfg.vdd)[0]:
        raise ValueError("no failing lower period at this clock ramp")
    while high-low>1e-12:
        mid=(low+high)/2
        if transistor(pdk,models,osdi,kelvin,mid,vdd=cfg.vdd)[0]:
            high=mid
        else:
            low=mid
    row=dict(kelvin=kelvin, reference_period_ps=clock_period*1e12, annotated_pins=int(annotated[1]), sta_power_w=powers,
             sta_energy_fj=powers["total"]*clock_period*1e15, spice_energy_fj=energy*1e15, sta_delay_ps=sta_delay*1e12,spice_delay_ps=delay*1e12,
             sta_period_ps=sta_period*1e12,spice_fail_ps=low*1e12,spice_pass_ps=high*1e12)
    (out/(lib.label+".counter.json")).write_text(json.dumps(row,indent=2)+"\n")
    print(f"  counter clock-to-Q3 (STA / transient) {sta_delay*1e12:.2f} / {delay*1e12:.2f} ps, "
          f"minimum period {sta_period*1e12:.2f} / ({low*1e12:.2f}, {high*1e12:.2f}] ps",flush=True)
    print(f"  supply energy per increment (STA / transient) {row['sta_energy_fj']:.2f} / {row['spice_energy_fj']:.2f} fJ",
          flush=True)
    return row
