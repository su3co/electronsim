"""Compare a generated Liberty counter with its transistor-level implementation."""
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from electronsim import Circuit
from electronsim.characterize import Conditions

from ihp_counter import netlist, clock_to_output, PERIOD, VDD


COUNTER_CELLS = {"sg13g2_dfrbp_1","sg13g2_buf_1","sg13g2_and2_1","sg13g2_xor2_1"}
VERILOG = Path(__file__).resolve().parent/"data/sg13-cryo/counter4.v"
RAMP = 50e-12
LOAD = 2e-15


def run_sta(sta, out, lib, commands):
    script=out/(lib.label+".tcl")
    script.write_text("read_liberty $::env(ES_LIBRARY)\n"+commands)
    env=dict(os.environ, ES_LIBRARY=str(out/(lib.label+".lib")), ES_COUNTER=str(VERILOG))
    proc=subprocess.run([sta,"-no_init","-no_splash","-exit",str(script)],env=env,
                        text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (out/(lib.label+".sta.log")).write_text(proc.stdout)
    if proc.returncode or re.search(r"^\s*(Error|Warning)(?:\s|:)",proc.stdout,re.M|re.I):
        raise RuntimeError(f"OpenSTA reported a problem. See {lib.label}.sta.log")
    return proc.stdout


def transistor(pdk, models, osdi, kelvin, period):
    body,n=netlist(pdk,models=models,period=period,clock_ramp=RAMP,load=LOAD)
    circuit=Circuit(f".temp {kelvin-273.15:.12g}\n"+body,osdi=osdi)
    result=circuit.tran(min(period/100,5e-12),(n+1)*period)
    outputs=[result[f"v(q{k})"] for k in range(4)]
    # Sample just before the next rising clock ramp. All 18 increments,
    # including carry through bit 3 and wraparound, must be correct.
    samples=(np.arange(n)+1.49)*period
    counts=sum(2**k*(np.interp(samples,result.time,v)>VDD/2) for k,v in enumerate(outputs))
    passed=np.array_equal(counts,(np.arange(n)+1)%16)
    delay=None
    if period==PERIOD and passed:
        edges=clock_to_output(result.time,result["v(clk)"],outputs[-1])
        if len(edges)<2:
            raise ValueError("clock-to-Q3 measurement requires both transition directions")
        delay=float(max(edges))
    return passed,delay


def compare(pdk,out,lib,models,osdi,kelvin,sta):
    if not COUNTER_CELLS.issubset(c.label for c in lib.groups("cell")):
        run_sta(sta,out,lib,"")
        print("OpenSTA read the library. Counter cells are absent from this selection.")
        return
    cfg=Conditions(lib)
    period=PERIOD/cfg.time
    slew=lambda edge: RAMP*(cfg.levels[edge][3]-cfg.levels[edge][2])/cfg.vdd/cfg.derate/cfg.time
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
"""
    log=run_sta(sta,out,lib,commands)
    output,register=log.split("REGISTER_PERIOD")
    arrival=re.search(r"^\s*([-+.\d]+)\s+data arrival time",output,re.M)
    slack=re.search(r"^\s*([-+.\d]+)\s+slack",register,re.M)
    if not arrival or not slack:
        raise ValueError(f"missing counter timing path in {lib.label}.sta.log")
    sta_delay=float(arrival[1])*cfg.time
    sta_period=(period-float(slack[1]))*cfg.time
    ok,delay=transistor(pdk,models,osdi,kelvin,PERIOD)
    if not ok:
        raise ValueError("counter fails its 1 GHz reference count")
    low,high=2.01*RAMP,PERIOD
    if transistor(pdk,models,osdi,kelvin,low)[0]:
        raise ValueError("no failing lower period at this clock ramp")
    while high-low>1e-12:
        mid=(low+high)/2
        if transistor(pdk,models,osdi,kelvin,mid)[0]:
            high=mid
        else:
            low=mid
    row=dict(kelvin=kelvin,sta_delay_ps=sta_delay*1e12,spice_delay_ps=delay*1e12,
             sta_period_ps=sta_period*1e12,spice_fail_ps=low*1e12,spice_pass_ps=high*1e12)
    (out/(lib.label+".counter.json")).write_text(json.dumps(row,indent=2)+"\n")
    print(f"  counter clock-to-Q3 (STA / transient) {sta_delay*1e12:.2f} / {delay*1e12:.2f} ps, "
          f"minimum period {sta_period*1e12:.2f} / ({low*1e12:.2f}, {high*1e12:.2f}] ps",flush=True)
    return row
