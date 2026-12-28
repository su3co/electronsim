"""Measure reference Liberty tables using the transistor-level circuit engine."""
import ast
import copy
import itertools
import json
import math
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import _core, liberty, sequential_power


@lru_cache(maxsize=512)
def _expression(text):
    # Liberty uses prefix ! or postfix ' for complement, and either
    # arithmetic or logic operators for AND and OR. Never execute input.
    text = re.sub(r"(\w+)'", r"~\1", text).replace("!", "~").replace("*", "&").replace("+", "|")
    return ast.parse(text.strip(), mode="eval").body


def logic(text, state):
    def visit(node):
        if isinstance(node, ast.Name):
            return bool(state[node.id])
        if isinstance(node, ast.Constant) and node.value in (0, 1):
            return bool(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            return not visit(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.BitAnd):
                return a and b
            if isinstance(node.op, ast.BitOr):
                return a or b
            if isinstance(node.op, ast.BitXor):
                return a != b
        raise ValueError(f"unsupported Liberty function {text!r}")
    return visit(_expression(text))


def _unit(text, dimension):
    match = re.fullmatch(r"\s*([\d.eE+-]+)\s*([fpnumk]?)([sfvw])\s*", text.lower())
    if not match or match[3] != dimension:
        raise ValueError(f"invalid {dimension} unit {text!r}")
    return float(match[1])*{"":1, "f":1e-15, "p":1e-12, "n":1e-9, "u":1e-6, "m":1e-3, "k":1e3}[match[2]]


class Conditions:
    def __init__(self, lib):
        self.time = _unit(lib.attr("time_unit"), "s")
        self.cap = _unit("".join(map(liberty.unquote, lib.call("capacitive_load_unit").args)), "f")
        self.leak = _unit(lib.attr("leakage_power_unit"), "w")
        self.vunit = _unit(lib.attr("voltage_unit"), "v")
        self.vdd = float(lib.attr("nom_voltage"))*self.vunit
        self.energy = self.cap*self.vunit**2
        self.derate = float(lib.attr("slew_derate_from_library", "1"))
        self.levels = {}
        for edge in ("rise", "fall"):
            self.levels[edge] = [float(lib.attr(f"{s}_pct_{edge}"))*.01*self.vdd for s in
                                 ("input_threshold", "output_threshold", "slew_lower_threshold", "slew_upper_threshold")]
        self.templates = {g.label:g for name in ("lu_table_template","power_lut_template") for g in lib.groups(name)}

    def ramp(self, slew, edge):
        _, _, low, high = self.levels[edge]
        return slew*self.time*self.derate*self.vdd/(high-low)

    def axes(self, table):
        if table.label == "scalar":
            return []
        template = self.templates[table.label]
        axes = []
        for j in (1, 2):
            kind = template.attr(f"variable_{j}")
            if kind:
                name = f"index_{j}"
                owner = table if any(v.name==name for v in table.items) else template
                axes.append((kind, owner.rows(name)[0]))
        return axes


def _headers(path):
    text = re.sub(r"\n\s*\+\s*", " ", Path(path).read_text())
    return {name.lower():pins.split() for name,pins in re.findall(r"^\s*\.subckt\s+(\S+)\s+([^\n]+)", text, re.I|re.M)}


def _measure(signal, kind, start=0., level=None):
    return dict(signal=signal, kind=kind, **{"from":start}, level=level)


class Stimulus:
    def __init__(self, state, cond):
        self.initial = dict(state)
        self.state = dict(state)
        self.events = {}
        self.cond = cond

    def edge(self, pin, bit, center, ramp, move=0., fraction=.5):
        if bit == self.state[pin]:
            return
        waves = self.events.setdefault("v_"+pin, [[0., self.state[pin]*self.cond.vdd, 0.]])
        start = center-ramp*(fraction if bit else 1.-fraction)
        waves.extend([[start, self.state[pin]*self.cond.vdd, move], [start+ramp, bit*self.cond.vdd, move]])
        self.state[pin] = bit


@dataclass
class Record:
    cell: str
    pin: str
    arc: str
    when: str
    quantity: str
    row: int
    column: int
    reference: float
    value: float
    timing_type: str = ""


def clock_gate_latch(cell, pins):
    """Decode a level-sensitive clock gate with one stored enable bit."""
    table = cell.groups("statetable")[0]
    names = liberty.unquote(table.args[0]).split()
    stored = liberty.unquote(table.args[1]).split()
    clocks = [p.label for p in pins if p.attr("clock_gate_clock_pin")=="true"]
    if len(stored)!=1 or len(clocks)!=1 or clocks[0] not in names:
        raise ValueError("unsupported clock-gate state table")
    clk = clocks[0]
    data = [pin for pin in names if pin!=clk]
    rows = []
    for row in table.attr("table").replace(chr(92), "").split(","):
        inputs, previous, following = (field.strip() for field in row.split(":"))
        pattern = inputs.split()
        if len(pattern)!=len(names) or previous!="-" or following not in ("L","H","N") or not set(pattern)<=set("HL-"):
            raise ValueError("unsupported clock-gate state transition")
        rows.append((pattern, following))
    truth = {}
    for bits in itertools.product((0,1), repeat=len(names)):
        matches = {result for pattern,result in rows
                   if all(v=="-" or (v=="H")==b for v,b in zip(pattern,bits))}
        if len(matches)!=1:
            raise ValueError("incomplete or ambiguous clock-gate state table")
        truth[bits] = matches.pop()
    held = [level for level in (0,1) if all(result=="N" for bits,result in truth.items()
                                             if bits[names.index(clk)]==level)]
    if len(held)!=1:
        raise ValueError("clock gate needs one opaque phase")
    terms = []
    for bits,result in truth.items():
        if bits[names.index(clk)]==held[0]:
            continue
        if result=="N":
            raise ValueError("clock gate needs one transparent phase")
        if result=="H":
            terms.append("("+"*".join(("" if bits[names.index(pin)] else "!")+pin for pin in data)+")")
    latch = liberty.Group("latch", stored)
    latch.set_attr("enable", ("!" if held[0] else "")+clk)
    latch.set_attr("data_in", "+".join(terms) or "0")
    return latch


class Cell:
    def __init__(self, cell, cfg, ports, include, cell_file, celsius):
        self.cell, self.c = cell, cfg
        pins = cell.groups("pin")
        self.inputs = [p.label for p in pins if p.attr("direction") in ("input","inout")]
        self.outputs = {p.label:p.attr("function", p.attr("state_function")) for p in pins if p.attr("direction") == "output"}
        self.three_state = {p.label:p.attr("three_state") for p in pins if p.attr("three_state")}
        self.states = list(dict(zip(self.inputs,bits)) for bits in itertools.product((0,1), repeat=len(self.inputs)))
        self.seq = next(iter(cell.groups("ff") + cell.groups("latch")), None)
        self.clock_gate = bool(cell.groups("statetable") and cell.attr("clock_gating_integrated_cell"))
        if self.clock_gate:
            self.seq = clock_gate_latch(cell, pins)
        self.latch = self.seq is not None and self.seq.name == "latch"
        if self.seq:
            trigger = self.seq.attr("enable" if self.latch else "clocked_on")
            self.clock = trigger.strip("!'")
            self.active = int(trigger == self.clock)
            self.data_expr = self.seq.attr("data_in" if self.latch else "next_state")
            self.data_pins = [p for p in self.inputs if p in re.findall(r"\w+", self.data_expr)]
            if not self.data_pins:
                raise ValueError("unknown next-state inputs")
            self.data = self.data_pins[0]
            clear = self.seq.attr("clear", "")
            self.reset = clear.strip("!'")
            self.reset_active = int(clear == self.reset)
            preset = self.seq.attr("preset", "")
            self.preset = preset.strip("!'")
            self.preset_active = int(preset == self.preset)
            if self.reset and self.preset:
                simultaneous = (self.seq.attr("clear_preset_var1"), self.seq.attr("clear_preset_var2"))
                if simultaneous not in (("H","L"), ("L","H")):
                    raise ValueError("dual asynchronous controls need complementary simultaneous outputs")
                self.both_active = int(simultaneous[0]=="H")
        if not self.clock_gate and any(p.attr("direction")=="internal" for p in pins):
            raise ValueError("internal clock-gating state table requires a clock-gate fixture")
        wires = {p:p for p in [*self.inputs,*self.outputs]}
        wires.update(VSS="0", VDD="supply")
        # (a table value is the difference of two crossings on steps that follow the charges: at the default
        # tolerance of a transient it is good to several percent; a tolerance in the model include has the last word)
        body = ["Liberty measurement of "+cell.label, ".options reltol=1e-5", include, f'.include "{cell_file}"', f".temp {celsius:.12g}", f"V_supply supply 0 {cfg.vdd:.16g}",
                "Xcell "+" ".join(wires[p] for p in ports)+" "+cell.label]
        body += [f"V_{p} {p} 0 0" for p in self.inputs]
        body += [f"C_{p} {p} 0 1e-18" for p in self.outputs]
        # The fixture is open for ordinary data and leakage measurements.
        for pin in self.three_state:
            body += [f"V_pull_{pin} pull_{pin} 0 0", f"R_pull_{pin} pull_{pin} {pin} 1e30"]
        self.bench = {"netlist":"\n".join(body)+"\n", "states":[]}
        self.by_state = {}
        self.experiments = {}
        self.static_points = {}
        self.windows = {}
        self.condition_loaded_output = self.clock_gate
        self.dest = []
        self.errors = []
        self.records = []
        self.runs = 0
        self.lut = []
        for pin in pins:
            for arc in pin.groups("timing"):
                for tab in arc.items:
                    if isinstance(tab,liberty.Group) and tab.name in ("cell_rise","cell_fall","rise_transition","fall_transition"):
                        ax = self.c.axes(tab)
                        if len(ax)==2:
                            self.lut.append((ax,tab.rows()))
        # Use the cell's fast, lightly loaded table corner for conditioning.
        # Reference delays set observation windows only.
        tmpl = next((g for g in cfg.templates.values() if g.attr("variable_1")=="input_net_transition"),None)
        if not tmpl:
            raise ValueError("missing input-transition template")
        self.slew0 = tmpl.rows("index_1")[0][0]
        self.load0 = tmpl.rows("index_2")[0][0]
        self.fast = cfg.ramp(self.slew0,"rise")
        self.settle = max([3*self.fast]+[abs(v[0][0])*cfg.time*3 for _,v in self.lut])

    def report(self, pin, arc, message):
        self.errors.append(f"{pin}/{arc}: {message}")

    def full(self, state, q=None):
        full = dict(state)
        if self.seq:
            full.update(zip(self.seq.args, (bool(q),not q)))
        for pin, function in self.outputs.items():
            full[pin] = None if pin in self.three_state and logic(self.three_state[pin],state) else logic(function,full)
        return full

    def forced_state(self, state):
        clear = self.reset and state[self.reset]==self.reset_active
        preset = self.preset and state[self.preset]==self.preset_active
        if clear and preset:
            return self.both_active
        if clear or preset:
            return int(bool(preset))
        return None

    def valid(self,s,q):
        if not self.seq:
            return True
        forced = self.forced_state(s)
        if forced is not None:
            return q==forced
        return not (self.latch and s[self.clock]==self.active and q!=logic(self.data_expr,s))

    def successor(self,s,q,after):
        if not self.seq:
            return None
        forced = self.forced_state(after)
        if forced is not None:
            return forced
        if after[self.clock]==self.active and (self.latch or s[self.clock]!=self.active):
            return int(logic(self.data_expr,after))
        return q

    def data_vector(self,state,q):
        if len(self.data_pins)==1:
            return {self.data:int(logic(self.data_expr,{self.data:1})==bool(q))}
        candidates=(dict(zip(self.data_pins,bits)) for bits in itertools.product((0,1),repeat=len(self.data_pins)))
        return min((v for v in candidates if logic(self.data_expr,state|v)==q),
                   key=lambda v:sum(v[k]!=state[k] for k in v))

    def prepare(self, state, q, settle=0.):
        if not self.seq:
            return Stimulus(state,self.c),0.
        clk, d, a, t = self.clock,self.data,self.active,max(self.settle,settle)
        initial = dict(state)
        # Choose a data vector that captures q on the conditioning clock,
        # changing as few data and scan inputs as possible.
        initial.update(self.data_vector(state,q))
        initial[clk]=1-a
        if self.reset:
            initial[self.reset] = self.reset_active
        if self.preset:
            initial[self.preset] = 1-self.preset_active
        w = Stimulus(initial,self.c)
        if self.reset:
            w.edge(self.reset,1-self.reset_active,t,self.fast)
        w.edge(clk,a,2*t,self.fast)
        if state[clk]!=a:
            w.edge(clk,1-a,3*t,self.fast)
        for pin in self.data_pins:
            w.edge(pin,state[pin],4*t,self.fast)
        if self.reset:
            w.edge(self.reset,state[self.reset],5*t,self.fast)
        if self.preset:
            w.edge(self.preset,state[self.preset],5*t,self.fast)
        return w,6*t

    def add(self, wave, point, fixture=None):
        key = tuple(sorted(wave.initial.items())), fixture
        if key not in self.by_state:
            self.by_state[key] = len(self.bench["states"])
            initial = {"v_"+p:b*self.c.vdd for p,b in key[0]}
            resistors = {}
            if fixture:
                pin,voltage,resistance = fixture
                initial["v_pull_"+pin] = voltage
                resistors["r_pull_"+pin] = resistance
            self.bench["states"].append(dict(initial=initial,resistors=resistors,points=[]))
        i = self.by_state[key]
        pts = self.bench["states"][i]["points"]
        point["waves"] = wave.events
        pts.append(point)
        return i,len(pts)-1

    def window(self, slew, load):
        if (slew,load) in self.windows:
            return self.windows[slew,load]
        t = self.c.time
        estimates = [self.fast, slew*t]
        for (sx,cx),v in self.lut:
            # Input capacitance and internal-power fixtures can use a load
            # outside a particular output's axes.
            i = min(len(sx[1])-1, np.searchsorted(sx[1],slew))
            j = min(len(cx[1])-1, np.searchsorted(cx[1],load))
            estimates.append(abs(v[i][j])*t)
        self.windows[slew,load]=max(estimates)
        return self.windows[slew,load]

    def transition(self,s,q,src,out,slew,load):
        key = tuple(s.items()),q,src,out,slew,load
        if key in self.experiments:
            return self.experiments[key]
        after=dict(s)
        after[src]=1-s[src]
        direction = "rise" if after[src] else "fall"
        v0=self.full(s,q)
        v1=self.full(after,self.successor(s,q,after))
        enable = out in self.three_state and v0[out] is None and v1[out] is not None
        disable = out in self.three_state and v1[out] is None and v0[out] is not None
        rising = out and (not v0[out] if disable else v1[out])
        edge="rise" if rising else "fall"
        fixture = None
        if enable or disable:
            # The table axes include the three-state driver's own output
            # capacitance. Its devices already supply this charge.
            cap = self.cell.group("pin",out).attr(edge+"_capacitance","0")
            external_load=max(0., load-float(cap))
            # Precharge Z to the opposite rail for enable. For turn-off,
            # clamp at mid-supply and sense the disappearance of drive current.
            fixture=(out,(.5 if disable else int(not rising))*self.c.vdd, 1e-3 if disable else 1e6)
        else:
            external_load=load
        scale=self.window(slew,load)
        wave,start=self.prepare(s,q,3*scale if self.condition_loaded_output else 0.)
        ramp=self.c.ramp(slew,direction)
        center=start+ramp
        wave.edge(src,after[src],center,ramp,fraction=self.c.levels[direction][0]/self.c.vdd)
        stop=start+2*ramp+8*scale
        measures=[_measure("v("+src+")",direction,start,self.c.levels[direction][0])]
        dst="v("+out+")" if out else "v("+src+")"
        _,mid,low,high=self.c.levels[edge]
        if disable:
            measures += [dict(_measure("i(v_pull_"+out+")",edge,start),fraction=x/self.c.vdd)
                         for x in (mid,low,high)]
        else:
            measures += [_measure(dst,edge,start,x) for x in (mid,low,high)]
        for n in ("i(v_supply)","i(v_"+src+")"):
            measures += [_measure(n,k,start) for k in ("integral","first","last")]
        # Only charge delivered during the input ramp defines the pin cap.
        ramp_start,ramp_end = wave.events["v_"+src][-2:]
        measures.append(dict(_measure("i(v_"+src+")","integral",ramp_start[0]),to=ramp_end[0]))
        job=self.add(wave,dict(loads={"c_"+out:external_load*self.c.cap} if out else {},
                               stop=stop,step=max(self.fast,scale)/18.,measures=measures),fixture)
        result=(job,start,stop,after[src],bool(out and v1[out] and not v0[out]),external_load,ramp_start[0],ramp_end[0])
        self.experiments[key]=result
        return result

    def static(self,s,q):
        key=tuple(s[p] for p in self.inputs),q
        if key in self.static_points:
            return self.static_points[key]
        wave,time0=self.prepare(s,q)
        signals = ["i(v_supply)"]+["i(v_"+pin+")" for pin,b in s.items() if b]
        if self.seq:
            p=dict(stop=time0+self.settle,step=self.settle/10,measures=[_measure(n,"final_dc") for n in signals])
        else:
            p=dict(measures=[_measure(n,"dc") for n in signals])
        self.static_points[key]=self.add(wave,p)
        return self.static_points[key]

    def all_states(self):
        for s in self.states:
            for q in ((0,1) if self.seq else (None,)):
                if self.valid(s,q):
                    yield s,q

    def matching(self, src, out, direction, when, kind):
        for s,q in self.all_states():
            a=dict(s); a[src]=1-s[src]
            before=self.full(s,q)
            if when and not logic(when,before):
                continue
            after=self.full(a,self.successor(s,q,a))
            if kind in ("rising_edge","falling_edge") and bool(a[src])!=(kind=="rising_edge"):
                continue
            if out:
                if before[out] is None or after[out] is None:
                    if before[out] is after[out]:
                        continue
                    enable = before[out] is None
                    if kind.startswith("three_state_enable" if enable else "three_state_disable") or kind=="power":
                        rising = bool(after[out]) if enable else not before[out]
                        if rising==(direction=="rise"):
                            yield s,q
                    continue
                if kind.startswith("three_state"):
                    continue
                if before[out]==after[out] or bool(after[out])!=(direction=="rise"):
                    continue
            elif bool(a[src])!=(direction=="rise"):
                continue
            yield s,q

    def plan(self):
        self.power_events=None
        if self.seq and any(p.groups("internal_power") for p in self.cell.groups("pin")):
            self.power_events=sequential_power.plan(self)
        for pin in self.cell.groups("pin"):
            name=pin.label
            for arc in pin.groups("timing")+(pin.groups("internal_power") if self.power_events is None else []):
                src=arc.attr("related_pin",name)
                kind=arc.attr("timing_type","combinational")
                when=arc.attr("when","")
                for tab in [x for x in arc.items if isinstance(x,liberty.Group)]:
                    try:
                        self.table(pin,arc,tab,src,kind,when)
                    except (ValueError,IndexError,KeyError) as e:
                        self.dest.append((pin,arc,tab,str(e),None))
            if name in self.inputs:
                for direction in ("rise","fall"):
                    refs=[]
                    for s,q in self.all_states():
                        if bool(s[name])==(direction=="fall"):
                            # Measure input charge at the first slew/load corner.
                            out=next(iter(self.outputs),None)
                            refs.append(self.transition(s,q,name,out,self.slew0,self.load0))
                    self.dest.append((pin,None,direction+"_capacitance",refs,None))
        # Some tie and physical cells only have a scalar leakage attribute.
        # Characterize all reachable states even when the reference omits them.
        leakage = self.cell.groups("leakage_power")
        for state,q in self.all_states():
            full = self.full(state,q)
            if any(not a.attr("when") or logic(a.attr("when"),full) for a in leakage):
                continue
            g = liberty.Group("leakage_power",[])
            if state:
                condition = "&".join(("" if bit else "!")+pin for pin,bit in state.items())
                if self.seq:
                    out=next(iter(self.outputs))
                    condition += "&"+("" if full[out] else "!")+out
                g.set_attr("when",'"'+condition+'"')
            self.cell.items.append(g)
            leakage.append(g)
        for leak in leakage:
            when=leak.attr("when")
            jobs=[self.static(s,q) for s,q in self.all_states() if not when or logic(when,self.full(s,q))]
            self.dest.append((self.cell,leak,"value",jobs,None))

    def table(self,pin,arc,tab,src,kind,when):
        axes=self.c.axes(tab)
        rows=tab.rows()
        if len(axes)==1 and len(rows)==1 and len(rows[0])>1:
            shape=(1,len(axes[0][1]))
        else:
            shape=tuple(len(a[1]) for a in axes)+(1,)*(2-len(axes))
        if len(rows)!=shape[0] or any(len(r)!=shape[1] for r in rows):
            raise ValueError("table dimension differs from template")
        direction="rise" if "rise" in tab.name else "fall"
        out=pin.label if pin.label in self.outputs else None
        refs=[]
        for i,j in itertools.product(range(shape[0]),range(shape[1])):
            coords=(j if shape[0]==1 and len(axes)==1 else i,j)
            point={a[0]:a[1][k] for a,k in zip(axes,coords)}
            jobs=self.table_point(pin,arc,tab,src,kind,when,direction,out,point)
            if not jobs and tab.label=="scalar" and out and arc.name=="internal_power" and tab.rows()==[[0.]]:
                # A scalar zero can mark an unreachable event, e.g. reset raising Q.
                self.dest.append((pin,arc,tab,"unreachable",shape))
                return
            refs.append(jobs)
        self.dest.append((pin,arc,tab,refs,shape))

    def table_point(self,pin,arc,tab,src,kind,when,direction,out,point):
        if tab.name.endswith("_constraint"):
            return self.constraint(pin.label,src,kind,direction,point,when)
        slew=point.get("input_net_transition",point.get("input_transition_time",self.slew0))
        load=point.get("total_output_net_capacitance",self.load0)
        states=self.matching(src,out,direction,when,"power" if arc.name=="internal_power" else kind)
        return [self.transition(s,q,src,out,slew,load) for s,q in states]

    def constraint(self,pin,src,kind,direction,point,when):
        if not self.seq:
            raise ValueError(f"unsupported constraint {kind}")
        if pin in self.data_pins and kind.startswith(("setup","hold")):
            refs=[]
            for bits in itertools.product((0,1),repeat=len(self.data_pins)):
                data=dict(zip(self.data_pins,bits))
                if data[pin] == (direction=="rise"):
                    continue
                before=logic(self.data_expr,data)
                after=logic(self.data_expr,data|{pin:1-data[pin]})
                if before!=after:
                    refs.append(self.constraint_point(pin,src,kind,direction,point,when,data,int(after if kind.startswith("setup") else before)))
            return refs
        return [self.constraint_point(pin,src,kind,direction,point,when,{},None)]

    def constraint_point(self,pin,src,kind,direction,point,when,data,capture):
        c=self.c
        rising=direction=="rise"
        cslew=point["constrained_pin_transition"]
        clock_edge="rise" if kind.endswith("_rising") or kind=="min_pulse_width" else "fall"
        rd=c.ramp(cslew,direction)
        rc=c.ramp(point.get("related_pin_transition",cslew),clock_edge)
        opposite = "fall" if rising else "rise"
        return_ramp = c.ramp(cslew, opposite)
        bound=3*max(rd,rc,self.settle,return_ramp if kind=="min_pulse_width" else 0.)
        # Use the noninverting output to observe the stored bit. Initialize it
        # opposite to the bit to be captured so a missing clock cannot pass.
        out=(next(iter(self.outputs)) if self.clock_gate else
             next(name for name,expr in self.outputs.items() if expr==self.seq.args[0]))
        sense="v("+out+")"
        s={p:0 for p in self.inputs}
        if self.reset: s[self.reset]=1-self.reset_active
        if self.preset: s[self.preset]=1-self.preset_active
        a=self.active
        clk=self.clock
        s[clk]=1-a
        setup=kind.startswith("setup")
        hold=kind.startswith("hold")
        recovery=kind.startswith("recovery")
        removal=kind.startswith("removal")
        width=kind=="min_pulse_width"
        dual=kind.startswith("non_seq_") and {src,pin}=={self.preset,self.reset}
        if not (setup or hold or recovery or removal or width or dual):
            raise ValueError(f"unsupported constraint {kind}")
        target=capture if capture is not None else int(rising) if setup else int(not rising)
        forced=int(pin==self.preset)
        asserted=self.preset_active if forced else self.reset_active
        if dual:
            # Both controls are asserted. The one released last sets the
            # retained bit. Sweep releases with the clock held inactive.
            s[self.reset]=self.reset_active
            s[self.preset]=self.preset_active
            q=self.both_active
            target=int(src==self.preset) if "setup" in kind else forced
        elif recovery or removal:
            s[pin]=asserted
            s.update(self.data_vector(s,1-forced))
            if self.latch: s[clk]=a
            target=1-forced if recovery else forced
            q=forced
        elif width and self.clock_gate:
            # A clock pulse must propagate when enabled. In the transparent
            # phase a pulse must also admit a new enable value to the latch.
            s[clk]=int(not rising)
            q=int(s[clk]==a)
            target=1
            s.update(self.data_vector(s,q))
        elif width:
            target=int(pin==clk or pin==self.preset)
            q=1-target
            if pin==clk:
                s[clk]=int(not rising)
                s.update(self.data_vector(s,q if self.latch and s[clk]==a else target))
            elif pin in (self.reset,self.preset) and rising==bool(asserted):
                s.update(self.data_vector(s,1-forced))
            else:
                raise ValueError("unsupported pulse direction")
        else:
            q=1-target
            s.update(data)
            if self.latch:
                s[clk]=a
                q=int(logic(self.data_expr,s))
        if when and not logic(when,self.full(s,q)):
            raise ValueError("constraint preparation does not satisfy its condition")
        w,start=self.prepare(s,q)
        center=start+2*bound
        kw={}
        quiet=None
        at=center-max(rd,rc)
        if width:
            if pin==clk and self.latch and s[clk]==a and not self.clock_gate:
                # A closing pulse must store a bit despite a change to D
                # while the latch is opaque. Observe before it reopens.
                raise ValueError("minimum opaque latch pulse requires a retention fixture")
            if pin==clk and (s[clk]==a or self.clock_gate):
                for dp,bit in self.data_vector(s,target).items():
                    w.edge(dp,bit,start+self.settle,self.fast)
            first = c.levels[direction][0]/c.vdd
            last = c.levels[opposite][0]/c.vdd
            kw["pulse"]=dict(source="v_"+pin,center=center,ramp=rd,return_ramp=return_ramp,
                             leading_fraction=first if rising else 1.-first,
                             trailing_fraction=1.-last if rising else last,voltage=c.vdd,high=rising)
        elif dual:
            other_asserted=self.preset_active if src==self.preset else self.reset_active
            w.edge(src,1-other_asserted,center,rc,fraction=c.levels[clock_edge][0]/c.vdd)
            w.edge(pin,int(rising),center,rd,-1. if "setup" in kind else 1.,
                   fraction=c.levels[direction][0]/c.vdd)
        else:
            w.edge(clk,1-a if self.latch else a,center,rc,
                   fraction=c.levels[clock_edge][0]/c.vdd)
            w.edge(pin,int(rising),center,rd,-1. if setup or recovery else 1.,
                   fraction=c.levels[direction][0]/c.vdd)
        stop=center+2*bound+self.settle
        if self.clock_gate and width and s[clk]==a:
            # Gated output must reach the active clock rail during the short
            # opaque pulse, before it returns to its idle level.
            high=bool(1-a)
            quiet=[1. if high else -1., c.vdd*(.9 if high else .1)]
            measures=[_measure(sense,"max" if high else "min",at)]
        elif self.latch or removal or width or dual:
            # A transparent latch can change before its closing edge. Verify
            # the stored bit after the data is challenged in its opaque phase.
            if self.latch and setup:
                w.edge(pin,1-target,center+1.5*bound,self.fast)
            if self.clock_gate:
                # The external clock, at its opaque level here, exposes the
                # stored enable through the Liberty state_function.
                final = dict(s)
                final[clk]=1-a
                target=self.full(final,target)[out]
            sign=1. if target else -1.
            quiet=[sign,c.vdd*(.9 if target else .1)]
            measures=[_measure(sense,"min" if target else "max",stop-self.settle/2)]
        else:
            edge="rise" if target else "fall"
            measures=[_measure("v("+clk+")",clock_edge,at,c.levels[clock_edge][0]),
                      _measure(sense,edge,at,c.levels[edge][1])]
        p=dict(stop=stop,step=max(self.fast,rd,rc,self.settle)/18,measures=measures,
               loads={"c_"+out:self.load0*c.cap},
               search=dict(low=0. if width else -bound,high=bound,resolution=self.fast*.005,quiet=quiet),**kw)
        return self.add(w,p)

    def quantities(self,data,ref,supply_dc=None):
        job,start,stop,up,rise,load,ramp_start,ramp_end=ref
        v=self.values(data,job)
        t,mid,lo,hi,es,ps0,ps1,eg,pg0,pg1,pin_charge=v
        # Replace quiescent leakage by a step between the two endpoint values.
        if t is None:
            raise ValueError("input threshold was not crossed")
        def charge(integral,first,last):
            return -(integral-(t-start)*first-(stop-t)*last)
        if supply_dc is not None:
            ps0,ps1=supply_dc
        supply=charge(es,ps0,ps1)*self.c.vdd
        return dict(delay=None if mid is None else (mid-t)/self.c.time,
                    slew=None if hi is None or lo is None else abs(hi-lo)/self.c.time/self.c.derate,
                    power=(supply-(load*self.c.cap*self.c.vdd**2 if rise else 0.))/self.c.energy,
                    settled_capacitance=charge(eg,pg0,pg1)*(1 if up else -1)/self.c.vdd/self.c.cap,
                    capacitance=-(pin_charge-(t-ramp_start)*pg0-(ramp_end-t)*pg1)*(1 if up else -1)/self.c.vdd/self.c.cap)

    @staticmethod
    def values(data,job):
        item=data[job[0]][job[1]]
        if "error" in item:
            raise ValueError(item["error"])
        return item["values"]

    def measured_table(self, data, tab, refs, shape):
        constraint = tab.name.endswith("_constraint")
        if tab.name.startswith("cell_"):
            key = "delay"
        elif tab.name.endswith("_transition"):
            key = "slew"
        else:
            key = "power"
        values, failures = [], {}
        for k, experiments in enumerate(refs):
            coord = divmod(k, shape[1])
            try:
                if not experiments:
                    raise ValueError("no sensitising state")
                if constraint:
                    measured = [self.values(data,j)[0]/self.c.time for j in experiments]
                else:
                    measured = [self.quantities(data,j)[key] for j in experiments]
                if any(x is None or not math.isfinite(x) for x in measured):
                    raise ValueError("missing output crossing")
                values.append(float(np.mean(measured)) if key == "power" and not constraint else max(measured))
            except (ValueError, KeyError) as e:
                failures.setdefault(str(e), []).append(coord)
        if failures:
            reasons = []
            for why, points in failures.items():
                where = f"all {len(refs)} points" if len(points) == len(refs) else "points " + ", ".join(map(str, points))
                reasons.append(f"{where}: {why}")
            raise ValueError("; ".join(reasons))
        return np.reshape(values, shape).tolist()

    def finish(self,data,pin_charge_window="settled"):
        if self.power_events is not None:
            self.event_report=sequential_power.finish(self,data,self.power_events)
            # The reference groups have different event ownership. Preserve
            # generated coordinates for comparisons between model libraries.
            for (owner,src,when),group in self.power_events[0].items():
                for tab in group.groups("rise_power")+group.groups("fall_power"):
                    for i,row in enumerate(tab.rows()):
                        for j,value in enumerate(row):
                            self.records.append(Record(self.cell.label,owner,src,when,tab.name,i,j,math.nan,value))
        self.runs=sum(r.get("runs",0) for st in data for r in st) + len(data)
        remove=set()
        for pin,arc,tab,refs,shape in self.dest:
            name=pin.label
            try:
                if isinstance(tab,str):
                    if tab=="value":
                        values=[-sum(self.values(data,j))*self.c.vdd/self.c.leak for j in refs]
                        owner=arc
                    else:
                        key="settled_capacitance" if pin_charge_window=="settled" else "capacitance"
                        values=[self.quantities(data,j)[key] for j in refs]
                        owner=pin
                    if not values: raise ValueError("no reachable state")
                    avg=sum(values)/len(values)
                    old=float(owner.attr(tab,"nan"))
                    owner.set_attr(tab,format(avg,".12g"))
                    self.records.append(Record(self.cell.label,name,"",arc.attr("when","") if arc else "",tab,0,0,old,avg))
                    if tab.endswith("capacitance"):
                        for item in pin.items:
                            if item.name==tab+"_range":
                                item.args=[format(min(values),".12g"),format(max(values),".12g")]
                    continue
                if not shape:
                    raise ValueError(refs)
                if refs=="unreachable":
                    tab.set_rows([[0.]])
                    continue
                reference=tab.rows()
                new=self.measured_table(data,tab,refs,shape)
                for i,row in enumerate(new):
                    for j,x in enumerate(row):
                        self.records.append(Record(self.cell.label,name,arc.attr("related_pin",pin.label),arc.attr("when",""),
                                                   tab.name,i,j,reference[i][j],x,arc.attr("timing_type","")))
                tab.set_rows(new)
            except (ValueError,KeyError) as e:
                kind = arc.attr("timing_type", arc.name) if arc else "pin"
                when = arc.attr("when") if arc else None
                condition = f" when {when}" if when else ""
                self.report(name,arc.attr("related_pin",name) if arc else name,
                            f"{kind}{condition} {getattr(tab,'name',tab)}: {e}")
                if isinstance(tab,liberty.Group) and arc.name=="internal_power":
                    arc.items=[v for v in arc.items if v is not tab]
                    if not any(isinstance(v,liberty.Group) for v in arc.items):
                        remove.add(id(arc))
                elif arc is not None:
                    remove.add(id(arc))
                else:
                    pin.items=[x for x in pin.items if x.name not in (tab,tab+"_range","capacitance")]
        for p in [self.cell]+self.cell.groups("pin"):
            p.items=[v for v in p.items if id(v) not in remove]
            if p.attr("rise_capacitance") and p.attr("fall_capacitance"):
                cap=(float(p.attr("rise_capacitance"))+float(p.attr("fall_capacitance")))/2
                p.set_attr("capacitance",format(cap,".12g"))
        leaks=[float(a.attr("value")) for a in self.cell.groups("leakage_power")]
        if leaks:
            self.cell.set_attr("cell_leakage_power",format(sum(leaks)/len(leaks),".12g"))
        else:
            self.cell.items=[v for v in self.cell.items if v.name!="cell_leakage_power"]


def _timing_tables(lib):
    for cell in lib.groups("cell"):
        for pin in cell.groups("pin"):
            for arc in pin.groups("timing"):
                for tab in arc.items:
                    if isinstance(tab,liberty.Group) and tab.label!="scalar":
                        yield cell,pin,arc,tab


def extend_timing_axes(measured, cell_file, model_include, *, osdi=(), threads=1):
    """Measure missing fast-slew and light-load rows on an already characterised library."""
    if not 1<=threads<=32:
        raise ValueError("one to 32 threads required")
    lib=copy.deepcopy(measured)
    cfg=Conditions(lib)
    cell_file=Path(cell_file).resolve()
    ports=_headers(cell_file)
    celsius=float(lib.attr("nom_temperature"))
    # The lightest receiver and the fastest driver, measured at this corner,
    # determine the new coordinates in this library's own units.
    receivers=[float(pin.attr(key)) for cell in lib.groups("cell") for pin in cell.groups("pin")
               if pin.attr("direction")=="input" for key in ("capacitance","rise_capacitance","fall_capacitance")
               if pin.attr(key) and float(pin.attr(key))>0]
    load=min(receivers,default=math.inf)
    runs=0
    for attempt in range(4):
        fastest=min((row[0] for _,_,_,t in _timing_tables(lib) if t.name in ("rise_transition","fall_transition")
                     and len(cfg.axes(t))==2 and cfg.axes(t)[1][0]=="total_output_net_capacitance"
                     for row in t.rows() if row[0]>0),default=math.inf)
        if not math.isfinite(fastest):
            raise ValueError("no measured output transition at minimum load")
        plans={}
        changes=[]
        for cell,pin,arc,tab in _timing_tables(lib):
            axes=cfg.axes(tab)
            old=[a for _,a in axes]
            new=[]
            for var,axis in axes:
                if var=="total_output_net_capacitance":
                    floor=load
                elif var in ("input_net_transition","related_pin_transition","constrained_pin_transition"):
                    # Headroom for the change of output slew when driven at the new fast coordinate.
                    floor=fastest/2 if fastest<axis[0] else axis[0]
                else:
                    floor=axis[0]
                new.append([floor,*axis] if floor<axis[0]*(1-1e-10) else axis)
            if new==old:
                continue
            if cell.label not in plans:
                plans[cell.label]=Cell(cell,cfg,ports[cell.label.lower()],model_include,cell_file,celsius)
            plan=plans[cell.label]
            # A heavily loaded latch must reach its rail before a fast input
            # edge or its first output threshold may already be behind it.
            plan.condition_loaded_output = bool(plan.seq)
            src=arc.attr("related_pin",pin.label)
            kind=arc.attr("timing_type","combinational")
            edge="rise" if "rise" in tab.name else "fall"
            out=pin.label if pin.label in plan.outputs else None
            added=[]
            original=tab.rows()
            for coords in itertools.product(*new):
                if all(x in axis for x,axis in zip(coords,old)):
                    continue
                point={a[0]:x for a,x in zip(axes,coords)}
                refs=plan.table_point(pin,arc,tab,src,kind,arc.attr("when",""),edge,out,point)
                added.append((coords,refs))
            changes.append((cell.label,tab,old,new,original,added))
        if not changes:
            return lib,dict(runs=runs,fastest_output_slew=fastest,minimum_receiver_load=load if receivers else None,passes=attempt)
        raw=_core.characterize_batch(json.dumps([p.bench for p in plans.values()],allow_nan=False),list(map(str,osdi)),threads)
        results=dict(zip(plans,json.loads(raw),strict=True))
        runs+=sum(len(cell)+sum(job.get("runs",0) for state in cell for job in state) for cell in results.values())
        for label,tab,old,new,original,added in changes:
            plan=plans[label]
            try:
                extra=plan.measured_table(results[label],tab,[refs for _,refs in added],(1,len(added)))[0]
            except ValueError as e:
                raise ValueError(f"{label} {tab.name} extended timing table: {e}") from e
            values=dict(zip(itertools.product(*old),np.asarray(original).flat,strict=True))
            values.update((coords,v) for (coords,_),v in zip(added,extra))
            for j,axis in enumerate(new,1):
                key=f"index_{j}"
                if not any(i.name==key for i in tab.items):
                    tab.items.insert(j-1,liberty.Call(key,[]))
                tab.set_rows([axis],key)
            shape=tuple(map(len,new))
            if len(shape)==1:
                shape=(1,shape[0]) if len(original)==1 else (shape[0],1)
            tab.set_rows(np.asarray([values[c] for c in itertools.product(*new)]).reshape(shape))
    raise ValueError("fastest measured transition still lies below the extended timing axis")


def characterize(reference, cell_file, model_include, temperature, *, osdi=(), cells=None, threads=1, name=None, pin_charge_window="settled", extend_slews=False):
    """Return a Liberty group and measurement report. Temperature is in K.

    An input capacitance is the charge that enters the pin until the output
    has settled, over the voltage swing. pin_charge_window="ramp" stops at the
    end of the input ramp and leaves out most of the output's feedback charge.
    """
    if not (1 <= threads <= 32 and math.isfinite(temperature) and temperature>0):
        raise ValueError("positive temperature and 1 to 32 threads required")
    if pin_charge_window not in ("ramp","settled"):
        raise ValueError("pin_charge_window must be ramp or settled")
    start=time.perf_counter()
    lib=copy.deepcopy(reference)
    cfg=Conditions(lib)
    cell_file=Path(cell_file).resolve()
    ports=_headers(cell_file)
    celsius=temperature-273.15
    old=lib.label
    lib.args=[name or f"{old}_{temperature:g}K".replace(".","p")]
    lib.set_attr("nom_temperature",format(celsius,".12g"))
    op=lib.group("operating_conditions",lib.attr("default_operating_conditions"))
    op.args=lib.args.copy()
    op.set_attr("temperature",format(celsius,".12g"))
    lib.set_attr("default_operating_conditions",lib.label)
    chosen=set(cells) if cells is not None else None
    if chosen is not None and (unknown:=chosen-{c.label for c in lib.groups("cell")}):
        raise ValueError(f"unknown reference cells {sorted(unknown)}")
    active=[]; errors={}; keep=set()
    for cell in lib.groups("cell"):
        if chosen is not None and cell.label not in chosen:
            continue
        try:
            plan=Cell(cell,cfg,ports[cell.label.lower()],model_include,cell_file,celsius)
            plan.plan()
            active.append(plan); keep.add(cell.label)
        except (ValueError,KeyError,IndexError) as e:
            errors[cell.label]=[str(e)]
    lib.items=[g for g in lib.items if g.name!="cell" or g.label in keep]
    req=json.dumps([p.bench for p in active],allow_nan=False)
    prepared = time.perf_counter()
    raw = _core.characterize_batch(req,list(map(str,osdi)),threads)
    solved = time.perf_counter()
    result = json.loads(raw)
    records=[]; runs=0
    for plan,data in zip(active,result):
        plan.finish(data,pin_charge_window); records+=plan.records; runs+=plan.runs
        if plan.errors:
            errors[plan.cell.label]=plan.errors
            if not plan.records:
                lib.items=[v for v in lib.items if v is not plan.cell]
    extension={}
    if extend_slews:
        lib,info=extend_timing_axes(lib,cell_file,model_include,osdi=osdi,threads=threads)
        extension["timing_extension"]=info
        runs+=info["runs"]
    elapsed=time.perf_counter()-start
    return lib,dict(**extension,runs=runs,seconds=elapsed,planning_seconds=prepared-start,
                    native_seconds=solved-prepared,reduction_seconds=elapsed-(solved-start),
                    records=records,errors=errors,
                    pin_charge_window=pin_charge_window,sequential_events={p.cell.label:p.event_report for p in active if p.power_events is not None})
