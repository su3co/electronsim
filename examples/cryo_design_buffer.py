"""Repair overloaded SG13G2 cell outputs on the mapped Yosys module."""
from collections import defaultdict
import math

from electronsim.characterize import Conditions


class LoadLimits:
    def __init__(self):
        self.inputs={}
        self.outputs={}

    def include(self, library):
        """Bound sink charge and driver capability over every selected library."""
        cfg=Conditions(library)
        max_slew=float(library.attr("default_max_transition","inf"))
        # A legal branch must also be legal at its most restrictive receiver.
        max_slew=min([max_slew]+[float(p.attr("max_transition",max_slew))
                     for cell in library.groups("cell") for p in cell.groups("pin") if p.attr("direction")=="input"])
        for cell in library.groups("cell"):
            for p in cell.groups("pin"):
                key=cell.label,p.label
                if p.attr("direction")=="input":
                    cap=p.attr("capacitance",library.attr("default_input_pin_cap","0"))
                    worst=max(float(p.attr(k,cap)) for k in ("capacitance","rise_capacitance","fall_capacitance"))
                    for item in p.items:
                        if item.name in ("rise_capacitance_range","fall_capacitance_range"):
                            worst=max(worst,*map(float,item.args))
                    self.inputs[key]=max(self.inputs.get(key,0.),worst*cfg.cap)
                elif p.attr("direction")=="output":
                    limit=float(p.attr("max_capacitance",library.attr("default_max_capacitance","inf")))
                    slew=min(max_slew,float(p.attr("max_transition",max_slew)))
                    for arc in p.groups("timing"):
                        for tab in arc.groups("rise_transition")+arc.groups("fall_transition"):
                            axes=dict(cfg.axes(tab))
                            if "total_output_net_capacitance" not in axes:
                                continue
                            loads=axes["total_output_net_capacitance"]
                            limit=min(limit,loads[-1])
                            # Take the worst input slew at each tabulated load. Linear
                            # interpolation stays below the limit between two legal knots.
                            previous=0.
                            for load,column in zip(loads,zip(*tab.rows())):
                                if max(column)>slew:
                                    limit=min(limit,previous)
                                    break
                                previous=load
                    self.outputs[key]=min(self.outputs.get(key,math.inf),limit*cfg.cap)


def repair(module, limits, area):
    cells=module["cells"]
    sinks=defaultdict(list)
    drivers={}
    for inst,cell in cells.items():
        for pin,bits in cell["connections"].items():
            key=cell["type"],pin
            if key in limits.inputs:
                sinks[bits[0]].append((inst,pin))
            elif key in limits.outputs:
                drivers[bits[0]]=inst,pin

    next_bit=max(b for net in module["netnames"].values() for b in net["bits"] if isinstance(b,int))+1
    buffers=sorted((c for c in area if c.startswith("sg13g2_buf_")),key=area.get)
    changed=False
    # Upsizing also loads the preceding stage. Revisit its output on the next pass.
    while True:
        repeat=False
        for bit,(driver,pin) in list(drivers.items()):
            loads=sinks[bit]
            def charge(sink):
                inst,input_pin=sink
                return limits.inputs[cells[inst]["type"],input_pin]
            total=sum(map(charge,loads))
            cell=cells[driver]["type"]
            if total<=limits.outputs[cell,pin]:
                continue
            family=cell.rsplit("_",1)[0]
            larger=sorted((c for c in area if c.rsplit("_",1)[0]==family and area[c]>area[cell]),key=area.get)
            replacement=next((c for c in larger if total<=limits.outputs[c,pin]),None)
            if replacement:
                cells[driver]["type"]=replacement
            else:
                # Balanced by charge, in deterministic netlist order. Limit each
                # leaf's fanout to the kit's nominal eight for a short branch delay.
                if len(loads)<2 or not buffers:
                    raise ValueError(f"No legal drive for {driver}/{pin}")
                capacity=max(limits.outputs[c,"X"] for c in buffers)
                groups=[[] for _ in range(max(2,math.ceil(len(loads)/8),math.ceil(total/capacity)))]
                weights=[0.]*len(groups)
                for sink in sorted(loads,key=charge,reverse=True):
                    i=min(range(len(groups)),key=weights.__getitem__)
                    groups[i].append(sink)
                    weights[i]+=charge(sink)
                roots=[]
                for group,weight in zip(groups,weights):
                    if not group:
                        continue
                    buf=next((c for c in buffers if weight<=limits.outputs[c,"X"]),None)
                    if buf is None:
                        raise ValueError(f"No buffer drives {weight:g} F at {driver}/{pin}")
                    name=f"fanout_buf_{next_bit}"
                    while name in cells or name in module["netnames"] or name+"_out" in module["netnames"]:
                        name+="_"
                    cells[name]=dict(type=buf,hide_name=0,parameters={},attributes={},connections={"A":[bit],"X":[next_bit]})
                    module["netnames"][name+"_out"]=dict(hide_name=0,bits=[next_bit],attributes={})
                    for inst,input_pin in group:
                        cells[inst]["connections"][input_pin]=[next_bit]
                    sinks[next_bit]=group
                    drivers[next_bit]=name,"X"
                    roots.append((name,"A"))
                    next_bit+=1
                if sum(map(charge,roots))>=total:
                    raise ValueError(f"Buffering cannot reduce load at {driver}/{pin}")
                sinks[bit]=roots
            repeat=changed=True
        if not repeat:
            return changed
