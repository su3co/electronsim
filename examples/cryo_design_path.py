"""Rebuild an OpenSTA register path with the SG13G2 transistor cells and fanout loads."""
from collections import defaultdict
from itertools import product
import json
import random
import re

from electronsim import Circuit, liberty
from electronsim.characterize import Conditions, _headers, logic
from ihp_counter import crossings


def side_states(cell, pin, output, pin_rises, output_rises):
    """Static side-input combinations supporting both ends of this transition."""
    other=[p.label for p in cell.groups("pin") if p.attr("direction")=="input" and p.label!=pin]
    function=cell.group("pin",output).attr("function")
    for bits in product((0,1),repeat=len(other)):
        state=dict(zip(other,bits))
        before=logic(function,dict(state,**{pin:1-pin_rises}))
        after=logic(function,dict(state,**{pin:pin_rises}))
        if before!=after and after==output_rises:
            yield state


def compatible_states(options):
    """Choose static side inputs consistently for repeated nets along the path."""
    def choose(i,fixed):
        if i==len(options):
            return fixed
        for state in options[i]:
            if all(net not in fixed or fixed[net]==v for net,v in state.items()):
                result=choose(i+1,{**fixed,**state})
                if result is not None:
                    return result
        return None
    return choose(0,{"0":0,"1":1})


def path_edges(text,rank=0):
    # OpenSTA's JSON gives pin identity and SI timing. Its full text also
    # supplies the transition sense at each pin, essential for XOR paths.
    full=text.split("Startpoint:")[rank+1].split("data arrival time",1)[0]
    return {pin:int(edge=="^") for edge,pin in re.findall(r" ([\^v]) (\S+) \(",full)}


def quiet_inputs(cell, pin, rng):
    """Levels for the other inputs of a cell on a net: a clock low, set and reset off, the rest at random."""
    other=[p.label for p in cell.groups("pin") if p.attr("direction")=="input" and p.label!=pin]
    stored=cell.groups("ff")+cell.groups("latch")
    if not stored:
        return {p:rng.getrandbits(1) for p in other}
    for bits in product((0,1),repeat=len(other)):
        state=dict(zip(other,bits))
        if all(not logic(stored[0].attr(k,"0"),{pin:1,**state}) for k in ("clear","preset")):
            return state
    raise ValueError(f"No inactive asynchronous controls for {cell.label}")


def transient_path(out, libfile, pdk, top, *, model, osdi=(), rank=0, fanout_cells=False):
    """Clock-to-data delay of a reported path from its transistors.

    The other inputs on the path's nets are capacitors of the library's value,
    or with fanout_cells the cells themselves.
    """
    lib=liberty.read(libfile)
    cfg=Conditions(lib)
    work=out/lib.label
    check=json.loads((work/"path.json").read_text())["checks"][rank]
    points=check["source_path"]
    edges=path_edges((work/"path.txt").read_text(),rank)
    module=json.loads((out/"mapped.json").read_text())["modules"][top]
    cells=module["cells"]
    types={item.label:item for item in lib.groups("cell")}
    spice=pdk/"libs.ref/sg13g2_stdcell/spice/sg13g2_stdcell.spice"
    headers=_headers(spice)
    def terminal(point):
        return point["pin"].rsplit("/",1)[-1]
    def net(instance,pin):
        bits=cells[instance]["connections"][pin]
        if len(bits)!=1:
            raise ValueError(f"Expected scalar cell terminal {instance}/{pin}")
        return bits[0]
    physical_inputs=set()
    path_nets={}
    stages=[]
    for point in points[::2]:
        instance=point["instance"]
        bit=net(instance,terminal(point))
        path_nets[bit]=(f"n{len(path_nets)}",edges[point["pin"]])
    options=[]
    available={next(iter(path_nets))}
    for before,after in zip(points[1:-1:2],points[2::2]):
        instance=before["instance"]
        if after["instance"]!=instance:
            raise ValueError("OpenSTA path does not alternate cell inputs and outputs")
        a,b=terminal(before),terminal(after)
        cell=types[before["cell"]]
        possible=list(side_states(cell,a,b,edges[before["pin"]],edges[after["pin"]]))
        states=[]
        for state in possible:
            by_net={}
            live={}
            for pin,v in state.items():
                bit=net(instance,pin)
                if bit in available:
                    live[pin]=bit
                elif bit in path_nets or (bit in by_net and by_net[bit]!=v):
                    break
                else:
                    by_net[bit]=v
            else:
                # A reconvergent side net is free to switch. Require the
                # selected arc to propagate for every value it can take.
                bits=list(set(live.values()))
                for values in product((0,1),repeat=len(bits)):
                    assignment=dict(zip(bits,values))
                    if state|{p:assignment[n] for p,n in live.items()} not in possible:
                        break
                else:
                    if by_net not in states:
                        states.append(by_net)
        options.append(states)
        physical_inputs.update((instance,p.label) for p in cell.groups("pin")
                               if p.attr("direction")=="input" and net(instance,p.label) in available)
        available.add(net(instance,b))
        stages.append((instance,cell,a,b))
    fixed=compatible_states(options)
    if fixed is None:
        raise ValueError("The reported critical path has no consistent static side-input assignment")
    launch=points[0]
    ff_name=launch["instance"]
    ff_cell=types[launch["cell"]]
    ff=ff_cell.groups("ff")[0]
    clock=terminal(check["source_clock_path"][-1])
    data=ff.attr("next_state")
    if not re.fullmatch(r"\w+",data):
        raise ValueError(f"Unsupported launch information for {ff_cell.label}: {data}")
    q=terminal(launch)
    q_up=edges[launch["pin"]]
    q_for_one=logic(ff_cell.group("pin",q).attr("function"),dict(zip(map(liberty.unquote,ff.args),(1,0))))
    d_final=int(q_for_one==q_up)
    clk_up=edges[check["source_clock_path"][-1]["pin"]]
    diode=pdk/"libs.tech/ngspice/models/diodes.lib"
    temp=float(lib.attr("nom_temperature"))
    lines=[f".temp {temp:.12g}",model,f'.include "{spice}"',f"Vdd vdd 0 {cfg.vdd:g}"]
    if diode.is_file():
        lines.insert(2,f'.include "{diode}"')
    vdd=cfg.vdd
    def rail(bit):
        return "vdd" if bit else "0"
    def add_cell(index,cell,nodes):
        terminals=dict(nodes,VDD="vdd",VSS="0")
        for pin in cell.groups("pin"):
            if pin.attr("direction")=="output":
                terminals.setdefault(pin.label,f"unused{index}_{pin.label}")
        order=headers[cell.label.lower()]
        lines.append(" ".join([f"Xstage{index}",*(terminals[pin] for pin in order),cell.label]))
    # Capture the initial value well before launching the opposite value.
    # Long conditioning intervals avoid assuming a power-up state of the FF.
    ramp=50e-12
    window=max(2e-9,2*check["data_arrival_time"]+4*ramp)
    trigger=3*window
    def wave(name,initial,events):
        bit=initial
        pairs=[f"0 {bit*vdd:g}"]
        for center in events:
            pairs.extend((f"{center-ramp/2:.14g} {bit*vdd:g}", f"{center+ramp/2:.14g} {(1-bit)*vdd:g}"))
            bit=1-bit
        lines.append(f"V{name} {name} 0 PWL("+" ".join(pairs)+")")
    wave("clk",1-clk_up,[window,1.5*window,trigger])
    wave("data",1-d_final,[2*window])
    nodes={clock:"clk",data:"data",q:path_nets[net(ff_name,q)][0]}
    remaining=[p.label for p in ff_cell.groups("pin") if p.attr("direction")=="input" and p.label not in nodes]
    for bits in product((0,1),repeat=len(remaining)):
        state=dict(zip(remaining,bits))
        if all(not logic(ff.attr(k,"0"),state) for k in ("clear","preset")):
            nodes.update({pin:rail(v) for pin,v in state.items()})
            break
    else:
        raise ValueError(f"No inactive asynchronous controls for {ff_cell.label}")
    add_cell(0,ff_cell,nodes)
    for i,(instance,cell,a,b) in enumerate(stages,1):
        nodes={p:path_nets[net(instance,p)][0] for p in (a,b)}
        for pin in cell.groups("pin"):
            if pin.attr("direction")=="input" and pin.label!=a:
                bit=net(instance,pin.label)
                nodes[pin.label]=path_nets[bit][0] if bit in path_nets else rail(fixed[bit])
        add_cell(i,cell,nodes)
    # The explicitly simulated next input already supplies its own charge.
    # Remaining fanout pins, including the capture register's D, load the net.
    loads=defaultdict(list)
    rng=random.Random(1)
    for inst,device in cells.items():
        for pin,bits in device["connections"].items():
            if len(bits)!=1 or bits[0] not in path_nets or (inst,pin) in physical_inputs:
                continue
            group=types[device["type"]].group("pin",pin)
            if group.attr("direction")!="input":
                continue
            node,up=path_nets[bits[0]]
            if fanout_cells:
                name=f"fanout{sum(map(len,loads.values()))}"
                cell=types[device["type"]]
                add_cell(name,cell,{pin:node,**{p:rail(v) for p,v in quiet_inputs(cell,pin,rng).items()}})
                lines.extend(f"C{name}{p.label} unused{name}_{p.label} 0 5f" for p in cell.groups("pin") if p.attr("direction")=="output")
                loads[node].append((inst+"/"+pin,0.))
                continue
            edge="rise" if up else "fall"
            cap=float(group.attr(edge+"_capacitance",group.attr("capacitance","0")))*cfg.cap
            loads[node].append((inst+"/"+pin,cap))
    for node,sinks in loads.items():
        total=sum(cap for _,cap in sinks)
        if total:
            lines.append(f"Cload{node} {node} 0 {total:.12g}")
    deck="\n".join(lines)+"\n"
    deck_file=work/("critical-path.spice" if rank==0 else f"critical-path-{rank+1}.spice")
    deck_file.write_text(deck)
    try:
        result=Circuit(deck,osdi=osdi).tran(4e-12,trigger+window,tmax=4e-12)
    except RuntimeError as error:
        if "operating point did not converge" not in str(error):
            raise
        # A long CMOS chain can fail the initial simultaneous DC solve.
        # Power up together before either conditioning clock edge.
        deck=deck.replace(f"Vdd vdd 0 {vdd:g}",f"Vdd vdd 0 PWL(0 0 300p {vdd:g})")
        deck=re.sub(r"(V(?:data|clk) .*?PWL\()0 (\S+)",r"\g<1>0 0 300p \2",deck)
        deck_file.write_text(deck)
        result=Circuit(deck,osdi=osdi).tran(4e-12,trigger+window,tmax=4e-12)
    last=points[-1]
    node,up=path_nets[net(last["instance"],terminal(last))]
    def transition(signal,edge,level,start):
        times=crossings(result.time,result[f"v({signal})"],level,rising=bool(edge))
        times=times[times>=start]
        if len(times)!=1:
            raise ValueError(f"Expected one launched transition on {signal}, found {len(times)}")
        return times[0]
    t0=transition("clk",clk_up,cfg.levels["rise" if clk_up else "fall"][0],trigger-ramp)
    arrival=transition(node,up,cfg.levels["rise" if up else "fall"][1],t0)
    measured=(arrival-t0)*1e12
    sta=check["data_arrival_time"]*1e12
    return dict(startpoint=check["startpoint"],endpoint=check["endpoint"],sta_ps=sta,transistor_ps=measured,error_pct=100*(measured/sta-1),cells=len(stages)+1,
                side_net_values={str(k):v for k,v in fixed.items()},fanout_loads_f=dict(loads))
