"""State-resolved internal energy of sequential cells on the library's power axes."""
from collections import defaultdict
from . import liberty


def plan(cell):
    """Assign each single-input edge to its hidden or its switching-output groups."""
    templates={tuple(t.attr(f"variable_{i}") for i in (1,2)):t for t in cell.c.templates.values()
               if t.name=="power_lut_template"}
    if ("input_transition_time",None) not in templates or ("input_transition_time","total_output_net_capacitance") not in templates:
        return None
    hidden=templates["input_transition_time",None]
    visible=templates["input_transition_time","total_output_net_capacitance"]
    groups={}
    tables=defaultdict(dict)
    events=[]
    for p in cell.cell.groups("pin"):
        p.items=[a for a in p.items if a.name!="internal_power"]
    # One physical state pin suffices even when Q and Q_N both exist.
    # On an integrated clock gate the output exposes the stored enable in
    # the opaque phase. Its activity is available on a physical net.
    memory=next((p for p,f in cell.outputs.items() if f==cell.seq.args[0]),cell.seq.args[0])
    if cell.clock_gate:
        held=[(s,q) for s,q in cell.all_states() if s[cell.clock]!=cell.active]
        memory=next((p for p in cell.outputs if all(cell.full(s,q)[p]==bool(q) for s,q in held)),memory)
    legal=defaultdict(set)
    for state,q in cell.all_states():
        for src in cell.inputs:
            side=tuple((p,v) for p,v in state.items() if p!=src)
            legal[src,side,state[src]].add(q)
    for state,q in cell.all_states():
        before=cell.full(state,q)
        for src in cell.inputs:
            after=dict(state)
            after[src]=1-state[src]
            following=cell.successor(state,q,after)
            final=cell.full(after,following)
            dc=cell.static(state,q),cell.static(after,following)
            toggled=[p for p in cell.outputs if before[p]!=final[p]]
            side={p:bit for p,bit in state.items() if p!=src}
            event=dict(pin=src,rising=bool(after[src]),inputs=state.copy(),stored=int(q),outputs=toggled)
            base=cell.transition(state,q,src,None,cell.slew0,0.)
            events.append((event,base,dc))
            for owner in [src,*toggled]:
                is_input=owner==src
                condition=dict(side)
                bits=tuple(side.items())
                needs_state=any(len(legal[src,bits,b])>1 for b in (0,1))
                if is_input and needs_state:
                    condition[memory]=q
                if not is_input:
                    condition[owner]=int(before[owner])
                when=" & ".join(("" if v else "!")+p for p,v in condition.items())
                key=owner,src,when
                if key not in groups:
                    g=liberty.Group("internal_power",[])
                    if not is_input:
                        g.set_attr("related_pin",f'"{src}"')
                    if when:
                        g.set_attr("when",f'"{when}"')
                    cell.cell.group("pin",owner).items.append(g)
                    groups[key]=g
                edge="rise_power" if (after[src] if is_input else final[owner]) else "fall_power"
                if is_input and toggled:
                    # All visible outputs together carry this event.
                    tables[key,edge]={}
                    continue
                template=hidden if is_input else visible
                slews=template.rows("index_1")[0]
                loads=[0.] if is_input else template.rows("index_2")[0]
                refs=[]
                for slew in slews:
                    base=cell.transition(state,q,src,None,slew,0.)
                    row=[]
                    for load in loads:
                        measured=base if is_input or load==0. else cell.transition(state,q,src,owner,slew,load)
                        row.append((measured,base,len(toggled),dc))
                    refs.append(row)
                tables[key,edge].update(template=template.label,refs=refs)
    # If an asynchronous control or a transparent latch fixes the stored
    # bit on just one of the edges, that edge has the same energy for every
    # possible activity estimate of Q. Fill the unreachable branch with it.
    for (owner,src,when),group in groups.items():
        if owner!=src:
            # The previous output level permits just one edge. OpenSTA
            # averages both directional tables against the transition count.
            # Their conditional mean is the one measured energy in this state.
            key=(owner,src,when)
            measured=next(tables[key,edge] for edge in ("rise_power","fall_power") if (key,edge) in tables)
            for edge in ("rise_power","fall_power"):
                tables.setdefault((key,edge),measured)
            continue
        terms=when.split(" & ")
        if terms[-1].lstrip("!")!=memory:
            continue
        mirror=" & ".join([*terms[:-1],memory if terms[-1].startswith("!") else "!"+memory])
        for edge in ("rise_power","fall_power"):
            key=(owner,src,when),edge
            other=(owner,src,mirror),edge
            if key not in tables and other in tables:
                tables[key]=tables[other]
    return groups,tables,events


def finish(cell,data,planned):
    groups,tables,events=planned
    def energy(ref,dc):
        # A transient voltage-source current includes displacement current,
        # even at the last timestep. Use each conditioned state's DC solution.
        supply_dc=tuple(cell.values(data,job)[0] for job in dc)
        return cell.quantities(data,ref,supply_dc)["power"]
    for (owner,src,when),group in groups.items():
        for edge in ("rise_power","fall_power"):
            table=tables.get(((owner,src,when),edge),{})
            if "refs" not in table:
                tab=liberty.Group(edge,["scalar"],[liberty.Call("values",['"0"'])])
            else:
                rows=[]
                for row in table["refs"]:
                    values=[]
                    for loaded,base,count,dc in row:
                        value=energy(loaded,dc)
                        # Each output retains its incremental load-dependent
                        # energy. Share the unloaded event among switching pins.
                        if count>1:
                            value-=(1.-1./count)*energy(base,dc)
                        values.append(value)
                    rows.append(values)
                tab=liberty.Group(edge,[table["template"]],[liberty.Call("values",[])])
                # A one-dimensional Liberty table is a single row.
                tab.set_rows([[r[0] for r in rows]] if owner==src else rows)
            group.items.append(tab)
    for event,base,dc in events:
        event["unloaded_energy_fj"]=energy(base,dc)*cell.c.energy*1e15
    return [event for event,_,_ in events]
