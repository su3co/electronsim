"""Extract SG13G2 130 nm channel and oxide-trap spectra from a calibrated section."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from electronsim import Circuit, device

K=1.380649e-23
Q=1.602176634e-19
GATES=np.array([.4,.6,.8,1.,1.2])
DRAINS=np.array([0.,.05,.6,1.2])
TEMPERATURES=[4.2,77.,300.]
FREQ=np.logspace(0,5,6)
CARDS=Path(__file__).resolve().parent/"data"/"sg13-cryo"


def grid_rows(section,pol,t,drains,gates=None):
    gates=GATES if gates is None else np.asarray(gates)
    sign=1 if pol=="n" else -1
    # Pass independent drain and gate biases through the same bounded Rayon
    # pool. Starting the high drain rows first leaves more work to share.
    v=np.zeros((len(drains)*len(gates),4))
    v[:,0]=sign*np.repeat(drains,len(gates))
    v[:,1]=sign*np.tile(gates,len(drains))
    resistance=section["access_ohm_um"]/(section["structure"]["width"]*1e4)
    # The broad constant DOS is a unit response. Its density multiplies
    # each local spectrum linearly, so calibration needs no new DC solve.
    oxide=dict(density=1e17,depth=3e-7,tau0=1e-10,**{"lambda":1e-8},
               carrier="electron" if pol=="n" else "hole")
    r=device.grid_spectrum(section,t,v,FREQ,noise=dict(oxide_traps=oxide))
    current=r.current("drain")
    # Embed the contact resistances at their physical biases. Both the
    # transfer admittance and the intrinsic current sources see I + Y R.
    y=r.admittance()
    drain=r.contacts.index("drain")
    gate=r.contacts.index("gate")
    series=np.zeros(y.shape[-1]);series[[drain,r.contacts.index("source")]]=resistance
    embed=np.linalg.inv(np.eye(len(series))+y*series)
    yext=embed@y
    row=embed[:,:,drain,:]
    def project(source):
        matrix=r.noise(source=source)
        return np.einsum("...i,...ij,...j->...",row,matrix,row.conj()).real
    white=project("electron_diffusion")+project("hole_diffusion")
    white+=4*K*t*np.sum(abs(yext[:,:,drain,:])**2*series,axis=-1)
    psd=project("oxide_traps")
    gm=yext[:,:,drain,gate]
    kf=np.divide(psd,abs(gm)**2,out=np.zeros_like(psd),where=abs(gm)>0)*FREQ
    for index,vd in enumerate(drains):
        points=slice(index*len(gates),(index+1)*len(gates))
        yield vd,dict(gate=gates.tolist(),current=current[points].tolist(),white=white[points,0].tolist(),
                      gd=yext[points,0,drain,drain].real.tolist(),oxide=kf[points].tolist())


def write_row(path,row):
    data=json.dumps(row,indent=2,allow_nan=False)+"\n"
    with NamedTemporaryFile(mode="w",dir=path.parent,suffix=".tmp",delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def merge_points(rows,points,pol,t,drains):
    """Replace only explicitly extracted bias points in complete gate rows."""
    merged=0
    for vd in drains:
        stem=f"{pol}-{t:g}-{vd:g}"
        path=rows/f"{stem}.json"
        row=json.loads(path.read_text())
        if row["gate"]!=GATES.tolist():
            raise ValueError(f"{path} must contain a complete gate row")
        changed=False
        for index,gate in enumerate(GATES):
            point_path=points/f"{stem}-g{gate:g}.json"
            if not point_path.is_file():
                continue
            point=json.loads(point_path.read_text())
            if point.keys()!=row.keys() or point["gate"]!=[gate]:
                raise ValueError(f"{point_path} has incompatible gate or columns")
            for key,values in row.items():
                if len(values)!=len(GATES) or np.shape(point[key])!=(1,*np.shape(values[index])):
                    raise ValueError(f"{point_path} has an incompatible {key} shape")
                values[index]=point[key][0]
            print("using",point_path,"at gate",gate,"drain",vd,flush=True)
            changed=True
            merged+=1
        if changed:
            write_row(path,row)
    if not merged:
        raise ValueError(f"no {pol}MOS point files for {t:g} K in {points}")


def grid(section,pol,t,vd):
    return next(grid_rows(section,pol,t,[vd]))[1]


def psp(pdk,pol,vd,gates=None):
    sign=1 if pol=="n" else -1
    rows=[]
    for vg in GATES if gates is None else gates:
        # A current-controlled voltage source reads the short-circuit drain
        # current. Dividing its flicker contribution by gain² refers it to the gate.
        c=Circuit(f'''.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt
.temp 26.85
Vd d 0 {sign*vd}
Vg g 0 {sign*vg} ac 1
X1 d g 0 0 sg13_lv_{pol}mos w=10u l=.13u
Hout out 0 Vd 1''',osdi=[pdk/"libs.tech/ngspice/osdi/psp103.osdi"])
        r=c.noise("out","vg","dec",1,1.,1e5)
        fl=sum(r[k] for k in r.names if ":flicker)" in k)
        rows.append((fl*FREQ/r["gain2"]).tolist())
    return rows


def shot_table():
    # Ohmori & Amakawa, EDTM 2023, Fig. 7: approximate ratios of
    # the black points to the blue sum at Vg=0.8 V, L=180 nm. At 0.1 V
    # use the three numbers in Sec. IV.E. The cold panel is labelled 5 K,
    # the associated numerical factor in the text is labelled 4 K.
    drain=np.array([0.,.01,.02,.05,.10,.20,.40,.80])
    reference=[[1.,.36,.34,.33,.29,.25], [1.,.67,.49,.37,.36,.42], [1.,.85,.76,.54,.44,.41]]
    # Room-temperature gate dependence at L=120 nm, TED 2021, Fig. 6.
    # Use its relative shape to transfer between gate biases and beyond
    # the 180 nm data at 0.2 V. Outside either axis hold the last ratio.
    gate=[.5,.6,.7,.8]
    measured_d=[0.,.02,.04,.06,.10,.20,.40,.80]
    by_gate=[[1.,.88,.78,.82,.80,.90,.88,.96],
             [1.,.76,.72,.68,.70,.78,.79,.81],
             [1.,.75,.63,.58,.57,.63,.68,.67],
             [1.,.75,.62,.55,.45,.49,.53,.58]]
    shape=np.array([np.interp(drain,measured_d,row) for row in by_gate]).T
    fano=[]
    for row in reference:
        base=np.interp(drain,drain[:6],row)
        denominator=np.interp(np.minimum(drain,.2),drain,shape[:,-1])
        fano.extend(np.minimum(1.,shape*(base/denominator)[:,None]).ravel().tolist())
    return dict(temperature=[4.,100.,300.],drain=drain.tolist(),gate=gate,fano=fano)


def extract(out, cards, pol, pdk):
    def read(t,d):
        return json.loads((out/f"{pol}-{t:g}-{d:g}.json").read_text())
    # Use one effective density at each gate bias across every drain bias
    # and frequency. Log minimax gives equal ripple at the two extremes.
    warm=[read(300,d) for d in DRAINS[1:]]
    log_ratio=np.log([np.array(r["psp"])/np.array(r["oxide"]) for r in warm])
    dose=np.exp(.5*(log_ratio.min(axis=(0,2))+log_ratio.max(axis=(0,2))))
    print(pol,"effective oxide DOS (cm^-3 eV^-1)",dose*1e17,
          "maximum calibration residual dB",np.max(abs(10/np.log(10)*(log_ratio-np.log(dose)[None,:,None]))))
    path=cards/f"{pol}mos.json"
    card=json.loads(path.read_text())
    table=dict(temperature=TEMPERATURES,drain=DRAINS.tolist(),gate=GATES.tolist(),white_ratio=[],gate_flicker=[])
    sign=1 if pol=="n" else -1
    for t in TEMPERATURES:
        gd0=np.array(read(t,0)["gd"])
        for d in DRAINS:
            r=read(t,d)
            v=sign*np.array([[d,g,0,0] for g in GATES])
            thermal=4*K*t*np.array([op["noise_conductance"] for op in device.evaluate_ekv(card,t,v)])
            white=np.array(r["white"])
            # At exact equilibrium the compact model must obey its own
            # fluctuation-dissipation relation even if its DC fit has a residual.
            ratio=white/thermal if d>0 else np.ones_like(white)
            table["white_ratio"].extend(ratio.tolist())
            # At zero Vds, DC gm vanishes. Use the nearest finite-drain
            # gate-referred coefficient; its drain-current coupling is zero.
            kf=dose*np.array(read(t,max(d,DRAINS[1]))["oxide"])[:,0]
            table["gate_flicker"].extend(kf.tolist())
            print(pol,t,d,"S/(4kT gd0)",white/(4*K*t*gd0),"S/2qI",
                  white/(2*Q*np.abs(r["current"])) if d else "equilibrium")
    room_calibration(pdk,card,table,pol)
    card["noise"]=table
    card["noisemod"]=1
    card["shot"]=shot_table()
    path.write_text(json.dumps(card,indent=2,allow_nan=False)+"\n")
    from cryo_recenter import CELL_LENGTHS, card_filename, substitution
    family={p:{n:json.loads((cards/card_filename(p,n)).read_text()) for n in lengths}
            for p,lengths in CELL_LENGTHS.items()}
    (cards/"sg13_lv.spice").write_text(substitution(pdk,family))


def kit_gates(pdk,pol,vd,currents,nm=130,process="tt"):
    """|Vgs| at which the kit's 10 µm wide transistor carries these drain currents at 300 K."""
    sign=1 if pol=="n" else -1
    c=Circuit(f'''.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_{process}
.temp 26.85
Vd d 0 {sign*vd}
Vg g 0 0
X1 d g 0 0 sg13_lv_{pol}mos w=10u l={nm}n''',osdi=[pdk/"libs.tech/ngspice/osdi/psp103.osdi"])
    gates=np.linspace(-.2,1.6,901)
    ids=-sign*c.dc("vg",sign*gates[0],sign*gates[-1],sign*(gates[1]-gates[0]))["i(vd)"]
    # Below its minimum the drain current is gate-induced and junction leakage.
    low=int(np.argmin(ids))
    gates,ids=gates[low:],ids[low:]
    if not (np.diff(ids)>0).all() or min(currents)<=max(ids[0],0.) or max(currents)>=ids[-1]:
        raise ValueError(f"the kit's {pol}MOS does not carry {min(currents):.3g} to {max(currents):.3g} A at |Vds|={vd:g} V")
    use=ids>0
    return np.interp(np.log(currents),np.log(ids[use]),gates[use])


def room_calibration(pdk,card,table,pol,nm=130,process="tt"):
    """Noise of the kit's PSP model at the drain current of each bias point of the card.

    A current source sets the current of an analogue transistor, and white noise
    and gate-referred flicker follow the inversion charge. The threshold of the
    long cards is several hundred millivolts above the kit's. At one gate
    voltage the kit can therefore carry a hundred times the current of the card.
    """
    sign=1 if pol=="n" else -1
    room,warm=[],[]
    for d in DRAINS:
        # At zero drain bias gm vanishes. Take flicker from the nearest finite bias.
        vd=max(d,DRAINS[1])
        ops=device.evaluate_ekv(card,300.,[[sign*vd,sign*g,0.,0.] for g in GATES])
        row=[]
        for op,vg in zip(ops,kit_gates(pdk,pol,vd,[abs(op["id"]) for op in ops],nm,process)):
            flicker,white=spectra(pdk,None,pol,"psp",vg,vd,nm,process)
            # The PSP drain PSD includes the kit's p-channel excess. Anchor
            # equilibrium to the card's own conductance.
            room.append(white/(4*K*300*op["noise_conductance"]) if d else 1.)
            row.append(float(flicker[0]))
        warm.append(row)
    table["room_white_ratio"]=room
    table["measured_gate_flicker"]=cold_flicker(card,pol,np.asarray(warm))


def cold_flicker(card,pol,warm_kf):
    sign=1 if pol=="n" else -1
    # Kiene et al., Fig. 7(f,h), 40 nm bulk CMOS, W/L=1000/40 nm.
    # Compare the two fits at matched Id/gm, as in Eq. 3. Their absolute
    # noise belongs to the other process; only the ratio multiplies PSP.
    flat_ratio,omega_rt,omega_cold=(3.8/3.1,2.,3.6) if pol=="n" else (5.7/5.4,29.9,10.1)
    measured=[]
    for t in TEMPERATURES:
        cold=(300.-t)/(300.-4.2)
        for j,d in enumerate(DRAINS):
            v=sign*np.array([[max(d,DRAINS[1]),g,0,0] for g in GATES])
            for k,op in enumerate(device.evaluate_ekv(card,t,v)):
                gm,current=abs(op["did_dv"][1]),abs(op["id"])
                ratio=flat_ratio*((gm+omega_cold*current)/(gm+omega_rt*current))**2
                measured.append(warm_kf[j,k]*ratio**cold)
    return measured

def transfer_noise(pdk, reference, card, pol, nm, process):
    # Use the short device's ratio to the local thermal floor. Grid oxide
    # noise is input-referred and scales inversely with active gate area.
    from copy import deepcopy
    table=deepcopy(reference["noise"])
    area=(reference["width_um"]*reference["length_um"])/(card["width_um"]*card["length_um"])
    table["gate_flicker"]=(np.asarray(table["gate_flicker"])*area).tolist()
    room_calibration(pdk,card,table,pol,nm,process)
    card.update(noise=table,noisemod=1,shot=shot_table())
    return card


def transfer_family(pdk,cards,pol):
    from cryo_recenter import CELL_LENGTHS, card_filename, substitution
    from cryo_process import PROCESSES
    reference=json.loads((cards/card_filename(pol,130)).read_text())
    for process in ("tt",*PROCESSES):
        directory=cards if process=="tt" else cards/process
        family={p:{n:json.loads((directory/card_filename(p,n)).read_text()) for n in lengths}
                for p,lengths in CELL_LENGTHS.items()}
        for nm,card in family[pol].items():
            if process=="tt" and nm==130:
                continue
            transfer_noise(pdk,reference,card,pol,nm,process)
            (directory/card_filename(pol,nm)).write_text(json.dumps(card,indent=2,allow_nan=False)+"\n")
        layout=None if process=="tt" else {p:json.loads((directory/f"shifts-{p}.json").read_text())["ratios"] for p in family}
        (directory/"sg13_lv.spice").write_text(substitution(pdk,family,layout))
        print(process,pol,"noise on",len(family[pol]),"lengths",flush=True)


def spectra(pdk, cards, pol, model, vg, vd, nm=130, process="tt"):
    sign=1 if pol=="n" else -1
    head=(f'.include "{cards}/sg13_lv.spice"' if model=="card" else
          f'.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_{process}')
    c=Circuit(f'''{head}
.temp 26.85
Vd d 0 {sign*vd}
Vg g 0 {sign*vg} ac 1
X1 d g 0 0 sg13_lv_{pol}mos w=10u l={nm}n
Hout out 0 Vd 1''',osdi=[] if model=="card" else [pdk/"libs.tech/ngspice/osdi/psp103.osdi"])
    r=c.noise("out","vg","dec",1,1.,1e5)
    flicker=sum(r[k] for k in r.names if ":flicker)" in k)
    white=sum(r[k][-1] for k in r.names if k.startswith("onoise(") and ":flicker)" not in k)
    return flicker/r["gain2"],white


def compare(pdk, cards, pol):
    """The finished cards against the kit's PSP model at 300 K and equal drain current.

    Returns the largest error of white drain noise and of gate-referred flicker, in dB,
    over all library lengths on the calibration biases and between them.
    """
    from cryo_recenter import CELL_LENGTHS, card_filename
    sign=1 if pol=="n" else -1
    worst=np.zeros(2)
    for nm in CELL_LENGTHS[pol]:
        card=json.loads((cards/card_filename(pol,nm)).read_text())
        for label,gates,drains in (("grid",GATES,DRAINS[1:]),("between",[.5,.7,.9,1.1],[.1,.3,.9]),
                                   ("below",[.3],[.05,.3,1.2])):
            rows=[]
            for vd in drains:
                ids=[abs(op["id"]) for op in device.evaluate_ekv(card,300.,[[sign*vd,sign*vg,0.,0.] for vg in gates])]
                for vg,kit in zip(gates,kit_gates(pdk,pol,vd,ids,nm)):
                    a,b=spectra(pdk,cards,pol,"card",vg,vd,nm),spectra(pdk,cards,pol,"psp",kit,vd,nm)
                    rows.append((10*np.log10(a[1]/b[1]),10*np.log10(a[0]/b[0])[0],kit-vg))
            white,flicker,shift=np.array(rows).T
            if label!="below":
                worst=np.maximum(worst,[abs(white).max(),abs(flicker).max()])
            print(pol,nm,"nm",label,"white card/PSP %.2f to %.2f dB, flicker %.2f to %.2f dB, PSP gate shift %.0f to %.0f mV"
                  %(white.min(),white.max(),flicker.min(),flicker.max(),1e3*shift.min(),1e3*shift.max()),flush=True)
    return worst


def bias_report(cards,pol):
    sign=1 if pol=="n" else -1
    base=json.loads((cards/f"{pol}mos.json").read_text())
    for t in (300.,100.,77.,4.2):
        for vd in (0.,.1,.6,1.2):
            for mode,name in [(0,"grid"),(1,"measured")]:
                op=device.evaluate_ekv(dict(base,noisemod=mode),t,[[sign*vd,sign*.8,0.,0.]])[0]
                kt4=4*K*t
                gd=op["did_dv"][0]
                thermal=kt4*gd if vd==0 else kt4*gd*gd*vd/abs(op["id"])
                white=op["white_drain_noise"]
                factor=white/(thermal+2*Q*abs(op["id"]))
                flicker=op["flicker_drain_noise_1hz"]/op["did_dv"][1]**2 if vd else None
                print(pol,name,t,vd,"white",white,"F",factor,"gate flicker at 1 Hz",flicker)


def mesh_change(coarse, fine, drain, *, show_failures=False):
    gates=np.asarray(fine["gate"])
    if not np.array_equal(gates,GATES) or not np.array_equal(gates,coarse["gate"]):
        raise ValueError("mesh comparisons need the full set of gate biases on both grids")
    worst=0.
    for key in ["white","oxide"] if drain else ["white"]:
        a,b=np.asarray(coarse[key]),np.asarray(fine[key])
        shape=(len(gates),len(FREQ)) if key=="oxide" else (len(gates),)
        if any(v.shape!=shape or not np.isfinite(v).all() or not (v>0).all() for v in (a,b)):
            raise ValueError(f"invalid {key} spectra for mesh comparison")
        change=b/a-1
        delta=abs(change)
        index=np.unravel_index(np.argmax(delta),delta.shape)
        worst=max(worst,float(delta[index]))
        print(key,"maximum relative change",delta[index],"gate",gates[index[0]],"drain",drain,
              "Hz",FREQ[index[1]] if key=="oxide" else FREQ[0],"coarse",a[index],"fine",b[index],flush=True)
        if show_failures:
            for point in zip(*np.nonzero(delta>.05)):
                hz=FREQ[point[1]] if key=="oxide" else FREQ[0]
                print(f"  {key} at gate {gates[point[0]]:g} V, drain {drain:g} V, {hz:g} Hz: {change[point]:+.3%}")
    return worst


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transfer-family",type=Path,metavar="CARDS",help="calibrate the other lengths and process corners from this typical card directory")
    p.add_argument("--sections",type=Path)
    p.add_argument("--profile",action="store_true",help="print the time, factor and Newton counts of each bias attempt")
    p.add_argument("--mesh-divisions",type=int,default=1,help="split every graded interval along both axes")
    p.add_argument("--overlap-divisions",type=int,default=1,help="minimum subdivisions of the contact overlaps and near-surface silicon intervals")
    p.add_argument("--mesh-window",nargs=4,action="append",metavar=("XMIN_NM","XMAX_NM","DEPTH_NM","DIVISIONS"),
                   help="subdivide graded intervals intersecting this surface window; repeat to nest finer regions")
    p.add_argument("--drain",type=float,choices=DRAINS,help="extract only this drain magnitude")
    p.add_argument("--gate",type=float,choices=GATES,help="extract a single gate to a separate point file for local refinement")
    p.add_argument("--batch-drains",action="store_true",help="share all drain and gate points across one Rayon pool before writing rows")
    p.add_argument("--merge-points",type=Path,metavar="POINTS",help="apply independently extracted --gate files to full rows in --out")
    p.add_argument("--check-mesh",nargs=2,type=Path,metavar=("COARSE","FINE"),help="check saved spectra against the 5 percent halving gate")
    p.add_argument("--mesh-against",type=Path,help="compare output to the preceding coarser extraction")
    p.add_argument("--pdk",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--pol",choices=("n","p"),required=True)
    p.add_argument("--temperature",type=float)
    p.add_argument("--apply-to",type=Path,help="assemble the completed grid runs into an existing card directory")
    p.add_argument("--compare",action="store_true",help="compare the committed cards with the kit's PSP model at 300 K and equal drain current")
    p.add_argument("--bias-report",action="store_true",help="print both noise descriptions at |Vgs|=0.8 V")
    a=p.parse_args()
    if a.gate is not None and (a.mesh_against or a.check_mesh):
        p.error("mesh comparison takes complete gate rows")
    if a.profile:
        os.environ["ELECTRONSIM_DEVICE_STEP_LOG"]="1"
    if a.merge_points:
        if a.out is None or a.temperature is None or a.gate is not None:
            p.error("--merge-points needs --out, --temperature and full gate rows")
        merge_points(a.out,a.merge_points,a.pol,a.temperature,DRAINS if a.drain is None else [a.drain])
        raise SystemExit
    if a.check_mesh:
        if a.temperature is None:
            p.error("--check-mesh requires --temperature")
        worst=0.
        for d in DRAINS if a.drain is None else [a.drain]:
            filename=f"{a.pol}-{a.temperature:g}-{d:g}.json"
            coarse,fine=(json.loads((directory/filename).read_text()) for directory in a.check_mesh)
            worst=max(worst,mesh_change(coarse,fine,d,show_failures=True))
        print("largest change",worst,"limit",.05)
        raise SystemExit(int(worst>.05))
    if a.bias_report:
        bias_report(CARDS,a.pol)
        raise SystemExit
    if a.pdk is None:
        p.error("--pdk is required for comparison and extraction")
    if a.compare:
        compare(a.pdk.resolve(),CARDS,a.pol)
        raise SystemExit
    if a.transfer_family:
        transfer_family(a.pdk.resolve(),a.transfer_family,a.pol)
        raise SystemExit
    if a.apply_to:
        if a.out is None:
            p.error("--apply-to requires --out")
        extract(a.out,a.apply_to,a.pol,a.pdk.resolve())
        raise SystemExit
    if a.sections is None or a.out is None or a.temperature is None:
        p.error("grid extraction requires --sections, --out and --temperature")
    section=json.loads((a.sections/f"section-{a.pol}.json").read_text())["short"]
    section["structure"].update(mesh_divisions=a.mesh_divisions,overlap_divisions=a.overlap_divisions)
    if a.mesh_window:
        windows=[]
        for x0,x1,depth,divisions in a.mesh_window:
            windows.append(dict(x=[float(x0)*1e-7,float(x1)*1e-7],depth=float(depth)*1e-7,divisions=int(divisions)))
        section["structure"]["mesh_window"]=windows[0] if len(windows)==1 else windows
    a.out.mkdir(parents=True,exist_ok=True)
    drains=DRAINS if a.drain is None else [a.drain]
    gates=GATES if a.gate is None else np.array([a.gate])
    suffix="" if a.gate is None else f"-g{a.gate:g}"
    batches=[list(reversed(drains))] if a.batch_drains else [[d] for d in drains]
    for vd,row in (point for batch in batches for point in grid_rows(section,a.pol,a.temperature,batch,gates)):
        if a.temperature==300 and vd>0:
            row["psp"]=psp(a.pdk.resolve(),a.pol,vd,gates)
        path=a.out/f"{a.pol}-{a.temperature:g}-{vd:g}{suffix}.json"
        # A reader can open a completed row while other biases are running.
        write_row(path,row)
        print(a.pol,a.temperature,vd,"white",row["white"],flush=True)
        if a.mesh_against:
            coarse=json.loads((a.mesh_against/f"{a.pol}-{a.temperature:g}-{vd:g}.json").read_text())
            mesh_change(coarse,row,vd)
