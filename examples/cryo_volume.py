"""Three-dimensional silicon transport and the planar reduction on the same mesh."""
from time import perf_counter
PROCESS_START=perf_counter()
import argparse
import json
import os
import re

import numpy as np
from electronsim import device

SECTION=dict(growth=1.55,coarsest=.20,oxide_lines=2,surface_spacing=1e-7,junction_spacing=3e-7)
PHYSICS=dict(tail_width=.0035)


def parity(polarity, width_um, planes, drains=(.05,), gates=(.3,.5,.7,.9,1.1), mobility="surface",backend="cpu"):
    # Keep the reference at 1 µm so the second geometry also tests the
    # conversion from box face areas to physical terminal currents and charges.
    sign=1 if polarity=="n" else -1
    for t in (300.,77.,4.2):
        args=dict(**SECTION,polarity=polarity,controls=dict(capacitance=True,tolerance=2e-8),
                  physics=dict(**PHYSICS,mobility_model=mobility))
        bias=[dict(drain=sign*d,gate=sign*g) for d in drains for g in gates]
        xy=device.mosfet(t,bias,width=1e-4,**args)
        args["controls"]["device"]=backend
        xyz=device.extruded_mosfet(t,bias,width=width_um*1e-4,planes=planes,**args)
        if xyz.contacts!=xy.contacts or xyz.grid!=(*xy.grid,planes):
            raise ValueError("extrusion changed the contact order or the planar mesh")
        planar,volume=xy.current("drain"),xyz.current("drain")/width_um
        np.testing.assert_allclose(volume,planar,rtol=1e-6,atol=0.,equal_nan=False)
        current=np.max(abs(volume/planar-1))
        a,b=np.array(xy.capacitance()),np.array(xyz.capacitance())/width_um
        # Frozen-out dopants leave the ohmic rows of a cold, biased section
        # without a limit at zero frequency (NaN).
        np.testing.assert_allclose(b,a,rtol=1e-6,atol=0.,equal_nan=True)
        gate=xy.contacts.index("gate")
        if not np.isfinite(a[:,gate]).all():
            raise ValueError("the gate row must be finite")
        errors=np.divide(abs(b-a),abs(a),out=np.zeros_like(a),where=np.isfinite(a) & (a!=0))
        point,charge,drive=np.unravel_index(np.argmax(errors),errors.shape)
        print(polarity,t,"K",mobility,"mobility",xy.grid,xyz.grid,"width um",width_um,"max relative drain current",current,
              "capacitance matrix",errors.max(),"at drain V",bias[point]["drain"],"gate V",bias[point]["gate"],
              "charge",xy.contacts[charge],"drive",xy.contacts[drive],flush=True)



def spectrum_parity(t,polarity,backend="cpu"):
    """The same physical section at two widths, including each terminal pair."""
    sign=1 if polarity=="n" else -1
    carrier="electron" if polarity=="n" else "hole"
    oxide={"density":1e17,"lambda":1e-8,"depth":3e-7,"tau0":1e-9,"carrier":carrier}
    for drain,noise in [(0.,{}),(.05,dict(oxide_traps=oxide))]:
        fraction=.6
        bias=[dict(gate=sign*.7,drain=sign*drain)]
        controls=dict(frequencies=[1.,1e6],noise=noise,tolerance=1e-10,device="cpu")
        args=dict(**SECTION,polarity=polarity,physics=PHYSICS,controls=controls)
        xy=device.mosfet(t,bias,width=1e-4,**args)
        controls["device"]=backend
        xyz=device.extruded_mosfet(t,bias,width=fraction*1e-4,planes=3,**args)
        assert xyz.grid==(*xy.grid,3) and xyz.contacts==xy.contacts
        # Both solve the same equations, so what is left is rounding.  At 4.2 K the
        # barrier and depletion terms are differences of far larger ones, and it
        # reaches 1e-10 whatever the solver's tolerance.
        limit=2.3e-11 if t>10. else 2.3e-10
        matrices={"Y":(xyz.admittance(),xy.admittance()),"Q/V":(xyz.charge_response(),xy.charge_response()),
                  "total":(xyz.noise(),xy.noise())}
        for source in (carrier+"_diffusion","oxide_traps"):
            matrices[source]=(xyz.noise(source=source),xy.noise(source=source))
        errors={}
        for label,(volume,planar) in matrices.items():
            expected=fraction*planar
            np.testing.assert_allclose(volume,expected,rtol=limit,atol=0.,equal_nan=False,err_msg=label)
            errors[label]=float(np.max(np.divide(abs(volume-expected),abs(expected),out=np.zeros(expected.shape),where=expected!=0)))
        if drain==0.:
            g=xyz.admittance().diagonal(axis1=-2,axis2=-1).real
            psd=xyz.noise().diagonal(axis1=-2,axis2=-1).real
            assert np.all(g>0)
            ratio=psd/(4*1.380649e-23*t*g)
            np.testing.assert_allclose(ratio,1.,rtol=limit,atol=0.)
            errors["Nyquist"]=float(np.max(abs(ratio-1)))
        print(polarity,t,"K",xyz.grid,"drain V",sign*drain,"maximum relative errors",errors,flush=True)


def wire_spectrum(spacing,backend="cpu"):
    """Time a biased volume at two frequencies and return its drain white PSD."""
    load=os.getloadavg()[0] if hasattr(os,"getloadavg") else None
    start=perf_counter()
    r=device.wire(300.,[dict(gate=.65,drain=.01)],spacing=spacing*1e-7,
                  controls=dict(device=backend,frequencies=[1.,1e6],noise={},profile=True,tolerance=2e-8))
    psd=r.noise("drain",source="electron_diffusion")[0].real
    profile=r.run_profile()
    print(json.dumps(dict(device=profile["device"],spacing_nm=spacing,grid=r.grid,points=int(np.prod(r.grid)),
                          frequencies_Hz=r.frequencies().tolist(),drain_white_A2_Hz=psd.tolist(),
                          ac_seconds=profile["ac_seconds"],noise_seconds=profile["noise_seconds"],
                          wall_seconds=perf_counter()-start,load_before=load,
                          load_after=os.getloadavg()[0] if load is not None else None)),flush=True)
    return psd

def narrow(planes,temp,solver,backend="cpu"):
    for t in temp:
        for w in (1.,.5,.22,.15):
            start=perf_counter()
            bias=device.sweep("gate",np.arange(.05,1.151,.025),drain=.05)
            r=device.extruded_mosfet(t,bias,physics=PHYSICS,width=w*1e-4,gate_length=.25e-4,
                planes=planes,trench_width=5e-6,controls=dict(linear_solver=solver,device=backend),**SECTION)
            vt=r.threshold(current=1e-7*w/.25)
            print(t,"K active width um",w,"grid",r.grid,"Vth V at 100 nA W/L",vt,"seconds",perf_counter()-start,flush=True)


def wire(temp,curve=None,backend="cpu"):
    rows=[]
    for t in temp:
        for tail in ([0.,.0035] if t==4.2 else [.0035] if t<4.2 else [0.]):
            # Gate coupling of a long rectangular wire. The estimate uses
            # the oxide capacitance around all four sides per unit length.
            length=30e-7
            width=height=8e-7
            tox=1e-7
            scale=np.sqrt((11.7/3.9)*width*height*tox/(2*(width+height)))
            coupling=1.-1./np.cosh(length/(2*scale))
            gate=np.arange(-.25,.801,.01)
            r=device.wire(t,device.sweep("gate",gate,drain=.01),physics=dict(tail_width=tail),
                          gate_length=length,width=width,height=height,oxide_thickness=tox,controls=dict(device=backend))
            logs=r.log10_current("drain")
            window=(logs>-13)&(logs<-10)
            transfers=[(gate,r)]
            if window.sum()<5:
                # The no-tail thermal transition can be narrower than the
                # coarse gate grid. Resolve the same current window locally.
                lo=max(0,np.searchsorted(logs,-13.)-1)
                hi=min(len(gate)-1,np.searchsorted(logs,-10.))
                fine=np.linspace(gate[lo],gate[hi],65)
                local=device.wire(t,device.sweep("gate",fine,drain=.01),physics=dict(tail_width=tail),
                                  gate_length=length,width=width,height=height,oxide_thickness=tox,controls=dict(device=backend))
                transfers.append((fine,local))
                x,y=local.log10_current("drain"),fine
                inside=(x>-13)&(x<-10)
            else:
                x,y,inside=logs,gate,window
            if inside.sum()<2:
                raise ValueError("unresolved wire swing in the selected current window")
            swing=np.polyfit(x[inside],y[inside],1)[0]*1e3
            retries=0
            for gates,result in transfers:
                counts=[point["effort"]["retries"] for point in result.points]
                rows.extend((t,tail,g,log,count,sign) for g,log,count,sign in
                            zip(gates,result.log10_current("drain"),counts,np.sign(result.current("drain"))))
                retries+=sum(counts)
            print(t,"K tail eV",tail,"grid",r.grid,"swing mV/dec",swing,"electrostatic estimate",
                  1e3*np.log(10)*8.617333262e-5*t/coupling,"lambda nm",scale*1e7,
                  "transfer points",sum(len(sweep) for _,sweep in transfers),"log10 current range",logs.min(),logs.max(),"retries",retries,flush=True)
            if t==.1 and retries:
                raise ValueError(f"the 0.1 K transfer needed {retries} retried steps")
    if curve:
        np.savetxt(curve,rows,delimiter=",",header="K,tail_eV,Vgate,log10_abs_Id_A,retries,sign_Id",comments="")


def compare_curves(reference,candidate):
    """Compare every saved current above the cutoff, including the refined swing sweep."""
    a,b=[np.loadtxt(path,delimiter=",",skiprows=1,ndmin=2) for path in (reference,candidate)]
    if a.shape!=b.shape or a.shape[1] not in (5,6) or not a.size:
        raise ValueError("wire transfers must contain the same bias grid and current columns")
    np.testing.assert_array_equal(a[:,:3],b[:,:3])
    if np.isnan(a[:,3]).any() or np.isnan(b[:,3]).any() or np.any(a[:,4]!=0) or np.any(b[:,4]!=0):
        raise ValueError("wire transfer has an invalid current or a retried step")
    if a.shape[1]==5:
        print("Legacy five-column curves record only current magnitudes.")
    for t in np.unique(a[:,0]):
        select=(a[:,0]==t)&(np.maximum(a[:,3],b[:,3])>-30)
        if a.shape[1]==6 and (not np.all(abs(a[select,5])==1) or not np.array_equal(a[select,5],b[select,5])):
            raise ValueError(f"the wire drain current changed sign at {t} K")
        delta=abs(np.expm1(np.log(10)*(b[select,3]-a[select,3])))
        if not delta.size or not np.all(delta<=1e-8):
            raise ValueError(f"wire currents exceed the relative tolerance or no current is above 1e-30 A at {t} K")
        print(t,"K compared",len(delta),"maximum relative current error",delta.max(),"retries",0)


def wire_pulse(spacing,backend,solver,duration=5e-14):
    """Switch the wire gate from 0.40 to 0.42 V at 10 mV drain."""
    start=perf_counter()
    load=os.getloadavg() if hasattr(os,"getloadavg") else None
    r=device.wire(300.,[dict(gate=.40,drain=.01),dict(gate=.42)],spacing=spacing*1e-7,
                  controls=dict(device=backend,linear_solver=solver,profile=True,tolerance=1e-10,
                                transient=dict(duration=duration,tolerance=2e-5)))
    profile=r.run_profile()["transient"]
    trace=r.transient()
    gate=r.contacts.index("gate")
    balance=trace["transferred"]-trace["injected"]-(trace["charge"]-trace["charge"][0])
    qscale=abs(trace["transferred"]).max()
    assert np.max(abs(balance))<1e-11*qscale
    assert np.max(abs(trace["transferred"].sum(axis=1)))<1e-8*qscale
    print(json.dumps(dict(grid=r.grid,points=int(np.prod(r.grid)),spacing_nm=spacing,solver=solver,
                          duration_s=duration,gate_transfer_C=trace["transferred"][-1,gate],
                          max_transfer_sum_C=float(np.max(abs(trace["transferred"].sum(axis=1)))),
                          max_charge_balance_error_C=float(np.max(abs(balance))),
                          wall_seconds=perf_counter()-start,load_before=load,
                          load_after=os.getloadavg() if load else None,**profile)),flush=True)
    if backend.startswith(("cuda:","vulkan:")):
        assert profile["device"]==backend and profile["linear"]["device_submissions"]>0
    return r


def compare_pulses(reference,candidate,tolerance):
    """Entrywise relative errors, including the displacement current at the edge."""
    assert reference.contacts==candidate.contacts
    a,b=reference.transient(),candidate.transient()
    np.testing.assert_array_equal(a["time"],b["time"])
    np.testing.assert_array_equal(a["bias"],b["bias"])
    errors={}
    for k in ("current","transferred"):
        x,y=a[k],b[k]
        np.testing.assert_allclose(x,y,rtol=tolerance,atol=0.,equal_nan=False,err_msg=k)
        errors[k]=float(np.max(np.divide(abs(x-y),abs(x),out=np.zeros_like(x),where=x!=0.)))
    print("identical accepted times",len(a["time"])-1,"entrywise relative errors",errors,flush=True)


def transient_parity():
    """Compare a switching planar transistor with three active silicon planes."""
    shape=dict(**SECTION,gate_length=40e-7,depth=25e-7,well_length=15e-7,spacer=3e-7,
               overlap=2e-7,junction_depth=9e-7,well_doping=2e19,width=5e-6)
    controls=dict(device="cpu",linear_solver="lu",tolerance=1e-10,
                  transient=dict(duration=5e-13,tolerance=2e-5))
    bias=[dict(gate=.5,drain=.05),dict(gate=.6)]
    xy=device.mosfet(300.,bias,controls=controls,**shape)
    xyz=device.extruded_mosfet(300.,bias,planes=3,controls=controls,**shape)
    assert xyz.grid==(*xy.grid,3)
    compare_pulses(xy,xyz,2.3e-11)


def transient_wire_checks(backend):
    # The early-time trace still has substantial current at every terminal.
    direct=wire_pulse(3.,"cpu","lu")
    iterative=wire_pulse(3.,backend,"gmres")
    compare_pulses(direct,iterative,2e-11)
    # Integrate an independently sampled, static gate capacitance over the step.
    v=np.linspace(.40,.42,5)
    static=device.wire(300.,device.sweep("gate",v,drain=.01),spacing=3e-7,
                       controls=dict(device="cpu",linear_solver="lu",capacitance=True,tolerance=1e-10))
    qcv=(v[-1]-v[0])/12*np.dot([1,4,2,4,1],static.capacitance("gate"))
    settled=wire_pulse(3.,backend,"gmres",duration=2e-11)
    t=settled.transient()
    q=t["transferred"][-1,settled.contacts.index("gate")]
    dc=np.diff(static.charge("gate")[[0,-1]])[0]
    np.testing.assert_allclose(q,[qcv,dc],rtol=.01,atol=0.)
    print("wire C-V integral, DC charge change, gate transfer (C)",qcv,dc,q,
          "relative C-V error",abs(q/qcv-1),flush=True)
    print("all-terminal sums (C): transfer",t["transferred"][-1].sum(),
          "reservoir injection",t["injected"][-1].sum(),
          "Gauss charge change",(t["charge"][-1]-t["charge"][0]).sum(),flush=True)


def wire_storage_floor(h,side,basis,banded=True):
    """Necessary total bytes, basis binding and coupled LU bytes for this wire."""
    nx=1+2*int(12/h)+int(30/h)
    ny=1+2*int(1/h)+int(8/h)
    potential=(nx-2)*(ny-2)**2
    carrier=(nx-2)*max(0,int(8/h)-1)**2
    coupled=potential+carrier
    # Interior points exclude contacts. Each matrix row stores its
    # diagonal, indices, one band diagonal and four working vectors.
    minimum=(32+8+8+8+basis)*(potential+coupled)
    # In each complete interior cube, two extreme-numbered points
    # span at least side³-1 slots, and connect by at most 3(side-1)
    # stencil edges. One of those edges spans at least this bandwidth.
    def full(length):
        return max(0,(length-2)//side-1)
    diameter=3*(side-1)
    width=(side**3-1+diameter-1)//diameter if diameter else 0
    band=full(nx)*full(ny)**2*side**3*2*width*8 if banded else 0
    return minimum+2*band,basis*coupled,8*coupled+band


def wire_points(h):
    intervals=lambda length:int(np.ceil(length/h))
    axial=1+2*intervals(12.)+intervals(30.)
    transverse=1+2*intervals(1.)+intervals(8.)
    return axial*transverse**2


def largest_wire_spacing(spacings,controls,patch_size,budget):
    # Search the same discrete wire meshes as --target. Search upwards
    # from a small mesh to avoid materializing an enormous host grid.
    tested={}
    binding_limit=factor_limit=float("inf")
    def fits(h):
        nonlocal binding_limit,factor_limit
        if h in tested:
            return tested[h]
        spec=dict(temperature=300.,structure={"wire":{"spacing":h*1e-7}},controls=controls,bias=[])
        try:
            size=device.volume_solver_bytes(spec)
        except RuntimeError as e:
            if not any(key in str(e) for key in ("binding","indices","dispatch limits")):
                raise
            # The driver can limit a single allocation even when the
            # requested total fits. These limits also apply to finer grids.
            pages=re.search(r"(\d+) bindings of (\d+) bytes",str(e))
            binding=re.search(r"storage binding limit (\d+) bytes",str(e))
            if pages:
                binding_limit=int(pages[2])
                factor_limit=int(pages[1])*binding_limit
            elif binding:
                binding_limit=int(binding[1])
            print("memory limit",wire_points(h),str(e),flush=True)
            tested[h]=False
            return False
        print("memory plan",wire_points(h),size,"bytes",flush=True)
        tested[h]=size<=budget
        return tested[h]
    choices=list(reversed(list({wire_points(h):h for h in spacings}.values())))
    best=-1
    probe=0
    while probe<len(choices) and fits(choices[probe]):
        best=probe
        next_count=1.5*wire_points(choices[probe])
        probe=next((i for i in range(probe+1,len(choices)) if wire_points(choices[i])>=next_count),len(choices))
    # The widths of the ordered patch and coarse matrices can vary
    # between adjacent grids. Check all remaining candidates that could
    # fit, even when a smaller mesh failed. Cheap lower bounds avoid
    # building host grids known to exceed memory.
    candidates=[]
    for i in range(best+1,len(choices)):
        h=choices[i]
        method=controls["linear_solver"]
        iterative=method=="gmres" or method=="auto" and wire_points(h)>=20000
        total,basis,factors=wire_storage_floor(h,patch_size,33*8 if iterative else 0,banded=iterative)
        if total>budget or basis>binding_limit or factors>factor_limit:
            break  # each floor increases as the wire is refined
        candidates.append(i)
    for i in reversed(candidates):
        if fits(choices[i]):
            best=i
            break
    if best<0:
        raise ValueError("no benchmark mesh fits the device limits and buffer budget")
    return choices[best]


def cost(target,solver,backend="cpu",patch_size=8,largest_gib=None):
    spacings=np.geomspace(.05,3.,2049)
    spacing=min(spacings,key=lambda h:abs(wire_points(h)-target))
    if patch_size<1:
        raise ValueError("--patch-size must be positive")
    controls=dict(profile=True,linear_solver=solver,device=backend)
    if patch_size!=8:
        controls["patch_size"]=patch_size
    if largest_gib is not None:
        if not np.isfinite(largest_gib) or largest_gib<=0 or backend in ("cpu","auto"):
            raise ValueError("--largest-gib requires a positive budget and an explicit volume adapter")
        spacing=largest_wire_spacing(spacings,controls,patch_size,largest_gib*2**30)
        target=wire_points(spacing)
    start=perf_counter()
    r=device.wire(300.,[dict(drain=.001)],spacing=spacing*1e-7,controls=controls)
    profile=r.run_profile()
    wall=perf_counter()-PROCESS_START
    stages={k:v for k,v in profile.items() if k.endswith("_seconds") and k not in ("ac_seconds","noise_seconds")}
    stages["driver_seconds"]=start-PROCESS_START
    print("whole run",json.dumps(dict(wall=wall,accounted=sum(stages.values()),stages=stages,
          equilibrium=profile["equilibrium"],steps=profile["bias_steps"],device_buffers=profile.get("device_buffers",{}))),flush=True)
    print("target",target,"device",profile["device"],"grid",r.grid,"points",int(np.prod(r.grid)),"spacing nm",spacing,
          "solver requested",solver,"drain A",r.current("drain")[0],"seconds including equilibrium",perf_counter()-start,
          "bias profile",r.linear_profile()[0],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("parity","width","wire","cost","spectrum","spectrum-cost","transient","transient-cost"))
    p.add_argument("--saturation",action="store_true",
                   help="parity at 0.6 and 1.2 V drain with both mobility models instead of 50 mV")
    p.add_argument("--planes",type=int,default=9,help="transverse planes in the active silicon of the isolated device")
    p.add_argument("--temperature",type=float,nargs="+")
    p.add_argument("--compare-curves",nargs=2,metavar=("CPU_CSV","DEVICE_CSV"),help="compare two saved wire transfers at 1e-8 relative above 1e-30 A")
    p.add_argument("--curve",help="write the wire transfer points to CSV")
    p.add_argument("--device",default="auto",help="volume solver device (auto, cpu, cuda:N or vulkan:N)")
    p.add_argument("--kernel-timing",choices=("timestamp","isolated"),
                   help="record volume dispatch times, operand bytes and waits on the selected Vulkan adapter")
    p.add_argument("--target",type=int,default=10000)
    p.add_argument("--spacing-nm",type=float,nargs="+",help="wire spacings in nm for the cost sweeps")
    p.add_argument("--largest-gib",type=float,help="size the cost wire to the device solver buffer budget")
    p.add_argument("--patch-size",type=int,default=8,help="spatial nodes per axis in a GMRES patch")
    p.add_argument("--solver",choices=("auto","lu","gmres"),default="auto")
    a=p.parse_args()
    if a.kernel_timing:
        if not a.device.startswith("vulkan"): p.error("--kernel-timing requires an explicit Vulkan adapter")
        os.environ["ELECTRONSIM_VOLUME_TIMESTAMPS"]="1" if a.kernel_timing=="timestamp" else "isolated"
    if a.compare_curves:
        if a.case!="wire": p.error("--compare-curves requires wire")
        compare_curves(*a.compare_curves)
    elif a.case=="parity" and a.saturation:
        for polarity in "np":
            for mobility in ("constant","surface"):
                parity(polarity,.6,5,drains=(.6,1.2),gates=(.4,.8,1.2),mobility=mobility,backend=a.device)
    elif a.case=="parity":
        parity("n",1.,3,backend=a.device)
        parity("p",.37,4,backend=a.device)
    elif a.case=="spectrum":
        for t in a.temperature or [300.,77.,4.2]:
            for polarity in "np":
                spectrum_parity(t,polarity,a.device)
        coarse=wire_spectrum(1.5,a.device)
        fine=wire_spectrum(.75,a.device)
        np.testing.assert_allclose(coarse,fine,rtol=.05,atol=0.,equal_nan=False)
        print("wire maximum relative white PSD change",float(np.max(abs(coarse/fine-1))))
    elif a.case=="transient":
        transient_parity()
        transient_wire_checks(a.device)
    elif a.case=="transient-cost":
        for spacing in a.spacing_nm or [3.,1.5,1.,.75]:
            wire_pulse(spacing,a.device,a.solver)
    elif a.case=="spectrum-cost":
        for spacing in a.spacing_nm or [3.,1.5,.75,.5]:
            wire_spectrum(spacing,a.device)
    elif a.case=="width":
        narrow(a.planes,a.temperature or [300.,4.2],a.solver,a.device)
    elif a.case=="cost":
        cost(a.target,a.solver,a.device,a.patch_size,a.largest_gib)
    else:
        wire(a.temperature or [300.,4.2,.1],a.curve,a.device)
