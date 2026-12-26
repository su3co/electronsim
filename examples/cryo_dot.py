"""Silicon dot benchmarks. Run with --help for the available benchmarks."""
import argparse
import itertools
import math
import os
import time

import numpy as np

from electronsim import device

# hbar²/(2m_e), in eV cm².
KINETIC = 3.80998211e-16
MASSES = np.array([.19, .916, .24])


def harmonic(n, coupled=False):
    quanta = np.array([.003, .00387, .00483])
    lengths = np.sqrt(2*KINETIC/(MASSES*quanta))
    scaled = np.linspace(-4.5, 4.5, n)
    axes = [scaled*length for length in lengths]
    x, y, z = scaled[None,None,:], scaled[None,:,None], scaled[:,None,None]
    band = (quanta[0]*x*x + quanta[1]*y*y + quanta[2]*z*z)/2
    if coupled:
        band += .0004*x*z + .0002*x*y
    start = time.perf_counter()
    r = device.confined_states(axes, band, masses=MASSES, states=6)
    seconds = time.perf_counter()-start
    frequencies = quanta
    if coupled:
        springs = np.diag(quanta)
        springs[0,2] = springs[2,0] = .0004
        springs[0,1] = springs[1,0] = .0002
        scale = np.diag(np.sqrt(quanta))
        frequencies = np.sqrt(np.linalg.eigvalsh(scale @ springs @ scale))
    ideal = sorted(sum(frequencies*(np.array(v)+.5)) for v in itertools.product(range(6), repeat=3))[:6]
    levels = r.levels()[0]
    error = np.max(abs(levels/ideal-1))
    print(f"{n=} interior={(n-2)**3} states=6 seconds={seconds:.4f} levels_meV={levels*1000}", flush=True)
    print(f"harmonic max relative error {error:.7g}")
    return error


def double_well():
    # In the centre barrier the even and odd solutions are cosh and sinh.
    # Propagate their logarithmic derivative across one well, then match
    # the derivative -kappa of the decaying exterior solution.
    a, width, barrier = 2.5e-7, 7.5e-7, .04
    kinetic = KINETIC/MASSES[0]

    def matching(e, odd):
        k, decay = math.sqrt(e/kinetic), math.sqrt((barrier-e)/kinetic)
        t = math.tanh(decay*a)
        slope = decay/t if odd else decay*t
        return (slope+decay)*math.cos(k*width)+(decay*slope/k-k)*math.sin(k*width)

    def root(odd):
        lo, hi = 0., min(barrier, math.pi**2*kinetic/width**2)
        for _ in range(60):
            mid = (lo+hi)/2
            if matching(mid, odd) > 0:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    x = np.linspace(-45e-7, 45e-7, 361)
    # Interfaces fall on grid points. Integrate each potential step over its box.
    h = x[1]-x[0]
    overlap = sum(np.maximum(0., np.minimum(x+h/2, right)-np.maximum(x-h/2, left))
                  for left, right in [(-a-width,-a), (a,a+width)])
    well = barrier*(1-overlap/h)
    s = np.linspace(-4.5, 4.5, 17)
    axes = [x] + [s*math.sqrt(2*KINETIC/(mass*q)) for mass,q in zip(MASSES[1:], [.012,.015])]
    band = well[None,None,:]+.006*s[None,:,None]**2+.0075*s[:,None,None]**2
    levels = device.confined_states(axes, band, states=2, masses=MASSES).levels()[0]
    even, odd = root(False), root(True)
    split = levels[1]-levels[0]
    print(f"exact even/odd {even*1000:.7f} {odd*1000:.7f} meV; splitting {split*1000:.7f} vs {(odd-even)*1000:.7f} meV")
    error = abs(split/(odd-even)-1)
    assert error < .02, error
    return error


def barrier_sweep(**mesh):
    volts = np.array([.08, .055, .03, 0., -.035, -.07])
    bias = dict(left=.19, right=.19, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07)
    r = device.quantum_dot(4.2, [dict(bias, barrier=v) for v in volts], double=True, **mesh)
    coupling = r.tunnel_couplings()*1000
    slope, intercept = np.polyfit(volts, np.log(coupling), 1)
    fit = slope*volts+intercept
    r2 = 1-np.sum((fit-np.log(coupling))**2)/np.sum((np.log(coupling)-np.log(coupling).mean())**2)
    print("barrier (V)    t (meV)")
    for v,t in zip(volts,coupling):
        print(f"{v:9.3f}    {t:.8g}")
    error = abs(r.lever_arms().sum(axis=-1)-1).max()
    print(f"log slope {slope:.5f} /V, R² {r2:.7f}, span {np.log10(coupling[0]/coupling[-1]):.5f} decades, lever sum error {error:.3g}")
    assert np.all(np.diff(coupling)<0) and coupling[0]/coupling[-1]>100 and r2>.99 and error<1e-10
    return volts,coupling


def barrier_refinement():
    rows = []
    for scale in (2,3,4):
        volts,coupling = barrier_sweep(spacing=7e-7,vertical_spacing=5e-7,edge_refinement=scale,states=2)
        rows.append(coupling*1000)
    coarse,medium,fine = rows
    # h is proportional to 1/scale along every coordinate. Print both
    # extrapolations so departure from the assumed h² law is visible.
    first = medium+(medium-coarse)/((3/2)**2-1)
    last = fine+(fine-medium)/((4/3)**2-1)
    difference = np.abs(medium/fine-1)
    print("barrier V    t2, t3, t4 (µeV)    Richardson 2/3, 3/4 (µeV)    |t3/t4-1|")
    for row in zip(volts,coarse,medium,fine,first,last,difference):
        print(" ".join(f"{v:.8g}" for v in row))
    assert np.max(difference) < .05, difference


def gate_patch(name, x=None, width=None, metal=0.):
    nm = 1e-7
    return dict(name=name, x=None if x is None else [v*nm for v in x],
                z=None if width is None else [-width*nm/2, width*nm/2], metal_thickness=metal*nm)


def oxide_coat(layer, metal, thickness):
    """Restrict the intergate oxide to the tops and sides of the lower fingers."""
    layer.pop("material")
    layer["permittivity"] = 1.
    regions = []
    for patch in metal:
        region = dict(permittivity=9.)
        for axis in ("x","z"):
            if patch[axis] is not None:
                region[axis] = [patch[axis][0]-thickness,patch[axis][1]+thickness]
        regions.append(region)
    layer["dielectric_regions"] = regions


def angus_structure(*, local_oxide=True, metal=15., bridge=False):
    # Angus Fig. 4b. The native oxide coats the barrier, so the top
    # gate descends to the gate oxide between and beyond the fingers.
    nm = 1e-7
    base = [gate_patch("barrier_left", [-42.5,-17.5], metal=metal),
            gate_patch("barrier_right", [17.5,42.5], metal=metal)]
    for span in [(-62.5,-45.5), (-14.5,14.5), (45.5,62.5)]:
        if not bridge:
            base.append(gate_patch("plunger", span, 65, metal=metal+3))
    layers = [dict(thickness=5*nm, material="sio2", gates=base),
              dict(thickness=(metal+3)*nm, material="al2o3", gates=[gate_patch("plunger", width=65)])]
    if local_oxide:
        oxide_coat(layers[1], base[:2], 3*nm)
    return dict(plunger_length=35*nm, gate_width=65*nm, gap=0., barrier_length=25*nm,
        depth=24*nm, margin=12*nm, lead_length=20*nm, spacing=4*nm, vertical_spacing=1.5*nm,
        gate_layers=layers, reservoir="sheet", island=dict(electrons=30))


def print_capacitances(result, *, island=False):
    caps = result.dot_capacitances(island=island)[0]*1e18
    print("Contact capacitances (aF)", " ".join(f"{c}={v:.5f}" for c,v in zip(result.contacts,caps)),
          f"sum={caps.sum():.5f} substrate=0 (insulating boundary)")


def angus_dot(states,voltages, **structure):
    options = dict(angus_structure(), states=states)
    options.update(structure)
    r = device.quantum_dot(.1, [dict(plunger=v, barrier_left=.43, barrier_right=.37) for v in voltages], **options)
    print(f"Angus N=30 {states=} {r.grid} total_eV={r.island_total_energies()[0]} "
          f"addition={1000*r.addition_energies()[0]:.5f} meV, alpha={r.island_lever_arms('plunger')[0]:.6f}, "
          f"empty U={1000*r.charging_energies()[0,0,0]:.5f} meV. Measured 2–4 meV, 0.30.", flush=True)

    print_capacitances(r, island=True)
    if len(voltages) == 3:
        alpha = r.island_lever_arms("plunger", between=(1,2))
        print(f"Angus full plunger derivative {alpha:.6f}", flush=True)
    if "energy_bounds" in r.points[0]["island"]:
        print("Full-grid energy bounds (µeV)",1e6*r.island_energy_bounds()[0])
    return r


def lim_structure(*, local_oxide=True, metal=15., draped=True):
    nm = 1e-7
    # Lim et al., Nanotechnology 22, 335704. The three electrodes
    # overlap vertically. The plunger reaches the gate oxide in the gap.
    base = [gate_patch("barrier_left", [-45,-15], metal=metal), gate_patch("barrier_right",[15,45],metal=metal),
            gate_patch("plunger",[-10,10],60,metal=metal+25),
            gate_patch("lead_left",[-65,-50],60,metal=metal+5),gate_patch("lead_right",[50,65],60,metal=metal+5)]
    leads = [gate_patch("lead_left",[-65,-30],60,metal=15),gate_patch("lead_right",[30,65],60,metal=15)]
    if draped:
        # Fig. 1b places P directly above the inner shoulders of B1 and B2.
        leads.append(gate_patch("plunger",[-25,25],60,metal=20))
    layers = [dict(thickness=10*nm, material="sio2", gates=base),
              dict(thickness=(metal+5)*nm, material="al2o3", gates=leads),
              dict(thickness=20*nm, material="al2o3", gates=[gate_patch("plunger",[-40,40],60)])]
    if local_oxide:
        oxide_coat(layers[1],base[:2],5*nm)
        # The leads reach the simulation boundary. Clip the coat to the domain.
        oxide_coat(layers[2], leads[:2],5*nm)
        for r in layers[2]["dielectric_regions"]:
            r["x"] = [max(-65*nm,r["x"][0]),min(65*nm,r["x"][1])]
    return dict(reservoir="sheet", plunger_length=30*nm, gate_width=60*nm,
            barrier_length=30*nm, lead_length=20*nm, gap=0., gate_layers=layers, states=3,
            depth=24*nm, margin=12*nm, spacing=3*nm, vertical_spacing=1.5*nm)


def lim_dot(**structure):
    options = lim_structure()
    options.update(structure)
    r = device.quantum_dot(.1, [dict(plunger=1.18, barrier_left=.78, barrier_right=.74,
        lead_left=2.45, lead_right=2.45)], **options)
    u = 1000*r.charging_energies()[0,0,0]
    # At B=0 electrons 1 and 2 share the lowest valley-orbit state.
    # Electron 3 occupies the next valley-orbit state, 0.10 meV higher.
    print(f"Lim {r.grid} Eadd(2)={u:.5f}, Eadd(3)={u+.10:.5f} meV "
          f"alpha={r.lever_arms('plunger')[0,0]:.6f}, lateral orbital gap={1000*np.diff(r.levels()[0])[0]:.5f} meV. "
          "Fig. 1c tips approximately 8–11 and 4–6 meV, Fig. 2b plunger lever arm about 0.13.")
    print_capacitances(r)
    if "island" in options:
        n = options["island"]["electrons"]
        # In this Si device spins pair in each valley at B=0.
        gap = .10 if n == 2 else 0.
        print(f"Lim relaxed μ{n+1}−μ{n}={1000*r.addition_energies()[0]+gap:.5f} meV "
              f"including valley contribution {gap:.2f} meV, α={r.island_lever_arms('plunger')[0]:.6f}")
        print_capacitances(r,island=True)
    return r


def capacitance_control(case, states):
    """Repeat a single change from the original full-slab reservoir model."""
    for name in ("Angus","Lim"):
        local = case in ("coat","matched-grid","corrected")
        height = 10. if case == "metal" else 15.
        if name == "Angus":
            spec = angus_structure(local_oxide=local,metal=height,bridge=case=="profile")
        else:
            spec = lim_structure(local_oxide=local,metal=height,draped=case in ("profile","corrected"))
        spec["reservoir"] = "bulk" if case in ("bulk","bulk-loaded") else "sheet"
        if case == "matched-grid":
            for layer in spec["gate_layers"][1:]:
                layer["permittivity"] = 9.
        if case in ("wall","reach"):
            x = spec["plunger_length"]/2+spec["barrier_length"]
            z = spec["gate_width"]/2+spec["margin"]
            spec["region"] = [[-x,x],[0,spec["depth"]],[-z,z]]
            if case == "wall":
                gap = (spec["plunger_length"]+spec["barrier_length"])/2
                spec["reservoir_gap"] = [-gap,gap]
        if case == "near":
            spec["reservoir_gap"] = [-spec["plunger_length"]/2,spec["plunger_length"]/2]
        if case in ("loaded","bulk-loaded"):
            spec["screening_load"] = 30 if name == "Angus" else 1
        r = angus_dot(states,[1.2],**spec) if name == "Angus" else lim_dot(**spec)
        if "screening_load" in spec:
            energy,alpha = r.screening_response()
            print("Frozen probe before and after loading (meV, plunger response)",
                  energy[0]*1000,alpha[0,:,r.contacts.index("plunger")])


def island_series():
    bias = dict(plunger=.17, barrier_left=.07, barrier_right=.07, lead_left=.19, lead_right=.19)
    for n in [16,8,4,2,1]:
        r = device.quantum_dot(.1,[bias],states=12,island=dict(electrons=n))
        print(f"N={n:2} E(N-1,N,N+1)={r.island_total_energies()[0]} eV "
              f"addition={1000*r.addition_energies()[0]:.6f} meV U={1000*r.charging_energies()[0,0,0]:.6f} meV "
              f"plunger alpha={r.island_lever_arms('plunger')[0]:.6f}", flush=True)


def stability():
    """Locate three-region junctions on the sampled plunger plane."""
    b = dict(left=.19, right=.19, barrier=.055, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07)
    r = device.quantum_dot(4.2, [b], double=True)
    a = np.column_stack([r.lever_arms(g)[0] for g in ("left","right")])
    u = r.charging_energies()[0]
    offset = np.array([b["left"],b["right"]])+np.linalg.solve(a,r.points[0]["site_energies"])
    pair = np.linalg.solve(a,[u[0,1],u[0,1]])
    period = np.linalg.solve(a,u[:,0])
    expected = np.array([offset, offset+pair, offset+period])
    low, high = expected.min(axis=0)-.003, expected.max(axis=0)+.003
    left, right = [np.linspace(lo,hi,501) for lo,hi in zip(low,high)]
    q = device.stability_diagram(r,left,right)
    labels = 3*q[:,:,0]+q[:,:,1]
    corners = np.stack([labels[:-1,:-1], labels[:-1,1:], labels[1:,:-1], labels[1:,1:]])
    found = []
    for triple in [(0,1,3),(1,3,4),(3,4,6)]:
        mask = np.logical_and.reduce([(corners==label).any(axis=0) for label in triple])
        rows,cols = np.where(mask)
        assert rows.size, f"missing triple point {triple}"
        found.append(np.array([(left[cols]+left[cols+1]).mean(),(right[rows]+right[rows+1]).mean()])/2)
    for name,delta,ideal in [("pair",found[1]-found[0],pair),("period",found[2]-found[0],period)]:
        print(f"triple {name}: sampled {delta*1000} mV, analytic {ideal*1000} mV")
        assert np.all(abs(delta-ideal)<=2*np.array([left[1]-left[0],right[1]-right[0]]))
    return q


def transport_limits():
    """Beenakker, Phys. Rev. B 44, 1646, Eqs. (6.3)–(6.8)."""
    q = 1.602176634e-19
    temp = 4.2
    kt = 8.617333262e-5*temp
    rates = (1e6,2e6)
    prefactor = q*(np.prod(rates)/sum(rates))/kt
    u = 50*kt
    x = np.array([-4.,-2.,-1.,0.,np.log(2.)/2,1.,2.,4.])
    def measure(levels, gate, g=1):
        return device.sequential_tunnelling(levels,u,temp,gate,[0.],rates=rates,degeneracy=g)["conductance"][0]
    quantum = measure([0.,40*kt],-x*kt)
    spin = measure([0.],-x*kt,2)
    mirrored = measure([0.],u+x*kt,2)
    for name, measured, exact in [
        ("resolved",quantum,prefactor/(4*np.cosh(x/2)**2)),
        ("twofold",spin,prefactor/(1.5+np.exp(-x)+.5*np.exp(x))),
        ("second twofold",mirrored,prefactor/(1.5+np.exp(-x)+.5*np.exp(x)))]:
        error = max(abs(measured/exact-1))
        print(f"{name} maximum relative line-shape / height error {error:.3g}")
        assert error<2e-7
    # Locate the extrema separately from evaluating the analytic peak shape.
    eps = np.linspace(-.6,.6,301)
    for center,sign in [(0.,1),(u,-1)]:
        peak = eps[np.argmax(measure([0.],center-kt*eps,2))]
        print(f"measured peak shift {peak:.4f} kT; exact {sign*np.log(2.)/2:.6f} kT")
        assert abs(peak-sign*np.log(2.)/2)<.0021
    classical_shape = np.divide(x,np.sinh(x),out=np.ones_like(x),where=x!=0)
    for n,spacing in [(201,.12),(401,.08),(641,.05)]:
        levels = (np.arange(n)-n//2)*spacing*kt
        classical = measure(levels,(n//2)*u-x*kt)
        height = prefactor/(2*spacing)
        error = max(abs(classical/(height*classical_shape)-1))
        print(f"classical delta/kT={spacing:g}, peak {classical[x==0][0]:.8g} S vs {height:.8g} S, worst relative error {error:.6g}")
    assert error<.01


def diamond_height():
    bias = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)
    r = device.quantum_dot(.1,[bias])
    e0,e1 = r.levels()[0,:2]
    u = r.charging_energies()[0,0,0]
    ap,ad = (r.lever_arms(c)[0,0] for c in ("plunger","drain"))
    for copies,expected in [(2,u),(1,u+e1-e0)]:
        # Scan the gate interval around the tip of the N=1 diamond. At
        # its last blocked row some gate still suppresses the current.
        tip = bias["plunger"]+(e0+(1-ad)*expected)/ap
        gate = np.linspace(tip-.10*expected/ap,tip+.10*expected/ap,121)
        drain = np.linspace(.98*expected,1.02*expected,81)
        out = device.diamonds(r,gate,drain,rates=(1e6,1e6),degeneracy=copies)
        floor = out["current"].min(axis=1)
        threshold = .05*1.602176634e-19*1e6
        conducting = np.where(floor>threshold)[0]
        assert conducting.size and conducting[0]>0
        j = conducting[0]
        height = np.interp(threshold,floor[j-1:j+1],drain[j-1:j+1])
        print(f"N=1 diamond ({copies} copies) {height*1000:.6g} mV; addition energy {expected*1000:.6g} meV")
        assert abs(height/expected-1)<.01


def spin_spectrum():
    # Thermal conductance peaks resolve the ordered spin-valley sublevels.
    b = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)
    r = device.quantum_dot(.1,[b],states=1)
    u, ag = r.charging_energies()[0,0,0], r.lever_arms("plunger")[0,0]
    g, field, valley = 1.8, 2., .00035
    z = g*5.7883818e-5*field
    offsets = np.sort([-.5*z,.5*z,valley-.5*z,valley+.5*z])
    kt = 8.617333262e-5*r.temperature
    for n,offset in enumerate(offsets):
        predicted = r.levels()[0,0]+n*u+offset
        energies = predicted+np.linspace(-2*kt,2*kt,101)
        gates = b["plunger"]+energies/ag
        curve = device.diamonds(r,gates,[0],rates=(1e6,1e6),magnetic_field=field,g_factor=g,valley_splitting=valley)
        peak = energies[np.argmax(curve["conductance"][0])]
        print(f"N={n+1} measured peak {1000*peak:.6f} meV vs {1000*predicted:.6f} meV")
        assert abs(peak-predicted)<.05*kt


def yang_markers():
    # Yang et al., Nat. Commun. 4, 2069 (2013), Fig. 4c. Coordinates
    # are the centres of the markers in the 1600-pixel-high arXiv page.
    px = np.array([489,518,544,568,595,619,631,643,657,674,695,720,743,766])
    py = np.array([593,567,550,531,512,493,482,473,460,443,423,410,391,354])
    field = 27.+(px-520)*3/(775-520)      # MV/m, authors' TCAD axis
    measured = .4+(552-py)*.4/(552-335)   # meV, measured left axis
    gate = 1.4+(px-487)*.6/(744-487)
    return gate,measured,field


def valley_sweep():
    gate,measured,field = yang_markers()
    # Flat triangular inversion layer with the reported ~8 meV lateral
    # shell spacing. For a uniform vertical field lateral shape factors out.
    lateral = np.linspace(-30.,30.,11)*1e-7
    depth = np.linspace(0.,16.,161)*1e-7
    planar = .008**2*(lateral[:,None]**2+lateral**2)/(4*KINETIC/.19)
    calculated = []
    print("Plunger (V)   |F| (MV/m)   calculated / measured (meV)")
    for v,f,obs in zip(gate,field,measured):
        band = planar[:,None,:]+f*1e4*depth[None,:,None]
        r = device.confined_states((lateral,depth,lateral),band,states=1,interface_valleys=True)
        calculated.append(1000*r.valley_splittings()[0,0])
        print(f"{v:.3f}  {f:.3f}  {calculated[-1]:.5f}  {obs:.3f}")
    for axis,unit in [(field,"meV/(MV/m)"),(gate,"meV/V")]:
        print(f"Slopes ({unit}): calculated {np.polyfit(axis,calculated,1)[0]:.5f}, "
              f"measured markers {np.polyfit(axis,measured,1)[0]:.5f}")
    print("Published measured gate slope 0.640 meV/V. No fitted offset.")


def print_transition(n,v,point,upper_shift=0.,*,initial=None):
    """Addition, capacitance split and two independent plunger roots."""
    r = point(v) if initial is None else initial
    mus = np.diff(r.island_total_energies()[0])
    mus[1] += upper_shift
    alpha = r.island_lever_arms("plunger")[0]
    print(f"N={n} at {v:.6f} V: μ in meV {1000*mus}, addition {1000*np.diff(mus)[0]:.6f} meV, "
          f"projected plunger response {alpha:.6f}",flush=True)
    print_capacitances(r,island=True)
    peaks = []
    for i,mu in enumerate(mus):
        # Use the tangent only as an initial guess. The peak itself is
        # determined by independently solved energies at its own voltage.
        trial,error,lever = v,mu,alpha
        for _ in range(12):
            if abs(error)<8e-6:
                break
            previous,old_error = trial,error
            trial += error/lever
            now = point(trial)
            error = np.diff(now.island_total_energies()[0])[i]
            if i==1:
                error += upper_shift
            lever = (old_error-error)/(trial-previous)
        else:
            raise RuntimeError("Coulomb peak did not converge")
        peaks.append(trial)
    print(f"Peaks {peaks[0]:.6f} and {peaks[1]:.6f} V, spacing {1000*(peaks[1]-peaks[0]):.4f} mV",flush=True)


def occupied_diamond(n,initial,point):
    """Find the sector whose two relaxed chemical potentials enclose zero."""
    r=initial
    visited=set()
    while n not in visited:
        lo,hi=np.diff(r.island_total_energies()[0])
        if lo<=0.<=hi:
            return n,r
        if hi<=lo or n==1 and lo>0.:
            break
        visited.add(n)
        n=max(1,n+int(np.floor(-lo/(hi-lo))))
        if n not in visited:
            r=point(n)
    raise ValueError("no occupied Coulomb diamond found at this gate voltage")


def threshold_predictions(name, occupancy, offset_delta=0., offset=None):
    """Fit a single transition, then re-solve both sides of each diamond."""
    angus = name == "angus"
    opts = angus_structure() if angus else lim_structure()
    opts.pop("island",None)
    opts["states"] = max(3,occupancy//4+1) if angus else 3
    # Lim Fig. 1c. x=54 is 1 V, with 430 pixels per volt.
    first,second = (1+(x-54)/430 for x in [137,204])
    gate = 1.2 if angus else first
    fixed = dict(barrier_left=.43,barrier_right=.37) if angus else dict(
        barrier_left=.78,barrier_right=.74,lead_left=2.45,lead_right=2.45)
    if offset is None:
        offset = device.calibrate_dot_offset(.1,dict(fixed,plunger=gate),
            transition=occupancy+1 if angus else 1,
            bracket=(.40,.75) if angus else (.75,.92),**opts)
    print(f"{name} common offset {offset:.8f} V, perturbation {offset_delta:+.3f} V",flush=True)

    def point(n,v):
        return device.quantum_dot(.1,[dict(fixed,plunger=v)],flatband_offset=offset+offset_delta,
            **dict(opts,states=max(3,n//4+1)),island=dict(electrons=n,adaptive_basis=True))

    cases = [(occupancy,gate),(occupancy+4,1.24)] if angus else [(1,first),(2,second)]
    for n,v in cases:
        # Only the third electron in Lim enters the measured upper valley.
        initial=point(n,v)
        print_transition(n,v,lambda gate:point(n,gate),.0001 if not angus and n==2 else 0.,initial=initial)
        if angus and v==1.24 and offset_delta:
            # A work-function shift moves a labelled peak past several others.
            # Also compare the period at the fixed experimental gate.
            occupied,state=occupied_diamond(n,initial,lambda count:point(count,v))
            if occupied!=n:
                print(f"Diamond containing the experimental gate at {v} V",flush=True)
                print_transition(occupied,v,lambda gate:point(occupied,gate),initial=state)


def yang_structure(dy):
    # Fig. 1a,c and Supplementary Fig. S2. The reduced footprint models B,
    # P and C2 in sequence; the C1 arms confine the two ends of P.
    nm = 1e-7
    pads = [gate_patch("plunger",[-12.5,12.5],30),
            gate_patch("b",[-39,-14]),gate_patch("c2",[14,39]),
            gate_patch("reservoir",[-57,-41]),gate_patch("sensor",[41,57])]
    for z1,z2 in [(-26,-16),(16,26)]:
        pads.append(dict(name="c1",x=[-13*nm,13*nm],z=[z1*nm,z2*nm]))
    return dict(gate_layers=[dict(material="sio2",thickness=8*nm,gates=pads)],
                plunger_length=25*nm,barrier_length=27.5*nm,lead_length=17*nm,
                gap=0.,gate_width=30*nm,margin=11*nm,depth=16*nm,
                spacing=4*nm,vertical_spacing=dy*nm,states=1,reservoir="sheet",
                interface_valleys=True)


def yang_threshold_sweep(dy=1., offset_delta=0., *, graded=True):
    opts = yang_structure(dy)
    if graded:
        # The flat-wall valley integral samples the first plane of silicon.
        opts["edge_refinement"] = 1
    tied = dict.fromkeys(["plunger","b","c1","c2","reservoir","sensor"],.625)
    offset = device.calibrate_dot_offset(.1,tied,transition=1,bracket=(.25,.75),**opts)
    def solve(bias,delta=0.):
        return device.quantum_dot(.1,[bias],flatband_offset=offset+delta,**opts)
    print(f"Yang all gates .625 V: offset {offset:.8f} V, μ1 {1000*solve(tied).levels()[0,0]:.6f} meV",flush=True)
    def first_diamond(v):
        return device.quantum_dot(.1,[dict(tied,plunger=v)],flatband_offset=offset+offset_delta,
            **dict(opts,states=3),island=dict(electrons=1,adaptive_basis=True))
    print_transition(1,.625,first_diamond)
    # The paper varies B and C1 to compensate P without publishing the
    # two waveforms. Tie their increments to follow the first transition.
    gate,measured,_ = yang_markers()
    gaps = []
    fields = []
    comp = .2
    for v,obs in zip(gate,measured):
        for _ in range(24):
            b = dict(plunger=v,b=comp,c1=comp,c2=.2,reservoir=2.4,sensor=1.3)
            r = solve(b,offset_delta)
            mu = r.levels()[0,0]
            if abs(mu)<.00001:
                break
            lever = sum(r.lever_arms(g)[0,0] for g in ("b","c1"))
            comp += np.clip(mu/lever,-.6,.6)
        else:
            raise RuntimeError(f"Yang compensation failed at {v} V, residual {mu} eV")
        x,y,z = r.axes
        j = np.flatnonzero(y==0.)[0]
        psi = r.potential()[0]
        field = (psi[:,j,:]-psi[:,j+1,:])/(y[j+1]-y[j])*1e-4
        # Marginal probability in x,z supplies the averaging area, including
        # the nonuniform control volumes in the hard-wall orbital solver.
        orbital = r.points[0]["orbitals"]
        prob = np.zeros_like(psi)
        prob.ravel()[orbital["nodes"]] = np.square(orbital["amplitudes"][0])*orbital["volumes"]
        fields.append(np.sum(field*prob.sum(axis=1)))
        gaps.append(1000*r.valley_splittings()[0,0])
        print(f"Vp {v:.5f} V, B/C1 {comp:.5f} V, μ1 {mu*1000:.5f} meV, "
              f"field {fields[-1]:.5f} MV/m, splitting {gaps[-1]:.5f} vs {obs:.5f} meV",flush=True)
    print(f"Calculated / digitized slopes {np.polyfit(gate,gaps,1)[0]:.6f} / "
          f"{np.polyfit(gate,measured,1)[0]:.6f} meV/V")


def exchange_sweep():
    b = dict(left=.19,right=.19,barrier=.055,lead_left=.16,lead_right=.16,barrier_left=.07,barrier_right=.07)
    r = device.quantum_dot(4.2,[b],double=True)
    u,t = r.charging_energies()[0],r.tunnel_couplings()[0]
    mutual = (u[1,0]+u[0,1])/2
    delta = np.linspace(-1.25,1.25,101)*(u[0,0]-mutual)
    j = r.exchange_energy(delta)
    # For the triplet minus singlet matrix, center the characteristic
    # cubic at the trace/3. Its largest real root is the spin gap.
    a,d = mutual-u[0,0]-delta,mutual-u[1,1]+delta
    center = (a+d)/3
    a,d = a-center,d-center
    k2 = 2*t*t
    scale = np.sqrt((a*a+center*center+d*d+4*k2)/6)
    det = -a*center*d-k2*(a+d)
    angle = np.arccos(np.clip(det/(2*scale**3),-1,1))/3
    exact = center+2*scale*np.cos(angle)
    print("detuning (meV)    J (µeV)")
    for i in (0,10,30,50,70,90,100):
        print(f"{delta[i]*1000:10.5f}    {j[i]*1e6:12.6g}")
    print(f"t={t*1e6:.6g} µeV, U_L/U_R/mutual={1000*u[0,0]:.6g}/{1000*u[1,1]:.6g}/{1000*mutual:.6g} meV, "
          f"worst closed-form difference {max(abs(j-exact)):.3g} eV")
    np.testing.assert_allclose(j,exact,rtol=1e-8,atol=1e-14)


def plot_maps(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, SymLogNorm

    double = device.quantum_dot(4.2, [dict(left=.19, right=.19, barrier=.055, lead_left=.16, lead_right=.16,
                                          barrier_left=.07, barrier_right=.07)], double=True)
    plunger = np.linspace(.115,.23,241)
    charge = device.stability_diagram(double,plunger,plunger)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    colors = ["#f2f1e7","#cee1d3","#a4c9bd","#d4e5ed","#b9d7e3","#87b9cd","#c8cbe5","#afaed6","#928ec5"]
    ax.pcolormesh(plunger,plunger,3*charge[...,0]+charge[...,1],cmap=ListedColormap(colors),vmin=-.5,vmax=8.5,shading="nearest")
    for l,r in itertools.product(range(3),repeat=2):
        row,col = np.where(np.all(charge==[l,r],axis=2))
        if len(row)>100:
            ax.text(plunger[col].mean(),plunger[row].mean(),f"({l}, {r})",ha="center",va="center",fontsize=9)
    ax.set(title="Double-dot ground state",xlabel="Left plunger (V)",ylabel="Right plunger (V)")
    single = device.quantum_dot(1.,[dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)])
    gate = np.linspace(.09,.32,241)
    drain = np.linspace(-.035,.035,161)
    out = device.diamonds(single,gate,drain,rates=(1e7,1e7))
    g = abs(out["conductance"])*1e9
    image = bx.pcolormesh(gate,drain*1000,g,cmap="magma",norm=SymLogNorm(.03,vmin=0,vmax=g.max()),shading="nearest")
    bx.set(title="Single-dot Coulomb diamonds",xlabel="Plunger (V)",ylabel="Drain bias (mV)")
    fig.colorbar(image,ax=bx,label="|dI/dV$_D$| (nS)")
    fig.savefig(path,dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["harmonic","rotated","splitting","cost","barrier","refinement","measured","capacitance","island","stability","transport","diamonds","spin","valley","threshold","yang-threshold","exchange","maps"])
    parser.add_argument("--mesh", type=int, nargs="+")
    parser.add_argument("--angus-states", type=int, help="initial Angus basis (8 for measured, 64 for capacitance controls)")
    parser.add_argument("--control", choices=["bulk","sheet","loaded","bulk-loaded","wall","reach","near","profile",
                        "metal","coat","matched-grid","corrected"], default="corrected", help="contact capacitance control")
    parser.add_argument("--output", default="cryo_dot.png", help="figure path for maps (requires matplotlib)")
    parser.add_argument("--dot", choices=["angus","lim"], default="angus", help="device for threshold predictions")
    parser.add_argument("--occupancy", type=int, choices=[25,30,35], default=30, help="Angus occupancy at 1.20 V")
    parser.add_argument("--flatband-offset", type=float, help="use a previously calibrated offset for threshold predictions (V)")
    parser.add_argument("--offset-delta", type=float, default=0., help="perturb the calibrated offset by this many volts")
    args = parser.parse_args()
    if args.case in ("harmonic","rotated"):
        coupled = args.case == "rotated"
        meshes = args.mesh or ([21,31,41] if coupled else [31,61,121])
        errors = [harmonic(n,coupled) for n in meshes]
        for i in range(1,len(meshes)):
            print("observed order", math.log(errors[i-1]/errors[i])/math.log((meshes[i]-1)/(meshes[i-1]-1)))
        if not args.mesh:
            assert errors[-1] < (.0064 if coupled else .001)
            assert all(1.9 < math.log(a/b)/math.log((j-1)/(i-1)) < 2.2
                       for a,b,i,j in zip(errors,errors[1:],meshes,meshes[1:]))
    elif args.case == "splitting":
        double_well()
    elif args.case == "maps":
        plot_maps(args.output)
    elif args.case == "spin":
        spin_spectrum()
    elif args.case == "threshold":
        threshold_predictions(args.dot,args.occupancy,args.offset_delta,args.flatband_offset)
    elif args.case == "yang-threshold":
        yang_threshold_sweep(offset_delta=args.offset_delta)
    elif args.case == "valley":
        valley_sweep()
    elif args.case == "exchange":
        exchange_sweep()
    elif args.case == "stability":
        stability()
    elif args.case == "diamonds":
        diamond_height()
    elif args.case == "transport":
        transport_limits()
    elif args.case == "refinement":
        barrier_refinement()
    elif args.case == "barrier":
        barrier_sweep()
    elif args.case == "island":
        island_series()
    elif args.case == "capacitance":
        capacitance_control(args.control,64 if args.angus_states is None else args.angus_states)
    elif args.case == "measured":
        angus_dot(8 if args.angus_states is None else args.angus_states,[1.2,1.1999,1.2001],island=dict(electrons=30,adaptive_basis=True))
        for count in [1,2]:
            lim_dot(states=4,island=dict(electrons=count,adaptive_basis=True))
    else:
        for n in args.mesh or [11, 17, 25]:
            load = os.getloadavg()[0] if hasattr(os, "getloadavg") else math.nan
            harmonic(n, coupled=True)
            print(f"one-minute load {load:g} -> {os.getloadavg()[0]:g}" if hasattr(os, "getloadavg") else "load unavailable")


if __name__ == "__main__":
    main()
