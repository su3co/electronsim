"""Nested-mesh diffusion noise against the uniform bar and long-channel limits."""
import argparse
import numpy as np
from electronsim import device

K=1.380649e-23
Q=1.602176634e-19
PHYSICS=dict(statistics="boltzmann",mobility_model="constant",electron_mobility=400.,
             incomplete_ionization=False,velocity_saturation=False,recombination=False)
CONTROLS=dict(frequencies=[1.],noise={})


def resistor(t,m):
    length=2.**-13
    doping=1e17
    dx=length/(8*m)
    bias=[0.,.002,.02,.1]
    r=device.stack(t,[dict(material="silicon",donors=doping,thickness=length,spacing=dx,max_spacing=dx)],
                   device.sweep("top",bias),physics=PHYSICS,controls=dict(CONTROLS,carriers="n"))
    g=Q*PHYSICS["electron_mobility"]*doping/length
    ratios=r.noise("top")[:,0].real/(4*K*t*g)
    print("resistor",t,"K mesh",r.grid,"V",bias,"S/(4kTG)",ratios.tolist(),flush=True)
    return np.max(abs(ratios-1))<.01


def transistor(t,m):
    # Accumulated-width conductance at zero Vds and saturated diffusion
    # noise at the same gate. The 2 um channel suppresses end effects.
    # Around cold pinch-off a failed large Newton/Gummel solve costs much
    # more than two shorter drain steps. Keep the potential tolerance and
    # give continuation a chance to halve an unsuccessful step earlier.
    controls=dict(CONTROLS)
    if t<10.:
        controls.update(max_step=.0125,max_iterations=48,newton_iterations=8)
    r=device.mosfet(t,[dict(gate=.9),dict(drain=.8)],gate_length=2e-4,mesh_divisions=m,
                    physics=PHYSICS,controls=controls)
    gd0,gds=r.admittance("drain")[:,0].real
    gamma=r.noise("drain")[1,0].real/(4*K*t*gd0)
    print("transistor",t,"K mesh",r.grid,"gd0 S",gd0,"gds/gd0",gds/gd0,"gamma",gamma,flush=True)
    return abs(gamma/(2/3)-1)<.1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("resistor","transistor"))
    p.add_argument("--temperature",type=float,nargs="+",default=[300.,4.2])
    p.add_argument("--divisions",type=int,nargs="+",default=[1,2,4])
    a=p.parse_args()
    run=resistor if a.case=="resistor" else transistor
    passed=[run(t,m) for t in a.temperature for m in a.divisions]
    raise SystemExit(int(not all(passed)))
