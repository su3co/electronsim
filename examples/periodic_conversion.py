"""Folded sampler noise and mixer conversion measured about a driven orbit."""
import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from electronsim import Circuit

K = 1.380649e-23
CARDS = Path(__file__).resolve().parent/"data/sg13-cryo"


def sampler(temp, bands=None, steps=512, points=600, phase=None):
    cap = 1e-9
    clock = 1e8
    c = Circuit(f""".temp {temp-273.15}
Vin in 0 ac 1
Vlo lo 0 pulse(0 1 0 50p 50p 4.95n 10n)
S1 in out lo 0 sw
.model sw sw(ron=1k roff=1e12 vt=.5 vh=0)
C1 out 0 {cap}
.pss auto steps={steps}""")
    # The sampled spectrum folds the full variance into the first Nyquist band.
    # Continuous-time voltage also has a small tail beyond that band.
    r = (c.pnoise("out","vin","dec",points,1.,clock/2,bands) if phase is None else
         c.sampled_noise("out",phase,"dec",points,1.,clock/2))
    variance = np.trapezoid(r["onoise"],r.frequency)
    return variance, variance/(K*temp/cap)


def ideal():
    c = Circuit("""Vrf rf 0 ac 1
Vlo lo 0 pulse(-1 1 0 5p 5p 495p 1n)
Bmix out 0 v=v(rf)*v(lo)
.pss auto steps=1024""")
    gain = abs(c.pac("vrf","lin",1,1.01e9,1.01e9,3)["v(out)@-1"][0])
    print("ideal conversion",gain,"relative error",gain/(2/np.pi)-1)


def mixer(temp,model,steps):
    if not os.environ.get("IHP_PDK"):
        print("Skipped: set IHP_PDK to the SG13G2 kit directory.")
        raise SystemExit
    pdk = Path(os.environ["IHP_PDK"]).resolve()
    models = f'.include "{CARDS}/sg13_lv.spice"' if model=="card" else f'.lib "{pdk}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt'
    osdi = [] if model=="card" else [pdk/"libs.tech/ngspice/osdi/psp103.osdi"]
    net = f"""{models}
.temp {temp-273.15}
Vp p 0 pulse(0 1.2 0 20p 20p 480p 1n)
Vn n 0 pulse(1.2 0 0 20p 20p 480p 1n)
Vrf rf 0 ac 1
Vcm cm 0 0.3
Ep ep cm rf 0 0.5
En en cm rf 0 -0.5
Rp ep a 50
Rn en b 50
X1 a p y 0 sg13_lv_nmos w=10u l=.13u
X2 b n y 0 sg13_lv_nmos w=10u l=.13u
X3 a n z 0 sg13_lv_nmos w=10u l=.13u
X4 b p z 0 sg13_lv_nmos w=10u l=.13u
Rl y z 1k
C1 y 0 100f
C2 z 0 100f
.pss auto steps={steps}"""
    return net,osdi


def passive(temp,model):
    net,osdi=mixer(temp,model,2048)
    c = Circuit(net,osdi=osdi)
    f = 1.05e9
    def gain(r):
        return r["v(y)@-1"][0]-r["v(z)@-1"][0]
    bands = 15
    start = perf_counter()
    ac = gain(c.pac("vrf","lin",1,f,f,bands))
    ac_seconds = perf_counter()-start
    start = perf_counter()
    noise = c.pnoise("y","vrf","lin",1,f,f,output_band=-1,reference="z")
    # Opposite RF drives cancel the LO feedthrough before projection onto the IF.
    # Use two complete common periods of the LO and RF.
    noise_seconds = perf_counter()-start
    start = perf_counter()
    amplitude = 1e-4
    traces=[]
    ts=np.linspace(20e-9,60e-9,40960,endpoint=False)
    for sign in (1,-1):
        bench=Circuit(net.replace("Vrf rf 0 ac 1",f"Vrf rf 0 sin(0 {sign*amplitude} {f})"),osdi=osdi)
        tr=bench.tran(1e-12,60e-9,tstart=19.99e-9,tmax=1e-12)
        traces.append(np.interp(ts,tr.time,tr["v(y)"]-tr["v(z)"]))
    measured=abs(np.mean((traces[0]-traces[1])*np.exp(-2j*np.pi*50e6*ts))/amplitude)
    transient_seconds = perf_counter()-start
    fine_circuit=Circuit(mixer(temp,model,8192)[0],osdi=osdi)
    fine=fine_circuit.pnoise(
        "y","vrf","lin",1,f,f,output_band=-1,reference="z")
    def compare(first,second):
        changes=[(abs(second[n][0]/first[n][0]-1) if first[n][0] else float(second[n][0]!=0),n)
                 for n in first.names if n.startswith("onoise(")]
        return max(changes)
    change,name=compare(noise,fine)
    print(model,temp,"conversion",abs(ac),"transient",measured,"error dB",20*np.log10(abs(ac)/measured),
          "seconds PAC, PNoise, two transients",ac_seconds,noise_seconds,transient_seconds)
    print("2048 to 8192 steps, largest fractional contribution change",change,name)
    if model=="card":
        for count in [63,127]:
            fourier=fine_circuit.pnoise("y","vrf","lin",1,f,f,count,output_band=-1,reference="z")
            print(count,"sidebands on the same 8192-step orbit versus time adjoint",compare(fine,fourier))
    if change<.01:
        print("SSB NF dB",10*np.log10(fine["inoise"][0]/(4*K*temp*100)),
              "induced gate noise V²/Hz",sum(fine[n][0] for n in fine.names if ":igig)" in n))
    else:
        print("Noise figure unresolved at this mesh")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("sampler","ideal","passive"))
    args=p.parse_args()
    if args.case=="sampler":
        for temp in (300,77,4.2):
            for steps in (64,128,256,512,1024):
                for phase in [None,31/32]:
                    print(temp,steps,"phase",phase,*sampler(temp,steps=steps,phase=phase),flush=True)
    elif args.case=="ideal":
        ideal()
    else:
        for temp,model in ((300,"psp"),(300,"card"),(4.2,"card")):
            passive(temp,model)
