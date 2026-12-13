"""Cold CMOS circuits using the extracted 250 nm bulk cards.

Run with python examples/cryo_inverter.py. Voltages are in V, temperature
in K, frequency in Hz, energy in J and noise spectra per Hz.
"""
from pathlib import Path

import numpy as np
from electronsim import Circuit

CARDS = Path(__file__).resolve().parent/"data/cryo-ekv"
VDD = .8


def circuit(t, body):
    return Circuit(f""".temp {t-273.15:.15g}
.model nch cryoekv file="bulk-n.json"
.model pch cryoekv file="bulk-p.json"
Vdd supply 0 {VDD}
{body}
""", base_dir=CARDS)


def stage(k, gate, drain):
    return f"Mn{k} {drain} {gate} 0 0 nch\nMp{k} {drain} {gate} supply supply pch\n"


def inverter(t):
    body = stage(0,"in","out")
    ckt = circuit(t,body+"Vin in 0 0")
    dc = ckt.dc("vin",0,VDD,.001)
    # Resolve the crossing even when the cold transfer changes by most
    # of the supply voltage in one step of the displayed sweep.
    x,y = dc.sweep,dc["v(out)"]
    j = np.flatnonzero(y <= x)[0]
    lo,hi = x[j-1],x[j]
    for _ in range(25):
        vm = (lo+hi)/2
        bias = circuit(t,body+f"Vin in 0 {vm} ac 1")
        op = bias.op()
        if op["v(out)"] > vm:
            lo = vm
        else:
            hi = vm
    # At a rail the on-state voltage drop can be smaller than one ulp
    # of VDD. Read the current of the off device, which sees the full VDD.
    low = ckt.op().meta["devices"]["mn0"]
    high = circuit(t,body+f"Vin in 0 {VDD}").op().meta["devices"]["mp0"]
    return dict(dc=dc, vm=vm, gain=bias.tf("out","vin")["gain"],
                static_at_switch=-op["i(vdd)"], static_low=abs(low["id"]), static_high=abs(high["id"]),
                log10_static_low=low["ln_abs_id"]/np.log(10), log10_static_high=high["ln_abs_id"]/np.log(10))


def ring(t):
    body = "".join(stage(k,f"n{(k-1)%5}",f"n{k}")+f"C{k} n{k} 0 5f\n" for k in range(5))
    # The specified initial charge breaks the symmetry of the DC solution.
    tr = circuit(t,body+".ic v(supply)=.8 v(n0)=.8 v(n2)=.8").tran(2e-12,5e-9,uic=True)
    time,signal = tr.time,tr["v(n0)"]
    i = np.flatnonzero((signal[:-1]<VDD/2) & (signal[1:]>=VDD/2))
    crossings = time[i]+(time[i+1]-time[i])*(VDD/2-signal[i])/(signal[i+1]-signal[i])
    if len(crossings)<4:
        raise RuntimeError("ring produced fewer than four complete rising crossings")
    # Use complete settled periods with interpolated power at both ends.
    a,b = crossings[-4],crossings[-1]
    samples = np.r_[a,time[(time>a)&(time<b)],b]
    power = np.interp(samples,time,-VDD*tr["i(vdd)"])
    energy = np.sum(np.diff(samples)*(power[:-1]+power[1:])/2)
    return dict(frequency=3/(b-a),energy=energy/(3*2*5))


def analog(t):
    mirror = circuit(t,"""Iref 0 ref dc 10u ac 1
Mref ref ref 0 0 nch
Mout out ref 0 0 nch
Rload supply out 20k""")
    op = mirror.op()
    mn = mirror.noise("out","iref","lin",1,1e3,1e3)
    pair = circuit(t,"""Vplus plus 0 .55 ac 1
Vminus minus 0 .55
Mplus a plus tail 0 nch
Mminus b minus tail 0 nch
Itt tail 0 20u
Ra supply a 20k
Rb supply b 20k""")
    diff = pair.op()
    dn = pair.noise("b","vplus","lin",1,1e3,1e3,reference="a")
    return dict(mirror_vref=op["v(ref)"],mirror_vout=op["v(out)"],
                mirror_current=(VDD-op["v(out)"])/20000,
                mirror_gain=-mirror.tf("out","iref")["gain"]/20000,
                mirror_input_psd=mn["inoise"][0],pair_vtail=diff["v(tail)"],
                pair_vout=diff["v(a)"],pair_gain=pair.tf("b","vplus","a")["gain"],
                pair_input_psd=dn["inoise"][0])


if __name__ == "__main__":
    for t in (300.,77.,4.2,1.):
        print(f"{t:g} K",flush=True)
        for experiment in (inverter,ring,analog):
            values = experiment(t)
            print("  "+"  ".join(f"{k}={v:.7g}" for k,v in values.items() if k!="dc"),flush=True)
