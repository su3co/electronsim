"""Seeded transient noise against closed forms and the periodic noise analyses.

Every result is a mean over independent realizations with its standard error.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from electronsim import Circuit

K = 1.380649e-23
Q = 1.602176634e-19


def ensemble(c, runs, step, stop, signal, seed, **kw):
    b = c.noise_ensemble(runs, step, stop, signals=[signal], seed=seed, **kw)
    if b.failed:
        raise ValueError(b.failed[:3])
    return b.sweep, b[signal]


def summary(rows):
    return np.mean(rows), np.std(rows, ddof=1)/np.sqrt(len(rows))


def rc(runs):
    # Thermal noise of a resistor on a capacitor: the variance is kT/C.
    for temp in (300, 77, 4.2):
        c = Circuit(f".temp {temp-273.15}\nR1 x 0 1000\nC1 x 0 1n")
        tau = 1e-6
        _, x = ensemble(c, runs, tau/128, 512*tau, "v(x)", 101, tstart=10*tau)
        print("RC", temp, "K variance / (kT/C) %.5f +- %.5f" % summary(np.mean(x*x, axis=1)/(K*temp/1e-9)), runs, "runs", flush=True)


def welch(x, step, n):
    window = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(x, n, axis=-1)[:, ::n//2, :]
    frames = (frames-frames.mean(axis=-1, keepdims=True))*window
    return np.fft.rfftfreq(n, step), np.mean(2*step/np.sum(window**2)*abs(np.fft.rfft(frames))**2, axis=1)


def spectra(runs):
    step = 1/262144
    c = Circuit(".temp 26.85\nR1 x 0 1000")
    _, x = ensemble(c, runs, step, 2**16*step, "v(x)", 201)
    f, p = welch(x[:, 1:], step, 4096)
    print("resistor 1-80 kHz, PSD / (4kTR) %.5f +- %.5f" % summary(p[:, (f >= 1e3) & (f <= 8e4)].mean(axis=1)/(4*K*300*1000)), flush=True)
    # A diode with a flicker coefficient: K_f I / f far above its shot noise.
    c = Circuit("Vbias x 0 .55\nD1 x 0 m\n.model m d(is=1e-14 kf=1e-12 af=1)")
    current = abs(float(c.op()["i(vbias)"]))
    step = 1/2**20
    _, x = ensemble(c, runs, step, 2**17*step, "i(vbias)", 501, fmin=1., fmax=.5/step)
    f, p = welch(x[:, 1:], step, 2**15)
    edges = np.geomspace(200, 20000, 17)
    centers, levels = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (f >= a) & (f < b)
        centers.append(np.exp(np.log(f[sel]).mean()))
        levels.append((p[:, sel]*f[sel]).mean(axis=1)/(current*1e-12))
    levels = np.array(levels)
    print("flicker 200 Hz-20 kHz, f PSD / (K_f I) %.5f +- %.5f," % summary(levels.mean(axis=0)),
          "slope %.5f +- %.5f" % summary(np.polyfit(np.log(centers), np.log(levels), 1)[0]-1), flush=True)


def band(runs):
    # The generator alone with the band of the cut ring runs (1e5 to 1e8 Hz): the flicker
    # current of a diode averaged over a window, against the modelled finite-band spectrum
    # under the window, plus shot noise. Most of that variance is constant over a run;
    # the difference of adjacent windows tests the part that is not.
    kf, low, high, step, n, windows = 1e-9, 1e5, 1e8, 1e-12, 384, 16
    c = Circuit(f"Vbias x 0 .55\nD1 x 0 m\n.model m d(is=1e-14 kf={kf} af=1)")
    dc = float(c.op()["i(vbias)"])
    rows = []
    for j in range(0, runs, 256):
        _, x = ensemble(c, min(256, runs-j), step, windows*n*step, "i(vbias)", 701+j, fmin=low, fmax=high)
        rows.append((x[:, 1:1+windows*n]-dc).reshape(len(x), windows, n).mean(axis=2))
    a = np.concatenate(rows)
    f = np.geomspace(low*1e-3, .5/step, 200001)
    spectrum = kf*abs(dc)*lorentzians(f, low, high)
    for m in (1, 16):
        tau = m*n*step
        d = a.reshape(len(a), windows//m, m).mean(axis=2)
        model = np.trapezoid(spectrum*np.sinc(f*tau)**2, f)+Q*abs(dc)/tau
        print(f"flicker {low:g}-{high:g} Hz, mean over {tau*1e12:g} ps: variance / model %.4f +- %.4f," % summary(np.mean(d*d, axis=1)/model),
              runs, "runs", flush=True)
    tau = n*step
    d = np.diff(a, axis=1)
    model = np.trapezoid(spectrum*np.sinc(f*tau)**2*4*np.sin(np.pi*f*tau)**2, f)+2*Q*abs(dc)/tau
    print("  difference of adjacent %g ps windows: variance / model %.4f +- %.4f" % ((tau*1e12,)+summary(np.mean(d*d, axis=1)/model)), flush=True)


def hold(runs):
    # The switched capacitor of periodic_conversion.py, sampled at the end of each hold.
    from periodic_conversion import sampler
    c = Circuit(".temp 26.85\nVin in 0 ac 1\nVlo lo 0 pulse(0 1 0 50p 50p 4.95n 10n)\n"
                "S1 in out lo 0 sw\n.model sw sw(ron=1k roff=1e12 vt=.5 vh=0)\nC1 out 0 1n")
    period = 1e-8
    t, x = ensemble(c, runs, period/32, period*8192, "v(out)", 810, tstart=period*1024)
    at = np.rint(t*32/period).astype(int) % 32 == 31
    reference = sampler(300., steps=512, points=160, phase=31/32)[0]
    print("hold: sampled variance, transient / periodic analysis %.4f +- %.4f," % summary(np.mean(x[:, at]**2, axis=1)/reference),
          "periodic / (kT/C)", reference/(K*300/1e-9), flush=True)


def crossings(t, x, level=.6):
    k = np.where((x[:-1] < level) & (x[1:] >= level))[0]
    return t[k]+(level-x[k])*(t[k+1]-t[k])/(x[k+1]-x[k])


def lorentzians(f, low, high):
    # The generator's flicker spectrum, as a multiple of its coefficient:
    # six Ornstein-Uhlenbeck processes per decade between the two corners.
    modes = max(int(np.ceil(np.log10(high/low)*6)), 1)
    spacing = np.log(high/low)/modes
    corners = low*np.exp((np.arange(modes)+.5)*spacing)
    return 2/np.pi*spacing*np.sum(corners[:, None]/(corners[:, None]**2+f**2), axis=0)


def ring(temp, model, runs, cycles, steps, fmin, fmax, seed=303):
    # Timing error accumulated over m periods of a free-running ring. Oscillator phase
    # noise predicts m times the white period jitter plus the 1/f part of its spectrum.
    from periodic_oscillators import oscillator
    c, estimate, node = oscillator(Path(os.environ["IHP_PDK"]), model, temp, "ring")
    p = c.phase_noise([1e6], orbit=dict(period=estimate, phase=node, tstab=16*estimate, oscillator=True, steps=2048))
    period=p.meta["period"]
    white=.5*period*p.meta["projected_white"]
    harmonics=np.asarray(p.meta["flicker_harmonics"])
    step = period/steps
    fmax = fmax or .5/step
    rows = []
    for j in range(0, runs, 8):
        t, x = ensemble(c, min(8, runs-j), step, (cycles+16)*period, f"v({node})", seed+j, tstart=8*period, uic=True,
                        fmin=fmin, fmax=fmax)
        rows.extend(crossings(t, v)[:cycles+1] for v in x)
    a = np.asarray(rows)
    f = np.geomspace(fmin*1e-3, .5/step, 20001)
    source_spectrum=lorentzians(f,fmin,fmax)
    print("ring", model, temp, "K",runs,"runs, period ps", period*1e12,
          "white period jitter fs", p.meta["white_period_jitter"]*1e15, "1/f^3 corner MHz",(p.meta["corner"] or 0.)*1e-6)
    for m in (1, 2, 4, 8, 16):
        d = np.diff(a[:, ::m], axis=1)
        mean, se = summary(np.mean((d-d.mean())**2, axis=1))
        tau = m*period
        # Integrate at the source frequency. Each harmonic shifts the
        # rectangular observation window to both signs of k*f0.
        window=harmonics[0]*np.sinc(f*tau)**2
        for k,power in enumerate(harmonics[1:],1):
            if power:
                window+=.5*power*(np.sinc(f*tau-k*m)**2+np.sinc(f*tau+k*m)**2)
        flicker=tau*tau*np.trapezoid(source_spectrum*window,f)
        print(f"  {m:2d} periods: variance fs^2 measured {mean*1e30:.1f} +- {se*1e30:.1f}, predicted white {m*white*1e30:.1f}"
              f" + flicker {flicker*1e30:.1f}, measured / predicted {mean/(m*white+flicker):.4f} +- {se/(m*white+flicker):.4f}", flush=True)


def clock(temp, model, runs, cycles, steps, seed=1729):
    # Rising edge at the end of the four-stage buffer of driven_clock_noise.py.
    from driven_clock_noise import chain
    c = chain(temp, model, steps)
    reference = c.edge_jitter("q4", .6, "dec", 24, 1e5, 5e8).meta["rms_jitter"]
    period = 1e-9
    rows = []
    for j in range(0, runs, 4):
        t, x = ensemble(c, min(4, runs-j), period/steps, (cycles+2)*period, "v(q4)", seed+j, tstart=2*period, fmin=1e5)
        rows.extend(crossings(t, v)[:cycles]-np.arange(cycles)*period for v in x)
    a = np.asarray(rows)
    mean, se = summary(np.mean((a-a.mean())**2, axis=1))
    print("clock", model, temp, "K rms edge jitter fs: transient %.3f +- %.3f," % (np.sqrt(mean)*1e15, .5*se/np.sqrt(mean)*1e15),
          "periodic analysis %.3f" % (reference*1e15), flush=True)


def psp_probe(runs, step, selected=None):
    # The ideal gate supply absorbs induced gate current. The sense source
    # in the drain branch sees both the correlated drain path of igig and
    # the uncorrelated idid generator. Each is excited separately.
    kit=Path(os.environ["IHP_PDK"]).resolve()
    net=f''' .lib "{kit}/libs.tech/ngspice/models/cornerMOSlv.lib" mos_tt
.temp 26.85
Vdd supply 0 1.2
Rload supply x 200
Vsense x d 0
Vg g 0 .8 ac 1
X1 d g 0 0 sg13_lv_nmos w=10u l=.13u
Hout out 0 Vsense 1
Hgate gateout 0 Vg 1'''
    c=Circuit(net.strip(),osdi=[kit/"libs.tech/ngspice/osdi/psp103.osdi"])
    n=2048
    bins=np.fft.rfftfreq(n,step)
    band=(bins>=50e6)&(bins<=500e6)
    def reference(node):
        return c.noise(node,"vg","lin",int(band.sum()),bins[band][0],bins[band][-1])
    drain,gate=reference("out"),reference("gateout")
    print("stationary PSP, drain V",float(c.op()["v(d)"]),"step s",step,"runs",runs)
    results={}
    for k in drain.names:
        if not k.startswith("onoise(") or not np.any(drain[k]>0):
            continue
        source=k[7:-1]
        if selected is not None and source!=selected:
            continue
        signals=["v(out)"]
        if source.endswith(":igig"):
            signals.append("v(gateout)")
        probes=[name for name in c.op().names if "#noi)" in name or "#flow(noii)" in name] if source.endswith(":igig") else []
        batch=c.noise_ensemble(runs,step,(8*n+128)*step,signals=signals+probes,seed=924,tstart=128*step,
                               fmin=1e4,source=source)
        if batch.failed:
            raise ValueError(batch.failed[:3])
        for probe in probes:
            print(source,probe,"rms",np.sqrt(np.mean(batch[probe]**2)),flush=True)
        for node,ref in zip(signals,[drain,gate]):
            _,levels=welch(batch[node],step,n)
            ratios=np.mean(levels[:,band]/ref[k],axis=1)
            results[source,node]=summary(ratios)
            print(source,node,"50–500 MHz PSD ratio %.6g +- %.3g" % results[source,node],
                  "mean reference PSD",np.mean(ref[k]),flush=True)
    if not results:
        raise ValueError(f"no active PSP source matching {selected!r}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("rc", "spectra", "band", "hold", "ring", "clock", "psp-probe"))
    p.add_argument("--model", choices=("card", "grid", "psp"), default="card")
    p.add_argument("--temperature", type=float, default=300.)
    p.add_argument("--runs", type=int, default=32)
    p.add_argument("--cycles", type=int, help="periods kept in each run (ring 128, clock 32)")
    p.add_argument("--steps", type=int, help="time steps in each period (ring 384, clock 768)")
    p.add_argument("--fmin", type=float, default=1e5, help="lowest flicker corner of the ring runs, Hz")
    p.add_argument("--fmax", type=float, help="highest flicker corner of the ring runs, Hz (default: half the sampling rate)")
    p.add_argument("--seed", type=int, help="first generator seed of the ring and clock runs (ring 303, clock 1729). Runs with "
                   "the same seeds share their random numbers, also at another temperature: change it for an independent sample")
    p.add_argument("--source",help="restrict psp-probe to one device:kind")
    p.add_argument("--step",type=float,default=25e-12,help="stationary PSP probe time step in seconds")
    a = p.parse_args()
    if a.case in ("ring", "clock", "psp-probe") and not os.environ.get("IHP_PDK"):
        print("Skipped: set IHP_PDK to the SG13G2 kit directory.")
    elif a.case == "psp-probe":
        psp_probe(a.runs,a.step,a.source)
    elif a.case == "ring":
        ring(a.temperature, a.model, a.runs, a.cycles or 128, a.steps or 384, a.fmin, a.fmax, 303 if a.seed is None else a.seed)
    elif a.case == "clock":
        clock(a.temperature, a.model, a.runs, a.cycles or 32, a.steps or 768, 1729 if a.seed is None else a.seed)
    else:
        globals()[a.case](a.runs)
