"""A silicon quadrant sun sensor and a single-diode cosine sensor.

python examples/sun_sensor.py quadrant
python examples/sun_sensor.py coarse --angle 45
Set IHP_PDK for the SG13G2 transistor amplifier. A two-column spectrum
file supplies wavelength in nm and absolute extraterrestrial W/m²/nm.
"""
import argparse
import os
from pathlib import Path

import numpy as np

from electronsim import Circuit, device

# Sun, Redondo Gutierrez and Yu (2023), Fig. 2, doi:10.34133/space.0024.
APERTURE, HEIGHT, QUADRANT = 5e-3, 1.4e-3, 5e-3
SIGNS = np.array([[-1,-1], [1,-1], [-1,1], [1,1]])
RF, VREF, BITS = 45., 1.2, 18
FS, SAMPLES = 32768., 512
LSB = VREF/2**BITS


def illumination(spectrum_file=None):
    wave = np.arange(300., 1101., 25.)
    detector = device.photodiode(300., bias=[-.4,-.5,-.6], wavelength_nm=wave, area_cm2=(QUADRANT*100)**2,
                                 frequencies=[1e3,1e6,1e7,1e8,3e8,1e9])
    if spectrum_file is None:
        nm = np.linspace(wave[0],wave[-1],1601)
        # Planck energy distribution per nm divided by its bolometric integral.
        x = (6.62607015e-34*299792458)/(nm*1e-9*1.380649e-23*5772)
        spectrum = 1361.*15/np.pi**4 * x**4/(nm*np.expm1(x))
    else:
        values = np.loadtxt(spectrum_file,ndmin=2)
        if values.shape[1]!=2 or not np.isfinite(values).all() or np.any(np.diff(values[:,0])<=0) or np.any(values[:,1]<0):
            raise ValueError("expected increasing wavelength_nm and nonnegative W/m²/nm in two columns")
        if values[0,0]>wave[0] or values[-1,0]<wave[-1]:
            raise ValueError("the spectrum must cover 300–1100 nm")
        nm = np.union1d(wave,values[(values[:,0]>wave[0]) & (values[:,0]<wave[-1]),0])
        spectrum = np.interp(nm,values[:,0],values[:,1])
    # Integrate each spectral basis function; their sum gives in-band W/m².
    basis = np.eye(len(wave))
    weights = np.array([np.trapezoid(spectrum*np.interp(nm,wave,row),nm) for row in basis])
    return detector, weights


def powers(case, x_deg, y_deg, irradiance):
    tx,ty = np.tan(np.deg2rad([x_deg,y_deg]))
    cosine = 1/np.sqrt(1+tx**2+ty**2)
    if case=="coarse":
        return np.array([irradiance*QUADRANT**2*cosine])
    center = HEIGHT*np.array([tx,ty])
    lower,upper = np.minimum(0,SIGNS*QUADRANT),np.maximum(0,SIGNS*QUADRANT)
    overlap = np.maximum(0,np.minimum(upper,center+APERTURE/2)-np.maximum(lower,center-APERTURE/2))
    return irradiance*cosine*np.prod(overlap,axis=1)


def amplifier(pdk, improved=False):
    if pdk:
        root = Path(pdk).resolve()/"libs.tech/ngspice"
        # Differential pair with a current-mirror load, ideal tail bias and
        # unity output buffer. The four PSP instances supply their native noise.
        w, length = (80,4) if improved else (20,1)
        # A second copy closes the loop with the product of the stage gains.
        # Keep each transistor's W/L and the tail bias fixed as area increases.
        stages = ("Vmid mid 0 .65\nXfirst pos neg first pair\nCcomp first 0 100p\nXsecond first mid sense pair"
                  if improved else "Xfirst pos neg sense pair")
        return f""".lib "{root}/models/cornerMOSlv.lib" mos_tt
.subckt pair pos neg sense
Vsup dd 0 1.2
Itail tail 0 50u
Xn1 mirror pos tail 0 sg13_lv_nmos w={w}u l={length}u
Xn2 sense neg tail 0 sg13_lv_nmos w={w}u l={length}u
Xp1 mirror mirror dd dd sg13_lv_pmos w={2*w}u l={length}u
Xp2 sense mirror dd dd sg13_lv_pmos w={2*w}u l={length}u
Cdom sense 0 5p
.ends
.subckt amp pos neg out
{stages}
Ebuffer out 0 sense 0 1
.ends""", [root/"osdi/psp103.osdi"]
    return """.subckt amp pos neg out
Rn pos vn 1500
Gm 0 pole vn neg 1m
Rdom pole 0 100meg
Cdom pole 0 16p
Ebuffer out 0 pole 0 1
.ends""", []


def readout(card, light, amp):
    definition,osdi = amp
    # The cathode has 0.5 V reverse bias relative to the summing junction.
    deck = [definition,card,".temp 26.85","Vcm cm 0 .65","Vbias cath 0 1.15"]
    # With no aperture sharing, one coarse channel receives four times the on-axis power.
    feedback = RF/4 if len(light)==1 else RF
    for i,power in enumerate(light):
        deck.extend([f"Vl{i} light{i} 0 {power:.17g} ac 1",f"D{i} inv{i} cath detector optical=light{i}",
                     f"Xamp{i} cm inv{i} out{i} amp",f"Rf{i} inv{i} out{i} {feedback}",f"Cf{i} inv{i} out{i} 10p"])
    return Circuit("\n".join(deck),osdi=osdi)


def adc(v, dither=0.):
    """Midrise ideal ADC with optional known subtractive dither in volts."""
    code = np.clip(np.floor((v+dither)/LSB),0,2**BITS-1)
    return (code+.5)*LSB-dither


def outputs(c, names):
    op = c.op()
    return np.array([op[name] for name in names])


def estimate(signal, case, full):
    if case=="coarse":
        return np.arccos(np.clip(signal[...,0]/full,0,1))
    ratio = signal @ SIGNS / signal.sum(axis=-1,keepdims=True)
    return np.arctan(ratio*APERTURE/(2*HEIGHT))


def gradient(signal,case,full):
    if case=="coarse":
        return np.array([-1/np.sqrt(full**2-signal[0]**2)])
    ratio = signal @ SIGNS[:,0]/sum(signal)
    scale = APERTURE/(2*HEIGHT)
    return scale*(SIGNS[:,0]-ratio)/(sum(signal)*(1+(scale*ratio)**2))


def noise_budget(c,names,slopes):
    # Channels have independent device sources and ideal shared supplies.
    # Each spectrum includes the terminal capacitance and the amplifier loop.
    freq = np.arange(1,65)*FS/SAMPLES
    budget = {s:np.zeros(len(freq)) for s in ("photo","dark","feedback","amplifier","ADC")}
    for i,(name,slope) in enumerate(zip(names,slopes)):
        result = c.noise(name[2:-1],f"vl{i}","lin",len(freq),freq[0],freq[-1])
        for key in result.names:
            if not key.startswith("onoise("):
                continue
            src = key[7:-1]
            group = ("photo" if src.endswith(":photocurrent") else "dark" if src==f"d{i}:shot" else
                     "feedback" if src==f"rf{i}:thermal" else "amplifier")
            budget[group] += slope**2*result[key]
    budget["ADC"][:] = np.dot(slopes,slopes)*LSB**2/(6*FS)
    return freq,budget


def report(args):
    det, weights = illumination(args.spectrum)
    card = det.model(spectral_weights=weights)
    if args.runs!=0 and args.runs<2:
        raise ValueError("at least two records are needed to estimate ensemble uncertainty")
    band = weights.sum()
    resp = det.responsivity[1] @ weights/band
    print("in-band W/m², mean A/W, normal photocurrent A",band,resp,band*APERTURE**2*resp)
    print("wavelength nm, A/W, external QE at -0.5 V")
    for w,r,q in zip(det.wavelength_nm,det.responsivity[1],det.quantum_efficiency[1]):
        print(f"{w:6.0f} {r:.6f} {q:.6f}")
    print("junction V, dark A, capacitance F",np.column_stack((det.bias,det.dark_current,det.capacitance)))
    improved = args.readout=="low-noise"
    if improved and not args.pdk:
        raise ValueError("the low-noise readout requires the SG13G2 kit (--pdk or IHP_PDK)")
    amp = amplifier(args.pdk, improved)
    case = args.case
    angle = args.angle if args.angle is not None else (0. if case=="quadrant" else 45.)
    limit = np.rad2deg(np.arctan(APERTURE/(2*HEIGHT))) if case=="quadrant" else 90.
    if abs(angle)>=limit or case=="coarse" and angle<=0:
        raise ValueError("noise angle must be inside the usable field and positive for cosine inversion")
    power = lambda a: powers(case,a,0.,band)
    names = [f"v(out{i})" for i in range(len(power(0)))]
    circuit = lambda p: readout(card,p,amp)
    dark = outputs(circuit(power(0)*0),names)
    full = (dark-outputs(circuit(power(0)),names))[0]
    print("amplifier", "SG13G2 PSP differential pair" if args.pdk else "single-pole macromodel")
    print("readout",args.readout,"quadrant feedback ohm",RF)
    print("FOV half-angle deg",limit,"ADC bits, full scale V, sample rate Hz",BITS,VREF,FS)
    print("incident deg, quadrant ratio x or normalised cosine, digitised angle deg")
    angles = np.linspace(-limit,limit,13) if case=="quadrant" else np.linspace(0,90,10)
    for a in angles:
        v = outputs(circuit(power(a)),names)
        if np.any((v<=0)|(v>=VREF)):
            raise ValueError("readout exceeded ADC range")
        signal = adc(dark)-adc(v)
        ratio = signal@SIGNS[:,0]/sum(signal) if case=="quadrant" else signal[0]/full
        print(f"{a:9.4f} {ratio: .7f} {np.rad2deg(estimate(signal,case,full)).flat[0]:9.4f}")
    if case=="quadrant":
        light = powers(case,20.,-15.,band)
        measured = estimate(adc(dark)-adc(outputs(circuit(light),names)),case,full)
        print("20°, -15° incidence: four photocurrents A at nominal bias",light*resp)
        print("digitised x, y angles deg",np.rad2deg(measured))
        # 1% relative deviation of the bare difference/sum from its tangent at zero.
        grid = np.deg2rad(np.linspace(.001,limit,10000))
        print("1% linear half-range of difference/sum vs radians, deg",np.rad2deg(grid[np.tan(grid)/grid<=1.01][-1]))
    c = circuit(power(angle))
    sig = dark-outputs(c,names)
    slopes = gradient(sig,case,full)
    freq,budget = noise_budget(c,names,slopes)
    variance = {key:np.cumsum(density)*(FS/SAMPLES) for key,density in budget.items()}
    total = sum(variance.values())
    print("angle deg",angle,"one-sided bandwidths from first non-DC FFT bin; RMS arcsec")
    print("upper Hz    photo      dark  feedback amplifier       ADC     total")
    arcsec = 180*3600/np.pi
    for j in [1,15,63]:
        print(f"{freq[j]:8.0f}",*(f"{arcsec*np.sqrt(v[j]):9.4g}" for v in [*variance.values(),total]))
    if args.runs:
        paths = c.noise_ensemble(args.runs,1/FS,(SAMPLES+32)/FS,signals=names,seed=781,
                                 fmin=1.,fmax=FS/2)
        if paths.failed:
            raise RuntimeError(f"transient ensemble failed: {paths.failed}")
        volts = np.stack([paths[name][:,-SAMPLES:] for name in names],axis=-1)
        rng = np.random.default_rng(1284)
        measured = estimate(dark-adc(volts,rng.uniform(-LSB/2,LSB/2,volts.shape)),case,full)
        if case=="quadrant":
            measured = measured[...,0]
        bins = abs(np.fft.rfft(measured,axis=1)[:,1:65]/SAMPLES)**2*2
        for j in [1,15,63]:
            v = np.sum(bins[:,:j+1],axis=1)
            print(f"ensemble {freq[j]:g} Hz RMS arcsec {arcsec*np.sqrt(v.mean()):.5g}; "
                  f"variance/prediction {v.mean()/total[j]:.4f} ± {v.std(ddof=1)/np.sqrt(len(v))/total[j]:.4f} SE")
    if case=="quadrant":
        print("Sun et al. (2023): field ±60°, calibrated incidence residual 0.1° (1σ).")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=["quadrant","coarse"],nargs="?",default="quadrant")
    parser.add_argument("--readout",choices=["original","low-noise"],default="original",
                        help="low-noise uses two larger-area stages with the SG13G2 kit")
    parser.add_argument("--angle",type=float,help="x-axis incidence at which to evaluate noise, degrees")
    parser.add_argument("--spectrum",type=Path,help="two whitespace-separated columns: nm and W/m²/nm")
    parser.add_argument("--pdk",default=os.environ.get("IHP_PDK"),help="SG13G2 kit root (default IHP_PDK)")
    parser.add_argument("--runs",type=int,default=24,help="independent transient records, or 0 for spectra only")
    report(parser.parse_args())
