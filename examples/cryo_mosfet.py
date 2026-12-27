"""A MOSFET from room temperature to 0.1 K: the transfer curve of the device
itself, solved in cross-section.

    python examples/cryo_mosfet.py

The current below threshold falls far under the smallest double when cold
(its logarithm is still exact), and the swing follows the temperature until
the band tails stop it: with tails 3.5 meV wide it stays near 9 mV per decade
below about 40 K, as measured transistors do.

For a measured multi-length calibration of the same cross-section solver, run
cryo_joint_lengths.py with the process kit and calibrated warm sections.

For confined electron orbitals run cryo_dot.py harmonic. Its maps command draws
the double-dot charge configurations and single-dot transport diamonds. Run
cryo_dot.py measured for gate stacks and contact capacitances, and cryo_dot.py island for charge relaxation.
Run cryo_dot.py threshold --dot lim for peak spacings after fitting one charge transition.
Run cryo_dot.py yang-threshold for spectroscopy with a calculated silicon field.
Use cryo_dot.py capacitance to isolate reservoir, boundary and gate geometry changes.
Its valley case compares interface-derived splittings with Yang et al.’s gate sweep.
Its rotated and refinement cases check the orbital and barrier meshes. The spin
and exchange cases use magnetic splittings and the double-dot Hubbard model.
For spectral response and an optical circuit card use device.photodiode(300, wavelength_nm=[450, 650, 850]).model().
Select absorption="green", "franta" or a wavelength/coefficient table on the photodiode.
For a storage well and transfer gate, use electronsim.pixel.section() and pixel.transfer().
For transverse isolation and gate-all-around wires run cryo_volume.py.
Its cost case times the whole process, including construction, equilibrium
and the requested drain bias. Select the solver with --solver and the
volume adapter with --device. With automatic selection, run_profile()
reports the backend and the reason for a fallback to the CPU. Run
cryo_volume.py spectrum for the width-scaled AC and noise matrices, or
spectrum-cost for the forward and adjoint timings. Its transient case checks
the switched wire gate against a static C-V integral. transient-cost reports
accepted steps, Krylov iterations and load across wire meshes. cryo_noise_limits.py checks absolute planar
diffusion noise on nested resistor and saturated MOSFET meshes.
"""

import sys
import json
from pathlib import Path
import time

import numpy as np

from electronsim import device

GATE = np.linspace(0.0, 1.2, 61)
CASES = [(300.0, 0.0), (77.0, 0.0), (4.2, 0.0), (300.0, 3.5e-3), (77.0, 3.5e-3), (4.2, 3.5e-3), (1.0, 3.5e-3), (0.1, 3.5e-3)]


def curve(temperature, tail_width, polarity="n", *, saturation_velocity_scale=1., **structure):
    """The drain current of the default 250 nm n-channel transistor (1 um
    wide) against its gate voltage, at 50 mV on the drain. Pass pocket_doping,
    pocket_reach and pocket_depth to add symmetric junction implants. Set
    mesh_divisions=2 to halve every cell spacing on the same structure, or
    overlap_divisions=2 for both gate overlaps. mesh_window can increase resolution
    further within one or more surface regions (x limits and depth in cm)."""
    sign = 1 if polarity == "n" else -1
    return device.mosfet(temperature, [{"drain": sign * 0.05}] + device.sweep("gate", sign * GATE), polarity=polarity, physics={"tail_width": tail_width, "saturation_velocity_scale": saturation_velocity_scale}, **structure)


def run():
    rows = []
    for temperature, tail in CASES:
        start = time.perf_counter()
        r = curve(temperature, tail)
        rows.append(dict(temperature=temperature, tail=tail, off=float(r.log10_current("drain")[1]), swing=r.swing(), on=float(r.current("drain")[-1]), peak_mu=float(np.max(r.effective_mobility())), seconds=time.perf_counter() - start, result=r))
    return rows


def edge_noise(temperature):
    """Input-referred number fluctuations at matched constant-current overdrive."""
    # Same edge DOS as the swing benchmark. The relaxation time is an
    # illustrative input shared across temperatures, independent of the data.
    band = {"edge": 2e14, "width": .0035, "edge_time_constant": 1e-4}
    physics = {"interface_traps": {"acceptor": band}}
    sweep = device.mosfet(temperature,device.sweep("gate",GATE,drain=.001),physics=physics)
    estimate = sweep.threshold(current=1e-7)
    fine = np.linspace(estimate-.02,estimate+.02,81)
    threshold = device.mosfet(temperature,device.sweep("gate",fine,drain=.001),
                              physics=physics).threshold(current=1e-7)
    oxide = {"density": 1e17, "lambda": 1e-8, "depth": 3e-7, "tau0": 1e-9}
    result = device.mosfet(temperature,[{"gate": threshold+.1, "drain": .001}],physics=physics,
                           controls={"frequencies": [10.], "noise": {"oxide_traps": oxide}})
    gain2 = abs(result.admittance("drain","gate")[0,0])**2
    spectra = [result.noise("drain",source=k)[0,0].real/gain2 for k in ("band_edge_traps","oxide_traps")]
    return threshold,*spectra


def bipolar():
    """Collector and base currents of a short-base silicon transistor at 300 K."""
    um = 1e-4
    right = 5 * um
    depth = [0, .30 * um, .75 * um, 1.75 * um]
    implants = [dict(donors=1e18), dict(acceptors=1e17), dict(donors=1e16)]
    regions = [dict(material="si", x=[0, right], y=[top, bottom], **doping)
               for top, bottom, doping in zip(depth[:-1], depth[1:], implants)]
    tap = [.49 * um, .56 * um]
    regions.append(dict(material="si", x=[0, .05 * um], y=tap, acceptors=1e19))
    contacts = [{"name": name, "from": start, "to": end} for name, start, end in
                [("emitter", [0, 0], [right, 0]), ("collector", [0, depth[-1]], [right, depth[-1]]),
                 ("base", [0, tap[0]], [0, tap[1]])]]
    physics = dict(statistics="boltzmann", mobility_model="constant", electron_mobility=1000,
                   hole_mobility=350, incomplete_ionization=False, velocity_saturation=False,
                   recombination=True, electron_lifetime=1e-6, hole_lifetime=1e-6)
    voltages = np.linspace(.35, .9, 23)
    result = device.regions(300, [dict(base=v, collector=1.) for v in voltages], width=um,
                            x=dict(spacing=1e-6, max_spacing=1e-5), y=dict(spacing=4e-7, max_spacing=3e-6),
                            regions=regions, contacts=contacts, physics=physics)
    print("V_BE (V)      I_C (A)      I_B (A)      gain")
    for v, ic, ib in zip(voltages, result.current("collector"), result.current("base")):
        print(f"{v:8.3f} {ic:12.5e} {ib:12.5e} {ic / ib:9.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bipolar"]:
        bipolar()
        sys.exit(0)
    print("    T (K)  tail (meV)  log10 Id(0 V)  swing (mV/dec)  Id(1.2 V) (uA/um)  time (s)  peak electron mobility (cm²/Vs)")
    for row in run():
        print(f"{row['temperature']:9.1f}  {row['tail'] * 1e3:10.1f}  {row['off']:13.1f}  {row['swing']:14.2f}  {row['on'] * 1e6:17.2f}  {row['seconds']:8.2f}  {row['peak_mu']:10.1f}")

    spec = {"temperature": 300, "structure": {"mosfet": {}}, "physics": {"tail_width": 0.0035},
            "bias": device.sweep("gate", np.linspace(-0.2, 1.2, 36), drain=0.05)}
    print("T (K)  Vth_cc (V)  Vth_gm (V)  SS (mV/dec)  peak gm (µS)  log10|Ioff/A|  Ion (µA)  DIBL (V/V)")
    for row in device.temperature_sweep(spec, [300, 77, 4.2, 1, 0.1], window=(1e-10, 1e-8), high_vds=0.1):
        f = row["figures"]
        print(f"{row['temperature']:5g}  {f['threshold_cc']:10.4f}  {f['threshold_gm']:10.4f}  "
              f"{f['swing_mv_dec']:11.2f}  {1e6*max(f['gm']):12.2f}  {f['log10_off_current']:13.2f}  "
              f"{f['on_current']*1e6:8.2f}  {row['dibl']:10.4f}")

    p = curve(4.2, 0.0035, "p")
    print(f"4.2 K pMOS on-current {p.current('drain')[-1]*1e6:.2f} µA")

    card = json.loads((Path(__file__).parent / "data/cryo-ekv/bulk-p.json").read_text())
    point = device.evaluate_ekv(card, 4.2, [[-0.05, -1.2, 0., 0.]])[0]
    noise_card=json.loads((Path(__file__).parent/"data/sg13-cryo/pmos.json").read_text())
    for mode,name in [(0,"device grid"),(1,"measurement transfer")]:
        spectra=device.evaluate_ekv(dict(noise_card,noisemod=mode),4.2,[[-1.2,-.8,0.,0.]])[0]
        print(f"130 nm pMOS at 4.2 K ({name}), white drain PSD and 1 Hz flicker coefficient:",
              spectra["white_drain_noise"],spectra["flicker_drain_noise_1hz"])
    dc = device.mosfet(4.2, [{"gate": -1.2, "drain": -0.05}], polarity="p")
    print(f"4.2 K pMOS without band tails at Vds = −50 mV and Vgs = −1.2 V "
          f"gives {dc.current('drain')[0]*1e6:.2f} µA from the grid and {point['id']*1e6:.2f} µA from the card")

    print(f"pMOS constant-current threshold {p.threshold():.3f} V")
    film = device.soi(4.2, device.sweep("back", [-0.1, 0.0, 0.1], gate=0.6, drain=0.01))
    print("SOI drain current (µA) at back biases −0.1, 0, +0.1 V", film.current("drain")*1e6)

    implant = dict(structure=dict(channel_doping=8e17, implant_depth=3e-6), access_ohm_um=50.)
    print("Implanted 1 µm-wide nMOS at 300 K, external Vds=0.5 V, Vgs=0.8 V (µA)",
          device.grid_current(implant, 300., [[.5, .8, 0., 0.]])[0]*1e6)

    # Quasi-static C-V of a frozen-out substrate, including the movement
    # of occupied inversion subbands with gate bias.
    cv = device.stack(4.2, [{"material": "oxide", "thickness": 2.5e-7},
                            {"material": "silicon", "thickness": 1.5e-5, "acceptors": 5e17}],
                      device.sweep("top", np.linspace(0.0, 0.8, 5)),
                      physics={"quantum": True}, controls={"carriers": "none", "capacitance": True})
    print("Vgate (V)  Cgg (µF/cm²)")
    for v, c in zip(cv.voltage("top"), cv.capacitance("top")):
        print(f"{v:9.3f}  {c * 1e6:12.6f}")

    rf = device.mosfet(4.2, [{"drain": 0.05, "gate": 0.7}],
                       controls={"frequencies": np.logspace(6, 12, 13).tolist()})
    print("4.2 K short-circuit cutoff (GHz)", rf.cutoff_frequency()[0]/1e9)
    for i in [0, -1]:
        print(f"{rf.frequencies()[i]:.1e} Hz gate capacitance {rf.gate_capacitance('gate')[0, i]*1e15:.3f} fF")
    lf = device.mosfet(4.2, [{"gate": 0.6, "drain": 0.001}],
                       controls={"frequencies": [1., 10., 100.], "noise": {"oxide_traps":
                                 {"density": 1e17, "lambda": 1e-8, "depth": 3e-7, "tau0": 1e-9}}})
    print("Gate-referred noise (V²/Hz)", lf.gate_referred_noise()[0])
    for temperature in (300.,4.2):
        vt,edge,oxide = edge_noise(temperature)
        print(f"{temperature:g} K at Vg = Vth ({vt:.5f} V) + 0.1 V, 10 Hz gate-referred "
              f"edge and oxide noise {edge:.5e}, {oxide:.5e} V²/Hz")

    pulse = device.stack(4.2, [{"material": "oxide", "thickness": 5e-7},
                               {"material": "silicon", "thickness": 2e-5, "donors": 1e18}],
                         [{}, {"top": 0.01}], physics={"incomplete_ionization": False, "recombination": False},
                         controls={"transient": {"duration": 2e-10, "tolerance": 2e-5}})
    print("Gate and body charge transferred by 0.2 ns (C/cm²)", pulse.transient()["transferred"][-1])

    # Triantopoulos et al. give a representative Si/oxide boundary resistance.
    # Costa et al. use 1.6e-4 K cm²/W for S/D. Each model contact is 45 nm by 1 µm.
    contact = 1.6e-4 / (45e-7 * 1e-4)
    hot = device.soi(4.2, [{"gate": 1.3, "drain": 0.18927}], film_thickness=11e-7, buried_oxide=145e-7,
                     mosfet={"gate_length": 50e-7, "well_length": 70e-7, "junction_spacing": 3e-7},
                     controls={"thermal": {"thin_film": True, "interface_resistivity": 2e-4,
                                           "contacts": {"source": contact, "drain": contact, "back": 0}}})
    heat = hot.heat()[0]
    print(f"SOI channel {heat['channel_temperature']:.2f} K at {1e6*heat['joule_power']:.2f} µW")

    junction = [dict(material="si", thickness=2e-5, donors=1e17),
                dict(material="si", thickness=4e-4),
                dict(material="si", thickness=2e-5, acceptors=1e17)]
    photo = device.stack(77., junction, [{"top": .1}], physics={"generation": 1e20}, controls={"fields": True})
    print("77 K illuminated junction current (A/cm²)", photo.current("top")[0])
    field = photo.fields()
    print("77 K junction peak electric field (V/cm)", np.nanmax(abs(field["electric_field"][1])))
