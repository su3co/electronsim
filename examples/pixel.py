"""Solve the device cross-section of a pinned-photodiode pixel."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path

import numpy as np

from electronsim import pixel
from electronsim import _pixel_readout as column


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["well", "dark", "optics", "capacitance", "transfer",
                                         "extract", "readout", "ensemble", "photon-transfer", "record", "white"])
    parser.add_argument("--refine", type=float, default=1, help="relative mesh density within each mask interval")
    parser.add_argument("--high", type=float, default=3.3, help="transfer-gate high voltage")
    parser.add_argument("--low", type=float, default=-.5, help="transfer-gate low voltage")
    parser.add_argument("--width", type=float, default=2e-9, help="high hold in seconds")
    parser.add_argument("--settling", type=float, help="low hold after transfer in seconds")
    parser.add_argument("--temperature", type=float, default=300., help="kelvin")
    parser.add_argument("--flux", type=float, help="650 nm exposure in photons/cm²/s")
    parser.add_argument("--dark-exposure", type=float, help="measure dark collection over an exposure in seconds")
    parser.add_argument("--device", default="cpu", help="backend for the transfer transient")
    parser.add_argument("--no-adjustment", action="store_true", help="omit the channel threshold implant")
    parser.add_argument("--photosite", choices=["reference", "cmv4000-green", "pelamatti-2015"], default="reference",
                        help="geometry for the device solve or saved extraction for the column")
    parser.add_argument("--card", type=Path, help="JSON from the extract case, default the saved nominal extraction")
    parser.add_argument("--pdk", default=os.environ.get("IHP_PDK"), help="3.3 V kit root, default IHP_PDK")
    parser.add_argument("--steps", type=int, default=2048, help="readout time steps per period")
    parser.add_argument("--runs", type=int, default=96, help="independent noise transients of eight frames each")
    parser.add_argument("--frames", type=int, default=131072, help="exposures per photon-transfer point")
    parser.add_argument("--bits", type=int, help="ADC resolution, default the card's")
    parser.add_argument("--adc-span", type=float, help="ADC input range in volts, default 1")
    parser.add_argument("--analog-gain", type=float, help="ideal voltage gain between the column and the ADC, default 1")
    parser.add_argument("--pedestal", type=float, help="ADC code of zero signal, default half scale")
    parser.add_argument("--full-well-margin", type=float,
                        help="set the ADC span from the simulated full-well signal, leaving this fraction above it")
    args = parser.parse_args()
    layout = {"reference": pixel.REFERENCE, "cmv4000-green": pixel.CMV4000,
              "pelamatti-2015": pixel.PELAMATTI_2015}[args.photosite]
    if args.photosite == "pelamatti-2015" and args.case in {"extract", "readout", "ensemble", "photon-transfer", "record"}:
        parser.error("the Pelamatti study supplies a device cross-section; select reference or cmv4000-green for a column")
    geometry = dict(refine=args.refine, threshold_implant=not args.no_adjustment, layout=layout)
    t = args.temperature
    if args.case == "extract":
        card = (pixel.cmv4000_card(args.refine) if args.photosite == "cmv4000-green" else
                pixel.device_card(refine=args.refine, temperature=t, flux=1e12 if args.flux is None else args.flux))
        print(json.dumps(asdict(card), indent=2))
    elif args.case == "white":
        for tau in [20e-9, 240e-9, 1e-6]:
            print("column time constant (s), sampled and closed-form variances (V²)",
                  tau, column.single_pole_check(tau, temperature=t, steps=args.steps))
    elif args.case in {"readout", "ensemble", "photon-transfer", "record"}:
        card = column.PixelCard(**json.loads(args.card.read_text())) if args.card else pixel.reference_card(args.photosite)
        opts = dict(pdk=args.pdk, steps=args.steps)
        settings = {k: getattr(args, k) for k in ("bits", "adc_span", "analog_gain", "pedestal")}
        card = replace(card, **{k: v for k, v in settings.items() if v is not None})
        if args.full_well_margin is not None:
            if args.adc_span is not None:
                parser.error("give --adc-span or --full-well-margin, not both")
            card = replace(card, adc_span=column.full_well_span(card, args.full_well_margin, **opts))
            if args.case != "record":
                print("ADC span from the full-well signal (V), pedestal code", card.adc_span, card.zero)
        if args.case == "readout":
            budget = column.noise_budget(card, **opts)
            print("column µV/e, e/DN", budget["gain"]*1e6, card.step/budget["gain"])
            for mode, variance in budget["variance"].items():
                g = budget["gain"] if mode == "cds" else budget["single_gain"]
                print(mode, "rms electrons", {k: np.sqrt(v)/g for k,v in variance.items()},
                      "total", np.sqrt(sum(variance.values()))/g)
            sampled = [(n, column.levels(card,n,**opts)) for n in np.linspace(0.,card.full_well,9)]
            for n, level in sampled:
                print("packet (e), sampled levels (V)",n,level)
            swing = np.diff([r["reset"]-r["signal"] for _, r in (sampled[0], sampled[-1])])[0]
            print("full-well signal (V), in ADC codes, codes above the pedestal",
                  swing, swing/card.step, (1 << card.bits)-card.zero)
        elif args.case == "ensemble":
            print("sampled rms and standard error (V)", column.ensemble_noise(card, runs=args.runs, **opts))
        elif args.case == "photon-transfer":
            curve = column.photon_transfer(card, frames=args.frames, **opts)
            print("fitted e/DN, standard error",curve["conversion"],curve["standard_error"])
            for values in zip(curve["illumination"], curve["mean"], curve["variance"]):
                print("mean incident charge (e), mean DN, variance DN²",*values)
        else:
            print(json.dumps(pixel.camera_record(card, **opts), indent=2))
    elif args.case == "well":
        empty = pixel.empty_well(t, low=args.low, **geometry)
        occupied = pixel.simulate(t, [dict(tg=args.low, fd=0.)], fields=True, **geometry)
        u, barrier = pixel.escape_barrier(empty, layout=layout)
        full = pixel.well_capacity(t, low=args.low, photon_flux=args.flux, **geometry)
        print("pinning voltage (V), off barrier (eV)", u-pixel.escape_barrier(occupied, layout=layout)[0], barrier)
        print("well (electrons), electrons per µm", full, full/layout.storage)
    elif args.case == "dark":
        for temp in [250, 270, 290, 300, 310, 330]:
            if args.dark_exposure is None:
                rates = [pixel.dark_current(temp, pinned=pin, **geometry) for pin in [True, False]]
            else:
                rates = [pixel.dark_accumulation(temp, pinned=pin, exposure=args.dark_exposure, **geometry)
                         for pin in [True, False]]
            print("K, pinned and unpinned electrons/s", temp, *rates)
    elif args.case == "optics":
        wave = np.arange(400., 1001., 100.)
        transmission = [[400., .74], [550., .90], [800., .88], [1000., .82]]
        qe = pixel.spectrum(wave, transmission, temperature=t, pair=True, **geometry)
        for nm, (own, neighbour) in zip(wave, qe):
            print("nm, QE of lit and neighbouring FD, neighbour fraction", nm, own, neighbour, neighbour/(own+neighbour))
    elif args.case == "capacitance":
        voltage = [.4, .8, 1.2, 1.6, 2., 2.3, 2.5, 2.8, 3.]
        capacitance = pixel.diffusion_capacitance(voltage, low=args.low, temperature=t, **geometry)
        for v, c in zip(voltage, capacitance):
            print("diffusion voltage (V), capacitance (fF), q/C (µV/e)", v, c*1e15, 1e6*pixel.Q/c)
    else:
        light = None
        if args.flux is not None:
            light = dict(illumination=dict(face="y-", aperture=[layout.opening],
                                           spectrum=[dict(wavelength_nm=650., photon_flux=args.flux)]))
        result = pixel.transfer(args.high, args.width, low=args.low, temperature=t, generation=light,
                                settling=args.settling, device_name=args.device, **geometry)
        trace = pixel.transfer_charge(result)
        for i in [0, np.argmin(abs(trace["time"]-args.width-1e-10)), -1]:
            print({key: float(values[i]) for key, values in trace.items()})
        print("gate-low storage lag fraction", trace["storage_remaining"][-1]/trace["storage_remaining"][0])
        if trace["sense_gain"][-1] > 0:
            swing = trace["voltage"][0]-trace["voltage"][-1]
            print("FD swing per sense-node electron (µV/e)", 1e6*swing/trace["sense_gain"][-1])


if __name__ == "__main__":
    main()
