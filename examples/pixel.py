"""Solve the device cross-section of a pinned-photodiode pixel."""
import argparse

import numpy as np

from electronsim import pixel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["well", "dark", "optics", "capacitance", "transfer"])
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
    args = parser.parse_args()
    geometry = dict(refine=args.refine, threshold_implant=not args.no_adjustment)
    t = args.temperature
    if args.case == "well":
        empty = pixel.empty_well(t, low=args.low, **geometry)
        occupied = pixel.simulate(t, [dict(tg=args.low, fd=0.)], fields=True, **geometry)
        u, barrier = pixel.escape_barrier(empty)
        full = pixel.well_capacity(t, low=args.low, photon_flux=args.flux, **geometry)
        print("pinning voltage (V), off barrier (eV)", u-pixel.escape_barrier(occupied)[0], barrier)
        print("well (electrons), electrons per µm", full, full/(pixel.WIDTH/pixel.UM))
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
            light = dict(illumination=dict(face="y-", aperture=[[.30*pixel.UM, 2.80*pixel.UM]],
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
