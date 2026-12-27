"""The Seebeck coefficient and the resistivity of doped silicon beside measurements.

The Seebeck data are of bulk crystals and were read from figures of later papers
that replot the originals: arXiv:1508.07858 (Figs. 1 and S2), Materials 14, 5305
(Fig. 1) and arXiv:2606.21879 (Fig. 3). Magnitudes in µV/K.

python examples/silicon_seebeck.py
"""
import json

import numpy as np

from electronsim import _core, thermoelectric as te

# series: (in the fit of the empirical term, type, [(net dopants per cm³, K, µV/K), ...])
SERIES = {
    "Geballe and Hull, n, 300 and 200 K": (True, "n", [(1.72e14, 300, 1601), (2.78e14, 300, 1551), (2.09e15, 300, 1320), (2.02e16, 300, 1205), (1.00e17, 300, 1114), (1.25e17, 300, 1031),
        (2.16e18, 300, 726), (2.70e19, 300, 297), (1.72e14, 200, 2054), (2.78e14, 200, 2030), (2.09e15, 200, 1774), (2.02e16, 200, 1675), (1.00e17, 200, 1485), (1.25e17, 200, 1403), (2.16e18, 200, 809), (2.70e19, 200, 231)]),
    "Geballe and Hull, n 2.8e14": (True, "n", [(2.8e14, t, s) for t, s in ((135.6, 3360), (141.9, 3141), (149.5, 2897), (194.3, 2069), (197.8, 2041), (259.3, 1646), (275.8, 1624), (297.9, 1559), (301.4, 1538))]),
    "Geballe and Hull, n 2.7e19": (True, "n", [(2.7e19, t, s) for t, s in ((220., 251), (250., 264), (304.9, 298), (312., 302))]),
    "Geballe and Hull, p 8.1e14": (True, "p", [(8.1e14, t, s) for t, s in ((143.9, 3642), (153.6, 3184), (163.3, 2897), (181.2, 2465), (193.0, 2273), (197.1, 2184), (212.3, 2014), (230.3, 1883),
        (257.2, 1713), (275.8, 1624), (300.7, 1538), (302.8, 1538))]),
    "Geballe and Hull, Ohishi, p, 300 K": (True, "p", [(n, 300, s) for n, s in ((1.9e14, 1593), (2.3e15, 1270), (4.9e15, 1130), (1.0e18, 984), (1.5e19, 483), (1.8e18, 600), (6.3e18, 510), (1.2e20, 175))]),
    "Sadhu, n 6e19, 300 to 450 K": (False, "n", [(6.0e19, t, s) for t, s in ((300.2, 247), (310.2, 249), (325.0, 253), (349.9, 260), (374.7, 266), (400.2, 281), (450.0, 284))]),
    "Bennett, n, 300 K": (False, "n", [(n, 300, s) for n, s in ((1.1e19, 330), (1.8e19, 320), (2.2e19, 310), (3.0e19, 300), (4.3e19, 280), (5.0e19, 270), (5.3e19, 260), (6.3e19, 240), (8.0e19, 210), (9.0e19, 190),
        (1.0e20, 180), (1.1e20, 160), (1.3e20, 100))]),
    "Ohishi, n, 300 K": (False, "n", [(1.1e18, 300, 670), (6.7e18, 300, 470), (6.8e19, 300, 190)]),
    "Brinson, n, 300 K": (False, "n", [(n, 300, s) for n, s in ((3.13e14, 1040), (1.13e16, 1000), (3.07e16, 1000), (8.25e16, 1000), (6.4e17, 800), (3.5e18, 600), (1.24e19, 500), (8.9e19, 230))]),
}


def coefficient(density, kelvin, carrier, drag):
    m = te.silicon(**{"donors" if carrier == "n" else "acceptors": density}, temperature=[kelvin, kelvin+1.], drag=drag)
    return abs(m.at(kelvin)["seebeck"])*1e6


def seebeck():
    print(f"{'':38s}{'points':>7s}{'in the fit':>12s}{'rms':>8s}{'largest':>9s}{'diffusive part alone, mean':>29s}")
    for name, (fitted, carrier, points) in SERIES.items():
        whole, bare = (np.array([coefficient(n, t, carrier, drag)/s-1 for n, t, s in points]) for drag in (True, False))
        print(f"{name:38s}{len(points):7d}{'yes' if fitted else 'no':>12s}{100*np.sqrt(np.mean(whole**2)):7.1f}%{100*whole[np.argmax(abs(whole))]:8.1f}%{100*bare.mean():28.1f}%")
    pair = coefficient(6e18, 300., "p", False)+coefficient(9e18, 300., "n", False)
    print(f"a couple of 6e18 (p) and 9e18 cm⁻³ (n) without drag: {pair:.0f} µV/K; measured in 70 nm films 570 and 590 (arXiv:2207.00535)")


def resistivity():
    print("resistivity by the solver's mobility over the standard relation (NBS SP 400-64), 300 K")
    for density in 10.**np.arange(14, 21):
        ratio = []
        for carrier, dopant in (("n", "donors"), ("p", "acceptors")):
            raw = json.loads(_core.thermoelectric_silicon(json.dumps({dopant: density, "temperature": [300.]})))
            ratio.append(1/raw["electrical"][0]/te.silicon_resistivity(density, carrier))
        print(f"  {density:.0e} cm⁻³   n {ratio[0]:.2f}   p {ratio[1]:.2f}")


if __name__ == "__main__":
    seebeck()
    resistivity()
