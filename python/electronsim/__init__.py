"""electronsim: a SPICE circuit simulator in Rust, with a Python API.

    import electronsim as es

    ckt = es.Circuit('''
    V1 in 0 dc 1 ac 1
    R1 in out 1k
    C1 out 0 1n
    ''')
    print(ckt.op()["v(out)"])
    ac = ckt.ac("dec", 10, 1e3, 1e8)
    print(abs(ac["v(out)"]))

Netlists use SPICE syntax. A `Circuit` built from text takes the text as
the elements themselves (no title line needed); `Circuit.from_file` reads a
netlist file, whose first line is its title.

`electronsim.device` simulates the transistor itself, in cross-section, from
room temperature down to millikelvin.
"""

from . import device  # noqa: F401
from ._core import __version__  # noqa: F401
from .circuit import Circuit, PoleZero, Result, SParameters, devices, osdi_modules, release_gpus, simulate  # noqa: F401

__all__ = ["Circuit", "Result", "SParameters", "PoleZero", "simulate", "devices", "release_gpus", "osdi_modules", "device", "__version__"]
