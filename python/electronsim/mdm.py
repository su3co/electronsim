"""Read the IC-CAP 6 DC transfer and output sweeps in the IHP SG13G2 kit.

ICCAP_VALUES contains quoted device dimensions in SI units and TEMP in °C.
Each BEGIN_DB block describes one sweep. ICCAP_VAR gives its fixed terminal
voltages and the # header names the columns of measured samples. Read the
actual voltages in those rows, including lists and reversed sweeps.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import re

import numpy as np


@dataclass
class Measurement:
    path: Path
    polarity: str
    temperature: float
    instance: dict
    curves: list

    def extraction_curves(self, floor_a=1e-11):
        """I–V input for extract_ekv, retaining the original sampling grid.
        Mark offsets below the instrument floor and currents opposed to Vds
        with zero so the fitter skips them, including adjoining slope pairs.
        The raw observations remain available in curves.
        """
        if not math.isfinite(floor_a) or floor_a < 0:
            raise ValueError("current floor must be finite and nonnegative")
        result = []
        for curve in self.curves:
            v, ids = curve["volts"], curve["id"]
            channel = (abs(ids) >= floor_a) & (ids*(v[:, 0]-v[:, 2]) > 0)
            result.append(dict(temperature=self.temperature, volts=v, id=np.where(channel, ids, 0.)))
        return result

    @property
    def width_um(self):
        return self.instance["w"] * 1e6

    @property
    def length_um(self):
        return self.instance["l"] * 1e6


def _number(value):
    match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)([fpnum]?)", value.strip())
    if not match:
        raise ValueError(f"invalid MDM number {value!r}")
    return float(match[1]) * {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "": 1.}[match[2]]


def _header(path):
    header, end, body = path.read_text().partition("END_HEADER")
    if not end or "ICCAP_VALUES" not in header:
        raise ValueError(f"{path}: incomplete MDM header")
    meta = dict(re.findall(r'^\s*([\w.]+)\s+"([^"\n]*)"', header.split("ICCAP_VALUES", 1)[1], re.M))
    return meta, body


def capacitance_sweep(path):
    """Read an SG13 single-block capacitance measurement, including SI geometry."""
    path = Path(path)
    meta, body = _header(path)
    blocks = body.split("BEGIN_DB")
    if len(blocks)!=2 or "END_DB" not in blocks[1]:
        raise ValueError(f"{path}: expected one capacitance sweep")
    header, _, rows = blocks[1].split("#",1)[1].strip().partition("\n")
    fields = header.split()
    if len(fields)!=2 or fields[0] not in ("vb","vg","vd") or not fields[1].startswith("c"):
        raise ValueError(f"{path}: expected bias and capacitance columns")
    v, cap = np.loadtxt(rows.split("END_DB",1)[0].splitlines(),ndmin=2).T
    if len(v)<2 or not np.isfinite(v).all() or not np.isfinite(cap).all():
        raise ValueError(f"{path}: invalid capacitance sweep")
    geometry = {k: _number(meta["MAIN."+k.upper()]) for k in ("w","l","ad","pd","m")}
    return geometry, v, cap


def read_mdm(path):
    """Return raw signed id (A) and volts (D,G,S,B) for one SG13 DC file."""
    path = Path(path)
    name = path.name.split("~")
    if len(name) != 4 or name[0] not in ("SG13_nmos", "SG13_pmos") or not name[2].startswith(("dc_idvg", "dc_idvd")):
        raise ValueError(f"{path.name}: expected an SG13 LV DC measurement")
    meta, body = _header(path)
    temperature = _number(meta["TEMP"]) + 273.15
    keys = {"w": "W", "l": "L", "ng": "NF", "m": "M", "ad": "AD", "as": "AS", "pd": "PD", "ps": "PS"}
    instance = {k: _number(meta["MAIN."+v]) for k, v in keys.items()}
    if not all(math.isfinite(v) and v > 0 for v in (temperature, *(instance[k] for k in ("w", "l", "ng", "m")))):
        raise ValueError(f"{path}: invalid temperature or geometry")

    curves = []
    for block in body.split("BEGIN_DB")[1:]:
        block, end, _ = block.partition("END_DB")
        fixed, marker, table = block.partition("#")
        if not end or not marker:
            raise ValueError(f"{path}: incomplete measurement block")
        bias = {key: float(value) for key, value in re.findall(r"ICCAP_VAR\s+(\w+)\s+(\S+)", fixed)}
        columns, _, data = table.strip().partition("\n")
        columns = columns.split()
        rows = np.loadtxt(data.splitlines(), ndmin=2)
        if rows.size == 0 or rows.shape[1] != len(columns) or not np.all(np.isfinite(rows)):
            raise ValueError(f"{path}: invalid measurement rows")
        fields = dict(zip(columns, rows.T))
        if columns[0] not in ("vg", "vd") or "id" not in fields:
            raise ValueError(f"{path}: expected a gate or drain voltage sweep and drain current")
        volts = np.empty((len(rows), 4))
        for j, key in enumerate(("vd", "vg", "vs", "vb")):
            volts[:, j] = fields[key] if key in fields else bias[key]
        curve = dict(temperature=temperature, volts=volts, id=fields["id"])
        if "ig" in fields:
            curve["ig"] = fields["ig"]
        curves.append(curve)
    if not curves:
        raise ValueError(f"{path}: no measurement blocks")
    return Measurement(path, name[0][5], temperature, instance, curves)


def measurements(pdk, polarity):
    """Iterate over the kit's LV DC measurements, including repeated geometries."""
    if polarity not in ("n", "p"):
        raise ValueError("polarity must be n or p")
    folder = Path(pdk)/f"libs.doc/meas/MOS/SG13_{polarity}mosXm1Y3"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for path in sorted(folder.glob("*~dc_idv*~*.mdm")):
        yield read_mdm(path)
