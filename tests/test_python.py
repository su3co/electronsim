"""Python API and examples."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import electronsim as es

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))


def test_op_dc_ac_tran():
    ckt = es.Circuit("V1 in 0 dc 2 ac 1 pulse(0 2 0 1n)\nR1 in out 1k\nR2 out 0 1k\nC1 out 0 1n\n")
    assert ckt.nodes == ["0", "in", "out"]
    assert ckt.op()["v(out)"] == pytest.approx(1.0)
    dc = ckt.dc("v1", 0, 4, 1)
    assert np.allclose(dc["v(out)"], [0, 0.5, 1, 1.5, 2])
    ac = ckt.ac("dec", 5, 1e3, 1e7)
    f3 = 1 / (2 * np.pi * 500 * 1e-9)
    assert np.allclose(ac["v(out)"], 0.5 / (1 + 1j * ac.frequency / f3), rtol=1e-9)
    tr = ckt.tran(10e-9, 3e-6)
    assert tr["v(out)"][-1] == pytest.approx(1 - np.exp(-3e-6 / 0.5e-6), abs=2e-3)
    tf = ckt.tf("v(out)", "v1")
    assert (tf["gain"], tf["output_resistance"]) == (pytest.approx(0.5), pytest.approx(500.0))
    with pytest.raises(KeyError, match="no signal"):
        ckt.op()["v(nope)"]
    with pytest.raises(RuntimeError, match="not defined"):
        es.Circuit("D1 a 0 missing\nR1 a 0 1k\n")


def test_parameters_and_monte_carlo():
    ckt = es.Circuit(".param r=1k\nV1 in 0 1\nR1 in out {r}\nR2 out 0 1k\n")
    assert ckt.op()["v(out)"] == pytest.approx(0.5)
    assert ckt.with_params(r=3e3).op()["v(out)"] == pytest.approx(0.25)
    mc = es.Circuit(".param r={gauss(1k, 0.1, 1)}\nV1 in 0 1\nR1 in out {r}\nR2 out 0 1k\n").monte_carlo(500, "op", signals=["v(out)"])
    v = mc["v(out)"][:, 0]
    assert v.shape == (500,) and 0.02 < v.std() < 0.03 and not mc.failed


def test_noise():
    ckt = es.Circuit("V1 in 0 dc 0 ac 1\nR1 in out 10k\nR2 out 0 10k\n")
    n = ckt.noise("v(out)", "v1", "dec", 2, 10, 1e3)
    assert np.allclose(n["onoise"], 4 * 1.380649e-23 * 300.15 * 5e3, rtol=1e-9)
    assert np.allclose(n["inoise"], 4 * 1.380649e-23 * 300.15 * 20e3, rtol=1e-9)


def test_examples():
    import bandgap_monte_carlo
    import cmos_inverter
    import crystal_oscillator

    r = cmos_inverter.run()
    assert 1.2 < r["threshold"] < 1.7 and r["gain"] > 10 and 1e-12 < r["tphl"] < 200e-12 and 1e-12 < r["tplh"] < 300e-12
    r = bandgap_monte_carlo.run(800)
    assert r["nominal"] == pytest.approx(50e-6, rel=0.03)
    assert r["sigma"] == pytest.approx(r["predicted"], rel=0.15)
    r = crystal_oscillator.run()
    assert r["fs"] == pytest.approx(r["fs_exact"], rel=1e-4) and r["fp"] == pytest.approx(r["fp_exact"], rel=1e-4)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_agreement_with_ngspice():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_ngspice.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
