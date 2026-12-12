"""`electronsim.device`: the device simulator from Python."""

import math

import numpy as np
import pytest

from electronsim import device

Q = 1.602176634e-19
TEXTBOOK = {"mobility_model": "constant", "statistics": "boltzmann", "incomplete_ionization": False, "velocity_saturation": False, "recombination": False}


def test_a_resistor_obeys_ohm():
    """A bar of n-type silicon 1 um thick: the current density is q mu n V / L."""
    r = device.stack(300.0, [{"material": "silicon", "thickness": 1e-4, "donors": 1e17}], [{"a": 0.01}], physics=TEXTBOOK, top="a", bottom="b")
    assert r.contacts == ["a", "b"]
    expected = Q * 400.0 * 1e17 * 0.01 / 1e-4
    np.testing.assert_allclose(r.current("a"), [expected], rtol=1e-9)
    np.testing.assert_allclose(r.current("a") + r.current("b"), [0.0], atol=1e-9 * expected)
    np.testing.assert_allclose(r.log10_current("a"), [math.log10(expected)], rtol=1e-9)


def test_a_cold_transistor_is_swept_from_python():
    """A gate sweep at 4.2 K with band tails: the current below threshold is
    far under the smallest double and still has a size, the swing is the few
    mV per decade the tails leave, and the transistor turns on."""
    gate = np.linspace(0.0, 1.2, 25)
    r = device.mosfet(4.2, [{"drain": 0.05}] + device.sweep("gate", gate), physics={"tail_width": 0.0035})
    assert len(r) == 26 and r.contacts == ["source", "drain", "gate", "body"]
    np.testing.assert_allclose(r.voltage("gate")[1:], gate)
    np.testing.assert_allclose(r.voltage("drain"), 0.05)
    off, on = r.log10_current("drain")[1], r.current("drain")[-1]
    assert off < -30 and r.current("drain")[1] < 1e-30
    assert 1e-5 < on < 1e-3
    assert 5.0 < r.swing() < 60.0
    assert "26 bias points" in repr(r)


def test_what_the_simulator_does_not_know_is_refused():
    with pytest.raises(RuntimeError, match="unknown field"):
        device.mosfet(300.0, [], gate=1)
    with pytest.raises(RuntimeError, match="contact"):
        device.mosfet(300.0, [{"well": 1.0}])
    r = device.mosfet(300.0, [{"drain": 0.05}])
    with pytest.raises(KeyError, match="no contact named 'well'"):
        r.current("well")


def test_a_specification_is_plain_data():
    spec = {"temperature": 77.0, "structure": {"mosfet": {"gate_length": 180e-7}}, "bias": [{"drain": 0.05}, {"gate": 1.0}]}
    r = device.run(spec)
    assert r.grid[0] > 10 and r.grid[1] > 10
    assert r.current("drain")[1] > 1e-6
    assert r.points[1]["effort"]["factorisations"] > 0
