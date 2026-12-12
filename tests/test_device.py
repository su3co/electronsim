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


def test_quantized_gate_cv_and_charge_are_available_in_contact_order():
    layers = [{"material": "oxide", "thickness": 2.5e-7}, {"material": "silicon", "thickness": 1.5e-5, "acceptors": 5e17}]
    r = device.stack(4.2, layers, device.sweep("top", [0.59, 0.60, 0.61]),
                     physics={"quantum": True, "mobility_model": "surface", "interface_traps": {"donor": {"uniform": 1e10}}},
                     controls={"carriers": "none", "capacitance": True})
    assert r.capacitance().shape == (3, 2, 2)
    np.testing.assert_allclose(r.capacitance("top"), r.capacitance()[:, 0, 0])
    np.testing.assert_allclose(r.capacitance("top", "bottom"), -r.capacitance("top"), rtol=1e-8)
    assert r.capacitance("top")[1] == pytest.approx((r.charge("top")[2] - r.charge("top")[0]) / 0.02, rel=0.003)
    assert np.all(r.effective_mobility() > 0) and np.all(r.effective_field("hole") >= 0)
    with pytest.raises(KeyError):
        r.charge("missing")
    with pytest.raises(ValueError, match="carrier"):
        r.effective_mobility("proton")


def test_mobility_models_and_opt_in_capacitance():
    layer = [{"material": "silicon", "thickness": 1e-4, "donors": 1e16}]
    r = device.stack(4.2, layer, [{}], physics={"mobility_model": "bulk"})
    assert r.effective_mobility()[0] > 1e4
    with pytest.raises(ValueError, match="controls"):
        r.capacitance()
    with pytest.raises(RuntimeError):
        device.stack(4.2, layer, [{}], physics={"mobility_model": "unknown"})
    with pytest.raises(RuntimeError):
        device.stack(4.2, layer, [{}], physics={"interface_traps": {"acceptor": {"edge": 1e13}}})


def test_surface_charge_scatterers_reduce_hole_mobility_in_a_reversed_stack():
    layers = [{"material": "silicon", "thickness": 1.5e-5, "donors": 1e17},
              {"material": "insulator", "permittivity": 3.9, "thickness": 3e-7}]
    gate = [{"bottom": -1.6}]
    controls = {"carriers": "none"}
    ideal = device.stack(4.2, layers, gate, controls=controls)
    defects = device.stack(4.2, layers, gate, controls=controls, physics={"surface_scatterers": 1e12})
    assert 0 < defects.effective_mobility("hole")[0] < ideal.effective_mobility("hole")[0]
    np.testing.assert_allclose(defects.charge("bottom"), ideal.charge("bottom"), rtol=1e-10)


def test_polarity_selects_the_complementary_channel():
    spec = dict(temperature=77, bias=[{"drain": -0.01}, {"gate": -0.6}])
    p = device.mosfet(**spec, polarity="p")
    assert p.current("drain")[-1] < 0
    np.testing.assert_array_equal(p.current("drain"), device.mosfet(**spec, channel="p").current("drain"))


def test_back_bias_controls_a_depleted_film():
    film = device.soi(4.2, device.sweep("back", [-0.1, 0.1], gate=0.6, drain=0.01),
                      film_thickness=6e-7, buried_oxide=2e-6, mosfet={"polarity": "n"})
    assert film.contacts == ["source", "drain", "gate", "back"]
    assert film.current("drain")[1] > film.current("drain")[0]


@pytest.mark.parametrize("sign", [1, -1])
def test_transfer_figures_agree_with_hand_interpolation(sign):
    def curve(vds, shift):
        points = []
        for gate, amps in [(0., 1e-9), (0.1, 1e-8), (0.3, 1e-6)]:
            points.append({"bias": {"source": 0., "gate": sign*(gate-shift), "drain": sign*vds},
                           "terminals": [{"contact": "drain", "current": sign*amps, "ln_current": np.log(amps)}]})
        return device.Result({"grid": [1, 1], "points": points[::-1]})

    low = curve(0.1, 0.)
    f = low.figures(window=(1e-9, 1e-7))
    assert low.threshold() == pytest.approx(sign*0.2)
    assert low.threshold(method="maximum_gm") == pytest.approx(sign*(0.1-0.2/99-0.05))
    assert low.swing(window=(1e-9, 1e-7)) == pytest.approx(100.)
    np.testing.assert_allclose(low.transconductance(), [9e-8, 4.95e-6])
    np.testing.assert_allclose(low.gm_over_id(), sign*np.array([180/11, 990/101]))
    assert (f["on_current"], f["off_current"]) == (sign*1e-6, sign*1e-9)
    assert low.dibl(curve(0.6, 0.05)) == pytest.approx(0.1)


def test_temperature_table_uses_the_same_bias_curves_as_result():
    spec = {"temperature": 300, "structure": {"soi": {}}, "bias": device.sweep("gate", [0., 0.4, 0.8], drain=0.05)}
    table = device.temperature_sweep(spec, [300, 77], high_vds=0.1)
    assert [row["temperature"] for row in table] == [300, 77]
    for row in table:
        low = device.run(dict(spec, temperature=row["temperature"]))
        high = device.run(dict(spec, temperature=row["temperature"], bias=device.sweep("gate", [0., 0.4, 0.8], drain=0.1)))
        np.testing.assert_allclose(row["figures"]["gm"], low.transconductance())
        assert row["dibl"] == pytest.approx(low.dibl(high))


def test_frequency_and_time_outputs_keep_contact_order():
    layers = [{"material": "oxide", "thickness": 5e-7}, {"material": "silicon", "thickness": 2e-5, "donors": 1e18}]
    r = device.stack(300, layers, [{}, {"top": 0.01}], physics={"incomplete_ionization": False, "recombination": False},
                     controls={"capacitance": True, "frequencies": [1e3, 1e6],
                               "transient": {"duration": 2e-10, "tolerance": 2e-5}})
    assert r.admittance().shape == (2, 2, 2, 2)
    np.testing.assert_allclose(r.gate_capacitance("top")[:, 0], r.capacitance("top"), rtol=0.01)
    np.testing.assert_array_equal(r.admittance("top", "bottom"), r.admittance()[:, :, 0, 1])
    assert np.isnan(r.cutoff_frequency()).all()
    trace = r.transient()
    assert np.all(np.diff(trace["time"]) > 0) and trace["time"][-1] == 2e-10
    assert trace["transferred"][-1, 0] == pytest.approx(np.diff(r.charge("top"))[0], rel=0.01)


def test_the_lattice_reports_its_spatial_temperature_and_heat_flow():
    result = device.stack(4.2, [{"material": "silicon", "thickness": 1e-4, "donors": 1e19}], [{"top": 0.005}],
                          controls={"thermal": {"contacts": {"bottom": 0.01}}})
    t = result.lattice_temperature()
    h = result.heat()[0]
    assert t.shape == (1, *result.grid[::-1]) and t.max() > t.min() > 4.2
    assert h["terminal_power"] == pytest.approx(h["joule_power"], rel=0.01)
    assert h["heat_out"]["bottom"] == pytest.approx(h["terminal_power"], rel=0.01)
