"""`electronsim.device`: the device simulator from Python."""

import json
import math
import os
from pathlib import Path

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
    np.testing.assert_allclose(r.capacitance("bottom", "top"), -r.capacitance("top"), rtol=1e-6, atol=0.)
    assert r.capacitance("top")[1] == pytest.approx((r.charge("top")[2] - r.charge("top")[0]) / 0.02, rel=0.003)
    assert np.all(r.effective_mobility() > 0) and np.all(r.effective_field("hole") >= 0)
    with pytest.raises(KeyError):
        r.charge("missing")
    with pytest.raises(ValueError, match="carrier"):
        r.effective_mobility("proton")


def test_the_capacitance_of_a_junction_is_that_of_its_depletion_layer():
    # Sze and Ng, Physics of Semiconductor Devices, 3rd ed., section 2.2: an
    # abrupt junction has 1/C^2 = 2 (Vbi - V - 2kT/q)/(q eps N) with
    # 1/N = 1/Na + 1/Nd, a straight line in the voltage.
    q, eps, doping, thickness = 1.602176634e-19, 11.7 * 8.8541878128e-14, 1e17, 1e-4
    layers = [{"material": "silicon", "thickness": thickness, "max_spacing": 5e-7, "acceptors": doping},
              {"material": "silicon", "thickness": thickness, "max_spacing": 5e-7, "donors": doping}]
    r = device.stack(300., layers, [{"p": -v} for v in (0., 1., 2.)], top="p", bottom="n",
                     physics={"statistics": "boltzmann", "incomplete_ionization": False, "recombination": False, "permittivity": 11.7},
                     controls={"capacitance": True})
    gate = device.stack(300., [{"material": "oxide", "thickness": 5e-7}, *layers[:1]], [{}])
    assert r.ohmic_contacts == ["p", "n"] and gate.ohmic_contacts == ["bottom"]
    c = r.capacitance("p")
    np.testing.assert_allclose(np.diff(1 / c**2), 4 / (q * eps * doping), rtol=0.005, atol=0.)
    np.testing.assert_allclose(r.capacitance().sum(axis=1), 0., rtol=0., atol=1e-6 * c.min())
    np.testing.assert_allclose(r.capacitance("p", "n"), r.capacitance("n", "p"), rtol=1e-6, atol=0.)
    with pytest.warns(RuntimeWarning, match="ohmic contact"):
        r.charge("p")
    gate.charge("top")


def test_a_change_of_the_linear_solver_is_reported(monkeypatch):
    out = {"grid": [2, 2], "points": [], "solver_fallback": "GMRES stalled"}
    monkeypatch.setattr(device._core, "device_run", lambda spec: json.dumps(out))
    with pytest.warns(RuntimeWarning, match="GMRES stalled. Sparse LU took over"):
        assert device.run({}).solver_fallback == "GMRES stalled"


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
    np.testing.assert_allclose(r.charge_response()[:, 0, 0], r.capacitance()[:, 0], atol=0., rtol=0.01)
    np.testing.assert_allclose(r.admittance()[:, 0].imag/(2*np.pi*1e3), r.capacitance(), atol=0., rtol=0.01)
    np.testing.assert_array_equal(r.charge_response("top"), r.charge_response()[:, :, 0, 0])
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


def test_the_biased_transistor_reaches_unit_short_circuit_current_gain():
    freq = np.logspace(6, 12, 7)
    r = device.mosfet(4.2, [{"drain": 0.05, "gate": 0.7}],
                      controls={"frequencies": freq.tolist(), "capacitance": True})
    y = r.admittance()[0]
    np.testing.assert_allclose(y.sum(axis=1), 0., atol=1e-8*np.max(np.abs(y)))
    np.testing.assert_allclose(r.gate_capacitance("gate")[:, 0], r.capacitance("gate"), rtol=0.01)
    gain = np.abs(r.admittance("drain", "gate")[0] / r.admittance("gate")[0])
    i = np.flatnonzero((gain[:-1] >= 1.) & (gain[1:] < 1.))[0]
    expected = np.interp(0., np.log(gain[i:i+2][::-1]), np.log(freq[i:i+2][::-1]))
    assert r.cutoff_frequency()[0] == pytest.approx(np.exp(expected))


def test_a_frozen_substrate_relaxes_on_its_own_time_scale():
    layers = [{"material": "oxide", "thickness": 3e-6},
              {"material": "silicon", "thickness": 1.5e-5, "acceptors": 5e17}]
    bias = [{"top": -0.5}, {"top": -0.49}]
    for duration in [1., 1e20]:
        result = device.stack(4.2, layers, bias, controls={"transient": {"duration": duration, "tolerance": 1e-5}})
        trace = result.transient()
        static_change = np.diff(result.charge("top"))[0]
        fraction = trace["transferred"][-1, 0]/static_change
        assert trace["time"][-1] == duration
        if duration == 1.:
            assert 0.35 < fraction < 0.45
        else:
            assert fraction == pytest.approx(1., rel=0.01)


def test_a_silicon_oxide_heat_boundary_has_a_nonnegative_resistivity():
    layers = [{"material": "silicon", "thickness": 1e-5, "donors": 1e18},
              {"material": "oxide", "thickness": 1e-6}]
    thermal = {"contacts": {"bottom": 0}, "interface_resistivity": 2e-4}
    r = device.stack(4.2, layers, [{}], controls={"thermal": thermal})
    np.testing.assert_allclose(r.lattice_temperature(), 4.2)
    with pytest.raises(RuntimeError, match="interface_resistivity"):
        device.stack(4.2, layers, [{}], controls={"thermal": dict(thermal, interface_resistivity=-1.)})


def test_discrete_interface_trap_has_its_charge_variance_and_relaxation_corner():
    q = 1.602176634e-19
    vt = 8.617333262e-5*300
    cox = 3.9*8.8541878128e-14/1e-6
    tau = 1e-4
    corner = 1/(2*np.pi*tau)
    level = {"density": 1e8, "depth": 0.15}
    layers = [{"material": "oxide", "thickness": 1e-6},
              {"material": "silicon", "thickness": 1e-5, "donors": 1e17}]
    r = device.stack(300, layers, [{"top": -0.15}], physics={"incomplete_ionization": False,
                     "recombination": False, "interface_traps": {"acceptor": {"level": level}, "time_constant": tau}},
                     controls={"frequencies": [corner/1000, corner, corner*10], "capacitance": True, "noise": {"spatial": True}})
    surface = -0.15-r.charge("top")[0]/cox
    f = 1/(1+np.exp((-level["depth"]-surface)/vt))
    partition = 1-r.capacitance("top")[0]/cox
    plateau = 4*tau*q*q*level["density"]*f*(1-f)*partition**2
    charge_psd = r.noise("top", source="interface_traps")[0].real/(2*np.pi*r.frequencies())**2
    np.testing.assert_allclose(charge_psd/plateau, [1., 0.5, 1/101], rtol=0.05)
    np.testing.assert_allclose(r.noise(spatial=True).sum(axis=(2, 3)), r.noise(), rtol=1e-10)


def test_channel_diffusion_and_distributed_traps_follow_the_long_channel_limits():
    q = 1.602176634e-19
    kt = 8.617333262e-5*300
    ph = {"mobility_model": "constant", "incomplete_ionization": False,
          "recombination": False, "velocity_saturation": False}
    freqs = [1., 10., 100., 1000., 1e4]
    oxide = {"density": 1e17, "lambda": 1e-8, "depth": 3e-7, "tau0": 1e-9}
    r = device.mosfet(300, [{"gate": 0.6, "drain": 0.001}], physics=ph, gate_length=1e-4, overlap=0.,
                      controls={"frequencies": freqs, "noise": {"oxide_traps": oxide}})
    gain = abs(r.admittance("drain", "gate"))**2
    svg = r.noise("drain", source="oxide_traps").real/gain
    ideal = q*q*kt*oxide["lambda"]*oxide["density"]/(1e-8*(3.9*8.8541878128e-14/2.5e-7)**2*np.array(freqs))
    np.testing.assert_allclose(svg[0]/ideal, 1., rtol=0.2)
    assert abs(np.polyfit(np.log(freqs), np.log(svg[0]), 1)[0]+1) < 0.1
    np.testing.assert_allclose(r.gate_referred_noise(), r.noise("drain").real/gain)
    for t in [300, 4.2]:
        bias = [{"gate": 0.9}, {"drain": 0.8}] if t == 300 else [{"gate": 0.9}]
        r = device.mosfet(t, bias, physics=ph, gate_length=2e-4, controls={"frequencies": [1.], "noise": {}})
        thermal = 4*1.380649e-23*t*r.admittance("drain")[0, 0].real
        assert r.noise("drain")[0, 0].real/thermal == pytest.approx(1., rel=0.01)
        if t == 300:
            assert r.noise("drain")[1, 0].real/thermal == pytest.approx(2/3, rel=0.10)


def test_measured_arrays_recover_a_p_channel_card_and_report_fit_uncertainty():
    target = {"polarity": "p", "vth0": 0.46, "vth_linear": -0.10, "vth_gap": -0.04,
              "slope": 1.19, "tail_ev": 0.003, "beta0": 0.0033, "phonon": 0.8,
              "slope_room": 1.22, "phonon_power": 1.65, "coulomb": 0.65, "theta_phonon": 0.65,
              "theta": 0.6, "roughness": 1.2, "velocity": 0.9, "dibl": 0.025,
              "cox_wl": 3.8e-15, "overlap": 1.3e-16}
    curves = []
    for t in (4.2, 77., 300.):
        for vd in (-0.02, -0.4):
            v = np.array([[vd, vg, 0., 0.] for vg in np.linspace(0., -1.1, 22)])
            op = device.evaluate_ekv(target, t, v)
            curves.append({"temperature": t, "volts": v, "id": [p["id"] for p in op],
                           "cgg": [p["dq_dv"][1][1] for p in op]})
    fit = device.extract_ekv(curves, initial={"polarity": "p"}, width_um=2., length_um=.18, fit_gm_over_id=True)
    assert fit["converged"] and fit["card"]["polarity"] == "p"
    assert fit["card"]["width_um"] == 2. and fit["card"]["length_um"] == .18
    for k in target.keys() - {"polarity"}:
        assert fit["card"][k] == pytest.approx(target[k], rel=0.01, abs=0.)
        assert fit["standard_errors"][k] is not None
    assert {r["quantity"] for r in fit["residuals"]} == {"weak_current", "strong_current", "gate_capacitance", "gm_over_id"}
    assert max(abs(r["residual"]) for r in fit["residuals"]) < 1e-5
    with pytest.raises(RuntimeError, match="invalid measurement array"):
        device.extract_ekv([dict(curves[0], cgg=[1.])])


def test_an_soi_result_exports_the_back_contact_as_the_fourth_terminal():
    r = device.soi(77, [{"gate": 0.6, "drain": 0.02, "back": -0.1}], controls={"capacitance": True})
    curve = r.extraction_curve(capacitance=True)
    with pytest.raises(ValueError, match="temperature"):
        r.extraction_curve(300)
    assert curve["volts"] == [[0.02, 0.6, 0., -0.1]]
    assert curve["temperature"] == 77 and curve["id"] == list(r.current("drain"))
    assert curve["cgg"] == list(r.capacitance("gate"))


def test_the_example_cards_reproduce_the_default_on_currents_across_temperatures():
    # Signed µA at |Vgs| = 1.2 V and |Vds| = 50 mV from the grid-solver example.
    references = {"bulk-n": [56.60, 99.47, 122.51], "bulk-p": [-13.98, -29.41, -46.37],
                  "soi-n": [49.10, 98.50, 125.18]}
    cards = Path(__file__).resolve().parents[1] / "examples/data/cryo-ekv"
    # Centered grid derivative at |Vgs| = |Vds| = 0.8 V, in µS.
    conductance = {"bulk-n": [13.0574, 12.7729, 12.2790], "bulk-p": [4.5797, 6.3053, 7.8102],
                   "soi-n": [1.7508, 1.4918, 1.5397]}
    for name, currents in references.items():
        card = json.loads((cards / f"{name}.json").read_text())
        sign = -1 if name == "bulk-p" else 1
        for t, expected, gd in zip([300, 77, 4.2], currents, conductance[name]):
            point = device.evaluate_ekv(card, t, [[0.05*sign, 1.2*sign, 0., 0.]])[0]
            # The largest miss is the SOI card at 4.2 K, 10.02% low.
            assert point["id"]*1e6 == pytest.approx(expected, rel=0.105)
            sat = device.evaluate_ekv(card, t, [[.8*sign, .8*sign, 0., 0.]])[0]
            assert sat["did_dv"][0]*1e6 == pytest.approx(gd, rel=.2)


@pytest.mark.parametrize("polarity", ["n", "p"])
def test_the_circuit_sweep_and_four_terminal_ac_matrix_follow_the_card(polarity):
    from electronsim import Circuit
    root = Path(__file__).resolve().parents[1]/"examples/data/cryo-ekv"
    card = json.loads((root/f"bulk-{polarity}.json").read_text())
    sign = 1 if polarity == "n" else -1
    nodes = "dgsb"
    for t in (300., 77., 4.2, 1.):
        v = np.array([.09, .53, .01, -.02])*sign
        base = f'.temp {t-273.15:.15g}\nM1 d g s b cold w=2u l=250n m=3\n'
        model = f'.model cold CRYOEKV (file="bulk-{polarity}.json")\n'
        sources = lambda drive: "".join(f"V{n} {n} 0 {bias} ac {int(j==drive)}\n"
                                        for j,(n,bias) in enumerate(zip(nodes,v)))
        dc = Circuit(base+model+sources(0), base_dir=root).dc("vg", .10*sign, .90*sign, .025*sign)
        sweep = [device.evaluate_ekv(card,t,[[v[0],vg,v[2],v[3]]])[0]["id"] for vg in dc.sweep]
        np.testing.assert_allclose(-dc["i(vd)"], np.array(sweep)*6, rtol=1e-9, atol=1e-320)
        op = device.evaluate_ekv(card,t,[v])[0]
        for j in range(4):
            ckt = Circuit(base+device.ekv_model("cold",card)+"\n"+sources(j))
            ac = ckt.ac("lin",1,3e6,3e6)
            actual = -np.array([ac[f"i(v{n})"][0] for n in nodes])
            deriv = op["did_dv"][j]
            expected = np.array([deriv,0.,-deriv,0.])+2j*np.pi*3e6*np.array(op["dq_dv"])[:,j]
            np.testing.assert_allclose(actual,6*expected,rtol=1e-9,atol=1e-17)
        with pytest.raises(RuntimeError, match="differs from extracted length"):
            Circuit(base.replace("250n","251n")+model+sources(0), base_dir=root)


def test_the_four_circuit_charge_currents_conserve_charge_during_a_gate_ramp():
    from electronsim import Circuit
    # No channel current at Vds=0. The measured source currents are the
    # four charge currents, including those of the non-grounded body.
    nodes = "dgsb"
    card = dict(length_um=.25, overlap=2e-16)
    for t in (300., 4.2):
        ckt = Circuit(f".temp {t-273.15}\n"+device.ekv_model("cold",card)+"""
M1 d g s b cold
Vd d 0 0
Vg g 0 pwl(0 .15 10p .15 110p .75 120p .75)
Vs s 0 0
Vb b 0 -.03
""")
        tr = ckt.tran(2e-13,120e-12)
        currents = -np.array([tr[f"i(v{n})"] for n in nodes])
        np.testing.assert_allclose(currents.sum(axis=0),0,atol=2e-12)
        q = device.evaluate_ekv(card,t,[[0,vg,0,-.03] for vg in [.15,.75]])
        expected = np.subtract(q[1]["charge"],q[0]["charge"])
        flowed = ((currents[:,1:]+currents[:,:-1])*np.diff(tr.time)/2).sum(axis=1)
        np.testing.assert_allclose(flowed,expected,rtol=1e-3,atol=1e-20)


def test_equilibrium_channel_noise_and_width_scaled_flicker():
    from electronsim import Circuit
    for t in (300.,4.2):
        for vd in (0.,.05):
            for width in (1.,3.):
                card = dict(kf=1e-12)
                ckt = Circuit(f""".temp {t-273.15}
{device.ekv_model("cold",card)}
M1 d g 0 0 cold w={width}u
Vg g 0 .65 ac 1
Vbias supply 0 {vd}
R1 supply d 1k
""")
                op = ckt.op()
                p = device.evaluate_ekv(card,t,[[op["v(d)"],.65,0,0]])[0]
                freq=1e3
                r = ckt.noise("d","vg","lin",1,freq,freq)
                zsq = (1e-3+width*p["did_dv"][0])**-2
                gnoise = p["did_dv"][0] if vd==0 else p["noise_conductance"]
                assert r["onoise(m1:channel)"][0] == pytest.approx(4*1.380649e-23*t*width*gnoise*zsq,rel=1e-9,abs=1e-35)
                assert r["onoise(m1:flicker)"][0] == pytest.approx(width*1e-12*p["did_dv"][1]**2*zsq/freq,rel=1e-9,abs=1e-35)


def test_cold_circuits_switch_oscillate_and_bias_with_the_default_solver():
    import runpy
    example = runpy.run_path(str(Path(__file__).resolve().parents[1]/"examples/cryo_inverter.py"))
    # Independent crossing of signed currents of two diode-connected
    # grid devices. The compact circuit uses the same physical widths.
    for t,vm in [(300.,.3231485),(77.,.3639607),(4.2,.3713386),(1.,None)]:
        inv = example["inverter"](t)
        if vm is not None:
            assert abs(inv["vm"]-vm)<.020
            gain = {300.: -81.327, 77.: -187.463, 4.2: -224.055}
            assert inv["gain"] == pytest.approx(gain[t], rel=.2)
        assert inv["gain"] < -1 and inv["static_at_switch"]>0
        assert inv["dc"]["v(out)"][0]>.79 and inv["dc"]["v(out)"][-1]<.01
        osc = example["ring"](t)
        assert 5e8 < osc["frequency"] < 4e9 and 1e-15 < osc["energy"] < 1e-14
        analog = example["analog"](t)
        grid_current = {300.: 10.343, 77.: 10.282, 4.2: 10.276, 1.: 10.277}
        assert analog["mirror_current"] == pytest.approx(grid_current[t]*1e-6,rel=.02)
        assert analog["mirror_gain"] == pytest.approx(1.,rel=.02)
        assert analog["pair_vout"] == pytest.approx(.6,abs=1e-4)
        assert analog["pair_gain"]>1 and min(analog["pair_input_psd"],analog["mirror_input_psd"])>0


def test_compiled_verilog_a_matches_native_current_and_capacitance(tmp_path):
    import shutil
    import subprocess
    from electronsim import Circuit
    compiler = shutil.which("openvaf")
    if compiler is None:
        pytest.skip("openvaf is unavailable")
    cards = Path(__file__).resolve().parents[1]/"examples/data/cryo-ekv"
    library = tmp_path/"cryo_ekv.osdi"
    subprocess.run([compiler,str(cards/"cryo_ekv.va"),"-o",str(library)],check=True)
    for pol,sign in [("n",1),("p",-1)]:
        card = json.loads((cards/f"bulk-{pol}.json").read_text())
        native = device.ekv_model("cold",card)+"\nM1 d g s b cold w=2u"
        params = " ".join(f"{k}={v}" for k,v in card.items() if k!="polarity")
        external = f".model cold cryo_ekv polarity={sign} {params}\nN1 d g s b cold w=2u"
        for t in [300.,77.,4.2]:
            for vd in [0.,-.05,.05]:
                common = f".temp {t-273.15}\nVd d 0 {vd*sign}\nVg g 0 {.6*sign} ac 1\nVs s 0 0\nVb b 0 0\n"
                a,b = Circuit(common+native),Circuit(common+external,osdi=[library])
                assert b.op()["i(vd)"] == pytest.approx(a.op()["i(vd)"],rel=1e-6,abs=1e-20)
                names = [f"i(v{k})" for k in "dgsb"]
                x,y = [c.ac("lin",1,1e6,1e6).signals(names) for c in (a,b)]
                np.testing.assert_allclose(x.real,y.real,rtol=1e-6,atol=1e-18)
                np.testing.assert_allclose(x.imag,y.imag,rtol=1e-6,atol=1e-18)


def test_band_edge_noise_has_its_own_relaxation_time_and_occupancy_variance():
    layers = [{"material":"oxide","thickness":1e-6},
              {"material":"silicon","thickness":1e-5,"donors":1e17}]
    tau,edge_tau = 1e-4,1e-3
    corner = 1/(2*np.pi*edge_tau)
    frequencies = np.array([corner/1000,corner,10*corner])
    # Dilute states leave the electrode partition essentially independent
    # of frequency, so each charge spectrum measures its own Lorentzian.
    def sample(edge_time):
        band = dict(uniform=1e8,edge=1e9,width=.035,level={"depth":.15,"density":1e7})
        if edge_time is not None:
            band["edge_time_constant"] = edge_time
        return device.stack(300,layers,[{"top":-.15}],physics={"incomplete_ionization":False,
            "recombination":False,"interface_traps":{"acceptor":band,"time_constant":tau}},
            controls={"frequencies":frequencies.tolist(),"capacitance":True,"noise":{}})
    result = sample(edge_tau)
    def charge_psd(r,source):
        return r.noise("top",source=source)[0].real/(2*np.pi*frequencies)**2
    edge = charge_psd(result,"band_edge_traps")
    base = charge_psd(result,"interface_traps")
    for psd,time in [(edge,edge_tau),(base,tau)]:
        np.testing.assert_allclose(psd/psd[0],1/(1+(2*np.pi*frequencies*time)**2),rtol=.01)
    oxide_c = 3.9*8.8541878128e-14/1e-6
    psi = -.15-result.charge("top")[0]/oxide_c
    energies = np.linspace(-1.12,0.,20001)
    f = 1/(1+np.exp((energies-psi)/(.025852)))
    integrand = 1e9*np.exp(energies/.035)*f*(1-f)
    variance = np.sum((integrand[1:]+integrand[:-1])*np.diff(energies)/2)
    plateau = 4*edge_tau*Q**2*variance*(1-result.capacitance("top")[0]/oxide_c)**2
    assert edge[0] == pytest.approx(plateau,rel=.01,abs=0.)
    # Identical kinetics recombine to the former single trap spectrum.
    split,shared = sample(tau),sample(None)
    np.testing.assert_allclose(charge_psd(split,"band_edge_traps")+charge_psd(split,"interface_traps"),
                               charge_psd(shared,"interface_traps"),rtol=1e-10,atol=0.)


def test_model_line_overrides_participate_in_parameter_sweeps_and_monte_carlo():
    from electronsim import Circuit
    cards = Path(__file__).resolve().parents[1]/"examples/data/cryo-ekv"
    ckt = Circuit(""".temp -268.95
.param vt={agauss(.31,.001,1)}
.model cold cryoekv file="bulk-n.json" vth0={vt}
M1 d g 0 0 cold
Vd d 0 .05
Vg g 0 .6
""",base_dir=cards)
    assert abs(ckt.with_params(vt=.30).op()["i(vd)"]) > abs(ckt.with_params(vt=.32).op()["i(vd)"])
    runs = ckt.monte_carlo(16,"op",signals=["i(vd)"],seed=41)
    assert not runs.failed and runs["i(vd)"][:,0].std()>0


def test_slow_edge_states_delay_the_gate_charge_and_preserve_terminal_balance():
    layers = [dict(material="oxide",thickness=1e-6),dict(material="silicon",thickness=1e-5,donors=1e17)]
    early = []
    for tau in [2e-10,2e-9]:
        band = dict(uniform=2e11,edge=2e13,width=.035,edge_time_constant=tau)
        result = device.stack(300,layers,[{"top":-.15},{"top":-.145}],
            physics={"interface_traps":{"time_constant":2e-10,"acceptor":band},
                     "recombination":False,"incomplete_ionization":False},
            controls={"carriers":"none","transient":{"duration":2e-8,"tolerance":1e-6}})
        trace = result.transient()
        q = trace["charge"][:,0]
        early.append(np.interp(3e-10,trace["time"],q))
        np.testing.assert_allclose(trace["transferred"].sum(axis=1),0.,atol=1e-19)
        assert q[-1] == pytest.approx(result.charge("top")[-1],rel=1e-5,abs=0.)
    assert early[0]-early[1]>1e-11


def test_surface_implant_equal_to_substrate_preserves_the_uniform_channel():
    biases = [{"drain": .05, "gate": .65}]
    uniform = device.mosfet(300., biases)
    same = device.mosfet(300., biases, channel_doping=5e17)
    np.testing.assert_allclose(same.current("drain"), uniform.current("drain"), rtol=1e-10)
    with pytest.raises(RuntimeError, match="implant depth"):
        device.mosfet(300., biases, channel_doping=8e17, implant_depth=-1.)


def test_counterdoped_junction_pockets_raise_the_channel_barrier():
    bias = [{"gate": .3, "drain": .05}]
    geometry = dict(gate_length=100e-7, junction_spacing=3e-7, growth=1.4)
    base = device.mosfet(300., bias, **geometry)
    pocket = device.mosfet(300., bias, **geometry, pocket_doping=2e18,
                           pocket_reach=30e-7, pocket_depth=30e-7)
    assert 0 < pocket.current("drain")[0] < base.current("drain")[0]


def test_process_saturation_velocity_scale_changes_high_field_drive():
    from electronsim import device
    section = dict(structure=dict(gate_length=.13e-4,growth=1.5,
                                  surface_spacing=1e-7,junction_spacing=4e-7))
    v=[[1.2,1.2,0.,0.]]
    for t in (300.,77.):
        typical=device.grid_current(section,t,v)[0]
        slow=device.grid_current(dict(section,physics=dict(saturation_velocity_scale=.7)),t,v)[0]
        assert 0 < slow < typical
    with pytest.raises((RuntimeError,ValueError),match="saturation_velocity_scale"):
        device.grid_current(dict(section,physics=dict(saturation_velocity_scale=0.)),300.,v)


@pytest.mark.parametrize("polarity", ["n","p"])
def test_independent_instance_offsets_change_threshold_and_drive_only(polarity):
    from electronsim import Circuit
    root=Path(__file__).resolve().parents[1]/"examples/data/cryo-ekv"
    card=json.loads((root/f"bulk-{polarity}.json").read_text())
    sign=1 if polarity=="n" else -1
    model=device.ekv_model("cold",card)
    for temp in (300.,4.2):
        circuit=Circuit(f""".temp {temp-273.15}
{model}
M1 d1 g 0 0 cold delvto=-.012 factuo=1.03
M2 d2 g 0 0 cold
Vg g 0 {sign*.65}
V1 d1 0 {sign*.8}
V2 d2 0 {sign*.8}
""")
        op=circuit.op()
        shifted=dict(card,vth0=card["vth0"]-.012,beta0=card["beta0"]*1.03)
        for source,params in (("v1",shifted),("v2",card)):
            expected=device.evaluate_ekv(params,temp,[[sign*.8,sign*.65,0.,0.]])[0]["id"]
            assert -op[f"i({source})"]==pytest.approx(expected,rel=1e-9,abs=1e-30)
    with pytest.raises(RuntimeError,match="finite and positive"):
        Circuit(model+"\nM1 d g 0 0 cold factuo=0")


def test_joint_calibration_uses_a_separate_grid_at_each_drawn_length():
    from electronsim import device
    section=dict(structure=dict(polarity="n",gate_length=1.3e-5,width=1e-4,
                                junction_spacing=5e-7,surface_spacing=1e-7,growth=1.4,coarsest=.12),barrier_shift=.02)
    biases=[[.05,.5,0.,0.],[.05,.8,0.,0.]]
    longer=dict(section,structure=dict(section["structure"],gate_length=section["structure"]["gate_length"]+3.7e-5))
    currents=[*device.grid_current(section,300.,biases),*device.grid_current(longer,300.,biases)]
    knobs=[dict(parameter="barrier_shift",initial=.025,min=-.05,max=.08,step=.0005)]
    data=section,300.,biases*2,currents,knobs
    result=device.calibrate_mosfet(*data,length_offsets_cm=[0.,0.,3.7e-5,3.7e-5])
    assert result["converged"] and result["section"]["barrier_shift"]==pytest.approx(.02,abs=1e-5)
    assert "generation" not in result["section"]["physics"]
    with pytest.raises(RuntimeError,match="length offsets"):
        device.calibrate_mosfet(*data,length_offsets_cm=[0.])

def test_extracted_channel_spectra_scale_with_width_and_reverse_with_the_drain():
    from electronsim import Circuit
    data=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo"
    for polarity,sign in [("n",1),("p",-1)]:
        card=json.loads((data/f"{polarity}mos.json").read_text())
        voltage=np.array([.6,.8,0.,0.])*sign
        a,b=device.evaluate_ekv(card,77,[voltage,voltage[[2,1,0,3]]])
        for key in ("white_drain_noise","flicker_drain_noise_1hz"):
            assert a[key]>0 and b[key]==pytest.approx(a[key],rel=1e-12,abs=0)
        c=Circuit(device.ekv_model("dut",card)+f"\n.temp {77-273.15}\nVg g 0 {sign*.8} ac 1\n"
                  f"Vd d 0 {sign*.6}\nM1 d g 0 0 dut w=20u l=.13u\nHo out 0 Vd 1")
        r=c.noise("out","vg","lin",1,100.,100.)
        assert r["onoise(m1:channel)"][0] == pytest.approx(2*a["white_drain_noise"],rel=1e-9,abs=0)
        assert r["onoise(m1:flicker)"][0] == pytest.approx(2*a["flicker_drain_noise_1hz"]/100,rel=1e-9,abs=0)


def test_room_noise_calibration_keeps_equilibrium_and_the_device_grid():
    data=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo"
    for pol,sign in [("n",1),("p",-1)]:
        card=json.loads((data/f"{pol}mos.json").read_text())
        bias=np.array([[0,.8,0,0],[.6,.8,0,0]])*sign
        for mode,table in [(0,"white_ratio"),(1,"room_white_ratio")]:
            eq,driven=device.evaluate_ekv(dict(card,noisemod=mode),300,bias)
            assert eq["white_drain_noise"]==pytest.approx(4*1.380649e-23*300*eq["did_dv"][0],rel=1e-12,abs=0)
            noise=card["noise"]
            ratios=np.asarray(noise[table]).reshape(-1,len(noise["drain"]),len(noise["gate"]))
            factor=ratios[-1,noise["drain"].index(.6),noise["gate"].index(.8)]
            assert driven["white_drain_noise"]/(4*1.380649e-23*300*driven["noise_conductance"])==pytest.approx(factor)
        with pytest.raises(RuntimeError,match="noisemod"):
            device.evaluate_ekv(dict(card,noisemod=2),300,bias)


@pytest.mark.parametrize("polarity,sign",[("n",""),("p","-")])
def test_a_current_biased_transistor_has_the_white_noise_of_the_kit_at_room_temperature(polarity,sign):
    # A diode-connected transistor fed by a current source, 300 K. S_id/(2 q I) of the kit's own model
    # (IHP-Open-PDK, cornerMOSlv.lib mos_tt, PSP 103.6 compiled by OpenVAF) in ngspice 45.2:
    #   .temp 26.85
    #   iref 0 b dc 1.25u ac 1
    #   x1 b b 0 0 sg13_lv_nmos w=2u l=1u ng=1
    #   ac lin 1 F F / noise v(b) iref lin 1 F F       S_id = onoise_spectrum^2 / |v(b)|^2
    # at F = 100 kHz and 100 MHz, less the 1/f part that the two frequencies give.
    kit={("n",.5,2):(.8193,.4798,.1879),("n",.5,10):(.9207,.7336,.3768),("n",1.,2):(.7431,.3784,.1362),
         ("n",1.,10):(.9018,.6356,.2886),("n",.13,2):(.8140,.6151,.2972),
         ("p",.5,2):(1.1786,.5306,.1743),("p",.5,10):(1.5907,.9478,.3806),("p",1.,2):(1.0001,.3979,.1166),
         ("p",1.,10):(1.5214,.7652,.2758),("p",.13,2):(1.3559,.8426,.3596)}
    from electronsim import Circuit
    data=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo"
    for (pol,length,width),factors in kit.items():
        if pol!=polarity:
            continue
        for current,factor in zip((1.25e-6,1.25e-5,1.25e-4),factors):
            c=Circuit(f'.include "sg13_lv.spice"\n.temp 26.85\nIref 0 b dc {sign}{current} ac 1\n'
                      f"X1 b b 0 0 sg13_lv_{pol}mos w={width}u l={length}u\n",base_dir=data)
            gain=abs(complex(c.ac("lin",1,1e8,1e8)["v(b)"][0]))**2
            r=c.noise("b","iref","lin",1,1e8,1e8)
            white=sum(r[k][0] for k in r.names if k.startswith("onoise(") and ":flicker)" not in k)/gain
            assert white/(2*1.602176634e-19*current)==pytest.approx(factor,rel=.12,abs=0.),(length,width,current)


def test_cold_white_noise_uses_the_measured_suppression_and_chord_resistance():
    data=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo"
    for pol,sign in [("n",1),("p",-1)]:
        card=json.loads((data/f"{pol}mos.json").read_text())
        for t,factor in [(4.,.29),(77.,.29+73/96*.07),(100.,.36)]:
            eq,op,reverse=device.evaluate_ekv(card,t,sign*np.array([[0,.8,0,0],[.1,.8,0,0],[0,.8,.1,0]]))
            thermal=4*1.380649e-23*t
            assert eq["white_drain_noise"]==pytest.approx(thermal*eq["did_dv"][0],rel=1e-12,abs=0)
            denom=2*1.602176634e-19*abs(op["id"])+thermal*op["did_dv"][0]**2*.1/abs(op["id"])
            assert op["white_drain_noise"]/denom==pytest.approx(factor,rel=1e-12,abs=0)
            assert reverse["white_drain_noise"]==pytest.approx(op["white_drain_noise"],rel=1e-12,abs=0)


def test_measured_flicker_transfers_the_input_referred_ratio_at_matched_inversion():
    data=Path(__file__).resolve().parents[1]/"examples/data/sg13-cryo"
    for pol,sign,flat,warm,cold in [("n",1,3.8/3.1,2.,3.6),("p",-1,5.7/5.4,29.9,10.1)]:
        card=json.loads((data/f"{pol}mos.json").read_text())
        bias=sign*np.array([[1.2,.8,0,0]])
        def coefficient(op):
            return op["flicker_drain_noise_1hz"]/op["did_dv"][1]**2
        rt=device.evaluate_ekv(card,300,bias)[0]
        for t in (4.2,77.):
            op=device.evaluate_ekv(card,t,bias)[0]
            x=abs(op["id"]/op["did_dv"][1])
            ratio=flat*((1+cold*x)/(1+warm*x))**2
            assert coefficient(op)/coefficient(rt)==pytest.approx(ratio**((300-t)/295.8),rel=1e-12,abs=0)


def test_halving_the_mosfet_mesh_preserves_the_contacts_and_doubles_the_interval_counts():
    spec=dict(physics=TEXTBOOK,coarsest=.3,growth=1.8,junction_spacing=8e-7,surface_spacing=4e-7)
    base=device.mosfet(300.,[{}],**spec)
    fine=device.mosfet(300.,[{}],mesh_divisions=2,**spec)
    local=device.mosfet(300.,[{}],overlap_divisions=2,**spec)
    assert local.contacts==fine.contacts==base.contacts
    assert all(a<b<c for a,b,c in zip(base.grid,local.grid,fine.grid))
    window=device.mosfet(300.,[{}],mesh_window=dict(x=[1e-5,1.01e-5],depth=1e-8,divisions=2),**spec)
    assert all(a<b for a,b in zip(base.grid,window.grid))
    nested=device.mosfet(300.,[{}],mesh_window=[dict(x=[1e-5,1.01e-5],depth=1e-8,divisions=2),
                         dict(x=[1e-5,1.005e-5],depth=5e-9,divisions=4)],**spec)
    assert all(a<b for a,b in zip(window.grid,nested.grid))
    with pytest.raises(RuntimeError,match="mesh_window"):
        device.mosfet(300.,[{}],mesh_window=dict(x=[0.,1.],depth=1e-8,divisions=2),**spec)
    with pytest.raises(RuntimeError,match="overlap_divisions"):
        device.mosfet(300.,[{}],overlap_divisions=0,**spec)
    assert fine.grid==tuple(2*(n-1)+1 for n in base.grid)
    with pytest.raises(RuntimeError,match="mesh_divisions"):
        device.mosfet(300.,[{}],mesh_divisions=0,**spec)


def test_every_library_geometry_selects_two_noise_descriptions_and_preserves_equilibrium():
    root=Path(__file__).resolve().parents[1]/"examples"/"data"/"sg13-cryo"
    for folder in [root,*(root/p for p in ["ss","ff","sf","fs"])]:
        paths=sorted(folder.glob("[np]mos*.json"))
        assert len(paths)==12
        for path in paths:
            card=json.loads(path.read_text())
            assert card["noisemod"]==1
            sign=1 if card["polarity"]=="n" else -1
            bias=[[0.,sign*.8,0.,0.],[sign*.6,sign*.8,0.,0.]]
            values=[]
            for mode in [0,1]:
                at_zero,at_bias=device.evaluate_ekv(dict(card,noisemod=mode),4.2,bias)
                assert at_zero["white_drain_noise"]/(4*1.380649e-23*4.2*at_zero["noise_conductance"])==pytest.approx(1.)
                assert at_bias["flicker_drain_noise_1hz"]>0.
                values.append(at_bias["white_drain_noise"])
            assert abs(values[1]/values[0]-1.)>.01


@pytest.mark.parametrize("temperature",[300.,77.,4.2])
def test_three_dimensional_transport_reduces_to_the_planar_current_and_charge_derivatives(temperature):
    args=dict(width=1e-4,growth=1.55,coarsest=.2,oxide_lines=2,surface_spacing=1e-7,junction_spacing=3e-7,
              controls=dict(capacitance=True,tolerance=2e-8),physics=dict(tail_width=.0035))
    bias=device.sweep("gate",[.3,.5,.7,.9,1.1],drain=.05)
    xy=device.mosfet(temperature,bias,**args)
    args["controls"]["device"]=os.environ.get("ELECTRONSIM_TEST_DEVICE","auto")
    xyz=device.extruded_mosfet(temperature,bias,planes=3,**args)
    assert xyz.grid==(*xy.grid,3) and xyz.contacts==xy.contacts
    np.testing.assert_allclose(xyz.current("drain"),xy.current("drain"),rtol=1e-6,atol=0)
    for a,b in zip(xy.capacitance(),xyz.capacitance()):
        np.testing.assert_allclose(b,a,rtol=1e-6,atol=0.)


def test_the_extruded_transistor_has_the_planar_pulse_times_currents_and_transfers():
    args=dict(width=5e-6,gate_length=40e-7,depth=25e-7,well_length=15e-7,spacer=3e-7,
              overlap=2e-7,junction_depth=9e-7,well_doping=2e19,growth=1.55,coarsest=.2,
              oxide_lines=2,surface_spacing=1e-7,junction_spacing=3e-7,
              controls=dict(device="cpu",linear_solver="lu",tolerance=1e-10,
                            transient=dict(duration=5e-13,tolerance=2e-5)))
    levels=[dict(drain=.05,gate=.5),dict(gate=.6)]
    a=device.mosfet(300.,levels,**args).transient()
    b=device.extruded_mosfet(300.,levels,planes=3,**args).transient()
    np.testing.assert_array_equal(b["time"],a["time"])
    for field in ("current","transferred"):
        np.testing.assert_allclose(b[field],a[field],rtol=2.3e-11,atol=0.)


def test_a_saved_transient_recovers_the_reservoir_charge_from_its_terminal_balance():
    trace=[dict(time=0.,bias=[0.],charge=[3.],current=[0.],transferred=[0.]),
           dict(time=1.,bias=[1.],charge=[5.],current=[7.],transferred=[9.])]
    loaded=device.Result(dict(grid=[2],points=[],transient=trace)).transient()
    np.testing.assert_array_equal(loaded["transferred"],[[0.],[9.]])
    np.testing.assert_array_equal(loaded["injected"],[[0.],[7.]])


def test_the_wire_gate_returns_its_charge_over_a_pulse_cycle():
    v=np.linspace(.40,.42,5)
    static=device.wire(300.,device.sweep("gate",v,drain=.01),spacing=3e-7,
                       controls=dict(device="cpu",linear_solver="lu",capacitance=True))
    cv=(v[-1]-v[0])/12*np.dot([1,4,2,4,1],static.capacitance("gate"))
    backend=os.environ.get("ELECTRONSIM_TEST_DEVICE","auto")
    hold=2e-11
    r=device.wire(300.,[dict(gate=.4,drain=.01),dict(gate=.42),dict(gate=.4)],spacing=3e-7,
                  controls=dict(device=backend,linear_solver="gmres",profile=True,tolerance=1e-10,
                                transient=dict(duration=hold,tolerance=2e-5)))
    t=r.transient()
    p=r.run_profile()["transient"]
    assert p["accepted_steps"]==len(t["time"])-1 and p["rejected_steps"]>0
    assert p["linear"]["krylov_iterations"]>=p["linear"]["linear_solves"]>0
    if backend.startswith(("vulkan:","cuda:")):
        assert p["device"]==backend and p["linear"]["device_submissions"]>0
    gate=r.contacts.index("gate")
    peak=np.flatnonzero(t["time"]==hold).item()
    assert t["transferred"][peak,gate]==pytest.approx(cv,rel=.01,abs=0.)
    assert abs(t["transferred"][-1,gate])<1e-7*abs(cv)
    np.testing.assert_array_equal(t["injected"][:,gate],0.)
    np.testing.assert_allclose(t["transferred"]-t["injected"],t["charge"]-t["charge"][0],
                               atol=1e-11*abs(cv),rtol=0.)
    np.testing.assert_allclose(t["transferred"].sum(axis=1),0.,atol=1e-11*abs(cv))
    assert abs(t["transferred"][-1].sum()-(t["charge"][-1]-t["charge"][0]).sum())<1e-7*abs(cv)


def test_the_gated_wire_has_three_contacts_and_rejects_unsupported_quantum_physics():
    r=device.wire(300.,[dict(gate=.4,drain=.01)])
    assert len(r.grid)==3 and r.contacts==["source","drain","gate"]
    assert r.current("drain")[0]>0.
    with pytest.raises(RuntimeError,match="classical isothermal"):
        device.wire(300.,[{}],physics=dict(quantum=True))


@pytest.mark.parametrize("temperature",[300.,4.2])
def test_the_wire_iterative_jacobian_reproduces_lu_currents_and_contact_capacitances(temperature):
    bias=[dict(gate=.45,drain=.001)]
    physics=dict(tail_width=.0035)
    def solve(method):
        return device.wire(temperature,bias,physics=physics,controls=dict(
            capacitance=True,tolerance=1e-8,linear_solver=method,profile=True))
    direct,iterated=solve("lu"),solve("gmres")
    for contact in direct.contacts:
        np.testing.assert_allclose(iterated.current(contact),direct.current(contact),rtol=1e-7,atol=1e-24)
    for a,b in zip(direct.capacitance(),iterated.capacitance()):
        assert np.max(abs(a-b))<1e-8*np.max(abs(a))
    report=iterated.linear_profile()[0]
    assert report["linear_solves"]>0 and report["krylov_iterations"]>0
    assert all(report[field]>0 for field in ("assembly_seconds","factor_seconds","solve_seconds"))
    assert direct.linear_profile()[0]["krylov_iterations"]==0

    whole=iterated.run_profile()
    assert whole["device"]==direct.run_profile()["device"]=="cpu"
    assert report["device_submissions"]==report["device_host_waits"]==0
    assert whole["equilibrium"]["linear_solves"]>0
    steps=whole["bias_steps"][0]
    assert any(not step["requested"] for step in steps) and steps[-1]["requested"]
    assert sum(step["accepted"] for step in steps)==iterated.points[0]["effort"]["steps"]
    assert sum(step["linear"]["newton_iterations"] for step in steps)==report["newton_iterations"]
    assert sum(step["seconds"] for step in steps)<=whole["bias_seconds"]


def test_an_automatic_volume_runs_on_the_cpu_with_no_gpu_driver(tmp_path):
    import subprocess
    import sys
    # Adapter enumeration is cached per process. Hide every Vulkan ICD and
    # every CUDA device before import.
    env=dict(os.environ,VK_DRIVER_FILES=str(tmp_path/"missing-icd.json"),
             VK_ICD_FILENAMES=str(tmp_path/"missing-icd.json"),CUDA_VISIBLE_DEVICES="")
    script="""from electronsim import device
import numpy as np
r=device.wire(300.,[dict(drain=.001)],spacing=.5e-7,controls=dict(profile=True))
p=r.run_profile()
assert np.prod(r.grid)>=48000 and r.current('drain')[0]>0.
assert p['device']=='cpu' and ('Vulkan' in p['device_reason'] or 'GPU' in p['device_reason'])
assert not p['device_buffers']
"""
    subprocess.run([sys.executable,"-c",script],env=env,check=True)


def test_volume_device_selection_rejects_an_unavailable_adapter():
    # a GPU this machine has not, or an interface this build has not: the refusal names the string
    for name,reason in [("vulkan:999999","no Vulkan volume solve|was requested"),("cuda:999999","no CUDA volume solve|was requested")]:
        with pytest.raises(RuntimeError,match=reason) as refusal:
            device.wire(300.,[{}],controls=dict(device=name))
        assert name in str(refusal.value)
    # an Apple GPU has no double precision, on any build
    with pytest.raises(RuntimeError,match='"metal:0".*double precision'):
        device.wire(300.,[{}],controls=dict(device="metal:0"))
    for name in ("gpu","vulkan:x",""):
        with pytest.raises(RuntimeError,match="unknown device") as refusal:
            device.wire(300.,[{}],controls=dict(device=name))
        assert repr(name).replace("'",'"') in str(refusal.value) and "cpu" in str(refusal.value)
    # a planar structure has no volume solve to put on a GPU
    with pytest.raises(RuntimeError,match="requires a volume grid|no Vulkan volume solve"):
        device.mosfet(300.,[{}],controls=dict(device="vulkan:0"))


@pytest.mark.parametrize("t",[300.,4.2])
def test_biased_uniform_bar_noise_is_independent_of_the_mesh(t):
    length=2.**-13
    conductance=Q*400.*1e17/length
    for segments in (8,16,32):
        dx=length/segments
        layer=dict(material="silicon",donors=1e17,thickness=length,spacing=dx,max_spacing=dx)
        r=device.stack(t,[layer],device.sweep("top",[0.,.02,.1,-.1]),physics=TEXTBOOK,
                       controls=dict(carriers="n",frequencies=[1.],noise={}))
        assert r.grid==(2,segments+1)
        np.testing.assert_allclose(r.noise("top")[:,0].real,4*1.380649e-23*t*conductance,rtol=.01,atol=0.)


def test_refined_noise_linearizes_the_loaded_terminal_voltages():
    section=dict(structure=dict(mesh_divisions=2,width=1e-4,growth=1.6,coarsest=.22,oxide_lines=2,
                                junction_spacing=5e-7,surface_spacing=2e-7),physics=TEXTBOOK,
                 access_ohm_um=20.,barrier_shift=.035)
    external=.12
    r=device.grid_spectrum(section,300.,[[external,.65,0.,0.]],[1.],noise={},fields=True)
    shift=20.*r.current("drain")[0]
    bias=dict(drain=external-shift,source=shift,gate=.65-section["barrier_shift"])
    direct=device.mosfet(300.,[bias],**section["structure"],physics=TEXTBOOK,controls=dict(frequencies=[1.],noise={},fields=True))
    np.testing.assert_allclose(r.current("drain"),direct.current("drain"),rtol=1e-6)
    np.testing.assert_allclose(r.noise("drain"),direct.noise("drain"),rtol=1e-6,atol=0.)

    np.testing.assert_allclose(r.fields()["potential"],direct.fields()["potential"],atol=1e-9,rtol=0.)
    np.testing.assert_array_equal(r.axes[1],direct.axes[1])


def test_volume_sizing_checks_finer_meshes_after_an_over_budget_band(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    from cryo_volume import largest_wire_spacing, wire_points
    spacings=np.geomspace(.05,3.,2049)
    budget=2**20
    def planned(spec):
        h=spec["structure"]["wire"]["spacing"]*1e7
        return budget-1 if wire_points(h) in (684,828) else budget+1
    monkeypatch.setattr(device,"volume_solver_bytes",planned)
    controls=dict(device="vulkan:0",linear_solver="gmres")
    assert wire_points(largest_wire_spacing(spacings,controls,6,budget))==828


def test_equilibrium_noise_equals_the_dissipative_admittance_on_each_terminal():
    # Short junctions and the cold surface channel put the drain contact's
    # local conductivity many orders above its weak-inversion conductance.
    section=dict(structure=dict(gate_length=11.33e-6,width=1e-3,well_length=8e-6,
                 oxide_thickness=2.65e-7,junction_depth=4.04e-6,overlap=2.63e-6,
                 substrate_doping=1.76e17,channel_doping=1.36e18,implant_depth=3e-6,
                 spacer=1.5e-6,surface_spacing=2e-8,junction_spacing=2e-7,growth=1.32,coarsest=.07),
                 physics=dict(tail_width=.003,surface_scatterers=4e11,
                              interface_traps=dict(acceptor=dict(edge=4e13,width=.0125))),
                 barrier_shift=.0688)
    for temperature in (300.,77.,4.2):
        for divisions in (1,2,4):
            section["structure"]["mesh_divisions"]=divisions
            r=device.grid_spectrum(section,temperature,[[0.,.4,0.,0.],[0.,1.2,0.,0.]],[1.],noise={})
            g=r.admittance()[:,0].real.diagonal(axis1=-2,axis2=-1)
            thermal=r.noise()[:,0].real.diagonal(axis1=-2,axis2=-1)/(4*1.380649e-23*temperature)
            assert np.all(g>0.)
            np.testing.assert_allclose(g,thermal,rtol=1e-5,atol=0.)


@pytest.mark.parametrize("spacing,patch,length",[(1.7e-7,4,20e-7),(.97e-7,8,30e-7),(1.3e-7,6,9e-7)])
def test_wire_memory_plan_matches_allocations_across_partial_patches(spacing,patch,length):
    adapter=os.environ.get("ELECTRONSIM_TEST_DEVICE")
    if not adapter or adapter=="auto":
        pytest.skip("requires an explicit GPU")
    geometry=dict(spacing=spacing,gate_length=length,height=5.1e-7,width=7.3e-7)
    controls=dict(device=adapter,linear_solver="gmres",patch_size=patch,profile=True)
    spec=dict(temperature=300.,structure=dict(wire=geometry),controls=controls,bias=[dict(drain=.001)])
    size=device.volume_solver_bytes(spec)
    profile=device.run(spec).run_profile()
    buffers=profile["device_buffers"]
    # On Vulkan the final readback is staged on the device: the full coupled
    # solution, count and status. CUDA reads straight from the vectors.
    # The aligned basis is exactly 33 vectors plus at most eight padding bytes.
    rows=buffers["coupled.arnoldi"]//(33*8)
    assert size==sum(buffers.values())+(rows*8+12 if adapter.startswith("vulkan:") else 0)


@pytest.mark.parametrize("temperature",[300.,77.,4.2])
@pytest.mark.parametrize("polarity",["n","p"])
def test_volume_ac_and_noise_reproduce_the_planar_matrices_and_obey_nyquist(temperature,polarity,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    from cryo_volume import spectrum_parity
    spectrum_parity(temperature,polarity)


def test_volume_noise_maps_sum_over_three_axes_and_use_all_oxide_faces():
    oxide={"density":1e17,"lambda":1e-8,"depth":3e-7,"tau0":1e-9}
    r=device.wire(300.,[dict(gate=.65,drain=.01)],spacing=3e-7,
                  controls=dict(frequencies=[1.,1e6],noise=dict(spatial=True,oxide_traps=oxide),profile=True))
    spatial=r.noise("drain",spatial=True)
    assert spatial.shape==(1,2,*r.grid[::-1])
    np.testing.assert_allclose(spatial.sum(axis=(2,3,4)),r.noise("drain"),rtol=2.3e-11,atol=0.)
    assert np.all(r.noise("drain",source="oxide_traps").real>0)
    assert r.gate_referred_noise().shape==(1,2)
    p=r.run_profile()
    assert p["device"]=="cpu" and 0<p["ac_seconds"]+p["noise_seconds"]<=p["observables_seconds"]
    # Rotating a rectangular wire interchanges its transverse face pairs.
    # The integrated oxide spectrum is invariant under that rotation.
    controls=dict(frequencies=[1.],noise=dict(oxide_traps=oxide))
    def rotated(width,height):
        return device.wire(300.,[dict(gate=.65,drain=.01)],width=width,height=height,spacing=2e-7,
                           physics=TEXTBOOK,controls=controls).noise("drain",source="oxide_traps")
    np.testing.assert_allclose(rotated(6e-7,10e-7),rotated(10e-7,6e-7),rtol=2.3e-11,atol=0.)


def test_the_wire_white_drain_spectrum_converges_on_two_meshes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"examples"))
    from cryo_volume import wire_spectrum
    np.testing.assert_allclose(wire_spectrum(1.5),wire_spectrum(.75),rtol=.05,atol=0.)


@pytest.mark.parametrize("temperature",[300.,77.,4.2])
def test_equilibrium_wire_noise_includes_the_loss_in_relaxing_interface_charge(temperature):
    traps=dict(time_constant=1e-6,acceptor=dict(uniform=1e11))
    r=device.wire(temperature,[dict(gate=.65)],physics=dict(tail_width=.0035,interface_traps=traps),
                  controls=dict(frequencies=[1.,1e6],noise={},tolerance=1e-9))
    conductance=r.admittance().real.diagonal(axis1=-2,axis2=-1)
    psd=r.noise().real.diagonal(axis1=-2,axis2=-1)
    assert np.all(conductance>0) and np.all(r.noise("drain",source="interface_traps").real>0)
    np.testing.assert_allclose(psd,4*1.380649e-23*temperature*conductance,rtol=2.3e-11,atol=0.)


def test_confined_states_resolve_a_degenerate_box_and_normalize_each_envelope():
    axis = np.linspace(0., 12e-7, 11)
    r = device.confined_states([axis]*3, np.zeros((11,11,11)), masses=[1.]*3, states=4)
    h = axis[1]
    kinetic = 3.80998211e-16/h**2
    e1, e2 = 4*kinetic*np.sin(np.pi*np.array([1,2])/20)**2
    np.testing.assert_allclose(r.levels()[0], [3*e1]+[2*e1+e2]*3, rtol=1e-7)
    waves = r.wavefunctions()[0].reshape(4,-1)*h**1.5
    np.testing.assert_allclose(waves@waves.T, np.eye(4), atol=2e-12)


def test_confined_states_respect_oxide_faces_and_an_off_grid_wall():
    axes = [np.array([0.,1.,2.5,4.,6.,9.])*1e-7, np.arange(5)*1e-7, np.arange(5)*1e-7]
    x,y,z = axes
    band = .002*(z[:,None,None]/1e-7)*(x[None,None,:]/1e-7)+np.zeros((5,5,6))
    silicon = np.ones((4,4,5), dtype=bool)
    silicon[:,:,-1] = False
    r = device.confined_states(axes, band, states=3, region=[(.4e-7,x[-1]),(y[0],y[-1]),(z[0],z[-1])], silicon=silicon)
    w = r.wavefunctions()[0]
    assert np.all(w[:,:,:,4:] == 0)
    # Independent pointwise finite differences on the surviving nodes.
    for e, u in zip(r.levels()[0], w):
        hpsi = band*u
        for i in [1,2,3]:
            a, b = x[i]-max(x[i-1],.4e-7), x[i+1]-x[i]
            hpsi[:,:,i] -= 2*3.80998211e-16/.19*((u[:,:,i+1]-u[:,:,i])/b-(u[:,:,i]-u[:,:,i-1])/a)/(a+b)
        for axis,mass in [(0,.19),(1,.916)]:
            hpsi -= 3.80998211e-16/(mass*1e-14)*(np.roll(u,-1,axis)+np.roll(u,1,axis)-2*u)
        inside = np.s_[1:-1,1:-1,1:4]
        assert np.max(abs((hpsi-e*u)[inside])) < 1e-7*np.max(abs(e*u))


def test_dot_gate_responses_follow_screened_poisson_and_sum_to_one():
    bias = dict(plunger=.17, barrier_left=.07, barrier_right=.07, lead_left=.19, lead_right=.19)
    r = device.quantum_dot(4.2, [bias, {"plunger":.170001}, {"plunger":.17, "source":1e-6}])
    alpha = r.lever_arms()[0,0]
    np.testing.assert_allclose(alpha.sum(), 1., atol=1e-10, rtol=0)
    shifts = -(r.levels()[1:,0]-r.levels()[0,0])/1e-6
    np.testing.assert_allclose(shifts, alpha[[r.contacts.index("plunger"), r.contacts.index("source")]], rtol=2e-4)
    assert r.charging_energies()[0,0,0] > 0
    assert r.potential().shape == (3, *r.grid[::-1])


def test_a_symmetric_pair_has_reciprocal_charging_and_half_splitting():
    bias = dict(left=.19, right=.19, barrier=.055, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07)
    r = device.quantum_dot(4.2, [bias], double=True)
    u = r.charging_energies()[0]
    np.testing.assert_allclose(u, u[::-1,::-1], rtol=1e-8)
    assert 0 < u[0,1] < u[0,0]
    np.testing.assert_allclose(r.lever_arms().sum(axis=2), 1., atol=1e-10, rtol=0)
    np.testing.assert_allclose(r.tunnel_couplings()[0], np.diff(r.levels()[0,:2])[0]/2, rtol=1e-9)


def test_stationary_tunnelling_resolves_spin_multiplicity_and_reverses_the_current():
    kt = 8.617333262e-5*4.2
    eps = np.array([-2.,0.,np.log(2.)/2,1.])
    rates = (1e6,2e6)
    out = device.sequential_tunnelling([0.],50*kt,4.2,-kt*eps,[-kt,0.,kt],rates=rates,degeneracy=2)
    g = Q*2e6/3/kt/(1.5+np.exp(-eps)+.5*np.exp(eps))
    np.testing.assert_allclose(out["conductance"][1],g,rtol=1e-8)
    assert np.all(out["current"][0]<0) and np.all(out["current"][1]==0) and np.all(out["current"][2]>0)


def test_stability_counts_the_three_ground_states_around_a_triple_point():
    b = dict(left=.19,right=.19,barrier=.055,lead_left=.16,lead_right=.16,barrier_left=.07,barrier_right=.07)
    r = device.quantum_dot(4.2,[b],double=True)
    a = np.column_stack([r.lever_arms(g)[0] for g in ("left","right")])
    origin = np.array([b["left"],b["right"]]) + np.linalg.solve(a,r.points[0]["site_energies"])
    for energy,charge in [([.0001,.0001],(0,0)), ([-.0001,.0001],(1,0)), ([.0001,-.0001],(0,1))]:
        l,h = origin-np.linalg.solve(a,energy)
        np.testing.assert_array_equal(device.stability_diagram(r,[l],[h])[0,0],charge)


def test_a_single_dot_diamond_uses_the_lever_arms_of_its_reference_bias():
    b = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19,drain=.0003)
    r = device.quantum_dot(4.2,[b])
    a = r.lever_arms("plunger")[0,0]
    gate = b["plunger"]+r.levels()[0,0]/a
    out = device.diamonds(r,[gate],[b["drain"]],rates=(1e6,2e6))
    ref = device.sequential_tunnelling(r.levels()[0]-r.levels()[0,0],r.charging_energies()[0,0,0],4.2,
            [0.],[b["drain"]],alpha_drain=0.,degeneracy=2,rates=(1e6,2e6))
    np.testing.assert_allclose(out["current"],ref["current"],rtol=1e-10)


def test_overlapping_gates_hold_independent_voltages_and_screen_the_upper_plate():
    # An explicit full-span footprint can differ from the nominal grid edge by one ulp.
    span = np.nextafter(np.array([-41e-7,41e-7]),0.).tolist()
    layers = [dict(thickness=5e-7, permittivity=3.9, gates=[dict(name="shield")]),
              dict(thickness=4e-7, material="al2o3", gates=[dict(name="plunger",x=span)])]
    r = device.quantum_dot(4.2, [dict(shield=.16, plunger=.10), dict(plunger=.12)],
                           gate_layers=layers, spacing=5e-7, states=1)
    assert np.max(abs(r.lever_arms("plunger"))) < 1e-10
    np.testing.assert_allclose(r.levels()[0], r.levels()[1], atol=1e-12)
    x,y,z = r.axes
    field = r.potential()[1]-r.potential()[0]
    np.testing.assert_allclose(field[:,0,:], .02, atol=1e-12)
    np.testing.assert_allclose(field[:,np.argmin(abs(y+5e-7)),:], 0., atol=1e-12)
    layers[0]["gates"][0]["x"] = [-9e-7,9e-7]
    r = device.quantum_dot(4.2, [dict(shield=.16,plunger=.10)], gate_layers=layers, spacing=5e-7, states=1)
    assert r.lever_arms("plunger")[0,0] > 1e-4


def test_a_local_dielectric_reproduces_a_whole_slab_and_changes_the_gate_response():
    bias = dict(plunger=.17)
    layer = dict(thickness=5e-7, permittivity=3.9, gates=[dict(name="plunger", x=[-8e-7,8e-7])])
    opts = dict(states=1,spacing=6e-7)
    def alpha(**changes):
        return device.quantum_dot(4.2,[bias],gate_layers=[dict(layer,**changes)],**opts).lever_arms("plunger")
    uniform = alpha()
    np.testing.assert_allclose(alpha(permittivity=1.,dielectric_regions=[dict(permittivity=3.9)]),uniform)
    assert alpha(permittivity=1.)[0,0] < uniform[0,0]
    partly = alpha(permittivity=1.,dielectric_regions=[dict(x=[-8e-7,8e-7],permittivity=3.9)])
    assert alpha(permittivity=1.)[0,0] < partly[0,0] < uniform[0,0]


def test_island_relaxes_at_fixed_charge_and_one_rigid_orbital_costs_u():
    b = dict(plunger=.17, barrier_left=.07, barrier_right=.07, lead_left=.19, lead_right=.19)
    opts = dict(spacing=4e-7, vertical_spacing=2e-7, island=dict(electrons=1))
    rigid = device.quantum_dot(.1,[b],states=1,**opts)
    u = rigid.charging_energies()[0,0,0]
    np.testing.assert_allclose(rigid.dot_capacitances().sum(axis=1), 1.602176634e-19/u, atol=0, rtol=1e-9)
    np.testing.assert_allclose(rigid.dot_capacitances(island=True), rigid.dot_capacitances(), atol=1e-28)
    np.testing.assert_allclose(rigid.addition_energies(),u,atol=1e-10)
    r = device.quantum_dot(.1,[b],states=7,**opts)
    totals = r.island_total_energies()[0]
    np.testing.assert_allclose(totals[:2],[0., r.levels()[0,0]], atol=1e-10)
    np.testing.assert_allclose(np.diff(totals,n=2),r.addition_energies(), atol=1e-10)
    assert 0 < r.addition_energies()[0] < u
    np.testing.assert_allclose(r.island_lever_arms().sum(axis=1),1,atol=1e-9)
    opts["island"] = dict(electrons=5)
    r = device.quantum_dot(.1,[b],states=7,**opts)
    counts = r.island_electron_counts()
    assert counts.min() >= -1e-12
    np.testing.assert_allclose(counts.sum(),5.,atol=1e-10)


def test_dot_screening_compares_the_same_charge_probe_at_two_loads():
    bias = dict(plunger=.17, barrier_left=.07, barrier_right=.07, lead_left=.16, lead_right=.16)
    opts = dict(spacing=4e-7, reservoir="sheet", states=2)
    r = device.quantum_dot(4.2, [bias,bias], screening_load=1., **opts)
    energy, alpha = r.screening_response()
    np.testing.assert_allclose(energy[:,0], r.charging_energies()[:,0,0])
    np.testing.assert_allclose(alpha[:,0], r.lever_arms()[:,0])
    np.testing.assert_allclose(alpha.sum(axis=-1), 1., atol=1e-9)
    assert np.all(energy > 0)
    np.testing.assert_allclose(energy[0],energy[1],atol=1e-12)
    assert abs(energy[0,1]-energy[0,0]) > 1e-10


@pytest.mark.parametrize("count",[1,5])
def test_an_adaptive_island_bounds_the_complete_orbital_basis(count):
    bias = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.16,lead_right=.16)
    opts = dict(region=[[-9e-7,9e-7],[0.,8e-7],[-9e-7,9e-7]],spacing=5e-7,vertical_spacing=2.5e-7)
    adaptive = device.quantum_dot(4.2,[bias],**opts,states=2,island=dict(electrons=count,adaptive_basis=True))
    size = len(adaptive.points[0]["orbitals"]["nodes"])
    full = device.quantum_dot(4.2,[bias],**opts,states=size,island=dict(electrons=count))
    error = adaptive.island_total_energies()-full.island_total_energies()
    assert np.all(error >= -3e-9)
    assert np.all(error <= adaptive.island_energy_bounds()+3e-9)
    np.testing.assert_allclose(adaptive.addition_energies(),full.addition_energies(),rtol=1e-5)


def test_floating_metal_disk_charge_and_transition_follow_total_energies():
    b = dict(plunger=.17, barrier_left=.07, barrier_right=.07, lead_left=.19, lead_right=.19)
    island = dict(electrons=8,metal_disk=dict(center=[0.,0.,0.],radius=8e-7))
    r = device.quantum_dot(.1,[b],states=1,island=island)
    np.testing.assert_allclose(r.island_electron_counts().sum(),8.,atol=1e-10)
    np.testing.assert_allclose(r.island_lever_arms().sum(),1.,atol=1e-9)
    assert r.addition_energies()[0] > 0


def test_rotated_oscillator_converges_on_the_general_hamiltonian():
    from itertools import product
    quanta = np.array([.003,.00387,.00483])
    mass = np.array([.19,.916,.24])
    springs = np.diag(quanta)
    springs[0,1] = springs[1,0] = .0002
    springs[0,2] = springs[2,0] = .0004
    d = np.diag(np.sqrt(quanta))
    frequencies = np.sqrt(np.linalg.eigvalsh(d @ springs @ d))
    ideal = sorted(np.dot(frequencies,np.array(t)+.5) for t in product(range(6),repeat=3))[:6]
    errors = []
    for n in (15,21):
        s = np.linspace(-4.5,4.5,n)
        x,y,z = s[None,None,:],s[None,:,None],s[:,None,None]
        band = (quanta[0]*x*x+quanta[1]*y*y+quanta[2]*z*z)/2+.0002*x*y+.0004*x*z
        axes = [s*length for length in np.sqrt(2*3.80998211e-16/(mass*quanta))]
        levels = device.confined_states(axes,band,masses=mass,states=6).levels()[0]
        errors.append(max(abs(levels/ideal-1)))
    assert errors[1] < .026 and 1.9 < np.log(errors[0]/errors[1])/np.log(20/14) < 2.2


def test_flat_interface_samples_the_normal_orbital_derivative():
    nm = 1e-7
    x = np.array([-2.,-.6,0.,1.,2.])*nm
    z = np.array([-2.,0.,2.])*nm
    length = 12*nm
    for n in (21,41):
        y = np.linspace(0.,length,n)
        r = device.confined_states((x,y,z),np.zeros((3,n,5)),states=2,interface_valleys=True)
        # Only normal excitations fit below the first lateral excitation.
        ky = np.arange(1,3)*np.pi/length
        exact = 2*2.16e-8*(1e-8)**2 * 2/length * ky**2
        np.testing.assert_allclose(r.valley_splittings()[0],exact*np.sinc(ky*y[1]/np.pi)**2,rtol=1e-7,atol=0)
        np.testing.assert_allclose(r.valley_splittings()[0],exact,rtol=.035,atol=0)


def test_computed_valleys_feed_each_orbital_and_localized_site():
    bias = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)
    r = device.quantum_dot(4.2,[bias,dict(bias,plunger=.20)],states=2,interface_valleys=True)
    v = r.valley_splittings()[0]
    assert np.all(v>0)
    assert np.all(r.valley_splittings()[1]>v)
    u = r.charging_energies()[0,0,0]
    ag,ad = (r.lever_arms(c)[0,0] for c in ("plunger","drain"))
    base = r.levels()[0]+ag*bias["plunger"]
    gate = [base[0]/ag,(base[0]+u)/ag]
    drain = [-.0005,.0005]
    result = device.diamonds(r,gate,drain,rates=[1e7,1e7],magnetic_field=.5)
    dz = .5*5.7883818e-5
    levels = (base[:,None]+np.column_stack((-v/2-dz,-v/2+dz,v/2-dz,v/2+dz))).ravel()
    ref = device.sequential_tunnelling(levels,u,4.2,gate,drain,rates=[1e7,1e7],alpha_gate=ag,alpha_drain=ad)
    np.testing.assert_allclose(result["current"],ref["current"],atol=1e-22,rtol=1e-6)
    del bias["plunger"]
    d = device.quantum_dot(4.2,[dict(bias,left=.19,right=.19,barrier=.055)],double=True,interface_valleys=True)
    sites = d.valley_splittings(sites=True)[0]
    np.testing.assert_allclose(sites,sites[::-1],rtol=1e-6)
    assert sites.sum() == pytest.approx(d.valley_splittings()[0,:2].sum())
    # Put the unsplit left orbital just above the reservoir. The lower
    # valley then lies below it, with the right site and second addition empty.
    a = d.lever_arms()[0][:,[d.contacts.index("left"),d.contacts.index("right")]]
    gates = .19+np.linalg.solve(a,d.points[0]["site_energies"]-np.array([sites[0]/4,.01]))
    np.testing.assert_array_equal(device.stability_diagram(d,[gates[0]],[gates[1]]),[[[1,0]]])
    np.testing.assert_array_equal(device.stability_diagram(d,[gates[0]],[gates[1]],valley_splitting=0),[[[0,0]]])


def test_spin_valley_transport_equals_an_explicit_spectrum_and_repeats_orbital_rates():
    levels = np.array([0.,.001])
    field,g,valley = 2.,1.8,.00035
    dz = 5.7883818e-5*field*g/2
    offsets = np.array([-dz,dz,valley-dz,valley+dz])
    rates = np.array([[1e6,4e6],[2e6,3e6]])
    args = (.006,1.,[0.,.006,.012],[-.001,0.,.002])
    calc = device.sequential_tunnelling(levels,*args,rates=rates,magnetic_field=-field,g_factor=g,valley_splitting=valley)
    ref = device.sequential_tunnelling((levels[:,None]+offsets).ravel(),*args,rates=np.repeat(rates,4,axis=1))
    for key in calc:
        np.testing.assert_allclose(calc[key],ref[key],rtol=1e-9,atol=1e-30)


def test_stability_fills_the_lower_spin_and_then_both_valleys():
    b = dict(left=.19,right=.19,barrier=.055,lead_left=.16,lead_right=.16,barrier_left=.07,barrier_right=.07)
    r = device.quantum_dot(.1,[b],double=True)
    a = np.column_stack([r.lever_arms(g)[0] for g in ("left","right")])
    e = r.points[0]["site_energies"]
    u = r.charging_energies()[0,0,0]
    field,valley = 1.,.00025
    dz = 5.7883818e-5*field
    for count,energy in [(0,2*dz),(1,dz/2),(2,-u-2*dz),(3,-2*u-valley),(4,-3*u-valley-2*dz)]:
        left,right = np.array([b["left"],b["right"]])+np.linalg.solve(a,e-np.array([energy,.1]))
        charge = device.stability_diagram(r,[left],[right],magnetic_field=field,valley_splitting=valley)
        np.testing.assert_array_equal(charge[0,0],[count,0])


def test_hubbard_exchange_equals_the_two_electron_fock_space_gap():
    from itertools import combinations
    b = dict(left=.19,right=.185,barrier=.055,lead_left=.16,lead_right=.16,barrier_left=.07,barrier_right=.07)
    r = device.quantum_dot(4.2,[b],double=True)
    t = r.tunnel_couplings()[0]
    u = r.charging_energies()[0]
    v = (u[0,1]+u[1,0])/2
    states = [sum(1 << i for i in pair) for pair in combinations(range(4),2)]
    for delta in [-.030,-.011,0.,.008,.030]:
        h = np.zeros((6,6))
        for j,state in enumerate(states):
            left = (state & 3).bit_count()
            right = 2-left
            h[j,j] = delta*(left-right)/2 + (left==2)*u[0,0] + (right==2)*u[1,1] + left*right*v
            for i in range(4):
                dest = i^2
                if state & (1<<i) and not state & (1<<dest):
                    parity = (state >> (min(i,dest)+1)) & 1
                    moved = state^(1<<i)^(1<<dest)
                    h[states.index(moved),j] = -t*(-1)**parity
        np.testing.assert_allclose(device.exchange_energy(r,delta), v-np.linalg.eigvalsh(h)[0],atol=1e-14)
    np.testing.assert_allclose(r.exchange_energy(), device.exchange_energy(r,-np.diff(r.points[0]["site_energies"])[0]))


def test_a_spin_field_sweep_keeps_its_two_states_through_zero():
    args = ([0.],.004,1.,[-.0001,.004],[0.,.0001])
    legacy_spin = device.sequential_tunnelling(*args,rates=(1e6,2e6),degeneracy=2)
    zero = device.sequential_tunnelling(*args,rates=(1e6,2e6),magnetic_field=0.)
    np.testing.assert_array_equal(zero["conductance"],legacy_spin["conductance"])
    with pytest.raises(ValueError,match="divisible by 4"):
        device.sequential_tunnelling(*args,rates=(1e6,2e6),valley_splitting=.0002,degeneracy=2)


def test_island_lever_arm_can_include_basis_and_screening_changes():
    b = dict(plunger=.17,barrier_left=.07,barrier_right=.07,lead_left=.19,lead_right=.19)
    r = device.quantum_dot(.1,[b,dict(plunger=.17001),dict(lead_left=.18)],states=3,island=dict(electrons=2))
    e = r.island_total_energies()
    expected = ((e[0,2]-e[0,1])-(e[1,2]-e[1,1]))/1e-5
    np.testing.assert_allclose(r.island_lever_arms("plunger",between=(0,1)),expected,rtol=1e-10)
    with pytest.raises(ValueError,match="only"):
        r.island_lever_arms("plunger",between=(0,2))


def test_high_orbitals_in_a_coupled_box_have_small_full_residuals():
    nm = 1e-7
    side = 8
    axis = np.arange(side)*nm
    z,y,x = np.indices((side,side,side))
    band = .0002*(x*y+y*z)+.0003*z
    r = device.confined_states([axis]*3,band,states=48,masses=[.19,.191,.192])
    u = r.wavefunctions()[0]*nm**1.5
    interior = u[:,1:-1,1:-1,1:-1]
    h = interior*band[1:-1,1:-1,1:-1]
    for axis_index,m in [(3,.19),(2,.191),(1,.192)]:
        second = np.roll(u,1,axis_index)+np.roll(u,-1,axis_index)-2*u
        h -= 3.80998211e-16/(m*nm**2)*second[:,1:-1,1:-1,1:-1]
    levels = r.levels()[0]
    residual = (h-interior*levels[:,None,None,None]).reshape(len(levels),-1)
    assert np.max(np.linalg.norm(residual,axis=1)) < 3e-8
    weights = interior.reshape(len(levels),-1)
    np.testing.assert_allclose(weights @ weights.T,np.eye(len(levels)),atol=1e-10)


def test_the_default_double_dot_keeps_its_outer_barrier_gates():
    # The first row of `examples/cryo_dot.py barrier`. Without the outer barrier gates the
    # coupling is 0.0851 meV.
    bias = dict(left=.19, right=.19, lead_left=.16, lead_right=.16, barrier_left=.07, barrier_right=.07, barrier=.08)
    r = device.quantum_dot(4.2, [bias], double=True)
    np.testing.assert_allclose(1000*r.tunnel_couplings()[0], 0.13854981, rtol=1e-5)


def test_dot_offset_uses_one_equilibrium_charge_transition():
    bias = dict(plunger=.22,barrier_left=.08,barrier_right=.08,lead_left=.23,lead_right=.23)
    opts = dict(states=2,spacing=6e-7,vertical_spacing=3e-7,reservoir="sheet")
    r = device.quantum_dot(4.2,[bias],flatband_offset=.04,**opts)
    shifted = device.quantum_dot(4.2,[{g:v-.04 for g,v in bias.items()}],**opts)
    np.testing.assert_allclose(r.potential(),shifted.potential(),atol=1e-12)
    positive = device.quantum_dot(4.2,[bias],flatband_offset=.04,fixed_interface_charge=1e11,**opts)
    assert positive.levels()[0,0] < r.levels()[0,0]
    raised={k:v+.08 for k,v in dict(bias,source=0.,drain=0.).items()}
    for n in [1,np.int64(2)]:
        f = device.calibrate_dot_offset(4.2,bias,transition=n,bracket=(-.2,.4),**opts)
        assert device.calibrate_dot_offset(4.2,raised,transition=n,bracket=(-.2,.4),**opts)==pytest.approx(f,rel=0.,abs=1e-10)
        check = device.quantum_dot(4.2,[bias],flatband_offset=f,island=dict(electrons=1,adaptive_basis=True),**opts)
        assert abs(np.diff(check.island_total_energies()[0])[n-1]) <= 1e-5
    with pytest.raises(ValueError,match="straddle"):
        device.calibrate_dot_offset(4.2,bias,transition=1,bracket=(-.2,-.1),**opts)
    with pytest.raises(ValueError,match="reservoir"):
        device.calibrate_dot_offset(4.2,dict(bias,drain=.01),transition=1,bracket=(-.2,.4),**opts)


def test_light_enters_both_carrier_equations_at_cryogenic_temperatures():
    layers = [dict(material="si", thickness=d, donors=max(n,0), acceptors=max(-n,0))
              for d,n in [(2e-5,1e17),(4e-4,0.),(2e-5,-1e17)]]
    for t in (300.,77.,4.2):
        result = device.stack(t, layers, [dict(top=.1)], physics=dict(TEXTBOOK, generation=1e20, recombination=True))
        assert result.points[0]["effort"]["retries"] == 0
        np.testing.assert_allclose(result.current("top"), Q*1e20*4.2e-4, rtol=.01)
        np.testing.assert_allclose(result.current("bottom"), -result.current("top"), rtol=1e-6)


def test_light_profiles_share_the_same_conserved_pair_rate():
    layers = [dict(material="si",thickness=1e-4,**{dop:1e16}) for dop in ("donors","acceptors")]
    def run(g):
        return device.stack(300,layers,[dict(top=.2)],physics=dict(TEXTBOOK,generation=g))
    uniform = run(1e20)
    count = math.prod(uniform.grid)
    for source in [dict(regions=[dict(rate=1e20,y=[0,2e-4])]),
                   dict(profile=dict(values=[1e20]*count)),
                   dict(profile=dict(axes=[[0,1],[0,2e-4]],values=[1e20]*4))]:
        np.testing.assert_allclose(run(source).current("top"),uniform.current("top"),rtol=2e-8)
    with pytest.raises(RuntimeError,match="axes must increase and cover"):
        run(dict(profile=dict(axes=[[0,.5],[0,2e-4]],values=[1]*4)))


def test_illuminated_junction_noise_and_modulated_current_use_the_pair_transfer():
    layers = [dict(material="si", thickness=d, donors=max(n,0), acceptors=max(-n,0))
              for d,n in [(2e-5,1e17),(4e-4,0.),(2e-5,-1e17)]]
    bias = [dict(top=.15)]
    def point(scale, controls):
        return device.stack(300,layers,bias,physics=dict(TEXTBOOK,generation=scale*1e20,recombination=True),controls=controls)
    r = point(1., dict(noise={},frequencies=[100.,1e10]))
    derivative = (point(1.01,{}).current("top")-point(.99,{}).current("top"))/.02
    np.testing.assert_allclose(r.optical_response("top")[:,0],derivative,rtol=2e-5)
    np.testing.assert_allclose(r.noise("top")[:,0].real,2*Q*abs(r.current("top")),rtol=.02)
    assert r.noise("top",source="generation")[0,0].real > 0
    assert abs(r.optical_response("top")[0,1]) < abs(derivative[0])/2


@pytest.mark.parametrize("temperature,alpha", [
    (300.,[24100.,2790.,64.]),
    (77.,[12387.9821,1589.3037,7.978121]),
])
def test_absorbed_light_reproduces_the_three_region_collection_efficiency(temperature,alpha):
    # Hovel's abrupt junction with infinite surface recombination velocity:
    # the adjoint minority concentration is zero at each external contact.
    # Green Table 1 at room temperature and the Franta tables at 77 K.
    nd,na = 1e18,1e16
    junction,depth = 1e-4,50e-4
    vt = 8.617333262e-5*temperature
    gap = 1.17-4.73e-4*temperature**2/(636+temperature)
    nc,nv = np.array([2.8e19,1.04e19])*(temperature/300)**1.5
    built_in = gap+vt*np.log(na*nd/(nc*nv))
    eps = (11.45+.25*temperature/300)*8.8541878128e-14
    width = np.sqrt(2*eps*(built_in+.5)*(1/na+1/nd)/Q)
    left,right = junction-width*na/(na+nd),junction+width*nd/(na+nd)
    y = np.linspace(0.,depth,100001)
    probability = np.ones_like(y)
    lp,ln = np.sqrt(vt*1e-6*np.array([150.,400.]))
    probability[y<left] = np.sinh(y[y<left]/lp)/np.sinh(left/lp)
    probability[y>right] = np.sinh((depth-y[y>right])/ln)/np.sinh((depth-right)/ln)
    layers = [dict(material="si",thickness=junction,donors=nd,spacing=1e-8,max_spacing=1e-6),
              dict(material="si",thickness=depth-junction,acceptors=na,spacing=1e-8,max_spacing=5e-6)]
    physics = dict(TEXTBOOK,nc=nc,nv=nv,recombination=True,electron_lifetime=1e-6,hole_lifetime=1e-6)
    def current(g):
        return device.stack(temperature,layers,[dict(top=.5)],physics=dict(physics,generation=g)).current("top")[0]
    dark = current(0.)
    for nm,a in zip((450.,650.,1000.),alpha):
        band = dict(wavelength_nm=nm,irradiance=1e14*6.62607015e-34*299792458/(nm*1e-9))
        measured = (current(dict(illumination=dict(face="y-",spectrum=[band])))-dark)/(1e14*Q)
        integrand = probability*a*np.exp(-a*y)
        expected = np.sum((integrand[1:]+integrand[:-1])*np.diff(y)/2)
        np.testing.assert_allclose(measured,expected,rtol=.02)


def test_a_photodiode_can_select_measured_dispersion_or_user_absorption():
    def response(model):
        return device.photodiode(wavelength_nm=[850.], bias=[-.5], frequencies=[1000.],
                                 absorption=model).quantum_efficiency.item()
    measured = response("green")
    assert measured == response("auto")
    assert measured == pytest.approx(response([[840., 600.], [860., 468.]]), rel=1e-10)
    assert measured == pytest.approx(.41609, rel=1e-4)
    assert response("franta") == pytest.approx(.49157, rel=1e-4)
    for table in ([[851., 534.]], [[850., -1.]], [[860., 1.], [840., 1.]]):
        with pytest.raises(RuntimeError, match="absorption"):
            response(table)


def test_local_light_collects_charge_even_when_adjacent_cold_boxes_start_dark():
    layers = [dict(material="si",thickness=d,donors=max(n,0),acceptors=max(-n,0))
              for d,n in [(2e-5,1e17),(4e-4,0.),(2e-5,-1e17)]]
    generation = dict(regions=[dict(y=[2e-4,3e-4],rate=1e20)])
    r = device.stack(4.2,layers,[dict(top=.1)],physics=dict(generation=generation))
    assert r.points[0]["effort"]["retries"] == 0
    np.testing.assert_allclose(r.current("top"),Q*1e16,rtol=.002)


def test_a_pulse_at_fixed_voltage_follows_the_requested_light_levels():
    layers = [dict(material="si",thickness=2e-5,**{key:1e16}) for key in ("donors","acceptors")]
    controls = dict(light=dict(dc=.1,levels=[1.,.1]),transient=dict(duration=5e-10,tolerance=1e-4))
    r = device.stack(300,layers,[dict(top=.15)],physics=dict(TEXTBOOK,generation=1e20),controls=controls)
    trace = r.transient()
    np.testing.assert_array_equal(trace["light_scale"],np.where((trace["time"]>0)&(trace["time"]<=5e-10),1.,.1))
    np.testing.assert_allclose(trace["current"][-1],trace["current"][0],rtol=.002)


def test_the_long_diode_light_curve_is_the_dark_curve_shifted_by_collected_pairs():
    vt = 8.617333262e-5*300
    density,ni,lifetime,rate = 1e15,1e10,1e-4,1e15
    dn,dp = np.array([400.,150.])*vt
    ln,lp = np.sqrt(np.array([dn,dp])*lifetime)
    width = np.sqrt(4*11.7*8.8541878128e-14*2*vt*np.log(density/ni)/(Q*density))
    jl = Q*rate*(width+ln+lp)
    j0 = Q*ni**2/density*(dn/ln+dp/lp)
    voc = vt*np.log1p(jl/j0)
    layers = [dict(material="si",thickness=12*length,spacing=1e-7,max_spacing=length/15,**{key:density})
              for key,length in [("donors",lp),("acceptors",ln)]]
    gap = 1.17-4.73e-4*300**2/936
    dos = ni*np.exp(gap/(2*vt))
    physics = dict(TEXTBOOK,recombination=True,electron_lifetime=lifetime,hole_lifetime=lifetime,nc=dos,nv=dos)
    voltage = np.array([-.1,0,.05,voc/2,voc-.002,voc,voc+.002])
    def curve(g):
        return device.stack(300,layers,device.sweep("bottom",voltage),physics=dict(physics,generation=g),
                            controls=dict(tolerance=1e-8)).current("top")
    dark,lit = curve(0),curve(rate)
    np.testing.assert_allclose(lit-dark,jl,rtol=.01)
    assert abs(np.interp(0,-lit,voltage)-voc)<1e-3


def test_the_optical_step_and_ac_bandwidth_resolve_the_pin_transit():
    # Generate in a narrow slice near the p side. Electrons cross nearly
    # the full intrinsic thickness under the applied plus built-in field.
    width,cap,vt = 2e-3,2e-5,8.617333262e-5*300
    transit = width**2/(400*(1+2*vt*np.log(1e17/1e10)))
    layers = [dict(material="si",thickness=d,spacing=1e-7,max_spacing=d/n,donors=max(dop,0),acceptors=max(-dop,0))
              for d,dop,n in [(cap,1e17,20),(width,0,180),(cap,-1e17,20)]]
    source = dict(regions=[dict(y=[cap+.94*width,cap+.96*width],rate=1e19)])
    dos = 1e10*np.exp((1.17-4.73e-4*300**2/936)/(2*vt))
    f = np.geomspace(.02/transit,2/transit,32)
    r = device.stack(300,layers,[dict(top=1.)],
                     physics=dict(TEXTBOOK,generation=source,recombination=True,electron_lifetime=1e-4,hole_lifetime=1e-4,nc=dos,nv=dos),
                     controls=dict(light=dict(dc=0.,levels=[.1]),frequencies=f.tolist(),
                                   transient=dict(duration=3*transit,tolerance=5e-5)))
    trace = r.transient()
    t,i = trace["time"],trace["current"][:,0]
    step = (i-i[0])/(i[-1]-i[0])
    rise = np.diff(np.interp([.1,.9],step,t))[0]
    assert abs(rise/transit-1)<.1
    # Transform the slope on each accepted interval to recover the impulse response.
    h = np.sum(np.diff(step)*np.sinc(f[:,None]*np.diff(t))*np.exp(-1j*np.pi*f[:,None]*(t[1:]+t[:-1])),axis=1)
    def bandwidth(response):
        gain = abs(response/response[0])
        assert gain[0]>2**-.5>gain[-1]
        return np.exp(np.interp(2**-.5,gain[::-1],np.log(f)[::-1]))
    assert abs(bandwidth(h)/bandwidth(r.optical_response("top")[0])-1)<.02


def test_fields_at_selected_biases_use_the_solved_voltages_and_box_volumes():
    thickness, voltage = 2e-4, .02
    layers = [dict(material="si", thickness=thickness, donors=1e16)]
    r = device.stack(300., layers, [{}, {"top": voltage}], physics=TEXTBOOK, controls=dict(fields=[1]))
    with pytest.raises(ValueError, match="bias point 0"):
        r.fields(0)
    assert tuple(map(len, r.axes)) == r.grid
    f = r.fields(1)
    np.testing.assert_allclose(f["electron_density"], np.exp(f["log_electron_density"]))
    np.testing.assert_allclose(f["hole_density"], np.exp(f["log_hole_density"]))
    np.testing.assert_allclose(f["electron_quasi_fermi"][:,0], voltage*(1-r.axes[1]/thickness), atol=1e-10)
    np.testing.assert_allclose(f["electric_field"][1], voltage/thickness, rtol=1e-8)
    np.testing.assert_allclose(f["electric_field"][[0,2]], 0., atol=1e-7)
    assert f["silicon_volume"].sum() == pytest.approx(thickness)
    assert np.all(f["transport_volume"][[0,-1]] == 0.)
    assert np.all(f["generation"] == 0.) and abs(r.current("top")[1]) > 0.
    with pytest.raises(RuntimeError, match="field bias point"):
        device.stack(300., layers, [{}], controls=dict(fields=[1]))


@pytest.mark.parametrize("temperature",[300.,77.,4.2])
def test_integrated_charge_and_pair_collection_match_the_electrodes(temperature):
    layers = [dict(material="si", thickness=d, donors=max(n,0), acceptors=max(-n,0))
              for d,n in [(2e-5,1e17),(4e-4,0.),(2e-5,-1e17)]]
    source = dict(regions=[dict(y=[9e-5,2e-4], rate=1e20)])
    r = device.stack(temperature, layers, [dict(top=.1)], physics=dict(generation=source), controls=dict(fields=True))
    f = r.fields()
    charge = f["charge_density"] * f["silicon_volume"]
    electrodes = sum(r.charge(k)[0] for k in r.contacts)
    assert abs(charge.sum()+electrodes) < 1e-6*np.abs(charge).sum()
    collected = Q*np.sum((f["generation"]-f["recombination"])*f["transport_volume"])
    for carrier,sign in [("electron",1.),("hole",-1.)]:
        boundary = sum(r.carrier_current(k,carrier) for k in r.contacts)
        np.testing.assert_allclose(boundary, sign*collected, rtol=1e-6, atol=0.)
    if temperature < 100.:
        np.testing.assert_allclose([r.current("top")[0],-r.current("bottom")[0]], collected, rtol=1e-6, atol=0.)


def test_volume_potential_agrees_inside_the_illuminated_wire_on_the_selected_adapter():
    backend = os.environ.get("ELECTRONSIM_TEST_DEVICE")
    if not backend:
        pytest.skip("requires a selected GPU")
    args = dict(temperature=300., bias=[dict(drain=.01,gate=.55)], physics=dict(generation=1e18))
    controls = dict(fields=True, linear_solver="gmres", profile=True)
    reference = device.wire(**args, controls=dict(controls, device="cpu"))
    selected = device.wire(**args, controls=dict(controls, device=backend))
    assert selected.run_profile()["device"] == backend and selected.linear_profile()[0]["device_submissions"] > 0
    np.testing.assert_allclose(selected.fields()["potential"], reference.fields()["potential"], rtol=0., atol=1e-8)


def test_an_oxide_capacitor_exports_dielectric_voltage_and_silicon_charge():
    layers = [dict(material="oxide",thickness=7e-7),dict(material="si",thickness=3e-5,donors=1e16)]
    result = device.stack(300.,layers,[dict(top=.25)],controls=dict(fields=True))
    f = result.fields()
    silicon = f["silicon_volume"] > 0.
    assert (~silicon).any() and np.isfinite(f["potential"]).all()
    for name in ("electron_density","hole_density","electron_quasi_fermi","hole_quasi_fermi","charge_density"):
        assert np.isnan(f[name][~silicon]).all() and np.isfinite(f[name][silicon]).all()
    charge = np.sum(f["silicon_volume"][silicon]*f["charge_density"][silicon])
    electrodes = sum(result.charge(k)[0] for k in result.contacts)
    assert abs(charge)>1e-12 and abs(charge+electrodes)<1e-6*abs(charge)


def test_a_photodiode_card_reproduces_biased_stack_terminals():
    from electronsim import Circuit
    diode = device.photodiode(frequencies=[1e3, 1e7, 1e8, 1e9])
    assert np.all((diode.quantum_efficiency > 0) & (diode.quantum_efficiency < 1))
    assert np.all((diode.bandwidth > 1e7) & (diode.bandwidth < 1e9))
    assert np.all(diode.noise > 0)
    for i, voltage in enumerate(diode.bias):
        for j, wave in enumerate(diode.wavelength_nm):
            deck = (f"{diode.model()}\n.temp 26.85\n.options gmin=1e-20\nVd a 0 {voltage} ac {{elec}}\n"
                    f"Vl light 0 0 ac {{opt}}\nD1 a 0 detector optical=light wavelength_nm={wave}")
            c = Circuit(deck, params={"elec": 0, "opt": 1})
            assert -c.op()["i(vd)"] == pytest.approx(diode.dark_current[i], rel=1e-8, abs=0)
            assert c.ac("lin", 1, 1e3, 1e3)["i(vd)"][0].real == pytest.approx(diode.responsivity[i,j])
            elec = Circuit(deck, params={"elec": 1, "opt": 0})
            cap = -elec.ac("lin", 1, 1e3, 1e3)["i(vd)"][0].imag/(2*np.pi*1e3)
            assert cap == pytest.approx(diode.capacitance[i], rel=1e-8, abs=0)


def test_a_blocked_wavelength_has_only_dark_noise():
    waves = [650., 850.]
    freq = [1e3, 1e6]
    args = dict(bias=[-.5], frequencies=freq, wavelength_nm=waves)
    filtered = device.photodiode(**args, transmission=zip(waves, [0., 1.]))
    opaque = device.photodiode(**args, transmission=zip(waves, [0., 0.]))
    assert np.all(filtered.responsivity[:,0] == 0.) and np.all(filtered.ac_responsivity[:,0] == 0.)
    assert np.all(np.isnan(filtered.bandwidth[:,0])) and np.all(filtered.responsivity[:,1] > 0.)
    np.testing.assert_array_equal(filtered.noise[:,0], opaque.noise[:,1])
    assert np.all(filtered.noise[:,1] > filtered.noise[:,0])


def test_rectangular_implants_and_contacts_reproduce_a_doped_bar():
    length, width = 2e-5, 1e-4
    spec = dict(x=[0., width], y=[0., length/2, length], width=width,
                contacts=[{"name": "a", "from": [0, 0], "to": [width, 0]},
                          {"name": "b", "from": [0, length], "to": [width, length]}])
    rectangle = dict(x=[0, width], y=[0, length], material="si")
    table = dict(x=[0, width], y=[0, length], values=[3e16]*4)
    regions = [dict(rectangle, donors=2e16), dict(rectangle, donors=table, add=True)]
    current = device.regions(300, [{"a": .01}], physics=TEXTBOOK, regions=regions, **spec).current("a")[0]
    assert current == pytest.approx(Q * 400 * 5e16 * .01 * width**2 / length, rel=1e-9, abs=0)
    gaussian = dict(peak=1e17, center_y=0, depth=length, window=[0, width], straggle=width)
    donors = [v for y in spec["y"] for v in [1e17 * math.exp(-(y/length)**2)]*2]
    for profile in (gaussian, dict(x=spec["x"], y=spec["y"], values=donors)):
        result = device.regions(300, [{}], physics=TEXTBOOK, regions=[dict(rectangle, donors=profile)],
                                controls={"fields": True}, **spec)
        if profile is gaussian:
            potential = result.fields()["potential"]
        else:
            np.testing.assert_allclose(result.fields()["potential"], potential, rtol=0, atol=1e-13)


def test_rectangular_mesh_explains_invalid_segments_and_mask_edges():
    spec = dict(x=[0, 1e-5, 2e-5], y=[0, 1e-5, 2e-5], width=1e-4,
                regions=[dict(x=[0, 2e-5], y=[0, 2e-5], material="si", donors=1e17)])
    for start, end, error in [([0, 0], [2e-5, 2e-5], "axis-aligned"),
                              ([0, 1e-5], [2e-5, 1e-5], "exposed"),
                              ([0, 0], [1.5e-5, 0], "missing from the mesh"),
                              ([0, 0], [0, 0], "nonzero")]:
        with pytest.raises(RuntimeError, match=error):
            device.regions(300, [{}], contacts=[{"name": "a", "from": start, "to": end}], **spec)
    with pytest.raises(RuntimeError, match="separate silicon and insulator"):
        device.regions(300, [{}], contacts=[{"name": "a", "from": [0, 0], "to": [2e-5, 0]}],
                       interfaces=[{"from": [0, 0], "to": [0, 2e-5], "velocity": 5}], **spec)


def test_an_illuminated_floating_junction_conserves_charge_after_reset():
    um = 1e-4
    depths = [0., .2*um, 1.2*um, 1.4*um]
    doping = [dict(donors=1e17), {}, dict(acceptors=1e17)]
    regions = [dict(material="si", x=[0., um], y=[top, bottom], **implant)
               for top, bottom, implant in zip(depths[:-1], depths[1:], doping)]
    contacts = [{"name": name, "from": [0, y], "to": [um, y]} for name, y in [("n", 0), ("p", depths[-1])]]
    structure = dict(x=[0., um], y=dict(spacing=2e-7, max_spacing=4e-6), width=um, regions=regions, contacts=contacts)
    physics = dict(TEXTBOOK, recombination=True, generation=1e19)
    bias = [{"p": -.2}, {}, {"p": -.2}]
    result = device.regions(300, bias, physics=physics, **structure,
                            controls=dict(transient=dict(duration=1e-9, tolerance=5e-5), floating=[[], ["p"], []]))
    assert result.voltage("p")[1] == pytest.approx(.3348612185, abs=2e-8)
    trace = result.transient()
    released = (trace["time"] > 0) & (trace["time"] <= 1e-9)
    assert -.2 < trace["bias"][released, 1][-1] < -.1999
    assert trace["bias"][-1, 1] == -.2
    assert max(abs(trace["transferred"][released, 1])) < 1e-5 * max(abs(trace["injected"][released, 1]))


def test_transient_probes_partition_a_graded_bar_at_each_hold():
    width, depth = 1e-4, 3e-5
    region = dict(material="si", x=[0, width], y=[0, depth], donors=1e16)
    contacts = [{"name": name, "from": [0, y], "to": [width, y]} for name, y in [("a", 0), ("b", depth)]]
    probes = {name: dict(x=[left, right], y=[0, depth])
              for name, left, right in [("all", 0, width), ("left", 0, .37*width), ("right", .37*width, width)]}
    r = device.regions(300, [{}], contacts=contacts, regions=[region], width=width, physics=TEXTBOOK,
                       x=[0, .29*width, width], y=[0, depth/4, depth], controls=dict(
                           transient=dict(duration=1e-12, tolerance=1e-4), carrier_probes=probes,
                           waveform=[dict(duration=1e-12, bias={"a": .001}), dict(duration=2e-12, bias={"a": 0.})]))
    trace = r.transient()
    n = trace["carrier_counts"]
    np.testing.assert_allclose(r.carrier_counts("all")[0], n["all"][0], rtol=1e-14)
    np.testing.assert_allclose(n["left"] + n["right"], n["all"], rtol=2e-14)
    assert n["all"][0, 0] == pytest.approx(1e16*width**2*depth, rel=1e-9)
    assert len(r.points) == 1 and trace["time"][-1] == pytest.approx(3e-12, abs=1e-22)


def test_an_optical_aperture_clips_the_incident_flux_inside_a_mesh_cell():
    um = 1e-4
    structure = dict(x=[0, .5*um, um], y=[0, .2*um, .6*um, um], width=um,
                     regions=[dict(x=[0, um], y=[0, um], material="si", donors=1e15)],
                     contacts=[{"name": "a", "from": [0, 0], "to": [um, 0]},
                               {"name": "b", "from": [0, um], "to": [um, um]}])
    def pairs(aperture):
        light = dict(face="y-", spectrum=[dict(wavelength_nm=650, photon_flux=1e14)], aperture=aperture)
        r = device.regions(300, [{}], controls=dict(fields=True), physics=dict(TEXTBOOK, generation=dict(illumination=light)),
                           **structure)
        f = r.fields()
        return np.sum(f["silicon_volume"]*f["generation"])
    assert pairs([[.23*um, .72*um]]) == pytest.approx(.49*pairs([]), rel=1e-12)


def test_an_empty_storage_well_generates_dark_charge_at_the_off_gate_bias():
    from electronsim import pixel
    pinned_rate = pixel.dark_current(300.)
    exposed_rate = pixel.dark_current(300., pinned=False)
    assert 100. < pinned_rate < exposed_rate < 500.
    empty = pixel.empty_well()
    potential, barrier = pixel.escape_barrier(empty)
    assert np.isfinite(potential) and barrier > .5


def test_threshold_adjustment_opens_the_transfer_path_and_retains_an_off_barrier():
    from electronsim import pixel
    high = pixel.escape_barrier(pixel.empty_well(low=3.3, threshold_implant=True))[1]
    off = pixel.empty_well(threshold_implant=True)
    low = pixel.escape_barrier(off)[1]
    assert high < .06 and low > .7
    x, y = pixel.escape_saddle(off)
    assert 2.80*pixel.UM < x < 3.12*pixel.UM and 0 < y < .30*pixel.UM


def test_diffusion_capacitance_includes_depletion_of_the_sense_node():
    from electronsim import pixel
    capacitance = pixel.diffusion_capacitance([1.2, 2.5], threshold_implant=True)
    assert capacitance.shape == (2,)
    assert capacitance[0] > capacitance[1] > 1e-15
    assert 75 < pixel.Q/capacitance[1]*1e6 < 95


def test_pixel_mesh_refinement_keeps_thin_layers_and_mask_edges():
    from electronsim import pixel
    for density in [.5, 1.5, 2]:
        grid = pixel.section(density)
        for axis, edges in [("x", [.30, 2.70, 2.80, 3.12]), ("y", [-.007, 0, .06, .15, .30])]:
            for edge in edges:
                assert np.min(abs(np.array(grid[axis])-edge*pixel.UM)) < 1e-18


def test_extracted_pixel_cards_conserve_packet_charge_and_serialize_the_camera_inputs():
    import json
    from electronsim import pixel, Circuit
    card = pixel.reference_card()
    wave = np.array(card.wavelength)
    np.testing.assert_array_less(0., np.diff(wave))
    photons = np.linspace(0., 100., len(wave))
    assert card.packet(photons, .1) == pytest.approx(photons @ card.qe + .1*card.dark)
    assert card.packet(photons*1e9, 0.) == card.full_well
    index = 6
    c = Circuit(f"Vtest fd 0 {card.bias[index]} ac 1\n"+card.charge_source())
    ac = c.ac("lin", 1, 1e5, 1e5)
    assert -ac["i(vtest)"][0].imag/(2*np.pi*1e5) == pytest.approx(card.capacitance[index], abs=1e-28)
    record = pixel.camera_record(card, pdk=False, steps=512)
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert 1 < record["read_noise"] < 25 and 1 < record["gain"] < 5
    assert record["full_well"] == card.full_well and record["bits"] == 14


def test_wider_square_pixel_keeps_the_transfer_gate_length_and_exposed_epi():
    from electronsim import pixel
    layout = pixel.CMV4000
    masks = pixel.section(layout=layout, pair=True)
    contacts = {c["name"]: c for c in masks["contacts"]}
    assert masks["x"][-1] == pytest.approx(2*5.5*pixel.UM)
    assert masks["width"]**2/(5.5*pixel.UM)**2 == pytest.approx(.42)
    assert masks["y"][-1] == pytest.approx(5.25*pixel.UM)
    for name in ("tg", "tg2"):
        assert contacts[name]["to"][0]-contacts[name]["from"][0] == pytest.approx(.42*pixel.UM)
    assert contacts["fd2"]["from"][0]-contacts["fd"]["from"][0] == pytest.approx(5.5*pixel.UM)
    longer = pixel.section(layout=pixel.PELAMATTI_2015)
    gate = next(c for c in longer["contacts"] if c["name"] == "tg")
    assert gate["to"][0]-gate["from"][0] == pytest.approx(.7*pixel.UM)
    assert longer["width"] == pytest.approx(2.5*pixel.UM)
    with pytest.raises(ValueError, match="geometry"):
        pixel.PixelLayout(pitch=4., storage=3.)


def test_ten_bit_camera_uses_its_converter_step_in_the_noise_budget():
    from electronsim import pixel
    from electronsim._pixel_readout import noise_budget
    c = pixel.reference_card("cmv4000-green")
    assert c.bits == 10 and c.pitch == pytest.approx(5.5e-6)
    assert c.reference_temperature == 298.15 and c.full_well > 0
    assert np.all(np.diff(c.wavelength) > 0) and len(c.qe) == len(c.wavelength)
    assert c.qe[np.argmax(c.qe)] > c.qe[-1]
    budget = noise_budget(c, pdk=False, steps=256, points=4)
    assert budget["variance"]["cds"]["adc"] == pytest.approx(1/(12*1024**2), abs=0)


def test_converter_span_gain_and_pedestal_change_the_code_step_and_nothing_else():
    from dataclasses import replace
    from electronsim import pixel
    from electronsim._pixel_readout import convert, digitize, noise_budget
    c = pixel.reference_card("cmv4000-green")
    assert c.adc_span == 1. and c.analog_gain == 1. and c.pedestal is None and c.zero == 512.
    rng = np.random.default_rng(3)
    v, d = rng.uniform(-.6, .6, 4096), rng.uniform(-.5, .5, 4096)
    # The defaults are the earlier 1 V converter with its pedestal at half scale.
    earlier = np.clip(np.floor(v*1024 + 512 + d), 0, 1023) + .5 - d - 512
    np.testing.assert_array_equal(digitize(v, d, 10), earlier)
    np.testing.assert_array_equal(convert(c, v, d), earlier)
    # A 0.25 V range with zero at code 16: 1,024 equal steps, clipped at both ends.
    codes = digitize(np.array([-1., 0., .25*100/1024, 1.]), 0., 10, .25, 16) + 16 - .5
    assert codes.tolist() == [0., 16., 116., 1023.]
    ramp = (np.arange(-16, 1008) + .5)*.25/1024
    np.testing.assert_array_equal(digitize(ramp, 0., 10, .25, 16) + 16 - .5, np.arange(1024))
    assert np.mean(digitize(np.full(4096, .0731), d, 10, .25, 16)) == pytest.approx(.0731*1024/.25, abs=.03)
    # An ideal gain of two ahead of a 0.5 V, 12-bit converter: only the quantization entry moves.
    base = noise_budget(c, pdk=False, steps=256, points=4)
    other = noise_budget(replace(c, adc_span=.5, analog_gain=2., bits=12), pdk=False, steps=256, points=4)
    assert other["gain"] == base["gain"]
    for name, variance in base["variance"]["cds"].items():
        assert other["variance"]["cds"][name] == (pytest.approx((.25/4096)**2/12, abs=0) if name == "adc" else variance)
    # Gain and span in the same ratio leave every code where it was.
    np.testing.assert_array_equal(convert(replace(c, adc_span=4., analog_gain=4.), v, d), earlier)
    for bad in [dict(adc_span=0.), dict(analog_gain=-1.), dict(adc_span=np.inf), dict(pedestal=1024.), dict(pedestal=-1.)]:
        with pytest.raises(ValueError):
            replace(c, **bad)


def test_converter_range_matched_to_the_simulated_full_well():
    from dataclasses import replace
    from electronsim import pixel
    from electronsim._pixel_readout import column_gain, full_well_span, levels, photon_transfer
    c = replace(pixel.reference_card("cmv4000-green"), pedestal=16.)
    opts = dict(pdk=False, steps=256)
    empty, full = (levels(c, n, **opts) for n in (0., c.full_well))
    swing = full["reset"]-full["signal"]-empty["reset"]+empty["signal"]
    matched = replace(c, adc_span=full_well_span(c, .05, **opts))
    # A full packet reads 1/1.05 of the 1,008 codes above the pedestal.
    assert swing/matched.step == pytest.approx(1008/1.05, rel=1e-12)
    assert full_well_span(replace(c, analog_gain=3.), .05, **opts) == pytest.approx(3*matched.adc_span, rel=1e-12, abs=0)
    gain = column_gain(c, **opts)[0]
    record = pixel.camera_record(c, full_well_margin=.05, **opts)
    assert record["pedestal"] == 16. and record["bits"] == 10
    assert record["gain"] == pytest.approx(matched.step/gain, rel=1e-12)
    # The column is nearly linear, so the step is close to full well over the codes it spans.
    assert record["gain"] == pytest.approx(c.full_well*1.05/1008, rel=.01)
    wide = pixel.camera_record(c, **opts)
    # Against the 1 V default, the step scales with the span and only the quantization changes.
    assert wide["gain"]/record["gain"] == pytest.approx(1/matched.adc_span, rel=1e-12)
    assert wide["read_noise"]**2-record["read_noise"]**2 == pytest.approx((wide["gain"]**2-record["gain"]**2)/12, rel=1e-9)
    assert pixel.camera_record(c, adc_span=matched.adc_span, **opts) == record
    # The digitized variance-mean slope returns the same electrons per code.
    curve = photon_transfer(matched, frames=8192, **opts)
    assert abs(curve["conversion"]-record["gain"]) < 4*curve["standard_error"] < .05*record["gain"]
    assert curve["read_noise"] == pytest.approx(record["read_noise"], rel=1e-12)
    # A converter that saturates at half the full-well signal: the fit keeps to the unclipped levels.
    half = replace(c, adc_span=.5*full_well_span(c, 0., **opts))
    curve = photon_transfer(half, frames=8192, **opts)
    assert abs(curve["conversion"]-half.step/gain) < 4*curve["standard_error"] < .05*half.step/gain
    assert curve["mean"][-1] == pytest.approx(1008-.5, abs=.05)
    with pytest.raises(ValueError):
        pixel.camera_record(c, adc_span=1., full_well_margin=0., **opts)
    with pytest.raises(ValueError):
        full_well_span(c, -.1, **opts)
