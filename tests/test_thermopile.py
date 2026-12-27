import importlib.util
from pathlib import Path

import numpy as np
import pytest

from electronsim import thermoelectric as te
from electronsim import thermopile as tp


def close(expected, rel=1e-6):
    """Relative only: the absolute tolerance that approx adds by itself, 1e-12, passes any two noise densities or nanowatts."""
    return pytest.approx(expected, rel=rel, abs=0.)


# round numbers of the right size for a CMOS membrane, not a process
A = te.Material("a", conductivity=30., capacity=1.6e6, electrical=1.2e5, seebeck=-110e-6)
B = te.Material("b", conductivity=30., capacity=1.6e6, electrical=5e4, seebeck=190e-6)
METAL = te.Material("metal", conductivity=200., capacity=2.4e6, electrical=3e7, seebeck=-1.7e-6)
GLASS = te.Material("glass", conductivity=1.3, capacity=1.6e6)


def pile(sides=4, couples=4, cell=None, **changes):
    values = dict(membrane=(400e-6, 400e-6), absorber=(200e-6, 200e-6), films=[(GLASS, 1e-6)], a=(A, .3e-6, 8e-6), b=(B, .3e-6, 8e-6),
                  strap=(METAL, .5e-6), couples=couples, gap=4e-6, sides=sides, emissivity=1., cell=cell)
    values.update(changes)
    return tp.Thermopile(**values)


def junctions(t, out):
    """The mean rise over the hot strap of every couple, in the order of the series."""
    s = out.sheet
    rises = []
    for what, box in t.shapes():
        # a hot strap lies inside the membrane; the cold ones and the ring lie on the frame
        if what == "strap" and box[0] > 0 and box[1] < t.membrane[0] and box[2] > 0 and box[3] < t.membrane[1]:
            rises.append(np.nanmean(out.rise[s.nodes(box)]))
    return np.array(rises)


@pytest.mark.parametrize("sides", [1, 2, 4])
def test_the_couples_of_every_side_add_up_in_series(sides):
    t = pile(sides)
    f = t.figures(power=1e-8)
    hot = junctions(t, f.solution)
    assert hot.size == t.count == 4*sides
    # every couple gives (Sb - Sa) times the rise of its hot strap; the cold ends sit on the frame
    assert f.voltage == close((190e-6+110e-6)*hot.sum(), rel=.02)
    assert f.voltage > 0
    # the resistance: 100 µm of each leg between the edges of its two straps, and a little for the
    # current that spreads under the straps
    legs = t.count*100e-6/.3e-6/8e-6*(1/1.2e5+1/5e4)
    assert 1. < f.resistance/legs < 1.04
    assert f.noise == close(np.sqrt(4*te.BOLTZMANN*300.*f.resistance), rel=1e-6)
    assert f.nep == close(f.noise/f.responsivity) and f.detectivity == close(200e-6/f.nep)


def test_the_figures_follow_the_hand_estimates():
    # a plate that spreads the heat over the absorber, insulated from the couples
    plate = te.Material("plate", conductivity=200., capacity=2.4e6)
    t = pile(4, couples=6, absorber_films=[(plate, .5e-6)])
    f = t.figures(power=1e-8)
    # the heat leaves through the legs, through the membrane between absorber and frame, and by radiation.
    # legs: 48 strips of 100 µm; membrane: the square ring between a 200 µm and a 400 µm square, as a
    # radial conductance 2 pi k t / ln(b/a) with the squares taken as circles of equal perimeter
    legs = 48*30.*.3e-6*8e-6/100e-6
    ring = 2*np.pi*1.3*1e-6/np.log(2.)
    radiation = 1.*4*te.STEFAN*300.**3*(200e-6**2+.5*(400e-6**2-200e-6**2))
    conductance = legs+ring+radiation
    assert f.conductance == close(conductance, rel=.2)
    assert f.responsivity == close(24*300e-6/conductance, rel=.25)
    # the heat capacity of the absorber and of half of what lies between it and the frame
    capacity = 1.6e6*1e-6*(200e-6**2+.5*(400e-6**2-200e-6**2))+.5*48*1.6e6*.3e-6*8e-6*100e-6+2.4e6*.5e-6*200e-6**2
    assert f.time_constant == close(capacity/conductance, rel=.3)
    assert f.fluctuation_nep == close(np.sqrt(4*te.BOLTZMANN*300.**2*f.conductance))
    assert f.fluctuation_nep < f.nep


def test_a_finer_grid_changes_little_and_twice_the_power_gives_twice_the_voltage():
    coarse, fine = pile(1, cell=4e-6).figures(power=1e-9), pile(1, cell=2e-6).figures(power=1e-9)
    assert fine.responsivity == close(coarse.responsivity, rel=.02)
    assert fine.resistance == close(coarse.resistance, rel=.02)
    assert fine.time_constant == close(coarse.time_constant, rel=.03)
    double = pile(1, cell=4e-6).figures(power=2e-9)
    assert double.voltage == close(2*coarse.voltage, rel=1e-7)
    assert double.responsivity == close(coarse.responsivity, rel=1e-7)


def test_gas_and_absorptance_lower_the_responsivity():
    vacuum = pile(1).figures(power=1e-9)
    gas = pile(1, exchange=2*.026/300e-6).figures(power=1e-9)            # a gas of 0.026 W/(m K), 300 µm away on either face
    assert .2 < gas.responsivity/vacuum.responsivity < .8
    assert gas.time_constant < vacuum.time_constant
    assert gas.resistance == close(vacuum.resistance, rel=1e-9)
    grey = pile(1).figures(power=1e-9, absorptance=.6)
    assert grey.responsivity == close(.6*vacuum.responsivity, rel=1e-9)
    assert grey.record()["absorptance"] == .6


def test_a_layout_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="do not fit"):
        pile(4, couples=40)
    with pytest.raises(ValueError):
        pile(3)
    with pytest.raises(ValueError):
        pile(4, absorber=(500e-6, 200e-6))


def test_a_swept_step_lags_by_the_time_constant_and_noise_becomes_an_angle():
    deg = np.pi/180
    angle = np.array([-1., -.25, .25, 1.])*deg
    power = np.array([0., 0., 25e-9, 25e-9])
    slow = tp.crossing(angle, power, 1*deg, 100., 10e-3, 50e-9, 100.)
    # a ramp much longer than the time constant comes out late by the time constant
    assert slow["lag"] == close(1*deg*10e-3, rel=1e-6)
    assert slow["slope"] == close(100.*25e-9/(.5*deg), rel=1e-6)
    assert slow["noise"] == close(50e-9*10.) and slow["noise_angle"] == close(slow["noise"]/slow["slope"])
    # the exact response to a ramp of duration T: half of the step is reached where r(t) - r(t-T) = T/2,
    # with r(s) = s - tau (1 - exp(-s/tau)) for s > 0
    rate, tau = 60*deg, 10e-3
    fast = tp.crossing(angle, power, rate, 100., tau, 50e-9, 100.)
    T = .5*deg/rate
    r = lambda s: s-tau*(1-np.exp(-s/tau)) if s > 0 else 0.
    lo, hi = 0., T+50*tau
    for _ in range(200):
        mid = .5*(lo+hi)
        lo, hi = (mid, hi) if r(mid)-r(mid-T) < T/2 else (lo, mid)
    assert fast["lag"] == close(rate*(lo-T/2), rel=1e-4)
    assert abs(fast["slope"]) < abs(slow["slope"]) and fast["noise_angle"] > slow["noise_angle"]
    falling = tp.crossing(angle, power[::-1], 1*deg, 100., 10e-3, 50e-9, 100.)
    assert falling["lag"] == close(slow["lag"], rel=1e-6)
    with pytest.raises(ValueError):
        tp.crossing(angle, power*0, 1*deg, 100., 10e-3, 50e-9, 100.)


def _example(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1]/"examples"/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_published_bridge_measured_as_its_authors_did():
    e = _example("thermopile_bridge")
    out = e.measure(decay=False, step=(30e-6, 3.2e-6))
    m = e.MEASURED
    # 22 lines of 300 µm by 3 µm², half of each material: 38.5 kΩ, and what the contacts add
    assert out["resistance"] == close(11*300e-6/3e-12*(2.2e-5+1.3e-5), rel=.03) and out["resistance"] == close(m["resistance"], rel=.03)
    # the balance of Joule and Peltier heat reads more than the 289 µV/K of the films, as the paper's 300 does
    assert 296e-6 < out["seebeck"] < 308e-6
    assert out["electrical"] == close(m["electrical"], rel=.02)
    assert m["noise"][0]*.96 < out["noise"] < m["noise"][1]
    # light heats the middle, a current the lines: the two responsivities are not the same
    assert .84 < out["absorbed"]/out["electrical"] < .92


def test_the_horizon_sensor_example():
    e = _example("horizon_sensor")
    f = e.detector(False).figures(absorptance=e.ABSORPTANCE, frequencies=())
    assert np.isnan(f.time_constant) and f.frequencies.size == 0
    # eighty couples of 255 µV/K over the conductance would give the voltage if the junctions were as warm as the plate; with the bare strip before them about half is left
    whole = e.ABSORPTANCE*80*255e-6/f.conductance
    assert .4*whole < f.responsivity < .6*whole
    # under a plate that covers them they are
    g = e.detector(False, over=True).figures(absorptance=e.ABSORPTANCE, frequencies=())
    assert .85*e.ABSORPTANCE*80*255e-6/g.conductance < g.responsivity < e.ABSORPTANCE*80*255e-6/g.conductance and g.nep < f.nep
    # far inside the disc the limb channel sees the Earth, far outside nothing
    horizon = np.arcsin(e.EARTH/(e.EARTH+e.ALTITUDE))
    level, solid = e.seen(horizon+np.radians([-20., 20.]), "summer")
    assert level[0] == close(5.91, rel=.02) and level[1] < 1e-3
    assert solid == close(2*np.pi*(np.radians(9.8)/2.35482)**2, rel=1e-4)
    a = e.angles(f, 3.4e-8)
    assert a["season"]["summer"] < 0 < a["season"]["winter"] and .02 < np.degrees(a["season"]["winter"]) < .08
    assert .005 < np.degrees(a["noise_angle"]) < .03
    # the chopper leaves little more than the noise of the source
    chopped, plain = e.readout(67e3)
    source = np.sqrt(4*te.BOLTZMANN*300*67e3)
    assert source < chopped < 1.05*source and plain > 5*source
