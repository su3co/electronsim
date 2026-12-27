import numpy as np
import pytest

from electronsim import thermoelectric as te


def close(expected, rel=1e-6):
    """Relative only: the absolute tolerance that approx adds by itself, 1e-12, passes any two noise densities or nanowatts."""
    return pytest.approx(expected, rel=rel, abs=0.)


N = te.Material("n", conductivity=30., capacity=1.6e6, electrical=5e4, seebeck=-200e-6)
P = te.Material("p", conductivity=25., capacity=1.6e6, electrical=4e4, seebeck=150e-6)
GLASS = te.Material("glass", conductivity=1.2, capacity=1.7e6)


def bar(material, length=100e-6, width=2e-6, thickness=1e-6, cells=20, hot=None, cold=300., bath=300.):
    s = te.Sheet(np.linspace(0., length, cells+1), [0., width], bath)
    s.film(material, thickness)
    s.hold((0., 0., 0., width), cold)
    if hot is not None:
        s.hold((length, length, 0., width), hot)
    return s


def test_an_open_bar_shows_minus_the_integral_of_its_seebeck_coefficient_on_any_grid():
    t = np.array([250., 320., 360., 450.])
    s = np.array([-400e-6, -430e-6, -470e-6, -520e-6])
    m = te.Material("graded", conductivity=[150., 130., 110., 90.], capacity=1.6e6, electrical=[1e4, 9e3, 8e3, 7e3], seebeck=s, temperature=t)
    fine = np.linspace(300., 400., 100001)
    integral = np.trapezoid(np.interp(fine, t, s), fine)
    for cells in (1, 6, 37):
        b = bar(m, cells=cells, hot=400.)
        b.terminal("cold", (0., 0., 0., 2e-6), voltage=0.).terminal("hot", (100e-6, 100e-6, 0., 2e-6))
        out = b.solve()
        assert out.terminals["hot"]["voltage"] == close(-integral, rel=1e-9)
        assert out.terminals["hot"]["current"] == 0.


def couple(junction=310., current=None, cells=10):
    """An n leg from x = 0 and a p leg to x = 2L, joined at x = L where the temperature is held."""
    length, width = 100e-6, 2e-6
    s = te.Sheet(np.linspace(0., 2*length, 2*cells+1), [0., width])
    s.film(N, 1e-6, (0., length, 0., width)).film(P, 1e-6, (length, 2*length, 0., width))
    s.hold((0., 0., 0., width)).hold((2*length, 2*length, 0., width)).hold((length, length, 0., width), junction)
    s.terminal("p", (2*length, 2*length, 0., width), voltage=0.)
    s.terminal("n", (0., 0., 0., width), current=current)
    return s, length/(5e4*2e-12)+length/(4e4*2e-12), (30.+25.)*2e-12/length


def test_a_junction_takes_up_the_peltier_heat_and_the_energy_closes():
    current = 2e-4
    s, resistance, conductance = couple(current=current)
    out = s.solve()
    b = out.balance
    assert b["absorbed"]+b["electrical"] == close(b["fixed"]+b["exchange"]+b["radiation"], rel=1e-12)
    # the current runs from n into p: the junction's holder supplies (Sp - Sn) T I, besides the
    # conduction into the two legs and less the half of each leg's Joule heat that arrives there
    peltier = (150e-6+200e-6)*310.*current
    given = -out.heat((100e-6, 100e-6, 0., 2e-6))
    assert given == close(conductance*10.+peltier-.5*current**2*resistance, rel=1e-9)
    assert out.terminals["n"]["voltage"] == close(current*resistance+(-200e-6-150e-6)*10., rel=1e-10)


def test_a_couple_feeds_a_load_as_its_open_voltage_and_resistance_say():
    s, resistance, _ = couple(junction=350.)
    out = s.solve()
    open_voltage = (-200e-6-150e-6)*50.
    n = out.terminals["n"]
    assert n["voltage"] == close(open_voltage, rel=1e-12)
    assert n["resistance"] == close(resistance, rel=1e-12)
    # a resistor whose halves sit at 325 K on average: 4 k T R with that mean
    assert n["noise"] == close(4*te.BOLTZMANN*325.*resistance, rel=1e-12)
    s.terminal("n", (0., 0., 0., 2e-6), load=resistance)
    matched = s.solve()
    assert matched.terminals["n"]["voltage"] == close(.5*open_voltage, rel=1e-11)
    assert -matched.balance["electrical"] == close(open_voltage**2/(4*resistance), rel=1e-11)
    s.terminal("n", (0., 0., 0., 2e-6), voltage=0.)
    assert s.solve().terminals["n"]["current"] == close(-open_voltage/resistance, rel=1e-11)


def test_the_noise_of_a_resistor_in_a_gradient_is_the_integral_of_its_local_temperature():
    # a conductivity that falls with temperature, 300 K to 400 K along the bar
    t = np.array([280., 420.])
    m = te.Material("r", conductivity=50., capacity=1e6, electrical=[2e4, 1e4], temperature=t)
    b = bar(m, cells=400, hot=400.)
    b.terminal("cold", (0., 0., 0., 2e-6), voltage=0.).terminal("hot", (100e-6, 100e-6, 0., 2e-6))
    out = b.solve()
    temperature = np.linspace(300., 400., 20001)               # linear along the bar: the conductivity is constant
    resistivity = 1/np.interp(temperature, t, [2e4, 1e4])
    per_length = 100e-6/(2e-12)/100.
    resistance = np.trapezoid(resistivity, temperature)*per_length
    noise = 4*te.BOLTZMANN*np.trapezoid(resistivity*temperature, temperature)*per_length
    assert out.terminals["hot"]["resistance"] == close(resistance, rel=1e-5)
    assert out.terminals["hot"]["noise"] == close(noise, rel=1e-5)


def test_a_heated_square_plate_reaches_the_series_value_at_its_centre():
    side, thickness, flux = 1e-3, 1e-6, 10.
    centre = 0.
    for m in range(1, 200, 2):
        for n in range(1, 200, 2):
            centre += 16/np.pi**4*(-1)**((m+n)//2-1)/(m*n*(m*m+n*n))
    exact = centre*flux*side**2/(GLASS.conductivity*thickness)
    values = []
    for cells in (16, 32, 64):
        g = np.linspace(0., side, cells+1)
        s = te.Sheet(g, g)
        s.film(GLASS, thickness).absorb(flux=flux)
        for edge in ((0., 0., 0., side), (side, side, 0., side), (0., side, 0., 0.), (0., side, side, side)):
            s.hold(edge)
        out = s.solve()
        values.append(out.rise[cells//2, cells//2])
        assert out.balance["fixed"] == close(out.balance["absorbed"], rel=1e-10)
    assert values[-1] == close(exact, rel=2e-3)
    # second order: the error falls by four when the cells halve
    assert (values[0]-exact)/(values[1]-exact) == close(4., rel=.1)


def test_a_bar_with_one_end_free_warms_and_cools_with_its_time_constant():
    length, diffusivity = 200e-6, GLASS.conductivity/GLASS.capacity
    tau = 4*length**2/(np.pi**2*diffusivity)                  # the slowest mode of a bar held at one end
    b = bar(GLASS, length=length, cells=80)
    b.absorb((length*.95, length, 0., 2e-6), power=1e-7).probe("tip", length, 0.)
    times = np.linspace(0., 6*tau, 121)
    out = b.solve(times=times, scale=np.where(times > 0, 0., 1.), substeps=4)
    tip = out.probes["tip"]
    assert tip[0] == close(out.steady["rise"][80], rel=1e-12)
    late = (times > 2*tau) & (times < 5*tau)
    slope = np.polyfit(times[late], np.log(tip[late]), 1)[0]
    assert -1/slope == close(tau, rel=2e-3)
    # the same from a modulation: at rest the response is the steady one
    slow = b.solve(frequencies=[0., 1/(2*np.pi*tau)])
    assert abs(slow.probe_response["tip"][0]) == close(slow.rise[0, -1], rel=1e-9)
    assert .6 < abs(slow.probe_response["tip"][1])/slow.rise[0, -1] < .8


def test_a_conductivity_that_changes_along_the_bar_carries_its_integral():
    # linear between the table's entries, so the mean over each link is the value at its middle, exactly
    m = te.Material("k", conductivity=[10., 40.], capacity=1e6, temperature=[290., 410.])
    b = bar(m, cells=7, hot=400.)
    out = b.solve()
    integral = 100.*(10.+30.*(350.-290.)/120.)                 # of the conductivity from 300 to 400 K
    assert out.heat((0., 0., 0., 2e-6)) == close(integral*2e-12/100e-6, rel=1e-12)
    assert out.heat((100e-6, 100e-6, 0., 2e-6)) == close(-integral*2e-12/100e-6, rel=1e-12)


def test_a_load_stands_in_parallel_with_the_resistor_and_makes_no_noise():
    resistance, load = 100e-6/(2e-12*5e4), 3000.
    b = bar(te.Material("r", conductivity=50., capacity=1e6, electrical=5e4))
    b.terminal("cold", (0., 0., 0., 2e-6), voltage=0.).terminal("free", (100e-6, 100e-6, 0., 2e-6), load=load)
    free = b.solve().terminals["free"]
    parallel = resistance*load/(resistance+load)
    assert free["resistance"] == close(parallel, rel=1e-12)
    assert free["noise"] == close(4*te.BOLTZMANN*300.*parallel**2/resistance, rel=1e-12)


def test_the_absorbed_power_runs_linearly_between_the_times():
    # a film with a gas alone: one time constant, warmed by a ramp from nothing to `flux` over ten of them
    coefficient, flux = 1000., 1e4
    s = te.Sheet([0., 1e-5], [0., 1e-5], 300.).film(GLASS, 1e-6).exchange(coefficient).absorb(flux=flux).probe("film", 0., 0.)
    tau = GLASS.capacity*1e-6/coefficient
    times = np.array([0., 10.*tau])
    out = s.solve(times=times, scale=[0., 1.], substeps=4000)
    assert out.probes["film"][1] == close(flux/coefficient*(1.-(1.-np.exp(-10.))/10.), rel=1e-5)


def test_a_second_emissivity_or_exchange_replaces_the_first_and_films_and_power_add_up():
    def film():
        return te.Sheet([0., 1e-5], [0., 1e-5], 300.)
    once = film().film(GLASS, 2e-6).radiate(.7).exchange(20.).absorb(flux=30.).solve()
    twice = film().film(GLASS, 1e-6).film(GLASS, 1e-6).radiate(.9).radiate(.7).exchange(50.).exchange(20.).absorb(flux=10.).absorb(flux=20.).solve()
    assert twice.rise[0, 0] == close(once.rise[0, 0], rel=1e-12)
    assert once.rise[0, 0] == close(30./(20.+.7*4*te.STEFAN*300.**3), rel=.01)


def test_a_run_from_given_temperatures_starts_with_their_voltage():
    s = -200e-6
    b = bar(te.Material("warm", 30., 1.66e6, 1e5, s), length=100e-6, cells=20)
    b.terminal("minus", (0., 0., 0., 2e-6), voltage=0.).terminal("plus", (100e-6, 100e-6, 0., 2e-6)).probe("tip", 100e-6, 0.)
    start = np.full(b.solve().rise.shape, 310.)
    start[:, 0] = 300.
    out = b.solve(times=np.linspace(0., 1e-5, 6), scale=np.zeros(6), substeps=20, initial=start)
    assert out.probes["tip"][0] == close(10., rel=1e-6)
    assert out.voltage["plus"] == close(-s*out.probes["tip"], rel=1e-8)


def test_exchange_and_radiation_carry_the_heat_of_a_floating_film():
    s = te.Sheet([0., 1e-4], [0., 1e-4])
    s.film(GLASS, 1e-6).absorb(power=1e-6).exchange(40.).radiate(1.6)
    out = s.solve()
    t = out.temperature[0, 0]
    area = 1e-8
    leaves = area*(40.*(t-300.)+1.6*te.STEFAN*(t**4-300.**4))
    assert leaves == close(1e-6, rel=1e-9)
    assert out.balance["exchange"]+out.balance["radiation"] == close(1e-6, rel=1e-9)
    # a hundred times less power, a hundred times less rise to first order: the rise keeps its digits
    s2 = te.Sheet([0., 1e-4], [0., 1e-4])
    s2.film(GLASS, 1e-6).absorb(power=1e-15).exchange(40.).radiate(1.6)
    small = s2.solve().rise[0, 0]
    assert small == close(1e-15/(area*(40.+1.6*4*te.STEFAN*300.**3)), rel=1e-9)


def test_inputs_that_make_no_sense_are_refused():
    with pytest.raises(ValueError):
        te.Material("x", conductivity=1., capacity=1., seebeck=1e-6)
    with pytest.raises(ValueError):
        te.Sheet([0., 1.], [0.])
    s = te.Sheet([0., 1e-4], [0., 1e-4])
    with pytest.raises(ValueError):
        s.solve()
    s.film(GLASS, 1e-6)
    with pytest.raises(ValueError):
        s.terminal("a", (0., 1e-4, 0., 1e-4)).solve()
    floating = te.Sheet([0., 1e-4], [0., 1e-4])
    floating.film(GLASS, 1e-6).absorb(power=1e-6)
    with pytest.raises(RuntimeError, match="singular"):
        floating.solve()
    assert np.allclose(te.lines([0., 1., 2.5], .4), [0., 1/3, 2/3, 1., 1.375, 1.75, 2.125, 2.5])


# Seebeck coefficient of bulk silicon at 300 K in µV/K against net dopants per cm³, measured by Geballe and Hull (1955) as replotted by later papers
MEASURED_N = {1.72e14: 1601, 2.78e14: 1551, 2.09e15: 1320, 2.02e16: 1205, 1.00e17: 1114, 1.25e17: 1031, 2.16e18: 726, 2.70e19: 297}
MEASURED_P = {1.9e14: 1593, 2.3e15: 1270, 4.9e15: 1130, 1.0e18: 984, 1.5e19: 483}


def test_silicon_follows_the_measured_seebeck_coefficient_and_resistivity():
    for density, s in MEASURED_N.items():
        assert te.silicon(donors=density).at(300.)["seebeck"]*1e6 == close(-s, rel=.08)
    for density, s in MEASURED_P.items():       # five crystals that scatter by more than the form can follow
        assert te.silicon(acceptors=density).at(300.)["seebeck"]*1e6 == close(s, rel=.20)
    # on cooling the lightly doped crystal gains, as measured: 2069 µV/K at 194 K, 1646 at 259 K
    cold = te.silicon(donors=2.8e14, temperature=[194.3, 259.3, 300.])
    assert cold.at(194.3)["seebeck"]*1e6 == close(-2069, rel=.04)
    assert cold.at(259.3)["seebeck"]*1e6 == close(-1646, rel=.04)
    # not used for the fit: 6e19 donors at 300 and 400 K, 247 and 281 µV/K, which the form misses by about an eighth
    hot = te.silicon(donors=6e19, temperature=[300., 400.])
    assert -hot.at(300.)["seebeck"]*1e6 == close(247, rel=.15) and -hot.at(400.)["seebeck"]*1e6 == close(281, rel=.15)
    # the standard resistivity at 1e16 dopants per cm³, in Ω cm, and its rise with temperature
    assert 100*te.silicon_resistivity(1e16, "n") == pytest.approx(.537, abs=2e-3) and 100*te.silicon_resistivity(1e16, "p") == pytest.approx(1.485, abs=5e-3)
    m = te.silicon(donors=1e16)
    assert 1/m.at(300.)["electrical"] == close(te.silicon_resistivity(1e16, "n"), rel=1e-9)
    assert m.at(400.)["electrical"] < .7*m.at(300.)["electrical"]
    # 20.05 J/(mol K), 28.0855 g/mol and 2.33 g/cm³
    assert m.at(300.)["capacity"] == close(20.05/28.0855*2.33e6, rel=1e-12)


def test_silicon_without_drag_is_the_diffusive_term_alone():
    bare, full = te.silicon(donors=9e18, drag=False), te.silicon(donors=9e18)
    added = te.phonon_drag(9e18, 300., "n")
    assert full.at(300.)["seebeck"] == close(bare.at(300.)["seebeck"]-added, rel=1e-9) and 100e-6 < added < 250e-6
    # a couple of thin films, 6e18 acceptors and 9e18 donors, measured at 570 and 590 µV/K, where the drag is lost
    pair = te.silicon(acceptors=6e18, drag=False).at(300.)["seebeck"]-bare.at(300.)["seebeck"]
    assert pair*1e6 == close(580, rel=.05)
    # hot and lightly doped, the holes take part and pull the coefficient towards zero
    light = te.silicon(donors=1e14, temperature=[300., 500.])
    assert light.at(500.)["seebeck"] > .6*light.at(300.)["seebeck"]


def test_film_materials():
    n, p = te.polysilicon("n"), te.polysilicon("p")
    assert n == te.polysilicon("n") and n != p
    assert n.at(300.)["seebeck"] == close(-118e-6) and p.at(300.)["seebeck"] == close(137e-6)
    assert 1/n.at(300.)["electrical"] == close(9.6e-6) and 1/n.at(350.)["electrical"] == close(9.6e-6*(1-.0022*50))
    assert p.at(330.)["seebeck"]/p.at(300.)["seebeck"] == close(1.1)
    # a measured curve is used as given
    own = te.polysilicon("p", [280., 320.], seebeck=[100e-6, 120e-6])
    assert own.at(300.)["seebeck"] == close(110e-6) and 1/own.at(320.)["electrical"] == close(15.9e-6*(1-.0017*20))
    al = te.aluminium()
    assert 1/al.at(300.)["electrical"] == close(3e-8) and al.at(300.)["capacity"] == close(24.247/26.9815386*2.699e6)
    assert te.oxide().electrical is None and te.nitride().seebeck is None
    assert te.nitrogen(300.) == close(.025969) and te.nitrogen([250., 325.])[1] > te.nitrogen(250.)
    for wrong in (lambda: te.silicon(), lambda: te.silicon(donors=1e16, acceptors=1e16), lambda: te.silicon(donors=1e16, temperature=[50., 300.]), lambda: te.polysilicon("q"),
                  lambda: te.polysilicon("n", seebeck=1e-4), lambda: te.silicon_resistivity(1e21, "n"), lambda: te.nitrogen(100.), lambda: te.aluminium([300., 290.])):
        with pytest.raises(ValueError):
            wrong()
