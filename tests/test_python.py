"""Python API and examples."""

import itertools
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import electronsim as es
from electronsim import device

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))


def test_warnings_of_an_analysis_join_those_of_the_netlist():
    # 1 pA into a leak of 1 Tohm behind wires of 1 mohm: the leak is rounded away beside the wires
    net = "I1 0 a 1p\nR1 a b 1m\nR2 b c 1m\nR3 c a 1m\nR4 c 0 1T\n"
    ckt = es.Circuit(net)
    assert ckt.warnings == []
    for _ in range(2):          # (said once, however often it is run)
        ckt.op()
        assert len(ckt.warnings) == 1 and "is uncertain by about" in ckt.warnings[0]
    ckt = es.Circuit(net + ".op\n")
    ckt.run()
    assert len(ckt.warnings) == 1 and "is uncertain by about" in ckt.warnings[0]
    ckt = es.Circuit("V1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n")
    ckt.op()
    assert ckt.warnings == []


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
    # a current for the output: 1 V across 1k with the output held at 0 V
    sense = es.Circuit("V1 a 0 1\nR1 a b 1k\nVout b 0 0\n").tf("I(Vout)", "v1")
    assert (sense["gain"], sense["output_resistance"]) == (pytest.approx(1e-3, rel=1e-9, abs=0.0), pytest.approx(1e3, rel=1e-9, abs=0.0))
    with pytest.raises(RuntimeError, match="no reference node"):
        ckt.tf("i(v1)", "v1", reference="out")
    with pytest.raises(KeyError, match="no signal"):
        ckt.op()["v(nope)"]
    with pytest.raises(RuntimeError, match="not defined"):
        es.Circuit("D1 a 0 missing\nR1 a 0 1k\n")


def test_sensitivities():
    # v = 5 g1 / (g1 + g2 + gl)
    s = es.Circuit("V1 in 0 5\nR1 in out 1k\nR2 out 0 2k\nRL out 0 10k\nC1 out 0 1n\n")
    dc = s.sens("out")
    assert dc["r1"] == pytest.approx(-(5 - 3.125) / 1.6e-3 / 1e6, rel=1e-9, abs=0.0) and dc["v1"] == pytest.approx(0.625, rel=1e-9, abs=0.0)
    assert dc.meta["values"]["r1"] == 1e3 and dc.meta["output"] == [pytest.approx(3.125)]
    ac = es.Circuit("V1 in 0 0 ac 1\nR1 in out 1k\nC1 out 0 1n\n").sens("v(out)", "dec", 1, 1e4, 1e6)
    s = 2j * np.pi * ac.frequency
    assert np.allclose(ac["c1"], -1e3 * s / (1 + 1e-6 * s) ** 2, rtol=1e-8, atol=0.0)
    # the line of a netlist runs, and is not an operating point
    [run] = es.Circuit("V1 in 0 5\nR1 in out 1k\nR2 out 0 2k\n.sens v(out)\n").run()
    assert run.kind == "sens" and run["r2"] == pytest.approx(5 / 3e3 - 5 * 2e3 / 3e3**2, rel=1e-9, abs=0.0)


def test_noise_parameters_of_a_two_port():
    # a series resistor R: its noise voltage alone, F = 1 + R / z0, best source an open circuit
    pad = es.Circuit("R1 a b 25\n")
    sp = pad.sparameters(["a", "b"], "lin", 2, 1e6, 1e9, noise=True)
    assert sp["nf"] == pytest.approx([10 * np.log10(1.5)] * 2, rel=1e-9, abs=0.0) and sp["rn"] == pytest.approx([25.0] * 2, rel=1e-9, abs=0.0)
    assert np.allclose(sp["sopt"], 1.0, atol=1e-6) and np.allclose(sp["nfmin"], 0.0, atol=1e-6)
    assert np.allclose(sp["s21"], 0.8) and sp.noise["temperature"] == pytest.approx(300.15)
    with pytest.raises(KeyError, match="noise=True"):
        pad.sparameters(["a", "b"], "lin", 1, 1e6, 1e6)["nf"]
    with pytest.raises(RuntimeError, match="two-port"):
        pad.sparameters(["a"], "lin", 1, 1e6, 1e6, noise=True)
    # the flag of a netlist
    [run] = es.Circuit("V1 a 0 portnum 1\nV2 b 0 portnum 2\nR1 a b 25\n.sp lin 1 1meg 1meg 1\n").run()
    assert run["nf"][0].real == pytest.approx(10 * np.log10(1.5))


def test_noise_parameters_in_a_touchstone_file(tmp_path):
    # a pad at 27 C, written and read back: its noise figure for a source at 290 K is 1 + 0.5 * 300.15 / 290
    sp = es.Circuit("R1 a b 25\nC1 b 0 1p\n").sparameters(["a", "b"], "lin", 5, 1e8, 1e9, noise=True)
    path = sp.write(tmp_path / "pad.s2p")
    back = es.SParameters.read(path)
    assert back.noise["temperature"] == 290 and np.allclose(back["rn"], 25 * 300.15 / 290, rtol=1e-9, atol=0.0) and np.allclose(back["sopt"], sp["sopt"], rtol=1e-9, atol=0.0)
    assert np.allclose(back.noise["frequency"], sp.frequency, rtol=1e-9, atol=0.0)
    line = back.block("1", ["a", "0", "b", "0"], tmp_path / "again.s2p")
    amp = es.Circuit(f"V1 s 0 0 ac 1\nRs s a 50\n{line}\nRl b 0 50\n")
    nz = amp.noise("v(b)", "v1", "lin", 2, 1e8, 1e9)
    # the resistor of 25 ohm at 27 C in series with the source
    assert np.allclose(nz["onoise(ylin1:noise)"] / nz["onoise(rs:thermal)"], 0.5, rtol=1e-9, atol=0.0)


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


def test_board_examples():
    import gyroscope_readout
    import pcb_termination

    # reflections on a trace: the bounce diagram, and what each termination does
    _, rows = pcb_termination.run()
    by = {name: value for name, value, _, _ in rows}
    for name, value, ref, _ in rows:
        if ref is not None:
            assert value == pytest.approx(ref, rel=1e-4), name
    assert by["no termination: overshoot"] > 30
    assert by["series 30 ohm at the driver: overshoot"] < 0.1
    assert by["50 ohm to ground at the receiver: final level"] == pytest.approx(3.3 * 50 / 70, rel=1e-3)

    # the gyroscope model from atomsim with its read-out: time domain against small signal,
    # the offset from trace coupling against its formula, and the split of the noise
    _, rows = gyroscope_readout.run()
    by = {name: value for name, value, _, _ in rows}
    checked = 0
    for name, value, ref, _ in rows:
        if ref is not None:
            assert value == pytest.approx(ref, rel=0.02), name
            checked += 1
    assert checked == 2
    assert by["scale factor at the demodulated output (small-signal analysis)"] == pytest.approx(1.142e-5, rel=0.01)
    assert by["zero-rate offset without the coupling"] < 1e-3
    assert by["noise floor, 10 cm traces"] > 2 * by["noise floor, 2 cm traces"]


def test_power_grid_example():
    import power_grid

    # the supply mesh of a chip: 14 400 nodes, solved by the sparse LU for meshes
    _, rows = power_grid.run()
    by = {name.split(" (")[0].split(",")[0]: (value, ref) for name, value, ref, _ in rows}
    # 40 x 40 against numpy
    assert next(v for n, v, r, _ in rows if "numpy" in n) == pytest.approx(next(r for n, v, r, _ in rows if "numpy" in n), rel=1e-9)
    assert by["largest difference of the two solutions over the mesh"][0] < 1e-3      # nV
    assert by["unknowns of the mesh of 120 x 120"][0] == 14455
    assert by["current through the bumps together"][0] == pytest.approx(2.0, rel=1e-9)
    fine, coarse = (v for n, v, _, _ in rows if n.startswith("worst static drop, at") or n.startswith("the same on the mesh"))
    assert 3.0 < fine < 5.0 and coarse == pytest.approx(fine, rel=0.05)
    assert by["most loaded bump"][0] > 150
    for name, tol in (("impedance at 1 MHz", 0.01), ("frequency of the peak", 0.01), ("first droop at the hot spot", 0.08), ("ringing after the wake-up", 0.01)):
        value, ref = by[name]
        assert value == pytest.approx(ref, rel=tol), name
    assert by["peak of the impedance"][0] > 500


def test_frequency_sweeps_on_a_gpu():
    # an amplifier with a spread load resistor and gain
    net = """
    .param rc={agauss(4.7k, 300, 3)}
    .param bf={aunif(150, 30)}
    Vcc vcc 0 12
    Vin in 0 dc 0 ac 1
    Cin in b 10u
    R1 vcc b 100k
    R2 b 0 22k
    Rc vcc c {rc}
    Re e 0 1k
    Ce e 0 100u
    Q1 c b e qn
    Cl c 0 20p
    .model qn npn (is=2e-15 bf={bf} vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)
    """
    ckt = es.Circuit(net)
    listed = es.devices()
    assert listed[0] == "cpu"
    with pytest.raises(RuntimeError, match="unknown device|no GPU support"):
        ckt.ac("dec", 5, 10, 1e9, device="gpu:7")
    es.release_gpus()                               # (what an earlier test left open)
    cpu = ckt.ac("dec", 5, 10, 1e9)
    assert np.allclose(ckt.ac("dec", 5, 10, 1e9, device="cpu")["v(c)"], cpu["v(c)"], rtol=0, atol=0)
    assert es.release_gpus() == 0                   # the CPU keeps nothing open
    # the GPU named by ELECTRONSIM_TEST_DEVICE (a test run does not take a GPU by itself: it may be someone's)
    dev = os.environ.get("ELECTRONSIM_TEST_DEVICE")
    if not dev:
        pytest.skip(f"ELECTRONSIM_TEST_DEVICE names no GPU (the devices here: {listed})")
    on = ckt.ac("dec", 5, 10, 1e9, device=dev)
    assert on.names == cpu.names
    assert np.allclose(on.data, cpu.data, rtol=1e-9, atol=1e-12 * abs(cpu.data).max())
    a = ckt.monte_carlo(40, "ac", signals=["v(c)", "i(vin)"], seed=3, sweep="dec", points=5, fstart=10, fstop=1e9)
    b = ckt.monte_carlo(40, "ac", signals=["v(c)", "i(vin)"], seed=3, device=dev, sweep="dec", points=5, fstart=10, fstop=1e9)
    assert a["v(c)"].shape == b["v(c)"].shape == (40, len(cpu.frequency))
    assert np.allclose(a["v(c)"], b["v(c)"], rtol=1e-9) and np.allclose(a["i(vin)"], b["i(vin)"], rtol=1e-9)
    assert abs(a["v(c)"][:, 10]).std() > 0          # the samples differ
    # a circuit with a line is not a batch: the CPU gives the answer, and that is said
    line = es.Circuit("V1 in 0 dc 0 ac 1\nRs in a 50\nT1 a 0 b 0 z0=75 td=0.5n\nRl b 0 30\n")
    with pytest.warns(RuntimeWarning, match=f"^{dev} .* was not used and the CPU did the work"):
        on_cpu = line.ac("dec", 5, 1e6, 1e9, device=dev)
    assert np.array_equal(on_cpu["v(b)"], line.ac("dec", 5, 1e6, 1e9)["v(b)"])
    # a trap that is a short at one frequency of the sweep: its recorded pivot vanishes there, the
    # CPU solves that system with pivots of its own, and that is said
    f0 = 1e6
    trap = es.Circuit(f"V1 in 0 dc 0 ac 1\nR1 in a 50\nL1 a m {1 / (2 * np.pi * f0)!r}\nC1 m 0 {1 / (2 * np.pi * f0)!r}\nR2 a 0 50\n")
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        x = trap.ac("lin", 5, f0, 5 * f0, device=dev)
    assert all("systems of the frequency sweep were solved on the CPU" in str(w.message) for w in said)
    k = np.arange(1, 6)
    y = 1j * (k - 1 / k)                                        # the trap: 1 ohm times this
    assert np.allclose(x["v(a)"], y * 50 / (50 + y) / (50 + y * 50 / (50 + y)), rtol=1e-12, atol=1e-13)
    # the GPU stays open between calls; let go of, it is opened again and answers the same
    assert es.release_gpus() == 1 and es.release_gpus() == 0
    assert np.array_equal(ckt.ac("dec", 5, 10, 1e9, device=dev).data, on.data)


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="this system does not fork")
@pytest.mark.filterwarnings("ignore:This process.*multi-threaded:DeprecationWarning")
def test_a_forked_process_is_told_that_it_cannot_use_the_gpu():
    """A process forked from one that has used a GPU (what multiprocessing
    does by default on Linux before Python 3.14) has a copy of the driver's
    memory without its threads: it waited in the driver for ever. It is
    refused and told what to do, it can still list the devices, and the
    parent goes on."""
    dev = os.environ.get("ELECTRONSIM_TEST_DEVICE")
    if not dev:
        pytest.skip("ELECTRONSIM_TEST_DEVICE names no GPU")
    ckt = es.Circuit("V1 in 0 dc 0 ac 1\nR1 in out 1k\nC1 out 0 1n\n")

    def largest_error():
        r = ckt.ac("dec", 500, 1e3, 1e7, device=dev)
        return float(np.abs(r["v(out)"] - 1 / (1 + 2j * np.pi * np.asarray(r.frequency) * 1e-6)).max())

    def child(answers):
        try:
            largest_error()
            said = "it ran"
        except RuntimeError as e:
            said = str(e)
        answers.put((said, es.devices()))

    assert largest_error() < 1e-14
    here = es.devices()
    fork = multiprocessing.get_context("fork")
    answers = fork.Queue()
    children = [fork.Process(target=child, args=(answers,), daemon=True) for _ in range(6)]
    for c in children:
        c.start()
    mine = max(largest_error() for _ in range(10))
    got = [answers.get(timeout=60) for _ in children]
    for c in children:
        c.join(30)
    assert mine < 1e-14
    for said, listed in got:
        assert dev in said and "forked" in said and "spawn" in said, said
        # (the CUDA driver does not list its devices to such a process)
        assert [d for d in listed if not d.startswith("cuda:")] == [d for d in here if not d.startswith("cuda:")]
    assert largest_error() < 1e-14


@pytest.mark.skipif(sys.platform != "linux", reason="Python forks its worker processes on Linux")
def test_a_forked_process_runs_a_monte_carlo_batch():
    """The threads of a process are not in one forked from it, and a batch
    there waited for them for ever."""
    ckt = es.Circuit("V1 a 0 1\nR1 a b {gauss(1k, 0.05, 1)}\nR2 b 0 1k\n")

    def spread():
        return ckt.monte_carlo(8, "op", seed=3)["v(b)"].tobytes()

    assert in_a_fork(spread) == spread()


def in_a_fork(work):
    """What `work` gives in a process forked from this one, which has done it before."""
    work()
    fork = multiprocessing.get_context("fork")
    answers = fork.Queue()
    child = fork.Process(target=lambda: answers.put(work()), daemon=True)
    child.start()
    answer = answers.get(timeout=60)
    child.join(30)
    return answer


@pytest.mark.skipif(sys.platform != "linux", reason="Python forks its worker processes on Linux")
def test_a_forked_process_runs_the_analyses_that_use_threads():
    """Sensitivities, shooting, harmonic balance and the model of a lossy
    line divide their work among threads, which a forked process has to start
    for itself."""
    rectifier = es.Circuit("V1 a 0 sin(0 5 1meg)\nD1 a b dx\nR1 b 0 1k\nC1 b 0 1n\n.model dx d(is=1e-14 rs=1)\n")
    stage = "V1 a 0 0.7\nV2 c 0 3\nR1 c d 1k\nQ1 d a 0 qn\n.model qn npn(is=1e-16 bf=100)\n"

    # (a process keeps the models of its lines: the forked one gets a line that its parent has not had)
    ohms = itertools.count(20)

    def results():
        orbit = rectifier.pss(1e-6, steps=64)
        balance = rectifier.hb([1e6], [8])
        line = f"O1 a 0 b 0 m\nR2 b 0 50\n.model m ltra r={next(ohms)} l=250n c=100p len=1\n"
        wave = es.Circuit("V1 s 0 pulse(0 1 0 1n)\nR1 s a 50\n" + line).tran(1e-10, 1e-8)
        return repr((es.Circuit(stage).sens("v(d)"), orbit["v(b)"].tobytes(), balance["v(b)"].tobytes(), wave["v(b)"].tobytes()))

    assert in_a_fork(results) == results()


def test_many_signals_at_once():
    ckt = es.Circuit("V1 a 0 3\nR1 a b 1k\nR2 b c 1k\nR3 c 0 1k\n")
    op = ckt.op()
    assert np.allclose(op.signals(["v(a)", "V(B)", "v(c)"]), [3, 2, 1])
    tr = ckt.tran(1e-6, 1e-5)
    assert tr.signals(["v(a)", "v(c)"]).shape == (2, len(tr.time))
    assert "v(b)" in tr and "v(x)" not in tr
    with pytest.raises(KeyError, match="no signal 'v\\(x\\)'"):
        op["v(x)"]
    # the factorisation can be asked for; the answer is the same
    general = es.Circuit("V1 a 0 3\nR1 a b 1k\nR2 b c 1k\nR3 c 0 1k\n.options solver=general\n").op()
    assert np.allclose(general.signals(["v(a)", "v(b)", "v(c)"]), [3, 2, 1])
    with pytest.raises(RuntimeError, match="solver is auto, program, general or supernodal"):
        es.Circuit(".options solver=best\nR1 a 0 1\n")


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_agreement_with_ngspice():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_ngspice.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_formula_sources_and_transmission_line():
    # a multiplier, a table, and a current named in a formula
    ckt = es.Circuit("""
    Va a 0 2
    Vb b 0 3
    Vs a s 0
    R1 s 0 1k
    B1 m 0 V = v(a)*v(b) + 1k*i(vs)
    E1 t 0 table {v(a)} = (0,0) (1,10) (5,50)
    """)
    op = ckt.op()
    assert op["v(m)"] == pytest.approx(8.0)
    assert op["v(t)"] == pytest.approx(20.0)
    # a step into an open line doubles at the far end after one delay
    line = es.Circuit("V1 in 0 pulse(0 1 0 10p 10p 1 2)\nRs in a 50\nT1 a 0 b 0 z0=50 td=1n\nRl b 0 1g\n")
    tr = line.tran(20e-12, 4e-9)
    assert np.interp(0.5e-9, tr.time, tr["v(b)"]) == pytest.approx(0.0, abs=1e-6)
    assert np.interp(1.5e-9, tr.time, tr["v(b)"]) == pytest.approx(1.0, abs=1e-4)
    assert np.interp(1.5e-9, tr.time, tr["v(a)"]) == pytest.approx(0.5, abs=1e-4)
    assert np.interp(3.0e-9, tr.time, tr["v(a)"]) == pytest.approx(1.0, abs=1e-4)


def test_s_parameters_and_touchstone(tmp_path):
    # a 10 dB pi attenuator in 50 ohm: S21 = 10^(-10/20), matched
    att = es.Circuit("R1 a 0 96.25\nR2 a b 71.15\nR3 b 0 96.25\n")
    sp = att.sparameters(["a", "b"], "lin", 5, 1e6, 1e9)
    assert sp.ports == 2 and sp.s.shape == (5, 2, 2)
    assert np.allclose(abs(sp["s21"]), 10 ** (-10 / 20), atol=2e-4)
    assert np.allclose(abs(sp["s11"]), 0.0, atol=2e-4)
    # to a file and back, with a capital letter in its name
    path = sp.write(tmp_path / "Pad.s2p", comment="10 dB pad")
    back = es.SParameters.read(path)
    assert np.allclose(back.s, sp.s) and back.z0 == 50.0 and np.allclose(back.frequency, sp.frequency)
    with pytest.raises(ValueError, match=".s2p"):
        sp.write(tmp_path / "pad.s3p")
    # the file as a block between a source and a load: 1 V becomes 0.5 V * 0.316
    line = sp.block("pad", ["x", "0", "y", "0"], tmp_path / "pad.s2p")
    bench = es.Circuit(f"V1 in 0 dc 1 ac 1\nRs in x 50\n{line}\nRl y 0 50\n")
    assert bench.warnings == []
    assert abs(bench.ac("lin", 3, 1e7, 5e8)["v(y)"]) == pytest.approx(0.5 * 10 ** (-0.5), abs=2e-4)
    assert bench.op()["v(y)"] == pytest.approx(0.5 * 10 ** (-0.5), abs=2e-4)
    # arrays from elsewhere (a field solver): a one-port given as a vector
    one = es.SParameters([1e9, 2e9], [0.5, 0.25j])
    assert one.ports == 1 and one["s11"][1] == 0.25j


def test_s_parameters_between_the_ports_of_a_netlist():
    # a 6 dB attenuator between a 50 ohm port and a 50 ohm port: matched, half the voltage
    ckt = es.Circuit("V1 a 0 dc 0 portnum 1\nR1 a m 16.667\nR2 m 0 66.667\nR3 m b 16.667\nV2 b 0 dc 0 portnum 2\n")
    sp = ckt.sparameters(None, "lin", 3, 1e6, 3e6)
    assert sp.ports == 2 and sp.z0 == 50.0
    assert abs(sp["s11"]).max() < 1e-4
    np.testing.assert_allclose(sp["s21"], 0.5, atol=1e-4)
    assert "# Hz S RI R 50" in sp.to_touchstone().replace("HZ", "Hz")
    # ports of different reference resistances: power waves, and no single-reference file
    ckt = es.Circuit("V1 a 0 dc 0 portnum 1\nR1 a b 30\nV2 b 0 dc 0 portnum 2 z0 75\n")
    sp = ckt.sparameters(None, "lin", 1, 1e6, 1e6)
    np.testing.assert_allclose(sp.z0, [50.0, 75.0])
    np.testing.assert_allclose(sp["s21"], 2 * np.sqrt(50 * 75) / 155, rtol=1e-9)
    np.testing.assert_allclose(sp["s11"], (30 + 75 - 50) / 155, rtol=1e-9)
    with pytest.raises(ValueError, match="one reference resistance"):
        sp.to_touchstone()
    # the directive in a netlist gives the same table
    res = es.simulate("ports\nV1 a 0 dc 0 portnum 1\nR1 a b 30\nV2 b 0 dc 0 portnum 2 z0 75\n.sp lin 1 1meg 1meg\n")
    table = res[0] if isinstance(res, (list, tuple)) else res
    np.testing.assert_allclose(table["s21"], sp["s21"])


def osdi_library():
    for profile in ("release", "debug"):
        for name in ("libosdi_testmodels.so", "libosdi_testmodels.dylib", "osdi_testmodels.dll"):
            if (ROOT / "target" / profile / name).is_file():
                return ROOT / "target" / profile / name
    return None


def test_signals_are_found_whatever_the_case_of_their_names():
    # a compiled model names its noise sources as its author wrote them ("Rs")
    r = es.circuit.Result(dict(kind="noise", sweep_name="frequency", sweep=[1.0], names=["onoise", "onoise(n1:Rs)"], data=[[3.0], [2.0]], meta={}))
    assert r["onoise(n1:Rs)"][0] == r["onoise(N1:rs)"][0] == 2.0 and r["ONOISE"][0] == 3.0
    with pytest.raises(KeyError, match="no signal 'onoise\\(n1:Rd\\)'"):
        r["onoise(n1:Rd)"]


@pytest.mark.skipif(osdi_library() is None, reason="the OSDI test library is not built (cargo build --release -p osdi-testmodels -p osdi-testmodels-v04)")
def test_compact_models_from_an_osdi_library():
    lib = osdi_library()
    info = es.osdi_modules(lib)
    assert [m["name"] for m in info["modules"]] == ["es_diode", "es_mos", "es_rc", "es_rc_m"]
    diode = info["modules"][0]
    assert diode["terminals"] == ["A", "C"] and diode["internal_nodes"] == ["CI"]
    assert {p["name"]: p["of"] for p in diode["parameters"]}["rs"] == "model"
    # the compiled diode beside the built-in one of the same equations
    net = "V1 in 0 dc 1\nR1 in a 100\nN1 a 0 dx\nR2 in b 100\nD1 b 0 dr\n.model dx es_diode is=2e-14 n=1.1 rs=2\n.model dr d (is=2e-14 n=1.1 rs=2)\n.options reltol=1e-7\n"
    dc = es.Circuit(net, osdi=[lib]).dc("v1", -1, 2, 0.05)
    np.testing.assert_allclose(dc["v(a)"], dc["v(b)"], atol=1e-7)
    assert "v(n1#ci)" in dc.names
    # the library named by the netlist itself
    op = es.Circuit(f'.osdi "{lib}"\n' + net).op()
    assert abs(op["v(a)"] - op["v(b)"]) < 1e-7
    with pytest.raises(RuntimeError, match="not a module of a loaded OSDI library"):
        es.Circuit(net)


def test_poles_and_zeros_reproduce_the_frequency_response():
    # a two-stage amplifier of controlled sources with a compensation capacitor
    net = """
Vin in 0 dc 0 ac 1
G1 0 a in 0 1m
R1 a 0 100k
C1 a 0 1p
G2 0 out a 0 -10m
R2 out 0 10k
C2 out 0 5p
Cc a out 2p
"""
    ckt = es.Circuit(net)
    pz = ckt.pz("v(out)", "vin")
    assert len(pz.poles) == 2 and len(pz.zeros) == 1
    assert np.all(pz.poles.real < 0)
    # the compensation capacitor feeds forward: a zero at gm2 / Cc
    np.testing.assert_allclose(pz.zeros[0], 10e-3 / 2e-12, rtol=1e-9)
    np.testing.assert_allclose(pz.gain, -1e-3 * 100e3 * 10e-3 * 10e3, rtol=1e-9)
    ac = ckt.ac("dec", 5, 1e2, 1e11)
    np.testing.assert_allclose(pz.at(ac.sweep), ac["v(out)"], rtol=1e-8)
    # the dominant pole, by Miller's estimate: 1 / (R1 (C1 + Cc (1 + gm2 R2)))
    estimate = 1 / (100e3 * (1e-12 + 2e-12 * (1 + 100)))
    assert abs(abs(pz.poles[0]) / estimate - 1) < 0.05
    with pytest.raises(RuntimeError, match="lumped"):
        es.Circuit("V1 in 0 ac 1\nT1 in 0 out 0 z0=50 td=1n\nR1 out 0 50\n").pz("v(out)", "v1")


def test_zeros_at_the_origin_and_the_response_built_from_them():
    # a series L and C into a resistor: H = s R C / (1 + s R C + s^2 L C)
    r, l, c = 100.0, 1e-3, 1e-9
    ckt = es.Circuit(f"V1 in 0 dc 0 ac 1\nL1 in a {l}\nC1 a out {c}\nR1 out 0 {r}\n")
    pz = ckt.pz("v(out)", "v1")
    np.testing.assert_array_equal(pz.zeros, [0.0])
    assert pz.gain == 0.0
    np.testing.assert_allclose(pz.leading, r * c, rtol=1e-9)
    expected = np.roots([l * c, r * c, 1.0])
    np.testing.assert_allclose(np.sort_complex(pz.poles), np.sort_complex(expected), rtol=1e-9)
    f = np.logspace(3, 7, 41)
    s = 2j * np.pi * f
    np.testing.assert_allclose(pz.at(f), s * r * c / (1 + s * r * c + s**2 * l * c), rtol=1e-9)
    # two capacitor-resistor sections one after the other: two zeros at the origin,
    # H = s^2 R1 C1 R2 C2 / (1 + s (R1 C1 + R2 C2 + R1 C2) + s^2 R1 C1 R2 C2)
    r1, c1, r2, c2 = 1e3, 1e-9, 1e5, 1e-11
    ckt = es.Circuit(f"V1 in 0 dc 0 ac 1\nC1 in a {c1}\nR1 a 0 {r1}\nC2 a out {c2}\nR2 out 0 {r2}\n")
    pz = ckt.pz("v(out)", "v1")
    np.testing.assert_array_equal(pz.zeros, [0.0, 0.0])
    np.testing.assert_allclose(pz.leading, r1 * c1 * r2 * c2, rtol=1e-9)
    k = r1 * c1 * r2 * c2
    np.testing.assert_allclose(pz.at(f), s**2 * k / (1 + s * (r1 * c1 + r2 * c2 + r1 * c2) + s**2 * k), rtol=1e-9)


@pytest.mark.skipif(not hasattr(signal, "SIGPIPE"), reason="no SIGPIPE on this platform")
def test_the_command_stops_quietly_when_its_reader_does():
    """`electronsim --help | head` used to end with a Rust panic and a Python
    traceback: Python ignores SIGPIPE, so the write into the closed pipe
    failed instead of ending the program. The reader here is gone before the
    command writes anything."""
    p = subprocess.Popen([sys.executable, "-m", "electronsim", "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdout.close()
    err = p.stderr.read().decode(errors="replace")
    p.wait(timeout=120)
    assert "Traceback" not in err and "panicked" not in err, err
    assert p.returncode in (0, -signal.SIGPIPE), (p.returncode, err)


def test_gear_integrates_a_capacitor_discharge_to_second_order():
    ckt = es.Circuit("R1 x 0 1\nC1 x 0 1 ic=1\n.options method=gear")
    errors = [abs(ckt.tran(h, 1, tmax=h, uic=True)["v(x)"][-1] - np.exp(-1)) for h in (1/64, 1/128)]
    assert 3.8 < errors[0] / errors[1] < 4.2


def test_shooting_period_harmonics_and_netlist_agree():
    c = es.Circuit("V1 in 0 sin(0 1 1)\nR1 in x 1\nC1 x 0 1\n.pss auto steps=128")
    a, b = c.pss(steps=128), c.run()[0]
    assert a.period == b.period == 1
    assert np.array_equal(a.harmonics("v(x)"), b.harmonics("v(x)"))
    assert abs(a.harmonics("v(x)")[1]/(-.5j/(1+2j*np.pi))-1) < .001
    assert a.meta["mismatch"] < 1e-10
    with pytest.raises(Exception, match="commensurate"):
        c.pss(.8)
    # a frequency given as the period, which would hold 6e10 pulses
    with pytest.raises(Exception, match="not a frequency"):
        es.Circuit("V1 in 0 pulse(0 1 0 1n 1n 1u 4u)\nR1 in x 1k\nC1 x 0 1n").pss(250e3)
    with pytest.raises(Exception, match="did not start"):
        es.Circuit("R1 x 0 1\nC1 x 0 1").pss(1,oscillator=True)


def _mean(result, name):
    t, v = np.asarray(result.time), np.asarray(result[name])
    return np.sum(.5*(v[1:]+v[:-1])*np.diff(t))/(t[-1]-t[0])


@pytest.mark.parametrize("steps", [64, 100, 1024])
def test_shooting_of_a_synchronous_buck_gives_the_duty_cycle_law(steps):
    # Two transistors, written as conductances of the gate voltage, change
    # state together halfway up and down the gate's edges, much shorter than
    # an output interval: the upper one conducts for edge + high. The
    # inductor holds no mean voltage and the capacitor no mean current over
    # a period, so the mean output is D Vin/(1 + ron/R) whatever the ripple.
    period, edge, high, ron, load = 10e-6, 20e-9, 3.313e-6, 10e-3, 2.
    c = es.Circuit(f"""Vin in 0 12
Vg g 0 pulse(0 1 0 {edge} {edge} {high} {period})
B1 in sw i=v(in,sw)*(1n+{1/ron}/(1+exp((.5-v(g))/5m)))
B2 sw 0 i=v(sw)*(1n+{1/ron}/(1+exp((v(g)-.5)/5m)))
L1 sw out 22u
C1 out 0 10u
R1 out 0 {load}""")
    r = c.pss(period, steps=steps)
    assert _mean(r, "v(out)") == pytest.approx((edge+high)/period*12/(1+ron/load), rel=1e-4)


def test_shooting_closes_a_period_of_large_signals_on_a_fine_mesh():
    # A series resonance of quality factor 628 driven at 100 V: at resonance
    # the resistor takes all of the source and the reactances hold w L/R
    # times it, 62.8 kV. Rounding alone keeps such a period from closing to
    # ten digits.
    w = 2e6*np.pi
    c = es.Circuit(f"V1 in 0 sin(0 100 1meg)\nL1 in a 100u\nC1 a out {1/(w**2*100e-6)!r}\nR1 out 0 1")
    r = c.pss(1e-6, steps=8192)
    assert 2*abs(r.harmonics("v(out)")[1]) == pytest.approx(100, rel=1e-5)
    assert 2*abs(r.harmonics("v(a)")[1]) == pytest.approx(100*w*100e-6, rel=1e-5)


@pytest.mark.parametrize("tstab", [0., 30.])
def test_shooting_finds_discontinuous_conduction_of_a_buck_from_any_start(tstab):
    # Erickson and Maksimovic, Fundamentals of Power Electronics, section 5.2:
    # with K = 2L/(RT) below 1 - D the inductor current reaches zero and
    # V/Vin = 2/(1 + sqrt(1 + 4K/D^2)). The operating point (switch off,
    # output at zero) and thirty periods of start-up are both far from it.
    period, duty, vin, coil, load = 10e-6, .3, 24., 10e-6, 20.
    c = es.Circuit(f"""Vin in 0 {vin}
Vg g 0 pulse(0 1 0 10n 10n {duty*period-10e-9} {period})
S1 in sw g 0 sw
.model sw sw (ron=1m roff=1e9 vt=.5 vh=.1)
D1 0 sw ideal
.model ideal d (is=1e-12 n=.01)
L1 sw out {coil}
C1 out 0 100u
R1 out 0 {load}""")
    k = 2*coil/(load*period)
    assert k < 1-duty
    r = c.pss(period, steps=500, tstab=tstab*period)
    assert _mean(r, "v(out)") == pytest.approx(vin*2/(1+np.sqrt(1+4*k/duty**2)), rel=3e-3)
    assert np.min(r["i(l1)"]) > -1e-3 and np.sum(np.abs(r["i(l1)"]) < 1e-3) > 100


@pytest.mark.parametrize("load, tstab", [(200., 0.), (200., 40.), (5., 0.), (5., 40.)])
def test_shooting_of_a_flyback_follows_the_conversion_laws(load, tstab):
    # Erickson and Maksimovic, section 6.3.4 and problem 5.x forms: in
    # continuous conduction V = Vin n D/(1 - D); when the magnetising
    # current returns to zero each period the energy Lp Ipk^2/2 taken from
    # the input goes to the load, V = Vin D sqrt(R T/(2 Lp)).
    period, duty, vin, primary, ratio = 10e-6, .4, 24., 200e-6, .5
    c = es.Circuit(f"""Vin in 0 {vin}
Vg g 0 pulse(0 1 0 10n 10n {duty*period-10e-9} {period})
L1 in d {primary}
L2 0 a {primary*ratio**2}
K1 L1 L2 1
S1 d 0 g 0 sw
.model sw sw (ron=1m roff=1e8 vt=.5 vh=.1)
D1 a out ideal
.model ideal d (is=1e-12 n=.01)
C1 out 0 47u
R1 out 0 {load}""")
    boundary = 2*primary*ratio**2/((1-duty)**2*period)
    expected = vin*ratio*duty/(1-duty) if load < boundary else vin*duty*np.sqrt(load*period/(2*primary))
    r = c.pss(period, steps=500, tstab=tstab*period)
    assert _mean(r, "v(out)") == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("tstab", [0., 2.5e-6, 7e-6])
def test_the_time_axis_of_a_shot_orbit_is_the_time_of_the_netlist(tstab):
    # The orbit starts on a whole number of periods, so a pulse delayed by
    # 0.3 periods rises at 0.3 periods of the orbit, and the fundamental of
    # a delayed sine through an RC is -j/2 exp(-j w td)/(1 + j w R C).
    c = es.Circuit("V1 in 0 pulse(0 1 300n 10n 10n 190n 1u)\nV2 s 0 sin(0 1 1meg 300n)\nR1 s x 1k\nC1 x 0 100p")
    r = c.pss(1e-6, steps=200, tstab=tstab)
    assert r.meta["start_time"] == pytest.approx(max(1., np.ceil(tstab/1e-6))*1e-6, rel=1e-12, abs=0.)
    drive = np.interp(r.time, [0, 300e-9, 310e-9, 500e-9, 510e-9, 1e-6], [0, 0, 1, 1, 0, 0])
    np.testing.assert_allclose(r["v(in)"], drive, atol=1e-9)
    w = 2e6*np.pi
    assert r.harmonics("v(x)")[1] == pytest.approx(-.5j*np.exp(-1j*w*300e-9)/(1+1j*w*1e-7), rel=2e-3)


def test_shooting_a_relaxation_oscillation_takes_the_steps_of_a_transient():
    # x'' - mu (1 - x^2) x' + x = 0 at mu = 100 spends most of the period on
    # two slow branches and jumps between them. Dorodnitsyn's expansions
    # (1947) for large mu, with alpha = 2.338107 the first zero of Ai(-x)
    # and b0 = 0.1723: the period is mu (3 - 2 ln 2) + 3 alpha mu^(-1/3)
    # - (2/3) ln(mu)/mu - 1.3246/mu = 162.838 and the amplitude is
    # 2 + (alpha/3) mu^(-4/3) - (16/27) ln(mu)/mu^2
    # + (3 b0 - 1 + 2 ln 2 - 8 ln 3)/(9 mu^2) = 2.00132.
    mu = 100.
    c = es.Circuit(f"C1 x 0 1\nL1 x 0 1\nB1 x 0 i={mu}*(v(x)**3/3-v(x))\n.ic v(x)=1")
    alpha, b0 = 2.338107, .1723
    period = mu*(3-2*np.log(2))+3*alpha*mu**(-1/3)-2/3*np.log(mu)/mu-1.3246/mu
    peak = 2+alpha/3*mu**(-4/3)-16/27*np.log(mu)/mu**2+(3*b0-1+2*np.log(2)-8*np.log(3))/(9*mu**2)
    net = f"C1 x 0 1\nL1 x 0 1\nB1 x 0 i={mu}*(v(x)**3/3-v(x))\n.ic v(x)=1"
    for steps in (64, 256, 2048):
        assert es.Circuit(net).pss(160., steps=steps, tstab=600., oscillator=True).period == pytest.approx(period, rel=2e-3)
    r = es.Circuit(net+"\n.options reltol=1e-5").pss(160., steps=2048, tstab=600., oscillator=True)
    assert r.period == pytest.approx(period, rel=3e-4)
    assert np.max(np.abs(r["v(x)"])) == pytest.approx(peak, rel=3e-4)


def _runge_kutta_period(rate, y, h, cycles):
    """The last period of y' = rate(y) between rising zero crossings of y[0], by the fourth-order Runge-Kutta method."""
    crossings, i = [], 0
    while len(crossings) <= cycles:
        a = rate(y); b = rate(y+h/2*a); c = rate(y+h/2*b); d = rate(y+h*c)
        new = y+h/6*(a+2*b+2*c+d)
        if y[0] < 0 <= new[0]:
            crossings.append(h*(i+y[0]/(y[0]-new[0])))
        y, i = new, i+1
    return crossings[-1]-crossings[-2]


def test_the_period_of_an_oscillator_does_not_depend_on_its_guess():
    # The van der Pol oscillator at mu = 10, whose jumps need more than 64
    # steps a period.
    reference = _runge_kutta_period(lambda y: np.array([y[1], 10*(1-y[0]**2)*y[1]-y[0]]), np.array([2., 0.]), 1e-3, 2)
    c = es.Circuit("C1 x 0 1\nL1 x 0 1\nB1 x 0 i=10*(v(x)**3/3-v(x))\n.ic v(x)=1\n.options reltol=1e-5")
    runs = [c.pss(guess*reference, steps=64, tstab=100., oscillator=True) for guess in (.8, 1., 1.2)]
    assert all(r.meta["points"] > 64 for r in runs)
    assert all(r.period == pytest.approx(reference, rel=1e-3) for r in runs)
    assert max(r.period for r in runs)/min(r.period for r in runs)-1 < 1e-7


@pytest.mark.parametrize("options, tolerance", [("", 2e-2), (".options reltol=1e-5\n", 1e-3)])
def test_shooting_finds_the_cycle_of_a_long_ring(options, tolerance):
    # 51 inverting stages v' = -v - tanh(5 v_previous) on 256 steps, five to
    # a stage: the step control adds what the edges need.
    n = 51
    start = np.zeros(n)
    start[0] = .1
    reference = _runge_kutta_period(lambda v: -v-np.tanh(5*np.roll(v, 1)), start, .05, 3)
    net = "".join(f"B{i} n{(i+1)%n} 0 i=v(n{(i+1)%n})+tanh(5*v(n{i}))\nC{i} n{i} 0 1\n" for i in range(n))
    r = es.Circuit(net+".ic v(n0)=.1\n"+options).pss(75., steps=256, oscillator=True, phase="n0")
    assert r.period == pytest.approx(reference, rel=tolerance)


def test_shooting_an_astable_multivibrator_runs_on_from_a_poor_start():
    # A comparator with the output +-10 V, half of it fed back, charges C
    # through R from one threshold to the other: 2 R C ln 3 for the ideal
    # one. With this comparator's gain of 1000, its output resistance of
    # 100 ohm and its time constant of 0.1 us the period is 1.0028705 times
    # that and the peak 4.96797 V, from the equations of x and n by
    # SciPy's solve_ivp (Radau, rtol 1e-9, atol 1e-10).
    r, c = 10e3, 100e-9
    ideal = 2*r*c*np.log(3)
    ckt = es.Circuit(f"""B1 0 x i=(10*tanh(1e3*(v(p)-v(n)))-v(x))/100
C2 x 0 1n
R3 x p 100k
R4 p 0 100k
R1 x n {r}
C1 n 0 {c}
.ic v(n)=-1
.options reltol=1e-5
""")
    # (The switching instants hang on the time steps, and a guess in fifty
    # does not get there. At reltol=1e-6 half of them do not, among guesses
    # that differ in the ninth digit.)
    found = 0
    for guess in np.array([0.998, 0.999, 1., 1.001, 1.002])*ideal:
        try:
            orbit = ckt.pss(guess, steps=4096, oscillator=True, phase="n")
        except RuntimeError:
            continue
        assert orbit.period == pytest.approx(1.0028705*ideal, rel=1e-4, abs=0.)
        assert np.max(orbit["v(n)"]) == pytest.approx(4.96797, rel=1e-3, abs=0.)
        found += 1
    assert found >= 4


def test_equal_steps_balance_the_charge_of_every_capacitor():
    # Two pump stages behind three diodes: each period carries the load's
    # charge through every diode, so the supply delivers the load current
    # and the clocks, which drive capacitors only, none. A large trtol keeps
    # the output intervals as the steps, on which the sum of every capacitor
    # current over the period is zero.
    c = es.Circuit("""Vin in 0 3
Vc1 c1 0 pulse(0 3 0 10n 10n 480n 1u)
Vc2 c2 0 pulse(3 0 0 10n 10n 480n 1u)
D1 in a dx
D2 a b dx
D3 b out dx
C1 a c1 10n
C2 b c2 10n
C3 out 0 10n
I1 out 0 1m
.model dx d(is=1e-12)
.options trtol=1e3
""")
    r = c.pss(1e-6, steps=400)
    assert r.meta["points"] == 400
    mean = {name: np.mean(np.asarray(r[name])[:-1]) for name in ("i(vin)", "i(vc1)", "i(vc2)")}
    assert mean["i(vin)"] == pytest.approx(-1e-3, rel=1e-8, abs=0.)
    assert abs(mean["i(vc1)"]) < 1e-11 and abs(mean["i(vc2)"]) < 1e-11


@pytest.mark.parametrize("delay, closed", [(.25, True), (.75, False)])
def test_a_switch_with_hysteresis_begins_the_period_in_the_state_it_ends_it_in(delay, closed):
    # The ramp rises for 0.5 us and falls for 0.5 us; the switch closes above
    # 0.7 and opens below 0.3. The orbit starts on the first whole period
    # after the delay, with the ramp near 0.5: the switch is still closed on
    # the way down and still open on the way up. It is closed for
    # 0.5 us of each period of 1.001 us (the ramp stays at its peak for 1 ns
    # and crosses both thresholds 0.35 us after an end).
    c = es.Circuit(f"Vd c 0 pulse(0 1 {delay}u .5u .5u 1n 1.001u)\nV1 in 0 1\nR1 in o 1k\nS1 o 0 c 0 sw\n"
                   ".model sw sw(vt=.5 vh=.2 ron=1 roff=1e9)")
    r = c.pss(1.001e-6, steps=1000)
    on, off = 1/1001, 1/(1+1e-6)
    v = np.asarray(r["v(o)"])
    assert v[0] == v[-1] == pytest.approx(on if closed else off, rel=1e-6)
    assert np.mean(v[:-1]) == pytest.approx(off+(on-off)*.501/1.001, abs=2e-3)


@pytest.mark.parametrize("method", ["gear", "trap"])
def test_shooting_finds_a_relaxation_oscillation_of_a_switch_with_hysteresis(method):
    # The switch discharges the capacitor from 7 V to 3 V through 50 ohm: two
    # exponentials between known levels.
    r, c, ron, high, low = 10e3, 10e-9, 50., 7., 3.
    g = 1/r+1/ron
    level = 10/r/g
    period = r*c*np.log((10-low)/(10-high))+c/g*np.log((high-level)/(low-level))
    net = f"V1 a 0 10\nR1 a x {r}\nC1 x 0 {c} ic=0\nS1 x 0 x 0 sw\n.model sw sw(ron={ron} roff=1e12 vt=5 vh=2)"
    for steps, tolerance in ((32, 1e-3), (128, 2e-4), (512, 1e-4)):
        orbit = es.Circuit(net).pss(.95*period, steps=steps, tstab=20*period, oscillator=True, method=method)
        assert orbit.period == pytest.approx(period, rel=tolerance, abs=0)
        assert np.max(orbit["v(x)"]) <= high*(1+1e-6) and np.min(orbit["v(x)"]) >= low*(1-1e-6)
        assert orbit.meta["iterations"] <= 10
    fine = es.Circuit(net+"\n.options reltol=1e-6").pss(period, steps=1024, tstab=20*period, oscillator=True, method=method)
    assert fine.period == pytest.approx(period, rel=2e-6, abs=0)


def test_shooting_finds_the_cycle_of_a_hysteretic_buck_converter():
    # The switch closes while the output is low and opens while it is high.
    # Between two changes the circuit is linear: the cycle solves for the two
    # inductor currents and the two times, with matrix exponentials.
    vin, l, rl, c, load, ron, vt, vh = 12., 10e-6, .02, 22e-6, 2., .03, 5., .05
    a = np.array([[-(rl+ron)/l, -1/l], [1/c, -1/(load*c)]])
    values, vectors = np.linalg.eig(a)
    rest = -np.linalg.solve(a, [vin/l, 0.])

    def flow(x, t, u):
        w = np.linalg.solve(vectors, x-u*rest)
        return (vectors @ (np.exp(values*t)*w)).real+u*rest
    net = (f"Vin in 0 {vin}\nVt ref 0 {vt}\nS1 in sw ref out s\nS2 0 sw out ref s\n"
           f"L1 sw m {l} ic=2.5\nRl m out {rl}\nC1 out 0 {c} ic={vt}\nRo out 0 {load}\n"
           f".model s sw(ron={ron} roff=1e9 vt=0 vh={vh})\n.options reltol=1e-6")
    # the exact cycle, from an event-by-event run to its steady state
    x, u, times = np.array([2.5, vt]), 1., []
    for _ in range(400):
        target, t, h = (vt+vh if u else vt-vh), 0., 2e-8
        while (flow(x, t+h, u)[1]-target)*(1 if u else -1) < 0:
            t += h
        low, high = t, t+h
        for _ in range(60):
            mid = .5*(low+high)
            low, high = (mid, high) if (flow(x, mid, u)[1]-target)*(1 if u else -1) < 0 else (low, mid)
        x, u = flow(x, high, u), 1.-u
        times.append(high)
    period = times[-1]+times[-2]
    orbit = es.Circuit(net).pss(period, steps=1000, tstab=40*period, oscillator=True, phase="out")
    assert orbit.period == pytest.approx(period, rel=1e-5, abs=0)
    # the mean over the cycle: of each phase, the integral of its exponentials
    mean = 0.
    for time in times[-2:]:
        w = np.linalg.solve(vectors, x-u*rest)
        mean += ((vectors @ ((np.exp(values*time)-1)/values*w)).real+u*rest*time)[1]
        x, u = flow(x, time, u), 1.-u
    assert np.mean(orbit["v(out)"][:-1]) == pytest.approx(mean/period, rel=1e-5, abs=0)


def test_periodic_small_signal_analyses_refuse_switching_instants_that_move():
    # A pulse-width modulator: the mean of the output is 5 V times the part of
    # the period during which the input is above the ramp.
    net = ("Vdd d 0 5\nVin c 0 dc 1.1 ac 1\nVr r 0 pulse(0 2 0 9.8u .1u .1u 10u)\n"
           "S1 d o {} sw\nR1 o 0 1k\n.model sw sw(ron=.01 roff=1e9 vt=0 vh={})")
    orbit = dict(period=1e-5, steps=500)
    smooth = es.Circuit(net.format("c r", 0)).pac("vin", "lin", 1, 100., 100., 0, orbit=orbit)
    assert smooth["v(o)@0"][0].real == pytest.approx(5*(9.8+.1)/2/10, rel=2e-3, abs=0)
    sudden = es.Circuit(net.format("c r", "1m"))
    with pytest.raises(Exception, match="s1.*vh = 0"):
        sudden.pac("vin", "lin", 1, 100., 100., 0, orbit=orbit)
    # nothing moves the instants that voltage sources set: a clock, also through a controlled source
    clocked = net.format("k r", "1m")+"\nBk k 0 v=2-v(q)\nVq q 0 .9\nVs s 0 0\nR2 s o 1k"
    clean = es.Circuit(clocked).pac("vs", "lin", 1, 100., 100., 0, orbit=orbit)
    # (half of the signal gets through while the switch is open)
    assert abs(clean["v(o)@0"][0]) == pytest.approx(.5*(1-1.1/2*(9.8+.1)/10), rel=2e-3, abs=0)
    # the noise of a resistor in the control moves them
    noisy = es.Circuit(net.format("g r", "1m")+"\nRg c g 1k\nCg g 0 1p")
    with pytest.raises(Exception, match="s1.*vh = 0"):
        noisy.pnoise("o", "vin", "lin", 1, 100., 100., orbit=orbit)
    with pytest.raises(Exception, match="s1.*vh = 0"):
        es.Circuit("V1 a 0 10\nR1 a x 10k\nC1 x 0 10n ic=0\nS1 x 0 x 0 sw\n.model sw sw(ron=50 roff=1e12 vt=5 vh=2)").phase_noise(
            [1e3], orbit=dict(period=8.5e-5, oscillator=True, steps=256, tstab=2e-3))


def test_the_trapezoidal_rule_keeps_the_amplitude_of_a_high_q_oscillator():
    # Lindstedt's series of the van der Pol oscillator at small mu: the
    # frequency is 1 - mu^2/16 and the fundamental 2 (1 + mu^2/128). The
    # tank has a quality factor of 1/mu = 200. The trapezoidal rule adds no
    # loss of its own, and it maps a resonance at w to (2/h) atan(w h/2):
    # with N steps a period the period is (N/pi) tan(pi/N) times the exact
    # one.
    mu, steps = .005, 64
    c = es.Circuit(f"C1 x 0 1\nL1 x 0 1\nB1 x 0 i={mu}*(v(x)**3/3-v(x))\n.ic v(x)=2")
    r = c.pss(2*np.pi, steps=steps, tstab=40*np.pi, oscillator=True, method="trap")
    assert 2*abs(r.harmonics("v(x)")[1]) == pytest.approx(2*(1+mu**2/128), rel=1e-3)
    assert r.period == pytest.approx(2*np.pi/(1-mu**2/16)*steps/np.pi*np.tan(np.pi/steps), rel=2e-5)
    # The backward formula takes (w h)^3 w/4 of the amplitude per unit time,
    # which is a conductance of (w h)^3/2 across the unit capacitor: the
    # oscillator settles at 2 sqrt(1 - (w h)^3/(2 mu)).
    damped = c.pss(2*np.pi, steps=steps, tstab=40*np.pi, oscillator=True)
    assert 2*abs(damped.harmonics("v(x)")[1]) == pytest.approx(2*np.sqrt(1-(2*np.pi/steps)**3/(2*mu)), rel=2e-3)


def test_periodic_conversion_transfer_and_folded_resistor_noise():
    c = es.Circuit("V1 in 0 ac 1\nR1 in x 1k\nC1 x 0 1n\n.pss 1u steps=32\n"
                   ".pac v1 lin 1 100k 100k 3\n.ptf v(x) lin 1 100k 100k 3\n"
                   ".pnoise v(x) v1 lin 1 100k 100k 3")
    _, pac, ptf, noise = c.run()
    gain = c.ac("lin",1,1e5,1e5)["v(x)"][0]
    assert pac["v(x)@0"][0] == pytest.approx(gain,rel=1e-10)
    assert ptf["v1"][0] == pytest.approx(gain,rel=1e-10)
    for k in (-3,-2,-1,1,2,3):
        assert abs(pac[f"v(x)@{k}"][0]) < 1e-12
    exact = c.noise("x","v1","lin",1,1e5,1e5)["onoise"][0]
    assert abs(noise["onoise"][0]/exact-1) < 1e-10


def test_driven_noise_uses_the_step_adjoint_and_preserves_the_fourier_solver():
    c = es.Circuit("Vin in 0 ac 1\nVlo lo 0 sin(0 1 1meg)\n"
                   "R1 in x 100\nB2 y 0 v=v(lo)*v(x)\n"
                   ".pss auto steps=64\n.pnoise v(y) vin lin 1 110k 110k")
    noise = c.run()[-1]
    assert noise.meta["method"] == "time"
    fourier = c.pnoise("y","vin","lin",1,110e3,110e3,3)
    assert noise["onoise(r1:thermal)"][0] > 0
    assert noise["onoise"][0] == pytest.approx(fourier["onoise"][0],rel=1e-10,abs=0)
    for k in (-1,1):
        shifted = c.pnoise("y","vin","lin",1,110e3,110e3,output_band=k)
        assert shifted["gain2"][0] == pytest.approx(.25)


@pytest.mark.parametrize("method",["time","gmres"])
def test_time_domain_noise_reduces_to_stationary_noise_when_the_drive_does_not_reach_the_circuit(method):
    # The decoupled sine keeps the orbit from being constant, so the adjoint
    # sweep runs instead of the stationary shortcut.
    c = es.Circuit("V1 in 0 ac 1\nR1 in x 1k\nR2 x 0 1k\nC1 x 0 1n\n"
                   "Vp p 0 sin(0 1 1meg)\nRp p 0 1k\n.pss 1u steps=256")
    for f,tolerance in ((1e5,1e-8),(3.18e5,1e-6),(4.2e6,1e-4)):
        periodic = c.pnoise("x","v1","lin",1,f,f,method=method)
        stationary = c.noise("x","v1","lin",1,f,f)
        assert periodic.meta["method"] == "time"
        for name in ("onoise","gain2","onoise(r1:thermal)","onoise(r2:thermal)"):
            assert periodic[name][0] == pytest.approx(stationary[name][0],rel=tolerance,abs=0)
        assert periodic["onoise(rp:thermal)"][0] <= 1e-12*stationary["onoise"][0]


def test_sampled_edge_jitter_refers_voltage_noise_to_the_crossing_slope():
    c=es.Circuit("Vclk in 0 sin(0 1 1meg)\nR1 in x 100\nC1 x 0 20p\n.pss auto steps=128")
    edge=c.edge_jitter("x",0,"lin",8,100.,5e5)
    sampled=c.sampled_noise("x",edge.meta["sample_phase"],"lin",8,100.,5e5)
    variance=edge.meta["rms_jitter"]**2
    assert variance>0
    assert sum(edge.meta["jitter_variances"].values()) == pytest.approx(variance,rel=1e-12,abs=0)
    assert sampled.meta["voltage_variance"]/edge.meta["slope"]**2 == pytest.approx(variance,rel=1e-12,abs=0)
    with pytest.raises(Exception,match="threshold crossing"):
        c.edge_jitter("x",3,"lin",8,100.,5e5)


def test_seeded_transient_noise_replays_each_draw_through_the_batch_and_netlist():
    c=es.Circuit(".temp 26.85\nR1 x 0 1k\n.trannoise 1u 4m seed=17")
    net=c.run()[0]["v(x)"]
    direct=c.transient_noise(1e-6,.004,seed=17)["v(x)"]
    batch=c.noise_ensemble(2,1e-6,.004,signals=["v(x)"],seed=17)
    assert not batch.failed
    np.testing.assert_array_equal(net,direct)
    np.testing.assert_array_equal(batch["v(x)"][0],direct)
    assert not np.array_equal(batch["v(x)"][1],direct)
    assert np.var(direct)/(4*1.380649e-23*300*1e3/2e-6) == pytest.approx(1.,rel=.08)
    with pytest.raises(Exception,match="integer number of steps"):
        c.transient_noise(3e-6,10e-6)


def test_phase_noise_of_a_tank_has_the_resistor_level_and_neutral_mode():
    c = es.Circuit("L1 x 0 1n\nC1 x 0 1p\nR1 x 0 3162.27766\n"
                   "B1 x 0 i=(-1.1*v(x)+0.1333333333*v(x)**3)/3162.27766\n.ic v(x)=1\n"
                   ".temp 26.85\n.pss 200p osc steps=512 phase=x\n.phasenoise 1meg")
    r,p = c.run()
    amp = np.ptp(r["v(x)"])/2
    expected = 10*np.log10(1.380649e-23*300/(3162.27766*(1e-12*amp*2*np.pi*1e6)**2))
    assert abs(p["l"][0]-expected) < .1
    assert p.meta["normalization_error"] < 1e-6
    assert len(p.ppv("v(x)")) == 512
    assert min(abs(complex(*z)-1) for z in p.meta["multipliers"]) < 1e-5


def test_shooting_checks_time_formulas_and_supports_a_committed_cold_card():
    with pytest.raises(RuntimeError, match="does not repeat"):
        es.Circuit("B1 x 0 v=time\nR1 x 0 1").pss(1.)
    cards = ROOT / "examples/data/cryo-ekv"
    c = es.Circuit('Vg g 0 sin(.45 .02 1meg)\nVdd s 0 .8\nR1 s d 10k\n'
                   'M1 d g 0 0 nch\n.model nch cryoekv file="bulk-n.json"\n.temp -268.95',base_dir=cards)
    assert abs(c.pss(steps=64).harmonics("v(d)")[1]) > 1e-7


@pytest.mark.skipif(not os.environ.get("IHP_PDK"),reason="set IHP_PDK for SG13G2 periodic oscillator checks")
def test_kit_ring_shoots_with_warm_psp_and_the_cold_card():
    from periodic_oscillators import oscillator
    pdk = Path(os.environ["IHP_PDK"]).resolve()
    for model,temp in (("psp",300),("card",4.2)):
        c,estimate,node = oscillator(pdk,model,temp,"ring")
        r = c.pss(estimate,steps=128,oscillator=True,phase=node,tstab=16*estimate)
        assert r.meta["mismatch"] < 1e-10
        assert np.ptp(r[f"v({node})"]) > 1


def test_level_one_terminal_charges_conserve_current_and_close_a_periodic_orbit():
    deck=("Vg g 0 sin(.8 .03 10meg)\nVd d 0 -.1\nVs s 0 0\nVb b 0 -.12\n"
          "M1 d g s b m w=10u l=1u\n.model m nmos (vto=.4 gamma=.4 tox=10n")
    with pytest.raises(RuntimeError,match="Meyer"):
        es.Circuit(deck+")").pss(steps=128)
    c=es.Circuit(deck+" capmod=1)")
    r=c.hb(1e7,8)
    currents=[r.coefficient(f"i(v{k})",1) for k in "gdsb"]
    assert abs(sum(currents))<1e-10*max(map(abs,currents))
    assert abs(c.pss(steps=2048).harmonics("i(vg)")[1]/currents[0]-1)<1e-5


def test_harmonic_balance_cards_and_api_agree_on_a_charge_mixer():
    c = es.Circuit("V1 a 0 sin(0 .1 2)\nV2 x a sin(0 .2 3.7)\n"
                   "B1 y 0 q=v(x)**3\nR1 y 0 1\n.hb 2 4 3.7 4 guard=2")
    r = c.run()[0]
    assert len(r.frequency)==81 and r.meta["guard"]==2
    via_card = r.coefficient("v(y)",2,-1)
    via_api = c.hb([2,3.7],[4,4],guard=2).coefficient("v(y)",2,-1)
    assert via_api == pytest.approx(via_card)
    assert 2*abs(via_api) == pytest.approx(2*np.pi*.3*3*.1**2*.2/4,rel=1e-9)
    with pytest.raises(RuntimeError,match="not periodic"):
        c.hb(1.7,3)


@pytest.mark.parametrize("spacing", [1e6, 1.])
def test_two_tones_a_hertz_apart_keep_their_own_sources(spacing):
    # i = a1 v + a3 v^3 into R with two tones of amplitude A: the line of
    # each tone is R (a1 A + (9/4) a3 A^3) and the third-order products at
    # 2 f1 - f2 and 2 f2 - f1 are (3/4) R a3 A^3, whatever the spacing.
    f1, a1, a3, amp, load = 2.4e9, 10e-3, -5e-3, .1, 1e3
    c = es.Circuit(f"V1 a 0 sin(0 {amp} {f1})\nV2 x a sin(0 {amp} {f1+spacing})\n"
                   f"B1 0 y i={a1}*v(x)+{a3}*v(x)**3\nR1 y 0 {load}")
    r = c.hb([f1, f1+spacing], [3, 3])
    line = lambda m, n: 2*abs(r.coefficient("v(y)", m, n))
    assert line(1, 0) == pytest.approx(load*abs(a1*amp+9/4*a3*amp**3), rel=1e-9, abs=0.)
    assert line(0, 1) == pytest.approx(load*abs(a1*amp+9/4*a3*amp**3), rel=1e-9, abs=0.)
    assert line(2, -1) == pytest.approx(.75*load*abs(a3)*amp**3, rel=1e-9, abs=0.)
    assert line(-1, 2) == pytest.approx(.75*load*abs(a3)*amp**3, rel=1e-9, abs=0.)


def test_a_source_between_two_close_tones_is_refused():
    c = es.Circuit("V1 a 0 sin(0 .1 2400000001)\nR1 a 0 1k")
    with pytest.raises(Exception, match="both HB tones"):
        c.hb([2.4e9, 2.4e9+2.], [3, 3])


@pytest.mark.parametrize("order", [63, 255])
def test_harmonic_balance_of_a_chopper_into_a_capacitor(order):
    # A source V chopped by a switch into R parallel C. While the switch is
    # closed the output moves towards V R/(R + ron) with the time constant
    # C (R || ron); while it is open it decays with R C. The two exponentials
    # joined over the period give the mean. The balance takes 2 order + 1
    # samples of a conductance that jumps, so it is right to about a sample
    # of the duty cycle.
    period, duty, volts, ron, load, cap = 1e-6, .35, 1., 1., 1e3, 2e-9
    c = es.Circuit(f"""V1 in 0 {volts}
Vg g 0 pulse(0 1 0 1n 1n {duty*period-1e-9} {period})
S1 in out g 0 sw
.model sw sw (ron={ron} roff=1e9 vt=.5 vh=0)
R1 out 0 {load}
C1 out 0 {cap}""")
    top, fast, slow = volts*load/(load+ron), cap*load*ron/(load+ron), load*cap
    a, b = np.exp(-duty*period/fast), np.exp(-(1-duty)*period/slow)
    start = top*(1-a)*b/(1-a*b)
    end = top+(start-top)*a
    mean = (top*duty*period+(start-top)*fast*(1-a)+end*slow*(1-b))/period
    r = c.hb([1/period], [order])
    assert r.coefficient("v(out)", 0).real == pytest.approx(mean, rel=2/(2*order+1))


def test_harmonic_balance_starts_from_a_transient_when_asked():
    # A van der Pol oscillator with a current of 1 mA injected at its own
    # frequency, w = 1 - mu^2/16 + 17 mu^4/3072 (Lindstedt). The circuit has
    # two periodic states: the forced response about the unstable rest
    # point, which a start from the operating point finds, and the locked
    # oscillation, which a start from a transient finds. The fundamental of
    # the free oscillation is 2 (1 + mu^2/128) (same series); the averaged
    # amplitude equation mu a (a^2/4 - 1) = inj adds inj/(2 mu) in lock.
    mu, inj = .2, 1e-3
    w = 1-mu**2/16+17*mu**4/3072
    net = f"C1 x 0 1\nL1 x 0 1\nB1 x 0 i={mu}*(v(x)**3/3-v(x))\nI1 0 x sin(0 {inj} {w/(2*np.pi)!r})"
    rest = es.Circuit(net).hb([w/(2*np.pi)], [9])
    assert 2*abs(rest.coefficient("v(x)", 1)) < 10*inj/mu
    locked = es.Circuit(net).hb([w/(2*np.pi)], [9], tstab=400.)
    assert 2*abs(locked.coefficient("v(x)", 1)) == pytest.approx(2*(1+mu**2/128)+inj/(2*mu), abs=1e-4)
    card = es.Circuit(net+f"\n.hb {w/(2*np.pi)!r} 9 tstab=400").run()[0]
    assert np.array_equal(card.coefficient("v(x)", 1), locked.coefficient("v(x)", 1))
    with pytest.raises(Exception, match="one-tone"):
        es.Circuit(net).hb([w/(2*np.pi), 1.], [3, 3], tstab=400.)


@pytest.mark.skipif(not os.environ.get("IHP_PDK"),reason="set IHP_PDK for the PSP harmonic balance check")
def test_harmonic_balance_linearizes_the_loaded_psp_transistor():
    pdk=Path(os.environ["IHP_PDK"])
    inc=pdk/"libs.tech/ngspice/models/cornerMOSlv.lib"
    binary=pdk/"libs.tech/ngspice/osdi/psp103.osdi"
    if not binary.is_file():
        pytest.skip("PSP OSDI library absent")
    c=es.Circuit(f'.lib "{inc}" mos_tt\nVdd dd 0 1.2\nVg g 0 ac 1 sin(.6 .001 10meg)\n'
                 'Rd dd y 1k\nX1 y g 0 0 sg13_lv_nmos w=2u l=.13u',osdi=[binary])
    v=c.hb(1e7,5).coefficient("v(y)",1)
    assert abs(v/c.pss(steps=2048).harmonics("v(y)")[1]-1)<1e-5


def test_harmonic_balance_keeps_a_line_and_a_measured_network_in_the_frequency_domain(tmp_path):
    path=tmp_path/"through.s2p"
    network=es.Circuit("R1 a b 40\nC1 b 0 20p").sparameters(["a","b"],"lin",9,1e6,1e9)
    multiport=network.block("pad",["a","0","y","0"],path)
    for device in ("T1 a 0 y 0 z0=50 td=.3n",multiport):
        c=es.Circuit("V1 i 0 sin(0 1 500meg) ac 1\nR1 i a 50\nR2 y 0 50\n"+device)
        gain=c.ac("lin",1,5e8,5e8)["v(y)"][0]
        r=c.hb(5e8,3)
        assert r.coefficient("v(y)",1)==pytest.approx(-.5j*gain,rel=1e-10)
        assert r.coefficient("v(y)",-1)==pytest.approx((-.5j*gain).conjugate(),rel=1e-10)


def test_oscillator_folds_each_flicker_sideband_at_its_physical_frequency():
    # af=0 makes the diode's flicker coefficient independent of the orbit.
    # A phase projection with zero mean still has a strong first harmonic.
    c=es.Circuit("L1 x 0 1n\nC1 x 0 1p\nR1 x 0 3162.27766\n"
                 "B1 x 0 i=(-1.1*v(x)+0.1333333333*v(x)**3)/3162.27766\n"
                 "Vbias b 0 -2\nD1 b x md\n.model md d(is=1e-14 kf=1e-16 af=0)\n.ic v(x)=1")
    offsets=np.array([1e5,1e9])
    p=c.phase_noise(offsets,orbit=dict(period=2e-10,oscillator=True,phase="x",steps=512))
    u=p.ppv("v(b)")-p.ppv("v(x)")
    coeff=np.abs(np.fft.rfft(u)/len(u))**2*1e-16
    coeff[1:-1]*=2
    np.testing.assert_allclose(p.meta["flicker_harmonics"],coeff,atol=coeff.max()*1e-20,rtol=1e-10)
    assert coeff[1]>1e3*coeff[0]
    f0=1/p.meta["period"]
    h=np.arange(1,len(coeff))*f0
    w=p.meta["projected_white"]
    for f,level in zip(offsets,p["l"]):
        colored=coeff[0]/f+np.sum(.5*coeff[1:]*(1/(h+f)+1/abs(h-f)))
        assert level==pytest.approx(10*np.log10(.5*(f0/f)**2*(w+colored)),abs=1e-9)
    assert p.meta["white_period_jitter"]**2==pytest.approx(.5/f0*(w+sum(coeff[1:]/h)),rel=1e-10,abs=0)


@pytest.mark.skipif(not os.environ.get("IHP_PDK"),reason="set IHP_PDK for SG13G2 ring")
def test_dense_and_iterated_phase_vectors_give_the_same_folded_ring_spectrum():
    from periodic_oscillators import oscillator
    c,period,node=oscillator(Path(os.environ["IHP_PDK"]),"card",300.,"ring")
    orbit=dict(period=period,oscillator=True,phase=node,tstab=16*period,steps=2048)
    a,b=[c.phase_noise([1e5,1e6,1e7],orbit=orbit,method=m) for m in ("iterative","dense")]
    x,y=(np.asarray(r.meta["ppv"]) for r in (a,b))
    assert np.max(abs(x-y))/np.max(abs(y))<1e-6
    np.testing.assert_allclose(10**((a["l"]-b["l"])/10),1.,rtol=1e-6)
    assert a.meta["white_period_jitter"]==pytest.approx(b.meta["white_period_jitter"],rel=1e-6,abs=0)


def test_one_transient_noise_source_drives_only_its_own_branch():
    c=es.Circuit("R1 x 0 1k\nR2 y 0 1k")
    r=c.transient_noise(1e-6,1e-4,source="r2:thermal")
    assert not np.any(r["v(x)"])
    assert np.std(r["v(y)"])>0
    with pytest.raises(RuntimeError,match="unknown transient noise source"):
        c.transient_noise(1e-6,1e-4,source="r3:thermal")


@pytest.mark.skipif(not os.environ.get("IHP_PDK"),reason="set IHP_PDK for the PSP noise current probe")
def test_a_compiled_noise_current_drives_both_correlated_terminals():
    from transient_noise import psp_probe
    source="x1.nsg13_lv_nmos:igig"
    ratios=psp_probe(4,25e-12,source)
    for node in ["v(out)","v(gateout)"]:
        mean,se=ratios[source,node]
        assert abs(mean-1.)<4*se


@pytest.mark.skipif(not os.environ.get("IHP_PDK"),reason="set IHP_PDK for the clock and mixer boundaries")
@pytest.mark.parametrize("bench",["clock","mixer"])
def test_the_driven_noise_sweep_operator_matches_the_dense_period_matrix(bench):
    from driven_clock_noise import chain
    from periodic_conversion import mixer
    if bench=="clock":
        c=chain(300.,"card",512)
        def run(method):
            return c.edge_jitter("q4",.6,"dec",4,1e5,5e8,method=method)
    else:
        net,models=mixer(300.,"psp",512)
        c=es.Circuit(net,osdi=models)
        def run(method):
            return c.pnoise("y","vrf","lin",1,1.05e9,1.05e9,output_band=-1,reference="z",method=method)
    dense,gmres=run("dense"),run("gmres")
    assert (dense.meta["boundary"],gmres.meta["boundary"])==("dense","gmres")
    relative=[]
    for name in dense.names:
        a,b=dense[name],gmres[name]
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
        np.testing.assert_array_equal(a[~np.isfinite(a)],b[~np.isfinite(b)])
        a,b=a[np.isfinite(a)],b[np.isfinite(b)]
        if np.any(a!=0):
            relative.append(np.max(abs(b-a))/np.max(abs(a)))
        else:
            np.testing.assert_array_equal(a,b)
    print(bench,"maximum relative change",max(relative))
    assert max(relative)<1e-8
    if bench=="clock":
        assert abs(gmres.meta["rms_jitter"]/dense.meta["rms_jitter"]-1.)<1e-8


def test_light_current_has_independent_shot_noise_in_a_transimpedance_amplifier():
    net = """.temp 26.85
Vbias k 0 2
Vl l 0 100u ac 1
D1 inv k pd optical=l
.model pd d (responsivity=.45 is=10u tnom=26.85)
Rf inv out 10k
Ra pos 0 500
Eamp out 0 pos inv 1e5"""
    c = es.Circuit(net)
    spectrum = c.noise("out","vl","lin",1,1e3,1e3)
    z = 1e4*1e5/(1+1e5)
    kt4 = 4*1.380649e-23*300
    sources = {"d1:photocurrent": 2*1.602176634e-19*45e-6*z*z,
               "d1:shot": 2*1.602176634e-19*10e-6*z*z, "rf:thermal": kt4*z*z/1e4,
               "ra:thermal": kt4*500*(z/1e4)**2}
    for source, value in sources.items():
        assert spectrum[f"onoise({source})"][0] == pytest.approx(value, rel=.01, abs=0)
    h = 1e-6
    traces = c.noise_ensemble(32,h,2048*h,signals=["v(out)"],seed=73)
    assert not traces.failed
    powers = np.var(traces["v(out)"][:,1:],axis=1,ddof=1)*2*h
    assert abs(np.mean(powers)-spectrum["onoise"][0]) < np.std(powers,ddof=1)/np.sqrt(len(powers))


def test_sampled_photon_noise_follows_the_optical_waveform():
    net = """Vp l 0 sin(2m 1m 1k) ac 1
Vb k 0 5
D1 x k pd optical=l
.model pd d (is=0 responsivity=.5)
R1 x 0 1k
C1 x 0 10n
.pss 1m steps=1024"""
    c, constant = es.Circuit(net), es.Circuit(net.replace("sin(2m 1m 1k)","2m"))
    src = "onoise(d1:photocurrent)"
    for phase in (.25,.75):
        args = ("x",phase,"lin",1,180.,180.)
        ratio = c.sampled_noise(*args)[src][0]/constant.sampled_noise(*args)[src][0]
        # The squared RC impulse response averages generation with a time constant RC/2.
        expected = 1+.5*np.imag(np.exp(2j*np.pi*phase)/(1+1j*np.pi*.01))
        assert ratio == pytest.approx(expected, rel=.001)
    args = ("x","vp","lin",1,180.,180.)
    assert c.pnoise(*args)[src][0] == pytest.approx(constant.noise(*args)[src][0],rel=.001,abs=0)


def test_a_transistor_sampling_at_zero_drain_bias_has_channel_noise():
    kt = 1.380649e-23*300
    net = """.temp 26.85
Vin in 0 0 ac 1
Vg g 0 1.5
M1 out g in 0 m w=1u l=1u
.model m nmos (vto=.5 kp=1m tnom=26.85)
C1 out 0 1n"""
    c = es.Circuit(net)
    args = ("out","vin","lin",1,1.,1.)
    assert c.noise(*args)["onoise"][0] == pytest.approx(4*kt/.001, rel=1e-4, abs=0)
    legacy = es.Circuit(net.replace("kp=1m","nlev=0 kp=1m"))
    assert legacy.noise(*args)["onoise"][0] < 1e-15*(4*kt/.001)
    sampler = es.Circuit(net.replace("0 1.5","0 pulse(0 1.5 0 100p 100p 4.9n 10n)")+"\n.pss 10n steps=128")
    for r in (sampler.pnoise("out","vin","dec",40,100.,50e6),sampler.sampled_noise("out",.8,"dec",40,100.,50e6)):
        assert np.trapezoid(r["onoise"],r.frequency)/(kt/1e-9) == pytest.approx(1.,rel=.01)


def test_a_switch_remembers_the_last_threshold_crossing():
    c = es.Circuit("Vg g 0 pwl(0 0 1m 1 2m 0)\nVdd s 0 1\nR1 s o 1k\nS1 o 0 g 0 sw\n"
                   ".model sw sw (ron=1 roff=1e9 vt=.5 vh=.1)")
    tr = c.tran(1e-6,.002,tmax=1e-6)
    changes = np.flatnonzero(np.diff(tr["v(o)"]>.5))+1
    np.testing.assert_allclose(tr["v(g)"][changes],[.6,.4],rtol=0,atol=.001)
    assert c.dc("vg",0,1,.01)["v(o)"][50] > .99
    assert c.dc("vg",1,0,-.01)["v(o)"][50] < .01


def test_a_switched_capacitor_integrator_resolves_gain_with_two_reported_images():
    c = es.Circuit("""V1 in 0 ac 1
Vp p 0 pulse(0 1 10n 1n 1n 478n 1u)
Vn n 0 pulse(0 1 510n 1n 1n 478n 1u)
S1 in top p 0 sw
S2 top 0 n 0 sw
S3 bot 0 p 0 sw
S4 bot neg n 0 sw
Cs top bot 1p
Cf neg out 50p
Rf neg out 1g
Eamp out 0 0 neg 1meg
.model sw sw (ron=100 roff=1e14 vt=.5 vh=0)
.pss 1u steps=512""")
    gain = c.pac("v1","lin",1,1e4,1e4,2)
    assert abs(gain["v(out)@0"][0]) == pytest.approx(.3183,rel=.01)
    for band in (-2,0,2):
        adj = c.ptf("out","lin",1,1e4,1e4,2,band)
        assert adj["v1"][0] == pytest.approx(gain[f"v(out)@{band}"][0],rel=1e-9,abs=0)
    assert c.pac("v1","lin",1,1e4,1e4,0)["v(out)@0"][0] == gain["v(out)@0"][0]


def test_track_and_hold_image_phases_follow_a_delayed_clock():
    net = """V1 in 0 ac 1
Vclk p 0 pulse(0 1 510n 1n 1n 478n 1u)
S1 in out p 0 sw
C1 out 0 100p
.model sw sw (ron=100 roff=1e14 vt=.5 vh=0)
.pss 1u steps=1024"""
    gain = es.Circuit(net).pac("v1","lin",1,2e5,2e5,2)
    tr = es.Circuit(net.replace("ac 1","sin(0 1 200k 0 0 90)")).tran(.5e-9,15e-6,tmax=.5e-9)
    t = 1e-5+np.arange(20000)*5e-6/20000
    wave = np.interp(t,tr.time,tr["v(out)"])
    for k in range(-2,3):
        ref = 2*np.mean(wave*np.exp(-2j*np.pi*(2e5+k*1e6)*t))
        assert abs(gain[f"v(out)@{k}"][0]/ref-1) < .01


@pytest.mark.parametrize("rise_ns, high_ns", [(1.,149.), (.73,149.32), (1.25,148.70)])
def test_the_hold_interval_resolves_between_periodic_output_samples(rise_ns, high_ns):
    # Solve the driven RC while tracking, then hold its last value. Integrate
    # each smooth segment analytically for the seven output coefficients.
    period, delay, tau = 500e-9, 130e-9, 10e-9
    on = delay + rise_ns*.5e-9
    off = delay + (rise_ns+high_ns+.5)*1e-9
    track = off-on
    held = period-track
    w = 2*np.pi*317e3
    h = 1/(1+1j*w*tau)
    decay = np.exp(-track/tau)
    start = h*(np.exp(1j*w*off)-decay*np.exp(1j*w*on))/(np.exp(1j*w*period)-decay)
    end = start*np.exp(1j*w*period)
    def integral(rate, duration):
        return np.expm1(rate*duration)/rate if rate else duration
    deck = f"""V1 in 0 ac 1
Vclock clk 0 pulse(0 1 130n {rise_ns}n 1n {high_ns}n 500n)
S1 in out clk 0 sw
.model sw sw (ron=200 roff=1e15 vt=.5)
C1 out 0 50p
.pss 500n steps=2000"""
    result = es.Circuit(deck).pac("v1","lin",1,317e3,317e3,3)
    for k in range(-3,4):
        side = 2*np.pi*k/period
        carrier = -1j*(side+w)
        during = h*np.exp(-1j*side*on)*integral(-1j*side,track)
        during += (start-h*np.exp(1j*w*on))*np.exp(carrier*on)*integral(carrier-1/tau,track)
        after = end*np.exp(carrier*off)*integral(carrier,held)
        assert abs(result[f"v(out)@{k}"][0]*period/(during+after)-1) < 1e-4


def test_conversion_gains_of_a_switching_mixer_do_not_depend_on_the_sidebands_requested():
    # A switch that conducts for a fraction D of the period into a resistor
    # multiplies the input by a rectangular wave: the gain to the sideband
    # k is R/(R + ron) sin(pi k D)/(pi k), and D for k = 0.
    period, edge, high, ron, load = 1e-6, 1e-9, 249e-9, 1., 1e3
    duty = (high+edge)/period
    c = es.Circuit(f"""V1 in 0 ac 1
Vlo lo 0 pulse(0 1 100n {edge} {edge} {high} {period})
S1 in out lo 0 sw
.model sw sw (ron={ron} roff=1e12 vt=.5 vh=.1)
R1 out 0 {load}
.pss {period} steps=400""")
    exact = lambda k: load/(load+ron)*(duty if k == 0 else abs(np.sin(np.pi*k*duty)/(np.pi*k)))
    wide = c.pac("v1", "lin", 1, 130e3, 130e3, 9)
    # (the projection onto a sideband sums over the 400 samples of the period:
    # its error grows as (pi k/400)^2/6, 8e-4 at k = 9)
    for k in range(-9, 10):
        assert abs(wide[f"v(out)@{k}"][0]) == pytest.approx(exact(k), rel=1e-4 if abs(k) <= 3 else 1e-3, abs=1e-5)
    for bands in (0, 1, 3):
        narrow = c.pac("v1", "lin", 1, 130e3, 130e3, bands)
        for k in range(-bands, bands+1):
            assert narrow[f"v(out)@{k}"][0] == pytest.approx(wide[f"v(out)@{k}"][0], rel=1e-12, abs=0.)


@pytest.mark.parametrize("bands", [0, 1, 12])
def test_the_baseband_gain_of_a_track_and_hold_is_exact_for_any_sideband_count(bands):
    # While the switch conducts the capacitor follows the input through
    # ron C; while it is open the capacitor holds. For exp(j w t) at the
    # input the output is exp(j w t) times a periodic envelope whose mean
    # is the gain at the input frequency: the tracking and the holding
    # segment are integrated in closed form.
    period, edge, high, tau, w = 1e-6, 1e-9, 299e-9, 5e-9, 2*np.pi*90e3
    on, off = 100e-9+.6*edge, 100e-9+edge+high+.6*edge
    track = off-on
    h = 1/(1+1j*w*tau)
    decay = np.exp(-track/tau)
    start = h*(np.exp(1j*w*off)-decay*np.exp(1j*w*on))/(np.exp(1j*w*period)-decay)
    following = h*track+(start-h*np.exp(1j*w*on))*np.exp(-1j*w*on)*np.expm1((-1j*w-1/tau)*track)/(-1j*w-1/tau)
    holding = start*np.exp(1j*w*period)*np.exp(-1j*w*off)*np.expm1(-1j*w*(period-track))/(-1j*w)
    c = es.Circuit(f"""V1 in 0 ac 1
Vclock clk 0 pulse(0 1 100n {edge} {edge} {high} {period})
S1 in out clk 0 sw
.model sw sw (ron=100 roff=1e15 vt=.5 vh=.1)
C1 out 0 {tau/100}
.pss {period} steps=1000""")
    gain = c.pac("v1", "lin", 1, w/(2*np.pi), w/(2*np.pi), bands)["v(out)@0"][0]
    assert gain == pytest.approx((following+holding)/period, rel=2e-4)


def test_noise_draws_can_select_several_generators_and_separate_a_white_component():
    c = es.Circuit("R1 a 0 1k\nR2 b 0 1k\nR3 c 0 1k")
    r = c.transient_noise(1e-9, 80e-9, source=["r1:thermal/white", "r3:thermal"])
    assert np.std(r["v(a)"]) > 0 and np.std(r["v(c)"]) > 0
    assert not np.any(r["v(b)"])
    z = c.transient_noise(1e-9, 80e-9, source="r1:thermal/flicker")
    assert not np.any(z["v(a)"])


def test_sampled_flicker_uses_the_same_finite_corners_as_the_transient_generator():
    bench = es.Circuit("Vbias b 0 1.5\nM1 out b 0 0 n w=1u l=1u\n"
                       ".model n nmos(vto=.5 kp=200u nlev=3 kf=1e-21 af=1)\n"
                       "Vdd dd 0 2.5\nR1 dd out 1k\nC1 out 0 1n\n.pss 10u steps=128")
    args = ("out", .5, "lin", 1, .5, .5)
    unbounded = bench.sampled_noise(*args)["onoise(m1:channel)"][0]
    limited = bench.sampled_noise(*args, flicker_band=[1e3, 3e6])["onoise(m1:channel)"][0]
    assert 0 < limited < .01*unbounded
    with pytest.raises(RuntimeError, match="flicker corners"):
        bench.sampled_noise(*args, flicker_band=[2e3, 1e3])


def test_transient_variance_matches_each_resistor_in_a_differential_rc_sample():
    c = es.Circuit("R1 a 0 1k\nC1 a 0 10p\nR2 b 0 2k\nC2 b 0 20p\n.temp 26.85")
    h, stop = 1e-10, 2e-8
    r = c.transient_noise_moment("a", h, stop, fmin=1e4, reference="b")
    for name, resistance, capacitance in [("r1", 1e3, 10e-12), ("r2", 2e3, 20e-12)]:
        tau = resistance * capacitance
        thermal = 1.380649e-23 * 300 / capacitance * (-np.expm1(-2*stop/tau))
        assert r[f"white({name}:thermal)"][0] == pytest.approx(thermal, rel=.01)
        assert r[f"flicker({name}:thermal)"][0] == 0
    assert r.meta["variance"] == pytest.approx(sum(r[s][0] for s in r.names),abs=0)


def test_linear_transient_and_its_adjoint_use_the_same_white_noise_draws():
    c = es.Circuit("R1 a 0 1k\nC1 a 0 4p\nR2 b 0 2k\nC2 b 0 2p")
    h, stop = 2e-10, 5e-9
    group = ["r2:thermal", "r1:thermal"]
    ref = c.transient_noise_moment("a", h, stop, fmin=1e4, reference="b", seeds=[9, 10], source=group)
    actual = c.noise_ensemble(2, h, stop, fmin=1e4, signals=["v(a)", "v(b)"], seed=9, source=group)
    assert np.allclose(ref.meta["samples"], actual["v(a)"][:, -1]-actual["v(b)"][:, -1], rtol=1e-11, atol=1e-18)


def test_common_noise_draws_keep_a_quiet_generator_from_shifting_the_other_sources():
    net = "D1 a 0 junction\n.model junction d(is=1e-14)\nVbias a 0 {}\nRload b 0 2k\nC2 b 0 2p"
    on, off = [es.Circuit(net.format(bias)) for bias in (.4, 0.)]
    args = dict(fmin=1e4, seed=12, source=["d1:shot/white", "rload:thermal/white"])
    a, b = [c.transient_noise(1e-10, 2e-8, common_draws=True, **args) for c in (on, off)]
    assert np.array_equal(a["v(b)"], b["v(b)"])
    assert np.std(a["i(vbias)"]) > np.std(b["i(vbias)"])
    inverse = on.transient_noise(1e-10, 2e-8, common_draws=True, antithetic=True, **args)
    assert np.allclose(inverse["v(b)"], -a["v(b)"], rtol=1e-12, atol=1e-18)
    a, b = [c.transient_noise(1e-10, 2e-8, **args) for c in (on, off)]
    assert not np.array_equal(a["v(b)"], b["v(b)"])


def test_measurements_and_four_of_a_netlist(tmp_path):
    net = """V1 in 0 pulse(0 1 0.1m 1n 1n 1.5m 4m)
R1 in out 1k
C1 out 0 100n
V2 s 0 sin(0 2 1k)
R2 s c 1k
D1 c 0 dclip
D2 0 c dclip
.model dclip d (is=1e-14 n=1)
.measure tran trise TRIG v(out) VAL=0.1 RISE=1 TARG v(out) VAL=0.9 RISE=1
.meas tran vavg AVG v(out) FROM=0.1m TO=1.1m
.MEASURE TRAN vclip MAX v(c) FROM=2m TO=3m
.measure tran late WHEN v(out)=2
.four 1k v(c)
"""
    tau = 1e-4
    # started by a method, and by the netlist's own line
    ckt = es.Circuit(net)
    assert ckt.warnings == []
    res = ckt.tran(1e-6, 3e-3, tmax=1e-6)
    deck = es.Circuit(net + ".tran 1u 3m 0 1u\n").run()[0]
    for r in (res, deck):
        assert list(r.measures) == ["trise", "vavg", "vclip", "late"]
        assert r.measures["trise"] == pytest.approx(tau * np.log(9), rel=2e-4, abs=0.0)
        assert r.measures["vavg"] == pytest.approx(1 - 0.1 * (1 - np.exp(-10)), rel=1e-5, abs=0.0)
        # ngspice 45.2 (`ngspice -b`): vclip = 6.626368e-01, .four of v(c)
        assert r.measures["vclip"] == pytest.approx(0.6626368, rel=1e-5, abs=0.0)
        assert np.isnan(r.measures["late"])
        f = r.four["v(c)"]
        assert np.allclose(f.magnitude[1::2], [0.814295, 0.21499, 0.0909853, 0.0374667, 0.0106146], rtol=0.0, atol=2e-5)
        assert f.thd == pytest.approx(29.0652, abs=2e-3) and np.array_equal(f.frequency, 1e3 * np.arange(10))
    assert len(ckt.warnings) == 1 and "late failed" in ckt.warnings[0] and ckt.warnings[0].startswith("line 12:")
    # an analysis they are not for has none; the S-parameter object has its own
    assert ckt.op().measures == {} and ckt.op().four == {}
    pad = es.Circuit("R1 a m 16.6667\nR2 m 0 66.6667\nR3 m b 16.6667\n.meas sp loss max sdb(2,1)\n")
    assert pad.sparameters(["a", "b"], "lin", 2, 1e6, 2e6).measures["loss"] == pytest.approx(-6.0206, abs=1e-3)


def test_elements_and_sources_given_by_formulas():
    # a capacitance of its own voltage has the charge 1n (v + v^3 / 6): what the source gives over a ramp from 0 to 1 V
    ckt = es.Circuit("""V1 a 0 pulse(0 1 0 1u 1u 1u 10u)
C1 a 0 c='1n*(1 + 0.5*v(a)*v(a))'
V2 b 0 1
L1 b c l='1m*(1 + 1k*i(l1))'
R1 c 0 1k
""")
    t = ckt.tran(1e-8, 1e-6, tmax=1e-8)
    charge = -np.sum(0.5 * (t["i(v1)"][1:] + t["i(v1)"][:-1]) * np.diff(t.time))
    assert charge == pytest.approx(1e-9 * (1 + 1 / 6), rel=1e-3, abs=0.)
    # at the operating point the inductance is 1m (1 + 1k 1m) = 2 mH
    f = np.array([1e4, 1e5])
    ac = es.Circuit("V1 b 0 1 ac 1\nL1 b c l='1m*(1 + 1k*i(l1))'\nR1 c 0 1k\nB1 d 0 V=1u*ddt(v(c))").ac("lin", 2, 1e4, 1e5)
    vc = 1 / (1 + 2j * np.pi * f * 2e-3 / 1e3)
    np.testing.assert_allclose(ac["v(c)"], vc, rtol=1e-9, atol=0.)
    np.testing.assert_allclose(ac["v(d)"], 2j * np.pi * f * 1e-6 * vc, rtol=1e-9, atol=0.)
    # the frequency in a formula: |v| of 1 A in 100 ohm + 1 ohm per hertz (at 1 kHz: 1100 V), 100 V at the operating point
    ckt = es.Circuit("I1 0 b dc 1 ac 1\nR1 b 0 r='100+hertz'")
    ac = ckt.ac("dec", 1, 1e3, 1e5)
    np.testing.assert_allclose(ac["v(b)"], 100 + ac.frequency, rtol=1e-9, atol=0.)
    assert ckt.op()["v(b)"] == pytest.approx(100, rel=1e-9, abs=0.)
    with pytest.raises(Exception, match="idt.. is not supported in a formula"):
        es.Circuit("V1 a 0 1\nB1 b 0 V=idt(v(a))").op()


def test_steps_and_temperature_sweeps(tmp_path):
    net = """.param r=1k
V1 in 0 pulse(0 1 0 1n 1n 1 2)
R1 in out {r}
C1 out 0 100n
I1 0 t 1m
R2 t 0 1k tc1=0.01
.tran 1u 2m 0 2u
.measure tran t50 WHEN v(out)=0.5
.step param r list 1k 2k
.temp 27 127
"""
    ckt = es.Circuit(net)
    all_ = ckt.run()
    assert [r.step for r in all_] == [{"r": 1e3, "temp": 27.0}, {"r": 2e3, "temp": 27.0}, {"r": 1e3, "temp": 127.0}, {"r": 2e3, "temp": 127.0}]
    for r in all_:
        # the time constant times ln 2; 1 V at 27 C and 1 % more per kelvin
        assert r.measures["t50"] == pytest.approx(r.step["r"] * 1e-7 * np.log(2), rel=1e-3, abs=0.0)
        assert r["v(t)"][-1] == pytest.approx(1.0 + 0.01 * (r.step["temp"] - 27.0), rel=1e-9, abs=0.0)
    # one analysis on its own: the values outside the steps
    one = ckt.op()
    assert one.step == {} and one["v(t)"] == pytest.approx(1.0, rel=1e-9, abs=0.0)
    assert ckt.warnings == []
    # a sweep of the temperature in one analysis, and of a resistor
    sw = ckt.dc("temp", -40, 125, 5)
    assert sw.sweep_name == "temp" and np.allclose(sw.sweep, np.arange(-40, 126, 5), rtol=0.0, atol=1e-12)
    assert np.allclose(sw["v(t)"], 1.0 + 0.01 * (sw.sweep - 27.0), rtol=1e-9, atol=0.0)
    sw = ckt.dc("R2", 1e3, 3e3, 1e3, source2=("temp", 27, 127, 100))
    assert np.allclose(sw["v(t)"], [1.0, 2.0, 3.0, 2.0, 4.0, 6.0], rtol=1e-9, atol=0.0) and sw.meta["outer"]["name"] == "temp"
    with pytest.raises(Exception, match="step r = 0"):
        es.Circuit("V1 a 0 1\nR1 a 0 {r}\n.step param r 0 1 1\n.param r=5\n").run()


@pytest.mark.skipif(sys.platform != "linux", reason="Python forks its worker processes on Linux")
def test_a_forked_process_simulates_devices():
    """The band tail, the confinement shifts, the blocks of the iterative
    solver, the adjoints of a noise spectrum and the bias points of a grid
    are divided among threads."""
    section = dict(structure=dict(width=1e-4, growth=1.6, coarsest=.22, junction_spacing=5e-7, surface_spacing=2e-7), physics={})

    def results():
        layers = [dict(material="oxide", thickness=2.5e-7), dict(material="silicon", thickness=1.5e-5, acceptors=5e17)]
        cold = device.stack(77., layers, device.sweep("top", [0., .8]), physics=dict(quantum=True, tail_width=3e-3),
                            controls=dict(capacitance=True))
        wire = device.wire(300., [dict(gate=.4, drain=.01)], spacing=3e-7, controls=dict(device="cpu", linear_solver="gmres"))
        grid = device.grid_spectrum(section, 300., [[0., .1, .6, 0.], [0., .1, .8, 0.]], [1e3], noise={})
        return repr((cold.capacitance("top").tobytes(), wire.current("drain"), grid.admittance().tobytes()))

    assert in_a_fork(results) == results()
