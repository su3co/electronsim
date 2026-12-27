"""Smoke test of an installed electronsim wheel: import and a small circuit
through every kind of analysis.

    python smoke_test.py
"""

import numpy as np

import electronsim as es

print(f"electronsim {es.__version__}")
ckt = es.Circuit("V1 in 0 dc 1 ac 1 pulse(0 1 0 1n 1n 1m 2m)\nR1 in out 1k\nC1 out 0 159.154943n\n")
assert abs(ckt.op()["v(out)"] - 1.0) < 1e-9
ac = ckt.ac("lin", 1, 1e3, 1e3)
assert abs(ac["v(out)"][0] - (0.5 - 0.5j)) < 1e-6, ac["v(out)"]
tran = ckt.tran(1e-6, 1e-3)
k = np.argmin(abs(tran.time - 159.154943e-6))
assert abs(tran["v(out)"][k] - (1 - np.exp(-1))) < 2e-3, tran["v(out)"][k]
noise = ckt.noise("v(out)", "v1", "dec", 2, 10, 1e5)
assert noise["onoise"][0] > 0
# a nonlinear circuit: an inverter of two transistors
inv = es.Circuit("Vdd vdd 0 3.3\nVin in 0 0\nM1 out in 0 0 nch w=2u l=0.5u\nM2 out in vdd vdd pch w=5u l=0.5u\n.model nch nmos (vto=0.7 kp=110u)\n.model pch pmos (vto=-0.9 kp=45u)\n")
dc = inv.dc("vin", 0, 3.3, 0.1)
assert dc["v(out)"][0] > 3.2 and dc["v(out)"][-1] < 0.1
sp = es.Circuit("V1 a 0 dc 0 portnum 1\nR1 a b 50\nV2 b 0 dc 0 portnum 2\n").sparameters(None, "lin", 1, 1e6, 1e6)
assert abs(sp["s21"][0] - 2 / 3) < 1e-9
# the devices: the CPU, and on every GPU listed as usable the frequency sweep as a batch agrees with it
listed = es.devices()
print("devices:", listed)
assert listed[0] == "cpu"
amp = es.Circuit("Vcc vcc 0 12\nVin in 0 dc 0 ac 1\nCin in b 10u\nR1 vcc b 100k\nR2 b 0 22k\nRc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\nCl c 0 20p\n.model qn npn (is=2e-15 bf=150 vaf=80 rb=120 cje=2p cjc=1p tf=0.4n)\n")
sweep = amp.ac("dec", 10, 10, 1e9)
# (a software Vulkan device, Mesa's llvmpipe, is slow and left out, unless SMOKE_SOFTWARE_GPU=1 asks for it:
# CI runners have no GPU, and there it is what runs the GPU kernels)
software = __import__("os").environ.get("SMOKE_SOFTWARE_GPU") == "1"
for name in listed[1:]:
    if "not used" in name or ("llvmpipe" in name and not software):
        continue
    try:
        on = amp.ac("dec", 10, 10, 1e9, device=name.split()[0])
    except RuntimeError as e:
        # a GPU that fails the self-test of the arithmetic, or lacks what the kernels use, is refused
        # with a message, which is right: the virtual Apple GPU of a CI runner may be such a one
        assert name.startswith("metal:") and ("does not keep the double-word arithmetic" in str(e) or "lacks what the kernel" in str(e)), e
        print(f"  {name}: refused, {e}")
        continue
    err = abs(on["v(c)"] - sweep["v(c)"]).max() / abs(sweep["v(c)"]).max()
    print(f"  {name}: the sweep differs from the CPU by {err:.1e}")
    assert err < 1e-9, (name, err)
# the command the package installs: as `python -m electronsim` and as the console script beside the interpreter
import subprocess  # noqa: E402
import sys  # noqa: E402
import sysconfig  # noqa: E402
from pathlib import Path  # noqa: E402

want = f"electronsim {es.__version__}"
out = subprocess.run([sys.executable, "-m", "electronsim", "--version"], capture_output=True, text=True, check=True).stdout.strip()
assert out == want, out
script = Path(sysconfig.get_path("scripts")) / ("electronsim" + (".exe" if sys.platform == "win32" else ""))
assert script.is_file(), f"no console script {script}"
out = subprocess.run([str(script), "--version"], capture_output=True, text=True, check=True).stdout.strip()
assert out == want, out
print(f"command: {script} says {out!r}")
print("smoke test passed")
