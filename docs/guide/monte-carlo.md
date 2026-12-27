# Monte Carlo

A statistical parameter draws a new value in every sample:

| Function | Value |
|---|---|
| `gauss(nominal, variation, sigma)` | `nominal (1 + variation / sigma * N(0, 1))` |
| `agauss(nominal, variation, sigma)` | `nominal + variation / sigma * N(0, 1)` |
| `unif(nominal, variation)` | `nominal (1 + variation * U(-1, 1))` |
| `aunif(nominal, variation)` | `nominal + variation * U(-1, 1)` |

Outside a batch they return the nominal value, so the same netlist serves the
nominal run.

```python
import electronsim as es

mirror = es.Circuit("""
.model nch nmos (vto=0.7 kp=110u lambda=0.02)
Vdd vdd 0 3.3
Iref vdd g 50u
M1 g g 0 0 nch w=10u l=2u
Vos g g2 {agauss(0, 6m, 1)}
M2 out g2 0 0 nch w=10u l=2u
Vout out 0 1.5
""")
batch = mirror.monte_carlo(2000, "op", signals=["i(vout)"], seed=7)
i = -batch["i(vout)"][:, 0]
print(f"{i.mean() * 1e6:.3f} uA, sigma {i.std() * 1e6:.3f} uA")
```

```text
50.372 uA, sigma 1.417 uA
```

A 6 mV offset between the gates of a mirror at 0.43 V of overdrive gives
`2 sigma_v / v_ov = 2.8 %` of 50 uA: 1.418 uA to first order.

![Output current of the mirror over 4000 samples](../img/mismatch.svg)

`monte_carlo(runs, analysis, signals, seed, **arguments)` runs one analysis
(`"op"`, `"dc"`, `"ac"`, `"tran"`) for every sample, in parallel over the CPU
cores. `batch[name]` has the shape (runs, points); transient signals come on
the uniform grid of `tstep` so that they stack. Sample `k` uses the seed
`seed + k`: a batch is reproducible, and `ckt.op(seed=...)` reruns one
sample. Samples that fail to converge are listed in `batch.failed` and hold
NaN. A netlist may change its structure with a statistical parameter (an
`.if` that takes a branch away with its node), and the signals of a batch are
those of the nominal circuit: a sample that lacks one of them keeps its other
signals, holds NaN for the missing one and is listed in `batch.failed` with
the name of that signal.

Because of that, two batches share samples when their seeds are closer than
their length: `monte_carlo(1000, seed=2)` is `monte_carlo(1000, seed=1)`
moved by one sample, with 999 samples in common. For batches that are to be
independent (a second thousand to tighten an estimate, one batch for each
corner or each circuit of a study), take seeds that differ by at least the
number of runs: 1, 1001, 2001, or `seed=1 + k * runs` for batch `k`.

A parameter inside a subcircuit is drawn once per instance, which is how
device-to-device mismatch is written; a parameter at the top level is shared
by the whole circuit (a process corner).

From the command line: `electronsim mc netlist.cir --runs 10000 --signal
"v(out)"`.
