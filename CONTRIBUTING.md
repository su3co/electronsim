# Contributing to electronsim

## Layout

| Path | What |
|---|---|
| `crates/electronsim-core` | parser (`parse`, `expr`), circuit model (`circuit`), device physics (`models`), equations (`engine`), solver (`sparse`), analyses (`analysis`), small-signal systems in batches (`batch`), runs and Monte Carlo (`run`) |
| `crates/electronsim-cli` | the `electronsim` command |
| `crates/electronsim-py` | Python extension module `electronsim._core` |
| `crates/electronsim-wgpu` | GPU device for batches of small-signal systems (WGSL through wgpu, Vulkan) |
| `crates/electronsim-device` | device simulation (`electronsim.device`): structures and grids (`device`), silicon and its statistics (`material`, `stats`), the equations and their solution (`solve`, `dual`), a run as data (`spec`); heat and current in ohmic films (`thermoelectric`) |
| `python/electronsim` | the Python package |
| `scripts/compare_ngspice.py` | the comparison against ngspice |
| `examples`, `tests`, `docs` | worked circuits, Python tests, documentation |

## Checks before a change is merged

```bash
cargo test -p electronsim-core
cargo test --release -p electronsim-device                # the device simulator against closed forms
maturin develop --release && python -m pytest tests     # includes the ngspice comparison when ngspice is installed
# on a GPU with double precision (the tests of the GPU device are skipped unless one is named):
ELECTRONSIM_WGPU_DEVICE=vulkan:0 cargo test -p electronsim-wgpu
maturin develop --release --features vulkan && ELECTRONSIM_TEST_DEVICE=vulkan:0 python -m pytest tests -k gpu
```

## Rules

- A device is a set of branches (a current or a charge between two nodes
  with its controlling voltages); it evaluates them, the engine stamps them.
  The physics lives in `models.rs` as plain functions of numbers, with every
  derivative checked against finite differences.
- A change of a model or an analysis keeps `scripts/compare_ngspice.py`
  within its bound, and `docs/ngspice_comparison.json` is regenerated.
- Numbers in the documentation are the output of a script in the repository.
- Nothing committed names machines, user names or internal paths.
