# Contributing to electronsim

## Layout

| Path | What |
|---|---|
| `crates/electronsim-core` | parser (`parse`, `expr`), circuit model (`circuit`), device physics (`models`), equations (`engine`), solver (`sparse`), analyses (`analysis`; `frequency` where the equations depend on the frequency), measurements (`measure`), `.step` (`step`), small-signal systems in batches (`batch`), runs and Monte Carlo (`run`), the plan of a volume solve on a GPU (`volume`) |
| `crates/electronsim-cli` | the `electronsim` command; the devices a device string names (`devices`) |
| `crates/electronsim-py` | Python extension module `electronsim._core` |
| `crates/electronsim-wgpu` | GPU device through wgpu (kernels in WGSL): batches of small-signal systems on Vulkan in double precision and on Metal in pairs of single-precision numbers, the device simulator's volume solve on Vulkan |
| `crates/electronsim-cuda` | CUDA device, for the same two: embedded PTX and its host side |
| `kernels/cuda` | the CUDA kernels in Rust (cuda-oxide), a standalone project; `scripts/build_kernels.sh` compiles them to the PTX in `crates/electronsim-cuda/ptx`, `kernels/tools/check_artifacts.sh` compares that PTX with a fresh build |
| `crates/electronsim-device` | device simulation (`electronsim.device`): structures and grids (`device`), silicon and its statistics (`material`, `stats`), the equations and their solution (`solve`, `dual`), the GPU of a volume solve (`gpu`), a run as data (`spec`); heat and current in ohmic films (`thermoelectric`) |
| `python/electronsim` | the Python package |
| `scripts/compare_ngspice.py` | the comparison against ngspice |
| `examples`, `tests`, `docs` | worked circuits, Python tests, documentation |

## Checks before a change is merged

```bash
cargo test -p electronsim-core
cargo test --release -p electronsim-device                # the device simulator against closed forms
maturin develop --release && python -m pytest tests     # includes the ngspice comparison when ngspice is installed
# on a GPU with double precision (the tests of a GPU device are skipped unless one is named):
ELECTRONSIM_WGPU_DEVICE=vulkan:0 cargo test -p electronsim-wgpu          # or metal:0 on an Apple GPU
ELECTRONSIM_CUDA_DEVICE=cuda:0 cargo test -p electronsim-cuda          # an NVIDIA GPU; building needs the CUDA 13 toolkit
ELECTRONSIM_TEST_DEVICE=cuda:0 cargo test --release -p electronsim-device --features cuda,vulkan   # or vulkan:0
maturin develop --release --features cuda,vulkan && ELECTRONSIM_TEST_DEVICE=cuda:0 python -m pytest tests -k "gpu or volume or wire"
maturin develop --release --features metal && ELECTRONSIM_TEST_DEVICE=metal:0 python -m pytest tests/test_python.py -k gpu   # an Apple GPU
```

## Rules

- A device is a set of branches (a current or a charge between two nodes
  with its controlling voltages); it evaluates them, the engine stamps them.
  The physics lives in `models.rs` as plain functions of numbers, with every
  derivative checked against finite differences.
- A change of a model or an analysis keeps `scripts/compare_ngspice.py`
  within its bound, and `docs/ngspice_comparison.json` is regenerated.
- Numbers in the documentation are the output of a script in the repository.
- The two GPU devices run the same kernels, in WGSL
  (`crates/electronsim-wgpu/src/kernels.wgsl`, `src/volume/volume.wgsl`) and
  in Rust (`kernels/cuda/src/main.rs`, `src/bin/electronsim_volume.rs`): a
  change of one is made in the other. A change of `kernels/cuda` is followed
  by `scripts/build_kernels.sh` (the cuda-oxide toolchain: `cargo oxide`,
  Rust 1.99.1 with `rustc-dev`, CUDA 13), and the PTX is committed with it.
  The kernels for GPUs without double precision
  (`crates/electronsim-wgpu/src/double_word.wgsl`) replay the same
  recorded factorisation in pairs of single-precision numbers; the tests of
  `electronsim-wgpu` run them on a Vulkan device too.
- Nothing committed names machines, user names or internal paths.
