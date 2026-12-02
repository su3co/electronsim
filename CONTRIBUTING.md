# Contributing to electronsim

## Layout

| Path | What |
|---|---|
| `crates/electronsim-core` | parser (`parse`, `expr`), circuit model (`circuit`), device physics (`models`), equations (`engine`), solver (`sparse`), analyses (`analysis`), batches (`run`) |
| `crates/electronsim-cli` | the `electronsim` command |
| `crates/electronsim-py` | Python extension module `electronsim._core` |
| `python/electronsim` | the Python package |
| `scripts/compare_ngspice.py` | the comparison against ngspice |
| `examples`, `tests`, `docs` | worked circuits, Python tests, documentation |

## Checks before a change is merged

```bash
cargo test -p electronsim-core
maturin develop --release && python -m pytest tests     # includes the ngspice comparison when ngspice is installed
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
