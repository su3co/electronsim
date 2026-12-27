#!/usr/bin/env bash
# Compile the cuda-oxide kernels (kernels/cuda) to PTX and install them into
# electronsim-cuda: one crate, two modules (the batch of small-signal
# systems, the device simulator's volume solve), one per binary target.
# Requires the cuda-oxide toolchain (cargo-oxide, Rust 1.99.1 with rustc-dev,
# CUDA 13). The PTX targets sm_80, so one artifact serves Ampere through
# Blackwell; the driver compiles it for the GPU at load time.
#   scripts/build_kernels.sh [OUT_DIR]   (default crates/electronsim-cuda/ptx;
#   kernels/tools/check_artifacts.sh builds into a temporary folder)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/crates/electronsim-cuda/ptx}" && cd "${1:-$ROOT/crates/electronsim-cuda/ptx}" && pwd)"
[ -f "$HOME/.config/electronsim/env.sh" ] && source "$HOME/.config/electronsim/env.sh"
cd "$ROOT/kernels/cuda"
# each binary target writes the module named after it (crate name: hyphens
# become underscores), the name it has in crates/electronsim-cuda/ptx/
MODULES="electronsim_kernels electronsim_volume"
# every target is recompiled, so every module is written fresh
for m in $MODULES; do rm -f "$m.ptx"; done
touch src/main.rs src/bin/*.rs
cargo oxide build --arch "${ELECTRONSIM_PTX_ARCH:-sm_80}"
for m in $MODULES; do
    cp "$m.ptx" "$OUT/$m.ptx"
    echo "installed $(wc -c < "$m.ptx") bytes of PTX: $OUT/$m.ptx"
done
