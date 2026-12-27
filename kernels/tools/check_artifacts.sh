#!/usr/bin/env bash
# Rebuild the GPU kernel modules from kernels/cuda and compare them with the
# committed ones (crates/electronsim-cuda/ptx/*.ptx). Nothing is installed:
# the modules are built into a temporary folder.
#
#   kernels/tools/check_artifacts.sh
#   kernels/tools/check_artifacts.sh --built DIR
#       compare modules already built into DIR (by scripts/build_kernels.sh DIR,
#       here or on another machine)
#
# Every committed module must be byte-identical to the build (cmp): the
# committed PTX is exactly what the kernel sources give. When a module
# differs, ptxcmp.py names what changed: it compares the function bodies up
# to function order, label numbering and the crate hash of shared-memory
# symbols (a pure move of kernel source changes only those: then the module
# only needs regenerating). The build needs the cuda-oxide toolchain (see
# scripts/build_kernels.sh). Exit status 0 when every module is
# byte-identical.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
tools="$root/kernels/tools"
built=""
if [ "${1:-}" = "--built" ]; then built="$2"; shift 2; fi
if [ $# -ne 0 ]; then echo "usage: $0 [--built DIR]" >&2; exit 2; fi
if [ -z "$built" ]; then
    built="$(mktemp -d)"
    trap 'rm -rf "$built"' EXIT
    "$root/scripts/build_kernels.sh" "$built"
fi
bad=0
for ref in "$root"/crates/*/ptx/*.ptx; do
    name="$(basename "$ref")"
    new="$built/$name"
    if [ ! -f "$new" ]; then
        echo "$name: not built"; bad=1
    elif cmp -s "$ref" "$new"; then
        echo "$name: byte-identical"
    else
        bad=1
        if out="$(python3 "$tools/ptxcmp.py" "$ref" "$new")"; then
            echo "$name: DIFFERS in bytes, same function bodies ($out): regenerate the committed module"
        else
            echo "$name: DIFFERS"; echo "$out"
        fi
    fi
done
exit $bad
