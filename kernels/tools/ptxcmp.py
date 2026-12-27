#!/usr/bin/env python3
"""Compare two PTX modules function by function, independent of function order.

Usage: ptxcmp.py A.ptx B.ptx [--diff]

Equal means: the same module-level declarations and, for every entry point and
device function, the same body after normalising what a pure move or refactor
of the kernel source changes without changing code:
  - comments and whitespace (LLVM writes IR block names into `// %bbN` comments);
  - the function index in `$L__BB<f>_<n>` block labels (functions in another order);
  - `$L_brx_<n>` jump-table labels, numbered across the whole module in emission
    order: renumbered per function, in order of appearance;
  - `__local_depot<n>` local-memory frames, numbered in emission order;
  - the crate hash in `__dynamic_smem_<16 hex>_<kernel>` shared-memory symbols.
Register numbering, instructions and their order are compared as they are.
Exit status 0 when equal, 1 otherwise. `--diff` prints a unified diff of each
differing function.
"""
import difflib
import re
import sys

FUNC = re.compile(r'\.(?:visible \.)?entry\s+(\w+)|\.func\s+(?:\([^)]*\)\s*)?(\w+)')


def parse(path):
    s = open(path).read()
    s = re.sub(r'\$L__BB\d+_', '$L__BB_', s)
    s = re.sub(r'__local_depot\d+', '__local_depot', s)
    s = re.sub(r'__dynamic_smem_[0-9a-f]{16}_', '__dynamic_smem_H_', s)
    lines = []
    for line in s.splitlines():
        code = line.split('//')[0]
        if code.strip():
            lines.append(re.sub(r'\s+', ' ', code).strip())
        elif line.strip().startswith('// .globl'):
            lines.append(line.strip())
    s = '\n'.join(lines)
    parts = re.split(r'(?=^(?:// \.globl\s+\S+|\.visible \.entry |\.entry |\.func |\.visible \.func ))', s, flags=re.M)
    funcs, decls = {}, []
    for p in parts:
        m = FUNC.search(p)
        if m and '{' in p:
            ids = {}
            p = re.sub(r'\$L_brx_\d+', lambda mm: ids.setdefault(mm.group(0), f'$L_brx_{len(ids)}'), p)
            name = m.group(1) or m.group(2)
            funcs[name] = funcs.get(name, '') + p.strip() + '\n'
        else:
            decls += [l for l in p.splitlines() if l and not l.startswith('// .globl')]
    return funcs, sorted(decls)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    show = '--diff' in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    (fa, da), (fb, db) = parse(args[0]), parse(args[1])
    names = sorted(set(fa) | set(fb))
    diff = [n for n in names if fa.get(n) != fb.get(n)]
    print(f"functions: {len(fa)} vs {len(fb)}; differing: {len(diff)}"
          + ("" if da == db else "; module declarations differ"))
    for n in diff:
        a, b = fa.get(n, ''), fb.get(n, '')
        print(f"  {n}: {a.count(chr(10))} vs {b.count(chr(10))} lines")
        if show:
            sys.stdout.writelines(l + '\n' for l in difflib.unified_diff(
                a.splitlines(), b.splitlines(), args[0], args[1], lineterm='', n=2))
    if da != db and show:
        sys.stdout.writelines(l + '\n' for l in difflib.unified_diff(da, db, args[0], args[1], lineterm=''))
    sys.exit(1 if diff or da != db else 0)


if __name__ == '__main__':
    main()
