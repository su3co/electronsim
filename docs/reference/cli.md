# Command line

```text
electronsim NETLIST.cir [--out DIR] [--json FILE] [--param NAME=VALUE ...] [--seed N]
electronsim mc NETLIST.cir --runs N [--seed N] [--signal NAME ...] [--out DIR]
electronsim info
```

`electronsim NETLIST.cir` runs the analyses written in the netlist (`.op`
when it has none). It prints the operating point with the bias of every
device and, with `--out`, writes one CSV file per analysis (`op.csv`,
`tran.csv`, ...; complex signals as `re(...)` and `im(...)` columns).
`--json` writes one JSON document for programs: every table with its signal
names, sweep, values (`data`, and `imag` for complex signals) and scalars
(`meta`), the warnings, and the signals the netlist asks for with `.print`,
`.plot`, `.save` or `.probe` (`outputs`; the tables hold every signal, these
are the ones to show). `--param` replaces the value of a `.param`;
`--seed` draws one sample of the statistical parameters.

`electronsim mc` runs the first analysis of the netlist for `N` samples and
prints the mean and spread of every signal (of `--signal` when given) at the
last point of the sweep; `--out` writes one CSV per signal with one column
per run.
