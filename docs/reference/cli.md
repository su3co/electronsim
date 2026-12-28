# Command line

The `electronsim` command comes with the Python package (`pip install
electronsim` puts it beside the interpreter; `python -m electronsim` is the
same), and builds by itself from the source (`cargo build --release -p
electronsim-cli`).

```text
electronsim NETLIST.cir [--out DIR] [--json FILE] [--param NAME=VALUE ...] [--seed N] [--osdi LIBRARY.osdi ...] [--device DEVICE]
electronsim mc NETLIST.cir --runs N [--seed N] [--param NAME=VALUE ...] [--signal NAME ...] [--osdi LIBRARY.osdi ...] [--out DIR] [--device DEVICE]
electronsim models LIBRARY.osdi [--json]
electronsim info
electronsim --help | --version
```

The exit status is 0, 1 when a command fails (the error is on standard
error) and 2 for a wrong use: an option the command does not have, an
option without its value, a second netlist. Nothing is read or run then.

`electronsim NETLIST.cir` runs the analyses written in the netlist (`.op`
when it has none). It prints the operating point with the bias of every
device and, with `--out`, writes one CSV file per analysis (`op.csv`,
`tran.csv`, ...; complex signals as `re(...)` and `im(...)` columns).
What the `.measure` and `.four` lines of the netlist give is printed after
their analysis and written to `tran.measure.csv` (`name,value`, `nan` for a
measurement that failed) and `tran.four.csv`
([measurements](../guide/netlists.md#measurements)).
With `.step` lines, or several temperatures on a `.temp` line, the analyses
run for every combination of the values ([steps](../guide/netlists.md#steps)):
the values are printed before their analyses, the files of the analyses are
numbered (`tran0.csv`, `tran1.csv`, ...), and `steps.csv` has one line per
file with its values and its measurements. An analysis in the JSON document
has its values in the list `step` of its `meta`. `mc` does not run the steps.
`--json` writes one JSON document for programs: every table with its signal
names, sweep, values (`data`, and `imag` for complex signals) and scalars
(`meta`, with the lists `measures` and `four`), the warnings, and the signals the netlist asks for with `.print`,
`.plot`, `.save` or `.probe` (`outputs`, the ones to show: the tables hold
every signal, except that of a transient after `.save`). `--param` replaces the value of a `.param`;
`--seed` draws one sample of the statistical parameters. `--osdi` loads a
library of compact models besides those the netlist names
([compact models](../guide/compact-models.md)).

`electronsim models LIBRARY.osdi` lists the modules of an OSDI library with
their terminals, parameters and operating-point variables (`--json` for
programs).

`electronsim mc` runs the first analysis of the netlist for `N` samples and
prints the mean and spread of every signal (of `--signal` when given) at the
last point of the sweep; `--out` writes one CSV per signal with one column
per run.

`--device` gives the frequency sweeps of the netlist, and of the samples of
`mc`, to a GPU as one batch: `cuda:N` is an NVIDIA GPU through CUDA,
`vulkan:N` a GPU with double precision through Vulkan, `metal:N` an Apple
GPU; `cpu`, the default, is the CPU. `electronsim info` lists the devices of
the machine. A device that this build or this machine cannot serve ends the
command with one line that names the string and the reason (no such device,
no driver, a driver that is too old, an interface this build has not). What
the device leaves to the CPU is said in a warning.
