# Netlists

electronsim reads the SPICE netlist format. Names are case-insensitive, a
line that starts with `+` continues the previous one, `*` starts a comment
line and `;` a trailing comment. Node `0` (or `gnd`) is ground.

## Numbers and expressions

Numbers take the SPICE suffixes `t g meg k m u n p f a` and `mil`; letters
after the suffix are ignored (`10pF`, `5V`). An expression goes in braces or
quotes and may use parameters, `+ - * / ** ^`, comparisons, `? :`, and the
functions `abs sqrt exp ln log log10 sin cos tan asin acos atan atan2 sinh
cosh tanh pow min max floor ceil int sgn limit if`, with the constants `pi`
and `e`.

```text
.param w=2u ratio=2.5
M2 out in vdd vdd pch w={w*ratio} l=0.5u
```

## Elements

| Element | Form |
|---|---|
| Resistor | `Rname n1 n2 value [tc1=..] [tc2=..]` |
| Capacitor | `Cname n1 n2 value [ic=..]` |
| Inductor | `Lname n1 n2 value [ic=..]` |
| Coupling | `Kname L1 L2 k` |
| Voltage source | `Vname n+ n- [dc] value [ac mag [phase]] [waveform]` |
| Current source | `Iname n+ n- ...` (current flows from n+ through the source to n-) |
| Voltage-controlled voltage source | `Ename n+ n- nc+ nc- gain` |
| Voltage-controlled current source | `Gname n+ n- nc+ nc- gm` |
| Current-controlled current source | `Fname n+ n- Vname gain` |
| Current-controlled voltage source | `Hname n+ n- Vname r` |
| Diode | `Dname anode cathode model [area]` |
| Bipolar transistor | `Qname c b e [s] model [area]` |
| MOSFET | `Mname d g s b model [w=..] [l=..] [ad= as= pd= ps=] [m=..]` |
| Switch | `Sname n+ n- nc+ nc- model` |
| Subcircuit instance | `Xname n1 n2 ... subckt [param=value ...]` |

Waveforms: `pulse(v1 v2 td tr tf pw per)`, `sin(vo va freq td theta phase)`,
`pwl(t1 v1 t2 v2 ...)`, `exp(v1 v2 td1 tau1 td2 tau2)`.

## Models and subcircuits

```text
.model nch nmos (vto=0.7 kp=110u lambda=0.04 tox=14n)
.subckt inverter in out vdd params: wn=2u wp=5u
M1 out in 0 0 nch w={wn} l=0.5u
M2 out in vdd vdd pch w={wp} l=0.5u
.ends
X1 a b vdd inverter wp=8u
```

Model types: `d`, `npn`, `pnp`, `nmos`, `pmos`, `sw`
([parameters](../reference/models.md)). Subcircuits nest, take parameters
with defaults, and may hold their own `.param` lines. The devices of an
instance are named `x1.m1`, its internal nodes `x1.node`.

## Directives

| Directive | Meaning |
|---|---|
| `.param name=value ...` | parameters, in any order |
| `.include file`, `.lib file section` | another file, or one section of a library |
| `.global node ...` | nodes shared by all subcircuits |
| `.temp celsius`, `.options key=value ...` | temperature; `gmin reltol abstol vntol trtol itl1 itl4 tnom` |
| `.ic v(node)=value ...`, `.nodeset v(node)=value ...` | initial conditions of a transient; first guess of the operating point |
| `.op`, `.dc`, `.ac`, `.tran`, `.noise`, `.tf` | [analyses](analyses.md) |
| `.print`, `.plot`, `.save`, `.probe` | accepted; every signal is kept |
| `.end` | end of the netlist |

Lines that electronsim does not act on (`.measure`, `.four`, `.func`,
`.control` blocks) are skipped with a warning: `ckt.warnings` lists them.

## Errors

A netlist that cannot be solved says why. A node with no DC path to ground
gives

```text
singular matrix at elimination step 3: v(x1.x2) cannot be determined (a node
without a DC path to ground, a loop of voltage sources or inductors, or a
cut-set of current sources)
```

and the usual remedy applies: a large resistor to ground.
