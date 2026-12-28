# Changelog

## 0.1.3

This release has two parts: the device simulator with what builds on it
(transistors down to millikelvin, photodiodes and pixels, thermal sensors,
quantum dots, cell libraries for the cold), and the repairs that came out of
a suite of 224 cases, which compares electronsim with ngspice, published
measurements, foundry data and closed forms on NVIDIA, AMD and Apple GPUs and
on x86 and ARM processors. The suite had found about 140 faults and gaps in
0.1.2; most are closed here. Many results change, most of them by little. The
list below says which, and the sections after it say why and by how much.

New:

- `electronsim.device`: MOSFETs, layer stacks, photodiodes and volumes from
  300 K down to 0.1 K, with noise, traps, heat, light and confinement; and
  `electronsim.thermoelectric` for heat and current in thin films.
- Periodic steady states (`.pss`, `.hb`) with their transfer functions,
  noise, phase noise and jitter; noise in the time domain.
- Sensitivities (`.sens`), noise parameters of two-ports, `.step`,
  `.measure`, `.four`, sweeps of the temperature and of element values.
- Lossy and coupled transmission lines (`O`, `Y`, `P`), MOSFET levels 2 and
  3, JFETs, MESFETs, the current-controlled switch, model cards for compiled
  models, `ddt()` and capacitances as formulas.
- NVIDIA GPUs through CUDA and Apple GPUs through Metal, beside Vulkan.
- Reading of what HSPICE, PSpice, LTspice, Xyce and ngspice decks contain,
  with a message that names the line for what is not supported.

Repaired, where a result of 0.1.2 was wrong or a run failed:

- transients that stopped with "v(b) cannot be determined" or "the time step
  fell below"; a first step that lost energy; small signals beside large ones;
  floating gates whose charge drifted;
- operating points that were no solution, or not found, with switches that
  sense their own node, feedback of high gain, or conductances far apart;
- the poles and zeros of filters with roots at zero or of very different
  size, and repeated ones;
- networks from Touchstone files with delays, and lines, in time;
- parameters of a subcircuit that leaked out of it, a chain of powers taken
  from the right, pulse defaults, and values such as `1.5x`;
- compiled models with a parameter `M`, with negative noise densities, or
  with instance parameters on the model card.

Results that change, and what to expect:

- every transient: the steps follow the error of the stored charges and
  fluxes, as in SPICE. A run has other time points, often fewer, and a
  waveform moves within its tolerance. `.options reltol=` sets that tolerance;
- circuits with `uic`: the first time point is a solution, and `ic=` charges
  its own capacitor only;
- diodes, bipolar transistors and level-1 MOSFETs away from 27 °C, whose
  junctions now follow the temperature as in SPICE; bipolar transistors whose
  card sets `rbm`, `irb`, `nk`, `iss`, `xcjc`, `xtf`, `vtf` or `itf`; `pnp`
  cards with `cjs`; the noise of MOSFETs without `nlev`;
- operating points of circuits with several stable states;
- the frequencies of logarithmic sweeps, which are now those of ngspice;
- decks that ran in silence may now warn, and unknown models, two elements
  of one name and values that are not numbers are refused.

The entries below that change periodic analyses, cell libraries or the device
simulator speak to those who used them from the repository; none of these was
in 0.1.2.

### Netlists, parameters and formulas

- `noprint` on the card of a lossy line (`ltra`) is read, as in ngspice. A card of a type or level that is not built in may hold words without a value (`vdmos nchan`, `numos ... output stat`): the refusal names the missing model. Before, it said "an '=' without a parameter name before it", also for a card that no element uses.

- `.step` lines are executed, in the forms of LTspice, PSpice and Xyce: over a parameter, the temperature, the value of an element, a parameter of an element or of a model, linear, per decade or octave, or a list. `Circuit.run()` and the command line run the analyses for every combination of the values, and `Result.step` says which values a result belongs to. The line was skipped with a warning before. A `.temp` line with several temperatures does the same (HSPICE); only the first was used before, without a word. A method that asks for one analysis (`op()`, `tran(...)`) uses the values outside the steps, as it did.

- `.measure` (`.meas`) and `.four` lines are executed. Before, they were skipped with a warning. The measurements are those of the ngspice manual (`TRIG`/`TARG`, `WHEN`, `FIND`, `DERIV`, `AVG`, `RMS`, `INTEG`, `MIN`, `MAX`, `PP`, `MIN_AT`, `MAX_AT`, `param=`) for transient, AC, DC, noise and S-parameter analyses. They are in `Result.measures` and `Result.four`, also after an analysis that a method of `Circuit` ran, and on the command line, which writes them to `tran.measure.csv` and `tran.four.csv`. A measurement that finds nothing is NaN and named in a warning. Averages and extremes are taken over the window as it is written; those of ngspice 45.2 end at a point of the analysis, which moves an average by up to one time step. [Measurements](docs/guide/netlists.md#measurements)

- `hertz` in a formula is the frequency of the point in the small-signal analyses `.ac`, `.noise`, `.sp` and `.sens ... ac` (a resistor `r = '100 + hertz'`), and zero elsewhere, as in ngspice. It was read as 0 at every frequency. Each frequency has its own operating point then, and the CPU solves such a circuit also where a GPU is asked for, with a warning. The pole-zero analysis, PAC, PTF, periodic noise and phase noise refuse a formula with `hertz`.

- `temp` in an expression is the circuit temperature, as `temper` is: Xyce, HSPICE and LTspice call it so. It was an unknown parameter, except in the formula of a behavioural source. A parameter `temp` that the netlist defines stands before it. `.global_param`, the parameters of Xyce that may depend on the temperature, is read as `.param`; the line was skipped with a warning.

- Formulas of B, E and G sources follow ngspice 45.2 and its manual (5.1) in three places where they did not. `pwr(x, y)` is `|x| ** y` with the sign of `x` (it was `|x| ** y`: for a negative `x` the sign changes). `pwl(x, ...)` continues its first and its last segment outside its points (it kept the end values, which `table` still does). `u(0)` is 0.5 (it was 0).

- New in formulas: `u2`, `asinh`, `acosh`, `atanh`, and `tc1 = ` and `tc2 = ` after the formula of a B source. A capacitor may be given by its charge, `C1 a b q = '...'`.

- The message for parameters that are defined by each other calls it a circular definition.

- A line of the Spectre netlist language (`simulator lang=spectre`, `parameters ...`, `R1 (in out) resistor r=1k`, `tran1 tran stop=10n`) is refused with a message that names the language and what shows it; before, the message was that of a SPICE element with something missing ("too few fields", "element type 'p' is not supported"). `simulator lang=spice` is passed over, so that the SPICE part of a file written for Spectre is read.

- `.temp`, `.options temp=` and `.options tnom=` at or below absolute zero (-273.15 C) are refused. Before, `.temp -300` was taken and a resistor with a temperature coefficient was computed at -26.85 K.

- A number followed by the letter `a` alone (`5A`, `1a`) gives a warning that names the line: it is read as atto (5e-18), as ngspice and HSPICE read it, and Xyce reads 5 amperes. The guide lists the lines of a Xyce netlist that have another meaning here.

- The lines of a netlist stand in any order: `.ic`, `.nodeset`, `.noise`, `.tf` and `.pz` may be written before the elements whose nodes they name. Before, such a line was refused with "node does not exist".

- `.options scale=` is applied: it is the unit of `w`, `l`, `pd`, `ps` (and, squared, of `ad`, `as`) of a MOSFET and of `w`, `l` of a capacitor given by its geometry, as in HSPICE and ngspice. Before, the option gave a warning and the dimensions were read in metres. A warning about an option that is not used names its line.

- A MOSFET model given in bins (`name.1`, `name.2`, ... with `lmin lmax wmin wmax`) is found: the instance takes the card for its length and width. Before, the model was "not defined". A model card of a level that is not built in is refused with a message that names the level and its family (`MOSFET level 54 (BSIM4) is not implemented`), also when the card has a `version` or a `capmod` of that level; a VDMOS model is named as such. `value {expression}` without `=` is read on `E` and `G` sources.

- A parameter or a word on an element line that the element does not take (`T1 ... r=5` on the ideal line, `ix=` for `ic=`, a parameter of another simulator) gives a warning that names the element, the word and the line. Before, it was dropped without a message.

- A `K` line that names a core model after its coefficient, or more than two inductors, is refused with a message that says so. Before, the core model was dropped without a message and the coupling was linear.

- `E` and `G` sources take `min=` and `max=` (the output kept between two values) and the words `vcvs` and `vccs` before the controlling nodes, as HSPICE writes them. Before, `max=` was dropped without a message and `vcvs` was taken for a node.

- Source waveforms take the defaults of SPICE from the transient analysis that runs: a pulse edge that is left out or zero is one print step (it was 1 fs), a pulse width or period that is left out is the end of the analysis (it was without end and without repetition), the frequency of `sin` is 1/TSTOP (it was zero), the time constants of `exp` are the print step (they were 1 ns) and its second delay is the first plus one print step (it was never). These are the defaults of the ngspice manual, section 4.1, and what ngspice 45.2 computes; a netlist that writes all its parameters is not affected. An edge shorter than 1 fs is no longer lengthened to 1 fs.

- `pulse` takes its eighth number, the number of pulses; before, it was ignored without a message. More numbers than a waveform has are an error.

- New waveforms: `sffm`, `am`, and `pwl` with `r=` (repetition) and `td=` (delay); of HSPICE, `pu` and `pl`. The two frequencies of `sffm` are in the order of ngspice (modulation, then carrier), and a warning says so where they look like those of SPICE3, HSPICE or Xyce (carrier first). `trnoise`, `trrandom` and `external` are refused by name, as is a word that is not a value, a parameter or a waveform.

- Two elements of one name are an error that names both lines; before, both were put in the circuit without a message. Of two `.model` cards or two `.subckt` definitions of one name, the first is now used, as in ngspice, with a warning that names both lines; before, the last one was used without a message.

- Expressions are evaluated as ngspice evaluates them in three places where they were not. A chain of powers goes from the left: `2**3**2` is 64 in values, parameters and formulas (it was 512). `pwr(x, y)` is `|x| ** y` in a value or a parameter (it was `x ** y`). `x ** y` with a negative `x` and a `y` that is not a whole number is `|x| ** y` in a value (it had no value). `db(x)` now carries the sign of `x`, as HSPICE defines it; for a positive `x` nothing changes.

- Read as in ngspice: a single `=` in the condition of an `.if` compares, `a!=b` without spaces compares too (the `!` was taken as part of the name), a resistor model may give its value as `resistance=`, and `res` and `cap` are model types (as PSpice writes `r` and `c`).

- A Ctrl-Z at the end of a netlist file, as DOS editors wrote it, is skipped. It was refused as an element.

- `l` and `w` on a MOSFET card (levels 1 to 3) are the size of a transistor whose line does not give them, as in ngspice. They were ignored with a warning, and the transistor was 100 µm by 100 µm.

- Braces and quotes inside a formula were an error (`v = v(1)*{gain}`, a common way to write a parameter in ngspice decks). They now group as parentheses do. ngspice 45 leaves them out in the formula of a source, so that `v(1)*{k+1}` is `v(1)*k+1` in it; the netlist gets a warning where that changes the value.

- New in expressions: the integer division `\`, `<>`, `nint`, `sqr` (in parameters), `eq0 ne0 gt0 lt0 ge0 le0` (in formulas of sources), `asinh`, `acosh`, `atanh`, `sign(x, y)`, `def(name)`, `ternary_fcn`, `limit(nominal, variation)`, an exponent written with `d` (`1d3`, `2.5D-1`), and the micro sign (`1µ`).

- `1.5x` is 1.5e6 and `20amps` is 20, as the HSPICE manual defines the scale factor `X` and the unit `amps`, each with a warning that names the line: ngspice reads 1.5 and 20e-18. Before, they were read as 1.5 and 2e-17 without a message.

- A function of `.func` can be used in every expression: element values, `.param` lines and model cards, not only the formulas of behavioural sources. It is known in the block it is written in (a function inside a subcircuit is local to it) and stands before a built-in function of the same name. HSPICE's `.param f(a, b) = 'a*b'` defines a function too.

- A value that is not a number (`sqrt(-4)`, `log` of a negative number, a division by zero) is an error at the line that uses it, naming the expression and the operation. Before, the value went into the circuit and the operating point failed with "singular matrix" or "iteration diverged".

- An error in a `.param` line is reported at that line with its own message, also when another parameter refers to it; before, it could appear as "unknown parameter" under the name of the other parameter. Parameters that are defined by each other are reported as such.

- `.parameter` and `.parameters` are read as `.param` without the warning "unknown directive skipped" (the values were already used). `.opt`, `.opts` and `.optio` are read as `.options`; before, the line was skipped with a warning and its options were not applied.

- A `.model` or `.subckt` defined inside a subcircuit is local to that subcircuit. Before, it replaced a definition of the same name in the netlist for every element after the first instance, without a message. The expressions of a model card are evaluated with the parameters of the place the card is written in.

- `m=` on a subcircuit instance is that many instances in parallel, as in SPICE: every element of the subcircuit gets the multiplier, and nested multipliers multiply. Before, the value was ignored without a message unless the subcircuit declared a parameter `m`; a subcircuit that does still receives it as its own parameter. A current source takes `m=`.

- The lines of an included file now stand in the place of the `.include` line before continuation lines are joined. A file of `+` lines continues the statement before the `.include`. A `.end` line in an included file no longer ends the netlist; before, every element after such an `.include` was dropped without a message. `.incl` is read as `.include`. A quoted file name may hold blanks. A `.lib` call for a section the file does not have is an error that lists the sections; before, it was accepted and the netlist ran without the section.

- Comments: `//`, `$` after a blank, a tab or a comma, `$` directly after a number, and a line that starts with `$`. A line that ends with two backslashes continues in the next line. The `$X=.. $Y=..` annotations of extracted netlists are comments.

- Messages about a line of a netlist start with its place: `line 12: ...`, or the file and the line for an included file.

- A model card whose parameters are written without `=` (`.model q1 npn bf 20 rb 100`, the SPICE2 form) is read. Before, these parameters were dropped without a message and the device ran with its defaults. A parameter name without a value is an error.

- `temper`, the circuit temperature in degrees C, is known in parameter expressions (`.param`, element values, model cards, subcircuits), as in ngspice and HSPICE. It is the temperature of `.temp` or `.options temp=`, wherever the file sets it. Model files of foundry kits that write a parameter as a formula of `temper` (a transit time, a resistor's temperature factor) stopped at "unknown parameter". A `.param temper=..` of a netlist does not replace it and gives a warning.

- The warnings of an analysis are returned with those of the netlist (`ckt.warnings`, the second value of `simulate`).

- Changed behaviour. A `name=value` that a resistor, capacitor, inductor, diode, bipolar transistor or MOSFET line does not use gives a warning that names it (`ckt.warnings`). `tce`, `scale`, `tc=`, `noisy=0`, `temp` and `dtemp` on a resistor and `tc1`, `tc2` on an inductor were accepted and did nothing, without a message; a resistor line with a model name stopped at "unknown parameter" of an expression.

### Operating point and equation solver

- The operating point is searched as SPICE searches it, in the order of ngspice: Newton's iteration, gmin stepping on a conductance from every node to ground, gmin stepping on the junction conductance of the devices, source stepping, and last a pseudo-transient in which the sources ramp up with a capacitor on every node. The steps of each follow the iterations the last one took, and a step that fails is repeated from the last solution with a shorter one. New options: `itl2` (50), `gminsteps` and `srcsteps` (1: steps that follow the iterations; 0: the method is left out; more: the fixed schedule of SPICE3). The result names the method (`newton`, `gmin stepping`, `device gmin stepping`, `source stepping`, `pseudo-transient`) and counts the iterations of the whole search; a failure says where each method stopped. A line of 1000 CMOS inverters, a line of 20 TTL gates and a node fed only through a gated table source now have an operating point.

- Changed defaults. A DC solution is accepted only when Kirchhoff's current law holds at it: the currents into every node sum to less than `reltol` of the largest of them plus `abstol` (the residue test of Spectre; SPICE tests the current of each nonlinear device the same way). The test on the change of the unknowns alone ended far from a solution where a high gain made every step short: a saturating amplifier in a feedback loop was returned at 5.018 V where its formula cannot exceed 5 V (ngspice 45 returns the same 5.018 V; the solution is 5.000 V). Each solution of the linearised equations of a DC iteration is refined against its residual (LAPACK `xGERFS`). An iteration that comes to rest above the tolerance of an equation is accepted with a warning that names the node and the current left. So is one that never stands still because rounding alone moves it by more than a tolerance: a current of picoamperes that is the difference of the currents through the thousands of siemens inside a compact model, or the node between two transistors that are off, has no more digits than that. Gates with stacked transistors that are off, a flip-flop with its clock low, and an extracted cell with links of 10 µΩ now have an operating point with compiled BSIM models.

- Changed defaults. `.nodeset` holds its nodes at their voltages in a first pass of the operating point and then releases them, as SPICE does, so that it chooses among several operating points: a latch is found in the state asked for (ngspice 45: 3.000 V and 6.5 nV; before, the balance point at 1.5 V whatever the `.nodeset`). `.ic` without `uic` holds its nodes in the operating point a transient starts from and releases them when time starts, as SPICE does; before, it was read and not used.

- An operating point whose node voltages rounding alone can move by more than their tolerance (conductances many orders of magnitude apart at one node) comes with a warning that names the node and the size of the uncertainty: the forward error bound of LAPACK's `xGERFS`, estimated with a few solves by the method of Hager and Higham.

- A behavioural source whose formula has no finite value at the starting point (`1/v(a)` with every node at zero) no longer stops the operating point: the source stays out of that iteration, the next one has the voltages the rest of the circuit gives, and no solution is accepted where the formula has no value. When it has none at the solution either, the message names the source.

- A switch with hysteresis keeps its state through the iterations of a solve and changes it between two of them, as SPICE does, and a smooth switch (`vh=0`) whose control answers to the switch itself limits the step of that voltage across the transition as a junction voltage is limited. A switch controlled by the voltage across itself (an ideal diode) has an operating point and runs through a transient, in which it opens at the largest reverse current its transition carries: a buck converter with such a freewheeling diode runs in continuous and in discontinuous conduction.

- A compiled model that does not limit its own voltages (`$limit`) has the step of a DC iteration shortened to 0.5 V across it, or half the largest voltage across it so far, on the line between its last voltages and the ones the iteration asks for; the equations solved are unchanged. A solution with a transistor or a diode terminal outside the voltages of the sources by more than their whole range is no answer by itself: the other methods of the search are asked, and when one of them ends between the sources that solution is returned, with a warning that the equations have a second one. It is accepted without a word only when a method that starts from the circuit at rest (source stepping, the pseudo-transient) ends there too. A point of a DC sweep that lands there from a point between the sources is judged the same way.

- A DC sweep gives a point that does not converge from the one before the whole search of an operating point before it stops, and the message says at which value it stopped and after how many points. The swept sources have their own values again afterwards: an analysis that follows a `.dc` in the same netlist no longer sees the last value of the sweep.

- `off` on the line of a bipolar transistor is read: the search for the operating point starts with that transistor off, which picks the state of a flip-flop, as in ngspice. It was refused as an unknown parameter. The words `distof1` and `distof2` on a source, which belong to the distortion analysis, no longer stop a netlist.

- The sparse solver takes a pivot that cancellation has left with few digits, and calls a matrix singular only when every pivot left is within rounding of zero (two units of the machine precision times the sum of the updates that formed it). Conductances thirteen orders of magnitude apart at one node no longer read as a singular matrix. In a DC solution the test is the same whether a matrix is analysed or follows another through the recorded elimination, so what is singular does not depend on the matrices solved before.

- Small-signal analyses (frequency sweeps, noise, S-parameters, poles and zeros, transfer functions, and the batches of sweeps on the CPU and on a GPU) refine every solution once with the residual of the matrix as it was stamped. The elimination order of the recorded factorisation removes inductor currents first, which adds each node's capacitance to an admittance up to a million times larger: at a sharp resonance the low digits lost there showed in the result. An LC ladder of 1000 sections with a quality factor of 1e4 held seven digits over its first resonance and now holds eleven; a GPU and the CPU, which differed by 1e-9 there, agree to 1e-11. Results away from such resonances change in their last digits. A sweep costs one more substitution per frequency.

- Large circuits of MOSFETs of levels 1 to 3 take less time per iteration. Equal transistors share their parameters, each writes its entries of the matrix once, and the factorisation loop reads its indices in order. A memory array of 128 x 128 cells takes 4 % less time in all than with 0.1.2, although the matrix now holds the full derivative of the gate capacitances. A supply net, with an entry per transistor, is eliminated first, also beside the large conductances of a short time step; it was searched at every step of the analysis of the matrix otherwise (256 x 256 cells: 32 s in place of 216 s).

### Transients

- The time step of a transient follows the error of what is integrated, the charge at every node and the flux of every inductor, as in SPICE. Before, it followed the node voltages. That stopped runs whose voltages move without a charge behind them (capacitors between open switches, "v(b) cannot be determined"), took femtosecond steps in a circuit at rest with 10 A at a node of 48 V, left out the currents of inductors, and gave a signal of 1 mV beside a 5 V supply five times the error of the same signal alone. A tank is 0.02 % slow at `reltol=1e-6` (0.04 % before) and a pulse on a ladder of 50 sections 0.4 % off (1 %). The voltage of a node without a capacitance is still tested for itself, now relative to its own size.

- The first step of a transient is as short as the one after any corner of a source, a twentieth of the time to the next corner at most, and both are checked. Before, they were always accepted: a tank could lose 9 % of its energy in the first step at any `reltol`, and a ramp that ended within the first step was integrated in one. A tank now keeps its energy to one part in 100,000.

- No step of a transient is shorter than 1e-13 of the run, and those that follow an accepted one no shorter than 1e-12 of it. Where the local error stayed above its tolerance the steps shrank to nothing, with many points at the same time; after 1000 of the shortest ones the run now stops with an error. A flux that jumps with the slope of a source passes in one step.

- Where a hundred of those shortest steps in a row do not lead across a jump, the least step becomes ten times longer, up to 1e-8 of the run. In a step of 1e-20 s the rounding of a stored charge is a current that moves the voltages, and the error never came down: a string of diodes with a transit time and no junction capacitance stopped the run at `reltol=1e-6`, four of the line examples of ngspice at 1e-5.

- After a time step that did not converge, the steps up to the end of that one get 100 iterations, as in SPICE (a step that was already short as well, before the run is given up), and a time step ends, like an operating point, when only rounding moves the solution. Transients with tight tolerances that stopped with "no convergence in 10 iterations" run: an inverter without a load, a diode without a junction capacitance, gates that switch behind a supply inductance. So do steps far below a picosecond beside a microfarad, where the current of a source is the difference of charges over the step.

- A transient converges at a fast edge on the gate of a MOSFET of levels 1 to 3 or of a MESFET. The gate capacitances follow all voltages of the transistor, and Newton's iteration now knows how; before, it left that part out, which no shorter time step makes small, and a source follower driven within 100 ps stopped with "the time step fell below" (ngspice 45.2 stops there too).

- The stored charges of a time point are those of its solution, and add up at each node to the last digit. A gate driven through a capacitor alone keeps its charge at any tolerance; before, it drifted by up to 0.4 V in 1000 cycles at the default `reltol`.

- With `uic`, the first time point is a solution of the circuit: sources have their values at t = 0 (0 V and 0 A before), and `ic=` charges its own capacitor only, which shares the charge with the others at the node, as in ngspice. Before, it set the voltage of the node and charged every capacitance there. The currents at the start are those of the charges, also of the nodes that `.ic` lets go without `uic`.

- Where the trapezoidal rule lets a current ring from step to step about its right value, one step with Gear's rule ends it. ngspice 45.2 goes on ringing.

- A switch without hysteresis (`vh` zero or negative) asks for a time point where its control enters the transition and one where it leaves it, so that it changes on time.

- An edge that begins at t = 0 gets a time point where it arrives at the other end of a transmission line, as later ones do.

- Transmission lines (`T`, `O`, `Y`, `P` and blocks with delays) ask for a time point only where a corner arrives that bends a wave by more than a tenth of `reltol` of the largest one over a step. Before, any corner above the rounding of the numbers got one, each reflection brought more of them, and each restarted the integration. Five of six line examples of ngspice take 3 to 27 times fewer points (240,000 became 17,000 in one), the sixth as many as before, and their r.m.s. error at the default tolerance stays between 0.04 and 0.15 % of the largest voltage.

- Variable-step second-order Gear integration for circuit transients with `.options method=gear`.

- `.save` restricts what a transient keeps to the signals it names, in Python and on the command line; before, every signal was kept at every time point (54265 of them for 20 in a power grid, 0.6 GB in memory and 1.7 GB in `tran.csv`).

### Models and elements

- The MOSFET levels 2 (Grove and Frohman) and 3 (semi-empirical short channel) are built in: `.model name nmos|pmos (level=2|3 ...)` with `xj`, `delta`, `nfs`, `vmax`, the mobility parameters `ucrit`, `uexp`, `theta`, and `neff`, `eta`, `kappa`, `wd`, `xw`, `xl`, `delvto`. Such cards were refused. Currents agree with ngspice 45.2 between -40 and 125 degrees C. The conductances are the exact derivatives of the current, where ngspice's differ from the slope of its own current (a transconductance 22 % low for one level-2 card with `vmax` in the linear region, 2 % for a level-3 card in saturation), so that small-signal results and gm-based noise differ by as much. A level that is not built in (BSIM and others) is refused by its number whatever parameters the card has; a card with `version=3.3.0` stopped at the number format instead. See [levels 2 and 3](docs/reference/models.md#mosfet-levels-2-and-3).

- JFETs and MESFETs are built in: `Jname d g s model [area]` with `.model name njf|pjf (...)` (SPICE level 1: Shichman and Hodges with the doping-tail parameter `b`, junction capacitances, the temperature laws of ngspice) and `Zname d g s model [area]` with `.model name nmf|pmf (...)` (level 1 of Statz et al. with its gate capacitances). Currents, small-signal currents and transients agree with ngspice 45.2. The channel's thermal noise is `(2/3) gm` in saturation and Nyquist's `4 k T` times the channel conductance at zero drain voltage, where ngspice's default has none (`nlev=2` on a JFET card selects ngspice's default). Cards of other levels are refused by their level. See the [models](docs/reference/models.md#jfet-model-name-njfpjf-).

- The current-controlled switch is read: `Wname n+ n- Vname model [on]` with `.model name csw (it=.. ih=.. ron=.. roff=..)`, which follows the current through the voltage source `Vname`. See the [switch](docs/reference/models.md#switch-model-name-sw-). A `W` line with `rlgcmodel` or another parameter of HSPICE's lossy transmission line is refused as such.

- A capacitance or an inductance may be a formula of voltages, currents and the time (`C1 a b c = '1p*(1 + v(a, b)**2)'`), and a formula may take a derivative in time, `ddt(x)`. Both were refused. The current is `C dv/dt`, as in ngspice; a capacitance that depends on its own voltage alone is integrated by its charge, so that no charge is lost over a cycle (`C dv/dt` integrated step by step, as in ngspice, leaves a small direct current). An inductance that depends on its own current is integrated by its flux. `ddt(x)` is `j omega x` in the small-signal analyses, where ngspice 45.2 gives zero. [Formulas](docs/guide/netlists.md#formulas)

- Resistor, capacitor and inductor lines read the parameters of ngspice: `tce`, `tc=first, second`, `scale`, `temp`, `dtemp`, `noisy=0` (or `noise=0`) and `ac` on a resistor, `scale`, `temp` and `dtemp` on a capacitor, `tc1`, `tc2`, `scale`, `temp` and `dtemp` on an inductor; the semiconductor resistor `.model name r (rsh=.. narrow=.. short=..)` with `Rname n1 n2 model l=.. w=..`; and `tnom` of a capacitor model. See the [parameters](docs/guide/netlists.md#resistors-capacitors-and-inductors).

- New: a model card written for a model that a SPICE has built in is simulated with a compiled module. `.model NAME nmos level=54 ...` on an `M` element (BSIM4) and `npn level=9` on a `Q` element (VBIC) are models of the modules `bsim4va` and `vbic13`/`vbic13_4t`/`vbic13_5t` when an OSDI library that holds them is loaded: the parameters of the card and of the device line go to the module by name, the type word becomes `type=1` or `-1`, and what the module does not have is named in a warning. `.osdi_level TYPE LEVEL MODULE [parameter=value ...]` names the module for another level. A model given in bins (`NAME.1`, `NAME.2`, ... with `lmin lmax wmin wmax`) is taken by the length and width of the device, min <= value < max; with `.options wnflag=1` by the width of one finger, `w/nf`, as ngspice takes that option. With that the transistors of the sky130 and gf180mcu kits run from the kits' own files: against ngspice's built-in BSIM4, the drain currents of twelve transistors of each kit agree within 1.2e-4 and 4.8e-4 of the range of each curve ([what differs](docs/guide/compact-models.md#kits-written-for-built-in-models): the public Verilog-A BSIM4 has to be compiled without its parameter ranges, is version 4.8.0 where the cards are 4.5, and has no `lintnoi`). Without the library, the message that refuses such a card names the module to load. Before, the card was refused with "MOSFET level 54 is not implemented", or as a level 1 card with a wrong `capmod`, and a model in bins was "not defined". A version in three parts (`version=4.8.0`), as many BSIM4 cards write it, is read as the number 4.80 the module takes. A card without `tnom` is at `.options tnom` (27 C), as for a built-in model, and not at the default of the Verilog-A source (25 C in the public BSIM4).

- Changed results. The bipolar transistor's `rbm`, `irb`, `nk` (or `nkf`), `iss`, `ns`, `subs` and `ptf` act; the first six were read with a warning and did nothing. The base resistance falls from `rb` to `rbm` with the base charge, or with `irb` by current crowding; `nk` is the exponent of the high-level injection; the junction to the substrate carries current with `iss`. Operating points agree with ngspice 45.2 within 2e-5 or a few picoamperes over eleven cards, both types, six biases and -40 to 125 degrees C. The small-signal analyses take the slope of the current through the base resistance and of the substrate junction, so that they agree with differences of the operating point (within 2e-5, also of ngspice's); ngspice's own `.ac` leaves these out and is up to 8 % off for a card with `rb=150 rbm=20`. `ptf` delays the transport current in the analyses over frequency as in ngspice; the analyses in time, the periodic ones and `pz` run without it, and a warning says so.

- Changed results. The substrate junction of a `pnp` transistor (`cjs`) is at its base, as in ngspice, and no longer at its collector; `subs=1` puts it back there. In forward bias its capacitance goes on in a straight line from 0 V, whatever `fc` is.

- Changed results. The bipolar transistor's `xcjc`, `xtf`, `vtf` and `itf` act as in SPICE. `xcjc` below 1 puts that part of the base-collector capacitance between the base terminal and the internal collector, outside the base resistance; it was all at the internal base whatever the card said. `xtf`, `vtf` and `itf` make the forward transit time rise with the current and with the base-collector voltage, `tf (1 + xtf (If / (If + itf))^2 exp(vbc / (1.44 vtf)))`, so that the transit frequency falls above its peak; they were read with a warning and did nothing (the collector current of one test transistor at 1 GHz was 1.6 times ngspice's). Cards that set none of them give the same numbers. See the [bipolar transistor](docs/reference/models.md#bipolar-transistor-model-name-npnpnp-).

- Diodes, bipolar transistors, the gates of JFETs and the bulk junctions of MOSFETs work below about 10 K. Their saturation current is under the smallest double there (1e-5617 A at 1 K for a diode of 1e-14 A) and was taken as zero, so a diode fed with a current had no operating point; its voltage, which tends to the energy gap of the card, is now found.

- Changed results. Junction potentials and capacitances of diodes and bipolar transistors follow the temperature as in SPICE (7 to 14 % between -40 and 125 degrees C; they were those of the card at every temperature), and the diode card's temperature coefficients act: `tcv`/`tbv1`, `trs1`/`trs`, `trs2`, `ttt1`, `ttt2`, `tm1`, `tm2`, the linear capacitance laws of `tlevc=1` (`cta`, `ctp`, `tpb`, `tphp`), the gap law of `tlev=2` (`gap1`, `gap2`) and `tref`. They were ignored with a warning. A circuit at the nominal temperature is unchanged. See the [diode's temperature laws](docs/reference/models.md#diode-model-name-d-).

- Changed results. A diode with a broad breakdown (a large `nbv`, as in the antenna and pad diodes of foundry kits) leaks below its breakdown voltage as in ngspice. The earlier curve was shifted by the size of SPICE's jump at `-3 n vt` to stay continuous, which took a constant (3.7e-11 A for one kit's 35 um^2 diode at 27 degrees C, half its current at 1 V reverse) off the leakage at every voltage below `bv`. The jump is now removed over the next `3 n vt` only.

- Changed behaviour. A diode card with a `level` other than 1 is refused by its level. It was run as the level-1 junction diode without a message, whatever model the level stands for (the geometry-scaled diode, JUNCAP200, diode_cmc).

- Changed results. Meyer's gate capacitances of the level-1 MOSFET are divided between source and drain below the threshold as above it (ngspice's form, with its 25 mV floor on the saturation voltage). Just below the threshold all of the gate-channel capacitance went to the source, so that Cgs and Cgd differed without drain voltage and jumped by a third of the oxide capacitance at the threshold.

- Changed results. The level-1 MOSFET follows SPICE over temperature: besides the gain, the surface potential, the threshold (`vto(T)`, tens of millivolts over 100 K) and the bulk junctions (saturation current, potential, capacitances) move with `.temp` as in ngspice ([equations](docs/reference/models.md#mosfet-model-name-nmospmos-level1-)). A circuit at the nominal temperature is unchanged. A card without `vto` takes the threshold from `tox`, `nsub`, `tpg` and `nss` as SPICE does (it was 0 V), derived at the nominal temperature; `rsh` with the instance's `nrd`, `nrs` gives the series resistances. Parameters of other MOSFET levels on a level-1 card (`xj`, `delta`, `nfs`, ...) are reported.

- Changed defaults. A Level-1 MOSFET without `nlev` now has a channel thermal noise that is right in both limits, `4kT (2/3) β (1+λ|Vds|) Vov (1+α+α²)/(1+α)` with `α = max(0, 1−|Vds|/Vov)`: Nyquist's `4kT gds` at zero drain bias, where the earlier `(2/3) gm` gave no noise, and `4kT (2/3) gm` in saturation as before. This differs from ngspice's default (the `(2/3) gm` form) in the linear region on purpose. Its flicker law is now `kf gm²/(f^af Cox W L)`, which is the ngspice default; `nlev=0` restores the earlier `(2/3) gm` and `kf |Id|^af/(f Cox L²)`, and `nlev=1`, `2`, `3` and `gdsnoi` select ngspice's other equations. A switch model with a positive `vh` now has hysteresis; the earlier smooth transition is `vh=0` (1 mV half-width) or a negative `vh`.

- Level-1 MOSFETs include linear-region channel noise, series-resistor thermal noise and selectable flicker equations. PAC and PTF solve on the time-domain orbit. Positive switch hysteresis retains the last accepted state between thresholds.

- Optional level-1 terminal charges (`capmod=1`) and iterative oscillator phase vectors.

- Changed results. A switch with hysteresis (a positive `vh`) took its state from every trial solution of the iterations. A switch that senses a node it drives (a relaxation oscillator, a switch controlled by its own voltage as an ideal diode, the switches of a converter) then had no operating point ("did not converge") or stopped the transient at a time step below the minimum. Now a time step starts in the state of the last accepted point; the state changes at the accepted point at which the control has passed the threshold, and the step is cut to end at that crossing; a control that jumps at the start of a step, because another switch has changed, changes the state within the step. The integration restarts at that point with a backward-Euler step, as at the corner of a source, and does not judge the steps after it by voltages from before the change: a capacitor that floats between open switches jumps there, and the analysis stopped with a singular matrix. With `uic` a switch starts in the state of its line and follows its control from the first step. The thermal noise of a switch is that of the state it had in each step. In an operating point the switch follows its control and takes the state of its line (`on` or `off`) inside the window, as in ngspice. An operating point or DC sweep of a circuit in which the switch undoes its own state stops with the name of the switch; a transient analysis of it starts with the switch in the state of its line. A switch with `vh=0` or a negative `vh` is the same smooth step as before.

- Changed results. A resistor written as a formula of voltages or currents makes thermal noise, `4 k T / R(v)` at the operating point. It was noiseless, so an RC filter with such a resistor had no kT/C noise.

- Compiled Verilog-A models are told that a noise analysis runs: `analysis("noise")` is true when their noise is evaluated, in `.noise` and in every other analysis of noise. Before it was false, and a model that works out a density only there had none: the channel of the public Verilog-A BSIM4 with `tnoimod=1` (the cards of the sky130 kit) had no thermal noise, and the output noise of a common-source stage was 7 % too low at 1 GHz and 19 % at 10 GHz. That source has an error of its own in this branch; the guide gives the lines that repair it.

- Fixed: `m=` on the line of a compiled (OSDI) device is the number of devices in parallel also when the Verilog-A module has a parameter of its own named `M`. Before, `m=2` on an EKV 2.6 transistor set that parameter and the drain current stayed that of one device. A module that declares `m` in lower case keeps the name, as in ngspice. A warning names the module's parameter that `m=` does not set.

- Fixed: a noise density that a compiled model returns with a negative sign counts by its magnitude, as in ngspice. The CMC resistors r2_cmc and r3_cmc give their flicker noise the sign of the current, and for one direction of the current the flicker noise was subtracted from the output noise.

- Fixed: an instance parameter given on the `.model` line of a compiled model reaches the model's equations with OSDI 0.3 libraries too. Libraries written by OpenVAF 23.5 read it as zero in the evaluation, which gave wrong currents or singular matrices for cards that set `TFIN`, `RGATEMOD`, `SHMOD` or `MULT` on the model.

- Fixed: a transient with `uic` starts compiled devices from their charges at the initial voltages. Before, their charges started from zero and the first step moved floating nodes by each device's charge at the initial voltages.

### Transmission lines and Touchstone blocks

- New: the lossy transmission line of SPICE, `O` with a `.model name ltra` (`r`, `l`, `g`, `c` per length and `len`), and `Y` with a `txl` model for the same line in ngspice's other notation. It takes lines with any losses, lines without inductance and lines of `r` and `g`. The small-signal analyses, the operating point and the noise solve the telegraph equations; the transient analysis takes the delays out and convolves with decaying exponentials, which follows the exact answer to a step within 1e-3 over a hundred reflections. Before, both elements were refused. The words of the card that steer the convolution of SPICE have no effect; `ic=` is not used, with a warning.

- New: coupled transmission lines, `P` with a `.model name cpl` in ngspice's notation: the matrices `r`, `l`, `g` and `c` per length by their upper triangles, and the length. Lines without losses are taken apart into their modes; with losses the small-signal analyses, the operating point and the noise solve the matrix equations, and the transient analysis uses one passive model of delays and exponentials for all conductors. Before, the element was refused. `c` and `g` are Maxwell's matrices, with negative values beside the diagonal; a positive one gives a warning. The time points of a bundle follow `reltol`: a corner of a wave that bends too little for the step control to notice gets none.

- The models of lossy lines (`O`, `Y`, `P`) are fitted on one thread. Their thousands of small least-squares systems were given to every thread of the computer: on a busy one with 128, a line took 3.3 s instead of 3 ms.

- The model of a Touchstone block (`YLIN`) in the operating point and the transient analysis takes the delays out before it fits: every S-parameter is a sum of delays, each with a rational function of few poles behind it. Before, one rational function with at most 40 states per port had to follow the whole phase, which a channel of many wavelengths turns further than 40 states can. The far end of a line of 10.5 ns with skin effect between 50 ohm resistors was at 0.025 V instead of 0.481 V in the operating point, and got a tenth of a tone of 2.5 GHz, with a warning; now both are met to 1e-3. The number of states follows from the error, `order=` limits it only when it is given, and the corners of a wave get time points where they arrive at the other end.

- The model of a passive Touchstone file is passive at every frequency: its largest singular value is bounded between the points of the file and beyond them, and where it exceeds one the model is moved by the smallest change that ends that. Before, nothing kept the fitted model passive. A file with a singular value above 1.001 is taken for an active network and its model is left as fitted.

- The warning about a Touchstone block whose model misses `tol` names the S-parameter and the frequency of the largest deviation, the root-mean-square one, and the analyses that are affected. A `tol` that is not positive and an `order` below one are refused.

- Between the frequencies of a Touchstone file whose model has delays, the small-signal analyses interpolate what the model leaves of the file, no longer the S-parameters: a straight line across a phase that turns by 40 degrees from one point to the next loses 6 % of the amplitude in the middle. Outside the range of a file they use the model; before, the first or the last matrix of the file. Between the points of a file whose model has no delay the interpolation is linear, as before.

- The states of a Touchstone block are no longer unknowns of the circuit: the signals `v(yname#x1_1)` are gone from the tables.

- New: the noise parameters in a Touchstone file of a two-port (minimum noise figure, best source, noise resistance) are the noise of the `YLIN` block in `.noise` and in the noise parameters of `.sp`. Before, they were dropped without a word and the block was noiseless: a measured low-noise transistor between 50 ohm showed the noise figure of its terminations. `SParameters.read` returns them as `noise`, and the files that a noise analysis of a two-port writes contain them. A file whose rows after the S-parameters are cut short, or out of order, is refused.

### Sweeps, small-signal analyses and noise

- `.dc temp start stop step` and `ckt.dc("temp", ...)` sweep the temperature of the circuit, and `.dc r1 ...` the value of a resistor, alone or nested with each other or with a source, as in ngspice. Before, they were refused with "no source named". On the command line, S-parameters of several analyses no longer go to one Touchstone file, each in place of the one before.

- The frequencies of a logarithmic `.ac` sweep are those of ngspice 45.2, so that results line up point for point. Per decade, the steps are spread evenly so that the last one is the stop frequency: `.ac dec 10 10k 5g` has 57 points with a ratio of 1.2641 (before: 58 points with a ratio of 10^(1/10) = 1.2589 and the stop frequency added as a closer last point). Per octave, the sweep ends on the last step that is not above the stop frequency: `.ac oct 100 250k 10meg` has 533 points and ends at 9.9866 MHz (before: 534, the last at 10 MHz). A sweep over whole decades or octaves is not changed, nor are the values at a given frequency; the sweeps of `.noise` and `.sp` are not changed.

- New: sensitivity analysis. `.sens v(out[,ref])` (or `i(name)`) and `Circuit.sens(output)` give the derivative of an output at the operating point with respect to every element value, device and model parameter, compiled models included; `.sens v(out) ac dec|oct|lin points fstart fstop` those of the small-signal response over frequency, with the shift of the operating point. The names are those of ngspice (`r1`, `m1_w`, `q1:bf`). Before, a `.sens` line was skipped with a warning, and a netlist with no other analysis returned an operating point. The form of Xyce (`.sens objfunc={...} param=...`) is skipped with a warning, as before.

- `.sens` no longer lists the elements that are formulas, with a sensitivity of zero. The guide says that they are left out.

- New: the output of the transfer function can be a current, `.tf i(vsense) source` and `Circuit.tf("i(vsense)", source)`: that through a voltage source, an inductor or a controlled voltage source. The gain is then a transconductance or a current gain, and the output resistance the one in series with that element. Before, only voltages were taken and `i(vsense)` was "node does not exist".

- New: the noise parameters of a two-port. `.sp dec|oct|lin points fstart fstop 1`, ngspice's flag, and `Circuit.sparameters(..., noise=True)` give the noise figure at the reference resistance, the minimum noise figure, the noise resistance and the best source reflection coefficient (`nf`, `nfmin`, `rn`, `sopt`). Before, the flag was read as nothing and the analysis returned the S-parameters alone. A `.sp` line with anything else after its last frequency is now refused. With another number of ports the S-parameters come alone, with a warning.

- Fixed: the pole-zero analysis finds poles and zeros of any size beside any matrix entries. Before, every root smaller than 1e-9 of the ratio of the norms of the conductance and capacitance matrices was set to zero, so a filter with amplifiers modelled as sources of gain 1e6, or an RC section of 1 GΩ and 1 pF, came back with one pole at the origin and an infinite gain. The eigenvalues now come from the QZ algorithm on the balanced pencil and from shifted inverses over the range found, and every tolerance is relative to the root.

- Fixed: the pole-zero analysis counts repeated roots and leaves out what cancels. A high-pass ladder of order five has five zeros at the origin (one was returned), a band-pass ladder three (none was returned), and the natural frequencies that an output does not see are no longer returned as poles without the zeros that cancel them (an all-pass lattice showed poles on the imaginary axis; a supply network with equal capacitors in parallel showed six poles too many). The multiplicity of each root is read from the transfer function by the argument principle. The result has a new value, `leading` (in the result table, `PzResult` and `PoleZero`): the transfer function tends to `leading * s**m` at low frequency with `m` zeros at the origin, so `PoleZero.at()` now also works for high-pass and band-pass networks. The result is checked against the response of the circuit before it is returned; when the two differ the analysis stops with a message instead of returning the roots.

- A Monte Carlo sample that lacks a signal of the nominal circuit (an `.if` on a statistical parameter removed its node) keeps its other signals, holds NaN for the missing one and is listed in `batch.failed` with the name of that signal. The run used to end in a panic.

- Python: a signal whose name has capital letters, as the noise sources of a compiled model can (`onoise(n1:Rs)`), is found under its name. It was listed and could not be read.

### Periodic steady states, harmonic balance and phase noise

- Periodic steady state by driven or autonomous shooting, including waveforms and Fourier coefficients (`.pss`, `Circuit.pss`).

- Periodic AC, transfer and folded noise about a driven orbit (`.pac`, `.ptf`, `.pnoise`).

- Oscillator Floquet modes, phase projection vectors, SSB phase noise and white period jitter (`.phasenoise`, `Circuit.phase_noise`).

- Driven one- and two-tone harmonic balance with Fourier coefficients, signed mixing indices and optional guard harmonics (`.hb`, `Circuit.hb`).

- Driven periodic noise by time-domain adjoint with per-source spectra. The Fourier sideband solver remains available.

- Driven periodic noise and edge jitter use a matrix-free GMRES boundary solve above 200 MNA unknowns.

- Sampled voltage spectra, driven edge jitter and fixed-step transient noise with seeded ensembles.

- Sampled spectra can use the transient generator’s finite flicker corners. A finite-time noise moment reports each source’s contribution to a differential sample along the transient trajectory.

- Oscillator phase noise folds modulated flicker around each resolved harmonic. Fixed-step noisy transient propagates compiled branch-current noise correlations and can excite one named generator.

- Changed results of `.pss`. The period is integrated with the two-step backward differentiation formula whatever `.options method` says, as before; the new `method=trap` (`pss(method="trap")`) selects the trapezoidal rule, which adds no loss to a high-Q resonator (the backward formula at N steps a period acts as a quality factor of 2 (N/2π)³). Where the step control asks for points between the output samples the orbit differs from the earlier evenly spaced one, and its accuracy follows `reltol`; elsewhere the numbers are the earlier ones. A driven orbit starts on a whole number of periods at or after `tstab` and the largest source delay, so that its time axis is the netlist's time less whole periods; it used to start exactly at the delay or at `tstab`. A free-running orbit whose phase node jumps through the middle of its swing starts on the level that node rises through most slowly. Phase noise refines the orbit on its own evenly spaced steps where the orbit has points between them, and reports the period of those steps.

- Periodic steady states by shooting take their steps by the same error as a transient. A converter whose flying capacitor hangs between open switches (`roff=1e12`, the default) has one; before, the period stopped with "v(b) cannot be determined". The first step behind a corner is checked there too.

- Shooting integrates the period as a transient does: steps chosen by the local error, a step that does not converge taken again shorter, a time point on each source corner, with the sensitivity carried along the same steps. `steps` is the number of output samples and the longest step; `meta["points"]` counts all steps. A long ring oscillator, a relaxation oscillator at 64 steps and a converter started from its operating point now converge. The orbit is accepted when the Newton update is within a thousandth of the tolerance of a transient step (`reltol`, `vntol`, `abstol`) and the period closes within that tolerance, in place of a closure error of 1e-10, which large signals and fine meshes could not reach. When no damped update brings the orbit nearer to closing (a converter between continuous and discontinuous conduction) the circuit runs on for whole periods and Newton resumes; a free-running one runs from rise to rise of its phase node, which measures its period, and does so too where a Newton update would change the period by more than a tenth. Switches with hysteresis end the period in the state they began it in.

- Shooting finds the instants at which a switch with hysteresis changes along with the orbit: the step ends where the control meets the threshold, to a thousandth of `reltol`, the integration starts afresh behind it, and the sensitivity of the period includes the motion of the instant. Relaxation oscillators and converters with hysteretic control now converge in a few updates; the period of a capacitor charged through a resistor and discharged by a switch is within 1e-4 of the closed form at 128 steps.

- Driven shooting resolves source corners and switch transitions between output samples. Periodic AC and transfer use the internal time steps for the charge derivative and harmonic projection.

- An oscillator PSS of a circuit that switches within one time step ends. Where the steps lie moves the switching instant from one sweep to the next, and shooting could stop with "shooting failed after 50 updates" for one first guess of the period and not for another. The orbit is now taken as found when, after 30 updates, the start stands within the tolerance of a time step and the period within half an output interval. An op-amp astable that failed for two of nine guesses is found from all of them, its period within 3e-5.

- PAC, PTF, periodic noise, phase noise and the transient noise moment stop with the name of the switch where the signal or the noise moves the instants of a switch with hysteresis. They hold those instants fixed, and gave a pulse-width modulator with such a switch a gain of zero. Clocked switches are not affected, and a switch without hysteresis includes the motion. Its transition is now resolved with 32 levels on each side of the threshold instead of 8, which brings the gain of the modulator from 1.4 % to 0.1 % of the closed form.

- Harmonic balance solves the Newton equations directly when GMRES stalls on a conductance that changes by orders of magnitude within the cycle (a switch into a capacitor, an amplifier far into compression), and accepts a balance that rounding keeps above the residual target when the Newton update is within tolerance. Two tones closer than 1e-9 of their frequency keep their own sources. `.hb ... tstab=T` (`hb(tstab=)`) starts a one-tone analysis from the last period of a transient, which finds the locked state of a circuit that oscillates on its own; the guide says which solution each start finds.

### GPUs and processes

- NVIDIA GPUs through CUDA. `device="cuda:0"` (and `--device cuda:0`) gives frequency sweeps and Monte Carlo batches of them to an NVIDIA GPU, and `controls.device="cuda:0"` gives it the volume solve of the device simulator, both in double precision and to the same tolerances against the CPU as the Vulkan device. The kernels are the Vulkan ones written in Rust and compiled to PTX (new crate `electronsim-cuda`, sources in `kernels/cuda`, built by `scripts/build_kernels.sh`, the committed PTX checked by `kernels/tools/check_artifacts.sh`). The Linux wheels are built with `--features cuda,vulkan`; the NVIDIA driver is opened at run time, so they still run without a GPU. CUDA needs a GPU of compute capability 8.0 or later and the driver of CUDA 13 (version 580 or later). `electronsim.devices()` and `electronsim info` list CUDA devices before Vulkan ones.

- Apple GPUs through Metal. `device="metal:0"` (and `--device metal:0`) gives frequency sweeps and Monte Carlo batches of them to an Apple GPU, which used to be listed and refused because Metal has no double precision. The kernels carry every number as a pair of single-precision ones (about 47 bits), and the solution is refined with residuals computed in double precision on the CPU until every equation holds to the rounding of its own terms: the results are as accurate as the CPU's, also over a resonance with a quality factor of 1e4, where single precision fails. A self-test when the GPU is opened refuses one whose shader compiler does not keep that arithmetic. The macOS wheels are built with `--features metal`. The volume solve of the device simulator still takes a CUDA or a Vulkan device. The Apple GPU measured (16 cores, M4 family) does the work of two to six cores of the CPU beside it: a single sweep gains, a Monte Carlo batch does not. [GPU sweeps](docs/features.md#frequency-sweeps-on-a-gpu)

- Changed behaviour. With `controls.device="auto"`, a volume grid large enough for a GPU takes a CUDA device when the build and the machine have one, and a Vulkan adapter otherwise; it used to take the Vulkan adapter. The results agree to rounding.

- A GPU stays open between calls. Opening one took a tenth to half a second on every sweep; the device is now opened at its first use and shared by the calls that follow in the process (not by processes forked from it: no GPU interface works in such a process, which is told so and to start its workers with `spawn`). `electronsim.release_gpus()` lets it go, with the device memory an open GPU holds.

- What the CPU does in place of the device that was asked for is said: a `RuntimeWarning` from `Circuit.ac` and `Circuit.monte_carlo`, a warning of the command. That is a circuit that is not a batch of lumped systems (a transmission line, an S-parameter block, a large mesh, a very long factorisation), or single systems whose recorded pivots do not hold. The numbers are the same as before. Systems left to the CPU are solved on all its cores; they used to run on one.

- A device string that this build or this machine cannot serve is refused with the string and the reason, everywhere: an index past the devices of the machine, no NVIDIA driver or one that is too old, a GPU without double precision, an interface the build has not, a name that is none of `cpu`, `cuda:N`, `vulkan:N`, `metal:N`. The device simulator used to answer `this build has no Vulkan volume support, build with --features vulkan` to any string on a build without GPU code, and `volume_solver_bytes` named a build option; both now say what the build takes.

- Analyses that divide their work among threads never returned in a process forked from one that had run them (Python's `multiprocessing` with `fork`, the default on Linux before Python 3.14): they waited for threads that a fork does not copy. A forked process now starts its own, for Monte Carlo batches, sensitivities, shooting, harmonic balance, circuits with many compiled models and device simulations.

### Device simulator

- Device simulation, `electronsim.device` in Python and the crate
  `electronsim-device` in Rust: the cross-section of a planar MOSFET, or a
  stack of layers, with Poisson's equation and the continuity equations of
  both carriers. Every density is kept as its logarithm, so a run at 4 K or
  0.1 K needs no extended precision and a current below 10^-336 A is still
  resolved. Fermi-Dirac statistics, dopant freeze-out with the Mott
  transition, exponential band tails (the subthreshold swing stops falling
  near 40 K with them, as in measured transistors), velocity saturation,
  Shockley-Read-Hall recombination and bias-dependent mobility. The
  default includes bulk impurity, phonon and interface scattering. Inversion
  carriers screen charged impurities. The bulk builder accepts either channel
  polarity, with measured electron and hole mobility regressions. Fully
  depleted SOI adds a back gate and optional two-wall film confinement.
  Transfer curves provide thresholds, gm, gm/Id, windowed swing, DIBL and
  on/off currents, individually or in a temperature sweep. Classical devices
  support terminal admittance, complex electrode charge response, gate capacitance versus frequency, current-gain
  cutoff, finite trap response and adaptive second-order voltage-step transients.
  AC adjoints give terminal current-noise cross-spectra, gate-referred noise and
  spatial contributions from diffusion, SRH and interface or oxide traps.
  Optional self-consistent DC lattice heating reports the temperature field,
  electrical dissipation and heat delivered to each thermal contact. An optional
  area-specific Si/oxide thermal resistance resolves the interface temperature jump.
  The coupled sweep predictor reduces cold SOI factorisations. A charge-based
  cryogenic compact evaluator returns four-terminal charges and derivatives.
  A joint Rust and Python extractor fits geometry-specific JSON cards to
  multi-temperature I–V and gate C–V and reports covariance estimates and
  pointwise residuals. The extraction example includes bulk nMOS, pMOS and SOI.
  Constant mobility remains selectable. Optional donor and acceptor
  interface states contribute sheet charge, and a normal subband solver
  adds quantum confinement. Results include effective mobility, contact
  charges and opt-in quasi-static capacitance matrices and gate C-V
  curves. [Device simulation](docs/guide/device-simulation.md).

- Changed results of the device solver. The mobility of doped silicon follows Klaassen's model: donors, acceptors and the other carrier scatter with their own strength, carriers screen, and neutral dopants add Sclar's rate. A degenerate gas keeps its mobility on cooling, and in a mobile band tail wider than kT the swing levels off. Bulk resistivity at 300 K is within 10% of the standard relation at every decade from 10¹⁴ to 10²⁰ cm⁻³, where the earlier model was up to a factor of two off. `examples/silicon_mobility.py` compares it with measurements from 1.5 to 500 K. The default and SG13G2 cryogenic cards, their corners and their noise tables were extracted again. With the new cards the SG13G2 four-bit counter runs 17.4% faster than with PSP at 300 K, where the earlier ones gave 13.9%.

- Changed results of `physics={"quantum": True}` for electrons. The subbands of the four conduction valleys with the light mass across the interface are filled beside those of the two with the heavy one, which were the only ones before. The shift of the threshold was therefore too large at room temperature, by 7 to 25 mV, and 28 mV were left in a film too thick for any confinement. Films of 5, 10 and 20 nm between two oxides now shift by 36.3, 13.3 and 5.7 mV at 300 K, where a square well gives 36.4, 13.4 and 5.8 mV; they shifted by 44, 34 and 31 mV. The current of the default transistor at 1 V rises by 2 % at 300 K and by 1 % at 4.2 K, where its threshold stays. Holes keep the heavy band alone.

- Changed results of the device simulator: the rows of ohmic contacts in the quasi-static capacitance matrix (`controls.capacitance`, `Result.capacitance`). They held the charge on the metal of the contact, which is next to none, so that a junction read 10⁻²¹ F/cm² and the source and drain of a transistor zero. They now hold the charge that the contact supplies as carriers, and are the limit of Im(Y)/ω at low frequency at any bias. Every column of the matrix adds to zero, and at equilibrium it is symmetric. An abrupt junction agrees with its closed form within 0.1% in reverse, and a long channel in saturation takes its gate charge 40:60 from drain and source. The rows of gates are the same as before. Where a charge in the device is exchanged too slowly for a limit at zero frequency (dopants frozen out at 4 K, under bias), the rows of the ohmic contacts are NaN with a warning; `controls.frequencies` gives the capacitance at a frequency there.

- `device.Result.charge` warns for an ohmic contact, whose metal holds next to no charge whatever it has supplied. `Result.ohmic_contacts` names these contacts.

- Changed default grid of a `Stack` with a p-n junction. Where a layer has no `max_spacing`, its cells are no longer than the Debye length at 300 K from the junction to as far as the depletion layer can reach. They grew to a tenth of the layer before, and the capacitance rippled as the edge of the depletion layer crossed them: by 2.9 % for a junction of 10¹⁷ and 10¹⁶ cm⁻³ in 5 µm layers, with 85 % on the slope of 1/C², from which a doping is read. They are 0.08 % and 2 % now, on 192 points in place of 125. Other stacks and devices keep their grids.

- A three-dimensional device on which GMRES stalls ends with sparse LU, or with an error. A channel of a micrometre beside oxide trenches (29,205 points) went on in ever smaller voltage steps, each after a failed solve of 768 iterations, and had done 28 µV of 10 mV after 25 minutes. With `linear_solver="auto"` sparse LU now takes over after the first stall, for bias points, capacitances and transients on the CPU, and that device takes one minute. A `RuntimeWarning` and `Result.solver_fallback` say so. Where LU would need more than 8 GB, or where `linear_solver="gmres"` was asked for, the run stops after four stalls with an error that names the control. `linear_profile()` counts them in `stalled_solves`.

- A cross-section given by `device.regions` is solved by sparse LU at any size, as the guide says of planar sections. From 20,000 grid points on it was sent to GMRES, meant for volumes, and a junction on 205 × 100 points took 73 s where 191 × 100 took 7 s.

- Self-heating settles at zero bias. The heat balance was tested on a power that is the rounding of the potentials and differs from one iteration to the next, so that a resistor of 2, 15 or 30 µm stopped with "electrical and thermal solutions did not settle" and others took hundreds of iterations. A heating below the last digit of the bath temperature is now taken from the heat equation at once.

- Three-dimensional isothermal DC and quasi-static C–V for extruded MOSFETs, shallow trench isolation and rectangular gate-all-around silicon wires. Large volumes use a preconditioned Krylov solve and can report whole-run and per-step solver costs. Vulkan builds use tiled frontal LU on small direct systems and distributed Arnoldi reductions for GMRES. At 1,012,564 points the requested-bias solve took 4.20 s on a discrete card and 35.90 s on 16 CPU threads, both with 347 iterations. The one-minute host load went from 31.21 to 40.28. Automatic selection uses an eligible discrete adapter from 48,000 points for iterative volumes. Explicit CPU and Vulkan overrides and per-kernel profiling are available. [Paired measurements](docs/guide/device-simulation.md#cost-of-a-three-dimensional-bias-point)

- Classical volume transients use adaptive backward differentiation on CPU or Vulkan. Terminal output includes cumulative reservoir injection and displacement charge. Profiling reports accepted and rejected steps, linear work and the backend used.

- Classical volume devices expose complex terminal admittance, charge response, white and flicker noise, and three-dimensional source maps using CPU sparse LU. The run profile times forward AC and noise separately.

- Automatic volume solves account for live device buffers and readback against the adapter memory budget. If the adapter is unavailable or the GPU solve fails, the CPU continues and the run profile records the reason.

- Planar devices accept rectangular material and implant masks, named contacts, interface charge and surface generation. Ohmic contacts can float at open circuit and switch between driven and floating during time integration.

- Planar and SOI device cross-sections accept symmetric Gaussian pocket implants at the source and drain junctions. Their concentration and lateral and vertical widths can be fitted to measured currents.

- The planar and SOI builders accept nested mesh refinement, including local refinement at gate overlaps and a user-specified surface window. Each library length and corner now includes grid-scaled and measurement-transfer noise.

- Planar small-signal terminal currents use finite-volume complex power. Equilibrium weak-inversion conductance remains positive at 4.2 K and agrees with the independent noise adjoint. The noise adjoint uses pivots in forward stencil order and compensated residual corrections in the depleted channel. The 60 SG13G2 cards use regenerated noise tables. Independent mesh checks cover all 40 cold bias points, with a maximum spectral change of 4.87%.

- Planar diffusion noise uses the biased Scharfetter–Gummel edge conductivity. The uniform-bar and long-channel examples check the absolute noise on nested meshes. Calibrated planar spectra can continue from a coarser solution and linearize at the converged series-resistance operating point.

- Device bias points can export spatial potentials, carrier concentrations, electric field, rates and charge on the finite-volume grid. Separate electron and hole terminal currents accompany requested fields.

- Exponential interface states can have independent relaxation times for
  their admittance, transient charge and number-fluctuation noise.

- Physical calibration can fit a shared cross-section at several measured gate lengths using a length offset per bias. The SG13G2 joint-fit example reserves the 180 nm devices and both off-temperature datasets for validation.

### Light, heat and sensors

- Heat and current in thin films: `electronsim.thermoelectric` solves conduction, the Seebeck voltage, Peltier and Thomson heat, Johnson noise, gas and radiation losses on a plan view, steady, in time and against frequency. It includes doped silicon, polysilicon, aluminium, oxide and nitride with their sources. `electronsim.thermopile` draws a thermopile and gives its responsivity, noise and time constant. Three examples compare silicon with its measured Seebeck coefficient, reproduce a published detector and follow an Earth horizon sensor to the error of its angle.

- Silicon transport accepts volumetric and spectral illumination, transient modulation, optical small-signal current response and correlated electron–hole generation noise.

- Silicon illumination now defaults to Green’s measured absorption and temperature coefficients at 249–473 K. Select Green, the earlier Franta model, or a wavelength table in the stack and photodiode APIs.

- Vertical silicon photodiodes export spectral responsivity, quantum efficiency, dark I–V, terminal C–V, bandwidth and current noise. Their circuit cards accept optical power waveforms and include independent photocurrent shot noise.

- A quadrant and a coarse sun-sensor example propagate spectral illumination through simulated junctions, noisy amplifiers and digitisation to angular resolution.

- Pinned-photodiode cross-sections expose the storage implant, transfer gate and floating diffusion. Planar carrier integrals, optical apertures and voltage ramps support charge-transfer and two-pixel collection studies.

- A measured diffusion charge card drives a four-transistor pixel readout with reset and signal sampling. The pixel example reports a source-resolved noise budget, photon-transfer gain and a plain camera record.

- The pixel converter's range, an ideal gain ahead of it and its zero-signal code are settings of the pixel card and of `camera_record`. The range can be set from the simulated full-well signal with a stated margin. The camera record now includes the zero-signal code as `pedestal`. The defaults give the earlier numbers.

- The pixel example includes a 10-bit green CMV4000 reconstruction and comparisons with published full-well and spectral measurements. Pixel layouts can specify the pitch, storage and transfer-gate dimensions.

### Quantum dots

- Single and double silicon MOS dots with screened reservoir electrostatics, lever arms, on-site and mutual charging energies and interdot tunnel coupling.

- Gate-defined dots accept overlapping rectangular electrodes in a stack of dielectrics with named material defaults and adjustable permittivity.

- CPU effective-mass orbitals in a three-dimensional silicon sub-box, with anisotropic masses, hard material walls and volume-normalized wavefunctions.

- Confined orbitals use sparse Cholesky in general geometries and refine closely spaced higher states for larger island bases. Gate-aligned mesh grading supports tunnel-coupling refinement and Richardson estimates.

- Constant-interaction charge stability diagrams and sequential single-dot transport with orbital multiplicity, finite-bias current and differential conductance.

- Fixed-number Hartree islands return relaxed energies, box charges and transition lever arms. A floating metal disk uses the same screened electrostatics.

- Fixed-number islands can enrich the orbital basis against the self-consistent Hartree potential and report a variational energy gap for each electron count.

- Dot stability, sequential transport and diamonds resolve Zeeman and input valley splittings. Double dots expose the two-electron Hubbard exchange versus detuning.

- Dot reservoirs can use a spin- and valley-degenerate 2D electron sheet. The orbital wall and reservoir edge can be varied independently, and a fixed-charge probe compares screening before and after loading.

- Single dots expose the effective capacitance to each contact for a frozen orbital or relaxed charge transition.

- Gate stacks accept local dielectric footprints. The measured-dot examples print contact budgets and isolate the effects of reservoir, box and gate geometry.

- A flat silicon–oxide interface can split each orbital’s normal valleys. Transport diamonds and stability maps use the computed orbital and localized-site gaps.

- MOS dots accept a signed fixed Si/oxide sheet charge and a common gate flat-band offset. A single equilibrium charge transition can set the offset.

### Cryogenic transistor cards and cell libraries

- The circuit engine accepts four-terminal `CRYOEKV` MOSFETs from an
  extracted JSON card, hand-written model line or Python card dictionary.
  DC, AC, transient and noise use the same charge-based evaluator. The
  refitted bulk and SOI cards record their geometry. An inverter, ring,
  current mirror and differential pair run down to 1 K. A Verilog-A
  source accompanies the cards. [Cold circuits](docs/guide/device-simulation.md#circuits-with-an-extracted-card)

- Compact MOSFET extraction can fit saturation output conductance. The
  refitted bulk cards reproduce the grid inverter gain within 20% from 300 K to 4.2 K.

- SG13G2 re-centring reads IC-CAP DC measurements, benchmarks typical PSP,
  fits physical MOSFET cross-sections at room temperature and tests them at
  233 and 398 K. Extracted 130 nm cards run the kit's inverter, NAND and
  counter at 300, 77 and 4.2 K. The guide reports the measured device errors,
  cell comparisons and assumptions below 233 K. [Re-centring](docs/guide/device-simulation.md#re-centring-the-sg13g2-low-voltage-mosfets)

- SG13G2 cold-card extraction covers the drawn lengths used in the standard-cell schematics. The wrapper selects by length, and the re-centring example compares the fixed process description with measured wide devices at other lengths.

- Typical 130 nm SG13G2 cards carry bias- and temperature-dependent device-grid noise, with room-temperature flicker calibration against PSP.

- The typical 130 nm cards default to PSP-calibrated warm noise and cold shot and flicker noise transferred from measurements. The original device-grid spectra remain selectable.

- Changed noise of the SG13G2 cryogenic cards. The default noise description matches the white noise and the gate-referred flicker of the kit at 300 K and equal drain current. It matched them at equal gate voltage, where the long cards, whose threshold is several hundred millivolts higher than the kit's, carry far less current: a 2 µm × 1 µm nMOS biased at 1.25 µA had nine times the white noise of the kit, a 10 µm × 1 µm one forty times, and both are now within 7%. White noise changes above 100 K. Flicker noise changes at every temperature, because its cold values are the room-temperature ones times a measured ratio. That of the typical 130 nm cards starts from the kit's spectrum, as the other lengths' did. Currents, charges and the device-grid noise description (`sg13_noisemod=0`) are the same as before. `examples/cryo_noise_cards.py --compare` compares every length at equal current.

- Cold transistor instances accept threshold and current-factor offsets. Seeded cell mismatch runs compare the kit’s PSP distribution with room-temperature and 4.2 K card delay spreads. Paired cold runs can scale the threshold and current-factor coefficients independently using factors measured in 40 nm CMOS. [Mismatch results](docs/guide/device-simulation.md#threshold-and-current-factor-mismatch)

- Liberty import and export preserve conditional arcs and table precision. A parallel transistor-level characteriser measures delay, slew, pin capacitance, leakage, internal energy and sequential constraints. The SG13G2 example generates typical-process libraries at 300, 77 and 4.2 K and compares counter paths in OpenSTA with transistor transients. [Characterisation results and limits](docs/guide/device-simulation.md#characterising-cells-to-liberty)

- Liberty characterisation measures all 84 typical SG13G2 cells, including gated clocks, three-state drivers and asynchronous set/reset. The counter example compares OpenSTA power with transistor supply energy over the same 16 increments.

- SG13G2 characterisation accepts slow, fast and mixed PSP processes. A physical corner extraction example transfers room-temperature threshold and drive shifts to the grid, including a temperature-independent factor on the silicon saturation velocity. [Process assumptions](docs/guide/device-simulation.md#process-corners)

- Liberty characterisation can measure additional slew and load points for cold logic, including setup and hold tables (`--extend-slews`).

- Sequential Liberty power assigns hidden transitions to input pins and shares visible event energy among switching outputs. A traced power example checks individual cells and the whole accumulator. [Power measurements](docs/guide/device-simulation.md#counter-power-from-measured-switching-activity)

- Liberty input capacitance can include charge through output settling. The SG13G2 guide compares pin states, the integration window and routed-metal estimates across 199 input pins. [Capacitance controls](docs/guide/device-simulation.md#pin-charge-feedback-and-cell-wiring)

- Liberty characterisation runs its transients at `reltol=1e-5`, so that the steps resolve a fast output edge behind a slow input. At the default tolerance an output slew could be 13 % and a delay 5 % off where the input was the slowest and the load the lightest; the four SG13G2 cells compared (1078 slews and as many delays) are now within 0.5 % and 0.3 % of ngspice 45.2 with converged steps. An `.options reltol=` in the model include has the last word.

- Changed results of the Liberty characterisation. The internal energy of combinational cells and the input capacitance subtract the current at rest before and after an edge. That current was one sample of the transient, and the sampled current of a capacitance alternates about its true value from step to step where the circuit is faster than the steps. Multiplied by the settling time, the error reached 0.26 pJ on a NOR3 whose energy is 8 fJ, and settled input charges differed between the two directions by up to a factor of two at 4.2 K. The current at rest is now the mean over one time step, in which the alternation cancels. In 16 SG13G2 cells 10 to 15% of the energies change by more than 10%. Capacitances over the input ramp change by less than 5%. Delays, slews, constraints and leakage are the same, and so are the energies of sequential cells.

- Changed results of the Liberty characterisation. The output of a flip-flop or a latch now settles under its load before the measured edge. The cell is set to its state first, and at the heaviest loads the edge came while the output was still on its way, so that the delay was too short: by up to 18% at 300 K and 2.5% at 4.2 K in the SG13G2 libraries, nearly always at the last load of a table. `extend_slews` waited for the points it adds, not for the others. With the kit's models at 25 °C the falling delays of a latch and a flip-flop at that load were 9% (median) below the kit's and are now 2% below, as at the lighter loads. The switching energies of these cells change at the same loads. Setup, hold, pulse widths, leakage and input capacitances are measured at a light load and stay.

- Changed default of the Liberty characterisation. The input capacitance counts the charge until the output has settled; it counted the charge during the input ramp. `characterize(..., pin_charge_window="ramp")` and `--pin-charge-window ramp` of `examples/cryo_liberty.py` give the earlier one. Input capacitances of the SG13G2 cells rise by 11 to 15% in the median at typical process, and with them the delays and the switching power of a design; the shortest period of PicoRV32 rises by 7 to 9%. The settled charge is the energy that the input costs, does not depend on the slew and load it is measured at, and is at the level of the kit's own values (1.3% below them in the median with PSP, the ramp charge 13.4%). Random paths of 5 to 12 cells are 4.6% fast against their transistors at 300 K and 1.6% at 4.2 K, where they were 8.7% and 4.4% fast. It is not better everywhere: the delay of a driver alone is right within 1% with the ramp charge and 3 to 5% long with the settled one, and the slowest paths of PicoRV32 at 4.2 K are 5.5 to 5.8% long, where the ramp charge makes them 1.4 to 1.8% short. The guide says [which to choose](docs/guide/device-simulation.md#which-charge-a-receiver-presents-to-its-driver). `examples/cryo_pin_charge.py` makes the comparison.

- A Yosys and OpenSTA example maps Verilog against the common SG13G2 cells and times one netlist across libraries. It buffers overloaded nets across corners, reports load, slew and table limits, and reconstructs the five worst distinct-endpoint paths at 4.2 K at typical, slow and fast process corners with sensitised side inputs and fanout loads. [Accumulator results](docs/guide/device-simulation.md#a-design-through-synthesis-and-timing)

## 0.1.2

- The Windows wheel carries the Vulkan backend for frequency sweeps on a GPU
  with double precision, as the Linux wheels do. It was CPU only.
- CI runs the Vulkan kernels: the Linux test runners have Mesa's software
  Vulkan driver, and the smoke test runs a frequency sweep on it and compares
  it with the CPU (`SMOKE_SOFTWARE_GPU=1` includes software devices, which it
  otherwise leaves out).
- The command ends quietly when the program reading its output stops early
  (`electronsim --help | head`), instead of with a panic and a Python
  traceback.

## 0.1.1

- A device string (`vulkan:0`) names the same GPU for as long as the program
  runs: the driver is asked for its devices once. 0.1.0 asked at every call.
  On an NVIDIA GB10 (arm64 Linux, driver 580) the Vulkan driver stops
  reporting the GPU after about a dozen such requests in one process, and
  `vulkan:0` then named the next device, the software one: the results
  stayed right and the sweeps became slow. Runs on the CPU, the default,
  were not affected.
- The command refuses an option it does not have, an option without its
  value and a second netlist (exit status 2, nothing runs). 0.1.0 passed
  over them: a misspelt `--param` ran the netlist with the value it has.
  `electronsim --help` prints the usage.

## 0.1.0

The first release: netlists with subcircuits, formulas and conditionals;
operating point, DC, AC, transient, noise, transfer function, poles and
zeros, S-parameters; Monte Carlo; diodes, bipolar transistors, MOSFETs and
compact models compiled from Verilog-A (OSDI); transmission lines and
Touchstone blocks; frequency sweeps on a GPU through Vulkan; the Python
package with the `electronsim` command.
