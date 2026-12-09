# Chapter 11. Transformers, phase-shifting transformers, machines and HVDC

**Weeks:** 3 · **Semester:** 2 · **Prerequisites:** [Chapter 10](../ch10-three-phase-per-unit/index.md)

!!! info "Why it matters for ToOp"

    PST tap optimization is one of ToOp's four action types. The solver models PSTs through the phase-shift
    distribution factor (`dc_solver/preprocess/helpers/psdf.py`) and writes the angle of the selected tap, read
    from a per-tap table, into the nodal injection vector (`dc_solver/jax/pst.py`); per-tap susceptances cover
    PSTs whose reactance changes with the tap. The PowSyBl importer flags a PST as linear in DC when its
    reactance is the same at every tap (`get_linear_pst` in `dc_solver/preprocess/powsybl/powsybl_helpers.py`).
    How tap tables enter the sensitivity updates is taught in
    [Chapter 18](../../part-3-power-systems/ch18-sensitivity-factors-2/index.md). Transformer ratios enter the DC
    reactance as $x/\rho$ (`get_trafos` in the same file). In the pandapower backend, three-winding transformers
    are represented around an auxiliary star bus and their outage is a multi-outage (`get_trafo3w_multioutage`
    in `dc_solver/preprocess/pandapower/pandapower_backend.py`); the PowSyBl backend asserts that there are
    none (`dc_solver/preprocess/powsybl/powsybl_backend.py`). HVDC converter stations (LCC and VSC) and
    batteries are fixed injections (`_get_injections` in `powsybl_backend.py`).

    **Awareness:** HVDC setpoints exist in the action-set schema (`HVDCRange` with `min_power` and
    `max_power` in `interfaces/stored_action_set.py`), but the field is documented as "currently not
    implemented yet in the solver", and preprocessing always writes `hvdc_ranges=[]`
    (`dc_solver/preprocess/network_data.py`). Other topology optimization tools may optimize them.

## Topics

- Magnetic circuits; ideal and real transformers; equivalent circuits; T vs π models.
- Tap changers and off-nominal turns ratios; **phase-shifting transformers** (symmetric and asymmetric; tap
  tables; linear vs non-linear steps). The phase shift is a multiplication by $e^{j\alpha}$
  (revisits [Chapter 1](../../part-1-math/ch01-complex-numbers/index.md)); ToOp's tap tables are detailed in
  [Chapter 18](../../part-3-power-systems/ch18-sensitivity-factors-2/index.md).
- Three-winding transformers and the star equivalent.
- Synchronous generator at awareness level: voltage and reactive power control (PV behavior).
- Power electronics, HVDC (LCC and VSC), SVCs and batteries at awareness level; HVDC links as controllable
  pairs of injections.

## Learning outcomes

- Refer impedances across an ideal transformer and build the star equivalent of a three-winding transformer.
- Draw the phasor diagram of symmetric and quadrature PSTs and compute the phase shift and magnitude change
  of a tap step.
- Show with the DC model that the flow through a PST branch in a meshed network is affine in the phase shift
  $\alpha$, and compute its slope.

## Resources

- Courses and videos:
  - NPTEL *Electrical Machines* (IIT Delhi, Bhuvaneshwari) <https://nptel.ac.in/courses/108102146>.
    Modules 1–5 (magnetic circuits, ideal and practical transformers, equivalent circuit, per-unit notation,
    three-phase transformers) and Modules 11–12 (synchronous machines: equivalent circuit, phasor diagram,
    power-angle relationship).
  - NPTEL *Power System Analysis* (IIT Kharagpur, Sinha) <https://nptel.ac.in/courses/108105067>. Lecture 12
    "Transformer Model" (ideal and real transformers, equivalent circuit, three-phase and three-winding
    transformers) and Lectures 13–14 "Synchronous Machine Model".
  - MIT OCW 6.622 *Power Electronics* (Perreault, Spring 2023), at awareness level
    <https://ocw.mit.edu/courses/6-622-power-electronics-spring-2023/video_galleries/video-lectures/>. Lecture 1
    for the big picture; Lectures 21–23 (three-phase systems and inverters) for the converters behind VSC HVDC.
  - MIT OCW 6.061 *Introduction to Electric Power Systems* (Kirtley, Spring 2011), notes Ch. 6 (magnetic
    circuits) and Ch. 9 (synchronous machines; notes, no videos)
    <https://ocw.mit.edu/courses/6-061-introduction-to-electric-power-systems-spring-2011/pages/readings/>.
  - MIT OCW 6.685 *Electric Machines* (Kirtley, Fall 2013; notes, no videos)
    <https://ocw.mit.edu/courses/6-685-electric-machines-fall-2013/>.
- Free texts: Kuphaldt Vol. II, Ch. 9 (transformers); PowSyBl transformer model documentation (cited in ToOp;
  the original page `www.powsybl.org/pages/documentation/grid/model/` is gone, archived copy of August 2024:
  <https://web.archive.org/web/20240816020722/https://www.powsybl.org/pages/documentation/grid/model/#transformers>).
- Textbooks:
  - Fitzgerald, Kingsley & Umans, *Electric Machinery* (6 syllabi): Ch. 1 magnetic circuits, Ch. 2
    transformers (with per unit), Ch. 5 synchronous machines (6th ed. numbering). 6th ed. **BORROW**
    [`isbn_9780070530393`](https://archive.org/details/isbn_9780070530393).
    ES: *Máquinas eléctricas* (McGraw-Hill; 6th ed. required at UPC and U. de Chile).
  - Chapman, *Electric Machinery Fundamentals* (5 syllabi): Ch. 1–2 and 4 (5th ed.). 5th ed. international
    **BORROW** [`electricmachiner0000chap_w2e6`](https://archive.org/details/electricmachiner0000chap_w2e6).
    ES: *Máquinas eléctricas* (McGraw-Hill; 5th ed. required at UPC).
  - MIT EE Staff, *Magnetic Circuits and Transformers* (2 syllabi, UTN and FIUBA), a classic. **BORROW**
    [`magneticcircuits0000eest`](https://archive.org/details/magneticcircuits0000eest).
    ES: *Circuitos magnéticos y transformadores* (Reverté).
  - Hughes, *Electrical and Electronic Technology*, 10th ed., one volume from circuits to machines.
    **BORROW** [`hugheselectrical0000hugh_k4v8`](https://archive.org/details/hugheselectrical0000hugh_k4v8).
  - Fraile Mora, *Máquinas eléctricas* (Spanish original; 2 syllabi, UPC and FIUBA). **NOT ON IA**;
    6th ed. **USER-UPLOAD (ES)** [`maquinas-electricas-6a.-ed.-fraile-mora-jesus.`](https://archive.org/details/maquinas-electricas-6a.-ed.-fraile-mora-jesus.).
  - Glover & Sarma, *Sistemas de potencia: análisis y diseño* (ES, 3rd ed.; editions and access in
    [Chapter 14](../../part-3-power-systems/ch14-component-models/index.md)), [Ch. 3](book:ps/3),
    transformers from the power-system side: [§3.1](book:ps/3.1) the ideal transformer, including the ideal
    phase-shifting transformer, [§3.2](book:ps/3.2) practical equivalent circuits, [§3.4](book:ps/3.4)
    three-phase connections and phase shifts, [§3.6](book:ps/3.6) three-winding transformers,
    [§3.7](book:ps/3.7) autotransformers and [§3.8](book:ps/3.8) off-nominal turns ratios, with
    voltage-regulating and phase-angle-regulating transformers ([Example 3.13](book:ps/ex3.13)).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../ch08-dc-circuits/index.md)), [Ch. 13](book:as/13), transformers from the circuit
    side: [§13.2](book:as/13.2) mutual inductance, [§13.4](book:as/13.4) linear transformers and
    their T and Π equivalents, [§13.5](book:as/13.5) ideal transformers, [§13.6](book:as/13.6)
    ideal autotransformers and [§13.7](book:as/13.7) three-phase transformers.
- Documentation and tools: GeoGebra Classic <https://www.geogebra.org/classic>; NumPy `numpy.linalg`
  <https://numpy.org/doc/stable/reference/routines.linalg.html>.

## Worked example

Buses 1 and 2 are joined by two parallel paths: line $a$ (reactance $x_a$) in series with an ideal PST that
advances the voltage on its side by $\alpha$, and line $b$ (reactance $x_b$). Bus 1 injects $P$ and bus 2 withdraws
it. In the DC model, with $\theta_{12} = \theta_1 - \theta_2$ and $\alpha$ in radians,

$$
F_a = \frac{\theta_{12} + \alpha}{x_a},
\qquad
F_b = \frac{\theta_{12}}{x_b},
\qquad
F_a + F_b = P
\quad\Rightarrow\quad
F_a = \frac{x_b}{x_a + x_b}\,P + \frac{\alpha}{x_a + x_b}.
$$

The flow is affine in $\alpha$: a base share of $P$ plus a loop flow $\alpha/(x_a + x_b)$ that circulates through
both lines. With $x_a = 0.1$ pu, $x_b = 0.3$ pu and $P = 1$ pu, $F_a = 0.75$ pu at $\alpha = 0$ and each degree
adds $(\pi/180)/0.4 \approx 0.0436$ pu, 4.36 MW on a 100 MVA base; this is why ToOp scales its PSDF by
`base_mva * (np.pi / 180)`. With a single line and no parallel path, the PST could not change the flow at all.
The sign of $\alpha$ here is a modeling choice; ToOp's sign conventions are covered in Chapters
[17](../../part-3-power-systems/ch17-sensitivity-factors-1/index.md) and
[18](../../part-3-power-systems/ch18-sensitivity-factors-2/index.md).

The DC model is a resistive circuit in disguise: angles are node voltages, reactances are resistances and
active powers are currents. The SPICE netlist builds the two paths that way, with the PST as a voltage source
`Valpha` of $\alpha$ volts in series with line $a$, and sweeps $\alpha$ from $-10^\circ$ to $10^\circ$ in radians.
The plot shows $F_a$ = `i(vma)` and $F_b$ = `i(vmb)` as two straight lines, and the `.meas` lines give
$F_a = 0.75$ at $\alpha = 0$, a slope of $0.0436$ per degree, $F_b = 0$ at $\alpha = 0.1$ rad ($5.73^\circ$) and
$F_b = -0.1863$ at $10^\circ$: past $5.73^\circ$ line $b$ flows backwards. Change `Rb` to `1e12` to remove the
parallel path, and $F_a$ stays at 1 whatever the angle.

--8<-- "includes/spice-tip.md"

```spice
--8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/pst_flows.cir"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.

## Lab

!!! example "Lab: phase shifters as phasors and as loop flows"

    Tools: GeoGebra Classic, then Jupyter + NumPy + matplotlib (reusing `nodal_solve` from the
    [Chapter 8](../ch08-dc-circuits/index.md) lab).

    1. In GeoGebra, let `U = 1 + 0i` be the input voltage and `k` a slider in $[-0.2, 0.2]$. A quadrature booster
       adds a voltage perpendicular to the input: `W_q = U + k i U`. A symmetric PST rotates the input:
       `W_s = U (cos(α) + i sin(α))` with `α = arg(W_q)`. Compare `abs(W_q)` and `abs(W_s)` and explain why the
       symmetric design keeps the magnitude.
    2. Add a slider `φ` for the step angle and the general series voltage `W_g = U + k (cos(φ) + i sin(φ))`.
       Check `arg(W_g)` against the formula of [Chapter 1](../../part-1-math/ch01-complex-numbers/index.md), Exercise 4.
    3. In a notebook, compute $F_a$ and $F_b$ of the worked example for $\alpha$ from $-10^\circ$ to $10^\circ$, plot
       them and check the slope. At which $\alpha$ does line $b$ carry no flow, and when does its flow reverse?
    4. Model the PST as an equivalent pair of injections: $-\alpha/x_a$ at bus 1 and $+\alpha/x_a$ at bus 2, plus
       $\alpha/x_a$ added back to line $a$'s flow. Verify with `nodal_solve` that this gives the same flows as
       the direct formula.
    5. Put a PST on branch `(1, 3)` of the [Chapter 2](../../part-1-math/ch02-linear-algebra/index.md) network (with
       susceptances instead of conductances) and compute the change of every branch flow per degree by
       finite differences. This column of sensitivities is what ToOp's PSDF stores.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in
[examples.ipynb](src/examples.ipynb).

1. An ideal 380/110 kV transformer feeds a 10 Ω impedance on its 110 kV side. What impedance is seen from the
   380 kV side? *(Pen and paper)* *Answer:* $10 \cdot (380/110)^2 \approx 119.3\ \Omega$.

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. ToOp replaces a transformer's reactance $x$ by $x/\rho$ in the DC model (`get_trafos` in
   `dc_solver/preprocess/powsybl/powsybl_helpers.py`, commented as equivalent to PowSyBl's
   `dc_use_transformer_ratio = True`). For $\rho = 1.05$, by what percentage does the branch susceptance change,
   and does the transformer attract more or less flow in a meshed network? *(Pen and paper)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. A three-winding transformer has pairwise short-circuit reactances $x_{12} = 0.10$, $x_{13} = 0.25$ and
   $x_{23} = 0.20$ pu on a common base. Compute the star equivalent $x_1 = (x_{12} + x_{13} - x_{23})/2$ and its
   cyclic permutations, and explain why an outage of this transformer removes three branches at once.
   *(Pen and paper)* *Answer:* $x_1 = 0.075$, $x_2 = 0.025$, $x_3 = 0.175$ pu.

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. Build two tap tables with pandas for a PST with taps $-16 \dots 16$: one with constant $x$ and $\alpha$ from
   the atan2 formula of [Chapter 1](../../part-1-math/ch01-complex-numbers/index.md) (1% per step at $90^\circ$), one where
   $x$ grows by 1% per tap away from neutral. Apply the same test as `get_linear_pst` in DC mode (`np.allclose`
   on `x`) to each. Is $\alpha$ exactly proportional to the tap number in the first table? *(Jupyter: pandas +
   NumPy)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Draw the phasor diagram of a symmetric PST and a quadrature booster with the same phase shift in
   GeoGebra, and measure the output magnitude of each. *(GeoGebra)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. An HVDC link between buses 1 and 3 of a three-bus AC ring is a pair of injections $-P_{dc}$ at bus 1 and
   $+P_{dc}$ at bus 3. With `nodal_solve`, show that every AC branch flow is affine in $P_{dc}$ and find the
   setpoint that unloads the most loaded AC line. Why would optimizing $P_{dc}$ be a continuous action,
   unlike a busbar split? *(Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 6](solutions.md#exercise-6).

7. A 250 MVA, 220/110 kV transformer is tested. Short-circuit test at rated current: the applied voltage is
   11.5 % of rated and the input power is 600 kW. Open-circuit test at rated voltage: the input power is 120 kW
   and the current is 0.25 % of rated. (a) Compute the series resistance and reactance in per unit on the
   transformer's rating, in ohms referred to the 220 kV side and in per unit on a 100 MVA system base.
   (b) Compute the magnetizing conductance and susceptance in the same three forms. (c) These test results are
   the nameplate data pandapower asks for (`vk_percent`, `vkr_percent`, `pfe_kw`, `i0_percent`): create the
   transformer with `create_transformer_from_parameters`, run a power flow with any load on the 110 kV side
   and find your four numbers in `net._ppc["branch"]`. With what sign does the magnetizing susceptance appear,
   and why? (d) Which of the four survives in the DC model, and how small is the resistance it drops compared
   with $x$? See Glover & Sarma [§3.2](book:ps/3.2) and [Example 3.2](book:ps/ex3.2). *(Pen and paper, then
   Jupyter: pandapower)*

    **Solution:** [Exercise 7](solutions.md#exercise-7).

8. Two 100 MVA, 220/110 kV transformers, each with $x = 0.12$ pu on 100 MVA and negligible resistance, connect
   the same two buses. One is YNyn0; the other has a vector group with a $30^\circ$ shift (Dyn11, for example).
   Nothing is connected on the 110 kV side. (a) With the loop-flow formula of the worked example, estimate the
   flow that circulates through the pair. (b) Compute it exactly from the phasors,
   $|1 - e^{j30^\circ}| / (x_1 + x_2)$, and express it as a loading of each transformer. (c) Build the case in
   pandapower (`shift_degree=30` on the second transformer), run
   `runpp(net, calculate_voltage_angles=True)` and compare `res_trafo.loading_percent`. (d) Repeat (a) and (b)
   for a $150^\circ$ shift and explain why the DC estimate is now far off. Why must a topology optimizer never
   propose a busbar coupling that puts two such transformers in parallel? See Glover & Sarma
   [§3.4](book:ps/3.4) and [Example 3.6](book:ps/ex3.6). *(Pen and paper, then Jupyter: pandapower)*

    **Solution:** [Exercise 8](solutions.md#exercise-8).

9. A single-phase 100 kVA, 10 kV/400 V, 50 Hz transformer with negligible winding resistance is two coupled
   coils with $L_1 = 320$ H, $L_2 = 0.512$ H and $M = 12.797$ H. (a) Compute the coupling coefficient $k$ and
   $\sqrt{L_1/L_2}$. (b) With the turns ratio $a = 25$, build the T equivalent referred to the 10 kV side: the
   leakage inductances $L_1 - aM$ and $a^2 L_2 - aM$ and the magnetizing inductance $aM$, with their reactances.
   (c) Compute the reactance seen from the 10 kV side with the 400 V side short-circuited,
   $\omega(L_1 - M^2/L_2)$, in ohms and in per unit on the transformer's rating, and the no-load current at
   10 kV in percent of rated current. (d) Load the 400 V side with 1.6 Ω (rated power at rated voltage) and
   apply 10 kV. Solve the two mesh equations of the coupled coils for $I_1$, $I_2$ and $V_2$, and compare them
   with an ideal transformer (Exercise 1) and with a model that keeps only the series reactance of (c), all
   that the DC model keeps (Exercise 2). See Alexander & Sadiku [§13.4](book:as/13.4),
   [Example 13.5](book:as/ex13.5) and [§13.5](book:as/13.5). *(Pen and paper, then Jupyter: NumPy, or Octave)*

    **Solution:** [Exercise 9](solutions.md#exercise-9).

10. The windings of a three-phase two-winding transformer, 180/220 kV with $x = 0.12$ pu on its own 225 MVA
    rating, are reconnected in series as a 400/220 kV autotransformer. (a) Compute the autotransformer's rating
    with every winding at its rated current, and the currents at the 400 kV and 220 kV terminals and in the
    common winding. (b) How much of the rated power passes by conduction and how much by induction?
    (c) Compute the short-circuit reactance seen from the 400 kV terminal with the 220 kV terminal
    short-circuited, in ohms, in per unit on the autotransformer's rating and on 100 MVA, and compare it with
    a 500 MVA two-winding 400/220 kV transformer with $x = 0.12$ pu. (d) That transformer and the
    autotransformer run in parallel between a 400 kV and a 220 kV bus and carry 600 MW together. How does the
    DC model share the flow, and at what total does the first of them reach its 500 MVA rating (unity power
    factor)? See Alexander & Sadiku [§13.6](book:as/13.6), [Example 13.10](book:as/ex13.10) (its figure labels
    the secondary current 4.2 A where the text uses 4 A) and [§13.7](book:as/13.7). *(Pen and paper)*

    **Solution:** [Exercise 10](solutions.md#exercise-10).

Further practice: Glover & Sarma [Examples 3.1–3.2](book:ps/ex3.1),
[Example 3.6](book:ps/ex3.6) and [Examples 3.9–3.13](book:ps/ex3.9): ideal and practical
transformers, the Δ–Y phase shift, three-winding transformers, autotransformers, and
voltage-regulating and phase-shifting transformers.

Further practice: Alexander & Sadiku [Examples 13.4–13.12](book:as/ex13.4) with their practice
problems (linear transformers and reflected impedance, T and Π equivalents of coupled coils, ideal
transformers, ideal autotransformers and three-phase transformer connections,
[§13.4–13.7](book:as/13.4)) and problems 13.29–13.77 in [Ch. 13](book:as/13), answers to the odd
ones in [App. G](book:as/G); [Example 13.17](book:as/ex13.17), a distribution transformer feeding a household.
Example 13.9 prints three of its equations with sign errors although its results are right;
Example 13.12 prints the phase current of the secondary delta as 58.39 A (it is 58.33 A);
Practice problem 13.4 rounds 1.1656 A to 1.165 A.
