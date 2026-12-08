# Chapter 10. Three-phase systems and the per-unit system

**Weeks:** 1.5 · **Semester:** 2 · **Prerequisites:** [Chapter 9](../ch09-ac-steady-state/index.md)

!!! info "Why it matters for ToOp"

    Limits are converted between current and power with $P = \sqrt{3}\, V_{LL} I$: the PowSyBl preprocessing
    computes `p_limit` as current limit × limit voltage × `1e-3` × `sqrt(3)`
    (`dc_solver/preprocess/powsybl/powsybl_helpers.py`). The cascade relay model uses phase voltages
    $V_{LL}/\sqrt{3}$ to compute impedances (`contingency/pandapower/cascade/detection/switch_preparation.py`).
    Network data is converted to per unit, and the phase-shift distribution factors are scaled by the base
    power, `base_mva * (np.pi / 180) * psdf` (`dc_solver/preprocess/helpers/psdf.py`, with the base from
    `get_base_mva` in `dc_solver/preprocess/powsybl/powsybl_backend.py`). ToOp's AC metrics also report
    voltage-angle differences (`max_va_diff_n_0`, `docs/topology_optimizer/metrics.md`); why the angle across an
    open breaker matters for closing it (synchro-check) is left to
    [Chapter 20](../../part-3-power-systems/ch20-protection-short-circuit/index.md).

## Topics

- Balanced three-phase sources and loads; wye and delta; line vs phase quantities; three-phase power
  $S_{3\phi} = \sqrt{3}\, V_{LL} I_L$, $P = \sqrt{3}\, V_{LL} I_L \cos\varphi$.
- The operator $a = e^{j2\pi/3}$ (revisits the roots of unity of
  [Chapter 1](../../part-1-math/ch01-complex-numbers/index.md)); per-phase equivalent circuit.
- Per-unit system: base quantities, change of base, per-unit transformer models.
- Symmetrical components (awareness level; used for faults, not by ToOp).

## Learning outcomes

- Draw the phasor diagram of a balanced three-phase set and derive $|V_{LL}| = \sqrt{3}\,|V_{\text{ph}}|$ and the
  $30^\circ$ shift.
- Convert current limits to power limits and back at a given voltage and power factor.
- Convert impedances to per unit and change the base of a per-unit value.

## Resources

- Courses and videos:
  - NPTEL *Fundamentals of Electrical Engineering* (IIT Kharagpur, Das) <https://nptel.ac.in/courses/108105112>.
    Lectures 47–50 "Three phase circuits".
  - NPTEL *Power System Analysis* (IIT Kharagpur, Sinha) <https://nptel.ac.in/courses/108105067>. Lecture 2
    "Introduction to Single Line Diagram" (per-unit system, change of base, a worked example) and, at awareness
    level, Lecture 26 "Symmetrical Component Analysis".
- Free texts: Kuphaldt Vol. II, Ch. 10 "Polyphase AC Circuits"; MIT 6.061 notes Ch. 3 (polyphase networks)
  and Ch. 4 (symmetrical components); Overbye, ECEN 615 Lecture 3 slides (per unit, Ybus)
  <https://overbye.engr.tamu.edu/wp-content/uploads/sites/146/2022/09/Lecture-3.pdf>.
- Textbooks:
  - The three-phase chapter of any [Chapter 8](../ch08-dc-circuits/index.md) circuit book; Chapman
    ([Chapter 11](../ch11-transformers-psts-hvdc/index.md)) Ch. 2 for per-unit transformer models.
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../ch08-dc-circuits/index.md)): [Ch. 12](book:as/12), [§12.2–12.6](book:as/12.2)
    balanced Y and Δ connections, [§12.7](book:as/12.7) power in a balanced system and, at awareness
    level, [§12.8](book:as/12.8) unbalanced systems.
  - Glover & Sarma, *Sistemas de potencia: análisis y diseño* (ES, 3rd ed.; editions and access in
    [Chapter 14](../../part-3-power-systems/ch14-component-models/index.md)): [§2.5–2.7](book:ps/2.5) balanced
    three-phase circuits and their power, [§3.3](book:ps/3.3) the per-unit system, [§3.5](book:ps/3.5)
    per-unit models of three-phase transformers and, at awareness level, [§8.1](book:ps/8.1) symmetrical
    components.
- Documentation and tools: GeoGebra Classic <https://www.geogebra.org/classic>; pandas
  <https://pandas.pydata.org/docs/>; GNU Octave "Linear Algebra" <https://docs.octave.org/latest/Linear-Algebra.html>.

## Worked example

With a three-phase base power $S_{\text{base}}$ and a line-to-line base voltage $V_{\text{base}}$:

$$
Z_{\text{base}} = \frac{V_{\text{base}}^2}{S_{\text{base}}},
\qquad
I_{\text{base}} = \frac{S_{\text{base}}}{\sqrt{3}\, V_{\text{base}}},
\qquad
z_{\text{pu}} = \frac{Z}{Z_{\text{base}}},
\qquad
z_{\text{pu,new}} = z_{\text{pu,old}} \left(\frac{V_{\text{base,old}}}{V_{\text{base,new}}}\right)^2
\frac{S_{\text{base,new}}}{S_{\text{base,old}}}.
$$

- A 380 kV line rated 1 000 A carries at most $P = \sqrt{3} \cdot 380\ \text{kV} \cdot 1000\ \text{A} \approx 658$ MW at
  unity power factor.
- A 220 kV line of 100 km with $x = 0.4\ \Omega/\text{km}$ has $X = 40\ \Omega$. On a 100 MVA base,
  $Z_{\text{base}} = 220^2/100 = 484\ \Omega$, so $x_{\text{pu}} = 40/484 \approx 0.0826$, and
  $I_{\text{base}} \approx 262$ A.
- A transformer with $x = 0.10$ pu on its own 50 MVA rating has $x = 0.10 \cdot 100/50 = 0.20$ pu on a 100 MVA
  system base (same voltage base).

## Lab

!!! example "Lab: three-phase phasors and a per-unit branch table"

    Tools: GeoGebra Classic, then Jupyter + pandas + NumPy.

    1. In GeoGebra, define `V_a = 1 + 0i`, `V_b = V_a (cos(-120°) + i sin(-120°))` and
       `V_c = V_a (cos(120°) + i sin(120°))`, and draw them with `Vector(V_a)` and so on. Add
       `V_ab = V_a - V_b` and check `abs(V_ab)` and `arg(V_ab)`: $\sqrt{3}$ and $30^\circ$.
    2. Add a slider `φ` and balanced currents `I_a = V_a (cos(-φ) + i sin(-φ))`, and likewise for `I_b` and
       `I_c`. Check that `I_a + I_b + I_c = 0` for every `φ` (no neutral current), and read the power factor
       angle between each voltage and its current.
    3. In a notebook, build a pandas `DataFrame` of branches with columns `name`, `v_kv`, `length_km`,
       `r_ohm_per_km`, `x_ohm_per_km`, `i_max_a`, for example a 380 kV line of 150 km (0.03, 0.30 Ω/km,
       2 000 A), a 220 kV line of 100 km (0.06, 0.40 Ω/km, 1 000 A) and a 110 kV cable of 20 km (0.05, 0.12 Ω/km,
       600 A). Add columns for $Z_{\text{base}}$, $r_{\text{pu}}$, $x_{\text{pu}}$ on a 100 MVA base and the
       limit in MW at unity power factor.
    4. Compare your MW column with the formula used in ToOp's `powsybl_helpers.py` (`value * limit_voltage *
       1e-3 * math.sqrt(3)`) and state the units each factor assumes.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in
[examples.ipynb](src/examples.ipynb).

1. A balanced wye load has $Z_Y = 30 + j40\ \Omega$ per phase on a 400 V (line-to-line) supply. Compute the line
   current, total $P$ and $Q$, and the equivalent delta impedance $Z_\Delta = 3 Z_Y$. *(Pen and paper)*

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. Verify numerically that the instantaneous total power of a balanced three-phase set is constant in time,
   unlike single-phase power. *(Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. The cascade relay model computes a phase voltage $V_{LL}/\sqrt{3}$, an impedance magnitude $|Z| = V_{\text{ph}}/I$
   and an angle $\operatorname{atan2}(Q, P)$ (`get_complex_impedance` in
   `contingency/pandapower/cascade/detection/switch_preparation.py`). Compute $R$ and $X$ seen by a relay at
   380 kV with $I = 1\,000$ A, $P = 600$ MW and $Q = 200$ Mvar. *(Pen and paper)* *Answer:* $|Z| \approx 219.4\ \Omega$,
   $R \approx 208.1\ \Omega$, $X \approx 69.4\ \Omega$.

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. A 1 600 MVA transformer has $x = 0.15$ pu on its own rating. Express it on a 100 MVA base, and explain why
   the per-unit value does not depend on which side's voltage base is used when bases are chosen through the
   turns ratio. *(Pen and paper)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Symmetrical components (awareness): with $A = \begin{bmatrix} 1 & 1 & 1 \\ 1 & a^2 & a \\ 1 & a & a^2 \end{bmatrix}$,
   compute $V_{012} = A^{-1} V_{abc}$ for a set where phase b has dropped to 0.9 pu. *(Octave)* *Answer:*
   $|V_1| \approx 0.967$, $|V_0| = |V_2| \approx 0.033$ pu.

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. Per unit across three voltage zones. A 20 kV generator feeds a 380 kV line through a 600 MVA, 20/400 kV
   step-up transformer with $x = 0.14$ pu on its own rating. The line is 120 km long with
   $z = 0.03 + j0.3\ \Omega/\text{km}$ and no charging. At its far end a 300 MVA, 380/110 kV transformer with
   $x = 0.12$ pu on its own rating feeds a load of 200 MW at power factor 0.9 lagging, held at 110 kV. Take
   100 MVA and 380 kV in the line zone as the system base.
   (a) Find the voltage bases of the generator and load zones through the turns ratios, and express the three
   series elements in per unit on the system base.
   (b) Compute the current in ampere in each zone, the generator terminal voltage in kV and its angle to the
   load bus, and the complex power the generator delivers.
   (c) Build the same grid in pandapower with bus nominal voltages 20, 380, 380 and 110 kV, run
   `pandapower.runpp` with the generator voltage set so that the load bus sits at 1.0 pu, and read the `TAP`
   and `BR_X` columns of `net._ppc["branch"]`. Which branch gets an off-nominal ratio, how large is it, and why
   does pandapower's $x$ for that transformer differ from yours while the generator voltage in kV comes out the
   same? Relate the ratio to the $\tau$ of [Chapter 14](../../part-3-power-systems/ch14-component-models/index.md)
   and the $x/\rho$ of [Chapter 11](../ch11-transformers-psts-hvdc/index.md), Exercise 2.
   *(Pen and paper, then Jupyter: pandapower; Octave for (a)–(b))* See Glover & Sarma [§3.3](book:ps/3.3),
   [Example 3.4](book:ps/ex3.4) and [§3.8](book:ps/3.8).

    **Solution:** [Exercise 6](solutions.md#exercise-6).

7. Voltage stiffness from the short-circuit power, and a capacitor bank. A 110 kV bus is fed by a grid whose
   Thevenin equivalent is a 1.0 pu source behind the impedance given by the short-circuit power
   $S_k'' = 2\,500$ MVA and $X/R = 8$. Use a 100 MVA base.
   (a) Compute the Thevenin impedance in per unit and in ohms.
   (b) A balanced constant-power load of 80 MW + 40 Mvar connects. Find the bus voltage magnitude and angle by
   iterating $V = 1 - z_\text{th}(S/V)^*$, and compare the drop with $rP + xQ$ in per unit.
   (c) Add a three-phase capacitor bank rated 40 Mvar at 110 kV, 50 Hz. Compute its capacitance per phase
   connected in Y and in Δ, the new bus voltage (model the bank as a constant susceptance) and the Mvar it
   actually delivers.
   (d) Repeat (b)–(c) for a weak bus with $S_k'' = 500$ MVA and compare the voltage rise with $Q/S_k''$. When
   a station is split into two halves, what happens to $S_k''$ at each half, and to the voltage change that
   switching the same bank causes there?
   *(Pen and paper, then Jupyter: NumPy or Octave)* See Alexander & Sadiku [§12.7](book:as/12.7),
   [§11.8](book:as/11.8) and [§10.6](book:as/10.6).

    **Solution:** [Exercise 7](solutions.md#exercise-7).

8. An unbalanced load on three wires. A Y-connected load without a neutral wire,
   $Z_a = Z_b = 20\angle 36.87^\circ\ \Omega$ and $Z_c = 40\angle 36.87^\circ\ \Omega$, is supplied by a balanced
   400 V (line-to-line), positive-sequence source; take the phase voltage of phase $a$ at $0^\circ$.
   (a) Compute the voltage of the load's star point with respect to the source neutral (nodal analysis with one
   unknown).
   (b) Compute the three line currents, the voltage across each phase of the load and the total complex power.
   (c) Decompose the line currents into symmetrical components (as in Exercise 5) and give $|I_2|/|I_1|$.
   (d) Connect the neutral and repeat (b); compute the neutral current.
   (e) A balanced per-phase model draws the total complex power of (b). What line current does it give, and by
   how much does it underestimate the largest line current? What does this say about a positive-sequence power
   flow such as ToOp's?
   *(Pen and paper, then Jupyter: NumPy or Octave)* See Alexander & Sadiku [§12.8](book:as/12.8) and
   [Example 12.9](book:as/ex12.9).

    **Solution:** [Exercise 8](solutions.md#exercise-8).

Further practice: Glover & Sarma [Examples 3.3–3.5](book:ps/ex3.3) and
[Example 3.8](book:ps/ex3.8) (per unit across transformer zones), problems 5.1 and 5.8 in
[Ch. 5](book:ps/5) (a short line, per phase), and, at awareness level,
[Examples 8.1–8.3](book:ps/ex8.1) with problems 8.1–8.4 and 8.6 in [Ch. 8](book:ps/8)
(sequence components).

Further practice: Alexander & Sadiku [Examples 12.1–12.8](book:as/ex12.1) with their practice
problems (balanced sources; Y–Y, Y–Δ, Δ–Δ and Δ–Y connections; three-phase power and a capacitor
bank for power-factor correction, [§12.2–12.7](book:as/12.2)) and problems 12.1–12.50 in
[Ch. 12](book:as/12), answers to the odd ones in [App. G](book:as/G); at awareness level,
[Examples 12.9–12.10](book:as/ex12.9) and problems 12.51–12.57 (unbalanced systems,
[§12.8](book:as/12.8)). Several printed answers of this chapter are wrong: Example 12.5 and
Practice problems 12.2, 12.3 and 12.5 give one current angle with the wrong sign (they are 178°,
111.34°, 150° and 173.66°), Practice problem 12.4 gives 281.5 V for 281.0 V, and Example 12.8 has
an addition slip in $I_a$ (204.472 for 204.476 mA) and prints the formula for $C$ without the
square of the voltage; Practice problem 12.8 rounds 15.76 kvar to 15.7, and Example 12.10 computes
its powers from rounded currents (off by a few units in the last digits).
