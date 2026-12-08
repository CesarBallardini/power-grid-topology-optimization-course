# Chapter 9. AC steady state and complex power

**Weeks:** 2.5 · **Semester:** 2 · **Prerequisites:** [Chapter 1](../../part-1-math/ch01-complex-numbers/index.md), [Chapter 8](../ch08-dc-circuits/index.md)

!!! info "Why it matters for ToOp"

    AC validation reports active and reactive power, current magnitude, voltage
    magnitude and angle per element (`interfaces/` loadflow result schemas). DC limits are derived from current
    ratings assuming a power factor of 1 (`dc_power_factor` in `grid_helpers/powsybl/loadflow_parameters.py`).
    The DC model that ToOp optimizes on is the small-angle, flat-voltage limit of the transfer formula
    $P = V_1 V_2 \sin\delta / X$ derived in this chapter.

## Topics

- Sinusoids, RMS values, phasors; impedance and admittance.
- Nodal analysis with complex admittances (revisits [Chapter 8](../ch08-dc-circuits/index.md) with $Y$ instead of $G$).
- Instantaneous, active, reactive and apparent power; complex power $S = V I^* = P + jQ$; power factor and its
  correction.
- Power transfer between two AC sources through a reactance,
  $P = \dfrac{V_1 V_2}{X}\sin\delta$ (the seed of DC power flow in
  [Chapter 16](../../part-3-power-systems/ch16-dc-power-flow/index.md)).

## Learning outcomes

- Solve single-phase AC circuits with phasors and compute $P$, $Q$, $S$ and the power factor.
- Derive $P$ and $Q$ transferred through a lossless reactance and plot the $P$–$\delta$ curve.
- Quantify the error of the linearization $P \approx \delta / X$ (per unit) as a function of $\delta$.

## Resources

- Courses and videos:
  - Coursera *Linear Circuits 2: AC Analysis* (Georgia Tech, Ferri; paid, with a free trial; no free audit shown)
    <https://www.coursera.org/learn/linear-circuits-ac-analysis>. Module 1 (phasors, impedance, AC circuit
    analysis) and Module 4 (RMS values, power factor, power triangles, AC power transfer).
  - MIT OCW 6.002 *Circuits and Electronics* (Agarwal, Spring 2007), Lecture 16 "Sinusoidal Steady State" and
    Lecture 17 "The Impedance Model"
    <https://ocw.mit.edu/courses/6-002-circuits-and-electronics-spring-2007/video_galleries/video-lectures/>.
  - NPTEL *Network Analysis* (IIT Kharagpur, Bhattacharya) <https://nptel.ac.in/courses/108105159>.
    Lectures 26–33: phasor analysis, active and reactive power, complex power, and mesh and nodal analysis of
    AC circuits.
  - MIT OCW 6.061 *Introduction to Electric Power Systems* (Kirtley, Spring 2011), notes Ch. 1–2 (network
    theory, AC power flow in linear networks; notes, no videos), FREE
    <https://ocw.mit.edu/courses/6-061-introduction-to-electric-power-systems-spring-2011/pages/readings/>.
- Free texts: Kuphaldt Vol. II AC <https://www.ibiblio.org/kuphaldt/electricCircuits/AC/>; Ulaby et al. (open
  access).
- Textbooks:
  - The sinusoidal steady-state and AC power chapters of the circuit books in [Chapter 8](../ch08-dc-circuits/index.md).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../ch08-dc-circuits/index.md)): [Ch. 9](book:as/9) sinusoids and phasors,
    [Ch. 10](book:as/10) sinusoidal steady-state analysis, [Ch. 11](book:as/11) AC power
    ([§11.6](book:as/11.6) complex power, [§11.7](book:as/11.7) its conservation,
    [§11.8](book:as/11.8) power-factor correction).
  - Glover & Sarma, *Sistemas de potencia: análisis y diseño* (ES, 3rd ed.; editions and access in
    [Chapter 14](../../part-3-power-systems/ch14-component-models/index.md)), [Ch. 2](book:ps/2):
    [§2.1](book:ps/2.1) phasors, [§2.2](book:ps/2.2) instantaneous power, [§2.3](book:ps/2.3) complex power,
    [§2.4](book:ps/2.4) network equations (nodal analysis in matrix form).
- Documentation and tools: GeoGebra Classic <https://www.geogebra.org/classic> and the "Complex Numbers"
  manual page <https://geogebra.github.io/docs/manual/en/Complex_Numbers/>; GNU Octave "Complex Arithmetic"
  <https://docs.octave.org/latest/Complex-Arithmetic.html>.

## Worked example

Bus 1 has voltage $V_1\angle\delta$, bus 2 has $V_2\angle 0$, and they are joined by a lossless reactance $jX$.
The current from 1 to 2 is $I = (V_1 e^{j\delta} - V_2)/(jX)$, and the complex power leaving bus 1 is

$$
S_{12} = V_1 e^{j\delta}\, I^* = \frac{V_1^2 - V_1 V_2 e^{j\delta}}{-jX}
= \underbrace{\frac{V_1 V_2}{X}\sin\delta}_{P_{12}} + j\,\underbrace{\frac{V_1^2 - V_1 V_2\cos\delta}{X}}_{Q_{12}} .
$$

Active power follows the angle difference; reactive power follows mainly the magnitude difference. With
$V_1 = V_2 = 1$ per unit and small $\delta$ (in radians), $\sin\delta \approx \delta$ gives the DC approximation

$$
P_{12} \approx \frac{\delta}{X}.
$$

## Lab

!!! example "Lab: the P–δ curve and the DC approximation"

    Tools: GeoGebra Classic, then Jupyter + NumPy + pandas + matplotlib.

    1. In GeoGebra, enter `p(x) = V_1 V_2 sin(x) / X_L` and accept the automatic sliders for `V_1`, `V_2` and
       `X_L` (or create them with the Slider tool); add `q(x) = x / X_L` for the linearization. Move the
       sliders and note the maximum transferable power and the angle where it occurs.
    2. Phasor diagram: points `U_1 = V_1 (cos(d) + i sin(d))` and `U_2 = V_2 + 0i` with a slider `d`, the
       difference `U_1 - U_2` and the current `I_L = (U_1 - U_2) / (X_L i)`. Check that `I_L` is perpendicular to
       `U_1 - U_2` and watch how its angle relative to `U_1` changes with `d`.
    3. In a notebook, tabulate with pandas, for $\delta = 0^\circ, 5^\circ, \dots, 90^\circ$ and $V_1 = V_2 = 1$ pu,
       $X = 0.1$ pu: the exact $P$, the DC estimate $\delta/X$ and the relative error. Plot the error with
       matplotlib. *Check:* about 0.5% at $10^\circ$, 4.7% at $30^\circ$ and 21% at $60^\circ$.
    4. Repeat with $V_1 = 1.05$ and $V_2 = 0.95$ pu and separate the error caused by the angle linearization from
       the error caused by assuming flat voltage magnitudes.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in
[examples.ipynb](src/examples.ipynb).

1. A series RL load, $R = 10\ \Omega$ and $L = 50$ mH, is fed by 230 V at 50 Hz. Compute $Z$, $I$, $S$ and the power
   factor, then the capacitance in parallel that raises the power factor to 0.95. *(Pen and paper, check in
   Octave)* *Answer:* $Z = 10 + j15.71\ \Omega$, $|I| = 12.35$ A, $S = 1526 + j2396$ VA, $\text{pf} = 0.537$,
   $C \approx 114\ \mu\text{F}$.

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. Rotating phasors: in GeoGebra, animate `u = V_m (cos(ω t + φ) + i sin(ω t + φ))` with sliders and trace
   `(t, x(u))`. Show that the phasor $V_m e^{j\varphi}$ is the value of the rotating vector at $t = 0$. *(GeoGebra)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. Sample $v(t) = \sqrt{2}\, V \cos\omega t$ and $i(t) = \sqrt{2}\, I \cos(\omega t - \varphi)$, compute
   $p(t) = v(t)\,i(t)$, and verify numerically that its mean is $P = VI\cos\varphi$ and its oscillation
   amplitude is $S = VI$. *(Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. From the worked example, show that for $\delta = 0$ reactive power flows from the bus with the higher voltage
   magnitude, and explain why the DC approximation ignores $Q$ altogether. *(Pen and paper)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Solve a three-node AC circuit (two sources, an RL branch, an RC branch) with complex nodal analysis,
   `Y \ I` in Octave or `np.linalg.solve` in NumPy, and verify that the sum of complex powers injected equals
   the sum absorbed. *(Octave or Jupyter: NumPy)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. A branch limit is a current $I_{\max}$. If the DC model converts it to $P_{\max} = V I_{\max}$ (power factor 1,
   as with ToOp's `dc_power_factor=1.0`) but the branch operates at power factor 0.95, by how much does the DC
   limit overestimate the admissible active power? *(Pen and paper)* *Answer:* about 5.3%.

    **Solution:** [Exercise 6](solutions.md#exercise-6).

7. A single-phase 11 kV, 50 Hz feeder with $Z = 1.5 + j3\ \Omega$ supplies a 1.2 MW load whose voltage is held at
   11 kV. (a) For power factors 0.70, 0.85, 0.95 and 1.0 lagging, compute the load's $Q$, the current, the active
   and reactive losses in the feeder, the sending-end voltage magnitude and the sending-end complex power $S_s$,
   and check each time that $S_s = S_\text{load} + |I|^2 Z$. (b) Show that at fixed $P$ the losses scale as
   $1/\text{pf}^2$, and check it on your results. (c) Compare the drop $|V_s| - |V_r|$ with the approximation
   $(RP + XQ)/V_r$. (d) Size the capacitor at the load end that raises the power factor from 0.70 to 0.95, and
   give the losses it saves. *(Pen and paper, then Jupyter: NumPy + pandas, or Octave)* See Alexander & Sadiku
   [§11.6](book:as/11.6), [§11.7](book:as/11.7), [Example 11.13](book:as/ex11.13) and [§11.8](book:as/11.8).

    **Solution:** [Exercise 7](solutions.md#exercise-7).

8. Two sources, $E_1 = 230\angle 0^\circ$ V behind $Z_1 = 0.5 + j2\ \Omega$ and $E_2 = 225\angle -10^\circ$ V
   behind $Z_2 = 0.8 + j2.5\ \Omega$, feed a common node loaded by $Z_L = 10 + j4\ \Omega$. (a) Compute the load
   current with each source alone and with both, and check superposition. (b) Compute the load's average power
   with each source alone, add the two, and compare with the power when both sources act; find the missing term.
   (c) Compute the current through $Z_1$ with each source alone and with both, and compare its magnitude with the
   sum of the partial magnitudes. Why can a current limit not be checked on partial flows? (d) Now let $E_2$ run
   at 150 Hz (same magnitude, every reactance three times larger for it): compute the load power from each
   source, and check by sampling $i_L(t)$ over 20 ms that the powers now add. *(Pen and paper for (a)–(b), then
   Jupyter: NumPy, or Octave)* See Alexander & Sadiku [§10.4](book:as/10.4), [Example 10.5](book:as/ex10.5) and
   [§11.2](book:as/11.2).

    **Solution:** [Exercise 8](solutions.md#exercise-8).

Further practice: Alexander & Sadiku [Examples 9.8–9.12](book:as/ex9.8) (phasor relations of R, L
and C, impedance and admittance and their combinations, [§9.4–9.7](book:as/9.4));
[Examples 10.1–10.10](book:as/ex10.1) (nodal and mesh analysis, superposition, source
transformation, Thevenin and Norton with phasors, [§10.2–10.6](book:as/10.2));
[Examples 11.1–11.15](book:as/ex11.1) (instantaneous and average power, maximum average power
transfer, RMS values, power factor, complex power, its conservation and power-factor correction,
[§11.2–11.8](book:as/11.2)); each with its practice problem; problems 9.35–9.73 in
[Ch. 9](book:as/9), 10.1–10.68 in [Ch. 10](book:as/10) and 11.1–11.75 in [Ch. 11](book:as/11),
answers to the odd ones in [App. G](book:as/G); optionally [Examples 11.17–11.18](book:as/ex11.17), electricity
bills with a demand charge and a power-factor penalty. Example 10.6 prints the phase of $v_3$ as
$-80^\circ$ (it is $-77.9^\circ$, so $v_o$ leads by $12^\circ$, not $10^\circ$); Examples 9.12,
10.1, 10.4, 11.1 and 11.14 and Practice problems 10.1, 10.2, 10.6, 10.9, 11.6 and 11.14 differ
from the exact values in the last printed digit.

Further reading: Glover & Sarma [§6.7](book:ps/6.7) applies this chapter's $P$–$\delta$ and
$Q$–$|V|$ relations to a generator behind its reactance: the prime mover sets $P$, the
excitation sets $Q$.
