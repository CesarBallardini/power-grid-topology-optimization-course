# Chapter 1. Complex numbers and phasor arithmetic

**Weeks:** 1 · **Semester:** 1 · **Prerequisites:** none

!!! info "Why it matters for ToOp"

    AC power flow validation works with voltages $V = |V|e^{j\theta}$, complex power $S = V I^*$ and admittances
    $Y = G + jB$. The distance protection model converts P and Q to an impedance angle with `np.arctan2`
    (`contingency/pandapower/cascade/detection/switch_preparation.py`), and the voltage-angle-difference results
    compute transformer phase shifts from tap position, tap step and step angle with `atan2`
    (`contingency/pandapower/pandapower_helpers/results/va_diff_results.py`). Both are complex-number arguments
    in disguise.

## Topics

- Algebra of complex numbers, conjugate, modulus.
- Polar and exponential form; Euler's formula $e^{j\theta} = \cos\theta + j\sin\theta$; `atan2` and quadrants.
- Multiplication and division as rotation and scaling; roots of unity (preview of three-phase, revisited in
  [Chapter 10](../../part-2-circuits/ch10-three-phase-per-unit/index.md) as the operator $a = e^{j2\pi/3}$).
- Rotating phasors $V e^{j\omega t}$ and their projection on the real axis (used in
  [Chapter 9](../../part-2-circuits/ch09-ac-steady-state/index.md)).

## Learning outcomes

- Convert fluently between rectangular and polar forms and compute products, quotients and powers.
- Explain why a phase shift is a multiplication by $e^{j\theta}$ and show it in GeoGebra.
- Use `atan2` to recover an angle in any quadrant and explain when $\arctan(y/x)$ gives the wrong answer.
- Compute complex power $S = V I^*$ for a simple load and check that $|S| = \sqrt{P^2 + Q^2}$.

## Resources

- Courses and videos:
  - Brunton (University of Washington), *Engineering Math: Crash Course in Complex Analysis*
    <https://www.youtube.com/playlist?list=PLMrJAkhIeNNQBRslPb7I0yTnES981R8Cg>. L01 (complex arithmetic, Euler's
    formula, polar coordinates), L02 (Euler's formula) and L05 (roots of unity) cover this chapter; L06 onward
    (analytic functions, contour integrals, residues) goes beyond what the course uses.
  - MIT OCW 18.03 *Differential Equations*, Lecture 6 "Complex Numbers and Complex Exponentials" (Mattuck)
    <https://ocw.mit.edu/courses/18-03-differential-equations-spring-2010/resources/lecture-6-complex-numbers-and-complex-exponentials/>:
    complex exponentials as a tool for sinusoidal inputs, the road to the phasors of
    [Chapter 9](../../part-2-circuits/ch09-ac-steady-state/index.md).
  - MIT OCW 18.04 *Complex Variables with Applications*, Topic 1 notes (no videos)
    <https://ocw.mit.edu/courses/18-04-complex-variables-with-applications-spring-2018/>.
  - Full complex analysis courses in video, for students who want more: Coursera *Introduction to Complex
    Analysis* (Wesleyan, Bonfert-Taylor; paid, with a free trial; no free audit shown) <https://www.coursera.org/learn/complex-analysis>;
    NPTEL *Complex Analysis* (IIT Guwahati, Sree Krishna) <https://nptel.ac.in/courses/111103070>.
  - Refresher, precalculus level: Khan Academy complex numbers
    <https://www.khanacademy.org/math/algebra2/x2ec2f6f830c9fb89:complex>; Welch Labs, "Imaginary Numbers Are
    Real" <https://www.youtube.com/playlist?list=PLiaHhY2iBX9g6KIvZ_703G3KJXapKkNaF>.
- Free texts: OpenStax *Precalculus 2e* §8.5
  (<https://openstax.org/books/precalculus-2e/pages/8-5-polar-form-of-complex-numbers>); Beck, Marchesi,
  Pixton & Sabalka, *A First Course in Complex Analysis*, Ch. 1 (FREE, <https://matthbeck.github.io/complex.html>).
- Textbooks:
  - Brown & Churchill, *Complex Variables and Applications* (4 syllabi), Ch. 1. 8th ed. 2008 **BORROW**
    [`complexvariables0000jame`](https://archive.org/details/complexvariables0000jame).
    ES: *Variable compleja y aplicaciones* (McGraw-Hill Interamericana, 7th ed. 2004).
  - Spiegel, *Schaum's Outline of Complex Variables*, Ch. 1. 1964 **BORROW**
    [`schaumsoutlineof0000spie_b4h6`](https://archive.org/details/schaumsoutlineof0000spie_b4h6).
    ES: *Variable compleja* (Schaum, McGraw-Hill).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../../part-2-circuits/ch08-dc-circuits/index.md)), [App. B](book:as/B) complex
    numbers ([§B.2](book:as/B.2) operations, [§B.3](book:as/B.3) Euler's formula) and [§9.3](book:as/9.3) phasors.
- Documentation and tools:
  - GeoGebra Classic (free, runs in the browser): <https://www.geogebra.org/classic>; manual page
    "Complex Numbers" (`abs`, `arg`, `conjugate`): <https://geogebra.github.io/docs/manual/en/Complex_Numbers/>.
  - Python `cmath` module: <https://docs.python.org/3/library/cmath.html>.
  - Real Python, "Simplify Complex Numbers With Python" (Zaczyński, free tutorial)
    <https://realpython.com/python-complex-numbers/>: the `complex` type, rectangular and polar forms, and
    `cmath`, with downloadable code.
  - Real Python video course *Exploring the Python math Module* (Aguilar, 21 lessons; **Real Python subscribers
    only**) <https://realpython.com/courses/exploring-python-math-module/>. For this chapter, watch "The cmath
    Module vs the math Module" and "NumPy vs math".
  - GNU Octave, "Complex Arithmetic" (`abs`, `angle`, `conj`): <https://docs.octave.org/latest/Complex-Arithmetic.html>.
  - Worked examples in Octave (written, free):
    - Smith (Stanford CCRMA), *Mathematics of the DFT*, "Complex Numbers in Matlab and Octave": `abs`, `angle`,
      `conj` and `exp(j*theta)` with worked output <https://ccrma.stanford.edu/~jos/st/Complex_Numbers_Matlab_Octave.html>;
      mirror <https://www.dsprelated.com/dspbooks/mdft/Complex_Numbers_Matlab_Octave.html>.
    - Duke Calculus Consortium, MATLAB Tutor, part 14: a worksheet with `real`, `imag`, `abs`, `conj` and how
      `angle` behaves across its range <https://sites.math.duke.edu/education/ccp/materials/engin/mlabtutor/mlabtut14.html>.
      It is written for MATLAB, not Octave; these commands are the same in both.
  - Video course on Octave in general: EPFLx *MATLAB and Octave for Beginners* (EPFL; free to audit, no
    certificate; beginner level, about 5 hours; matrices, plots and functions)
    <https://www.edx.org/learn/matlab/ecole-polytechnique-federale-de-lausanne-matlab-and-octave-for-beginners>.
    Issue: I could not read its syllabus, so complex numbers are not confirmed to be covered.
  - Coursera Octave courses by EDUCBA (a training company, not a university; paid, with a free trial; no free
    audit shown; beginner level):
    - *Octave Programming: Analyze, Apply & Implement* (3 modules, about 9 hours)
      <https://www.coursera.org/learn/octave-programming-analyze-apply-implement>. Its syllabus has a 2-minute
      lecture "Operations on Complex Variables", so complex numbers get only a brief mention.
    - *GNU Octave: Apply, Implement & Design Functions*
      <https://www.coursera.org/learn/gnu-octave-apply-implement-design-functions>. Issue: I saw no
      complex-number content on its page.

## Worked example

A load $Z = 40 + j30\ \Omega$ is fed by $V = 230\angle 0^\circ$ V. Then $|Z| = 50\ \Omega$, $\angle Z = 36.87^\circ$
and

$$
I = \frac{V}{Z} = 4.6\angle -36.87^\circ\ \text{A} = 3.68 - j2.76\ \text{A},
\qquad
S = V I^* = 1058\angle 36.87^\circ\ \text{VA} = 846.4 + j634.8\ \text{VA}.
$$

The current lags the voltage by the impedance angle, and $P = 846.4$ W, $Q = 634.8$ var. The Python (no libraries)
and Octave tabs below compute these numbers.

A circuit simulator does the same complex arithmetic. The SPICE netlist builds the load from parts: a 40 Ω
resistor and, since an inductor's reactance is $X = \omega L$
([Chapter 9](../../part-2-circuits/ch09-ac-steady-state/index.md)), an inductor $L = 30 / (2\pi \cdot 50) = 95.49$ mH, fed at 50 Hz. Its
`i(vi)` is the current $I = 3.68 - j2.76$ A $= 4.6\angle -36.87^\circ$ A. Edit the parts and watch the angle
move: with R1 at 30 Ω the current lags by $45^\circ$; with L1 at `1e-12` it is in phase with $V$; with the
capacitor of the same 30 Ω given in the comments it leads by $36.87^\circ$.

--8<-- "includes/spice-tip.md"

=== "SPICE"

    ```spice
    --8<-- "docs/part-1-math/ch01-complex-numbers/src/phasor_power.cir"
    ```

=== "Python"

    ```python title="phasor_power.py"
    --8<-- "docs/part-1-math/ch01-complex-numbers/src/phasor_power.py"
    ```

=== "Octave"

    ```octave title="phasor_power.m"
    --8<-- "docs/part-1-math/ch01-complex-numbers/src/phasor_power.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch01-complex-numbers/src){ target="_blank" } to see or download all the files of this chapter.

## Lab

!!! example "Lab: rotations in the complex plane"

    Tools: GeoGebra Classic, then a Jupyter notebook with plain Python (`cmath`) or Octave. No NumPy is needed
    yet; [Chapter 30](../../part-5-computing/ch30-scientific-python/index.md) starts in parallel.

    1. In GeoGebra, enter `z = 3 + 4i` and a slider `θ = Slider(0°, 360°, 1°)`. Define
       `w = z * (cos(θ) + i sin(θ))`. Move the slider and record `abs(z)`, `abs(w)`, `arg(z)` and `arg(w)`:
       the modulus stays at 5 and the argument grows by θ.
    2. Add `u = 1 + 0.5i` and `p = z * u`. Check that `abs(p) = abs(z) abs(u)` and `arg(p) = arg(z) + arg(u)`
       (modulo 360°). Explain in one sentence why multiplication is "rotate and scale".
    3. Draw the three cube roots of unity with `Sequence(cos(k 120°) + i sin(k 120°), k, 0, 2)` and check that
       their sum is 0. This is the balanced three-phase set of
       [Chapter 10](../../part-2-circuits/ch10-three-phase-per-unit/index.md).
    4. In the notebook (or Octave), repeat the worked example for $Z = R + jX$ with three loads of your choice
       (inductive, capacitive, purely resistive). For each, verify `S = V * conj(I)` and compare `abs(S)` with
       `sqrt(P**2 + Q**2)`. State the sign of Q for each load.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in [examples.ipynb](src/examples.ipynb).

1. By hand, compute $\dfrac{(3 + 4j)(1 - j)}{2j}$ in rectangular and polar form. *Answer:* $0.5 - j3.5 =
   3.536\angle -81.87^\circ$.

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. For $z = -1 - j$, compare $\arctan(y/x)$ with `atan2(y, x)`. Which one gives the argument of $z$, and why?
   *(Jupyter: `math.atan`, `math.atan2`)* *Hint:* one returns $45^\circ$, the other $-135^\circ$.

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. Show that $1 + a + a^2 = 0$ for $a = e^{j2\pi/3}$, first geometrically in GeoGebra (vector sum of the three
   arrows), then algebraically. *(GeoGebra)*

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. A transformer adds a voltage $\Delta u = V_n \cdot n \cdot s/100$ at step angle $\varphi$ to its nominal
   voltage $V_n$, where $n$ is the number of tap steps from neutral and $s$ the step in percent. Show that the
   resulting phase shift is $\arg\left(1 + \frac{\Delta u}{V_n} e^{j\varphi}\right) = \operatorname{atan2}(\Delta u
   \sin\varphi,\ V_n + \Delta u \cos\varphi)$, the formula in ToOp's
   `contingency/pandapower/pandapower_helpers/results/va_diff_results.py`. Evaluate it for $V_n = 400$ kV,
   $n = 5$, $s = 1\%$ and $\varphi = 90^\circ$ and $60^\circ$. *(Pen and paper, check in Octave or Python)*
   *Answer:* $2.86^\circ$ and $2.42^\circ$.

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Draw a rotating phasor in GeoGebra: sliders `t` and `ω`, point `u = cos(ω t) + i sin(ω t)`, and the point
   `(t, x(u))` with trace on. Which familiar function do you get, and what is the role of $\omega$?
   *(GeoGebra)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. After a busbar split, the two halves of a 400 kV substation have phase-to-neutral voltages
   $V_1 = 1.02\angle 0^\circ$ pu and $V_2 = 0.97\angle -18^\circ$ pu (base $400/\sqrt3$ kV), and the open bus
   coupler between them sees $v_1(t) - v_2(t)$. (a) Compute the phasor $V_1 - V_2$ across the coupler, in per unit
   and in kV. (b) In a notebook, sample $v_1(t) = \sqrt2\,|V_1| \cos(\omega t + \theta_1)$ and
   $v_2(t)$ at 50 Hz over one period, subtract them and compare the RMS value of the difference (the square root of
   the mean of its squared samples) with (a). (c) With $|V_1| = |V_2| = 1$ pu, show that $|V_1 - V_2| =
   2\sin(\Delta\theta/2)$ and tabulate it for $\Delta\theta = 10^\circ, 20^\circ, 30^\circ, 60^\circ$ next to the
   small-angle value $\Delta\theta$ in radians. At which angle is the voltage across the breaker as large as the
   phase voltage itself? (d) ToOp flags an angle difference above $20^\circ$ (`critical_va_diff_degree`,
   [Chapter 20](../../part-3-power-systems/ch20-protection-short-circuit/index.md)). How many kV stand across the
   open breaker at that limit? You can check (a), (b) and (d) by simulating the circuit in your browser (see the
   solution). *(Pen and paper, Jupyter: NumPy, or Octave; GeoGebra for the phasor diagram)* See
   Alexander & Sadiku [§9.3](book:as/9.3), [Example 9.6](book:as/ex9.6) and [§B.2](book:as/B.2).

    **Solution:** [Exercise 6](solutions.md#exercise-6).

Further practice: Glover & Sarma problems 8.1–8.2 in [Ch. 8](book:ps/8), powers and sums of the
operator $a$ ([§8.1](book:ps/8.1)).

Further practice: Alexander & Sadiku [Examples B.1–B.5](book:as/exB.1) with
[Practice problems B.1–B.5](book:as/ppB.1) (rectangular, polar and exponential forms, powers and
roots, [App. B](book:as/B)), and [Examples 9.3–9.6](book:as/ex9.3) with
[Practice problems 9.3–9.6](book:as/pp9.3) (from sinusoids to phasors and back, and the sum of two
sinusoids, [§9.3](book:as/9.3)); problems 9.1–9.27 in [Ch. 9](book:as/9), answers to the odd ones
in [App. G](book:as/G). The printed answer of Practice problem B.3 c) has two digits transposed: the real part
is 6.045, not 6.054.
