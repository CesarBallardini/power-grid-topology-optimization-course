# Chapter 7. Electromagnetism refresher

**Weeks:** 1.5 · **Semester:** 2 · **Prerequisites:** none

!!! info "Why it matters for ToOp"

    Voltage, current, resistance, inductance and induction are the vocabulary of
    every later chapter; induction explains transformers and phase shifters. The vocabulary shows up directly
    in ToOp's code: branch limits are current ratings in amperes that are converted to power
    (`dc_solver/preprocess/powsybl/powsybl_helpers.py`, see
    [Chapter 10](../ch10-three-phase-per-unit/index.md)), and the cascade relay model computes an impedance as voltage
    over current, Ohm's law in its complex form
    (`contingency/pandapower/cascade/detection/switch_preparation.py`).

## Topics

- Charge, electric field, potential; current and resistance; Ohm's law $V = RI$; power $P = VI = RI^2$;
  resistance of a conductor $R = \rho L / A$.
- Capacitance; magnetic fields and forces; Faraday's law $e = -\,d\Phi/dt$; inductance; energy in fields,
  $\tfrac12 L I^2$ and $\tfrac12 C V^2$.
- AC generation by induction; sinusoids, peak and RMS values (used in [Chapter 9](../ch09-ac-steady-state/index.md)).

## Learning outcomes

- Compute the resistance and Joule losses of a transmission conductor and explain why power is transmitted at
  high voltage.
- Derive the sinusoidal EMF of a coil rotating in a uniform field from Faraday's law and compute its peak and
  RMS values.
- Compute the energy stored in an inductor and a capacitor and state which physical quantity cannot jump in
  each.

## Resources

- Courses and videos:
  - MIT OCW 8.02 *Physics II: Electricity and Magnetism* (Dourmashkin, Rajagopal et al., Spring 2019)
    <https://ocw.mit.edu/courses/8-02-physics-ii-electricity-and-magnetism-spring-2019/>. The page leads to three
    free MITx modules with lecture videos on the Open Learning Library: 8.02.1x (fields, potential, capacitors),
    8.02.2x (DC circuits, magnetic fields and forces) and 8.02.3x (Faraday's law, inductors in DC and AC
    circuits). The Spring 2007 version
    <https://ocw.mit.edu/courses/8-02-physics-ii-electricity-and-magnetism-spring-2007/> has notes, no videos.
  - Open Yale Courses PHYS 201 *Fundamentals of Physics II* (Shankar) <https://oyc.yale.edu/physics/phys-201>.
    Lectures 5–13 cover this chapter: potential, capacitors, resistance, circuits and magnetism, Ampère's law,
    Lenz's and Faraday's laws, and LCR circuits with DC and AC voltage.
- Free text: OpenStax *University Physics Vol. 2*, Ch. 7–10 (potential, capacitance, current, DC circuits)
  and Ch. 13–15 (induction, inductance, AC circuits): <https://openstax.org/details/books/university-physics-volume-2>.
- Textbooks:
  - Young & Freedman, *Sears & Zemansky's University Physics* (2 syllabi), Ch. 21–31. 14th ed. **BORROW**
    [`searszemanskysun0000youn`](https://archive.org/details/searszemanskysun0000youn).
    ES: *Física universitaria* (Pearson, 13th ed. 2014).
  - Serway & Jewett, *Physics for Scientists and Engineers* (2 syllabi). Vol. 2 (2013) **BORROW**
    [`isbn_9781490205649`](https://archive.org/details/isbn_9781490205649).
    ES: *Física para ciencias e ingeniería* (Cengage; 7th ed. cited at U. de Chile).
  - Tipler & Mosca, *Physics for Scientists and Engineers* (2 syllabi). **PRINT-DISABLED**.
    ES: *Física para la ciencia y la tecnología* (Reverté; 6th ed. required at UPC), vol. 2 **USER-UPLOAD (ES)** [`fisica-para-la-ciencia-y-la-tecnologia-tipler-6-edicion-vol-2-a`](https://archive.org/details/fisica-para-la-ciencia-y-la-tecnologia-tipler-6-edicion-vol-2-a).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../ch08-dc-circuits/index.md)): [Ch. 6](book:as/6) capacitors and inductors
    ([§6.2](book:as/6.2), [§6.4](book:as/6.4), energy included) and [§13.2–13.3](book:as/13.2),
    mutual inductance and the energy of coupled coils.
- Documentation and tools: GeoGebra Classic <https://www.geogebra.org/classic>; matplotlib
  <https://matplotlib.org/stable/>.

## Lab

!!! example "Lab: from a rotating coil to RMS values"

    Tools: GeoGebra Classic, then Jupyter + NumPy + matplotlib; ngspice in the browser to check steps 2–4.

    1. In GeoGebra, create sliders `ω` and `t`, draw a unit vector at angle `ω t` (the coil normal) and the point
       `(t, cos(ω t))` with trace on. The flux through a flat coil of area $A$ in a uniform field $B$ is
       $\Phi = BA\cos\omega t$; add the point `(t, ω sin(ω t))` for the normalized EMF and observe the 90° shift
       between flux and EMF.
    2. In a notebook, for a coil with $N = 100$ turns, $A = 0.01\ \text{m}^2$, $B = 0.5$ T at 50 Hz, sample one
       period, compute $\Phi(t)$ and $e(t) = -N\, d\Phi/dt$ with `np.gradient`, and compare with the analytic
       $e(t) = NBA\omega \sin\omega t$. Plot both with matplotlib.
    3. Compute the RMS of the sampled EMF as `np.sqrt(np.mean(e**2))` over whole periods and compare with
       $E_{\text{peak}}/\sqrt{2}$. Repeat for a signal with a 150 Hz component added and check that the squares of
       the component RMS values add.
    4. Plot the instantaneous power $p(t) = e(t)^2 / R$ into a resistor and show that its mean equals
       $E_{\text{RMS}}^2/R$: this is why RMS values are used for AC power.

    A circuit simulator can check steps 2–4. In the SPICE netlist below, Faraday's law is an inductor: a 1 H
    inductor carrying a current $i(t)$ has the flux linkage $1\ \text{H} \times i(t)$, and its voltage is the rate
    of change of that linkage. Driven with $i(t) = 0.5 \cos\omega t$ A, numerically the coil's flux linkage
    $NBA\cos\omega t$ in Wb-turns, it shows the EMF $NBA\omega\sin\omega t$, differentiated by the simulator as
    `np.gradient` does in step 2. The netlist simulates one period, and its `.meas` lines give the RMS of the EMF,
    111.072 V, and the mean power into 100 Ω, 123.37 W. Change the 150 Hz source's amplitude from 0 to 40 for
    step 3: its RMS is 28.2843 V, the total 114.617 V, and $\sqrt{111.072^2 + 28.2843^2} = 114.617$.

    --8<-- "includes/spice-tip.md"

    ```spice
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coil_emf.cir"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch07-electromagnetism/src){ target="_blank" } to see or download all the files of this chapter.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in [examples.ipynb](src/examples.ipynb).

1. An aluminium conductor ($\rho \approx 2.82\cdot10^{-8}\ \Omega\,\text{m}$) is 100 km long with a
   500 mm² cross-section. Compute its resistance and the Joule losses at 1 000 A. *(Pen and paper)*
   *Answer:* $5.64\ \Omega$; $5.64$ MW.

    **Solution:** [Exercise 1](solutions.md#exercise-1).
2. A two-conductor line made of the conductor of Exercise 1 delivers 200 MW. Compare the current and the
   losses at 200 kV and at 400 kV, and state the scaling law. *(Pen and paper)* *Answer:* 1 000 A and
   11.3 MW vs 500 A and 2.8 MW; losses scale as $1/V^2$.

    **Solution:** [Exercise 2](solutions.md#exercise-2).
3. For the coil of the lab, compute the peak and RMS EMF by hand. *(Pen and paper)* *Answer:* $157.1$ V and
   $111.1$ V.

    **Solution:** [Exercise 3](solutions.md#exercise-3).
4. Compute the energy stored in a 1 H inductor carrying 1 000 A and in a 1 µF capacitor at 230.9 kV. Explain
   why the current through an inductor and the voltage across a capacitor cannot change instantaneously.
   *(Pen and paper)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).
5. Sample $v(t) = 325 \sin(2\pi 50 t)$ and verify numerically that its RMS is about 230 V. Over a window that
   is an integer number of periods, how many samples per period does the discrete RMS need to be exact? Over
   a window that is *not* an integer number of periods (say 1.4, 10.4 or 40.4 periods), show that adding samples
   does not reduce the error, and work out how long the window must be for 0.1 % accuracy, or how a power
   meter avoids the question by synchronising the window to whole periods. One would expect denser sampling to
   help; it does not, because the error is a window effect, the extra fraction of a period in the mean of
   $\sin^2$, which the sampling density cannot remove. *(Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).
6. Two coils have $L_1 = 40$ mH, $L_2 = 90$ mH and mutual inductance $M = 54$ mH. (a) Compute the coupling
   coefficient $k$. (b) Compute the inductance of the two in series, aiding and opposing, and explain how these
   two measurements give $M$ and the dots of an unmarked pair. (c) Compute the stored energy for $i_1 = 10$ A and
   $i_2 = 4$ A, both entering the dotted terminals, and again with $i_2$ reversed. (d) Keep $i_1 = 10$ A, plot the
   energy against $i_2$, and find the $i_2$ that minimises it and that minimum. Repeat with $M = 70$ mH: why does
   the result show that such a pair of coils cannot exist, and what bound on $M$ follows? (e) At 50 Hz, compute
   the reactance of coil 1 alone and the reactance seen from coil 1 with coil 2 short-circuited,
   $\omega(L_1 - M^2/L_2)$. What is left of it as $k \to 1$? It is the seed of a transformer's series reactance
   in [Chapter 11](../ch11-transformers-psts-hvdc/index.md). You can check (b) and (e) by simulating the coils in
   your browser (see the solution). See Alexander & Sadiku [§13.2](book:as/13.2) and
   [§13.3](book:as/13.3). *(Pen and paper, then Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 6](solutions.md#exercise-6).

Further practice: Alexander & Sadiku [Examples 6.1–6.12](book:as/ex6.1) with their practice
problems (current, voltage and stored energy of capacitors and inductors, and their series and
parallel combinations, [§6.2–6.5](book:as/6.2)) and problems 6.1–6.66 in [Ch. 6](book:as/6);
[Examples 13.1–13.3](book:as/ex13.1) with their practice problems (mutual inductance, the dot
convention and the energy of coupled coils, [§13.2–13.3](book:as/13.2)) and problems 13.1–13.27 in
[Ch. 13](book:as/13). Answers to the odd problems are in [App. G](book:as/G). Practice problem 6.9's 320 J is
the energy received between 0 and 4 s (the energy stored at 4 s is 324 J); Practice problem 6.12 c) lists its
three answers in another order than it asks for them; Practice problem 13.3 prints 9.85 J for 9.81 J, and
Practice problems 13.1–13.2 round their angles (−90° for −89.43°).
