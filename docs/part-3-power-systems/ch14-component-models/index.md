# Chapter 14. Network component models and network matrices

**Weeks:** 2 · **Semester:** 3 · **Prerequisites:** [Chapter 11](../../part-2-circuits/ch11-transformers-psts-hvdc/index.md), [Chapter 12](../ch12-power-grid-operation/index.md)

!!! info "Why it matters for ToOp"

    The two backends turn grid elements into branch susceptances and injections
    (`dc_solver/preprocess/pandapower/pandapower_backend.py`, `dc_solver/preprocess/powsybl/powsybl_backend.py`):
    lines, two- and three-winding transformers, PSTs, Ward and extended Ward equivalents, dangling (boundary)
    lines, tie lines ($x = x_1 + x_2$), HVDC as injections. The matrices built here reappear as
    $B_\text{bus} = A^\top \operatorname{diag}(b)\, A$ in `get_susceptance_matrices`
    (`dc_solver/preprocess/helpers/ptdf.py`), the starting point of every DC computation in ToOp.

## Topics

- Transmission line parameters; short, medium ($\pi$) and long line models.
- Transformer models with off-nominal tap and phase shift in the branch admittance matrix.
- Generators, loads (constant P, constant Z), shunts.
- **Bus admittance matrix $Y_\text{bus}$**: construction by inspection and via the connection matrices
  $C_f, C_t$ (revisits the incidence matrix and Laplacian of
  [Chapter 2](../../part-1-math/ch02-linear-algebra/index.md) and [Chapter 3](../../part-1-math/ch03-graph-theory/index.md) with
  complex weights); sparsity; loss of symmetry with phase shifters.
- Network equivalents: Ward / extended Ward (Kron reduction as a Schur complement), boundary nodes (X-nodes),
  tie lines.
- Tools: MATPOWER in GNU Octave (`loadcase`, `ext2int`, `makeYbus`, `define_constants`); pandapower's internal
  `ppc` and its PYPOWER port of `makeYbus`.

## Learning outcomes

- Build $Y_\text{bus}$ of a small network by inspection and with $C_f^\top Y_f + C_t^\top Y_t + [Y_\text{sh}]$,
  including off-nominal taps and phase shifters.
- Reproduce MATPOWER's `makeYbus` (Octave) or pandapower's `makeYbus` (NumPy) for IEEE 14 to machine
  precision.
- Explain why a phase shifter makes $Y_\text{bus}$ non-symmetric and how a Ward equivalent is a Schur
  complement of $Y_\text{bus}$.

## Resources

- Courses and videos:
  - NPTEL *Power System Analysis* (IIT Kharagpur, A. K. Sinha) <https://nptel.ac.in/courses/108105067>:
    Lectures 7–8 (transmission line modeling, long line), 12 (transformer model) and 15 (load model).
  - NPTEL *Computer Aided Power System Analysis* (IIT Roorkee, Biswarup Das)
    <https://nptel.ac.in/courses/108107127>: Lectures 1–2 (models of generators, lines, transformers with and
    without tap changer, loads) and 3 (building the bus admittance matrix).
  - Overbye, TAMU ECEN 615 *Methods of Electric Power System Analysis*, Fall 2025 (slides, no videos)
    <https://overbye.engr.tamu.edu/ecen-615-fall-2025/lecture-notes/>: Lectures 3 (per unit, $Y_\text{bus}$),
    7 (transformers with off-nominal taps and phase shifts) and 16 (Kron reduction, Ward equivalents).
- Free: MATPOWER User's Manual (branch model) <https://matpower.org/docs/MATPOWER-manual.pdf>; pandapower
  element documentation <https://pandapower.readthedocs.io/>.
- Software: MATPOWER <https://matpower.org/> (source <https://github.com/MATPOWER/matpower>), which runs in GNU
  Octave <https://octave.org/>. The MATPOWER 8.1 manual lists GNU Octave 6.2 or later for all features
  (§2.1); §3.2 describes the branch model and §3.6 the network equations used below.
- Textbooks:
  - Grainger & Stevenson, *Power System Analysis* (12 syllabi, tied as the most cited). 1994 **BORROW**
    [`powersystemanaly0000grai_w3w3`](https://archive.org/details/powersystemanaly0000grai_w3w3).
    ES: *Análisis de sistemas de potencia* (McGraw-Hill, 1996).
  - Glover, Sarma, Overbye & Birchfield, *Power System Analysis and Design* (12 syllabi; 7th ed. 2023
    current). Recent editions **PRINT-DISABLED**; 1st ed. 1987 **BORROW**
    [`powersystemanaly0000glov`](https://archive.org/details/powersystemanaly0000glov).
    ES: *Sistemas de potencia: análisis y diseño* (Thomson, 3rd ed. 2004). In the Spanish 3rd ed.:
    [Ch. 4](book:ps/4) line parameters ([§4.2–4.7](book:ps/4.2) series impedance, [§4.9–4.11](book:ps/4.9)
    shunt admittance, [§4.13](book:ps/4.13) parallel circuits), [§5.1–5.3](book:ps/5.1) short, medium and
    long line models and the π equivalent, [§3.8](book:ps/3.8) off-nominal transformers, and
    [§6.4](book:ps/6.4), which builds $Y_\text{bus}$ from line and transformer data
    ([Example 6.9](book:ps/ex6.9)).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../../part-2-circuits/ch08-dc-circuits/index.md)), [Ch. 19](book:as/19) two-port
    networks: [§19.3](book:as/19.3) admittance parameters (the $Y_\text{br}$ of the worked example
    is one), [§19.5](book:as/19.5) transmission parameters (the $ABCD$ of Exercises 5 and 8),
    [§19.6](book:as/19.6) conversions and [§19.7](book:as/19.7) the cascade connection (Exercise 8);
    [§13.4](book:as/13.4) T equivalents of transformers; [§11.8](book:as/11.8) power-factor
    correction with shunt capacitors.
  - Gómez-Expósito, Conejo & Cañizares (eds.), *Electric Energy Systems: Analysis and Operation* (8 syllabi;
    the European choice). **NOT ON IA**. ES (original): *Análisis y operación de sistemas de energía
    eléctrica* (McGraw-Hill, 2002).
  - Saadat, *Power System Analysis* (4 syllabi; MATLAB-based). **BORROW**
    [`powersystemanaly0000saad`](https://archive.org/details/powersystemanaly0000saad).
  - Kothari & Nagrath, *Modern Power System Analysis* 4th ed. **BORROW**
    [`modernpowersyste0000koth`](https://archive.org/details/modernpowersyste0000koth).
  - Stagg & El-Abiad, *Computer Methods in Power System Analysis* (1968; 3 syllabi), the classic on network
    matrices and load-flow algorithms. **BORROW**
    [`computermethodsi0000glen`](https://archive.org/details/computermethodsi0000glen).

## Worked example

**Branch model.** MATPOWER (and pandapower, which ports it) models every line, transformer and phase shifter
as a $\pi$ section with series admittance $y_s = 1/(r_s + j x_s)$ and total charging susceptance $b_c$, in
series with an ideal transformer of complex ratio $N = \tau e^{j\theta_\text{shift}}$ at the from end:

$$
\begin{bmatrix} i_f \\ i_t \end{bmatrix} =
\underbrace{\begin{bmatrix}
\left(y_s + j\frac{b_c}{2}\right)\frac{1}{\tau^2} & -\,y_s \frac{1}{\tau e^{-j\theta_\text{shift}}} \\
-\,y_s \frac{1}{\tau e^{j\theta_\text{shift}}} & y_s + j\frac{b_c}{2}
\end{bmatrix}}_{Y_\text{br} = \begin{bmatrix} y_{ff} & y_{ft} \\ y_{tf} & y_{tt} \end{bmatrix}}
\begin{bmatrix} v_f \\ v_t \end{bmatrix}.
$$

With $y_{ft} \neq y_{tf}$ whenever $\theta_\text{shift} \neq 0$, a phase shifter breaks the symmetry of
$Y_\text{bus}$.

**Assembly.** Stack the four entries of all $n_l$ branches into vectors $Y_{ff}, Y_{ft}, Y_{tf}, Y_{tt}$ and let
$C_f, C_t \in \{0,1\}^{n_l \times n_b}$ mark the from and to bus of each branch. With $[\cdot]$ the diagonal
matrix of a vector,

$$
Y_f = [Y_{ff}]\,C_f + [Y_{ft}]\,C_t, \qquad
Y_t = [Y_{tf}]\,C_f + [Y_{tt}]\,C_t, \qquad
Y_\text{bus} = C_f^\top Y_f + C_t^\top Y_t + [Y_\text{sh}].
$$

For plain lines ($\tau = 1$, $\theta_\text{shift} = 0$) this reduces to a complex weighted Laplacian of
[Chapter 3](../../part-1-math/ch03-graph-theory/index.md) plus diagonal terms,

$$
Y_\text{bus} = A^\top [y_s]\, A + \left[(C_f + C_t)^\top \tfrac{j b_c}{2}\right] + [Y_\text{sh}],
\qquad A = C_f - C_t .
$$

Dropping resistances, charging and shunts leaves $Y_\text{bus} = -j\,A^\top \operatorname{diag}(1/x)\, A$, whose
imaginary part (up to sign) is the DC matrix $B_\text{bus} = A^\top \operatorname{diag}(b)\, A$, $b = 1/x$, of
[Chapter 16](../ch16-dc-power-flow/index.md).

**Octave + MATPOWER.** Rebuild $Y_\text{bus}$ for IEEE 14 and compare with `makeYbus`:

```octave title="ybus_check.m"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/ybus_check.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

The same construction in NumPy against `pandapower.pypower.makeYbus.makeYbus(baseMVA, bus, branch)` on the
`ppc` of `pandapower.networks.case14()` reproduces pandapower's matrix exactly; note that pandapower stores
`TAP = 1` for lines, while MATPOWER case files use `TAP = 0`.

## Lab

!!! example "Lab: IEEE 14 admittance matrix, two ways"

    Tools: Jupyter + NumPy + pandapower, or Octave + MATPOWER (either path is fine; doing both is better).

    1. Load IEEE 14 (`pandapower.networks.case14()` and run `pandapower.runpp` once to populate `net._ppc`, or
       `loadcase('case14')` in Octave). Build $C_f$, $C_t$, $Y_f$, $Y_t$ and $Y_\text{bus}$ from the branch and
       bus tables as in the worked example.
    2. Compare with `pandapower.pypower.makeYbus.makeYbus` (or MATPOWER's `makeYbus`) and report the largest
       absolute difference.
    3. Plot the sparsity pattern of $Y_\text{bus}$ with `matplotlib.pyplot.spy` (Octave: `spy`). Identify the
       transformer branches from their off-nominal taps and check the symmetry of $Y_\text{bus}$ numerically.
    4. Set a 5° phase shift on one transformer, rebuild, and measure $\lVert Y_\text{bus} - Y_\text{bus}^\top \rVert$.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in [examples.ipynb](src/examples.ipynb).

1. Build $Y_\text{bus}$ by inspection for a three-bus ring with series impedances $j0.1$, $j0.2$, $j0.25$ p.u.
   and charging $b_c = 0.02$ p.u. on each line. Check that every row sums to the bus's total shunt admittance.

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. A transformer with ratio $\tau = 1.05$ and no phase shift connects buses 1 and 2 with $x = 0.1$ p.u. Write its
   $Y_\text{br}$ and draw the equivalent $\pi$ circuit implied by it. Why is the $\pi$ circuit asymmetric?

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. *(Octave + MATPOWER)* For `case14`, compute $B_\text{bus} = A^\top \operatorname{diag}(1/x)\, A$ ignoring taps and
   compare it with the first output of `makeBdc(mpc)`. Explain every entry that differs.

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. *(Jupyter: NumPy)* Kron reduction: partition the buses of IEEE 14 into kept and eliminated sets, compute the
   Ward-type equivalent $Y_{kk} - Y_{ke} Y_{ee}^{-1} Y_{ek}$, and show that it reproduces the kept-bus voltages
   for a current injection pattern with zero injection at the eliminated buses.

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. *(Jupyter: NumPy + matplotlib)* For a 300 km line with given per-km parameters, compare the exact long-line
   ABCD parameters with the nominal $\pi$ model as a function of length, and plot the relative error of the
   series admittance.

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. *(Jupyter: NumPy + pandapower)* From tower geometry to per-kilometre parameters. A 380 kV, 50 Hz
   single-circuit line has its three phases in a horizontal row, 10 m apart, fully transposed; each sub-conductor
   is 30.6 mm across. (a) Compute the geometric mean distance between phases and, for one conductor per phase, a
   pair (0.4 m apart) and a square bundle of four (0.4 m side), the geometric mean radius, the series reactance
   in $\Omega$/km and the capacitance in nF/km. (b) For each case compute the surge impedance and the surge
   impedance loading at 380 kV. Why do high-voltage lines sit near 0.25–0.3 $\Omega$/km? (c) Load pandapower's line type
   `"490-AL1/64-ST1A 380.0"` with `pandapower.std_types.load_std_type`, compare its `x_ohm_per_km` and
   `c_nf_per_km` with yours, and name two assumptions that could explain the difference. Then compute the wave
   speed $1/\sqrt{LC}$ of your lines and of the pandapower type: what does it tell you about the type?
   See Glover & Sarma [§4.6](book:ps/4.6), [§4.10](book:ps/4.10), [Example 4.5](book:ps/ex4.5) and
   [§5.4](book:ps/5.4).

    **Solution:** [Exercise 6](solutions.md#exercise-6).

7. *(Jupyter: NumPy + pandapower; Octave for (a)–(c))* A line or a cable left open at one end. Take the
   four-conductor line of Exercise 6 as lossless, 200 km long, energized at 400 kV from one end and open at the
   other. (a) Compute the open-end voltage with the exact long-line relation and the reactive power the source
   absorbs. (b) Size the shunt reactor at the open end that brings that voltage back to 400 kV. (c) Repeat (a) for
   a 40 km, 400 kV cable with $x = 0.12\ \Omega/\text{km}$ and $c = 200$ nF/km. (d) Check (a) in pandapower: one
   line of 200 km with nothing at its far bus, then the same line as 20 sections of 10 km. Why do cables, not
   overhead lines, set the size of reactor banks? See Glover & Sarma [§5.4](book:ps/5.4),
   [§5.7](book:ps/5.7) and [Example 5.9](book:ps/ex5.9).

    **Solution:** [Exercise 7](solutions.md#exercise-7).

8. *(Jupyter: NumPy, or Octave)* Series compensation: cascading two-ports. A 400 kV, 50 Hz line is 300 km
   long, with $z = 0.03 + j0.32\ \Omega/\text{km}$ and $y = j3.6\ \mu\text{S}/\text{km}$. (a) Compute its exact
   $ABCD$ matrix as in Exercise 5 and compare $B$ with the nominal series impedance $zl$. (b) A
   series capacitor cancels 50 % of the nominal series reactance ($X_C = 48\ \Omega$). Build the compensated line
   as a product of $ABCD$ matrices, once with the capacitor at mid-line (between two 150 km halves) and once at
   the sending end, and check $AD - BC = 1$ for both. (c) Turn each result into an equivalent $\pi$: series
   impedance $B$, shunt admittance $(D - 1)/B$ at the sending end and $(A - 1)/B$ at the receiving end. Compare
   the series reactance with the DC model's $96 - 48 = 48\ \Omega$. Is the end-placed version symmetric?
   (d) Estimate the transfer limit $V^2/X'$ at 400 kV with and without compensation, and the no-load
   receiving-end voltage $1/|A|$ (sending end at 1 pu) in the three cases. See Alexander & Sadiku
   [§19.5](book:as/19.5), [§19.6](book:as/19.6), [§19.7](book:as/19.7) and [Example 19.14](book:as/ex19.14).

    **Solution:** [Exercise 8](solutions.md#exercise-8).

Further practice: Glover & Sarma [Examples 4.4–4.5](book:ps/ex4.4) and
[Example 4.7](book:ps/ex4.7) (reactance and charging of three-phase and bundled lines);
[Examples 5.1–5.6](book:ps/ex5.1) with problems 5.1–5.5, 5.8–5.12, 5.15–5.17, 5.19–5.22,
5.24–5.28 and 5.30 in [Ch. 5](book:ps/5) (line models, lossless lines, maximum power flow);
problems 5.42, 5.44, 5.46 and 5.48–5.51 (shunt and series compensation,
[§5.7](book:ps/5.7)); and problems 6.22–6.25 in [Ch. 6](book:ps/6) ($Y_\text{bus}$ by
inspection, after [Example 6.9](book:ps/ex6.9)).

Further practice: Alexander & Sadiku [Examples 19.1–19.4](book:as/ex19.1) (impedance and admittance
parameters; Example 19.3 gives the $y$ parameters of a Π network, [§19.2–19.3](book:as/19.2)),
[Examples 19.8–19.10](book:as/ex19.8) (transmission parameters $ABCD$ and conversions between
parameter sets, [§19.5–19.6](book:as/19.5)) and [Examples 19.12–19.14](book:as/ex19.12) (series,
parallel and cascade connections, [§19.7](book:as/19.7)), each with its practice problem; problems
19.43–19.73 in [Ch. 19](book:as/19), answers to the odd ones in [App. G](book:as/G);
[Example 13.5](book:as/ex13.5) (the T equivalent of a linear transformer, [§13.4](book:as/13.4));
[Example 11.15](book:as/ex11.15) and problems 11.69–11.75 in [Ch. 11](book:as/11) (shunt
capacitors for power-factor correction, [§11.8](book:as/11.8)). The printed answer of Practice
problem 19.14 is wrong: $A = 29.25$, $B = 2\,200\ \Omega$ belong to a network with an extra 54 Ω in
series at port 1; the figure gives $A = 6.30$, $B = 472\ \Omega$ ($C$ and $D$ are right).
