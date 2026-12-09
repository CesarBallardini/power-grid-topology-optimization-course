# Chapter 8. DC circuits and nodal analysis in matrix form

**Weeks:** 2.5 · **Semester:** 2 · **Prerequisites:** [Chapter 2](../../part-1-math/ch02-linear-algebra/index.md), [Chapter 3](../../part-1-math/ch03-graph-theory/index.md), [Chapter 7](../ch07-electromagnetism/index.md)

!!! info "Why it matters for ToOp"

    The DC power flow is nodal analysis of a network of reactances: $B\theta = P$ has the same structure as
    $Gv = i$ for a resistor network. Superposition is why flows can be updated by adding contributions. When a
    substation is split into busbars A and B, the flow across the coupler is obtained from Kirchhoff's current
    law alone: it equals the **imbalance at busbar A**, the sum of the flows into A minus the flows out of A
    plus the injection assigned to A (`_compute_bus_a_imbalance` in `dc_solver/jax/cross_coupler_flow.py`).
    [Chapter 18](../../part-3-power-systems/ch18-sensitivity-factors-2/index.md) shows how ToOp uses that number to update
    all flows after a split.

## Topics

- Circuit elements; KCL and KVL; series and parallel.
- **Nodal analysis and the nodal admittance (conductance) matrix; mesh analysis.** The nodal conductance
  matrix $G = A^\top \operatorname{diag}(g) A$ is the weighted Laplacian of
  [Chapter 2](../../part-1-math/ch02-linear-algebra/index.md) and [Chapter 3](../../part-1-math/ch03-graph-theory/index.md),
  revisited here with physical units.
- Linearity and superposition; Thévenin and Norton equivalents; maximum power transfer.
- **Network topology: graphs of circuits, trees and cotrees, incidence matrix formulation, Tellegen's
  theorem.**

## Learning outcomes

- Write the nodal equations of any resistive network directly in matrix form $Gv = i$.
- Show that $G$ is a weighted Laplacian and explain the role of the reference (ground) node.
- Compute a Thévenin equivalent between two nodes with two linear solves.
- Compute the current through a coupler joining two parts of a split node from KCL.

## Resources

- Courses and videos:
  - MIT OCW 6.002 *Circuits and Electronics* (Agarwal, Spring 2007):
    <https://ocw.mit.edu/courses/6-002-circuits-and-electronics-spring-2007/>. Lecture videos on
    archive.org, **FREE** [`MIT6.002S07`](https://archive.org/details/MIT6.002S07). Lecture 2 "Basic Circuit
    Analysis Method" and Lecture 3 "Superposition, Thévenin and Norton" cover this chapter.
  - Coursera *Linear Circuits 1: DC Analysis* (Georgia Tech, Ferri; paid, with a free trial; no free audit shown):
    <https://www.coursera.org/learn/linear-circuits-dcanalysis>. Modules 2–4: KVL and KCL, mesh and node
    analysis, Thévenin and Norton equivalents, superposition.
  - NPTEL *Networks and Systems* (IIT Madras, Murti): <https://nptel.ac.in/courses/108106075>; 50 lectures,
    also on the NPTEL YouTube channel <https://www.youtube.com/playlist?list=PLB0226234D8AEFB72>. Mostly a
    signals and systems course (Fourier, Laplace, discrete-time, state variables), so watch only Lectures 34–37
    "Network Theorems" (1–4) for this chapter; Lectures 1–6 "Introductory Concepts" are an optional warm-up.
  - NPTEL *Basic Electrical Circuits* (IIT Madras, Krishnapura): <https://nptel.ac.in/courses/108106172>.
    Week 4 (nodal analysis, including the structure of the conductance matrix) and Weeks 5–6 (mesh analysis,
    superposition, Thévenin and Norton, maximum power transfer).
  - NPTEL *Network Analysis* (IIT Kharagpur, Bhattacharya): <https://nptel.ac.in/courses/108105159>.
    Lectures 1–8 (KVL, KCL, mesh and nodal analysis), 51–58 (network theorems, including Tellegen's) and
    59–67 (graph theory applied to network analysis: mesh, nodal and cut-set analysis).
- Free texts:
  - Ulaby, Maharbiz & Furse, *Circuit Analysis and Design*, 3rd ed. (2025), open access from Michigan
    Publishing: <https://services.publishing.umich.edu/Books/C/Circuit-Analysis-and-Design2>.
  - Kuphaldt, *Lessons in Electric Circuits*, Vol. I DC: <https://www.ibiblio.org/kuphaldt/electricCircuits/DC/>.
- Textbooks (the chapters on resistive circuits, nodal and mesh analysis, and network theorems):
  - Dorf & Svoboda, *Introduction to Electric Circuits* (6 syllabi, the most cited). **PRINT-DISABLED**.
    ES: *Circuitos eléctricos* (Alfaomega, 9th ed. 2016), **USER-UPLOAD (ES)** [`circuitos-electricos-dorf-circuitos-elec`](https://archive.org/details/circuitos-electricos-dorf-circuitos-elec).
  - Nilsson & Riedel, *Electric Circuits* (5 syllabi). **PRINT-DISABLED** (a partial 2015 custom edition is
    **BORROW** [`isbn_9781323502259`](https://archive.org/details/isbn_9781323502259)).
    ES: *Circuitos eléctricos* (Pearson, 7th ed. 2006; cited at FIUBA, U. de Chile, UPC), **USER-UPLOAD (ES)** [`CIRCUITOSELECTRICOSNILSSONYRIEDEL`](https://archive.org/details/CIRCUITOSELECTRICOSNILSSONYRIEDEL).
  - Alexander & Sadiku, *Fundamentals of Electric Circuits* (5 syllabi). **PRINT-DISABLED**.
    ES: *Fundamentos de circuitos eléctricos* (McGraw-Hill; 6th ed. required at UPC); 5th ed. (2013)
    **USER-UPLOAD (ES)** [`fundamentos-de-circuitos-electricos`](https://archive.org/details/fundamentos-de-circuitos-electricos);
    3rd ed. (McGraw-Hill/Interamericana, México, 2006, ISBN 970-10-5606-X), the edition cited in
    this book, **USER-UPLOAD (ES)** [`fundamentos-de-circuitos-elc3a9ctricos-3edi-sadiku`](https://archive.org/details/fundamentos-de-circuitos-elc3a9ctricos-3edi-sadiku).
    In the Spanish 3rd ed.: [Ch. 2](book:as/2) basic laws ([§2.4](book:as/2.4) Kirchhoff's laws,
    [§2.7](book:as/2.7) star–delta), [Ch. 3](book:as/3) nodal and mesh analysis
    ([§3.6](book:as/3.6) by inspection), [Ch. 4](book:as/4) linearity, superposition, Thévenin,
    Norton and maximum power transfer ([§4.2–4.8](book:as/4.2)). Chapters 1–3, 7, 9–11, 14, 16, 17 and 20
    of this course cite its appendices A–B and its chapters 2, 4, 6, 7, 9–13 and 19.
  - Hayt, Kemmerly & Durbin, *Engineering Circuit Analysis* (4 syllabi). 2010 Tata McGraw-Hill printing
    **BORROW** [`engineeringcircu0000hayt_n1c5`](https://archive.org/details/engineeringcircu0000hayt_n1c5).
    ES: *Análisis de circuitos en ingeniería* (McGraw-Hill Interamericana, 8th ed. 2012; 7th ed. cited at
    FIUBA and UPC).
  - Irwin & Nelms, *Basic Engineering Circuit Analysis* (4 syllabi). 11th ed. **BORROW**
    [`basicengineering0000jdav`](https://archive.org/details/basicengineering0000jdav).
    ES: *Análisis básico de circuitos en ingeniería* (Limusa; 6th ed. required at UPC).
  - Nahvi & Edminister, *Schaum's Outline of Electric Circuits* (3 syllabi), for problem practice. 6th ed.
    **BORROW** [`schaumsoutlinese0000nahv_g9d4`](https://archive.org/details/schaumsoutlinese0000nahv_g9d4).
    ES: *Circuitos eléctricos y electrónicos* (Schaum, McGraw-Hill, 2005).
  - Desoer & Kuh, *Basic Circuit Theory* (1969), for graph-theoretic network analysis. **BORROW**
    [`basiccircuittheo0000deso`](https://archive.org/details/basiccircuittheo0000deso).
- Documentation and tools: GNU Octave "Linear Algebra" <https://docs.octave.org/latest/Linear-Algebra.html>;
  NumPy `numpy.linalg` <https://numpy.org/doc/stable/reference/routines.linalg.html>.

## Worked example

Two nodes plus ground. Conductances: 1 S from node 1 to ground, 2 S between nodes 1 and 2, 4 S from node 2 to
ground; a 3 A current source feeds node 1. KCL at each node, written by inspection (diagonal: sum of the
conductances at the node; off-diagonal: minus the conductance between the nodes):

$$
\underbrace{\begin{bmatrix} 1 + 2 & -2 \\ -2 & 2 + 4 \end{bmatrix}}_{G}
\begin{bmatrix} v_1 \\ v_2 \end{bmatrix}
=
\begin{bmatrix} 3 \\ 0 \end{bmatrix}
\quad\Rightarrow\quad
v_1 = \frac{18}{14} \approx 1.286\ \text{V},\ \ v_2 = \frac{6}{14} \approx 0.429\ \text{V}.
$$

This $G$ is exactly $A^\top \operatorname{diag}(g) A$ with the ground row and column deleted, where $A$ is the
incidence matrix of the three branches over the nodes $\{0, 1, 2\}$.

## Lab

!!! example "Lab: a nodal solver you will reuse"

    Tools: Jupyter + NumPy (+ pandas for the branch table), or Octave; ngspice in the browser to check step 5.

    1. Write `nodal_solve(fr, to, g, inj, n, ground=0)` that builds $A$ and $G = A^\top \operatorname{diag}(g) A$,
       deletes the ground row and column, solves for the node voltages and returns them with the branch
       currents $g \odot (Av)$. Check it on the worked example.
    2. Use the network of the [Chapter 2](../../part-1-math/ch02-linear-algebra/index.md) lab: 0.5 A injected at node 2,
       1 A withdrawn at node 5, and the ground node supplying the balance. Verify KCL at every node and the
       power balance $v^\top i = \sum_k g_k (Av)_k^2$.
    3. Superposition: solve for each source separately and check that the voltages add up.
    4. Thévenin: inject 1 A at node 5 and withdraw it at node 0; the voltage difference is the Thévenin
       resistance between those nodes. Compare with the effective resistance of
       [Chapter 3](../../part-1-math/ch03-graph-theory/index.md).
    5. Split a node: in the same network, split node 2 into busbar A (keeping branches `(0, 2)`, `(1, 2)` and the
       0.5 A injection) and busbar B (a new node 6 that takes branch `(2, 4)`), joined by a coupler branch
       `(2, 6)` with a very large conductance ($10^6$ S). Solve the split network and read the coupler current.
       Compare it with the imbalance at A computed from the **unsplit** solution: flows into A over its
       branches plus the injection at A (expected: both about 0.766 A). This is the quantity computed in
       `dc_solver/jax/cross_coupler_flow.py`.

        To check your solve, simulate the split network: the ammeter `Vc` reads the coupler current, and the
        ammeters `V02` and `V12` read the flows into busbar A over its two branches, which add up to it with the
        0.5 A injection. Change the coupler's `1e-6` Ω to `1e12` to open it: the two busbars become two buses and
        the coupler current drops to zero.

        --8<-- "includes/spice-tip.md"

        ```spice
        --8<-- "docs/part-2-circuits/ch08-dc-circuits/src/split_node.cir"
        ```

        [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch08-dc-circuits/src){ target="_blank" } to see or download all the files of this chapter.
    6. Keep `nodal_solve`: it becomes the DC power flow in
       [Chapter 16](../../part-3-power-systems/ch16-dc-power-flow/index.md) by replacing conductances with susceptances.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in [examples.ipynb](src/examples.ipynb).

1. By hand, write the nodal equations of a Wheatstone bridge (4 nodes, 5 resistors, one current source) and
   find the condition on the resistors for zero current in the middle branch. *(Pen and paper)*

    **Solution:** [Exercise 1](solutions.md#exercise-1).
2. Solve the circuit of the worked example by mesh analysis and check that you get the same voltages. Then
   solve both formulations in Octave. *(Pen and paper, then Octave)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).
3. Tellegen's theorem: for any branch voltages $u = Av$ and any branch currents $j$ that satisfy KCL
   ($A^\top j = i$), show that $u^\top j = v^\top i$. Use it to prove the power balance of lab step 2.
   *(Pen and paper)*

    **Solution:** [Exercise 3](solutions.md#exercise-3).
4. Show that grounding a different node changes all node voltages by the same constant and leaves every
   branch current unchanged. Check it with `nodal_solve`. *(Pen and paper, then Jupyter: NumPy)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).
5. In lab step 5, lower the coupler conductance to $10^3$ S and to $10$ S. How does the coupler current depart
   from the KCL imbalance of the unsplit network, and why does the approximation need a closed, near-ideal
   coupler? *(Jupyter: NumPy)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).
6. Read `_compute_bus_a_imbalance` in ToOp's `dc_solver/jax/cross_coupler_flow.py` and map each term of its
   formula to the quantities of lab step 5. *(Code reading)*

    **Solution:** [Exercise 6](solutions.md#exercise-6).
7. Thévenin across an open switch. A network has a ground node 0 and nodes 1–4, joined by the conductances
   $(0, 1)$ 5 S, $(1, 2)$ 2 S, $(1, 3)$ 4 S, $(2, 4)$ 3 S, $(3, 4)$ 1 S and $(0, 4)$ 2 S; 6 A enter at node 1,
   2 A and 3 A leave at nodes 2 and 4, and ground takes the balance. A switch of $r = 0.5\ \Omega$ between
   nodes 2 and 3 is open. Branch currents run from the first to the second node of each pair. (a) With
   `nodal_solve`, compute the open-circuit voltage $V_\text{oc} = v_2 - v_3$ and the Thévenin resistance
   $R_\text{th}$ between nodes 2 and 3 (a second solve with $+1$ A at node 2, $-1$ A at node 3 and no other
   source). (b) Predict the current through the switch once it closes; then close it and check. (c) Closing
   the switch is the same as withdrawing that current at node 2 and injecting it at node 3: predict every
   other branch current after closing from the open-case currents and those of the 1 A test solve, by
   superposition, and compare with the closed solve. (d) What current would an ideal coupler ($r \to 0$)
   carry? (e) In the DC power flow, what plays the role of $V_\text{oc}$ and of $R_\text{th}$, and which
   ToOp metric of the AC stage watches the first? See Alexander & Sadiku [§4.3](book:as/4.3),
   [§4.5](book:as/4.5) and [Example 4.8](book:as/ex4.8). *(Jupyter: NumPy, or Octave; pen and paper for (e))*

    **Solution:** [Exercise 7](solutions.md#exercise-7).

Further practice: Alexander & Sadiku [Examples 2.5–2.15](book:as/ex2.5) (Kirchhoff's laws, series
and parallel resistors, star–delta, [§2.4–2.7](book:as/2.4)); [Examples 3.1–3.9](book:as/ex3.1)
(nodal and mesh analysis, also with dependent sources and by inspection,
[§3.2–3.6](book:as/3.2)); [Examples 4.1–4.13](book:as/ex4.1) and
[Examples 4.16–4.18](book:as/ex4.16) (linearity, superposition, source transformation, Thévenin,
Norton and maximum power transfer, and a source and a bridge measured from outside,
[§4.2–4.8](book:as/4.2), [§4.10](book:as/4.10)); each with its practice problem; problems 2.8–2.56
in [Ch. 2](book:as/2), 3.1–3.74 in [Ch. 3](book:as/3) and 4.1–4.75 in [Ch. 4](book:as/4), answers
to the odd ones in [App. G](book:as/G). Practice problem 4.11 prints $R_N = 4\ \Omega$; it is $3\ \Omega$.
Practice problem 2.5 asks for $v_2$ where its figure labels the voltage $v_1$; Example 3.1 and
Practice problems 3.4 and 3.7 truncate the last printed digit.
