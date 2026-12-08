# Chapter 2. Linear algebra for networks

**Weeks:** 4 · **Semester:** 1 · **Prerequisites:** none

!!! info "Why it matters for ToOp"

    The DC solver is linear algebra. Flows are a matrix–vector product $F = \mathrm{PTDF}\, P$. The nodal
    susceptance matrix is a weighted graph Laplacian

    $$
    B = A^\top \operatorname{diag}(b)\, A
    $$

    built from the branch–node incidence matrix $A$ (`dc_solver/preprocess/helpers/ptdf.py`). $B$ is singular
    (its null space is the constant vector), so a slack bus is removed before solving. Every topology change
    is a low-rank correction of the PTDF: a bus split adds one outer product $u v^\top$
    (`dc_solver/jax/bsdf.py`), and a set of $k$ disconnections adds a rank-$k$ term built from a small
    $k \times k$ solve (`dc_solver/jax/disconnections.py`, `dc_solver/jax/multi_outages.py`). This chapter builds the same objects for resistor networks; the power
    system versions come in [Chapter 16](../../part-3-power-systems/ch16-dc-power-flow/index.md) and
    [Chapter 17](../../part-3-power-systems/ch17-sensitivity-factors-1/index.md).

## Topics

- Vectors, matrices, matrix–vector and outer products; block matrices; index (einsum) notation.
- Linear systems, Gaussian elimination, LU; inverses; determinants; Cramer's rule for 2×2 and 3×3.
- Vector spaces, rank, null space, the four fundamental subspaces.
- Symmetric and positive (semi)definite matrices; eigenvalues; pseudoinverse; least squares.
- **Incidence matrices of graphs; Kirchhoff's laws in matrix form; the $A^\top C A$ framework.** The weighted
  Laplacian $A^\top \operatorname{diag}(g) A$ first appears here; it is revisited in
  [Chapter 3](../ch03-graph-theory/index.md) as the graph Laplacian and in
  [Chapter 8](../../part-2-circuits/ch08-dc-circuits/index.md) as the nodal conductance matrix.
- Superposition as linearity.

## Learning outcomes

- Build the incidence matrix of a small network and show that $A^\top A$ has a null space of dimension equal to
  the number of connected components.
- Explain why removing one row and column (the slack bus) makes $B$ invertible for a connected grid.
- Compute a rank-1 update of a matrix and its effect on a product.

## Resources

- Courses and videos:
  - 3Blue1Brown, *Essence of Linear Algebra* (start here for intuition):
    <https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab>.
  - MIT OCW 18.06SC *Linear Algebra* (Strang): <https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/>.
    Unit I "Factorization into A = LU" and "Graphs, Networks, Incidence Matrices"; Unit III "Symmetric
    Matrices and Positive Definiteness" and "Left and Right Inverses; Pseudoinverse". Lecture 12 of 18.06
    (2010) is the graphs lecture.
  - MIT OCW 18.085 *Computational Science and Engineering I* (Strang), the $A^\top C A$ framework for springs
    and circuits: <https://ocw.mit.edu/courses/18-085-computational-science-and-engineering-i-fall-2008/>.
    Lecture 8 "Springs and Masses", Lecture 12 "Graphs and Networks" and Lecture 13 "Kirchhoff's Current Law".
  - Alternatives: edX UTAustinX *Linear Algebra – Foundations to Frontiers* (UT Austin, van de Geijn & Myers;
    free to audit)
    <https://www.edx.org/learn/linear-algebra/the-university-of-texas-at-austin-linear-algebra-foundations-to-frontiers>;
    Coursera *Matrix Algebra for Engineers* (HKUST, Chasnov; paid, with a free trial; no free audit shown)
    <https://www.coursera.org/learn/matrix-algebra-engineers>, whose lectures are free on YouTube
    <https://www.youtube.com/playlist?list=PLkZjai-2Jcxlg-Z1roB0pUwFU-P58tvOx> (Lecture 5 inner and outer
    products, 14–15 LU, 21–24 the four subspaces and rank) with free notes
    <https://www.math.hkust.edu.hk/~machas/matrix-algebra-for-engineers.pdf>.
- Free texts:
  - Boyd & Vandenberghe, *Introduction to Applied Linear Algebra (VMLS)*, FREE
    <https://web.stanford.edu/~boyd/vmls/>. Main reference of Berkeley EECS 16A; Ch. 7 has incidence
    matrices.
  - Hefferon, *Linear Algebra*, FREE <https://hefferon.net/linearalgebra/>.
  - Margalit & Rabinoff, *Interactive Linear Algebra*, FREE <https://textbooks.math.gatech.edu/ila/>.
  - Axler, *Linear Algebra Done Right* 4th ed., FREE (open access) <https://linear.axler.net/>.
- Textbooks:
  - Lay, *Linear Algebra and Its Applications* (6 syllabi). 2012 Pearson printing **BORROW**
    [`isbn_9781256144380`](https://archive.org/details/isbn_9781256144380).
    ES: *Álgebra lineal y sus aplicaciones* (Pearson; 5th ed. cited at UTN).
  - Strang, *Introduction to Linear Algebra* (6 syllabi, counted with his *Linear Algebra and Its
    Applications*). 4th ed. **PRINT-DISABLED**. "Graphs and Networks" is §8.2 in the 4th ed. and §10.1 in
    the 5th. ES (*Linear Algebra and Its Applications*): *Álgebra lineal y sus aplicaciones* (cited at UTN
    and FIUBA), **USER-UPLOAD (ES)** [`algebra-lineal-y-sus-aplicaciones-gilbert-strang`](https://archive.org/details/algebra-lineal-y-sus-aplicaciones-gilbert-strang).
  - Strang, *Introduction to Applied Mathematics* (1986), Ch. 2 "Equilibrium equations": the $A^\top C A$
    structure of DC power flow. **BORROW**
    [`introductiontoap0000stra`](https://archive.org/details/introductiontoap0000stra).
  - Hoffman & Kunze, *Linear Algebra* (3 syllabi, theory). 2nd ed. 1971 **BORROW**
    [`linearalgebra00hoff_0`](https://archive.org/details/linearalgebra00hoff_0). ES: *Álgebra lineal* (Prentice Hall Hispanoamericana, 1991).
  - Olver & Shakiban, *Applied Linear Algebra* (ETH), chapter on equilibrium and electrical networks. 1st
    ed. **BORROW** [`isbn_2900131473828`](https://archive.org/details/isbn_2900131473828).
  - Alexander & Sadiku, *Fundamentos de circuitos eléctricos* (ES, 3rd ed.; editions and access in
    [Chapter 8](../../part-2-circuits/ch08-dc-circuits/index.md)): [App. A](book:as/A)
    simultaneous equations ([§A.1](book:as/A.1) Cramer's rule, [§A.2](book:as/A.2) matrix inversion) and
    [§3.6](book:as/3.6), nodal and mesh equations written by inspection as matrix systems.
- Documentation and tools:
  - NumPy linear algebra (`numpy.linalg`): <https://numpy.org/doc/stable/reference/routines.linalg.html>;
    SciPy `null_space`: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.null_space.html>.
  - GNU Octave, "Linear Algebra" and "Basic Matrix Functions" (`eig`, `null`, `rank`, `pinv`):
    <https://docs.octave.org/latest/Linear-Algebra.html>,
    <https://docs.octave.org/latest/Basic-Matrix-Functions.html>.

## Worked example

Take four nodes and four branches given as arrays: branch $k$ goes from node $f_k$ to node $t_k$ with
conductance $g_k$. The incidence matrix $A \in \mathbb{R}^{m \times n}$ has $A_{k f_k} = +1$ and $A_{k t_k} = -1$,
and the weighted Laplacian (nodal conductance matrix) is

$$
G = A^\top \operatorname{diag}(g)\, A,
\qquad
G_{ii} = \sum_{k\ \text{incident to}\ i} g_k,
\qquad
G_{ij} = -\sum_{k:\ \{f_k, t_k\} = \{i, j\}} g_k \quad (i \ne j).
$$

Each row of $A$ sums to zero, so $A\mathbf{1} = 0$ and $G\mathbf{1} = 0$: $G$ is singular, and for a connected
network its null space is exactly the span of $\mathbf{1}$.

```python title="laplacian.py"
--8<-- "docs/part-1-math/ch02-linear-algebra/src/laplacian.py"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch02-linear-algebra/src){ target="_blank" } to see or download all the files of this chapter.

The same in Octave (indices start at 1):

```octave title="laplacian.m"
--8<-- "docs/part-1-math/ch02-linear-algebra/src/laplacian.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch02-linear-algebra/src){ target="_blank" } to see or download all the files of this chapter.

## Lab

!!! example "Lab: a resistor network from arrays"

    Tools: Jupyter + NumPy (+ SciPy `null_space`) + matplotlib (uses
    [Chapter 30](../../part-5-computing/ch30-scientific-python/index.md) basics), or Octave. No power system package is
    used; the comparison with a power-flow tool is done in
    [Chapter 16](../../part-3-power-systems/ch16-dc-power-flow/index.md).

    Use this network of 6 nodes and 7 branches (conductances in siemens):

    ```python title="lab_network.py"
    --8<-- "docs/part-1-math/ch02-linear-algebra/src/lab_network.py"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch02-linear-algebra/src){ target="_blank" } to see or download all the files of this chapter.

    1. Write your own `incidence(fr, to, n)` returning $A$ (compare it with the one in `laplacian.py` above
       afterwards), and form $G = A^\top \operatorname{diag}(g) A$. Check that
       $G$ is symmetric, that every row sums to zero and that `np.linalg.eigvalsh(G)` has exactly one zero
       eigenvalue (up to round-off).
    2. Delete branch `(4, 5)` and recompute. Count the zero eigenvalues and compute `null_space(G)`: explain
       why its basis vectors are constant on each connected component. Plot the sorted eigenvalues of both
       cases with matplotlib.
    3. Back on the full network, inject 1 A at node 0 and withdraw 1 A at node 5. Ground node 0 (delete its
       row and column), solve $G_r v_r = i_r$ and compute the branch currents $g \odot (A v)$. Verify KCL:
       $A^\top (g \odot A v) = i$.
    4. Ground node 5 instead. Show that all node voltages shift by the same constant and that the branch
       currents do not change. Relate this to the null space found in step 1.
    5. Add a new branch `(0, 5)` with $g = 1$ S. Show that the new matrix is $G + g\, a a^\top$, where $a$ is the
       new row of $A$, and compare the new currents with the old ones.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in [examples.ipynb](src/examples.ipynb).

1. By hand, write the incidence matrix of a triangle (3 nodes, 3 branches), compute $A^\top A$ and find its
   null space. What changes if one branch is removed? *(Pen and paper)*

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. Show that $x^\top G x = \sum_k g_k (x_{f_k} - x_{t_k})^2$, and deduce that $G$ is positive semidefinite when
   all $g_k > 0$ and that $Gx = 0$ forces $x$ to be constant on each connected component. *(Pen and paper)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. Build two disjoint triangles as one network (6 nodes, 6 branches). Compute `eig`, `rank` and `null` of $G$.
   How many zero eigenvalues are there, and what is the rank? *(Octave)*

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. Implement $A^\top \operatorname{diag}(g) A$ three ways: explicit `np.diag`, `A.T @ (g[:, None] * A)` and
   `np.einsum("ki,k,kj->ij", A, g, A)`. Check that they agree and time them for a network with 2 000 nodes.
   *(Jupyter: NumPy)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Let $G' = G + g\, a a^\top$. Show that $G' x = G x + g\,(a^\top x)\, a$ and verify it numerically for a random
   $x$; explain why this costs $O(n)$ instead of $O(n^2)$. *(Jupyter: NumPy)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. Store the branch list of the lab in a pandas `DataFrame` with columns `from`, `to`, `g`, write it to CSV and
   rebuild $A$ from the file. Add a column with the branch currents of lab step 3 and sort by absolute current.
   *(Jupyter: pandas + NumPy)*

    **Solution:** [Exercise 6](solutions.md#exercise-6).

7. Eliminating a node is a Schur complement. Nodes $a$, $b$, $c$ are joined to an internal node $s$ by
   conductances $g_a = 2$, $g_b = 3$ and $g_c = 5$ S. (a) Write the $4 \times 4$ weighted Laplacian with the
   nodes ordered $(a, b, c \mid s)$ and compute $G_{kk} - G_{ks} G_{ss}^{-1} G_{sk}$. (b) Show that the result is
   the Laplacian of a triangle, read its three conductances and prove $g_{ab} = g_a g_b / (g_a + g_b + g_c)$ in
   general (the star–delta transformation). (c) Inject 1 A at $a$ and withdraw 0.4 A at $b$ and 0.6 A at $c$.
   With $c$ as reference, solve the reduced $2 \times 2$ system and the original $3 \times 3$ one (unknowns
   $v_a$, $v_b$, $v_s$), compare them, and recover $v_s$ from the eliminated row. (d) Eliminate the centre of a
   four-arm star with $g = 1, 2, 3, 4$ S. How many branches does the equivalent have, and what does that say
   about eliminating buses from a sparse grid? See Alexander & Sadiku [§2.7](book:as/2.7),
   [Example 2.14](book:as/ex2.14) and [§A.2](book:as/A.2). *(Pen and paper, then Jupyter: NumPy, or Octave)*

    **Solution:** [Exercise 7](solutions.md#exercise-7).

Further practice: Alexander & Sadiku [Examples A.1–A.4](book:as/exA.1) with
[Practice problems A.1–A.4](book:as/ppA.1) (Cramer's rule and the inverse matrix,
[App. A](book:as/A); the third equation of Practice problem A.2 is printed with two signs swapped,
and the printed answer solves $-2x_1 - 3x_2 + 6x_3 = 6$); [Examples 3.8–3.9](book:as/ex3.8) with
their practice problems and problems 3.67–3.74 in [Ch. 3](book:as/3) (nodal and mesh matrices
written by inspection, [§3.6](book:as/3.6)); problems 3.24, 3.25, 3.28, 3.29, 3.53, 3.65 and 3.66,
which the book sets for MATLAB (Octave runs them unchanged; or use `numpy.linalg.solve`). Answers
to the odd problems are in [App. G](book:as/G).
