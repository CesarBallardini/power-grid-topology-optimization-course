# Chapter 4. Numerical linear algebra and floating point

**Weeks:** 3 · **Semester:** 1 · **Prerequisites:** [Chapter 2](../ch02-linear-algebra/index.md)

!!! info "Why it matters for ToOp"

    ToOp builds its sensitivity matrix (the PTDF, defined in
    [Chapter 17](../../part-3-power-systems/ch17-sensitivity-factors-1/index.md)) once with a sparse direct solve
    (`spsolve` in `dc_solver/preprocess/helpers/ptdf.py`). After that, every topology change is a **low-rank
    update** (Sherman–Morrison–Woodbury) evaluated on the GPU, never a refactorization; the concrete updates
    (LODF, BSDF) are derived in Chapters [17](../../part-3-power-systems/ch17-sensitivity-factors-1/index.md) and
    [18](../../part-3-power-systems/ch18-sensitivity-factors-2/index.md). Small k×k systems are solved with LU or
    closed-form 2×2/3×3 inverses plus determinant checks (`dc_solver/jax/unrolled_linalg.py`). Near-singular
    denominators (`jnp.abs(denom) > 1e-11` in `dc_solver/jax/lodf.py`) signal islanding. ToOp forces `float64` in
    JAX (`jax_enable_x64` in `optimizer/dc/main.py`) and pads integer arrays with the width-dependent `int_max()`
    sentinel (`dc_solver/jax/types.py`), so integer widths matter too. This chapter studies the same mechanics on
    a resistor network.

## Topics

- LU with pivoting, Cholesky; determinants from factorizations.
- Norms, condition numbers, stability; ill-conditioning vs algorithmic instability.
- **Sparse matrices**: COO/CSR/CSC storage, fill-in, ordering, sparse direct solvers (SuperLU, KLU,
  UMFPACK).
- **Sherman–Morrison and Woodbury identities; Schur complement (Kron reduction).**
- Direct vs iterative solvers (CG, GMRES) at awareness level.
- Floating-point representation; `float32` vs `float64`; tolerances; NaN propagation.

## Learning outcomes

- Derive the Sherman–Morrison formula and use it to update an inverse after a rank-1 change.
- Explain why a solver that factors once and applies low-rank updates beats refactorization for many small
  changes, and what a zero denominator means for the network.
- Measure how `float32` round-off grows as a denominator approaches zero.
- Choose storage formats and solvers for a sparse symmetric system.

## Resources

- Courses and videos:
  - MIT OCW 18.065 *Matrix Methods in Data Analysis, Signal Processing, and Machine Learning* (Strang):
    <https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/>.
    Lecture 8 "Norms of Vectors and Matrices", Lecture 10 "Survey of Difficulties with Ax = b" (condition
    number) and Lecture 14 "Low Rank Changes in A and Its Inverse" (Sherman–Morrison–Woodbury).
  - Chasnov (HKUST), *Numerical Methods for Engineers*, lectures free on YouTube
    <https://www.youtube.com/playlist?list=PLkZjai-2Jcxn35XnijUtqqEg0Wi5Sn8ab>: Lectures 1–2 (binary numbers,
    double precision) and 24–29 (Gaussian elimination, partial pivoting, LU, operation counts). The same
    course is on Coursera (paid, with a free trial; no free audit shown) <https://www.coursera.org/learn/numerical-methods-engineers>.
  - Davis, *Direct Methods for Sparse Linear Systems* (42 lectures, graduate level)
    <https://www.youtube.com/playlist?list=PL5EvFKC69QIyRLFuxWRnH6hIw6e1-bBXB>, by the author of KLU and
    UMFPACK, for students who want the inside of a sparse direct solver.
  - fast.ai *Computational Linear Algebra* (University of San Francisco, Thomas): notebooks
    <https://github.com/fastai/numerical-linear-algebra> and lecture videos
    <https://www.youtube.com/playlist?list=PLtmWHNX-gukIc92m1K0P6bIOnZb-mg0hY>. Lectures 1 (accuracy, memory,
    speed), 5 (LU factorization) and 6 (sparse storage).
  - MIT OCW 18.335J *Introduction to Numerical Methods* (S. G. Johnson; notes, no videos)
    <https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/>; Cornell CS 4220
    *Numerical Analysis: Linear and Nonlinear Problems* (Bindel; notes, no videos)
    <https://www.cs.cornell.edu/courses/cs4220/2023sp/>.
- Free texts:
  - Driscoll & Braun, *Fundamentals of Numerical Computation*: §2.4 LU, §2.6 pivoting, §2.7 norms, §2.8
    conditioning, §2.9 Cholesky and structure, §7.4 symmetry and definiteness, §8.1 sparsity. FREE
    <https://fncbook.com/>.
  - Higham, "What Is" articles: [Sherman–Morrison–Woodbury](https://nhigham.com/2020/09/29/what-is-the-sherman-morrison-woodbury-formula/),
    [condition number](https://nhigham.com/2020/03/19/what-is-a-condition-number/),
    [LU](https://nhigham.com/2021/04/20/what-is-an-lu-factorization/),
    [Cholesky](https://nhigham.com/2020/08/11/what-is-a-cholesky-factorization/),
    [sparse matrix](https://nhigham.com/2020/09/08/what-is-a-sparse-matrix/),
    [Schur complement](https://nhigham.com/2023/06/01/what-is-the-schur-complement-of-a-matrix/).
  - Saad, *Iterative Methods for Sparse Linear Systems* 2nd ed., Ch. 3 (sparse storage and graphs): FREE
    <https://www-users.cse.umn.edu/~saad/IterMethBook_2ndEd.pdf>. Cited at FIUBA.
  - Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic" (1991): FREE
    <https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html>.
  - SciPy sparse tutorial: <https://docs.scipy.org/doc/scipy/tutorial/sparse.html>.
- Textbooks:
  - Golub & Van Loan, *Matrix Computations*: §2.1 (Sherman–Morrison–Woodbury), Ch. 2 sensitivity, Ch. 3 LU,
    §4.2 Cholesky. 3rd ed. 1996 **BORROW** [`bwb_Y0-AAK-944`](https://archive.org/details/bwb_Y0-AAK-944).
  - Trefethen & Bau, *Numerical Linear Algebra* (required at MIT 18.335J): Lectures 12 and 20–23.
    **NOT ON IA**.
  - Press et al., *Numerical Recipes in C* 2nd ed.: LU, sparse systems including Sherman–Morrison and
    Woodbury, Cholesky. **BORROW**
    [`numericalrecipes0000unse_v2g0`](https://archive.org/details/numericalrecipes0000unse_v2g0).
- Documentation and tools: NumPy [`finfo`](https://numpy.org/doc/stable/reference/generated/numpy.finfo.html);
  SciPy [`splu`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.splu.html);
  GNU Octave "Sparse Matrices" <https://docs.octave.org/latest/Sparse-Matrices.html>.

## Worked example

For an invertible $M$ and vectors $u, v$ with $1 + v^\top M^{-1} u \ne 0$, the Sherman–Morrison identity is

$$
(M + u v^\top)^{-1} = M^{-1} - \frac{M^{-1} u\, v^\top M^{-1}}{1 + v^\top M^{-1} u},
$$

and its rank-$k$ generalization (Woodbury) is

$$
(M + U C V^\top)^{-1} = M^{-1} - M^{-1} U \left(C^{-1} + V^\top M^{-1} U\right)^{-1} V^\top M^{-1}.
$$

Take the grounded conductance matrix $G_r$ of [Chapter 2](../ch02-linear-algebra/index.md) (node 0 removed) and let
$a_k$ be row $k$ of the incidence matrix without column 0. Removing branch $k$ gives $G_r' = G_r - g_k a_k
a_k^\top$, so with $u = -g_k a_k$ and $v = a_k$:

$$
(G_r')^{-1} = G_r^{-1} + \frac{g_k\, G_r^{-1} a_k a_k^\top G_r^{-1}}{1 - g_k\, a_k^\top G_r^{-1} a_k}.
$$

The quantity $a_k^\top G_r^{-1} a_k$ is the effective resistance between the two ends of branch $k$
([Chapter 3](../ch03-graph-theory/index.md)). The denominator $1 - g_k R_{\text{eff},k}$ is zero exactly when the branch is
the only path between its ends, that is, when it is a bridge and its removal islands part of the network.

```python title="sherman_morrison.py"
--8<-- "docs/part-1-math/ch04-numerical-linear-algebra/src/sherman_morrison.py"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch04-numerical-linear-algebra/src){ target="_blank" } to see or download all the files of this chapter.

The same update in Octave, as a function of the inverse before the removal:

```octave title="sherman_morrison.m"
--8<-- "docs/part-1-math/ch04-numerical-linear-algebra/src/sherman_morrison.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-1-math/ch04-numerical-linear-algebra/src){ target="_blank" } to see or download all the files of this chapter.

## Lab

!!! example "Lab: rank-1 updates of a resistor network"

    Tools: Jupyter + NumPy + SciPy + pandas + matplotlib (uses
    [Chapter 30](../../part-5-computing/ch30-scientific-python/index.md) basics), or Octave. Start from the network of the
    [Chapter 2](../ch02-linear-algebra/index.md) lab (6 nodes, 7 branches, node 0 grounded, 1 A injected at node 5 and
    withdrawn at node 0).

    1. For every branch $k$, compute the denominator $1 - g_k a_k^\top G_r^{-1} a_k$ and collect branch, ends,
       $g_k$, $g_k R_{\text{eff},k}$ and the denominator in a pandas `DataFrame`. Which branch has a zero
       denominator, and what does its removal do to the network?
    2. Remove branch `(1, 3)` three ways: (a) rebuild $G_r'$ and solve again; (b) update the inverse with
       Sherman–Morrison; (c) update the solution directly, $v' = v + G_r^{-1} a_k \dfrac{g_k\, a_k^\top v}{1 - g_k
       a_k^\top G_r^{-1} a_k}$, without forming any new inverse. Check that all three agree to round-off.
    3. Build a larger network, for example the edges of
       `nx.convert_node_labels_to_integers(nx.grid_2d_graph(40, 40))` with random conductances.
       Time "rebuild and solve" against "one factorization plus Sherman–Morrison" for 100 single-branch
       removals and plot the timings.
    4. Near-bridge: add a weak branch `(5, 0)` with $g = 10^{-2}, 10^{-4}, 10^{-6}$ S, so that `(4, 5)` is no longer
       a bridge. For each value, compute the denominator for removing `(4, 5)` and the voltage at node 5 after
       the removal, with the Sherman–Morrison update computed entirely in `float32` (matrix, inverse and
       vectors) and entirely in `float64`, and compare with the
       re-solved `float64` answer. You should see `float32` relative errors grow from about $10^{-5}$ to a few
       percent while `float64` stays below $10^{-9}$. Relate this to ToOp's `float64` policy and its `1e-11`
       denominator threshold.

    Solutions: [Lab](solutions.md#lab) · Notebook: [lab.ipynb](src/lab.ipynb).

## Exercises

All statements, each followed by its runnable solution, are also in [exercises.ipynb](src/exercises.ipynb); the worked examples run in
[examples.ipynb](src/examples.ipynb).

1. Verify the Sherman–Morrison identity by multiplying $(M + uv^\top)$ by the right-hand side. What happens when
   $1 + v^\top M^{-1} u = 0$? *(Pen and paper)*

    **Solution:** [Exercise 1](solutions.md#exercise-1).

2. Show that for a connected network with a grounded node, $g_k\, a_k^\top G_r^{-1} a_k \le 1$, with equality if
   and only if branch $k$ is a bridge. *Hint:* series and parallel resistances. *(Pen and paper)*

    **Solution:** [Exercise 2](solutions.md#exercise-2).

3. Remove two branches at once with the Woodbury identity ($U$ has two columns, so you solve a 2×2 system).
   Implement the 2×2 solve in closed form with a determinant check, then compare with `solve2x2` in ToOp's
   `dc_solver/jax/unrolled_linalg.py`. *(Jupyter: NumPy)*

    **Solution:** [Exercise 3](solutions.md#exercise-3).

4. Floating point: print `np.finfo(np.float32)` and `np.finfo(np.float64)`; evaluate `0.1 + 0.2 == 0.3`,
   `1e16 + 1 - 1e16` and `np.sum([1.0, np.nan])`. Explain why ToOp's `compute_ptdf` ends with an assertion
   that the result has no NaNs (`dc_solver/preprocess/helpers/ptdf.py`). *(Jupyter: NumPy)*

    **Solution:** [Exercise 4](solutions.md#exercise-4).

5. Sparse storage and fill-in: for the 40×40 grid network, store $G_r$ as CSC, factor it with
   `scipy.sparse.linalg.splu` using `permc_spec="NATURAL"` and `"COLAMD"`, and compare `nnz` of the factors
   with `nnz` of $G_r$. In Octave, use `spy`, `nnz` and `symamd` for the same comparison.
   *(Jupyter: SciPy, or Octave)*

    **Solution:** [Exercise 5](solutions.md#exercise-5).

6. For the weak conductances of lab step 4, plot `np.linalg.cond` of $G_r'$, the reduced conductance matrix
   *after* removing `(4, 5)`, against $g_w$ on log–log axes and relate the slope to the observed `float32`
   error. Plot $\kappa_2(G_r)$ of the matrix before the removal on the same axes and explain why it stays flat
   at about 26 whatever $g_w$ is: while `(4, 5)` is present, node 5 is well connected and the tiny extra branch
   changes nothing; only after the removal does node 5 hang on the weak branch, so the smallest eigenvalue of
   $G_r'$ is about $g_w$ and the condition number grows as $1/g_w$. *(Jupyter: NumPy + matplotlib)*

    **Solution:** [Exercise 6](solutions.md#exercise-6).

Further practice: Glover & Sarma [Examples 6.1–6.5](book:ps/ex6.1) and problems 6.1–6.12 and
6.46–6.49 in [Ch. 6](book:ps/6): Gauss elimination and its operation count
([§6.1](book:ps/6.1)), Jacobi and Gauss–Seidel and when they diverge ([§6.2](book:ps/6.2)),
compact storage and node ordering for sparse matrices ([§6.8](book:ps/6.8)).
