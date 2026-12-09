# Chapter 14 – Solutions

Solutions of the Lab and the Exercises of [Chapter 14](index.md). Try each task before reading its solution. The
code is in the chapter's `src` folder: [`ybus_check.m`](src/ybus_check.m) (the worked example, Octave + MATPOWER)
and [`ybus_numpy.py`](src/ybus_numpy.py) (the same in NumPy against pandapower, Lab steps 1–4),
[`small_ybus.py`](src/small_ybus.py) (Exercises 1–2), [`bdc_check.m`](src/bdc_check.m) (Exercise 3, Octave),
[`kron_reduction.py`](src/kron_reduction.py) (Exercise 4), [`long_line.py`](src/long_line.py) (Exercise 5),
[`line_parameters.py`](src/line_parameters.py) (Exercise 6), [`open_ended_line.py`](src/open_ended_line.py)
(Exercise 7) and [`series_compensation.py`](src/series_compensation.py) (Exercise 8), the last three with Octave
versions.
Each Python module's `main()` prints every number quoted below; the Octave numbers come from GNU Octave 11.3 with
MATPOWER 8.1 (pandapower 3.5 for the Python path). Where the two paths overlap they agree to round-off.

## Lab

1. **Ybus from the tables.** `ybus_numpy.case14_ppc()` loads `pandapower.networks.case14()`, runs one power flow
   and returns `net._ppc`: 14 buses, 20 branches, `baseMVA = 100`. `connection_matrices` builds $C_f$ and $C_t$
   (20 × 14, one 1 per row, from the `F_BUS` and `T_BUS` columns, already 0-based in the `ppc`), `branch_admittances`
   the four entries of every branch from `BR_R`, `BR_X`, `BR_B`, `TAP` and `SHIFT`,

    $$
    y_{tt} = y_s + j\tfrac{b_c}{2}, \quad y_{ff} = \frac{y_{tt}}{\tau^2}, \quad
    y_{ft} = -\frac{y_s}{\tau e^{-j\theta}}, \quad y_{tf} = -\frac{y_s}{\tau e^{j\theta}},
    $$

    and `build_ybus` assembles $Y_f = [Y_{ff}] C_f + [Y_{ft}] C_t$, $Y_t = [Y_{tf}] C_f + [Y_{tt}] C_t$ and
    $Y_\text{bus} = C_f^\top Y_f + C_t^\top Y_t + [Y_\text{sh}]$ with $Y_\text{sh} = (G_s + jB_s)/\text{baseMVA}$
    from the bus table (only bus 9 has a shunt, 19 Mvar). The Octave path is `ybus_check.m` unchanged.

2. **Comparison.** `max_difference(ppc)` gives $\max |Y_\text{bus} - Y_\text{bus}^\text{makeYbus}| = 0$ exactly: both
   codes do the same floating-point operations in the same order. Octave: `ybus_check('case14')` returns
   $1.8 \times 10^{-15}$ and `ybus_check('case57')` $1.4 \times 10^{-14}$, round-off from the sparse products.

3. **Sparsity, taps, symmetry.** `matplotlib.pyplot.spy(Ybus)` shows 54 nonzeros of 196 (28 %): the 14 diagonal
   entries and two per branch (figure described, not saved; with 20 branches and 14 buses the pattern is the
   adjacency of the IEEE 14 graph plus the diagonal). The transformers are the branches with `TAP` different
   from 1: branches 15, 16, 17 of the `ppc` (0-based), i.e. 4–7 with $\tau = 0.978$, 4–9 with $\tau = 0.969$ and
   5–6 with $\tau = 0.932$ (1-based bus numbers), none with a phase shift. $\lVert Y_\text{bus} - Y_\text{bus}^\top
   \rVert_F = 0$: an off-nominal tap scales $y_{ff}$ by $1/\tau^2$ and both off-diagonals by $1/\tau$, so the matrix
   stays symmetric; only a phase shift breaks the symmetry.

4. **A 5° phase shift.** `with_shift(branch, 15, 5.0)` puts $\theta = 5°$ on the 4–7 transformer. Rebuilt,
   $\lVert Y_\text{bus} - Y_\text{bus}^\top \rVert_F = 1.2053$, coming from the single pair
   $Y_{4,7} = -0.4261 + 4.8709j$ and $Y_{7,4} = +0.4261 + 4.8709j$: the two entries have the same modulus 4.8895
   ($= 1/(x\tau)$) and opposite real parts, since $y_{ft} = -y_s e^{j\theta}/\tau$ and $y_{tf} = -y_s
   e^{-j\theta}/\tau$ are complex conjugates up to the common factor $-y_s/\tau$. The norm is
   $\sqrt{2}\,|Y_{4,7} - Y_{7,4}| = \sqrt{2} \times 2 \times 0.4261 = 1.2053$, i.e. $2\sqrt{2}\,\sin 5° / (x \tau)$.

    ```python title="ybus_numpy.py"
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/ybus_numpy.py"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 1

Series admittances: $1/j0.1 = -j10$ (line 1–2), $1/j0.2 = -j5$ (line 2–3), $1/j0.25 = -j4$ (line 1–3). Each line
adds $y_s + jb_c/2 = y_s + j0.01$ to the diagonal entry of both its buses and $-y_s$ to the two off-diagonal
entries between them. Bus 1 has lines 1–2 and 1–3, bus 2 has 1–2 and 2–3, bus 3 has 2–3 and 1–3:

$$
Y_\text{bus} = \begin{bmatrix}
-j13.98 & j10 & j4 \\
j10 & -j14.98 & j5 \\
j4 & j5 & -j8.98
\end{bmatrix},
$$

for example $Y_{11} = -j10 - j4 + 2 \times j0.01 = -j13.98$. Every row sums to $j0.02$: the series admittances cancel
between the diagonal and the off-diagonal entries of the same row, and what remains is the total charging
connected to the bus, two half-lines of $j0.01$ each. In general $\sum_k Y_{ik}$ is the total shunt admittance at
bus $i$ (charging plus explicit shunts), zero for a lossless network without charging, which is why
$B_\text{bus}$ of the DC power flow is singular. `small_ybus.ring3_ybus()` and `row_sums` reproduce the matrix and
the row sums of $j0.02$.

## Exercise 2

With $y_s = 1/(j0.1) = -j10$, $\tau = 1.05$ and $\theta = 0$,

$$
Y_\text{br} = \begin{bmatrix} y_s/\tau^2 & -y_s/\tau \\ -y_s/\tau & y_s \end{bmatrix}
= \begin{bmatrix} -j9.0703 & j9.5238 \\ j9.5238 & -j10 \end{bmatrix}.
$$

A $\pi$ circuit with series admittance $y_\text{se}$ and shunts $y_1$, $y_2$ has
$Y = \begin{bmatrix} y_\text{se} + y_1 & -y_\text{se} \\ -y_\text{se} & y_\text{se} + y_2 \end{bmatrix}$, so matching
the entries:

$$
y_\text{se} = \frac{y_s}{\tau} = -j9.5238, \qquad
y_1 = y_s\left(\frac{1}{\tau^2} - \frac{1}{\tau}\right) = +j0.4535, \qquad
y_2 = y_s\left(1 - \frac{1}{\tau}\right) = -j0.4762 .
$$

The shunt at the tapped (from) side is capacitive ($+j$) and the one at the other side inductive ($-j$); they
nearly cancel ($y_1 + y_2 = y_s (1/\tau - 1)^2 = -j0.0227$). The circuit is asymmetric because the ideal transformer
sits at one end: seen from bus 1 the reactance is scaled by $\tau^2$, seen from bus 2 it is not, so the two
driving-point admittances $y_s/\tau^2$ and $y_s$ differ while the transfer admittance is the geometric mean
$y_s/\tau$ of the two. A symmetric $\pi$ would need $y_1 = y_2$, i.e. $\tau = 1$. The "negative" shunt is a
mathematical artefact of forcing a transformer into a $\pi$ template, not a physical capacitor; it is nevertheless
what every power-flow program stores. `small_ybus.transformer_ybr(1.05, 0.1)` and `pi_equivalent` print these
values.

```python title="small_ybus.py"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/small_ybus.py"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 3

`bdc_check.m` builds $A = C_f - C_t$, $B_\text{plain} = A^\top \operatorname{diag}(1/x)\, A$ and subtracts it from
the first output of `makeBdc(mpc)`. For `case14` the difference is zero everywhere except at the buses of the
three transformers, where MATPOWER uses $b = 1/(x\tau)$ instead of $1/x$ (`makeBdc`: `b = b ./ tap`):

| branch | $\tau$ | $x$ | $1/x$ | $1/(x\tau)$ | difference |
|---|---|---|---|---|---|
| 4–7 | 0.978 | 0.20912 | 4.7819 | 4.8895 | 0.10757 |
| 4–9 | 0.969 | 0.55618 | 1.7980 | 1.8555 | 0.05752 |
| 5–6 | 0.932 | 0.25202 | 3.9679 | 4.2574 | 0.28951 |

The eleven entries that differ (1-based) are exactly the ones these branches touch: $(5,5)$ and $(6,6)$ by
$+0.28951$, $(5,6)$ and $(6,5)$ by $-0.28951$; $(4,7)$ and $(7,4)$ by $-0.10757$, $(7,7)$ by $+0.10757$; $(4,9)$ and
$(9,4)$ by $-0.05752$, $(9,9)$ by $+0.05752$; and $(4,4)$ by $+0.10757 + 0.05752 = 0.16509$, the sum of its two
transformers. The largest difference is 0.28951 (the 5–6 transformer, with the smallest $\tau$), and for `case9`,
which has no taps, the two matrices are identical ($0$). Nothing else differs: phase shifts, if there were any,
would not appear in $B_\text{bus}$ at all but in the injection vectors `Pbusinj` and `Pfinj` (the third and fourth
outputs; here zero), because in the DC model a shift adds a constant to the angle difference rather than a term
to the matrix. The lesson for `get_susceptance_matrices` in ToOp: $b = 1/x$ is the DC model of a line, and the
tap ratio of a transformer enters the DC susceptance as $1/(x\tau)$, a correction of a few percent that
MATPOWER applies and a plain Laplacian forgets.

```octave title="bdc_check.m"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/bdc_check.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 4

Partition the nodal equations $I = Y V$ into kept ($k$) and eliminated ($e$) buses:

$$
\begin{bmatrix} I_k \\ 0 \end{bmatrix} =
\begin{bmatrix} Y_{kk} & Y_{ke} \\ Y_{ek} & Y_{ee} \end{bmatrix}
\begin{bmatrix} V_k \\ V_e \end{bmatrix}
\;\Rightarrow\; V_e = -Y_{ee}^{-1} Y_{ek} V_k, \qquad
I_k = \left(Y_{kk} - Y_{ke} Y_{ee}^{-1} Y_{ek}\right) V_k .
$$

The Schur complement $Y_\text{red} = Y_{kk} - Y_{ke} Y_{ee}^{-1} Y_{ek}$ is the Ward-type equivalent: an admittance
matrix on the kept buses alone that gives the same $V_k$ for every injection with $I_e = 0$. `kron_reduction.KEEP`
keeps buses 1–5 of IEEE 14 (the 132 kV part) and eliminates 6–14. Checks (`kron_reduction.main()`): with a
deterministic pseudo-random complex injection at the kept buses, $\max |V_k^\text{full} - V_k^\text{reduced}| =
3.5 \times 10^{-13}$, round-off; the reduced matrix is symmetric (the original is). Only buses 4 and 5 are
neighbours of the eliminated set (through the transformers 4–7, 4–9 and 5–6), so the reduction changes only the
block $\{4, 5\}$: $Y_{4,5}$ goes from $-6.841 + 21.579j$ to $-7.101 + 23.060j$, and the diagonals of 4 and 5 move
with it, while the entries of buses 1–3 are untouched. In general the elimination creates a fictitious branch
between every pair of kept buses that share an eliminated neighbour (fill-in), which is why equivalents of a large
external network are dense. The equivalent is only valid for the injection pattern it assumes: adding 1 p.u. of
current at the eliminated bus 9 moves the kept voltages by 2.47 p.u. relative to the reduced solution. A Ward
equivalent therefore carries, besides $Y_\text{red}$, equivalent injections at the boundary buses that stand for the
eliminated loads and generators, and an *extended* Ward adds a fictitious generator to hold the boundary voltage.

```python title="kron_reduction.py"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/kron_reduction.py"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 5

The statement leaves the per-km parameters to you; `long_line.py` uses a typical single-circuit 400 kV line at 50
Hz: $r = 0.028\ \Omega/\text{km}$, $L = 0.9$ mH/km ($x = 0.2827\ \Omega/\text{km}$), $C = 12.5$ nF/km
($b = 3.927\ \mu\text{S/km}$), $g = 0$. Then $\gamma = \sqrt{zy} = 5.21 \times 10^{-5} + j1.055 \times 10^{-3}$
per km (wavelength $2\pi/\beta = 5956$ km) and $Z_c = \sqrt{z/y} = 268.7 - j13.3\ \Omega$. For a length $l$,

$$
A = D = \cosh \gamma l, \qquad B = Z_c \sinh \gamma l, \qquad C = \frac{\sinh \gamma l}{Z_c},
\qquad AD - BC = 1 ,
$$

and at 300 km $A = 0.9504 + 0.0049j$, $B = 8.12 + 83.43j\ \Omega$, $C = -1.9 \times 10^{-6} + 1.159 \times 10^{-3}j$ S.
The exact equivalent $\pi$ has $Z' = B = Z \,\sinh(\gamma l)/(\gamma l)$ and $Y'/2 = (A - 1)/B = (Y/2)
\tanh(\gamma l/2)/(\gamma l/2)$, against the nominal $Z = zl = 8.40 + 84.82j\ \Omega$ and $Y = yl = 1.178 \times
10^{-3}j$ S: the exact series impedance is 1.7 % smaller and the shunt 0.8 % larger. The relative error of the
nominal series admittance $1/Z$ is $|\gamma l / \sinh(\gamma l) - 1| \approx |\gamma l|^2/6$:

| length (km) | 50 | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|---|
| error of $1/Z$ (%) | 0.05 | 0.19 | 0.75 | 1.69 | 3.04 | 4.80 |

The plot (described, not saved) is a parabola: the error grows with the square of the length, 1.67 % from the
rule of thumb at 300 km against 1.69 % exact, and crosses 1 % at about 230 km. That is the usual textbook
boundary between "medium" lines, where the nominal $\pi$ is adequate, and "long" lines, where the exact
$\pi$ (or the ABCD form) is needed. For the branch tables of Chapter 14 the practical consequence is that the $r$,
$x$, $b_c$ of a long line in a MATPOWER or pandapower case should already be the *equivalent* $\pi$ values, which is
what grid data from TSOs normally contains.

```python title="long_line.py"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/long_line.py"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 6

**(a) Geometry.** The three phases sit at 0, 10 and 20 m, so the distances between them are 10, 10 and 20 m and
the geometric mean distance is $\text{GMD} = (10 \times 10 \times 20)^{1/3} = 12.60$ m (full transposition lets
one mean stand for the three). Each phase is a bundle of $n$ sub-conductors of radius $r = 15.3$ mm on a regular
polygon of side $d$, i.e. on a circle of radius $R = d / (2 \sin(\pi/n))$, and its geometric mean radius is

$$
\text{GMR} = \left(n\, \rho\, R^{\,n-1}\right)^{1/n},
\qquad \text{GMR}_2 = \sqrt{\rho\, d}, \qquad \text{GMR}_4 = 1.0905\, \sqrt[4]{\rho\, d^3},
$$

with $\rho = e^{-1/4} r = 11.92$ mm for the inductance (the flux inside the conductor counts too) and $\rho = r$
for the capacitance (the charge sits on the surface). Per phase and per kilometre at 50 Hz,

$$
x = \omega \frac{\mu_0}{2\pi} \ln\frac{\text{GMD}}{\text{GMR}_L} = 0.0628 \ln\frac{\text{GMD}}{\text{GMR}_L}\ \Omega/\text{km},
\qquad
c = \frac{2\pi\varepsilon_0}{\ln(\text{GMD}/\text{GMR}_C)} = \frac{55.63}{\ln(\text{GMD}/\text{GMR}_C)}\ \text{nF/km}.
$$

**(b) Surge impedance and loading.** For the lossless line $Z_c = \sqrt{L/C}$ and the surge impedance loading,
the power at which the line's reactive generation and absorption balance, is $V^2 / Z_c$ at 380 kV:

| per phase | $\text{GMR}_L$ (mm) | $\text{GMR}_C$ (mm) | $x$ ($\Omega$/km) | $c$ (nF/km) | $Z_c$ ($\Omega$) | loading (MW) | wave speed (km/s) |
|---|---|---|---|---|---|---|---|
| 1 conductor | 11.92 | 15.30 | 0.4375 | 8.29 | 410 | 352 | 294 362 |
| pair, 0.4 m | 69.04 | 78.23 | 0.3271 | 10.95 | 308 | 468 | 296 172 |
| square of 4, 0.4 m | 181.22 | 192.91 | 0.2665 | 13.31 | 252 | 572 | 297 576 |

Bundling raises the effective radius from about 12 mm to about 180 mm, which shrinks the logarithm in $x$ and in
$1/c$: from one conductor to four, $x$ falls from 0.4375 to 0.2665 $\Omega$/km and $c$ rises from 8.29 to
13.31 nF/km, so $Z_c = \sqrt{x/(\omega c)}$ falls on both counts and the surge impedance loading rises with it. The reason high-voltage lines sit near 0.25–0.3 $\Omega$/km is the logarithm:
the coefficient 0.0628 $\Omega$/km is fixed by $\mu_0$ and 50 Hz, the clearances that set GMD grow with the
voltage, and the bundles that set GMR grow with it too, so their ratio stays in a narrow range whatever the
voltage. A line type far outside 0.2–0.45 $\Omega$/km at 50 Hz deserves a second look, and so does one whose
$x$ and $c$ do not match: the product $LC = \mu_0 \varepsilon_0 \ln(\text{GMD}/\text{GMR}_L) /
\ln(\text{GMD}/\text{GMR}_C)$ is close to $1/c_0^2$, so waves on an overhead line travel just below the speed
of light, 299 792 km/s (slightly below, because $\text{GMR}_L < \text{GMR}_C$).

**(c) pandapower's type.** `pandapower.std_types.load_std_type(net, "490-AL1/64-ST1A 380.0", "line")` gives
$x = 0.253\ \Omega/\text{km}$ and $c = 11$ nF/km (with $r = 0.059\ \Omega/\text{km}$ and `max_i_ka` 0.96),
hence $Z_c = 271\ \Omega$ and 534 MW. Its $x$ is below even that of the four-conductor bundle here, while its $c$
is about that of the pair. Two assumptions that move such numbers:

1. **The tower.** The exercise's flat row at 10 m is one geometry; real 380 kV towers often carry the phases on
   two levels with other spacings, and bundle spacing and the number of sub-conductors vary. GMD and GMR enter
   through a logarithm, so a few metres change $x$ and $c$ by several percent.
2. **The simple model.** The formulas ignore the earth (whose image charges raise $c$ slightly), the conductor
   height and sag, and the stranding of a real conductor, whose catalogue GMR differs from $e^{-1/4} r$.

The wave-speed check goes further: $x = 0.253$ with $c = 11$ gives 335 984 km/s, faster than light, which no
overhead line can do. No single geometry reproduces both values: with the four-conductor bundle, $x = 0.253$
needs $\text{GMD} = 10.2$ m and $c = 11$ needs $\text{GMD} = 30.3$ m. The type's $x$ and $c$ come from different
assumptions (and $c$ is rounded to two digits), while its $r$ and current rating are those of one 490/64
sub-conductor, not of a bundled phase. That is fine for a teaching grid, but for a real line the $x$ and $c$ should
come from the tower geometry, as here, or from the transmission system operator's data, and a one-line
calculation of $1/\sqrt{LC}$ is a cheap way to catch an inconsistent type.

```python title="line_parameters.py"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/line_parameters.py"
```

`line_parameters.m` computes (a) and (b) in Octave; part (c) needs pandapower.

```octave title="line_parameters.m"
--8<-- "docs/part-3-power-systems/ch14-component-models/src/line_parameters.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 7

**(a) The open line.** For the lossless four-conductor line of Exercise 6 ($x = 0.2665\ \Omega/\text{km}$,
$c = 13.31$ nF/km) the phase constant is $\beta = \sqrt{x b}$ per km, so over 200 km $\beta l = 12.10°$, and
$Z_c = \sqrt{x/b} = 252.4\ \Omega$. The exact two-port of [Exercise 5](#exercise-5) with $r = 0$ becomes

$$
V_S = \cos(\beta l)\, V_R + j Z_c \sin(\beta l)\, I_R, \qquad
I_S = j \frac{\sin \beta l}{Z_c} V_R + \cos(\beta l)\, I_R .
$$

With the far end open, $I_R = 0$, hence

$$
V_R = \frac{V_S}{\cos \beta l} = 1.0227 \text{ pu} = 409.1 \text{ kV}, \qquad
\frac{I_S}{V_S} = j \frac{\tan \beta l}{Z_c}, \qquad Q = \frac{V_S^2 \tan \beta l}{Z_c} = 135.8 \text{ Mvar}.
$$

The voltage rises toward the open end (the Ferranti effect): the charging current of the line flows through its
own series reactance and adds to the voltage. The 135.8 Mvar are generated by the line and absorbed by the
source. The shortcut $V^2 b l = 133.8$ Mvar is slightly low because it holds the voltage at 400 kV along the whole
line, while it actually rises to 409 kV. `open_ended_line.open_end` gets these numbers from `long_line.abcd`
with $r = 0$.

**(b) The shunt reactor.** A reactor $X$ at the open end draws $I_R = V_R / (jX)$, so
$V_S = V_R (\cos \beta l + Z_c \sin(\beta l) / X)$, and $|V_R| = |V_S|$ when

$$
X = \frac{Z_c \sin \beta l}{1 - \cos \beta l} = \frac{Z_c}{\tan(\beta l / 2)} = 2\,382\ \Omega,
\qquad Q_\text{reactor} = \frac{V^2}{X} = 67.2 \text{ Mvar at 400 kV},
$$

about half the charging. The program checks it: with this reactor the open-end voltage is 1.000000 pu. In
pandapower (twenty sections, the reactor as a `shunt` of 67.2 Mvar at the far bus) the far end sits at 1.0000 pu
and the source absorbs 67.2 Mvar: with the same voltage at both ends, the line's charging splits evenly between
the source and the reactor.

**(c) The cable.** With $x = 0.12\ \Omega/\text{km}$ and $c = 200$ nF/km the cable has $Z_c = 43.7\ \Omega$ and,
over 40 km, $\beta l = 6.29°$. Its open end rises to only 1.0061 pu, but it delivers 403.7 Mvar
($V^2 b l = 402.1$ Mvar), 2.97 times the 200 km line, or 10.09 Mvar per kilometre against 0.679 for the line. The
reactor that would hold its end at 400 kV is 201.3 Mvar ($X = 795\ \Omega$).

**(d) pandapower.** `open_ended_line.build_net` feeds the line from an `ext_grid` at 400 kV with nothing at the
far bus, as one 200 km line or as twenty 10 km lines in series:

| model | open-end voltage (pu) | source absorbs (Mvar) |
|---|---|---|
| exact long-line relation | 1.0227 | 135.8 |
| pandapower, 1 nominal $\pi$ section | 1.0228 | 135.4 |
| pandapower, 20 sections of 10 km | 1.0227 | 135.8 |

pandapower models a line as one nominal $\pi$ (it does not apply the long-line correction), and at 200 km that
is already within a few parts in ten thousand in voltage; twenty sections reproduce the exact relation, as
[Exercise 5](#exercise-5) predicts, since the error falls with the square of the section length.

**Why cables set the reactor banks.** The voltage rise depends on $\beta l$, which is small for any cable
connection of realistic length, but the charging grows with $c$: 200 nF/km for the cable against 13.31 for the
overhead line. A 40 km cable produces three times the reactive power of a 200 km line while its voltage barely
moves, so the reactors are sized by the Mvar to absorb, and cables dominate that count; overhead lines need
reactors mainly when they are very long. The same physics appears in topology optimization: a contingency or a
busbar split that leaves a line or cable energized from one side only produces the open-end rise of (a) at its
far end and pushes its charging into the rest of the grid. Those are the voltage jumps that ToOp's AC check
measures ([Chapter 15](../ch15-ac-power-flow/index.md),
[Chapter 20](../ch20-protection-short-circuit/index.md)).

**In SPICE.** The netlist draws the line per phase: one phase conductor against the neutral (ground), fed with
$400/\sqrt{3} = 230.9$ kV rms, the balanced three-phase line being three copies of it. The line is the cascade of
part (d), twenty nominal $\pi$ sections of 10 km, each an instance of the subcircuit `pisec` ($L = x l/\omega$ in
series, $C/2$ at each end, no resistance), and the `.ac` analysis runs at 50 Hz. Node `r_pu` gives the open-end
voltage in pu, 1.023, and the source current `I(VS)` is 196.1 A at $-90°$: it enters the source and lags its
voltage, so the source absorbs $3 \times 230.9\ \text{kV} \times 196.1\ \text{A} = 135.8$ Mvar. The table also
lists the current in each section's inductor, which falls from the source toward the open end as every section
draws its own charging current. To try the other parts:

- delete the `*` in front of `LR` to connect the 2382 Ω reactor of (b) ($L = X/\omega = 7.58$ H): `r_pu` drops to
  1.000 and `I(VS)` to 96.9 A, the source's even share of the charging, 67.2 Mvar;
- replace the `.param len_km=200 ...` line with the cable's, written in the comment above it: `r_pu` is 1.006,
  but `I(VS)` is 582.8 A, 403.7 Mvar;
- keep only the first section, written `X1 s r pisec`, and change the 20 in `sec_km` to 1: this is pandapower's
  single $\pi$ of (d), and `I(VS)` becomes 195.4 A, the 135.4 Mvar of the table.

--8<-- "includes/spice-tip.md"

=== "SPICE"

    ```spice
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/open_ended_line.cir"
    ```

=== "Python"

    ```python title="open_ended_line.py"
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/open_ended_line.py"
    ```

=== "Octave"

    `open_ended_line.m` computes (a)–(c) in Octave with the line parameters of `line_parameters.m`; part (d) needs
    pandapower (MATPOWER, which also uses a single $\pi$ per branch, is the Octave route).

    ```octave title="open_ended_line.m"
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/open_ended_line.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 8

**(a) The line alone.** `series_compensation.line_abcd` calls `long_line.abcd` of [Exercise 5](#exercise-5) with
$r = 0.03\ \Omega/\text{km}$, $x = 0.32\ \Omega/\text{km}$ and $b = 3.6\ \mu\text{S/km}$. Over 300 km,

$$
A = D = 0.9486 + j0.0048, \qquad B = 8.69 + j94.36\ \Omega, \qquad C = -0.0017 + j1.0614\ \text{mS},
$$

against the nominal $zl = 9 + j96\ \Omega$: the exact series reactance is 1.7 % smaller, the distributed-line
correction of Exercise 5. Its equivalent $\pi$ has $j0.545$ mS at each end.

**(b) Cascading.** A series element $Z$ is the two-port $\begin{bmatrix} 1 & Z \\ 0 & 1 \end{bmatrix}$ (the current
goes through unchanged, the voltage drops by $Z I$), so the capacitor is $\begin{bmatrix} 1 & -jX_C \\ 0 & 1
\end{bmatrix}$ with $X_C = 48\ \Omega$. Two-ports in cascade multiply their $ABCD$ matrices in the order the power
crosses them, because the output pair $(V, I)$ of one is the input pair of the next:

$$
M_\text{mid} = M_{150}\, M_C\, M_{150}, \qquad M_\text{send} = M_C\, M_{300} .
$$

| placement | $A$ | $B$ ($\Omega$) | $C$ (mS) | $D$ |
|---|---|---|---|---|
| none | $0.9486 + j0.0048$ | $8.69 + j94.36$ | $-0.0017 + j1.0614$ | $0.9486 + j0.0048$ |
| mid-line | $0.9741 + j0.0048$ | $8.81 + j47.60$ | $-0.0017 + j1.0753$ | $0.9741 + j0.0048$ |
| sending end | $0.9996 + j0.0049$ | $8.92 + j48.83$ | $-0.0017 + j1.0614$ | $0.9486 + j0.0048$ |

$|AD - BC - 1|$ is $2.2 \times 10^{-16}$ or less in the three cases, round-off: each factor has determinant 1, and
the determinant of a product is the product of the determinants, so every cascade of reciprocal two-ports is
reciprocal. The product does not commute: with the capacitor at the receiving end ($M_{300} M_C$) the program
gives $A = 0.9486 + j0.0048$ and $D = 0.9996 + j0.0049$, the sending-end values swapped.

**(c) Equivalent $\pi$.** Matching $\begin{bmatrix} 1 + Z Y_2 & Z \\ \cdot & 1 + Z Y_1 \end{bmatrix}$ with a
$\pi$ of series impedance $Z$, shunt $Y_1$ at the sending end and $Y_2$ at the receiving end gives $Z = B$,
$Y_1 = (D - 1)/B$ and $Y_2 = (A - 1)/B$:

- mid-line: $X' = 47.60\ \Omega$, 0.8 % below the DC model's $96 - 48 = 48\ \Omega$; both shunts $j0.545$ mS, as on the
  bare line. $A = D$, so the $\pi$ is symmetric.
- sending end: $X' = 48.83\ \Omega$, 1.7 % above 48 Ω; shunts $-0.091 + j1.036$ mS (sending) and
  $0.095 + j0.026$ mS (receiving). $A \neq D$, so the $\pi$ is asymmetric, like the off-nominal transformer of
  [Exercise 2](#exercise-2): nearly all the charging is lumped at the sending end, and the negative conductance
  belongs to the equivalent, not to any physical element (the cascade is passive).

The DC model keeps only $x_\text{line} - X_C = 48\ \Omega$ and cannot tell the two placements apart; the exact
reactances bracket it within 2 %. A power-flow case stores the capacitor as a branch of its own with a negative
series reactance, between two line sections or between the line and its bus: exactly the cascade built here, so
the branch tables of the worked example reproduce it without any special model.

**(d) Transfer limit and no-load voltage.** Neglecting resistance and shunts, a line carries at most about
$V^2/X'$ (the sending and receiving voltages $90°$ apart):

| placement | $V^2/X'$ at 400 kV (MW) | ratio to the bare line | no-load receiving voltage $1/\lvert A\rvert$ (pu) |
|---|---|---|---|
| none | 1696 | 1 | 1.054 |
| mid-line | 3362 | 1.98 | 1.027 |
| sending end | 3277 | 1.93 | 1.000 |

Cancelling half the nominal reactance roughly doubles the transfer capability: by a factor of 1.98 with the
capacitor at mid-line and 1.93 at the sending end, whose $X'$ is the larger of the two. The no-load voltage tells the other half of the
story. With the receiving end open the line draws its charging current, which leads the voltage; flowing through the
series inductance it raises the voltage toward the open end (the Ferranti effect of [Exercise 7](#exercise-7),
5.4 % here). Through a series capacitor the same leading current produces a drop instead, so the capacitor cancels
part of the rise: half of it at mid-line, where about half the charging current flows through the capacitor, and all
of it at the sending end, where the whole charging current does. That is why the placement matters in
practice even though the DC model ignores it: it changes the voltage profile along the line, the voltages the
capacitor bank and its protection see, and the line's behaviour when one end trips. `series_compensation.main()`
prints every number above.

**In SPICE.** As in [Exercise 7](#exercise-7), the netlist draws the line per phase, fed with 230.9 kV rms from
phase to neutral, now as ten nominal $\pi$ sections of 30 km with their resistance, which stay within
$10^{-5}$ pu of the exact two-port. A 66.3 µF capacitor ($X_C = 1/(\omega C) = 48\ \Omega$) sits at the
sending end and another at mid-line, each with a bypass breaker across it, a 1 µΩ resistor when closed and 1 GΩ
when open; the `.param` line sets which one is in service, and its comment lists the three settings. With the
mid-line capacitor in service, as given, node `r_pu` reads the no-load voltage $1/|A| = 1.027$ pu, and the
ammeter `VMID` reads 127.5 A, half the 254.9 A that `VS` delivers: the charging current of the far half crosses
the capacitor. Set the sending-end capacitor in service instead and `r_pu` falls to 1.000, with the whole
245.2 A through the capacitor; bypass both and the bare line rises to 1.054 pu with 258.4 A.

=== "SPICE"

    ```spice
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/series_compensation.cir"
    ```

=== "Python"

    ```python title="series_compensation.py"
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/series_compensation.py"
    ```

=== "Octave"

    `series_compensation.m` computes the same matrices, equivalent $\pi$, transfer limits and no-load voltages in
    Octave.

    ```octave title="series_compensation.m"
    --8<-- "docs/part-3-power-systems/ch14-component-models/src/series_compensation.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-3-power-systems/ch14-component-models/src){ target="_blank" } to see or download all the files of this chapter.
