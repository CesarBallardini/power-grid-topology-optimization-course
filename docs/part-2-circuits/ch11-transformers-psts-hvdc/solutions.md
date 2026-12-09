# Chapter 11 – Solutions

Solutions of the Lab and the Exercises of [Chapter 11](index.md). Try each task before reading its solution. The
code is in the chapter's `src` folder: [`dc_nodal.py`](src/dc_nodal.py) (the `nodal_solve` of the Chapter 8 lab,
with susceptances), [`pst_flows.py`](src/pst_flows.py) (the worked example, lab steps 3 to 5),
[`pst_phasors.py`](src/pst_phasors.py) (lab steps 1 and 2, Exercise 5), [`trafo_equivalents.py`](src/trafo_equivalents.py)
and [`trafo_equivalents.m`](src/trafo_equivalents.m) (Exercises 1 to 3), [`tap_tables.py`](src/tap_tables.py)
(Exercise 4), [`hvdc_ring.py`](src/hvdc_ring.py) (Exercise 6), [`trafo_test_data.py`](src/trafo_test_data.py) and
[`trafo_test_data.m`](src/trafo_test_data.m) (Exercise 7), and [`vector_group_loop.py`](src/vector_group_loop.py)
and [`vector_group_loop.m`](src/vector_group_loop.m) (Exercise 8). Each Python module prints every number quoted
below when run as a script; the worked examples run live in [examples.ipynb](src/examples.ipynb). The GeoGebra
steps were not run here: for them the solution gives the construction and the values it must show, checked
numerically.

## Lab

1. **GeoGebra: quadrature booster against symmetric PST.** `W_q = U + k i U` adds a voltage perpendicular to
   `U`, so $W_q = U(1 + jk)$: its argument is $\alpha = \arctan k$ and its magnitude $|U|\sqrt{1 + k^2}$, always
   larger than $|U|$. `W_s = U (cos(α) + i sin(α))` is $U e^{j\alpha}$, a pure rotation: `abs(W_s)` stays at 1 for
   every `k`. `pst_phasors.quadrature_booster` and `symmetric_pst` give, for $k = 0.05$, $0.1$ and $0.2$, shifts of
   $2.862^\circ$, $5.711^\circ$ and $11.310^\circ$ with $|W_q| = 1.0012$, $1.0050$ and $1.0198$, and $|W_s| = 1.0000$
   in each case. The symmetric design keeps the magnitude because its series voltage is not perpendicular to
   the input but to the *bisector* of input and output: the triangle $U$, $W_s$, $W_s - U$ is isosceles, so the
   output lies on the same circle as the input. A quadrature booster is cheaper (one series winding fed from a
   quadrature voltage) and its small magnitude change, second order in $k$, is accepted. *(Construction not
   run here.)*
2. **GeoGebra: the general series voltage.** `W_g = U + k (cos(φ) + i sin(φ))` with $U = 1$ has argument
   $\operatorname{atan2}(k\sin\varphi,\ 1 + k\cos\varphi)$, the formula of Chapter 1, Exercise 4, and magnitude
   $\sqrt{(1 + k\cos\varphi)^2 + (k\sin\varphi)^2}$. `pst_phasors.series_voltage(1, 0.05, phi)` against
   `phase_shift_deg(0.05, phi)`: at $\varphi = 90^\circ$ both give $2.862^\circ$ with $|W_g| = 1.0012$ (the quadrature
   booster of step 1), at $\varphi = 60^\circ$ both give $2.419^\circ$ with $|W_g| = 1.0259$: a step angle below
   $90^\circ$ buys less shift and more magnitude change for the same winding. The two values $2.86^\circ$ and
   $2.42^\circ$ are those of Chapter 1 ($n = 5$ taps of 1 %). *(Construction not run here.)*
3. **$F_a$ and $F_b$ against $\alpha$.** `pst_flows.two_path_flows` evaluates the closed formula:

    | $\alpha$ | $F_a$ (pu) | $F_b$ (pu) |
    |---|---|---|
    | $-10^\circ$ | 0.3137 | 0.6863 |
    | $-5^\circ$ | 0.5318 | 0.4682 |
    | $0^\circ$ | 0.7500 | 0.2500 |
    | $5^\circ$ | 0.9682 | 0.0318 |
    | $10^\circ$ | 1.1863 | $-0.1863$ |

    Both lines are straight: $F_a$ rises by $0.0436$ pu per degree (`slope_per_degree`, $(\pi/180)/0.4$) and
    $F_b = P - F_a$ falls by the same amount; the sum is always 1 pu. Line $b$ carries nothing when $F_a = P$,
    that is when $\theta_{12} = 0$: then $F_a = \alpha / x_a = P$ gives $\alpha = x_a P = 0.1$ rad $= 5.73^\circ$
    (`alpha_for_zero_flow_b`). Beyond it $F_b$ is negative: the PST pushes more than the whole transfer through
    line $a$ and the surplus comes back through line $b$, a loop flow in the literal sense. At $10^\circ$ line $a$
    carries 119 % of the transfer.
4. **The PST as a pair of injections.** With the PST removed, line $a$ is a plain reactance and the network
   has injections $P - \alpha/x_a$ at bus 1 and $-(P - \alpha/x_a)$ at bus 2; `nodal_solve` gives
   $\theta_{12} = (P - \alpha/x_a) / (1/x_a + 1/x_b)$ and the flows $\theta_{12}/x_a$, $\theta_{12}/x_b$. Adding
   $\alpha/x_a$ back to line $a$ gives $(\theta_{12} + \alpha)/x_a$, the PST branch's true flow:

    ```python title="pst_flows.py (injections and PSDF)"
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/pst_flows.py:injections"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.

    `two_path_by_injections` agrees with `two_path_flows` to $10^{-12}$ at every angle tested (the test runs
    $-10^\circ$, $-3^\circ$, $0^\circ$, $4.5^\circ$ and $10^\circ$). The equivalence is exact in the DC model because
    the PST equation $F_a = (\theta_{12} + \alpha)/x_a$ is linear: the term $\alpha/x_a$ is a constant flow
    entering bus 2 and leaving bus 1 through branch $a$, and a constant flow through a branch is
    indistinguishable, for the rest of the network, from an injection pair at its ends. This is why ToOp can keep
    one nodal matrix for all taps and move the PST angle into the injection vector (`dc_solver/jax/pst.py`).
5. **A PSDF column.** `psdf_column(FR, TO, B, 3, INJ, 6)` puts the PST on branch `(1, 3)` of the Chapter 2
   network (branch index 3) and takes the difference quotient of the flows for a step of one degree:

    | Branch | base flow (pu) | change per degree (pu) |
    |---|---|---|
    | (0, 1) | 0.3041 | $+0.00612$ |
    | (0, 2) | 0.1959 | $-0.00612$ |
    | (1, 2) | 0.0702 | $-0.01470$ |
    | (1, 3) | 0.2339 | $+0.02082$ |
    | (2, 4) | 0.7661 | $-0.02082$ |
    | (3, 4) | 0.2339 | $+0.02082$ |
    | (4, 5) | 1.0000 | $0$ |

    The column is a circulation: it adds up to zero at every node (`test_psdf_column_is_exact_and_step_independent`
    checks $A^\top \Delta F = 0$), so it changes no injection, only the split of the flows among parallel paths.
    The PST pushes $0.0208$ pu per degree through its own branch and on through (3, 4); the same amount returns
    through (2, 4), then back to node 1 partly through (1, 2) ($0.0147$) and partly around node 0 ($0.0061$ through
    (0, 2) and (0, 1)). Branch (4, 5) does not react: node 5 is a leaf, so KCL fixes its flow at the 1 pu
    withdrawn there, whatever any PST does. The column is the same for a step of $0.01^\circ$ and the same for
    zero injections (the test checks both), which is the point: in the linear DC model the sensitivity does not
    depend on the operating point, so ToOp computes it once in preprocessing (`dc_solver/preprocess/helpers/psdf.py`)
    and scales it by `base_mva * (np.pi / 180)` to get MW per degree, $2.08$ MW per degree on 100 MVA for
    branch (1, 3) here.

## Exercise 1

An impedance $Z$ on the low-voltage side draws $I_2 = V_2 / Z$; the ideal transformer carries $V_1 = (380/110) V_2$
and $I_1 = (110/380) I_2$, so from the high-voltage side

$$
Z' = \frac{V_1}{I_1} = \left(\frac{380}{110}\right)^2 \frac{V_2}{I_2} = \left(\frac{380}{110}\right)^2 Z = 11.934 \times 10 = 119.3\ \Omega
$$

(`trafo_equivalents.referred_impedance(10, 380, 110)` gives $119.34\ \Omega$). Impedances scale with the square of
the ratio because voltage goes up by the ratio and current down by it. This is also why per-unit values do not
depend on the side (Chapter 10, Exercise 4): the base impedance scales by the same square.

## Exercise 2

The DC susceptance of a branch is $b = 1/x$. Replacing $x$ by $x/\rho$ gives $b' = \rho / x = \rho\, b$, a change
of $\rho - 1 = +5$ % for $\rho = 1.05$ (`susceptance_change`). A larger susceptance means a stiffer branch, so in a
meshed network the transformer attracts *more* flow: in the two-path example with the transformer ($x = 0.1$)
in parallel with a line ($x = 0.3$), its share of a 1 pu transfer rises from $0.7500$ to $0.7590$
(`flow_share_with_ratio`), a change of $+1.2$ %, less than 5 % because the parallel path dilutes it:
$\rho b_t / (\rho b_t + b_\ell)$ against $b_t / (b_t + b_\ell)$. A $\rho$ below 1 would do the opposite. The sign of the
effect depends on which side the reactance is referred to: PowSyBl's `dc_use_transformer_ratio = True` and
ToOp's `get_trafos` make the same choice, which is what the comment in the code records.

## Exercise 3

$$
x_1 = \frac{0.10 + 0.25 - 0.20}{2} = 0.075, \qquad
x_2 = \frac{0.10 + 0.20 - 0.25}{2} = 0.025, \qquad
x_3 = \frac{0.25 + 0.20 - 0.10}{2} = 0.175\ \text{pu},
$$

and indeed $x_1 + x_2 = x_{12}$, $x_1 + x_3 = x_{13}$, $x_2 + x_3 = x_{23}$: each pairwise short-circuit test sees the
two star branches in series, which is where the formula comes from (`trafo_equivalents.star_equivalent`; the
Octave version is `trafo_equivalents.m`). A star branch can come out negative in real units when one winding
sits between the other two; it is still a valid branch of the equivalent, only not a physical reactance.

The star node is not a busbar: it is a fictitious point inside one tank. A fault or a maintenance outage of the
transformer removes the whole unit, so the three branches that meet at the star node disappear together, and
leaving the star node connected to one of them would create a dangling node with no injection. That is why
the pandapower backend turns the outage of a three-winding transformer into a multi-outage of three branches
(`get_trafo3w_multioutage`), and why the PowSyBl backend simply refuses networks that contain one.

## Exercise 4

`tap_tables.constant_x_table()` builds taps $-16 \dots 16$ with $x = 0.1$ pu throughout and
$\alpha(n) = \operatorname{atan2}(0.01 n \sin 90^\circ,\ 1 + 0.01 n \cos 90^\circ) = \arctan(0.01 n)$;
`growing_x_table()` keeps the same $\alpha$ and sets $x = 0.1\,(1 + 0.01 |n|)$, $0.116$ pu at the end taps.
`is_linear_pst` applies `np.allclose(x, x[0])`: `True` for the first table, `False` for the second. ToOp treats
the first as linear in DC (one PSDF column, the angle in the injection vector) and needs per-tap susceptances
for the second, as the chapter's ToOp note says.

$\alpha$ is *not* exactly proportional to the tap number in the first table: $\arctan$ grows more slowly than its
argument. The shift per tap is $0.5729^\circ$ at tap 1 and only $0.5681^\circ$ at tap 16, where
$\alpha = 9.090^\circ$ against $16 \times 0.5729^\circ = 9.167^\circ$ if it were proportional, a shortfall of
$0.08^\circ$ (0.8 %). It is proportional to third order, $\alpha \approx 0.01 n - (0.01 n)^3/3$, which is why the
first few taps look linear and the end taps do not. Since ToOp reads the angle of the selected tap from a table
instead of multiplying a step by a tap number, this non-linearity costs it nothing; "linear" in `get_linear_pst`
refers to the reactance, not to the angle.

## Exercise 5

*(GeoGebra construction not run here.)* Draw $U = 1$, then for the quadrature booster the series voltage
$k\, jU$ perpendicular to $U$ and the output $W_q = U + jkU$; for the symmetric PST the output $W_s = e^{j\alpha} U$
on the unit circle. The two outputs have the same argument when $k = \tan\alpha$, so $|W_q| = \sqrt{1 + \tan^2\alpha} = 1/\cos\alpha$
and $|W_s| = 1$ (`pst_phasors.quadrature_magnitude_for_shift`): for $\alpha = 5^\circ$, $10^\circ$ and $20^\circ$
the quadrature output measures $1.0038$, $1.0154$ and $1.0642$ pu, the symmetric one $1.0000$. In the diagram
the symmetric PST's series voltage $W_s - U$ is the chord of the unit circle, perpendicular to the bisector of
the angle $\alpha$ (so it is at $90^\circ + \alpha/2$ from $U$, not at $90^\circ$), and its length $2\sin(\alpha/2)$ is
slightly shorter than the quadrature booster's $\tan\alpha$.

## Exercise 6

`hvdc_ring.py` uses the ring $x_{12} = 0.10$, $x_{23} = 0.15$, $x_{13} = 0.20$ pu with a generator at bus 1
feeding loads of 0.6 pu at bus 2 and 0.4 pu at bus 3. The HVDC link is `inj[0] -= p_dc`, `inj[2] += p_dc` before
`nodal_solve` (bus 1 is the slack, so the withdrawal at bus 1 is absorbed by the balance anyway). At $P_{dc} = 0$
the AC flows are $0.6444$ pu on L1-2, $0.0444$ on L2-3 and $0.3556$ on L1-3, and L1-2 is the most loaded line.
Because the DC model is linear, $F(P_{dc}) = F(0) + P_{dc}\, d$ with $d = F(1) - F(0) = (-0.4444, -0.4444, -0.5556)$:
every unit the link carries is a unit that no longer travels over the AC ring, $0.444$ of it along the path
1–2–3 and $0.556$ along L1-3, in inverse proportion to the path reactances ($0.25$ and $0.20$). The test checks
the affine law at three setpoints and the script at nine: the largest deviation is $2 \times 10^{-16}$.

Unloading the most loaded line can mean two things. The flow on L1-2 reaches zero at $P_{dc} = 0.6444/0.4444 = 1.45$
pu, but by then L1-3 carries $-0.45$ pu backwards, so the line that was relieved has handed the problem to its
neighbour. The sensible target is the setpoint that minimizes the *largest* AC flow, a one-variable linear
program (`best_setpoint`, solved with `scipy.optimize.linprog`): $P_{dc} = 0.775$ pu, where L1-2 carries
$+0.300$ pu, L2-3 $-0.300$ pu and L1-3 $-0.075$ pu. The maximum AC loading falls from $0.644$ to $0.300$ pu, and
moving the setpoint $0.1$ pu either way makes it worse again (the test checks both sides). The figure in
`examples.ipynb` shows the three straight lines crossing and the setpoint where $|F_{12}| = |F_{23}|$.

The HVDC setpoint is a continuous action: $P_{dc}$ can take any value between the converter limits and every
flow responds linearly and smoothly, so the optimization is a small linear program with a unique, interior
optimum, as above. A busbar split is a discrete choice among configurations (Chapter 19 counted them):
there is no "half a split", the flows jump from one topology to the next, and the problem becomes combinatorial.
That difference is why ToOp's action-set schema reserves `HVDCRange` with `min_power` and `max_power` for the
continuous variable, even though the solver does not optimize it yet, while busbar splits and PST taps are
enumerated.

## Exercise 7

**(a) Series branch.** In the short-circuit test the applied voltage is only 11.5 % of rated, so the magnetizing
branch draws a negligible current and the whole rated current flows through the series impedance. In per unit
on the rating, $I = 1$, so the voltage is $|z| = 0.115$ pu and the input power is $I^2 r = r$:

$$
r = \frac{600\ \text{kW}}{250\ \text{MVA}} = 0.00240, \qquad x = \sqrt{0.115^2 - 0.0024^2} = 0.11497\ \text{pu}.
$$

The base impedance on the 220 kV side is $220^2/250 = 193.6\ \Omega$, so $R = 0.465\ \Omega$ and $X = 22.259\ \Omega$.
On the 100 MVA system base an impedance scales by $100/250$: $r + jx = 0.00096 + j0.04599$ pu.

**(b) Magnetizing branch.** In the open-circuit test the series drop is negligible and the current, 0.25 % of
rated at rated voltage, gives $|y_m| = 0.0025$ pu; the input power is $V^2 g = g$:

$$
g = \frac{120\ \text{kW}}{250\ \text{MVA}} = 0.00048, \qquad b = \sqrt{0.0025^2 - 0.00048^2} = 0.00245\ \text{pu}.
$$

In siemens, divide by the base impedance: $G = 2.479\ \mu\text{S}$ and $B = 12.673\ \mu\text{S}$ at 220 kV. An
admittance scales the other way, by $250/100$: $g = 0.00120$ and $b = 0.00613$ pu on 100 MVA.
`trafo_test_data.all_forms` prints the twelve numbers; `trafo_test_data.m` computes the same table in Octave.

**(c) pandapower.** The two tests are the four nameplate numbers pandapower takes: `vk_percent = 11.5`,
`vkr_percent = 0.24` (600 kW of 250 MVA), `pfe_kw = 120` and `i0_percent = 0.25`. After `runpp` with a load on the
110 kV bus, the transformer's row of `net._ppc["branch"]` holds, in pu on 100 MVA, $R = 0.000960$, $X = 0.045993$,
$G = 0.001200$ and $B = -0.006133$ with the default `trafo_model="t"`, and $R = 0.000960$, $X = 0.045990$,
$G = 0.001200$, $B = -0.006134$ with `trafo_model="pi"`. The π model stores the numbers of (a) and (b) as they
are; the T model places the magnetizing branch in the middle of the series impedance and pandapower converts
that T into the π branch of the table, which moves the fourth significant digit. The `B` column follows the
convention of line charging: positive for a capacitive shunt. A magnetizing branch draws a lagging current,
$y_m = g - jb$, so its susceptance appears negative, $-0.00613$; $G$ is positive because the core losses consume
active power. A CGMES file stores the middle form of (a) and (b), $r$, $x$, $g$, $b$ in ohms and siemens of one
winding, so the same transformer reaches ToOp's importers as one of these three forms of the same four numbers.

**(d) The DC model.** Only $x$ survives (divided by the ratio in ToOp, Exercise 2). $b$ goes with the flat voltage
profile (no reactive power), $g$ and $r$ with the lossless assumption. For this unit
$r/x = 2.09$ %, and dropping $r$ changes the impedance magnitude from $|z| = 0.11500$ to $x = 0.114975$ pu, by
0.022 %: for a large transformer the DC model loses almost nothing in the branch itself. What it loses is the
reactive power and the losses, which no DC flow can show.

```python title="trafo_test_data.py"
--8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/trafo_test_data.py"
```

```octave title="trafo_test_data.m"
--8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/trafo_test_data.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 8

**(a) The DC estimate.** The second transformer is a phase shifter with a fixed angle of $30^\circ$ in series with
$x_2$, in parallel with $x_1$: the worked example with $P = 0$. Its formula leaves only the loop flow,

$$
F = \frac{\alpha}{x_1 + x_2} = \frac{\pi/6}{0.24} = 2.182\ \text{pu},
$$

218 MW on 100 MVA (`vector_group_loop.dc_estimate`, which calls `pst_flows.two_path_flows` with $P = 0$).

**(b) The phasors.** Around the loop the two ideal transformers produce voltages $1$ and $e^{-j30^\circ}$ on the
110 kV side. Nothing is connected there, so the same current flows through both units, driven by the difference:

$$
|I| = \frac{|1 - e^{j30^\circ}|}{x_1 + x_2} = \frac{2 \sin 15^\circ}{0.24} = \frac{0.5176}{0.24} = 2.157\ \text{pu},
$$

215.7 % of each unit's rating with no load at all. The 110 kV bus sits halfway between the two internal
voltages, at $\cos 15^\circ = 0.9659$ pu and $-15^\circ$. The complex power entering the YNyn0 unit is
$P = \sin 30^\circ / 0.24 = 2.0833$ pu and $Q = |I|^2 x_1 = 0.5582$ pu; the shifted unit returns the same $P$ to the
220 kV bus and also absorbs $0.5582$ pu. The active power only goes round the loop, while the grid supplies
$2 \times 0.5582$ pu of reactive power.

**(c) pandapower.** `vector_group_loop.pandapower_loop(30)` builds the two units (`vk_percent = 12`, no losses,
`shift_degree = 30` on the second) and runs `runpp(net, calculate_voltage_angles=True)`: $p_{hv} = 208.3$ MW into
the first unit and $-208.3$ MW on the second, $q_{hv} = 55.8$ Mvar into each, `loading_percent` 215.7 % for both
and the 110 kV bus at 0.9659 pu. The test checks every one of these against the phasor solution to $10^{-6}$.
`True` is pandapower 3's default; with `calculate_voltage_angles=False` it drops the shift, sees two plain
parallel reactances and reports a loading of 0 % on both units, as any model built without vector groups would.

**(d) A 150° shift** (Dyn5 against YNyn0). The DC estimate is $(5\pi/6)/0.24 = 10.908$ pu; the exact current is
$2 \sin 75^\circ / 0.24 = 8.049$ pu, 804.9 % of each unit, and pandapower gives the same 804.9 % with the 110 kV
bus at 0.2588 pu. The DC formula is the small-angle form of two different things: the current
$2 \sin(\alpha/2)/(x_1 + x_2)$ and the active power $\sin\alpha/(x_1 + x_2)$, both close to $\alpha/(x_1 + x_2)$ only
while $\alpha$ is small. At $30^\circ$ the DC value is 1.2 % above the current; at $150^\circ$ ($2.618$ rad) it is
36 % above it, and it is wrong in kind too: the active power is $\sin 150^\circ / 0.24 = 2.0833$ pu, the same as at
$30^\circ$, and the rest of the current is reactive, $7.7751$ pu into each unit (777.5 Mvar in pandapower).

Either way the units trip on overload with no load connected. Grid models usually leave the $30^\circ$ shifts
out of the positive-sequence data, because in a correctly built network they cancel around every loop. A busbar
coupling that puts two units of different vector groups in parallel breaks that assumption, and a model
without the shifts sees two harmless parallel reactances. Such a coupling must therefore be excluded by rule
from the actions a topology optimizer may propose, not left to a flow check that cannot see it.

The SPICE netlist is the loop of (b). The reactances are given in per unit, so it runs at $\omega = 1$ rad/s,
where $x = 0.12$ pu is an inductance of 0.12 H. Two sources, $1\angle 0^\circ$ and $1\angle -30^\circ$, are the
internal voltages of the two units, each behind its reactance, and they meet at the 110 kV bus `lv`. The table
gives the circulating current `i(vm1)` $= 2.157$ pu, with `i(vm2)` the same current coming back through the
other unit, and the bus at `v(lv)` $= 0.9659\angle -15^\circ$ pu. Change `-30` to `-150` for the shift of (d): the
current rises to 8.049 pu and the bus drops to 0.2588 pu.

--8<-- "includes/spice-tip.md"

=== "SPICE"

    ```spice
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/vector_group_loop.cir"
    ```

=== "Python"

    ```python title="vector_group_loop.py"
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/vector_group_loop.py"
    ```

=== "Octave"

    ```octave title="vector_group_loop.m"
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/vector_group_loop.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 9

**(a) Coupling.** The coupling coefficient is

$$
k = \frac{M}{\sqrt{L_1 L_2}} = \frac{12.797}{\sqrt{320 \cdot 0.512}} = \frac{12.797}{12.8} = 0.99977,
$$

and $\sqrt{L_1/L_2} = \sqrt{625} = 25$, the ratio of the rated voltages: the inductance of a coil grows with the
square of its turns, so the square root of the inductance ratio is the turns ratio. The coupling falls short
of 1 by 0.023 %.

**(b) T equivalent.** Referred to the 10 kV side with $a = 25$, the leakage inductances are
$L_1 - aM = 320 - 319.925 = 0.075$ H and $a^2 L_2 - aM = 320 - 319.925 = 0.075$ H, 75.00 mH each, or
$\omega L = 23.56\ \Omega$ at 50 Hz; the magnetizing inductance is $aM = 319.925$ H, or $100.51$ kΩ. A coupling
that rounds to 1 still leaves 75 mH of leakage on each side, because the leakage is the small difference of
two large inductances.

**(c) Short circuit and no load.** With the 400 V side short-circuited, the 10 kV side sees

$$
X_{sc} = \omega\left(L_1 - \frac{M^2}{L_2}\right) = 47.12\ \Omega,
$$

which is the T equivalent's first leakage in series with the second leakage in parallel with the
magnetizing reactance: $23.56 + 23.56 \parallel 100\,510 \approx 47.12\ \Omega$ (the test checks the identity).
The base impedance is $10^2/0.1 = 1\,000\ \Omega$, so $x_{sc} = 0.0471$ pu, a typical value for a distribution
transformer. With the 400 V side open, the 10 kV side draws $V_1/(\omega L_1) = 0.0995$ A, 0.99 % of the 10 A
rated current. A gap of 0.023 % between $k$ and 1 is thus what produces a short-circuit reactance of 4.7 % and
a magnetizing current of 1 %: the two numbers that the short-circuit and open-circuit tests of Exercise 7
measure.

**(d) Loaded.** With $Z = 1.6\ \Omega$ on the 400 V side and 10 kV applied, the mesh equations

$$
V_1 = j\omega L_1 I_1 - j\omega M I_2, \qquad 0 = -j\omega M I_1 + (j\omega L_2 + Z) I_2
$$

give $I_1 = 9.989\angle -3.27^\circ$ A, $I_2 = 249.664\angle -2.70^\circ$ A and
$V_2 = Z I_2 = 399.463\angle -2.70^\circ$ V, 0.134 % below 400 V. The ideal transformer gives 10 A, 250 A and
400 V. The model that keeps only the series reactance, $I_1 = V_1/(jX_{sc} + a^2 Z)$, gives
$I_1 = 9.989\angle -2.70^\circ$ A and $V_2 = 399.557$ V. Both magnitudes of $I_1$ agree to four digits; their
angles differ by $0.57^\circ$, which is the magnetizing current the series model drops: $0.0995$ A at $-90^\circ$
against $9.989$ A, an angle of $0.0995/9.989$ rad $= 0.57^\circ$. The coupled coils, the T equivalent and the
series reactance are the same transformer to within a few tenths of a percent at rated load; the DC model keeps
only $x_{sc}$ (divided by the ratio, Exercise 2), and what it gives up are the 0.13 % voltage drop and the
1 % magnetizing current, both reactive-power effects.

The SPICE netlist is the loaded transformer of (d): the coils $L_1$ and $L_2$ coupled by `K1` $= 0.99977$, 10 kV
applied and $1.6\ \Omega$ on the 400 V side. Its table gives `i(vm1)` $= I_1 = 9.989\angle -3.27^\circ$ A,
`i(vm2)` $= I_2 = 249.664\angle -2.70^\circ$ A and `v(2)` $= V_2 = 399.463\angle -2.70^\circ$ V. Change the load to
`1u` to short-circuit the 400 V side: 10 kV drives 212.2 A, so $|V_1/I_1| = X_{sc} = 47.12\ \Omega$, as in (c).
Change it to `1e12` to open the 400 V side: $I_1$ is the no-load current, 0.0995 A at $-90^\circ$. Change `K1` to
1: $V_2$ becomes exactly 400 V, but $I_1 = 10.0005\angle -0.57^\circ$ A. Perfect coupling removes the leakage, not
the magnetizing current; only an infinite $L_1$ removes that too, which is the ideal transformer of Exercise 1.

=== "SPICE"

    ```spice
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/coupled_coil_transformer.cir"
    ```

=== "Python"

    ```python title="coupled_coil_transformer.py"
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/coupled_coil_transformer.py"
    ```

=== "Octave"

    ```octave title="coupled_coil_transformer.m"
    --8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/coupled_coil_transformer.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 10

**(a) Rating and currents.** As a two-winding transformer, the 180 kV winding is rated
$225\ \text{MVA}/(\sqrt{3} \cdot 180\ \text{kV}) = 721.7$ A and the 220 kV winding 590.5 A. Reconnected, the
180 kV winding becomes the series winding between the 400 kV and the 220 kV terminals, and the 220 kV winding
becomes the common winding, from the 220 kV terminal to neutral. The 400 kV terminal current is the series
winding's current, so with that winding at its rated 721.7 A the autotransformer is rated

$$
S = \sqrt{3} \cdot 400\ \text{kV} \cdot 721.7\ \text{A} = 225 \cdot \frac{400}{180} = 500\ \text{MVA}.
$$

At the 220 kV terminal the current is 1312.2 A. The common winding carries the difference of the two terminal
currents, $1312.2 - 721.7 = 590.5$ A, exactly its own rating: every winding works at its rated current, and the
same copper and iron now carry 500 MVA instead of 225.

**(b) Conduction and induction.** The series winding's current flows from one terminal to the other without
being transformed. The part passed by conduction is $S\,V_L/V_H = 500 \cdot 220/400 = 275$ MVA, and the part
passed by induction is $S\,(1 - V_L/V_H) = 225$ MVA, the two-winding rating. The closer the ratio is to 1, the
less power is transformed, which is why 400/220 kV interconnections, which do not need the isolation between
windings, are built as autotransformers.

**(c) Reactance.** With the 220 kV terminal short-circuited, the common winding is shorted and the voltage
applied at 400 kV appears across the series winding alone: the short-circuit test of the original transformer
from its 180 kV side. Its reactance there is $0.12 \cdot 180^2/225 = 17.28\ \Omega$, and since the 400 kV terminal
current is the series winding's current, the 400 kV terminal sees the same 17.28 Ω. On the autotransformer's
own base, $Z_\text{base} = 400^2/500 = 320\ \Omega$, so

$$
x = \frac{17.28}{320} = 0.0540\ \text{pu} = 0.12 \left(1 - \frac{220}{400}\right),
$$

and on 100 MVA $x = 0.0540 \cdot 100/500 = 0.0108$ pu. A two-winding 400/220 kV transformer of the same
500 MVA with $x = 0.12$ pu has $0.12 \cdot 320 = 38.40\ \Omega$, or 0.0240 pu on 100 MVA: the autotransformer
has less than half its reactance.

**(d) In parallel.** Between the same two buses the DC model shares the flow in inverse proportion to the
reactances: $600 \cdot 0.024/(0.0108 + 0.024) = 413.8$ MW (69.0 %) through the autotransformer and 186.2 MW
(31.0 %) through the other unit (the test reproduces the split with `nodal_solve`). At unity power factor and
1 pu voltage the DC flow in MW is the loading in MVA, so the autotransformer reaches its 500 MVA at a total of
725.0 MW, while the other unit carries 225.0 MW, less than half its rating. Two units of 500 MVA cannot carry
1000 MW together: the low-reactance branch attracts the flow and limits the pair. Evening out the loading
takes a series reactance or a phase shifter on the autotransformer's path, or a different topology, which is
the kind of choice the chapter's worked example and ToOp's PST actions make.

```python title="autotransformer_rating.py"
--8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/autotransformer_rating.py"
```

```octave title="autotransformer_rating.m"
--8<-- "docs/part-2-circuits/ch11-transformers-psts-hvdc/src/autotransformer_rating.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch11-transformers-psts-hvdc/src){ target="_blank" } to see or download all the files of this chapter.
