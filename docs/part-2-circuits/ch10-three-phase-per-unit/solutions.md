# Chapter 10 – Solutions

Solutions of the Lab and the Exercises of [Chapter 10](index.md). Try each task before reading its solution. The
code is in the chapter's `src` folder: [`per_unit.py`](src/per_unit.py) (bases, change of base, the branch table
and the MW limit of the lab, Exercise 4), [`three_phase.py`](src/three_phase.py) (balanced phasors, the wye load,
instantaneous power, the relay impedance and the symmetrical components of Exercises 1, 2, 3 and 5),
[`sym_components.m`](src/sym_components.m) (Exercise 5 in Octave, as the statement asks), and
[`three_zones.py`](src/three_zones.py) with [`three_zones.m`](src/three_zones.m) (the three voltage zones of
Exercise 6), [`bus_stiffness.py`](src/bus_stiffness.py) with [`bus_stiffness.m`](src/bus_stiffness.m) (a bus
behind its short-circuit power, Exercise 7), and [`unbalanced_wye.py`](src/unbalanced_wye.py) with
[`unbalanced_wye.m`](src/unbalanced_wye.m) (the unbalanced load of Exercise 8). Each Python module
prints every number quoted below when run as a script; the worked examples run live in
[examples.ipynb](src/examples.ipynb). The GeoGebra steps were not run here: for them the solution gives the
construction and the values it must show, checked numerically.

## Lab

1. **GeoGebra: line and phase voltages.** With $V_a = 1$, $V_b = e^{-j120^\circ}$ and $V_c = e^{j120^\circ}$, the
   difference $V_{ab} = V_a - V_b = 1 - (-\tfrac12 - j\tfrac{\sqrt3}{2}) = \tfrac32 + j\tfrac{\sqrt3}{2}$ has
   magnitude $\sqrt{9/4 + 3/4} = \sqrt3$ and argument $\arctan(\tfrac{\sqrt3}{2} / \tfrac32) = 30^\circ$:
   `abs(V_ab)` shows 1.7321 and `arg(V_ab)` shows $30^\circ$ (`three_phase.line_voltages(balanced_set())`). The
   geometry is the isosceles triangle $V_a$, $V_b$, $V_{ab}$ with a $120^\circ$ apex: the base is $2 \sin 60^\circ = \sqrt3$
   times the side, and the base is tilted $30^\circ$ from $V_a$, halfway between $V_a$ and $-V_b$. The same holds for
   $V_{bc}$ and $V_{ca}$, each $120^\circ$ further on, so line voltages are also a balanced set, $\sqrt3$ larger and
   $30^\circ$ ahead of the phase voltages. *(Construction not run here.)*
2. **GeoGebra: balanced currents.** `I_a = V_a (cos(-φ) + i sin(-φ))` and its two companions form a balanced set
   rotated by $-\varphi$, so $I_a + I_b + I_c = (1 + a^2 + a)\, e^{-j\varphi} = 0$ for every `φ`: the neutral carries
   nothing (numerically $4 \times 10^{-16}$ for $\varphi = 30^\circ$). The angle between each voltage and its
   current is the same $\varphi$ in all three phases (`balanced_set()[1] / balanced_set(1, -phi)[1]` is at
   $\varphi$), which is why one power factor describes the whole load and why the per-phase equivalent circuit
   of a balanced system loses nothing. *(Construction not run here.)*
3. **The per-unit branch table.** `per_unit.branch_table()` adds the columns to the branch list:

    ```python title="per_unit.py (branch table)"
    --8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/per_unit.py:table"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.

    | Branch | $Z_{\text{base}}$ ($\Omega$) | $r_{\text{pu}}$ | $x_{\text{pu}}$ | limit (MW) |
    |---|---|---|---|---|
    | 380 kV line, 150 km, 2 000 A | 1 444 | 0.0031 | 0.0312 | 1 316.4 |
    | 220 kV line, 100 km, 1 000 A | 484 | 0.0124 | 0.0826 | 381.1 |
    | 110 kV cable, 20 km, 600 A | 121 | 0.0083 | 0.0198 | 114.3 |

    Two things the table teaches. First, the 380 kV line is 45 $\Omega$ of reactance and the cable 2.4 $\Omega$,
    yet in per unit the cable is "closer" to the line than the ohms suggest, because the base impedance falls
    with the square of the voltage: per unit measures a branch against what its own voltage level can carry.
    Second, the 220 kV line reproduces the worked example ($x_{\text{pu}} = 0.0826$).
4. **ToOp's formula.** `value * limit_voltage * 1e-3 * math.sqrt(3)` is $\sqrt3\, V_{LL} I$ with `value` in
   ampere and `limit_voltage` in kilovolt: A × kV = kVA, and `1e-3` turns kVA into MVA, so the result is the
   three-phase apparent power in MVA at the current limit, used as a MW limit at unity power factor (the
   `dc_power_factor` of Chapter 9). The `p_limit_mw` column uses the same product in the same units and agrees to
   machine precision (`test_toop_formula_matches_table`). The factor $\sqrt3$ is there because the limit is a
   line current and the voltage a line-to-line value; with phase voltages it would be $3 V_{\text{ph}} I$.

## Exercise 1

The phase voltage is $V_{\text{ph}} = 400 / \sqrt3 = 230.94$ V and $|Z_Y| = \sqrt{30^2 + 40^2} = 50\ \Omega$ at
$53.13^\circ$, so the line current (equal to the phase current in a wye) is
$I_L = 230.94 / 50 = 4.619$ A, lagging its phase voltage by $53.13^\circ$. The total power is three times the
per-phase power:

$$
S = 3\, |I_L|^2 Z_Y = 3 \times 21.33 \times (30 + j40) = 1920 + j2560\ \text{VA},
\qquad |S| = 3200\ \text{VA} = \sqrt3 \times 400 \times 4.619 .
$$

$P = 1920$ W, $Q = 2560$ var, power factor $0.6$ lagging. The equivalent delta impedance is $Z_\Delta = 3 Z_Y = 90 + j120\ \Omega$:
a delta branch sees the line voltage, $\sqrt3$ times larger, and carries the phase current, $1/\sqrt3$ of the
line current, so it must be 3 times the wye impedance to draw the same power (`three_phase.wye_load`).

## Exercise 2

For a balanced load, $p_a(t) = VI\cos\varphi + VI\cos(2\omega t - \varphi)$ as in Chapter 9, Exercise 3, and $p_b$,
$p_c$ are the same expression with $\omega t$ shifted by $\mp 120^\circ$, so their pulsating terms are shifted by
$\mp 240^\circ$, that is by $\pm 120^\circ$: three equal cosines $120^\circ$ apart, which add to zero, as the
phasors of lab step 2 do. What remains is $p_a + p_b + p_c = 3 VI \cos\varphi$, constant.
`three_phase.instantaneous_power(230, 10, 30)` samples one period: each phase power swings by $\pm 2300$ W
around its mean while the total stays at $5975.6$ W to nine digits (min and max are both 5 975.6 W,
against $3 \times 230 \times 10 \times \cos 30^\circ = 5975.6$ W). This is the mechanical reason for three-phase
transmission: a three-phase generator delivers constant torque, a single-phase one pulsates at 100 Hz.
The figure in `examples.ipynb` shows the three pulsating curves and the flat total (not saved).

The SPICE netlist builds the circuit itself: a balanced 230 V, 50 Hz source feeding three RL loads of
$23\ \Omega$ at $30^\circ$, so that each phase draws 10 A, simulated over one period. Nodes `pa`, `pb`, `pc` carry
each phase's instantaneous power in watts and `p` their sum. The `.meas` lines give $p_a$ between $-308.1$ and
$4\,291.9$ W, a swing of $\pm 2300$ W, while the minimum and maximum of the total are both 5 975.6 W. Change
`phi` to 60 and the total drops to $3 \times 230 \times 10 \times \cos 60^\circ = 3450$ W, still flat. Change `kc`
to 2, so that phase $c$ draws only 5 A, and the total pulsates at 100 Hz by $\pm 1150$ W: the constant total
needs a balanced load.

--8<-- "includes/spice-tip.md"

```spice
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/three_phase_power.cir"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 3

$V_{\text{ph}} = 380 / \sqrt3 = 219.39$ kV, so $|Z| = V_{\text{ph}} / I = 219\,393 / 1000 = 219.4\ \Omega$. The angle
is $\operatorname{atan2}(200, 600) = 18.43^\circ$, hence

$$
R = 219.4 \cos 18.43^\circ = 208.1\ \Omega, \qquad X = 219.4 \sin 18.43^\circ = 69.4\ \Omega
$$

(`three_phase.relay_impedance(380, 1000, 600, 200)`). Two remarks on the model. The impedance angle is the
angle of $S = P + jQ$, which is the angle of $V I^*$ and therefore of $V/I$: $\operatorname{atan2}(Q, P)$ is
exactly the impedance angle, and it is positive (inductive) for a lagging load. And the magnitude uses the phase
voltage because a distance relay measures phase voltage over phase current; using $V_{LL}$ would overstate $|Z|$
by $\sqrt3$, the same factor as in lab step 4.

## Exercise 4

Change of base at the same voltage: $x = 0.15 \times 100 / 1600 = 0.009375$ pu, under one percent. The
transformer looks small on the system base because 100 MVA is a small load for a 1 600 MVA unit; the ohms did
not change.

Why the side does not matter: let the ratio be $380/110$ kV with bases $V_{\text{HV}} = 380$ kV and
$V_{\text{LV}} = 110$ kV, chosen through the turns ratio, and the same $S_{\text{base}}$ on both sides. An ohmic
reactance $X_{\text{HV}}$ on the high-voltage side is $X_{\text{LV}} = X_{\text{HV}} (110/380)^2$ referred to the
low-voltage side (Chapter 11, Exercise 1), while the base impedances are in the ratio
$Z_{\text{base,HV}} / Z_{\text{base,LV}} = (380/110)^2$: 90.25 $\Omega$ against 7.5625 $\Omega$ on 1 600 MVA, a
ratio of 11.934 = $(380/110)^2$ (`per_unit.main`). Dividing, $X_{\text{HV}} / Z_{\text{base,HV}} = X_{\text{LV}} / Z_{\text{base,LV}}$:
the referral factor and the base factor are the same $(V_{\text{HV}}/V_{\text{LV}})^2$ and cancel. In per unit the
ideal transformer disappears from the circuit; `test_exercise_4_change_of_base_is_independent_of_side` checks
the two routes to 0.009375. The argument fails as soon as the voltage bases are not in the turns ratio (an
off-nominal tap, say): then a residual ratio stays in the model, which is what ToOp's $x/\rho$ in Chapter 11
accounts for.

## Exercise 5

With $a = e^{j120^\circ}$ and $V_{abc} = (1,\ 0.9 a^2,\ a)$, $A^{-1} = \tfrac13 \begin{bmatrix} 1 & 1 & 1 \\ 1 & a & a^2 \\ 1 & a^2 & a \end{bmatrix}$
gives

$$
V_0 = \tfrac13 (1 + 0.9 a^2 + a) = -\tfrac{0.1}{3} a^2, \quad
V_1 = \tfrac13 (1 + 0.9 a^3 + a^3) = \tfrac{2.9}{3}, \quad
V_2 = \tfrac13 (1 + 0.9 a^4 + a^2) = -\tfrac{0.1}{3} a,
$$

using $a^3 = 1$ and $1 + a + a^2 = 0$: $|V_1| = 0.9667$ and $|V_0| = |V_2| = 0.0333$ pu. The 10 % dip of one phase is
mostly a 3.3 % loss of positive sequence plus equal 3.3 % zero and negative sequences, which is how protection
sees an unbalance. `sym_components.m` is the Octave solution the statement asks for; `three_phase.symmetrical_components`
gives the same numbers in Python and `examples.ipynb` runs it.

```octave title="sym_components.m"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/sym_components.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 6

**(a) Bases and per-unit elements.** A voltage base crosses a transformer by its turns ratio, not by the
grid's nominal voltage. From 380 kV in the line zone, the 20/400 kV step-up transformer gives
$380 \times 20/400 = 19$ kV in the generator zone, and the 380/110 kV transformer gives 110 kV in the load zone.
On 100 MVA the base impedances are 3.61, 1 444 and 121 $\Omega$ and the base currents 3 038.7, 151.9 and
524.9 A. The generator's nominal 20 kV is therefore $20/19 = 1.0526$ pu: the first sign that something does not
match.

The step-up transformer's 0.14 pu is on its own 600 MVA and its own 400 kV nameplate, so both the power and the
voltage of its base change:

$$
x_{T1} = 0.14 \left(\frac{400}{380}\right)^2 \frac{100}{600} = 0.0259, \qquad
z_\text{line} = \frac{(0.03 + j0.3) \times 120}{380^2/100} = \frac{3.6 + j36}{1444} = 0.0025 + j0.0249, \qquad
x_{T2} = 0.12 \times \frac{100}{300} = 0.0400 \text{ pu}.
$$

The second transformer's nameplate matches the bases, so only its power changes (`per_unit.change_base` does
both moves).

**(b) Currents, generator voltage and power.** With the load bus at $1\angle 0^\circ$ pu,
$S = 200 + j96.86$ MVA is $2.0 + j0.9686$ pu and $I = (S/V)^* = 2.0 - j0.9686$ pu, $|I| = 2.2222$ pu. In per unit
the ideal transformers have disappeared, so this one current flows through all three zones; each zone turns it
into ampere with its own base current: 6 752.6 A at the generator, 337.6 A in the line and 1 166.4 A at the load
(check: $200 / (\sqrt3 \times 110 \times 0.9) = 1\,166.4$ A). The generator voltage is

$$
V_G = 1 + (2.0 - j0.9686)(j0.0259 + 0.0025 + j0.0249 + j0.0400) = 1.1075\angle 9.31^\circ \text{ pu},
$$

$1.1075 \times 19 = 21.043$ kV, $9.31^\circ$ ahead of the load bus, and the generator delivers
$S_G = V_G I^* = 201.23 + j141.70$ MVA: 1.23 MW lost in the line resistance and 44.83 Mvar absorbed by the three
reactances. The 1.1075 pu looks alarming only because the base is 19 kV; on the generator's own 20 kV it is
1.052.

**(c) The same grid in pandapower.** `build_net` creates buses at 20, 380, 380 and 110 kV, the two
transformers with `vk_percent` 14 and 12 and no losses, the line without capacitance, and the load; the
generator is the slack (`ext_grid`), and `pandapower_solution` searches its voltage setpoint with
`scipy.optimize.brentq` until the load bus sits at 1.0 pu, which is what the generator's voltage regulator
would do. The rows of `net._ppc["branch"]` (found through `net._pd2ppc_lookups["branch"]`) read:

| Branch | `TAP` | `BR_R` | `BR_X` |
|---|---|---|---|
| Step-up transformer | 1.0526 | 0.0000 | 0.0233 |
| Line | 1.0000 | 0.0025 | 0.0249 |
| 380/110 kV transformer | 1.0000 | 0.0000 | 0.0400 |

pandapower does not choose bases through turns ratios: each bus's base is its own nominal voltage, 20 kV at the
generator. The step-up transformer's ratio, 400/20, no longer equals the ratio of the bases at its ends,
380/20, and what is left over, $\tau = (400/20) / (380/20) = 400/380 = 1.0526$, stays in the model as an ideal
transformer at the high-voltage end: an off-nominal ratio, although the transformer has no tap changer and
sits at its neutral position. The reactance is put in per unit on the low-voltage side, where nameplate and bus
agree, so only the power changes: $0.14 \times 100/600 = 0.0233$. Referred through the ideal transformer to the
380 kV side it is $\tau^2 \times 0.0233 = 0.0259$, the value of (a). The two models are the same network
bookkept in two ways: by hand the mismatch went into the 19 kV base, in pandapower into $\tau$. That is why the
generator bus comes out at 1.0521 pu of 20 kV $= 21.043$ kV, $9.31^\circ$ ahead of the load bus, with the same
6 752.6, 337.6 and 1 166.4 A and the same $201.23 + j141.70$ MVA (`test_pandapower_gives_the_same_kilovolts_and_amperes`).

This is where off-nominal ratios come from in real grid data: a 400 kV transformer on a 380 kV grid, a 21 kV
generator transformer on a 20 kV bus. They are the $\tau$ of the branch model in
[Chapter 14](../../part-3-power-systems/ch14-component-models/index.md) and the $\rho$ of ToOp's $x/\rho$ in
[Chapter 11](../ch11-transformers-psts-hvdc/index.md), Exercise 2, and they are what breaks the argument of
Exercise 4: once the voltage bases are not in the turns ratio, the ideal transformer no longer disappears.

```python title="three_zones.py (per unit by hand)"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/three_zones.py:per_unit"
```

```python title="three_zones.py (pandapower)"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/three_zones.py:pandapower"
```

`three_zones.m` solves (a) and (b) in Octave. Part (c) has no Octave version here; MATPOWER is the Octave route
for it, since its branch matrix has the same `TAP` and `BR_X` columns as pandapower's `_ppc`.

```octave title="three_zones.m"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/three_zones.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 7

**(a) The Thevenin impedance.** A bolted three-phase fault at the bus short-circuits the Thevenin impedance, so
the fault current is $1/|z_\text{th}|$ pu and the short-circuit power is $S_k'' = S_{\text{base}}/|z_\text{th}|$.
Read backwards, $|z_\text{th}| = 100/2\,500 = 0.04$ pu, and with $x = 8r$,
$r = 0.04/\sqrt{1 + 8^2} = 0.00496$ and $x = 0.03969$ pu. On $Z_{\text{base}} = 110^2/100 = 121\ \Omega$ that is
$z_\text{th} = 0.600 + j4.803\ \Omega$. One number, the short-circuit power, summarises the whole grid behind the
bus.

**(b) The load.** With $S = 0.8 + j0.4$ pu the bus voltage solves $V = 1 - z_\text{th}(S/V)^*$, an equation in
$V$ because a constant-power load draws more current as the voltage falls. Started at $V = 1$, the iteration
converges to $|V| = 0.9793$ pu at $-1.74^\circ$, a drop of 0.0207 pu. The first iterate already
gives the classical estimate: with $V \approx 1$, $1 - V \approx z_\text{th} S^* = (rP + xQ) + j(xP - rQ)$, and the
real part $rP + xQ = 0.0040 + 0.0159 = 0.0198$ pu is the magnitude drop. Two lessons: the reactive term is four
times the active one, because $X/R = 8$ (on transmission grids voltage follows reactive power), and the
estimate falls short by 4 % because it ignores the extra current at the lower voltage.

**(c) The capacitor bank.** A Y-connected bank has each capacitor on the phase voltage, so
$Q = 3\,\omega C_Y (V_{LL}/\sqrt3)^2 = \omega C_Y V_{LL}^2$ and

$$
C_Y = \frac{Q}{\omega V_{LL}^2} = \frac{40 \times 10^6}{2\pi \cdot 50 \cdot (110 \times 10^3)^2} = 10.52\ \mu\text{F},
\qquad C_\Delta = \frac{C_Y}{3} = 3.51\ \mu\text{F}
$$

per phase: in Δ each capacitor sees the line voltage, $\sqrt3$ times larger, and the reactive power goes with
its square. As a constant susceptance the bank is $b = 40/100 = 0.4$ pu, drawing $jbV$ from the bus, so the
iteration becomes $V = 1 - z_\text{th}\left[(S/V)^* + jbV\right]$. It converges to $|V| = 0.9954$ pu at
$-1.83^\circ$, and the bank delivers $b|V|^2 = 0.4 \times 0.9954^2 = 39.63$ Mvar, not its rated 40, because its
output falls with the square of the voltage. The rise is $0.9954 - 0.9793 = 0.0161$ pu, against
$Q/S_k'' = 40/2\,500 = 0.016$: with $x \approx |z_\text{th}|$, the rise $x\,\Delta Q$ in per unit is
$\Delta Q / S_k''$, the rule of thumb of every grid planner.

**(d) The weak bus.** At $S_k'' = 500$ MVA, $z_\text{th} = 0.02481 + j0.19846$ pu $= 3.002 + j24.013\ \Omega$, five
times larger. The same load pulls the bus to $|V| = 0.8714$ pu at $-9.83^\circ$, a drop of 0.1286 pu, and the
linear estimate $rP + xQ = 0.0992$ is now 23 % short: at this impedance the load is a sizeable fraction of what
the bus can deliver, and the nonlinearity shows. With the bank the bus recovers to 0.9590 pu at $-9.48^\circ$;
the bank delivers 36.79 Mvar and raises the voltage by 0.0876 pu, against $40/500 = 0.08$, 5.4 times the rise on
the strong bus (`bus_stiffness.main`).

Splitting a station into two halves leaves each half with only the lines and transformers connected to it, so
each half has a larger Thevenin impedance and a smaller $S_k''$ than the joined bus. Switching the same bank or
the same load on one half then moves its voltage by about $Q/S_k''$ of that half, several times more than
before. A DC power flow does not see this at all: it has no voltage magnitudes. ToOp's AC validation does
([Chapter 19](../../part-3-power-systems/ch19-operational-security/index.md)): it can count voltage jumps above
5 %, and the bank's 0.0876 pu on the weak bus would be one, while its 0.0161 pu on the strong bus would not. The
same short-circuit power is what
[Chapter 20](../../part-3-power-systems/ch20-protection-short-circuit/index.md) computes for protection: a weak
bus is also one with low fault currents.

```python title="bus_stiffness.py"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/bus_stiffness.py"
```

```octave title="bus_stiffness.m"
--8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/bus_stiffness.m"
```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.

## Exercise 8

**(a) The star point.** Without a neutral wire the star point N of the load is a node of its own, and Kirchhoff's
current law there gives one equation, $\sum_k (V_k - V_N) Y_k = 0$, so $V_N = \sum_k V_k Y_k / \sum_k Y_k$. Here
$Y_a = Y_b = Y$ and $Y_c = Y/2$, all at the same angle, and $V_a + V_b = -V_c$, so

$$
V_N = \frac{Y (V_a + V_b) + \tfrac12 Y V_c}{\tfrac52 Y} = \frac{-\tfrac12 V_c}{\tfrac52} = -\frac{V_c}{5}
= -\frac{230.94\angle 120^\circ}{5} = 46.19\angle -60^\circ\ \text{V}.
$$

The impedances' common angle cancels: only their ratios move the star point, and it moves away from the phase
with the larger impedance.

**(b) Currents, voltages and power.** Each phase of the load sees $V_k - V_N$: 211.7 V on phases $a$ and $b$
and $|V_c + V_c/5| = 1.2 \times 230.94 = 277.1$ V on phase $c$, 20 % above its rated phase voltage. The line
currents $I_k = (V_k - V_N)/Z_k$ are $I_a = 10.58\angle -25.98^\circ$, $I_b = 10.58\angle -167.76^\circ$ and
$I_c = 6.93\angle 83.13^\circ$ A, and they add to zero. The total complex power is
$S = \sum_k (V_k - V_N) I_k^* = 5.12 + j3.84$ kVA, $|S| = 6.40$ kVA, at power factor 0.8 since every phase has
the same angle.

**(c) Sequence components.** With $I_{012} = A^{-1} I_{abc}$ as in Exercise 5: $I_0 = 0$, $|I_1| = 9.24$ A and
$|I_2| = 2.31$ A, a ratio $|I_2|/|I_1| = 0.25$. The zero sequence is $\tfrac13(I_a + I_b + I_c)$, and on three
wires the currents must add to zero, so an unbalanced load without neutral can only produce a negative
sequence. It is the negative-sequence current that heats rotating machines and that protection relays watch
for.

**(d) With the neutral.** Now $V_N = 0$ and each phase sees its own 230.94 V: $|I_a| = |I_b| = 11.55$ A and
$|I_c| = 5.77$ A, and the neutral carries $I_a + I_b + I_c$, of magnitude 5.77 A (at $-96.87^\circ$). The power
rises to $5.33 + j4.00$ kVA, $|S| = 6.67$ kVA: phases $a$ and $b$ get their full voltage back, phase $c$ loses
the overvoltage. The neutral wire holds the phase voltages at the source's; without it the load decides them.

**(e) The balanced model.** A balanced load drawing $|S| = 6.40$ kVA at 400 V draws
$6\,400/(\sqrt3 \times 400) = 9.24$ A in every line, 12.7 % below the 10.58 A that phases $a$ and $b$ actually
carry. The 9.24 A is no coincidence: it is $|I_1|$. With a balanced source only the positive sequence of the
current exchanges power with it ($S = 3 V_1 I_1^*$, since $V_0 = V_2 = 0$), so a balanced per-phase model of the
same power reproduces the positive sequence and nothing else; with the neutral it gives 9.62 A, again
$|I_1|$ (`unbalanced_wye.main`). ToOp's power flows, DC or AC, are positive-sequence models of this kind, and so
are the grid models they read: they assume the transmission grid is balanced, which it nearly is, because
loads are aggregated over many customers and phases. The negative sequence and the worst phase current are
left to the distribution grid and to protection.

The SPICE netlist is the three-wire circuit of (a)–(b) at 50 Hz, each impedance a resistor in series with an
inductor, and the star point tied to ground through 1 GΩ only so that the solver has a reference. Its table
gives the star point `v(n)` $= 46.19\angle -60^\circ$ V, the line currents `i(vma)`, `i(vmb)`, `i(vmc)`
($I_a = 10.58\angle -25.98^\circ$ A) and the voltages across the load phases at nodes `ua`, `ub`, `uc`
(277.1 V on phase $c$). Delete the `*` in front of `Vneutral` to connect the neutral wire of (d): `v(n)` drops
to 0, the line currents become 11.55, 11.55 and 5.77 A, and `i(vneutral)` is the neutral current,
$5.77\angle -96.87^\circ$ A.

=== "SPICE"

    ```spice
    --8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/unbalanced_wye.cir"
    ```

=== "Python"

    ```python title="unbalanced_wye.py"
    --8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/unbalanced_wye.py"
    ```

=== "Octave"

    ```octave title="unbalanced_wye.m"
    --8<-- "docs/part-2-circuits/ch10-three-phase-per-unit/src/unbalanced_wye.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch10-three-phase-per-unit/src){ target="_blank" } to see or download all the files of this chapter.
