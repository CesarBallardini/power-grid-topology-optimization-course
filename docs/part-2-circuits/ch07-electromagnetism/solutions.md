# Chapter 7 – Solutions

Solutions of the Lab and the Exercises of [Chapter 7](index.md). Try each task before reading its solution.
The code is in the chapter's `src` folder: [`coil_emf.py`](src/coil_emf.py) (the rotating coil, RMS values and
the sampling study; `python coil_emf.py` prints every number of the Lab answers and of Exercises 3 and 5),
[`conductor.py`](src/conductor.py) (`python conductor.py` prints those of Exercises 1, 2 and 4) and
[`coupled_coils.py`](src/coupled_coils.py) (`python coupled_coils.py` prints those of Exercise 6). The notebooks
[`examples.ipynb`](src/examples.ipynb), [`lab.ipynb`](src/lab.ipynb) and [`exercises.ipynb`](src/exercises.ipynb)
import these modules.

## Lab

1. **GeoGebra** (not run here; GeoGebra is interactive). Method: two sliders `ω` (say 1 to 10) and `t`
   (0 to 10, animated); the vector `Vector((0, 0), (cos(ω t), sin(ω t)))` is the coil normal, which makes an
   angle $\omega t$ with the field (taken along the $x$ axis); the point `(t, cos(ω t))` with *Trace on*
   draws the normalized flux $\Phi / (BA) = \cos\omega t$ as `t` runs, and `(t, ω sin(ω t))` draws the
   normalized EMF $e / (NBA) = -\,d(\cos\omega t)/dt = \omega \sin\omega t$. Expected picture: the EMF trace
   is zero where the flux trace is at a peak (the normal along the field) and largest where the flux crosses
   zero (the normal across the field, when the flux changes fastest). The EMF is shifted by a quarter period,
   $90^\circ$, with respect to the flux; raising `ω` raises the EMF amplitude in proportion and leaves the
   flux amplitude alone. The numeric check in `coil_emf.py`: $e(0) = 0$ where $\Phi(0) = 0.5$ Wb-turn is
   the maximum, and the mean of $\Phi(t)\, e(t)$ over a period is zero (the two are orthogonal).

2. **Flux and EMF of the coil.** With $N = 100$, $A = 0.01\ \text{m}^2$, $B = 0.5$ T and
   $\omega = 2\pi \cdot 50 = 314.16\ \text{rad/s}$ the flux linkage is $N\Phi = NBA\cos\omega t$ with peak
   $0.5$ Wb-turn, and $e = -N\, d\Phi/dt = NBA\omega \sin\omega t$ with peak $NBA\omega = 157.08$ V. Sampled
   at 1 000 points per period, `np.gradient` reproduces the analytic EMF within $0.49$ V ($3.1\cdot10^{-3}$ of
   the peak); the error is $1.6\cdot10^{-1}$ with 20 samples per period and $3.1\cdot10^{-2}$ with 100, so it
   falls as $1/n$: `np.gradient` is second order inside the window but first order at the two end points,
   where it uses one-sided differences, and the largest error sits there. Plotted together, the two EMF curves
   coincide and both are shifted by a quarter period with respect to the flux.

    ```python title="coil_emf.py: flux and EMF"
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coil_emf.py:emf"
    ```

    [Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch07-electromagnetism/src){ target="_blank" } to see or download all the files of this chapter.

3. **RMS.** Over one period (and over three) the sampled RMS of the EMF is $111.072$ V $= 157.08 / \sqrt2$. A
   150 Hz component $40 \sin 3\omega t$ has RMS $28.284$ V $= 40/\sqrt2$; the RMS of the sum is $114.617$ V,
   and $\sqrt{111.072^2 + 28.284^2} = 114.617$ V: the squares add. They add because the cross term
   $2\,\overline{e_1 e_3}$ vanishes, sinusoids of different frequencies being orthogonal over a whole number of
   periods of both (here one period of the fundamental holds three of the harmonic).

4. **Power into a resistor.** With $R = 100\ \Omega$ the instantaneous power $p(t) = e^2/R$ swings between 0
   and $246.74$ W ($= E_\text{peak}^2/R$) at 100 Hz, twice the frequency of the EMF, and its mean over a
   period is $123.37$ W, exactly $E_\text{RMS}^2/R = 111.072^2 / 100$. That is the definition of the RMS
   value: the DC voltage that would heat the same resistor at the same average rate. A DC calculation with
   $E_\text{RMS}$ gives the AC average power, which is why ratings and bills are in RMS volts and amperes.

    ```python title="coil_emf.py: RMS and mean power"
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coil_emf.py:rms"
    ```

## Exercise 1

$R = \rho L / A = 2.82\cdot10^{-8} \times 10^5 / (500\cdot10^{-6}) = 5.64\ \Omega$. At $I = 1\,000$ A the
Joule losses are $P = RI^2 = 5.64 \times 10^6\ \text{W} = 5.64$ MW, in one conductor (`conductor.py` prints
both numbers). Whether 5.64 MW is a lot depends on the power the conductor carries, which depends on the
voltage: that is Exercise 2.

```python title="conductor.py: losses"
--8<-- "docs/part-2-circuits/ch07-electromagnetism/src/conductor.py:losses"
```

## Exercise 2

The current that carries $P = 200$ MW at voltage $V$ is $I = P/V$: $1\,000$ A at 200 kV and $500$ A at
400 kV. Each of the two conductors dissipates $RI^2$, so the line loses $2RI^2 = 2 \times 5.64 \times 10^6 =
11.28$ MW (5.64 % of the power delivered) at 200 kV and $2 \times 5.64 \times 500^2 = 2.82$ MW (1.41 %) at
400 kV. Substituting $I = P/V$ gives the scaling law $P_\text{loss} = 2R P^2 / V^2$: for a fixed power and
conductor the losses fall as $1/V^2$, so doubling the voltage divides them by four. The same law holds for
any number of conductors and is the reason transmission runs at hundreds of kilovolts, with transformers
(induction, the topic of this chapter) to step the voltage up and down.

## Exercise 3

$E_\text{peak} = NBA\omega = 100 \times 0.5 \times 0.01 \times 2\pi \times 50 = 0.5 \times 314.16 = 157.1$ V
and $E_\text{RMS} = E_\text{peak}/\sqrt2 = 111.1$ V. The sampled values of the lab are $157.08$ V and
$111.07$ V.

## Exercise 4

$W_L = \tfrac12 L I^2 = \tfrac12 \times 1 \times 1000^2 = 500$ kJ and
$W_C = \tfrac12 C V^2 = \tfrac12 \times 10^{-6} \times (230.9\cdot10^3)^2 = 26.66$ kJ. The energy of an
inductor is a function of its current and that of a capacitor a function of its voltage. A jump in the current
of an inductor would be a jump in its stored energy, which needs an infinite power $p = v\,i$ and so an
infinite voltage $v = L\, di/dt$; a jump in the voltage of a capacitor would need an infinite current
$i = C\, dv/dt$. Neither exists in a real circuit, so $i_L$ and $v_C$ are continuous: they are the state
variables of the circuit, and whatever a switch does, they keep their value across the switching instant. This
is why opening a breaker on an inductive line produces an arc (the current insists on continuing) and why a
capacitor bank is pre-charged or switched at a voltage zero.

## Exercise 5

Sampling $v(t) = 325 \sin(2\pi 50 t)$ at 1 000 points over one period gives an RMS of $229.81$ V
$= 325/\sqrt2$, the nominal 230 V of a European outlet. The number of samples per period is not what limits
the accuracy. Over a whole number of periods the discrete RMS
of a sinusoid is exact already with 3 samples per period (the error is $10^{-16}$ with 3, 4, 10 or 100
samples per period over 10 periods), because the discrete mean of $\sin^2$ over an integer number of
equally spaced samples per period is exactly $1/2$ when there are at least three. Over a window that is not a
whole number of periods the error is a window effect: the mean of $\sin^2\omega t$ over $[0, T]$ is
$\tfrac12 - \sin(2\omega T) / (4\omega T)$, so the relative error of the RMS is at most $1/(4\omega T) =
1/(8\pi n)$ for a window of $n$ periods, whatever the sampling. With 1 000 samples per period the error is
$2.7\cdot10^{-2}$ over 1.4 periods, $3.6\cdot10^{-3}$ over 10.4, $9.3\cdot10^{-4}$ over 40.4 and
$3.8\cdot10^{-4}$ over 100.4 periods, each just below its bound ($2.8\cdot10^{-2}$, $3.8\cdot10^{-3}$,
$9.8\cdot10^{-4}$, $4.0\cdot10^{-4}$), and over 10.4 periods it is $1.5\cdot10^{-3}$ with 10 samples per
period, $3.5\cdot10^{-3}$ with 100 and $3.6\cdot10^{-3}$ with 1 000: more samples make the discrete sum a
better approximation of the continuous integral, which is itself off by the window term. So the answer is:
for 0.1 % accuracy with a window of arbitrary length you need the window to hold at least
$1/(8\pi \cdot 0.001) \approx 40$ periods (0.8 s at 50 Hz), and a few samples per period are then enough; or
you synchronise the window to whole periods, as power meters do, and 3 samples per period are exact.
`rms_window_error` and `rms_window_error_bound` in `coil_emf.py` give the table.

## Exercise 6

Sign the currents with the dot convention: positive when they enter the dotted terminal. The flux linkages are
then $\lambda_1 = L_1 i_1 + M i_2$ and $\lambda_2 = L_2 i_2 + M i_1$, and the stored energy is

$$
w = \tfrac12 L_1 i_1^2 + \tfrac12 L_2 i_2^2 + M i_1 i_2 .
$$

**(a) Coupling coefficient.** $k = M / \sqrt{L_1 L_2} = 54 / \sqrt{40 \times 90} = 54/60 = 0.90$: 90 % of the
flux of one coil, in the geometric-mean sense, links the other.

**(b) Series connections.** In series the same current flows through both coils. If it enters both dotted
terminals the mutual fluxes add to the self fluxes and $L_\text{aid} = L_1 + L_2 + 2M = 238$ mH; if it enters
one dotted and one undotted terminal they subtract and $L_\text{opp} = L_1 + L_2 - 2M = 22$ mH. The difference
is $4M$, so $M = (L_\text{aid} - L_\text{opp})/4 = (238 - 22)/4 = 54$ mH. For an unmarked pair, measure the
inductance of the series connection both ways (or apply the same AC voltage and compare the currents): the
connection with the larger inductance is the aiding one, and the two terminals where the current enters the
coils in that connection get the dots.

**(c) Stored energy.** The three terms are $\tfrac12 L_1 i_1^2 = 2.00$ J, $\tfrac12 L_2 i_2^2 = 0.72$ J and
$M i_1 i_2 = 2.16$ J. With both currents entering the dots the mutual term adds: $w = 4.88$ J. With $i_2$
reversed it subtracts: $w = 0.56$ J. The coupling makes the same two currents store almost nine times more
energy in one direction than in the other, but both results are positive.

**(d) The minimum energy and why $k \le 1$.** For a fixed $i_1$, $w$ is a parabola in $i_2$, opening upwards.
Its vertex is where $\partial w / \partial i_2 = L_2 i_2 + M i_1 = 0$, that is

$$
i_2 = -\frac{M}{L_2}\, i_1 = -6.00\ \text{A}, \qquad
w_\text{min} = \tfrac12 \Bigl(L_1 - \frac{M^2}{L_2}\Bigr) i_1^2 = 0.38\ \text{J}:
$$

6 A entering the undotted terminal, against the coupling. The condition $L_2 i_2 + M i_1 = 0$ says that coil 2
links no flux at the minimum, which is exactly what a short circuit across coil 2 enforces (part (e)). With
$M = 70$ mH the vertex moves to $i_2 = -7.78$ A and $w_\text{min} = -0.72$ J. A negative stored energy would
mean that the pair, starting with no currents and no energy, could be brought to a state holding less than
nothing: it would hand back more energy on the way down to zero currents than it took on the way up, a passive
device acting as a source. No real pair does that, so $w_\text{min} \ge 0$ for every $i_1$, which needs
$L_1 - M^2/L_2 \ge 0$:

$$
M \le \sqrt{L_1 L_2} = 60\ \text{mH}, \qquad k \le 1 .
$$

Plotting `stored_energy(L1, L2, M, 10, i2)` against $i_2$ shows the parabola with its vertex at $-6$ A above
zero for 54 mH and below zero for 70 mH.

**(e) The short-circuited coil.** Coil 1 alone has $X_1 = \omega L_1 = 2\pi \cdot 50 \times 0.04 = 12.57\ \Omega$.
With coil 2 short-circuited, $v_2 = d\lambda_2/dt = 0$, so (with no DC offset) $\lambda_2 = 0$ and
$i_2 = -M i_1 / L_2$, the current of (d). Substituting into $\lambda_1$ gives
$\lambda_1 = (L_1 - M^2/L_2)\, i_1 = 7.6\ \text{mH} \times i_1$, so coil 1 shows the reactance
$\omega (L_1 - M^2/L_2) = 2.39\ \Omega$. The ratio is $2.39/12.57 = 0.19 = 1 - k^2$, since
$L_1 - M^2/L_2 = L_1 (1 - k^2)$. As $k \to 1$ it tends to zero: $0.2501\ \Omega$ (1.99 % of $X_1$) for
$k = 0.99$ and $0.0251\ \Omega$ (0.20 %) for $k = 0.999$. What is left is the flux of coil 1 that does not
reach coil 2, the leakage flux. In a power transformer the iron core makes $k$ very close to 1, so the
reactance seen from one winding with the other short-circuited is a small fraction of the winding's own
reactance; it is the short-circuit (leakage) reactance measured in the short-circuit test and the series
reactance of the transformer model in [Chapter 11](../ch11-transformers-psts-hvdc/index.md), the $x$ that the
DC power flow keeps.

`python coupled_coils.py` prints every number above; `coupled_coils.m` computes them in Octave.

The SPICE netlist measures (b) and (e) the way a laboratory would: it drives 1 A at 50 Hz through the coils and
reads the voltage, so $v(1) = jX$ of the connection. The coupling is `K1 L1 L2 0.9`, and each coil's dot is at
its first node. Node `lmh` divides by $\omega$ to show the inductance in mH: $j238$ for the series aiding
connection ($X = 74.77\ \Omega$). Swap coil 2's nodes for the opposing connection, $j22$ ($6.912\ \Omega$).
Uncomment the 1 µΩ short across coil 2 and the reactance falls to $2.388\ \Omega$ ($j7.6$ mH, $L_1 - M^2/L_2$):
coil 1 now sees only its leakage. Then push `K1` toward 1: $0.2501\ \Omega$ at 0.99 and
$0.0251\ \Omega$ at 0.999.

--8<-- "includes/spice-tip.md"

=== "SPICE"

    ```spice
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coupled_coils.cir"
    ```

=== "Python"

    ```python title="coupled_coils.py"
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coupled_coils.py"
    ```

=== "Octave"

    ```octave title="coupled_coils.m"
    --8<-- "docs/part-2-circuits/ch07-electromagnetism/src/coupled_coils.m"
    ```

[Open the `src/` folder on GitHub](https://github.com/CesarBallardini/power-grid-topology-optimization-course/tree/main/docs/part-2-circuits/ch07-electromagnetism/src){ target="_blank" } to see or download all the files of this chapter.
