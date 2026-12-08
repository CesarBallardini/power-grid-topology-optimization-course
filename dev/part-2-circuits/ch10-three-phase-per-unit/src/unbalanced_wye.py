"""An unbalanced Y load on three wires: star-point displacement, sequence currents and the per-phase error (Ch. 10).

A balanced source (V_a, V_b, V_c) feeds Y-connected impedances Z_a, Z_b, Z_c. Without a neutral wire the star
point floats; one nodal equation, Σ (V_k − V_N) / Z_k = 0, gives V_N = Σ V_k Y_k / Σ Y_k with Y_k = 1 / Z_k. The
line currents are I_k = (V_k − V_N) / Z_k and add to zero, so they have no zero sequence; the imbalance sits in
the negative sequence I_2. With the neutral connected, V_N = 0, each phase sees its own source voltage and the
neutral carries I_a + I_b + I_c. A balanced per-phase model with the same total power S draws |S| / (√3 V_LL).
"""

import cmath
import math

import numpy as np
from three_phase import balanced_set, symmetrical_components

V_LL = 400.0
Z_LOAD = np.array([cmath.rect(z_abs, math.radians(36.87)) for z_abs in (20.0, 20.0, 40.0)])  # Z_a, Z_b, Z_c


def source_voltages(v_ll: float = V_LL) -> np.ndarray:
    """Phase voltages (V_a, V_b, V_c) of a balanced positive-sequence source, V_a at 0 degrees."""
    return balanced_set(v_ll / math.sqrt(3))


def star_point_voltage(v_abc: np.ndarray, z_abc: np.ndarray) -> complex:
    """Voltage of the floating star point with respect to the source neutral: Σ V_k Y_k / Σ Y_k."""
    y = 1 / z_abc
    return complex((v_abc * y).sum() / y.sum())


def solve(z_abc: np.ndarray = Z_LOAD, v_ll: float = V_LL, neutral: bool = False) -> dict:
    """Star point, line currents, voltages across the load, total complex power and the neutral current."""
    v_abc = source_voltages(v_ll)
    v_n = 0j if neutral else star_point_voltage(v_abc, z_abc)
    v_load = v_abc - v_n
    i_abc = v_load / z_abc
    return {
        'v_n': v_n,
        'i_abc': i_abc,
        'v_load': v_load,
        's_va': complex((v_load * i_abc.conjugate()).sum()),
        'i_neutral': complex(i_abc.sum()),
        'i_012': symmetrical_components(i_abc),
    }


def balanced_model_current(s_va: complex, v_ll: float = V_LL) -> float:
    """Line current of a balanced load drawing the same total power: |S| / (√3 V_LL)."""
    return abs(s_va) / (math.sqrt(3) * v_ll)


def polar(z: complex, unit: str, digits: int = 2) -> str:
    """A phasor as 'magnitude unit at angle deg'."""
    return f'{abs(z):.{digits}f} {unit} at {math.degrees(cmath.phase(z)):.2f} deg'


def main() -> None:
    """Print the numbers of Chapter 10, Exercise 8."""
    r = solve()
    print(f'(a) star point V_N = {polar(r["v_n"], "V")}')
    for k, name in enumerate('abc'):
        print(
            f'(b) I_{name} = {polar(r["i_abc"][k], "A")}, voltage across load phase {name} {abs(r["v_load"][k]):.1f} V'
        )
    s = r['s_va'] / 1e3
    print(f'(b) S = {s.real:.2f} + j{s.imag:.2f} kVA, |S| = {abs(s):.2f} kVA')
    i_0, i_1, i_2 = np.abs(r['i_012'])
    print(f'(c) |I_0| = {i_0:.2f} A, |I_1| = {i_1:.2f} A, |I_2| = {i_2:.2f} A, |I_2|/|I_1| = {i_2 / i_1:.2f}')
    rn = solve(neutral=True)
    currents = ', '.join(f'{abs(i):.2f}' for i in rn['i_abc'])
    sn = rn['s_va'] / 1e3
    print(f'(d) with neutral: |I_a|, |I_b|, |I_c| = {currents} A, neutral current {polar(rn["i_neutral"], "A")}')
    print(f'(d) with neutral: S = {sn.real:.2f} + j{sn.imag:.2f} kVA, |S| = {abs(sn):.2f} kVA')
    i_1n = abs(rn['i_012'][1])
    print(f'(d) with neutral: |I_1| = {i_1n:.2f} A, balanced model {balanced_model_current(rn["s_va"]):.2f} A')
    i_model = balanced_model_current(r['s_va'])
    i_max = np.abs(r['i_abc']).max()
    print(f'(e) balanced model: {i_model:.2f} A, {100 * (1 - i_model / i_max):.1f} % below the largest {i_max:.2f} A')


if __name__ == '__main__':
    main()
