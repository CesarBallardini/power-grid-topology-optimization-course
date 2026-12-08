"""Superposition of two AC sources: phasor currents add, powers and current magnitudes do not (Chapter 9).

Two sources E1 behind Z1 and E2 behind Z2 feed a common node loaded by ZL. The node voltage is
V = (E1/Z1 + E2/Z2) / (1/Z1 + 1/Z2 + 1/ZL) (Millman); a source switched off is a short circuit and
leaves its impedance in place. The load current is IL = V / ZL and the current out of source 1 is
I1 = (E1 − V) / Z1. With partial currents Ia and Ib, |Ia + Ib|² R = |Ia|² R + |Ib|² R + 2 Re(Ia Ib*) R:
the cross term is why powers do not add. At different frequencies the cross term averages to zero over
a common period, and the powers add again.
"""

import cmath
import math

import numpy as np

E1 = 230.0 + 0.0j  # V rms
E2 = 225.0 * cmath.exp(-1j * math.radians(10.0))  # V rms
Z1 = 0.5 + 2.0j  # ohm at 50 Hz
Z2 = 0.8 + 2.5j
ZL = 10.0 + 4.0j
F_HZ = 50.0


def node_voltage(e1: complex, e2: complex, z1: complex, z2: complex, zl: complex) -> complex:
    """Voltage of the common node, by Millman's theorem."""
    return (e1 / z1 + e2 / z2) / (1 / z1 + 1 / z2 + 1 / zl)


def currents(e1: complex, e2: complex, z1: complex, z2: complex, zl: complex) -> tuple[complex, complex]:
    """Load current V / ZL and the current (E1 − V) / Z1 flowing out of source 1 towards the node."""
    v = node_voltage(e1, e2, z1, z2, zl)
    return v / zl, (e1 - v) / z1


def at_harmonic(z: complex, k: int) -> complex:
    """Impedance of an R + jX branch at k times the base frequency (inductive reactance scales with k)."""
    return complex(z.real, k * z.imag)


def sampled_load_power(i_a: complex, i_b: complex, k_b: int, r_load: float, f_hz: float, n: int = 20_000) -> float:
    """Mean of R iL(t)² over one base period, iL(t) = √2 |Ia| cos(ωt + θa) + √2 |Ib| cos(k ω t + θb)."""
    t = np.arange(n) / (n * f_hz)
    w = 2 * math.pi * f_hz
    i_t = math.sqrt(2) * (
        abs(i_a) * np.cos(w * t + cmath.phase(i_a)) + abs(i_b) * np.cos(k_b * w * t + cmath.phase(i_b))
    )
    return float(np.mean(r_load * i_t**2))


def polar(z: complex) -> str:
    """'magnitude at angle deg' with three decimals and two for the angle."""
    return f'{abs(z):.3f} A at {math.degrees(cmath.phase(z)):.2f} deg'


def main() -> None:
    """Print every number of Exercise 8."""
    il_a, i1_a = currents(E1, 0, Z1, Z2, ZL)
    il_b, i1_b = currents(0, E2, Z1, Z2, ZL)
    il, i1 = currents(E1, E2, Z1, Z2, ZL)
    r = ZL.real
    print(f'(a) IL with E1 alone: {polar(il_a)}')
    print(f'    IL with E2 alone: {polar(il_b)}')
    print(f'    sum of the two:   {polar(il_a + il_b)}')
    print(f'    IL with both:     {polar(il)}')
    p_a, p_b, p = abs(il_a) ** 2 * r, abs(il_b) ** 2 * r, abs(il) ** 2 * r
    cross = 2 * (il_a * il_b.conjugate()).real * r
    print(f'(b) P_L: {p_a:.1f} W + {p_b:.1f} W = {p_a + p_b:.1f} W, with both {p:.1f} W')
    print(f'    cross term 2 Re(Ia Ib*) R = {cross:.1f} W, sum + cross = {p_a + p_b + cross:.1f} W')
    print(f'(c) I through Z1 with E1 alone: {polar(i1_a)}')
    print(f'    I through Z1 with E2 alone: {polar(i1_b)}')
    print(f'    I through Z1 with both:     {polar(i1)}')
    print(
        f'    sum of partial magnitudes {abs(i1_a) + abs(i1_b):.2f} A, ratio {(abs(i1_a) + abs(i1_b)) / abs(i1):.2f}'
    )
    il_b3, _ = currents(0, E2, at_harmonic(Z1, 3), at_harmonic(Z2, 3), at_harmonic(ZL, 3))
    p_b3 = abs(il_b3) ** 2 * r
    print(f'(d) E2 at 150 Hz: IL from E2 = {polar(il_b3)}')
    print(f'    P_L: {p_a:.1f} W + {p_b3:.1f} W = {p_a + p_b3:.1f} W')
    print(f'    sampled mean of R iL(t)^2 over 20 ms = {sampled_load_power(il_a, il_b3, 3, r, F_HZ):.1f} W')


if __name__ == '__main__':
    main()
