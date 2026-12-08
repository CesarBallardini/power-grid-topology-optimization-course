import cmath
import math

import numpy as np
from power_superposition import E1, E2, F_HZ, Z1, Z2, ZL, at_harmonic, currents, sampled_load_power


def polar(z: complex) -> list[float]:
    return [abs(z), math.degrees(cmath.phase(z))]


def test_load_currents_superpose():
    il_a, _ = currents(E1, 0, Z1, Z2, ZL)
    il_b, _ = currents(0, E2, Z1, Z2, ZL)
    il, _ = currents(E1, E2, Z1, Z2, ZL)
    np.testing.assert_allclose(polar(il_a), [11.198, -28.00], atol=5e-3)
    np.testing.assert_allclose(polar(il_b), [8.604, -34.29], atol=5e-3)
    np.testing.assert_allclose(polar(il), [19.773, -30.74], atol=5e-3)
    assert abs(il - (il_a + il_b)) < 1e-12


def test_load_powers_do_not_add():
    r = ZL.real
    il_a, _ = currents(E1, 0, Z1, Z2, ZL)
    il_b, _ = currents(0, E2, Z1, Z2, ZL)
    il, _ = currents(E1, E2, Z1, Z2, ZL)
    p_a, p_b, p = abs(il_a) ** 2 * r, abs(il_b) ** 2 * r, abs(il) ** 2 * r
    cross = 2 * (il_a * il_b.conjugate()).real * r
    np.testing.assert_allclose([p_a, p_b, p, cross], [1254.0, 740.3, 3909.7, 1915.4], atol=0.05)
    np.testing.assert_allclose(p, p_a + p_b + cross, rtol=1e-12)


def test_source_current_magnitudes_do_not_add():
    _, i1_a = currents(E1, 0, Z1, Z2, ZL)
    _, i1_b = currents(0, E2, Z1, Z2, ZL)
    _, i1 = currents(E1, E2, Z1, Z2, ZL)
    np.testing.assert_allclose(polar(i1_a), [53.78, -69.22], atol=5e-3)
    np.testing.assert_allclose(polar(i1_b), [44.95, 91.54], atol=5e-3)
    np.testing.assert_allclose(polar(i1), [18.65, -16.65], atol=5e-3)
    np.testing.assert_allclose(abs(i1_a) + abs(i1_b), 98.73, atol=5e-3)


def test_powers_add_at_different_frequencies():
    r = ZL.real
    il_a, _ = currents(E1, 0, Z1, Z2, ZL)
    il_b3, _ = currents(0, E2, at_harmonic(Z1, 3), at_harmonic(Z2, 3), at_harmonic(ZL, 3))
    p_a, p_b3 = abs(il_a) ** 2 * r, abs(il_b3) ** 2 * r
    np.testing.assert_allclose([p_a, p_b3], [1254.0, 292.2], atol=0.05)
    np.testing.assert_allclose(sampled_load_power(il_a, il_b3, 3, r, F_HZ), p_a + p_b3, rtol=1e-9)
