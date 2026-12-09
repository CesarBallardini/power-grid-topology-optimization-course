import cmath
import math
from pathlib import Path

import numpy as np
from power_superposition import E1, E2, F_HZ, Z1, Z2, ZL, at_harmonic, currents, sampled_load_power

from spice import run_netlist, run_spice

NETLIST = Path(__file__).resolve().parent / 'power_superposition.cir'
TRAN_NETLIST = Path(__file__).resolve().parent / 'power_superposition_tran.cir'
E1_AC, E2_AC = 'VE1 s1 0 AC 230 0', 'VE2 s2 0 AC 225 -10'
E2_SIN = 'SIN(0 {225*sqrt(2)} 150 0 0 80)'
# The .tran netlist uses 10 us steps (trapezoidal rule, output interpolated onto that grid): its load current
# stays within 2e-4 A of the two-phasor closed form and its mean power within 0.05 W, so the checks use 0.1 W.
# With 20 us steps the mean power is 1.8 W low.
TRAN_TOL_W = 0.1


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


def _close(spice_value: complex, python_value: complex) -> bool:
    return abs(spice_value - python_value) < 1e-9 * abs(python_value)


def test_spice_both_sources_match_currents():
    result = run_netlist(NETLIST)
    assert abs(result.value('frequency') - F_HZ) < 1e-12
    il, i1 = currents(E1, E2, Z1, Z2, ZL)
    assert _close(result.value('vil#branch'), il) and _close(result.value('vi1#branch'), i1)
    np.testing.assert_allclose(polar(result.value('vil#branch')), [19.773, -30.74], atol=5e-3)


def test_spice_each_source_alone_and_the_sum():
    text = NETLIST.read_text(encoding='utf-8')
    assert E1_AC in text and E2_AC in text
    e1_alone = run_spice(text.replace(E2_AC, 'VE2 s2 0 AC 0'))
    e2_alone = run_spice(text.replace(E1_AC, 'VE1 s1 0 AC 0'))
    il_a, i1_a = currents(E1, 0, Z1, Z2, ZL)
    il_b, i1_b = currents(0, E2, Z1, Z2, ZL)
    assert _close(e1_alone.value('vil#branch'), il_a) and _close(e1_alone.value('vi1#branch'), i1_a)
    assert _close(e2_alone.value('vil#branch'), il_b) and _close(e2_alone.value('vi1#branch'), i1_b)
    both = run_netlist(NETLIST).value('vil#branch')
    assert _close(e1_alone.value('vil#branch') + e2_alone.value('vil#branch'), both)
    # the powers 10 |IL|^2 of the page: 1254.0 + 740.3 W alone, 3909.7 W together
    p = [10 * abs(x) ** 2 for x in (e1_alone.value('vil#branch'), e2_alone.value('vil#branch'), both)]
    np.testing.assert_allclose(p, [1254.0, 740.3, 3909.7], atol=0.05)


def test_spice_150_hz_powers_add():
    result = run_netlist(TRAN_NETLIST)
    t = result['time']
    assert abs(t[0] - 0.12) < 2e-5 and abs(t[-1] - 0.2) < 1e-9
    r = ZL.real
    il_a, _ = currents(E1, 0, Z1, Z2, ZL)
    il_b3, _ = currents(0, E2, at_harmonic(Z1, 3), at_harmonic(Z2, 3), at_harmonic(ZL, 3))
    w = 2 * math.pi * F_HZ
    i_closed = math.sqrt(2) * (
        abs(il_a) * np.cos(w * t + cmath.phase(il_a)) + abs(il_b3) * np.cos(3 * w * t + cmath.phase(il_b3))
    )
    np.testing.assert_allclose(result['vil#branch'], i_closed, atol=2e-4)
    p_sum = abs(il_a) ** 2 * r + abs(il_b3) ** 2 * r
    assert abs(result.measures['pavg'] - p_sum) < TRAN_TOL_W and abs(result.measures['pavg'] - 1546.2) < TRAN_TOL_W
    assert abs(result.measures['pavg'] - sampled_load_power(il_a, il_b3, 3, r, F_HZ)) < TRAN_TOL_W
    # RMS of a current with two frequencies: the root of the sum of the squares; six digits from .meas
    assert abs(result.measures['ilrms'] - math.hypot(abs(il_a), abs(il_b3))) < 5e-4


def test_spice_same_frequency_brings_the_cross_term_back():
    text = TRAN_NETLIST.read_text(encoding='utf-8')
    assert E2_SIN in text
    result = run_spice(text.replace(E2_SIN, E2_SIN.replace(' 150 ', ' 50 ')))
    il, _ = currents(E1, E2, Z1, Z2, ZL)
    assert abs(result.measures['pavg'] - abs(il) ** 2 * ZL.real) < TRAN_TOL_W
    assert abs(result.measures['ilrms'] - abs(il)) < 5e-4
