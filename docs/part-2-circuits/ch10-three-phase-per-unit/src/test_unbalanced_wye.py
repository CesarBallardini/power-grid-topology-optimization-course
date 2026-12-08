import cmath
import math

import numpy as np
import pytest
from unbalanced_wye import Z_LOAD, balanced_model_current, solve, source_voltages, star_point_voltage


@pytest.fixture(scope='module')
def three_wire():
    return solve()


@pytest.fixture(scope='module')
def four_wire():
    return solve(neutral=True)


def deg(z):
    return math.degrees(cmath.phase(z))


def test_star_point_of_a_balanced_load_stays_at_the_neutral():
    z = np.full(3, Z_LOAD[0])
    np.testing.assert_allclose(star_point_voltage(source_voltages(), z), 0, atol=1e-12)


def test_star_point_displacement(three_wire):
    np.testing.assert_allclose(abs(three_wire['v_n']), 46.19, atol=5e-3)
    np.testing.assert_allclose(deg(three_wire['v_n']), -60.0, atol=5e-3)


def test_line_currents_and_load_voltages(three_wire):
    i = three_wire['i_abc']
    np.testing.assert_allclose(np.abs(i), [10.58, 10.58, 6.93], atol=5e-3)
    np.testing.assert_allclose([deg(i[0]), deg(i[1]), deg(i[2])], [-25.98, -167.76, 83.13], atol=5e-3)
    np.testing.assert_allclose(i.sum(), 0, atol=1e-12)  # three wires: Kirchhoff's current law at the star point
    np.testing.assert_allclose(np.abs(three_wire['v_load']), [211.7, 211.7, 277.1], atol=0.05)
    s = three_wire['s_va'] / 1e3
    np.testing.assert_allclose([s.real, s.imag], [5.12, 3.84], atol=5e-3)


def test_sequence_currents(three_wire):
    i_0, i_1, i_2 = np.abs(three_wire['i_012'])
    np.testing.assert_allclose(i_0, 0, atol=1e-12)
    np.testing.assert_allclose([i_1, i_2], [9.24, 2.31], atol=5e-3)
    np.testing.assert_allclose(i_2 / i_1, 0.25, atol=5e-3)


def test_with_the_neutral_connected(four_wire):
    np.testing.assert_allclose(np.abs(four_wire['i_abc']), [11.55, 11.55, 5.77], atol=5e-3)
    np.testing.assert_allclose(abs(four_wire['i_neutral']), 5.77, atol=5e-3)
    s = four_wire['s_va'] / 1e3
    np.testing.assert_allclose([s.real, s.imag], [5.33, 4.00], atol=5e-3)


def test_the_balanced_model_underestimates_the_worst_phase(three_wire):
    i_model = balanced_model_current(three_wire['s_va'])
    np.testing.assert_allclose(i_model, 9.24, atol=5e-3)
    i_max = np.abs(three_wire['i_abc']).max()
    np.testing.assert_allclose(100 * (1 - i_model / i_max), 12.7, atol=0.05)


def test_the_balanced_model_sees_the_positive_sequence(three_wire, four_wire):
    # the source is balanced, so S = 3 V_1 I_1*: the balanced model's current is |I_1|, with or without neutral
    for r in (three_wire, four_wire):
        np.testing.assert_allclose(balanced_model_current(r['s_va']), abs(r['i_012'][1]))
