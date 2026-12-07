import numpy as np
import pytest
from vector_group_loop import X1, X2, circulating_current, dc_estimate, exact_loop, pandapower_loop


def test_dc_estimate_is_the_worked_example_formula():
    assert dc_estimate(30.0) == pytest.approx(np.radians(30.0) / (X1 + X2))
    assert round(dc_estimate(30.0), 2) == 2.18
    assert round(dc_estimate(150.0), 1) == 10.9


@pytest.mark.parametrize(('shift', 'current'), [(30.0, 2.157), (150.0, 8.049)])
def test_exact_loop(shift, current):
    exact = exact_loop(shift)
    assert circulating_current(shift) == pytest.approx(exact['current'])
    assert round(exact['current'], 3) == current
    alpha = np.radians(shift)
    # the active power of the loop is sin α / (x1 + x2), the same at 30° and 150°; each unit absorbs Q = I² x
    np.testing.assert_allclose([exact['p1'], exact['p2']], [np.sin(alpha) / 0.24, -np.sin(alpha) / 0.24])
    np.testing.assert_allclose([exact['q1'], exact['q2']], [exact['current'] ** 2 * X1] * 2)
    np.testing.assert_allclose(exact['vm_lv'], np.cos(alpha / 2))


def test_dc_estimate_fails_far_from_small_angles():
    assert abs(dc_estimate(30.0) / exact_loop(30.0)['current'] - 1) < 0.02
    assert dc_estimate(150.0) / exact_loop(150.0)['current'] > 1.3


@pytest.mark.parametrize('shift', [30.0, 150.0])
def test_pandapower_matches_the_phasors(shift):
    exact = exact_loop(shift)
    res = pandapower_loop(shift)
    np.testing.assert_allclose(res['p_hv_mw'], 100 * np.array([exact['p1'], exact['p2']]), rtol=1e-6)
    np.testing.assert_allclose(res['q_hv_mvar'], 100 * np.array([exact['q1'], exact['q2']]), rtol=1e-6)
    np.testing.assert_allclose(res['loading_percent'], 100 * exact['current'], rtol=1e-6)
    np.testing.assert_allclose(res['vm_lv_pu'], exact['vm_lv'], rtol=1e-6)


def test_pandapower_numbers_quoted_at_30_degrees():
    res = pandapower_loop(30.0)
    np.testing.assert_allclose(res['p_hv_mw'].round(1), [208.3, -208.3])
    np.testing.assert_allclose(res['q_hv_mvar'].round(1), [55.8, 55.8])
    np.testing.assert_allclose(res['loading_percent'].round(1), [215.7, 215.7])


def test_pandapower_without_angles_sees_no_loop():
    res = pandapower_loop(30.0, calculate_voltage_angles=False)
    np.testing.assert_allclose(res['loading_percent'], [0.0, 0.0], atol=1e-6)
