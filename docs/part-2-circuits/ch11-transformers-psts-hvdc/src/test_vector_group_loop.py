from pathlib import Path

import numpy as np
import pytest
from vector_group_loop import X1, X2, circulating_current, dc_estimate, exact_loop, pandapower_loop

from spice import run_netlist, run_spice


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


# The page's SPICE netlist of the loop, at omega = 1 rad/s so that x pu is x H
NETLIST = Path(__file__).resolve().parent / 'vector_group_loop.cir'
SHIFT_30 = 'AC 1 -30'
# R1 = R2 = 1 micro-ohm (for the operating point) tilt the current by 2e-6 / 0.24 rad, about 1e-5
RTOL = 2e-5


def _simulate(shift: float):
    text = NETLIST.read_text(encoding='utf-8')
    assert SHIFT_30 in text
    return run_spice(text.replace(SHIFT_30, f'AC 1 {-shift:g}'))


@pytest.mark.parametrize('shift', [30.0, 150.0])
def test_spice_loop_matches_the_phasors(shift):
    result = run_netlist(NETLIST) if shift == 30.0 else _simulate(shift)
    exact = exact_loop(shift)
    i0, i1 = result.value('vm1#branch'), result.value('vm2#branch')
    # the series resistance is in quadrature with the reactance: magnitudes agree to (R/x)², far below 1e-9
    np.testing.assert_allclose([abs(i0), abs(i1)], exact['current'], rtol=1e-9)
    np.testing.assert_allclose(i0, -i1, rtol=1e-9)  # the same current goes round the loop
    s0 = result.value('e0') * np.conj(i0)
    s1 = result.value('e1') * np.conj(i1)
    np.testing.assert_allclose([s0, s1], [exact['p1'] + 1j * exact['q1'], exact['p2'] + 1j * exact['q2']], rtol=RTOL)
    # R1 = R2: the 110 kV bus stays exactly halfway between the two internal voltages
    v_lv = result.value('lv')
    np.testing.assert_allclose(abs(v_lv), exact['vm_lv'], rtol=1e-9)
    np.testing.assert_allclose(np.degrees(np.angle(v_lv)), exact['va_lv_deg'], rtol=1e-9)


def test_spice_numbers_quoted_on_the_page():
    result = run_netlist(NETLIST)
    assert round(abs(result.value('vm1#branch')), 3) == 2.157
    assert round(abs(result.value('lv')), 4) == 0.9659
    assert np.degrees(np.angle(result.value('lv'))) == pytest.approx(-15.0)
    shifted = _simulate(150.0)
    assert round(abs(shifted.value('vm1#branch')), 3) == 8.049
    assert round(abs(shifted.value('lv')), 4) == 0.2588
