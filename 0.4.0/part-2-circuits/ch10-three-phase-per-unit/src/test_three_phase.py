import cmath
import math
from pathlib import Path

import numpy as np
import pytest
from three_phase import (
    A_MATRIX,
    A_OP,
    balanced_set,
    instantaneous_power,
    line_voltages,
    relay_impedance,
    symmetrical_components,
    wye_load,
)

from spice import run_netlist, run_spice


def test_operator_and_line_voltages():
    np.testing.assert_allclose(1 + A_OP + A_OP**2, 0, atol=1e-12)
    v = balanced_set()
    v_ll = line_voltages(v)
    np.testing.assert_allclose(np.abs(v_ll), math.sqrt(3))
    np.testing.assert_allclose(math.degrees(cmath.phase(v_ll[0])), 30.0)
    np.testing.assert_allclose(v_ll.sum(), 0, atol=1e-12)


def test_balanced_currents_have_no_neutral_current():
    for phi in (0.0, 30.0, 45.0, 90.0):
        i = balanced_set(1.0, -phi)
        np.testing.assert_allclose(i.sum(), 0, atol=1e-12)
        np.testing.assert_allclose(math.degrees(cmath.phase(balanced_set()[1] / i[1])), phi)


def test_exercise_1_wye_load():
    i_a, s, z_delta = wye_load(30 + 40j, 400.0)
    np.testing.assert_allclose(abs(i_a), 400 / math.sqrt(3) / 50)
    np.testing.assert_allclose([s.real, s.imag], [1920.0, 2560.0])
    np.testing.assert_allclose(abs(s), math.sqrt(3) * 400 * abs(i_a))
    assert z_delta == 90 + 120j


def test_exercise_2_total_power_is_constant():
    _, p_phase, p_total = instantaneous_power(230.0, 10.0, 30.0)
    np.testing.assert_allclose(p_total, 3 * 2300 * math.cos(math.radians(30.0)), rtol=1e-9)
    assert p_phase[0].max() - p_phase[0].min() > 4000  # each phase alone swings by 2 S


def test_exercise_3_relay_impedance():
    z_abs, r, x = relay_impedance(380.0, 1000.0, 600.0, 200.0)
    np.testing.assert_allclose([z_abs, r, x], [219.4, 208.1, 69.4], atol=0.05)
    np.testing.assert_allclose(math.hypot(r, x), z_abs)


def test_exercise_5_symmetrical_components():
    v_012 = symmetrical_components(np.array([1.0, 0.9 * A_OP**2, A_OP]))
    np.testing.assert_allclose(np.abs(v_012), [0.0333, 0.9667, 0.0333], atol=5e-5)
    np.testing.assert_allclose(A_MATRIX @ v_012, [1.0, 0.9 * A_OP**2, A_OP], atol=1e-12)
    np.testing.assert_allclose(np.abs(symmetrical_components(balanced_set())), [0, 1, 0], atol=1e-12)


# Exercise 2 as a SPICE transient: three RL loads on a balanced source, the instantaneous powers as B-sources
NETLIST = Path(__file__).resolve().parent / 'three_phase_power.cir'
P_TOTAL = 3 * 230 * 10 * math.cos(math.radians(30.0))  # 5975.6 W
# The trapezoidal rule with 2 us steps, against a 100 Hz power swing of 2300 W, errs by a few hundredths of a
# watt (the first step after the uic start is the largest); 0.05 W is about 1e-5 of the total.
ATOL_W = 0.05


def _spice_powers(result) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The phase powers and the total of a simulation, interpolated on the time grid of instantaneous_power."""
    t, p_phase, p_total = instantaneous_power(230.0, 10.0, 30.0)
    spice_phase = np.array([np.interp(t, result['time'], result[name]) for name in ('pa', 'pb', 'pc')])
    return p_phase, spice_phase, np.interp(t, result['time'], result['p'])


def test_spice_phase_powers_and_their_constant_sum():
    result = run_netlist(NETLIST)
    p_phase, spice_phase, spice_total = _spice_powers(result)
    np.testing.assert_allclose(spice_phase, p_phase, atol=ATOL_W)
    np.testing.assert_allclose(spice_total, P_TOTAL, atol=ATOL_W)
    np.testing.assert_allclose(result['p'], P_TOTAL, atol=ATOL_W)
    # .meas keeps six significant digits: both extremes of the total read 5975.6 W
    assert result.measures['p_min'] == pytest.approx(P_TOTAL, abs=ATOL_W)
    assert result.measures['p_max'] == pytest.approx(P_TOTAL, abs=ATOL_W)
    # each phase alone swings by VI = 2300 W around its mean P_TOTAL / 3
    assert result.measures['pa_max'] == pytest.approx(P_TOTAL / 3 + 2300, abs=ATOL_W)
    assert result.measures['pa_min'] == pytest.approx(P_TOTAL / 3 - 2300, abs=ATOL_W)


def test_spice_other_power_factor_is_still_constant():
    text = NETLIST.read_text(encoding='utf-8')
    assert 'phi=30' in text
    result = run_spice(text.replace('phi=30', 'phi=60'))
    np.testing.assert_allclose(result['p'], 3 * 230 * 10 * 0.5, atol=ATOL_W)  # 3450 W


def test_spice_unbalanced_load_pulsates():
    text = NETLIST.read_text(encoding='utf-8')
    assert 'kc=1' in text
    result = run_spice(text.replace('kc=1', 'kc=2'))
    # phase c draws 5 A instead of 10 A: closed form of the three powers on the simulation's time axis
    w, phi = 2 * math.pi * 50, math.radians(30.0)
    t = result['time']
    shifts = np.radians([0.0, -120.0, 120.0])[:, None]
    i_rms = np.array([10.0, 10.0, 5.0])[:, None]
    p = 2 * 230 * i_rms * np.cos(w * t + shifts) * np.cos(w * t + shifts - phi)
    np.testing.assert_allclose(result['p'], p.sum(axis=0), atol=ATOL_W)
    # the total now swings by the missing phase's pulsation, 230 x 5 = 1150 W around its mean
    assert result.measures['p_max'] - result.measures['p_min'] == pytest.approx(2 * 1150, abs=0.1)
