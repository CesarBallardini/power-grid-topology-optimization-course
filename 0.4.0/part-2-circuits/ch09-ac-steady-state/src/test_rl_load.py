import cmath
import math
from pathlib import Path

import numpy as np
from rl_load import correction_capacitor, impedance, load_power, power_factor

from spice import run_netlist, run_spice

NETLIST = Path(__file__).resolve().parent / 'rl_load.cir'
CAPACITOR_LINE = 'C1 1 0 {C}'


def test_exercise_1_numbers():
    z = impedance(10.0, 0.050, 50.0)
    i, s = load_power(230.0, z)
    np.testing.assert_allclose([z.real, z.imag], [10.0, 15.708], atol=1e-3)
    np.testing.assert_allclose(abs(i), 12.35, atol=5e-3)
    np.testing.assert_allclose([s.real, s.imag], [1526, 2396], atol=1)
    np.testing.assert_allclose(power_factor(s), 0.537, atol=5e-4)
    _, c = correction_capacitor(s, 0.95, 230.0, 50.0)
    np.testing.assert_allclose(c * 1e6, 114, atol=0.1)


def test_capacitor_reaches_target_power_factor():
    z = impedance(10.0, 0.050, 50.0)
    _, s = load_power(230.0, z)
    _, c = correction_capacitor(s, 0.95, 230.0, 50.0)
    y_total = 1 / z + 1j * 2 * math.pi * 50.0 * c
    _, s_new = load_power(230.0, 1 / y_total)
    np.testing.assert_allclose(power_factor(s_new), 0.95, atol=1e-9)
    np.testing.assert_allclose(s_new.real, s.real)  # the capacitor changes Q only


def _python_currents(pf_target: float) -> tuple[complex, complex]:
    """Load current and source current with the correction capacitor, as rl_load computes them."""
    z = impedance(10.0, 0.050, 50.0)
    i, s = load_power(230.0, z)
    _, c = correction_capacitor(s, pf_target, 230.0, 50.0)
    return i, 230.0 * (1 / z + 1j * 2 * math.pi * 50.0 * c)


def test_spice_corrected_load_matches_rl_load():
    result = run_netlist(NETLIST)
    assert result.analysis == 'ac' and abs(result.value('frequency') - 50.0) < 1e-12
    i_load, i_source = _python_currents(0.95)
    assert abs(result.value('vil#branch') - i_load) < 1e-9 * abs(i_load)
    assert abs(result.value('vis#branch') - i_source) < 1e-9 * abs(i_source)
    assert abs(math.cos(cmath.phase(result.value('vis#branch'))) - 0.95) < 1e-9
    assert abs(abs(i_source) - 6.98) < 5e-3 and abs(math.degrees(cmath.phase(i_source)) + 18.2) < 0.05


def test_spice_without_the_capacitor_is_the_bare_load():
    text = NETLIST.read_text(encoding='utf-8')
    assert CAPACITOR_LINE in text
    result = run_spice(text.replace(CAPACITOR_LINE, '*' + CAPACITOR_LINE))
    i_load, _ = _python_currents(0.95)
    assert abs(result.value('vis#branch') - i_load) < 1e-9 * abs(i_load)
    assert abs(abs(i_load) - 12.35) < 5e-3 and abs(math.degrees(cmath.phase(i_load)) + 57.5) < 0.05
    assert abs(math.cos(cmath.phase(result.value('vis#branch'))) - 0.537) < 5e-4


def test_spice_full_correction_puts_the_current_in_phase():
    text = NETLIST.read_text(encoding='utf-8')
    assert 'pf=0.95' in text
    result = run_spice(text.replace('pf=0.95', 'pf=1'))
    i_load, i_source = _python_currents(1.0)
    assert abs(result.value('vis#branch') - i_source) < 1e-9 * abs(i_source)
    assert abs(i_source.imag) < 1e-12 and abs(i_source.real - 6.63) < 5e-3
    assert abs(result.value('vil#branch') - i_load) < 1e-9 * abs(i_load)
