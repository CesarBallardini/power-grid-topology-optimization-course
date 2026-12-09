import cmath
import math
from pathlib import Path

import numpy as np
from ac_nodal import FR, I_SOURCE, TO, V_SOURCE, Z_BRANCH, admittance_matrix, power_balance, solve

from spice import run_netlist, run_spice

NETLIST = Path(__file__).resolve().parent / 'ac_nodal.cir'


def test_admittance_matrix_rows_sum_to_zero():
    y = admittance_matrix(FR, TO, Z_BRANCH, 3)
    np.testing.assert_allclose(y.sum(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(y, y.T)


def test_kcl_and_power_balance():
    v, inj, i_branch = solve(FR, TO, Z_BRANCH, V_SOURCE, I_SOURCE)
    assert v[0] == 0 and v[1] == V_SOURCE
    np.testing.assert_allclose(inj[2], I_SOURCE, atol=1e-9)  # the current source injection is honoured
    np.testing.assert_allclose(inj.sum(), 0, atol=1e-9)  # the ground returns the rest
    np.testing.assert_allclose(i_branch[0], inj[1], atol=1e-9)  # the source current is the RL current
    injected, absorbed = power_balance(v, inj, i_branch, Z_BRANCH)
    np.testing.assert_allclose(injected, absorbed, atol=1e-9)
    assert absorbed.real > 0 and abs(absorbed.imag) > 0


def test_spice_at_one_radian_per_second_matches_solve():
    result = run_netlist(NETLIST)
    assert abs(result.value('frequency') - 1 / (2 * math.pi)) < 1e-15
    v, inj, i_branch = solve(FR, TO, Z_BRANCH, V_SOURCE, I_SOURCE)
    assert abs(result.value('1') - v[1]) < 1e-9 * abs(v[1])
    assert abs(result.value('2') - v[2]) < 1e-9 * abs(v[2])
    assert abs(result.value('vi1#branch') - inj[1]) < 1e-9 * abs(inj[1])
    assert abs(result.value('vrc#branch') - i_branch[1]) < 1e-9 * abs(i_branch[1])
    # the numbers solutions.md quotes
    assert abs(abs(v[2]) - 225.14) < 5e-3 and abs(math.degrees(cmath.phase(v[2])) + 22.8) < 0.05
    assert abs(abs(inj[1]) - 16.71) < 5e-3 and abs(math.degrees(cmath.phase(inj[1])) - 7.4) < 0.05
    assert abs(abs(i_branch[1]) - 20.90) < 5e-3 and abs(math.degrees(cmath.phase(i_branch[1])) + 1.0) < 0.05


def test_spice_voltage_source_alone_is_superposition():
    text = NETLIST.read_text(encoding='utf-8')
    old = 'I2 0 2 AC 5 -30'
    assert old in text
    result = run_spice(text.replace(old, 'I2 0 2 AC 0'))
    v_alone, _, _ = solve(FR, TO, Z_BRANCH, V_SOURCE, 0)
    v_i2, _, _ = solve(FR, TO, Z_BRANCH, 0, I_SOURCE)
    v_both, _, _ = solve(FR, TO, Z_BRANCH, V_SOURCE, I_SOURCE)
    assert abs(result.value('2') - v_alone[2]) < 1e-9 * abs(v_alone[2])
    assert abs(run_netlist(NETLIST).value('2') - result.value('2') - v_i2[2]) < 1e-9 * abs(v_both[2])
    # the numbers solutions.md quotes: 205.72 V at -26.6 degrees from V1, 24.08 V at 11.6 degrees from I2
    assert abs(abs(v_alone[2]) - 205.72) < 5e-3 and abs(math.degrees(cmath.phase(v_alone[2])) + 26.6) < 0.05
    assert abs(abs(v_i2[2]) - 24.08) < 5e-3 and abs(math.degrees(cmath.phase(v_i2[2])) - 11.6) < 0.05
