from pathlib import Path

import numpy as np
from nodal import thevenin_resistance
from switch_closing import (
    SW_FR,
    SW_G,
    SW_INJ,
    SW_N,
    SW_TO,
    SWITCH_A,
    SWITCH_B,
    SWITCH_R,
    closed_solve,
    exercise,
)

from spice import run_netlist, run_spice


def test_injections_are_balanced():
    assert sum(SW_INJ) == 0


def test_open_case_and_thevenin_pair():
    s = exercise()
    np.testing.assert_allclose(s['v_open'], [0, 0.5167, -0.6683, 0.2550, -0.7917], atol=5e-5)
    np.testing.assert_allclose(s['i_open'], [-2.5833, 2.3700, 1.0467, 0.3700, 1.0467, 1.5833], atol=5e-5)
    assert abs(s['voc'] - (-0.9233)) < 5e-5  # node 3 is higher than node 2
    assert abs(s['rth'] - 0.4467) < 5e-5
    # the same R_th as the lab's thevenin_resistance, which grounds node b instead of node 0
    assert abs(s['rth'] - thevenin_resistance(SW_FR, SW_TO, SW_G, SW_N, SWITCH_A, SWITCH_B)) < 1e-12


def test_closing_current_matches_the_closed_solve():
    s = exercise()
    assert abs(s['i_switch'] - (-0.9754)) < 5e-5  # 0.9754 A from node 3 to node 2
    assert abs(s['i_closed'][-1] - s['i_switch']) < 1e-12
    v_closed, _ = closed_solve()
    assert abs((v_closed[SWITCH_A] - v_closed[SWITCH_B]) / SWITCH_R - s['i_switch']) < 1e-12


def test_superposition_predicts_every_branch():
    s = exercise()
    np.testing.assert_allclose(s['i_pred'], [-2.4208, 1.8433, 1.7359, 0.8187, 0.7606, 1.4208], atol=5e-5)
    np.testing.assert_allclose(s['i_pred'], s['i_closed'][:-1], atol=1e-13)


def test_ideal_coupler():
    s = exercise()
    assert abs(s['i_ideal'] - (-2.0672)) < 5e-5
    # a very stiff switch approaches it from below
    _, i_stiff = closed_solve(1e-9)
    assert abs(i_stiff[-1] - s['i_ideal']) < 1e-6


# The page's SPICE netlist of the same network, simulated in the browser's engine
NETLIST = Path(__file__).resolve().parent / 'switch_closing.cir'
CLOSED_LINE = 'Rsw sw 3 0.5'


def _node_voltages(result) -> np.ndarray:
    return np.array([0.0] + [result.value(str(k)) for k in range(1, SW_N)])


def test_spice_closed_switch_matches_the_closed_solve():
    result = run_netlist(NETLIST)
    v_closed, i_closed = closed_solve()
    np.testing.assert_allclose(_node_voltages(result), v_closed, atol=1e-9)
    # i(vsw) runs from node 2 to node 3, the sign of the Python switch current
    assert abs(result.value('vsw#branch') - i_closed[-1]) < 1e-9


def test_spice_open_switch_gives_the_thevenin_voltage():
    text = NETLIST.read_text(encoding='utf-8')
    assert CLOSED_LINE in text
    result = run_spice(text.replace(CLOSED_LINE, 'Rsw sw 3 1e12'))
    s = exercise()
    np.testing.assert_allclose(_node_voltages(result), s['v_open'], atol=1e-9)
    assert abs(result.value('2') - result.value('3') - s['voc']) < 1e-9


def test_spice_stiff_switch_gives_the_ideal_coupler_current():
    text = NETLIST.read_text(encoding='utf-8')
    result = run_spice(text.replace(CLOSED_LINE, 'Rsw sw 3 1e-9'))
    assert abs(result.value('vsw#branch') - exercise()['i_ideal']) < 1e-6
