from pathlib import Path

import numpy as np
from nodal import (
    EX_FR,
    EX_G,
    EX_INJ,
    EX_TO,
    FR,
    INJ,
    TO,
    G,
    N,
    effective_resistance,
    incidence,
    kcl_residual,
    nodal_solve,
    power_balance,
    split_node_2,
    superposition_check,
    thevenin_resistance,
)

from spice import run_netlist, run_spice


def test_worked_example():
    v, i = nodal_solve(EX_FR, EX_TO, EX_G, EX_INJ, 3)
    np.testing.assert_allclose(v, [0, 18 / 14, 6 / 14])
    np.testing.assert_allclose(i, [18 / 14, 12 / 7, 12 / 7])


def test_incidence_rows_sum_to_zero():
    a = incidence(FR, TO, N)
    assert a.shape == (7, 6) and np.all(a.sum(axis=1) == 0)
    gmat = a.T @ np.diag(G) @ a
    np.testing.assert_allclose(gmat, gmat.T)
    np.testing.assert_allclose(gmat.sum(axis=1), 0, atol=1e-12)  # a weighted Laplacian


def test_lab_network_kcl_and_power_balance():
    v, i = nodal_solve(FR, TO, G, INJ, N)
    np.testing.assert_allclose(v, [0, -0.03041, -0.03918, -0.08889, -0.16686, -0.66686], atol=5e-6)
    np.testing.assert_allclose(kcl_residual(FR, TO, i, INJ, N), 0, atol=1e-12)  # INJ is balanced, ground included
    sources, branches = power_balance(v, i, INJ, G)
    assert abs(sources - branches) < 1e-12 and abs(sources - 0.647271) < 1e-6


def test_superposition():
    v_both, v_sum = superposition_check()
    np.testing.assert_allclose(v_both, v_sum, atol=1e-14)


def test_thevenin_equals_effective_resistance():
    rth = thevenin_resistance(FR, TO, G, N, 5, 0)
    assert abs(rth - 0.71189) < 5e-6
    assert abs(rth - effective_resistance(FR, TO, G, N, 5, 0)) < 1e-12
    # series path 4-5 (1/2 ohm) plus the rest: the Thevenin resistance exceeds 0.5 ohm
    assert rth > 0.5


def test_split_node_coupler_current_is_the_unsplit_imbalance():
    s = split_node_2()
    assert abs(s['imbalance_a'] - 0.76608) < 5e-6
    assert abs(s['coupler'] - s['imbalance_a']) < 1e-6
    weak = split_node_2(10.0)
    assert abs(weak['coupler'] - 0.68443) < 5e-6 and weak['coupler'] < s['coupler']
    mid = split_node_2(1e3)
    assert abs(mid['coupler'] - 0.76517) < 5e-6


def test_exercise_4_other_ground_shifts_voltages_keeps_currents():
    v0, i0 = nodal_solve(FR, TO, G, INJ, N, ground=0)
    v3, i3 = nodal_solve(FR, TO, G, INJ, N, ground=3)
    np.testing.assert_allclose(i3, i0, atol=1e-12)
    shift = v3 - v0
    np.testing.assert_allclose(shift, shift[0], atol=1e-12)
    assert abs(shift[0] - 0.08889) < 5e-6


# The SPICE netlists of lab step 5 and Exercise 5, simulated in the browser's engine
SPLIT_NETLIST = Path(__file__).resolve().parent / 'split_node.cir'
SWEEP_NETLIST = Path(__file__).resolve().parent / 'split_node_sweep.cir'
COUPLER_LINE = 'Rc c 6 1e-6'


def _split_voltages(coupler_g: float) -> np.ndarray:
    """Node voltages 0..6 of the split network, built as split_node_2 builds it."""
    fr, to, g = [*FR, 2], [*TO, 6], [*G, coupler_g]
    fr[FR.index(2)] = 6
    v, _ = nodal_solve(fr, to, g, [*INJ, 0.0], N + 1)
    return v


def test_spice_split_node_matches_split_node_2():
    result = run_netlist(SPLIT_NETLIST)
    s = split_node_2()
    spice_v = np.array([0.0] + [result.value(str(k)) for k in range(1, N + 1)])
    np.testing.assert_allclose(spice_v, _split_voltages(1e6), atol=1e-9)
    assert abs(result.value('vc#branch') - s['coupler']) < 1e-9
    assert abs(result.value('2') - result.value('6') - s['coupler_volts']) < 1e-12
    # the ammeters of busbar A: inflows plus the 0.5 A injection are the coupler current, and the unsplit imbalance
    inflow = result.value('v02#branch') + result.value('v12#branch') + INJ[2]
    assert abs(inflow - result.value('vc#branch')) < 1e-9
    assert abs(inflow - s['imbalance_a']) < 1e-6


def test_spice_open_coupler_carries_nothing():
    text = SPLIT_NETLIST.read_text(encoding='utf-8')
    assert COUPLER_LINE in text
    result = run_spice(text.replace(COUPLER_LINE, 'Rc c 6 1e12'))
    assert abs(result.value('vc#branch')) < 1e-9
    spice_v = np.array([0.0] + [result.value(str(k)) for k in range(1, N + 1)])
    np.testing.assert_allclose(spice_v, _split_voltages(1e-12), atol=1e-9)


def test_spice_coupler_sweep_matches_split_node_2():
    result = run_netlist(SWEEP_NETLIST)
    r_coupler = result['res-sweep']
    assert r_coupler.size == 100 and abs(r_coupler[0] - 1e-3) < 1e-15 and abs(r_coupler[-1] - 0.1) < 1e-12
    expected = [split_node_2(1 / r)['coupler'] for r in r_coupler]
    np.testing.assert_allclose(result['vc#branch'], expected, atol=1e-12)
    # .meas prints six significant digits
    assert abs(result.measures['i_1000s'] - split_node_2(1e3)['coupler']) < 5e-6
    assert abs(result.measures['i_10s'] - split_node_2(10.0)['coupler']) < 5e-6
    assert abs(result.measures['i_1000s'] - 0.76517) < 5e-6 and abs(result.measures['i_10s'] - 0.68443) < 5e-6


def test_spice_wider_coupler_sweep():
    text = SWEEP_NETLIST.read_text(encoding='utf-8')
    old = '.dc Rc 0.001 0.1 0.001'
    assert old in text
    result = run_spice(text.replace(old, '.dc Rc 0.001 1 0.01'))
    r_coupler = result['res-sweep']
    assert r_coupler[-1] > 0.98
    expected = [split_node_2(1 / r)['coupler'] for r in r_coupler]
    np.testing.assert_allclose(result['vc#branch'], expected, atol=1e-12)
