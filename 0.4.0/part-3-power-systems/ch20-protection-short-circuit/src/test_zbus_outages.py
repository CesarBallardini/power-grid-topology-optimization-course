import numpy as np
import pytest
from fault_levels import FIVE_BUS, Grid, split_comparison
from zbus_outages import RADIAL, operation_counts, outage_screen, outage_update, worst_outage_per_bus


def test_base_levels_extend_exercise_2_with_the_radial_bus():
    s = outage_screen()
    np.testing.assert_allclose(s['base'], [38.47, 12.84, 12.37, 12.86, 27.02, 3.42], atol=0.005)
    # A source-free radial line adds nothing to the other buses' Thevenin impedances
    np.testing.assert_allclose(s['base'][:5], FIVE_BUS.fault_currents(110.0), rtol=1e-12)


def test_updates_match_a_fresh_inversion():
    assert outage_screen()['max_error_ohm'] < 1e-12


def test_update_of_a_two_bus_example_by_hand():
    # Source 1 ohm at bus 0, two parallel 4 ohm branches to bus 1: Z11 = 1 + 2 = 3; one out: Z11 = 1 + 4 = 5
    g = Grid(branches=[(0, 1, 4.0), (0, 1, 4.0)], sources={0: 1.0}, n_bus=2)
    z_new, den = outage_update(g.zbus(), 0, 1, 4.0)
    assert den == pytest.approx(2.0)  # 4 - (2 ohm between the buses through both branches)
    np.testing.assert_allclose(z_new, [[1.0, 1.0], [1.0, 5.0]])


def test_only_the_radial_line_is_a_bridge():
    s = outage_screen()
    assert s['bridge'].tolist() == [False] * 6 + [True]
    assert abs(s['den'][-1]) < 1e-12 and np.all(s['den'][:-1] > 2.0)
    assert np.all(np.isnan(s['after'][-1]))


def test_worst_outages_per_bus():
    worst = {bus: (k, ik, pct) for bus, k, ik, pct in worst_outage_per_bus(outage_screen())}
    assert worst[3][0] == 3 and worst[3][1] == pytest.approx(6.51, abs=0.005)  # line 4-5 out, bus 4
    assert worst[3][2] == pytest.approx(-49.4, abs=0.05)
    assert worst[1][0] == 0 and worst[1][2] == pytest.approx(-45.8, abs=0.05)  # line 1-2 out, bus 2
    assert worst[2][0] == 5 and worst[2][2] == pytest.approx(-31.5, abs=0.05)  # line 1-3 out, bus 3


def test_line_2_3_outage_equals_the_split_node_of_exercise_2():
    # Line 2-3 out leaves bus 3 on 3-4 and 1-3, exactly what the split gives the new node (and bus 2 loses 2-3)
    _, after_split, _ = split_comparison()
    s = outage_screen()
    assert s['after'][1, 2] == pytest.approx(after_split[5], rel=1e-12)
    assert s['after'][1, 1] == pytest.approx(after_split[1], rel=1e-12)


def test_no_outage_raises_a_fault_level():
    s = outage_screen()
    assert np.all(s['after'][~s['bridge']] <= s['base'] + 1e-9)


def test_operation_counts():
    c = operation_counts(10_000)
    assert c['inversion'] / c['update_full'] == pytest.approx(1e4, rel=1e-3)
    assert operation_counts(6) == {'update_full': 42, 'update_diagonal': 12, 'inversion': 216}
    assert len(RADIAL.branches) == 7
