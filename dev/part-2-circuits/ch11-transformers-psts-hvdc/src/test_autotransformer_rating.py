import numpy as np
import pytest
from autotransformer_rating import (
    S_2W_MVA,
    V_COMMON_KV,
    V_SERIES_KV,
    X_2W_PU,
    auto_rating,
    auto_reactance,
    conduction_induction,
    dc_shares,
    line_current_a,
    terminal_currents,
    total_at_first_limit,
)
from dc_nodal import nodal_solve


def test_rating_and_currents():
    v_h, v_l, s = auto_rating(S_2W_MVA, V_SERIES_KV, V_COMMON_KV)
    assert (v_h, v_l) == (400.0, 220.0)
    assert s == pytest.approx(500.0)
    i_h, i_l, i_c = terminal_currents(s, v_h, v_l)
    np.testing.assert_allclose([i_h, i_l, i_c], [721.7, 1312.2, 590.5], atol=0.05)
    # every winding at its own rated current: the series one carries i_h, the common one i_c
    assert i_h == pytest.approx(line_current_a(S_2W_MVA, V_SERIES_KV))
    assert i_c == pytest.approx(line_current_a(S_2W_MVA, V_COMMON_KV))


def test_conduction_and_induction():
    cond, ind = conduction_induction(500.0, 400.0, 220.0)
    assert (cond, ind) == pytest.approx((275.0, 225.0))
    assert ind == pytest.approx(S_2W_MVA)  # only the two-winding rating is transformed


def test_reactance():
    x_ohm, x_pu = auto_reactance(X_2W_PU, S_2W_MVA, V_SERIES_KV, 500.0, 400.0)
    assert x_ohm == pytest.approx(17.28)
    assert x_pu == pytest.approx(X_2W_PU * (1 - 220 / 400))
    assert x_pu == pytest.approx(0.054)
    assert x_pu * 100 / 500 == pytest.approx(0.0108)
    # the two-winding 400/220 kV unit: its own winding voltage is the terminal voltage
    assert auto_reactance(0.12, 500.0, 400.0, 500.0, 400.0) == pytest.approx((38.4, 0.12))


def test_dc_share_and_limit():
    x = np.array([0.0108, 0.024])
    flows = dc_shares(x, 600.0)
    np.testing.assert_allclose(flows, [413.8, 186.2], atol=0.05)
    np.testing.assert_allclose(100 * flows / 600, [69.0, 31.0], atol=0.05)
    # the same split from the chapter's DC nodal solver, two parallel branches between buses 0 and 1
    _, nodal = nodal_solve([0, 0], [1, 1], 1 / x, [6.0, -6.0], 2)
    np.testing.assert_allclose(100 * nodal, flows)
    total, k = total_at_first_limit(x, np.array([500.0, 500.0]))
    assert k == 0
    assert total == pytest.approx(725.0)
