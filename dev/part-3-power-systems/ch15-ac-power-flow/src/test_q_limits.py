import numpy as np
import pytest
from nr_power_flow import CASE5, max_loading, pv_to_pq, scaled_loads, solve
from q_limits import (
    generator_q,
    limit_multiple,
    max_loading_q_limited,
    pandapower_q_limited,
    solve_q_limited,
    with_q_limits,
)

CASE = with_q_limits(CASE5, 2, 40.0)


def test_nominal_load_stays_within_the_limit():
    theta, vm, _, _ = solve(CASE)
    assert generator_q(CASE, theta, vm)[1] == pytest.approx(25.1, abs=0.05)
    th_lim, vm_lim, ok, switched = solve_q_limited(CASE)
    assert ok and not switched
    np.testing.assert_allclose(vm_lim, vm, atol=1e-10)


def test_limit_is_reached_at_a_load_multiple_of_1_15():
    factor = limit_multiple(CASE, 2, 40.0)
    assert factor == pytest.approx(1.153, abs=5e-4)
    theta, vm, _, _ = solve(scaled_loads(CASE, factor))
    assert generator_q(CASE, theta, vm)[1] == pytest.approx(40.0, abs=1e-4)


def test_doubled_loads_switch_bus_2_and_lower_the_voltages():
    doubled = scaled_loads(CASE, 2.0)
    theta, vm, ok, switched = solve_q_limited(doubled)
    assert ok and switched == {2: 40.0}
    assert generator_q(doubled, theta, vm)[1] == pytest.approx(40.0, abs=1e-6)
    np.testing.assert_allclose(vm, [1.06, 0.988, 0.934, 0.931, 0.913], atol=5e-4)
    _, vm_free, _, _ = solve(doubled)
    np.testing.assert_allclose(vm_free, [1.06, 1.045, 0.981, 0.980, 0.972], atol=5e-4)


def test_loadability_with_the_limit_lies_between_the_two_lab_cases():
    lam = max_loading_q_limited(CASE)
    assert lam == pytest.approx(3.05)
    assert max_loading(pv_to_pq(CASE5, 2)) < lam < max_loading(CASE5)


def test_pandapower_enforces_the_same_limit():
    doubled = scaled_loads(CASE, 2.0)
    vm_pp = pandapower_q_limited(doubled)
    np.testing.assert_allclose(vm_pp, solve_q_limited(doubled)[1], atol=1e-8)
