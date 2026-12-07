import math

import numpy as np
import pytest
from corridor_limits import (
    DELTA_MAX_DEG,
    LENGTH_KM,
    SCHEDULE_MW,
    X_OHM_PER_KM,
    angle_for_transfer_deg,
    angle_limit_mw,
    contingency_report,
    corridor_capability,
    crossover_length_km,
    dc_n1_check,
    dc_n1_flows,
    equivalent_reactance,
    line_constants,
    pandapower_n1,
    thermal_limit_mw,
)


def test_line_constants_and_equivalent_reactance():
    zc_ohm, beta_rad_per_km = line_constants()
    assert zc_ohm == pytest.approx(252.6, abs=0.05)
    assert beta_rad_per_km * LENGTH_KM == pytest.approx(0.3166, abs=5e-5)
    assert equivalent_reactance(LENGTH_KM) == pytest.approx(78.6, abs=0.05)
    nominal_ohm = X_OHM_PER_KM * LENGTH_KM
    assert nominal_ohm == pytest.approx(80.0, abs=0.05)
    assert equivalent_reactance(LENGTH_KM) < nominal_ohm
    # a short line's equivalent reactance tends to the nominal one
    assert equivalent_reactance(1.0) == pytest.approx(X_OHM_PER_KM, rel=1e-6)


def test_per_line_limits():
    assert thermal_limit_mw() == pytest.approx(1732, abs=0.5)
    assert angle_limit_mw(equivalent_reactance(LENGTH_KM)) == pytest.approx(1109, abs=0.5)
    # the angle limit is the angle that carries exactly that power
    x_ohm = equivalent_reactance(LENGTH_KM)
    assert angle_for_transfer_deg(angle_limit_mw(x_ohm), x_ohm) == pytest.approx(DELTA_MAX_DEG)
    assert math.isnan(angle_for_transfer_deg(5000.0, x_ohm))  # beyond the steady-state limit


@pytest.mark.parametrize(('n_in_service', 'heat', 'angle'), [(3, 5196, 3327), (2, 3464, 2218)])
def test_corridor_capability(n_in_service, heat, angle):
    cap = corridor_capability(LENGTH_KM, n_in_service)
    assert cap['heat'] == pytest.approx(heat, abs=0.5)
    assert cap['angle'] == pytest.approx(angle, abs=0.5)


def test_n0_angle_of_the_schedule():
    assert angle_for_transfer_deg(SCHEDULE_MW / 3, equivalent_reactance(LENGTH_KM)) == pytest.approx(28.9, abs=0.05)


def test_dc_check_passes_the_schedule():
    flows = dc_n1_flows(SCHEDULE_MW)
    assert flows.shape == (1, 3, 3)
    np.testing.assert_allclose(flows.sum(axis=2), SCHEDULE_MW)  # the remaining lines carry the whole transfer
    dc = dc_n1_check(SCHEDULE_MW)
    assert dc['overload_energy_n_1'] == 0
    assert dc['critical_branch_count_n_1'] == 0
    assert 100 * dc['worst_loading'] == pytest.approx(80.8, abs=0.05)


@pytest.mark.parametrize(('length_km', 'angle_deg', 'ok'), [(300.0, 46.4, False), (150.0, 21.5, True)])
def test_one_line_out(length_km, angle_deg, ok):
    r = contingency_report(SCHEDULE_MW, length_km)
    assert r['per_line_mw'] == pytest.approx(1400)
    assert 100 * r['loading'] == pytest.approx(80.8, abs=0.05)
    assert r['angle_deg'] == pytest.approx(angle_deg, abs=0.05)
    assert r['angle_ok'] is ok


def test_crossover_length():
    length_km = crossover_length_km()
    assert length_km == pytest.approx(190.1, abs=0.05)
    assert equivalent_reactance(length_km) == pytest.approx(50.3, abs=0.05)
    # at the crossover the two limits meet; shorter lines are limited by heat, longer ones by angle
    assert angle_limit_mw(equivalent_reactance(length_km)) == pytest.approx(thermal_limit_mw())
    assert angle_limit_mw(equivalent_reactance(150.0)) > thermal_limit_mw()
    assert angle_limit_mw(equivalent_reactance(250.0)) < thermal_limit_mw()


@pytest.mark.parametrize(
    ('length_km', 'sections', 'angle_deg', 'loading_pct'),
    [(300.0, 1, 47.4, 89.0), (300.0, 10, 46.4, 89.3), (150.0, 1, 21.6, 85.1), (150.0, 10, 21.5, 85.1)],
)
def test_pandapower_n1(length_km, sections, angle_deg, loading_pct):
    rows = pandapower_n1(SCHEDULE_MW, length_km, sections)
    assert [row['out'] for row in rows] == ['L1', 'L2', 'L3']
    for row in rows:  # identical lines: every outage gives the same result
        assert row['angle_deg'] == pytest.approx(angle_deg, abs=0.05)
        assert row['max_loading_pct'] == pytest.approx(loading_pct, abs=0.05)


def test_pandapower_with_many_sections_matches_the_exact_equivalent():
    exact_deg = contingency_report(SCHEDULE_MW, LENGTH_KM)['angle_deg']
    assert pandapower_n1(SCHEDULE_MW, LENGTH_KM, sections=10)[0]['angle_deg'] == pytest.approx(exact_deg, abs=0.02)
