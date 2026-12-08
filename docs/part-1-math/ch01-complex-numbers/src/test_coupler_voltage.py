import cmath
import math

import pytest
from complex_plane import polar_deg
from coupler_voltage import (
    BASE_KV,
    LIMIT_DEG,
    V1,
    V2,
    V_LL_KV,
    coupler_phasor,
    equal_magnitude_gap,
    gap_angle_deg,
    gap_table,
    sampled_rms_difference,
)


def test_coupler_phasor_in_pu_and_kv():
    mod, arg = polar_deg(coupler_phasor(V1, V2))
    assert mod == pytest.approx(0.3152, abs=5e-5)
    assert arg == pytest.approx(72.0, abs=0.05)
    assert mod * BASE_KV == pytest.approx(72.8, abs=0.05)


def test_sampled_rms_matches_the_phasor_magnitude():
    assert sampled_rms_difference(V1, V2) == pytest.approx(abs(V1 - V2), abs=1e-12)
    assert sampled_rms_difference(V1, V1) == pytest.approx(0.0, abs=1e-12)


def test_equal_magnitudes_give_two_sines_of_half_the_angle():
    expected = {10: 0.1743, 20: 0.3473, 30: 0.5176, 60: 1.0000}
    radians = {10: 0.1745, 20: 0.3491, 30: 0.5236, 60: 1.0472}
    for a, gap, direct, rad in gap_table():
        assert gap == pytest.approx(expected[a], abs=5e-5)
        assert direct == pytest.approx(gap, abs=1e-12)
        assert rad == pytest.approx(radians[a], abs=5e-5)
        assert gap < rad  # the chord is shorter than the arc


def test_breaker_voltage_reaches_the_phase_voltage_at_sixty_degrees():
    assert gap_angle_deg(1.0) == pytest.approx(60.0)
    assert equal_magnitude_gap(60) == pytest.approx(1.0)


def test_twenty_degree_limit_in_kilovolts():
    gap = equal_magnitude_gap(LIMIT_DEG)
    assert gap == pytest.approx(0.3473, abs=5e-5)
    assert gap * BASE_KV == pytest.approx(80.2, abs=0.05)
    assert gap * V_LL_KV == pytest.approx(138.9, abs=0.05)
    assert abs(1 - cmath.exp(-1j * math.radians(LIMIT_DEG))) == pytest.approx(gap)
