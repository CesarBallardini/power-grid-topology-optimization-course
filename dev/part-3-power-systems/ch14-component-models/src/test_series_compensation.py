import numpy as np
import pytest
from series_compensation import (
    capacitor_abcd,
    cases,
    compensated_abcd,
    equivalent_pi,
    line_abcd,
    max_transfer_mw,
    no_load_voltage_pu,
)


def close(z: complex, printed: complex, half_digit: float) -> bool:
    """True when z rounds to the printed value: real and imaginary parts within half a last digit."""
    return abs(z.real - printed.real) <= half_digit and abs(z.imag - printed.imag) <= half_digit


def test_exact_line_is_shorter_than_nominal():
    b = line_abcd()[0, 1]
    assert close(b, 8.69 + 94.36j, 0.005)


def test_every_case_is_reciprocal():
    for m in cases().values():
        assert abs(np.linalg.det(m) - 1) < 1e-15


def test_mid_line_is_symmetric():
    m = compensated_abcd('mid')
    assert np.isclose(m[0, 0], m[1, 1])
    assert close(m[0, 0], 0.9741 + 0.0048j, 5e-5)
    assert close(m[0, 1], 8.81 + 47.60j, 0.005)
    _, shunt_s, shunt_r = equivalent_pi(m)
    assert np.isclose(shunt_s, shunt_r)
    assert close(shunt_s, 0.545e-3j, 5e-7)


def test_sending_end_is_asymmetric():
    m = compensated_abcd('sending')
    assert close(m[0, 0], 0.9996 + 0.0049j, 5e-5)
    assert close(m[1, 1], 0.9486 + 0.0048j, 5e-5)
    assert close(m[0, 1], 8.92 + 48.83j, 0.005)
    _, shunt_s, shunt_r = equivalent_pi(m)
    assert close(shunt_s, (-0.091 + 1.036j) * 1e-3, 5e-7)
    assert close(shunt_r, (0.095 + 0.026j) * 1e-3, 5e-7)


def test_cascade_does_not_commute():
    end_s = capacitor_abcd() @ line_abcd()
    end_r = line_abcd() @ capacitor_abcd()
    assert not np.allclose(end_s, end_r)
    assert np.isclose(end_s[0, 0], end_r[1, 1]) and np.isclose(end_s[1, 1], end_r[0, 0])


def test_transfer_limits_and_no_load_voltages():
    c = cases()
    assert [round(max_transfer_mw(m)) for m in c.values()] == [1696, 3362, 3277]
    assert [round(no_load_voltage_pu(m), 3) for m in c.values()] == [1.054, 1.027, 1.000]


def test_unknown_placement():
    with pytest.raises(ValueError):
        compensated_abcd('receiving')
