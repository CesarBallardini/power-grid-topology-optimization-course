import math
from pathlib import Path

import numpy as np
import pytest
from series_compensation import (
    B_PER_KM,
    R_PER_KM,
    V_KV,
    X_C,
    X_PER_KM,
    capacitor_abcd,
    cases,
    compensated_abcd,
    equivalent_pi,
    line_abcd,
    max_transfer_mw,
    no_load_voltage_pu,
)

from spice import run_netlist, run_spice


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


# The page's SPICE netlist: one phase of the line as 10 nominal pi sections of 30 km, with a series capacitor
# at the sending end and one at mid-line, each with a bypass, simulated in the browser's engine
NETLIST = Path(__file__).resolve().parent / 'series_compensation.cir'
MID_LINE = '.param xc=48 byp_send=1u byp_mid=1G'
PLACEMENTS = {  # the comment's three settings, in the order of cases()
    'uncompensated': '.param xc=48 byp_send=1u byp_mid=1u',
    'mid-line': MID_LINE,
    'sending end': '.param xc=48 byp_send=1G byp_mid=1u',
}
V_PHASE = V_KV * 1e3 / math.sqrt(3)


def pi_section(length_km: float) -> np.ndarray:
    """The ABCD matrix of one nominal pi section of the exercise's line."""
    z = (R_PER_KM + 1j * X_PER_KM) * length_km
    y = 1j * B_PER_KM * length_km
    return np.array([[1 + z * y / 2, z], [y * (1 + z * y / 4), 1 + z * y / 2]])


def spice_case(name: str):
    text = NETLIST.read_text(encoding='utf-8')
    assert MID_LINE in text and PLACEMENTS[name] in text  # the comment lists every setting
    if name == 'mid-line':
        return run_netlist(NETLIST)  # the netlist as the page shows it
    return run_spice(text.replace(MID_LINE, PLACEMENTS[name]))


@pytest.mark.parametrize('name', list(PLACEMENTS))
def test_spice_matches_the_pi_cascade_and_the_exact_line(name):
    result = spice_case(name)
    half = np.linalg.matrix_power(pi_section(30), 5)
    cap = capacitor_abcd()
    m = {'uncompensated': half @ half, 'mid-line': half @ cap @ half, 'sending end': cap @ half @ half}[name]
    assert abs(result.value('s') - V_PHASE) < 1e-6
    v_r = V_PHASE / m[0, 0]  # receiving end open: V_S = A V_R, I_S = C V_R
    i_s = m[1, 0] * v_r
    # a closed bypass of 1 microohm (a conductance of 1e6 S) costs the currents some digits: 1e-6 for them
    assert abs(result.value('r') / v_r - 1) < 1e-8
    assert abs(-result.value('vs#branch') / i_s - 1) < 1e-6
    # the mid-line ammeter sits after the capacitor of the sending end and five sections; its current enters
    # its + terminal m1, so it is the line current itself
    first = cap @ half if name == 'sending end' else half
    _, i_mid = np.linalg.solve(first, [V_PHASE, i_s])
    assert abs(result.value('vmid#branch') / i_mid - 1) < 1e-6
    np.testing.assert_allclose(result.value('r_pu'), result.value('r') / V_PHASE, rtol=1e-12)
    # 10 sections of 30 km against the distributed line: within 1e-5 pu, the page's three decimals
    exact = no_load_voltage_pu(cases()[name])
    assert abs(abs(result.value('r_pu')) - exact) < 1e-5
    assert round(abs(result.value('r_pu')), 3) == round(exact, 3)


def test_spice_capacitor_and_currents_of_the_page():
    assert abs(1 / (2 * math.pi * 50 * X_C) - 66.3e-6) < 5e-8
    results = {name: spice_case(name) for name in PLACEMENTS}
    assert [round(abs(r.value('vs#branch')), 1) for r in results.values()] == [258.4, 254.9, 245.2]
    # at mid-line, half the charging current flows through the capacitor
    i_s, i_mid = results['mid-line'].value('vs#branch'), results['mid-line'].value('vmid#branch')
    assert round(abs(i_mid), 1) == 127.5
    assert abs(abs(i_mid) / abs(i_s) - 0.5) < 5e-5
