import math
import re
from pathlib import Path

import numpy as np
import pytest
from line_parameters import F_HZ
from open_ended_line import (
    CABLE,
    CABLE_KM,
    LINE_KM,
    V_KV,
    open_end,
    overhead_line,
    pandapower_open_end,
    shunt_reactor,
)

from spice import run_netlist, run_spice


@pytest.fixture(scope='module')
def line():
    return open_end(LINE_KM, **overhead_line())


def test_open_end_voltage_and_charging_of_the_line(line):
    np.testing.assert_allclose(line['v_open_pu'], 1 / math.cos(math.radians(line['beta_l_deg'])))
    np.testing.assert_allclose(line['v_open_pu'], 1.0227, atol=5e-5)
    np.testing.assert_allclose(line['beta_l_deg'], 12.10, atol=5e-3)
    np.testing.assert_allclose(line['q_charging_mvar'], 135.8, atol=0.05)


def test_reactor_brings_the_open_end_back_to_the_source_voltage():
    r = shunt_reactor(LINE_KM, **overhead_line())
    np.testing.assert_allclose(r['v_open_pu'], 1.0, atol=1e-12)
    np.testing.assert_allclose(r['x_ohm'], 2382, atol=0.5)
    np.testing.assert_allclose(r['q_mvar'], 67.2, atol=0.05)


def test_cable_rises_little_but_charges_three_times_more(line):
    cable = open_end(CABLE_KM, **CABLE)
    np.testing.assert_allclose(cable['v_open_pu'], 1.0061, atol=5e-5)
    np.testing.assert_allclose(cable['q_charging_mvar'], 403.7, atol=0.05)
    np.testing.assert_allclose(cable['q_charging_mvar'] / line['q_charging_mvar'], 2.97, atol=5e-3)
    np.testing.assert_allclose(shunt_reactor(CABLE_KM, **CABLE)['q_mvar'], 201.3, atol=0.05)


def test_pandapower_one_and_twenty_pi_sections(line):
    one, twenty = pandapower_open_end(1), pandapower_open_end(20)
    np.testing.assert_allclose(one['v_open_pu'], 1.0228, atol=5e-5)
    np.testing.assert_allclose(one['q_source_mvar'], 135.4, atol=0.05)
    np.testing.assert_allclose(twenty['v_open_pu'], line['v_open_pu'], atol=5e-5)
    np.testing.assert_allclose(twenty['q_source_mvar'], line['q_charging_mvar'], atol=0.1)


def test_pandapower_with_the_reactor():
    q = shunt_reactor(LINE_KM, **overhead_line())['q_mvar']
    r = pandapower_open_end(20, q)
    np.testing.assert_allclose(r['v_open_pu'], 1.0, atol=5e-5)
    np.testing.assert_allclose(r['q_source_mvar'], 67.2, atol=0.05)


# The page's SPICE netlist: one phase of the line as 20 nominal pi sections, simulated in the browser's engine
NETLIST = Path(__file__).resolve().parent / 'open_ended_line.cir'
LINE_PARAMS = '.param len_km=200 xkm=0.26651289 ckm=13.311809n'
CABLE_PARAMS = '.param len_km=40 xkm=0.12 ckm=200n'
V_PHASE = V_KV * 1e3 / math.sqrt(3)


def pi_cascade(length_km, x_ohm_per_km, c_nf_per_km, sections, reactor_ohm=None):
    """Open-end voltage (pu) and reactive power the source absorbs (Mvar) of `sections` nominal pi in a row."""
    l_km = length_km / sections
    z = 1j * x_ohm_per_km * l_km
    y = 1j * 2 * math.pi * F_HZ * 1e-9 * c_nf_per_km * l_km
    section = np.array([[1 + z * y / 2, z], [y * (1 + z * y / 4), 1 + z * y / 2]])
    (a, b), (c, d) = np.linalg.matrix_power(section, sections)
    y_load = 0 if reactor_ohm is None else 1 / (1j * reactor_ohm)
    v_s_over_v_r = a + b * y_load
    y_in = (c + d * y_load) / v_s_over_v_r  # I_S / V_S
    return {'v_open_pu': abs(1 / v_s_over_v_r), 'q_source_mvar': V_KV**2 * y_in.imag}


def spice_open_end(result):
    """The same two numbers from a simulation: |V(r)| / |V(s)| and -3 V Im I(VS), with VS at 0 degrees."""
    v_s = result.value('s')
    assert abs(v_s - V_PHASE) < 1e-6
    assert abs(result.value('r_pu') - result.value('r') / V_PHASE) < 1e-12
    return {
        'v_open_pu': abs(result.value('r')) / V_PHASE,
        'q_source_mvar': -3 * V_PHASE * result.value('vs#branch').imag / 1e6,
    }


def check(spice, reference, rtol):
    for name in ('v_open_pu', 'q_source_mvar'):
        np.testing.assert_allclose(spice[name], reference[name], rtol=rtol)


def test_spice_twenty_sections_match_the_pi_cascade_and_the_exact_line():
    s = spice_open_end(run_netlist(NETLIST))
    # the netlist rounds x and c to 8 digits, a few parts in 1e8: 1e-7 against the Python parameters
    check(s, pi_cascade(LINE_KM, **overhead_line(), sections=20), rtol=1e-7)
    # 20 sections of 10 km against the distributed line: the cascade is 2e-7 pu and 1.3 kvar off
    exact = open_end(LINE_KM, **overhead_line())
    assert abs(s['v_open_pu'] - exact['v_open_pu']) < 5e-7
    assert abs(s['q_source_mvar'] - exact['q_charging_mvar']) < 2e-3
    # the numbers of the page: 1.023 pu on r_pu, I(VS) = 196.1 A, 3 * 230.9 kV * 196.1 A = 135.8 Mvar
    np.testing.assert_allclose(s['v_open_pu'], 1.0227, atol=5e-5)
    np.testing.assert_allclose(abs(s['q_source_mvar'] * 1e6 / (3 * V_PHASE)), 196.1, atol=0.05)
    np.testing.assert_allclose(s['q_source_mvar'], 135.8, atol=0.05)


def test_spice_one_section_is_pandapowers_single_pi():
    text = NETLIST.read_text(encoding='utf-8')
    extra = re.compile(r'^X([2-9]|1\d|20) .*\n', re.MULTILINE)
    assert len(extra.findall(text)) == 19 and 'X1 s 1 pisec' in text and 'sec_km={len_km/20}' in text
    one = extra.sub('', text).replace('X1 s 1 pisec', 'X1 s r pisec').replace('{len_km/20}', '{len_km/1}')
    s = spice_open_end(run_spice(one))
    check(s, pi_cascade(LINE_KM, **overhead_line(), sections=1), rtol=1e-7)
    check(s, pandapower_open_end(1), rtol=1e-7)
    np.testing.assert_allclose(s['v_open_pu'], 1.0228, atol=5e-5)
    np.testing.assert_allclose(s['q_source_mvar'], 135.4, atol=0.05)
    np.testing.assert_allclose(s['q_source_mvar'] * 1e6 / (3 * V_PHASE), 195.4, atol=0.05)


def test_spice_shunt_reactor_holds_the_open_end_at_the_source_voltage():
    text = NETLIST.read_text(encoding='utf-8')
    assert '* LR r 0 {2382/w}' in text
    assert abs(2382 / (2 * math.pi * F_HZ) - 7.58) < 5e-3  # the henries the comment quotes
    s = spice_open_end(run_spice(text.replace('* LR r 0', 'LR r 0')))
    check(s, pi_cascade(LINE_KM, **overhead_line(), sections=20, reactor_ohm=2382), rtol=1e-7)
    # X rounded to 2382 ohm and 20 sections: 3e-6 pu below 1, and the source absorbs the page's 67.2 Mvar
    assert abs(s['v_open_pu'] - 1) < 5e-6
    np.testing.assert_allclose(s['q_source_mvar'], 67.2, atol=0.05)
    np.testing.assert_allclose(s['q_source_mvar'] * 1e6 / (3 * V_PHASE), 96.9, atol=0.05)


def test_spice_cable():
    text = NETLIST.read_text(encoding='utf-8')
    assert LINE_PARAMS in text and CABLE_PARAMS in text  # the comment tells the reader the cable's line
    s = spice_open_end(run_spice(text.replace(LINE_PARAMS, CABLE_PARAMS)))
    check(s, pi_cascade(CABLE_KM, **CABLE, sections=20), rtol=1e-9)
    exact = open_end(CABLE_KM, **CABLE)
    assert abs(s['v_open_pu'] - exact['v_open_pu']) < 1e-7
    assert abs(s['q_source_mvar'] - exact['q_charging_mvar']) < 2e-3
    np.testing.assert_allclose(s['v_open_pu'], 1.0061, atol=5e-5)
    np.testing.assert_allclose(s['q_source_mvar'] * 1e6 / (3 * V_PHASE), 582.8, atol=0.05)
    np.testing.assert_allclose(s['q_source_mvar'], 403.7, atol=0.05)
