import math

import numpy as np
import pytest
from open_ended_line import CABLE, CABLE_KM, LINE_KM, open_end, overhead_line, pandapower_open_end, shunt_reactor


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
