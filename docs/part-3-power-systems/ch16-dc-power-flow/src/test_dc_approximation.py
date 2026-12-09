from pathlib import Path

import numpy as np
import pytest
from dc_approximation import angles_and_flows, error_bounds, relative_error

from spice import run_netlist, run_spice

FRM, TO = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
X = np.array([0.1, 0.2, 0.1, 0.2])
P = np.array([0.8, 0.2, -0.5, -0.5])


def test_relative_error_vanishes_for_flat_voltage_and_small_angle():
    assert relative_error(1.0, 1.0, 1e-6) == pytest.approx(0.0, abs=1e-9)
    assert relative_error(1.0, 1.0, np.deg2rad(10)) == pytest.approx(1 / np.sinc(10 / 180) - 1)


def test_bounds_are_set_by_the_voltage_corners():
    lo, hi = error_bounds()
    assert lo == pytest.approx(1 / 1.05**2 - 1, abs=1e-6)
    assert hi == pytest.approx(np.deg2rad(10) / (0.95**2 * np.sin(np.deg2rad(10))) - 1, abs=1e-6)


def test_flows_do_not_depend_on_the_slack_but_angles_do():
    frm, to = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
    x = np.array([0.1, 0.2, 0.1, 0.2])
    p = np.array([0.8, 0.2, -0.5, -0.5])
    th0, f0 = angles_and_flows(frm, to, x, p, 0)
    th3, f3 = angles_and_flows(frm, to, x, p, 3)
    np.testing.assert_allclose(f0, f3, atol=1e-12)
    shift = th3 - th0
    np.testing.assert_allclose(shift, shift[0], atol=1e-12)
    assert abs(shift[0]) > 1e-3


# The page's SPICE netlist of the same ring: angles as node voltages, flows as ammeter currents
NETLIST = Path(__file__).resolve().parent / 'dc_approximation.cir'
SLACK_LINE = 'Vslack b0 0 DC 0'


def _angles_and_flows(result) -> tuple[np.ndarray, np.ndarray]:
    theta = np.array([result.value(f'b{i}') for i in range(4)])
    flows = np.array([result.value(f'vbr{k}#branch') for k in range(4)])
    return theta, flows


def test_spice_ring_matches_the_dc_power_flow_with_slack_0():
    theta, flows = _angles_and_flows(run_netlist(NETLIST))
    th0, f0 = angles_and_flows(FRM, TO, X, P, 0)
    np.testing.assert_allclose(theta, th0, atol=1e-9)
    np.testing.assert_allclose(flows, f0, atol=1e-9)
    np.testing.assert_allclose(f0, [0.3333, 0.4667, 0.5333, -0.0333], atol=5e-5)
    np.testing.assert_allclose(th0, [0, -0.0333, -0.0933, -0.0867], atol=5e-5)  # rad, as solutions.md quotes


def test_spice_ground_at_bus_3_shifts_the_voltages_not_the_currents():
    text = NETLIST.read_text(encoding='utf-8')
    assert SLACK_LINE in text
    theta, flows = _angles_and_flows(run_spice(text.replace(SLACK_LINE, 'Vslack b3 0 DC 0')))
    th3, f3 = angles_and_flows(FRM, TO, X, P, 3)
    np.testing.assert_allclose(theta, th3, atol=1e-9)
    np.testing.assert_allclose(flows, f3, atol=1e-9)
    theta0, flows0 = _angles_and_flows(run_netlist(NETLIST))
    np.testing.assert_allclose(flows, flows0, atol=1e-9)
    # every node rises by bus 3's old angle, the 0.08667 V (4.966 degrees) the netlist's comment quotes
    shift = -theta0[3]
    np.testing.assert_allclose(theta - theta0, shift, atol=1e-9)
    assert abs(shift - 0.08667) < 5e-6
    assert abs(np.rad2deg(shift) - 4.966) < 5e-4
