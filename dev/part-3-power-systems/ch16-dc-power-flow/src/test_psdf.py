from pathlib import Path

import numpy as np
import pytest
from dc_power_flow import dc_power_flow
from psdf import flows_with_shift, psdf_matrix, ptdf_from_solves

from spice import run_netlist, run_spice

FRM, TO = np.array([0, 0, 1, 2]), np.array([1, 2, 3, 3])
X = np.array([0.1, 0.2, 0.1, 0.2])
P = np.array([0.8, 0.2, -0.5, -0.5])


def test_single_ring_psdf_is_one_over_the_loop_reactance():
    psdf = psdf_matrix(ptdf_from_solves(FRM, TO, X, 4, 0), FRM, TO, X)
    np.testing.assert_allclose(np.abs(psdf), 1 / X.sum(), atol=1e-12)


@pytest.mark.parametrize('k', range(4))
def test_psdf_column_predicts_the_shifted_power_flow(k):
    h = ptdf_from_solves(FRM, TO, X, 4, 0)
    psdf = psdf_matrix(h, FRM, TO, X)
    phi = np.zeros(4)
    phi[k] = np.deg2rad(7.0)
    predicted = dc_power_flow(FRM, TO, X, P, 0) + psdf @ phi
    np.testing.assert_allclose(predicted, flows_with_shift(FRM, TO, X, P, 0, phi), atol=1e-12)


def test_ptdf_from_solves_does_not_depend_on_the_slack_for_balanced_injections():
    h0, h3 = ptdf_from_solves(FRM, TO, X, 4, 0), ptdf_from_solves(FRM, TO, X, 4, 3)
    np.testing.assert_allclose(h0 @ P, h3 @ P, atol=1e-12)
    assert np.abs(h0 - h3).max() > 0.1  # the columns themselves differ


# The page's SPICE netlist: the ring with the shifter as a voltage source in series with branch 0
NETLIST = Path(__file__).resolve().parent / 'psdf.cir'
ANGLE_LINE = '.param phideg = 5'
SWEEP = '.dc Vpst -0.17453 0.17453 0.017453'


def _flows(result) -> np.ndarray:
    return np.array([result[f'vbr{k}#branch'] for k in range(4)])


def _shift(phi_rad: float) -> np.ndarray:
    phi = np.zeros(4)
    phi[0] = phi_rad
    return phi


def test_spice_five_degree_shifter_matches_the_equivalent_injections():
    result = run_netlist(NETLIST)
    expected = flows_with_shift(FRM, TO, X, P, 0, _shift(np.deg2rad(5.0)))
    np.testing.assert_allclose(_flows(result)[:, 0], expected, atol=1e-9)
    np.testing.assert_allclose(expected, [0.4788, 0.3212, 0.6788, -0.1788], atol=5e-5)
    assert abs(result.value('p0') - result.value('b0') - 0.08727) < 5e-6  # the shifter's 5 degrees in volts


def test_spice_zero_angle_gives_the_plain_dc_power_flow():
    text = NETLIST.read_text(encoding='utf-8')
    assert ANGLE_LINE in text
    result = run_spice(text.replace(ANGLE_LINE, '.param phideg = 0'))
    np.testing.assert_allclose(_flows(result)[:, 0], dc_power_flow(FRM, TO, X, P, 0), atol=1e-9)


def test_spice_sweep_gives_straight_lines_with_the_psdf_slope():
    text = NETLIST.read_text(encoding='utf-8')
    assert SWEEP in text  # the comment the reader copies
    result = run_spice(text.replace('\n.op\n', f'\n{SWEEP}\n'))
    assert result.analysis == 'dc'
    phis, flows = result['v-sweep'], _flows(result)
    assert len(phis) == 21
    expected = np.column_stack([flows_with_shift(FRM, TO, X, P, 0, _shift(phi)) for phi in phis])
    np.testing.assert_allclose(flows, expected, atol=1e-9)
    psdf = psdf_matrix(ptdf_from_solves(FRM, TO, X, 4, 0), FRM, TO, X)
    np.testing.assert_allclose(np.polyfit(phis, flows.T, 1)[0], psdf[:, 0], atol=1e-9)
    np.testing.assert_allclose(psdf[:, 0], [1.6667, -1.6667, 1.6667, -1.6667], atol=5e-5)
