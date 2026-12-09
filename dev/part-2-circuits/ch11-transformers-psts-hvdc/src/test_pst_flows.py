from pathlib import Path

import numpy as np
import pytest
from dc_nodal import incidence, nodal_solve
from pst_flows import (
    FR,
    INJ,
    TO,
    B,
    alpha_for_zero_flow_b,
    psdf_column,
    slope_per_degree,
    two_path_by_injections,
    two_path_flows,
)

from spice import run_netlist, run_spice


def test_worked_example_numbers():
    f_a, f_b = two_path_flows(0.0)
    np.testing.assert_allclose([f_a, f_b], [0.75, 0.25])
    np.testing.assert_allclose(slope_per_degree(), 0.0436, atol=5e-5)
    f_a1, _ = two_path_flows(1.0)
    np.testing.assert_allclose(f_a1 - f_a, slope_per_degree())


def test_flow_is_affine_and_line_b_reverses():
    alpha = np.linspace(-10, 10, 21)
    f_a, f_b = two_path_flows(alpha)
    np.testing.assert_allclose(np.diff(f_a), slope_per_degree(), atol=1e-12)
    np.testing.assert_allclose(f_a + f_b, 1.0)
    a0 = alpha_for_zero_flow_b()
    np.testing.assert_allclose(a0, np.degrees(0.1), atol=1e-12)
    assert abs(two_path_flows(a0)[1]) < 1e-12
    assert two_path_flows(a0 + 1)[1] < 0 < two_path_flows(a0 - 1)[1]


def test_equivalent_injections_match_closed_formula():
    for alpha in (-10.0, -3.0, 0.0, 4.5, 10.0):
        np.testing.assert_allclose(two_path_by_injections(alpha), two_path_flows(alpha), atol=1e-12)


def test_psdf_column_is_exact_and_step_independent():
    col1 = psdf_column(FR, TO, B, 3, INJ, 6, step_deg=1.0)
    col2 = psdf_column(FR, TO, B, 3, INJ, 6, step_deg=0.01)
    np.testing.assert_allclose(col1, col2, atol=1e-9)
    # the sensitivities do not depend on the injections (linear model)
    col3 = psdf_column(FR, TO, B, 3, np.zeros(6), 6)
    np.testing.assert_allclose(col1, col3, atol=1e-12)
    # the changes are a circulation: zero net change at every node (loop flow only)
    a = incidence(FR, TO, 6)
    np.testing.assert_allclose(a.T @ col1, 0, atol=1e-12)
    assert col1[6] == 0  # branch (4, 5) feeds a leaf: its flow is fixed by KCL
    assert col1[3] > 0  # the PST pushes flow through its own branch
    _, base = nodal_solve(FR, TO, B, INJ, 6)
    np.testing.assert_allclose(base[6], 1.0)


# The worked example's SPICE netlist: the DC model as a resistive circuit, swept over the PST angle
NETLIST = Path(__file__).resolve().parent / 'pst_flows.cir'
# .meas results carry six significant digits
MEAS_TOL = 5e-6


def test_spice_sweep_matches_the_closed_formula():
    result = run_netlist(NETLIST)
    alpha_deg = np.degrees(result['v-sweep'])
    np.testing.assert_allclose(alpha_deg, np.linspace(-10, 10, 21), atol=1e-9)
    f_a, f_b = two_path_flows(alpha_deg)
    np.testing.assert_allclose(result['vma#branch'], f_a, atol=1e-9)
    np.testing.assert_allclose(result['vmb#branch'], f_b, atol=1e-9)


def test_spice_measures_quote_the_worked_example():
    m = run_netlist(NETLIST).measures
    assert m['fa_0'] == pytest.approx(0.75, abs=MEAS_TOL)
    assert m['fb_0'] == pytest.approx(0.25, abs=MEAS_TOL)
    assert m['fa_per_deg'] == pytest.approx(slope_per_degree(), abs=MEAS_TOL)
    assert m['alpha_fb_zero'] == pytest.approx(np.radians(alpha_for_zero_flow_b()), abs=MEAS_TOL)
    assert m['fb_10deg'] == pytest.approx(two_path_flows(10.0)[1], abs=MEAS_TOL)
    assert round(m['fb_10deg'], 4) == -0.1863


def test_spice_without_the_parallel_path_the_pst_cannot_move_the_flow():
    text = NETLIST.read_text(encoding='utf-8')
    assert 'Rb rb 0 0.3' in text
    result = run_spice(text.replace('Rb rb 0 0.3', 'Rb rb 0 1e12'))
    np.testing.assert_allclose(result['vma#branch'], 1.0, atol=1e-9)
