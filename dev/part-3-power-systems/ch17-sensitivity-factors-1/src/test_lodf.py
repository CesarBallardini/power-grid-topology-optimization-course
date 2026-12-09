from pathlib import Path

import numpy as np
import pytest
from lodf import lodf_column, n1_flows, ptdf_matrix

from spice import run_netlist, run_spice

FRM, TO = np.array([0, 0, 1, 1, 2]), np.array([1, 2, 2, 3, 3])
X = np.array([0.1, 0.2, 0.1, 0.2, 0.1])
P = np.array([100.0, 0.0, 0.0, -100.0])


def test_ptdf_columns_sum_rule():
    h = ptdf_matrix(FRM, TO, X, 4)
    assert np.allclose(h[:, 0], 0)  # the slack column is zero
    f = h @ P
    a = np.zeros((5, 4))
    a[np.arange(5), FRM], a[np.arange(5), TO] = 1, -1
    np.testing.assert_allclose(a.T @ f, P, atol=1e-12)


@pytest.mark.parametrize('k', range(5))
def test_lodf_matches_resolving_without_the_branch(k):
    h = ptdf_matrix(FRM, TO, X, 4)
    keep = np.arange(5) != k
    f_ref = np.zeros(5)
    f_ref[keep] = ptdf_matrix(FRM[keep], TO[keep], X[keep], 4) @ P
    np.testing.assert_allclose(n1_flows(h, FRM, TO, P)[k], f_ref, atol=1e-9)


def test_bridge_raises():
    frm, to, x = np.array([0, 1]), np.array([1, 2]), np.array([0.1, 0.1])
    h = ptdf_matrix(frm, to, x, 3)
    with pytest.raises(ValueError, match='splits'):
        lodf_column(h, frm, to, 0)


# The page's SPICE netlist of the same grid, in pu: 1 A = 100 MW
NETLIST = Path(__file__).resolve().parent / 'lodf.cir'
BRANCH_LINES = ('R0 m0 b1 0.1', 'R1 m1 b2 0.2', 'R2 m2 b2 0.1', 'R3 m3 b3 0.2', 'R4 m4 b3 0.1')
GENERATOR_LINE = 'Igen 0 b0 DC 1\n'


def _flows_mw(result) -> np.ndarray:
    return 100.0 * np.array([result.value(f'vbr{k}#branch') for k in range(5)])


def test_spice_base_flows_match_the_ptdf():
    result = run_netlist(NETLIST)
    h = ptdf_matrix(FRM, TO, X, 4)
    np.testing.assert_allclose(_flows_mw(result), h @ P, atol=1e-7)  # 1e-9 pu
    np.testing.assert_allclose(h @ P, [60, 40, 20, 40, 60], atol=1e-9)
    assert abs(result.value('vslack#branch')) < 1e-9


@pytest.mark.parametrize('k', range(5))
def test_spice_open_branch_gives_the_n1_row_and_the_lodf_column(k):
    text = NETLIST.read_text(encoding='utf-8')
    line = BRANCH_LINES[k]
    assert line in text
    old_r = line.split()[-1]
    after = _flows_mw(run_spice(text.replace(line, line[: -len(old_r)] + '1e12')))
    h = ptdf_matrix(FRM, TO, X, 4)
    np.testing.assert_allclose(after, n1_flows(h, FRM, TO, P)[k], atol=1e-7)  # 1e-9 pu; the open branch ~1e-12 A
    before = _flows_mw(run_netlist(NETLIST))
    np.testing.assert_allclose((after - before) / before[k], lodf_column(h, FRM, TO, k), atol=1e-9)


def test_spice_lodf_numbers_quoted_on_the_page():
    h = ptdf_matrix(FRM, TO, X, 4)
    n1 = n1_flows(h, FRM, TO, P)
    np.testing.assert_allclose(n1[2], [50, 50, 0, 50, 50], atol=1e-9)
    np.testing.assert_allclose(n1[0], [0, 100, -25, 25, 75], atol=1e-9)
    np.testing.assert_allclose(lodf_column(h, FRM, TO, 0), [-1, 1, -0.75, -0.25, 0.25], atol=1e-12)


def test_spice_injection_at_the_slack_bus_goes_to_ground():
    text = NETLIST.read_text(encoding='utf-8')
    assert GENERATOR_LINE in text
    result = run_spice(text.replace(GENERATOR_LINE, ''))
    h = ptdf_matrix(FRM, TO, X, 4)
    np.testing.assert_allclose(_flows_mw(result), h @ P, atol=1e-7)  # unchanged
    np.testing.assert_allclose(_flows_mw(result) / 100, -h[:, 3], atol=1e-9)  # the load's PTDF column
    # the ground wire now supplies the load: i(vslack) is positive from bus 0 into ground, so it reads -1
    assert abs(result.value('vslack#branch') + 1.0) < 1e-9
