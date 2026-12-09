from pathlib import Path

import numpy as np
import pytest
from triangle import FRM, TO, lodf, ptdf

from spice import run_netlist, run_spice


def test_ptdf_by_hand():
    h = ptdf()
    np.testing.assert_allclose(h[:, 2], 0)  # slack column
    np.testing.assert_allclose(h[:, 0], [1 / 3, 2 / 3, 1 / 3])  # inject at bus 1: detour 1-2-3 takes a third
    np.testing.assert_allclose(h[:, 1], [-1 / 3, 1 / 3, 2 / 3])  # inject at bus 2: detour 2-1-3 takes a third


def test_lodf_by_hand_and_current_divider():
    expected = np.array([[-1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, -1.0]])
    np.testing.assert_allclose(lodf(), expected, atol=1e-12)
    h = ptdf()
    np.testing.assert_allclose(np.diag(h[:, FRM] - h[:, TO]), 2 / 3)  # h_kk = x_other / (x_k + x_other) = 2/3


# The page's SPICE netlist of the triangle: 1 A injected at bus 1, ground (the slack) at bus 3
NETLIST = Path(__file__).resolve().parent / 'triangle.cir'
BRANCH_LINES = ('R12 m12 b2 1', 'R13 m13 b3 1', 'R23 m23 b3 1')  # branches 1-2, 1-3, 2-3 in the code's order
P = np.array([1.0, 0.0, -1.0])


def _flows(result) -> np.ndarray:
    return np.array([result.value(f'v{name}#branch') for name in ('12', '13', '23')])


def test_spice_triangle_gives_the_ptdf_column_of_bus_1():
    result = run_netlist(NETLIST)
    np.testing.assert_allclose(_flows(result), ptdf() @ P, atol=1e-9)
    np.testing.assert_allclose(_flows(result), [1 / 3, 2 / 3, 1 / 3], atol=1e-9)
    assert abs(result.value('vslack#branch') - 1.0) < 1e-9  # the slack takes the unit back
    # node voltages are the angles of the hand derivation, theta = (2/3, 1/3, 0)
    np.testing.assert_allclose([result.value(f'b{i}') for i in (1, 2, 3)], [2 / 3, 1 / 3, 0], atol=1e-9)


@pytest.mark.parametrize('k', range(3))
def test_spice_open_branch_gives_the_lodf_column(k):
    text = NETLIST.read_text(encoding='utf-8')
    line = BRANCH_LINES[k]
    assert line in text
    before = _flows(run_netlist(NETLIST))
    after = _flows(run_spice(text.replace(line, line[:-1] + '1e12')))
    # a 1e12 ohm branch carries about 1e-12 A, so the ratio matches the LODF to about 1e-11
    np.testing.assert_allclose((after - before) / before[k], lodf()[:, k], atol=1e-9)
    np.testing.assert_allclose(after, before + lodf()[:, k] * before[k], atol=1e-9)
    if k == 0:  # the page's numbers: 1/3, 2/3, 1/3 become 0, 1, 0
        np.testing.assert_allclose(after, [0, 1, 0], atol=1e-9)
