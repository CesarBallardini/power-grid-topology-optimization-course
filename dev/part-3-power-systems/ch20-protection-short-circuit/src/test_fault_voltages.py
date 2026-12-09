from pathlib import Path

import numpy as np
import pytest
from fault_levels import FIVE_BUS, Grid, split_comparison
from fault_voltages import contributions, into_bus, retained_voltages, split_case

from spice import run_netlist, run_spice


def test_retained_voltages_of_a_two_bus_divider():
    # Source 1 ohm at bus 0, 3 ohm to bus 1: a fault at bus 1 leaves 3 / 4 of the voltage at bus 0
    np.testing.assert_allclose(retained_voltages(Grid([(0, 1, 3.0)], {0: 1.0}, 2), 1), [0.75, 0.0])


def test_base_fault_at_bus_3():
    res = contributions(FIVE_BUS, 2, 110.0)
    assert res['ik_ka'] == pytest.approx(12.37, abs=0.005)
    np.testing.assert_allclose(res['retained'], [0.76, 0.33, 0.0, 0.35, 0.82], atol=0.005)
    # branches 1-2, 2-3, 3-4, 4-5, 2-4, 1-3, positive from the first bus to the second
    np.testing.assert_allclose(res['branch_ka'], [3.77, 3.87, -4.04, -4.15, -0.10, 4.45], atol=0.005)
    assert res['source_ka'][0] == pytest.approx(8.22, abs=0.005)
    assert res['source_ka'][4] == pytest.approx(4.15, abs=0.005)


def test_currents_into_the_faulted_bus_add_up_to_ikss():
    for grid in (FIVE_BUS, split_case()):
        res = contributions(grid, 2, 110.0)
        assert into_bus(grid, res, 2) == pytest.approx(res['ik_ka'], rel=1e-12)
        for bus in range(grid.n_bus):  # and Kirchhoff's current law holds at every other bus
            if bus != 2:
                assert into_bus(grid, res, bus) == pytest.approx(0.0, abs=1e-12)


def test_after_the_split_all_fault_current_comes_through_2_3():
    grid = split_case()
    res = contributions(grid, 2, 110.0)
    assert res['ik_ka'] == pytest.approx(split_comparison()[1][2], rel=1e-12)  # 5.55 kA, as in Exercise 2
    assert res['branch_ka'][1] == pytest.approx(res['ik_ka'], rel=1e-12)
    np.testing.assert_allclose(res['retained'], [0.88, 0.48, 0.0, 0.76, 0.93, 0.80], atol=0.005)
    # the moved branches now carry only the through-flow 1 -> 6 -> 4, and 2-4 picks up current
    assert res['branch_ka'][2] == pytest.approx(res['branch_ka'][5]) == pytest.approx(0.48, abs=0.005)
    assert res['branch_ka'][4] == pytest.approx(-1.99, abs=0.005)


def test_buses_below_half_voltage():
    assert np.flatnonzero(retained_voltages(FIVE_BUS, 2) < 0.5).tolist() == [1, 2, 3]
    assert np.flatnonzero(retained_voltages(split_case(), 2) < 0.5).tolist() == [1, 2]


# The page's SPICE netlist of the same fault, simulated in the browser's engine. It runs at omega = 1 rad/s with
# L = X: the bus voltages are in phase with the sources and every current lags them by 90 degrees, so a SPICE
# current times j is the real current of the Python model.
NETLIST = Path(__file__).resolve().parent / 'fault_voltages.cir'
BRANCHES = ('l12', 'l23', 'l34', 'l45', 'l24', 'l13')  # the inductors, in the order of FIVE_BUS.branches
SPLIT = (('L34 3 4', 'L34 6 4'), ('L13 1 3', 'L13 1 6'))
V_PRE_V = 1.1 * 110e3 / np.sqrt(3)


def _check(result, grid: Grid) -> None:
    res = contributions(grid, 2, 110.0)
    tol = 1e-9 * res['ik_ka']
    np.testing.assert_allclose(1j * result.value('vf#branch') / 1e3, res['ik_ka'], rtol=0, atol=tol)
    branch = np.array([1j * result.value(f'{b}#branch') / 1e3 for b in BRANCHES])
    np.testing.assert_allclose(branch, res['branch_ka'], rtol=0, atol=tol)
    sources = [1j * result.value(f'ls{bus + 1}#branch') / 1e3 for bus in res['source_ka']]
    np.testing.assert_allclose(sources, list(res['source_ka'].values()), rtol=0, atol=tol)
    retained = np.array([result.value(str(bus + 1)) for bus in range(grid.n_bus)]) / V_PRE_V
    np.testing.assert_allclose(retained, res['retained'], rtol=0, atol=1e-9)


def _kv(result, bus: int) -> float:
    return abs(result.value(str(bus))) / 1e3


def test_spice_fault_at_bus_3_matches_contributions():
    result = run_netlist(NETLIST)
    _check(result, FIVE_BUS)
    # the bus voltages the page quotes, in kV
    np.testing.assert_allclose([_kv(result, b) for b in range(1, 6)], [53.41, 23.24, 0, 24.26, 57.42], atol=5e-3)


def test_spice_split_matches_split_case():
    text = NETLIST.read_text(encoding='utf-8')
    for old, new in SPLIT:
        assert old in text
        text = text.replace(old, new)
    result = run_spice(text)
    _check(result, split_case())
    assert _kv(result, 4) == pytest.approx(53.21, abs=5e-3)
