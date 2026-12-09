from pathlib import Path

import numpy as np
import pytest
from fault_levels import (
    FIVE_BUS,
    Grid,
    feeder_impedance,
    ikss_ka,
    skss_mva,
    slg_current,
    split_comparison,
    three_phase_current,
    worked_example,
)
from station_sc import station_table

from spice import run_netlist, run_spice


def test_worked_example_numbers_of_the_chapter():
    r = worked_example()
    assert r['zq1_ohm'] == pytest.approx(6.66, abs=0.01) and r['zq2_ohm'] == pytest.approx(8.87, abs=0.01)
    assert r['z1_ohm'] == pytest.approx(22.66, abs=0.01) and r['z2_ohm'] == pytest.approx(32.87, abs=0.01)
    assert r['zk_closed_ohm'] == pytest.approx(13.41, abs=0.01)
    assert r['ik_closed_ka'] == pytest.approx(10.4, abs=0.05)
    assert r['ik_open_busbar1_ka'] == pytest.approx(6.2, abs=0.05)
    assert r['ik_open_busbar2_ka'] == pytest.approx(4.3, abs=0.05)


def test_iec_formulas_are_consistent():
    zq = feeder_impedance(8000.0)
    ik = ikss_ka(zq)
    assert skss_mva(ik) == pytest.approx(8000.0, rel=1e-9)  # sqrt(3) Un c Un / (sqrt(3) Zq) = c Un^2 / Zq = S''kQ


def test_slg_exceeds_three_phase_only_when_z0_is_below_z1():
    e, z1 = 1.0, 0.2j
    for z0, expected in ((0.1j, 1.2), (0.2j, 1.0), (0.6j, 0.6)):
        ratio = abs(slg_current(e, z1, z1, z0)) / abs(three_phase_current(e, z1))
        assert ratio == pytest.approx(expected)


def test_zbus_diagonal_is_the_thevenin_impedance():
    g = Grid(branches=[(0, 1, 4.0)], sources={0: 1.0}, n_bus=2)
    np.testing.assert_allclose(np.diag(g.zbus()), [1.0, 5.0])
    assert g.fault_currents(110.0)[1] == pytest.approx(ikss_ka(5.0, 110.0))


def test_split_changes_the_split_bus_and_its_neighbour_most():
    before, after, change = split_comparison()
    assert len(before) == FIVE_BUS.n_bus and len(after) == FIVE_BUS.n_bus + 1
    assert np.all(after[: FIVE_BUS.n_bus] <= before + 1e-9)  # removing paths never raises a fault level
    assert set(np.flatnonzero(np.abs(change) > 10).tolist()) == {1, 2}
    assert abs(change[0]) < 1 and abs(change[4]) < 1  # the infeed buses barely notice


# The page's SPICE netlist of the worked example, simulated in the browser's engine. It runs at omega = 1 rad/s
# with L = X, so its currents are those of the hand calculation; the 1 micro-ohm coupler adds a resistive drop in
# quadrature with the reactive ones, which changes the magnitudes by about 1e-15.
NETLIST = Path(__file__).resolve().parent / 'busbar_coupler.cir'
CLOSED_LINE, FAULT_S1 = 'Rc S1 S2 1e-6', 'Vf S1'


def _ka(result, name: str) -> float:
    return abs(result.value(name)) / 1e3


def test_spice_coupler_closed_gives_the_parallel_fault_level():
    result = run_netlist(NETLIST)
    hand = worked_example()
    assert _ka(result, 'vf#branch') == pytest.approx(hand['ik_closed_ka'], rel=1e-9)
    # both busbars sit at zero volts, so each infeed delivers exactly its split-station current
    assert _ka(result, 'l1#branch') == pytest.approx(hand['ik_open_busbar1_ka'], rel=1e-9)
    assert _ka(result, 'l2#branch') == pytest.approx(hand['ik_open_busbar2_ka'], rel=1e-9)


def test_spice_coupler_open_gives_each_busbar_its_own_fault_level():
    text = NETLIST.read_text(encoding='utf-8')
    assert CLOSED_LINE in text and FAULT_S1 in text
    hand = worked_example()
    opened = text.replace(CLOSED_LINE, 'Rc S1 S2 1e12')
    assert _ka(run_spice(opened), 'vf#branch') == pytest.approx(hand['ik_open_busbar1_ka'], rel=1e-9)
    assert _ka(run_spice(opened.replace(FAULT_S1, 'Vf S2')), 'vf#branch') == pytest.approx(
        hand['ik_open_busbar2_ka'], rel=1e-9
    )
    # with the coupler closed a fault on S2 is the same as one on S1
    moved = run_spice(text.replace(FAULT_S1, 'Vf S2'))
    assert _ka(moved, 'vf#branch') == pytest.approx(hand['ik_closed_ka'], rel=1e-9)


def test_spice_agrees_with_pandapower_on_the_hand_calculation_grid():
    # pandapower's external grids carry R/X = 0.1, which the netlist (reactances only, as the page) omits: with the
    # same |Z_Q| their reactance is smaller by 1/sqrt(1.01), so pandapower's currents are up to 0.011 kA higher.
    table = station_table(extra_paths=False, r_ohm_per_km=0.0)
    text = NETLIST.read_text(encoding='utf-8')
    opened = text.replace(CLOSED_LINE, 'Rc S1 S2 1e12')
    assert _ka(run_netlist(NETLIST), 'vf#branch') == pytest.approx(table.loc[('max', 'closed'), 'S1'], abs=0.02)
    assert _ka(run_spice(opened), 'vf#branch') == pytest.approx(table.loc[('max', 'open'), 'S1'], abs=0.02)
    s2 = run_spice(opened.replace(FAULT_S1, 'Vf S2'))
    assert _ka(s2, 'vf#branch') == pytest.approx(table.loc[('max', 'open'), 'S2'], abs=0.02)
