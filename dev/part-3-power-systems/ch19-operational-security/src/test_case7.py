from pathlib import Path

import numpy as np
import pytest
from case7 import (
    LIMIT,
    N_LINE,
    NAMES,
    binding,
    dispatch,
    flows,
    lodf,
    n1_loading,
    pandapower_n1,
    pandapower_net,
    split_bus,
)

from spice import run_netlist, run_spice


def test_opf_and_scopf_of_the_worked_example():
    opf, scopf = dispatch(), dispatch(range(N_LINE))
    assert opf.fun == pytest.approx(4300) and scopf.fun == pytest.approx(4400)
    np.testing.assert_allclose(opf.x, [250, 90, 0], atol=1e-6)
    np.testing.assert_allclose(scopf.x, [240, 100, 0], atol=1e-6)
    assert n1_loading(opf.x).max() == pytest.approx(250 / 240 * 100)
    assert n1_loading(scopf.x).max() == pytest.approx(100)
    assert binding(scopf.x) == [('L1-2', 'L1-3'), ('L1-3', 'L1-2')]


@pytest.mark.parametrize('k', range(N_LINE))
def test_lodf_post_contingency_flows_satisfy_kirchhoff(k):
    pg = dispatch().x
    f = flows(pg, out=k)
    assert f[k] == 0
    inj = np.zeros(7)
    for g, bus in zip(pg, (1, 2, 7), strict=True):
        inj[bus - 1] += g
    inj -= np.array([0, 0, 80, 100, 90, 70, 0.0])
    a = np.zeros((N_LINE, 7))
    for i, (frm, to) in enumerate([(n.split('-')[0][1:], n.split('-')[1]) for n in NAMES]):
        a[i, int(frm) - 1], a[i, int(to) - 1] = 1, -1
    np.testing.assert_allclose(a.T @ f, inj, atol=1e-9)
    # the other lines pick up the lost flow in proportion to the LODF column
    base = flows(pg)
    keep = np.arange(N_LINE) != k
    np.testing.assert_allclose(f[keep], base[keep] + lodf(k)[keep] * base[k], atol=1e-9)


def test_dc_flows_agree_with_pandapower():
    pg = dispatch().x
    net = pandapower_net(pg)
    import pandapower as pp

    pp.rundcpp(net)
    np.testing.assert_allclose(net.res_line.p_from_mw.to_numpy(), flows(pg), atol=1e-6)


def test_split_bus_moves_the_lines_and_lowers_line_3_6():
    lim = LIMIT.copy()
    lim[NAMES.index('L3-6')] = 100
    pg = dispatch(range(N_LINE)).x
    assert n1_loading(pg, lim).max() == pytest.approx(111.5, abs=0.05)
    net = split_bus(pandapower_net(pg, lim), 6, ['L3-6', 'L6-7'])
    on_new_bus = net.line.index[(net.line.from_bus == 7) | (net.line.to_bus == 7)]
    assert len(net.bus) == 8 and list(on_new_bus) == [NAMES.index('L3-6'), NAMES.index('L6-7')]
    worst = pandapower_n1(net)
    assert worst[NAMES.index('L3-6')] == pytest.approx(60.2, abs=0.05)
    assert (100 * worst / lim).max() == pytest.approx(100, abs=1e-6)


# Exercise 9's SPICE netlist: the same grid as a resistor network (pu as ohms and amperes, bus 1 grounded),
# with line 1-2 out. Its ammeters read the line flows in pu.
NETLIST = Path(__file__).resolve().parent / 'case7.cir'
OPF_PG = np.array([250, 90, 0.0])
L12_OUT = 'RL12 m12 2 1e12'
ACTION_1 = [('RL13 m13 3 0.15', 'RL13 m13 3b 0.15'), ('VL36 3 m36 DC 0', 'VL36 3b m36 DC 0')]
ACTION_9 = [('RL36 m36 6 0.14', 'RL36 m36 6b 0.14'), ('RL46 m46 6 0.12', 'RL46 m46 6b 0.12')]


def _spice_flows(replacements=()) -> np.ndarray:
    """The ammeter readings of the netlist after the given text edits, in MW."""
    text = NETLIST.read_text(encoding='utf-8')
    for old, new in replacements:
        assert old in text
        text = text.replace(old, new)
    result = run_spice(text)
    return 100 * np.array([result.value(f'v{name.replace("-", "")}#branch') for name in NAMES])


def _split_flows(bus: int, moved: list[str]) -> np.ndarray:
    """pandapower's DC flows of the OPF dispatch with ``moved`` on a second busbar of ``bus`` and L1-2 out, in MW."""
    import pandapower as pp

    net = split_bus(pandapower_net(OPF_PG), bus, moved)
    net.line.at[NAMES.index('L1-2'), 'in_service'] = False
    pp.rundcpp(net)
    return net.res_line.p_from_mw.to_numpy()


def test_spice_netlist_gives_the_post_outage_flows():
    np.testing.assert_allclose(dispatch().x, OPF_PG, atol=1e-6)
    result = run_netlist(NETLIST)
    f = 100 * np.array([result.value(f'v{name.replace("-", "")}#branch') for name in NAMES])
    np.testing.assert_allclose(f, flows(OPF_PG, out=NAMES.index('L1-2')), rtol=0, atol=1e-9)
    assert f[NAMES.index('L1-3')] == pytest.approx(250, abs=1e-9)
    # ground, the slack, supplies the 2.5 A (250 MW) of bus 1
    assert result.value('vslack#branch') == pytest.approx(-2.5, abs=1e-12)


def test_spice_base_case_with_line_1_2_back():
    f = _spice_flows([(L12_OUT, 'RL12 m12 2 0.10')])
    np.testing.assert_allclose(f, flows(OPF_PG), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ('replacements', 'bus', 'moved', 'line', 'mw'),
    [(ACTION_1, 3, ['L1-3', 'L3-6'], 'L3-6', 250.0), (ACTION_9, 6, ['L3-6', 'L4-6'], 'L3-6', 41.2181)],
    ids=['action-1', 'action-9'],
)
def test_spice_split_moves_flows_beyond_bus_3_but_not_line_1_3(replacements, bus, moved, line, mw):
    f = _spice_flows(replacements)
    np.testing.assert_allclose(f, _split_flows(bus, moved), rtol=0, atol=1e-9)
    assert f[NAMES.index('L1-3')] == pytest.approx(250, abs=1e-9)
    assert f[NAMES.index(line)] == pytest.approx(mw, abs=5e-5)
