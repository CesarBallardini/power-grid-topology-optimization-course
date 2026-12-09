import warnings
from pathlib import Path

import numpy as np
import pandapower.shortcircuit as sc
import pytest
from zero_sequence import (
    STATES,
    correction_factor,
    fault_currents,
    pandapower_currents,
    pandapower_net,
    sequence_impedances,
    transformer_reactance,
)

from spice import run_netlist, run_spice


def test_transformer_reactance_at_220_kv():
    assert transformer_reactance() == pytest.approx(0.12 * 220**2 / 250)


def test_positive_sequence_does_not_see_the_transformer():
    results = [fault_currents(s) for s in STATES]
    for r in results:
        assert r['z1_ohm'] == pytest.approx(29.324, abs=1e-3)
        assert r['ik3_ka'] == pytest.approx(4.765, abs=1e-3)


def test_zero_sequence_and_slg_currents_by_state():
    out, ynd, ynyn = (fault_currents(s) for s in STATES)
    assert out['z0_ohm'] == pytest.approx(80.0) and ynyn['z0_ohm'] == pytest.approx(80.0)
    assert ynd['z0_ohm'] == pytest.approx(18.00, abs=0.005)
    assert out['ik1_ka'] == pytest.approx(3.02, abs=0.005) and out['ratio'] == pytest.approx(0.63, abs=0.005)
    assert ynd['ik1_ka'] == pytest.approx(5.47, abs=0.005) and ynd['ratio'] == pytest.approx(1.15, abs=0.005)
    assert ynyn['ik1_ka'] == pytest.approx(out['ik1_ka'])


def test_pandapower_agrees_up_to_the_transformer_correction_factor():
    assert correction_factor() == pytest.approx(0.9748, abs=1e-4)
    i3, i1 = pandapower_currents(None)
    assert i3 == pytest.approx(fault_currents(STATES[0])['ik3_ka'], rel=1e-6)
    assert i1 == pytest.approx(fault_currents(STATES[0])['ik1_ka'], rel=1e-3)
    i3, i1 = pandapower_currents('YNd')
    assert i3 == pytest.approx(4.765, abs=1e-3)
    assert i1 == pytest.approx(5.49, abs=0.005)  # K_T shrinks the transformer's Z0: 5.49 instead of 5.47
    _, i1 = pandapower_currents('YNy')
    assert i1 == pytest.approx(3.02, abs=0.005)


def test_no_single_phase_current_behind_the_delta():
    net = pandapower_net('YNd')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='An ill-conditioned matrix detected')  # see pandapower_currents
        sc.calc_sc(net, fault='1ph', case='max', branch_results=False)
    assert net.res_bus_sc.ikss_ka.iloc[2] == pytest.approx(0.0, abs=1e-9)


# The page's SPICE netlist: the three sequence networks in series, at omega = 1 rad/s with L = X. The 1e12 ohm
# (out) or 1 micro-ohm (in) resistor of the transformer branch is in quadrature with the reactances, so it changes
# the magnitudes by less than 1e-12.
NETLIST = Path(__file__).resolve().parent / 'zero_sequence.cir'
OUT_LINE = 'Rt t z 1e12'


def _check(result, state: str) -> None:
    expected = fault_currents(state)
    i1 = result.value('vf#branch')
    assert abs(result.value('ia')) / 1e3 == pytest.approx(expected['ik1_ka'], rel=1e-9)
    assert abs(result.value('ia') - 3 * i1) < 1e-9 * abs(i1)
    # v(p) = V1 = E - Z1 I1 and v(n) = V1 + V2 = -V0 = Z0 I1 at bus 2: the three add up to zero at the fault
    # (magnitudes: the resistor's quadrature drop turns the phasors by up to 3e-8 rad)
    e = 1.1 * 220e3 / np.sqrt(3)
    z1, z0 = sequence_impedances(state)
    assert abs(result.value('p')) == pytest.approx(abs(e - z1 * i1), rel=1e-9)
    assert abs(result.value('n')) == pytest.approx(abs(z0 * i1), rel=1e-9)


def test_spice_slg_fault_without_the_transformer():
    result = run_netlist(NETLIST)
    _check(result, 'out of service')
    # the numbers the page quotes, in kA and kV
    assert abs(result.value('vf#branch')) / 1e3 == pytest.approx(1.008, abs=5e-4)
    assert abs(result.value('p')) / 1e3 == pytest.approx(110.17, abs=5e-3)
    assert abs(result.value('n')) / 1e3 == pytest.approx(80.62, abs=5e-3)


def test_spice_slg_fault_with_the_ynd_transformer():
    text = NETLIST.read_text(encoding='utf-8')
    assert OUT_LINE in text
    result = run_spice(text.replace(OUT_LINE, 'Rt t z 1e-6'))
    _check(result, 'YNd')
    assert abs(result.value('vf#branch')) / 1e3 == pytest.approx(1.823, abs=5e-4)
