import warnings

import pandapower.shortcircuit as sc
import pytest
from zero_sequence import (
    STATES,
    correction_factor,
    fault_currents,
    pandapower_currents,
    pandapower_net,
    transformer_reactance,
)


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
