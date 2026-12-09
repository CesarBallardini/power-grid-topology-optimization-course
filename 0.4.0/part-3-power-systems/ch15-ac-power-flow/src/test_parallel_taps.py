import numpy as np
import pytest
from parallel_taps import dc_loop_flow_mw, tap_table, two_transformers


@pytest.fixture(scope='module')
def ratio():
    return tap_table('ratio')


@pytest.fixture(scope='module')
def phase():
    return tap_table('phase')


def test_neutral_taps_share_the_load_equally(ratio, phase):
    for table in (ratio, phase):
        np.testing.assert_allclose(table.loc[0, ['P1 (MW)', 'Q1 (Mvar)']], [75.1, 28.9], atol=0.05)
        np.testing.assert_allclose(table.loc[0, ['P2 (MW)', 'Q2 (Mvar)']], [75.1, 28.9], atol=0.05)


def test_ratio_taps_move_reactive_power_and_voltage(ratio):
    np.testing.assert_allclose(ratio.loc[[-4, 4], 'Q1 (Mvar)'], [75.6, -9.4], atol=0.05)
    dq = ratio['Q1 (Mvar)'] - ratio.loc[0, 'Q1 (Mvar)']
    np.testing.assert_allclose(dq[[-4, 4]], [46.7, -38.3], atol=0.05)  # around the estimate 0.05 / 0.12 pu
    np.testing.assert_allclose(ratio.loc[[-4, 4], '|V| 110 kV (pu)'], [1.009, 0.958], atol=5e-4)
    assert (ratio['P1 (MW)'] - ratio.loc[0, 'P1 (MW)']).abs().max() == pytest.approx(3.1, abs=0.05)


def test_phase_taps_move_active_power(phase):
    np.testing.assert_allclose(phase.loc[[-4, 4], 'P1 (MW)'], [160.8, -10.4], atol=0.05)
    assert (phase['Q1 (Mvar)'] - phase.loc[0, 'Q1 (Mvar)']).abs().max() == pytest.approx(6.3, abs=0.05)
    # the load is fixed, so whatever leaves one unit goes through the other, up to the losses the circulating
    # flow adds
    np.testing.assert_allclose(phase['P1 (MW)'] + phase['P2 (MW)'], 2 * phase.loc[0, 'P1 (MW)'], atol=0.5)


def test_dc_estimate_is_within_two_percent(phase):
    assert dc_loop_flow_mw(4) == pytest.approx(87.3, abs=0.05)
    swing = phase.loc[-4, 'P1 (MW)'] - phase.loc[0, 'P1 (MW)']
    assert swing == pytest.approx(85.7, abs=0.05)
    assert swing / dc_loop_flow_mw(4) == pytest.approx(0.98, abs=0.01)


def test_kind_is_checked():
    with pytest.raises(ValueError, match='kind'):
        two_transformers(0, 'tabular')
