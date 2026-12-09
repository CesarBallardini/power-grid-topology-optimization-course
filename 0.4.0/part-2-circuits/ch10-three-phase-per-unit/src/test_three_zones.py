import numpy as np
import pytest
from three_zones import pandapower_solution, per_unit_solution, series_pu, zone_bases


@pytest.fixture(scope='module')
def ppr():
    return pandapower_solution()


def test_zone_bases_follow_the_turns_ratios():
    assert zone_bases() == pytest.approx({'gen': 19.0, 'line': 380.0, 'load': 110.0})


def test_series_elements_on_the_system_base():
    z = series_pu()
    np.testing.assert_allclose(z['t1'], 0.14 * (400 / 380) ** 2 * 100 / 600 * 1j)
    np.testing.assert_allclose(z['t1'].imag, 0.0259, atol=5e-5)
    np.testing.assert_allclose(z['line'], (3.6 + 36j) / 1444)
    np.testing.assert_allclose([z['line'].real, z['line'].imag], [0.0025, 0.0249], atol=5e-5)
    np.testing.assert_allclose(z['t2'], 0.04j)


def test_currents_generator_voltage_and_power():
    pu = per_unit_solution()
    np.testing.assert_allclose(abs(pu['i_pu']), 2.0 / 0.9)
    np.testing.assert_allclose(list(pu['i_a'].values()), [6752.6, 337.6, 1166.4], atol=0.05)
    np.testing.assert_allclose(abs(pu['v_gen_pu']), 1.1075, atol=5e-5)
    np.testing.assert_allclose(pu['v_gen_kv'], 21.043, atol=5e-4)
    np.testing.assert_allclose(pu['angle_deg'], 9.31, atol=5e-3)
    np.testing.assert_allclose([pu['s_gen_mva'].real, pu['s_gen_mva'].imag], [201.23, 141.70], atol=5e-3)


def test_pandapower_moves_the_nameplate_mismatch_into_the_tap(ppr):
    np.testing.assert_allclose(ppr['tap']['T1'], 400 / 380)
    np.testing.assert_allclose([ppr['tap']['line'], ppr['tap']['T2']], [1.0, 1.0])
    np.testing.assert_allclose(ppr['x_pu']['T1'], 0.14 * 100 / 600)
    np.testing.assert_allclose(ppr['x_pu']['T2'], 0.04)
    np.testing.assert_allclose(ppr['x_pu']['line'], 36 / 1444)
    # referred through the tap, pandapower's x is the hand value
    np.testing.assert_allclose(ppr['tap']['T1'] ** 2 * ppr['x_pu']['T1'], series_pu()['t1'].imag)


def test_pandapower_gives_the_same_kilovolts_and_amperes(ppr):
    pu = per_unit_solution()
    np.testing.assert_allclose(ppr['vm_gen_pu'], 1.0521, atol=5e-5)
    np.testing.assert_allclose(ppr['v_gen_kv'], pu['v_gen_kv'], rtol=1e-8)
    np.testing.assert_allclose(ppr['angle_deg'], pu['angle_deg'], rtol=1e-7)
    np.testing.assert_allclose(list(ppr['i_a'].values()), list(pu['i_a'].values()), rtol=1e-7)
    np.testing.assert_allclose(ppr['s_gen_mva'], pu['s_gen_mva'], rtol=1e-7)
