import math

import numpy as np
from line_parameters import all_bundles, bundle_gmr, gmd, matching_gmd, pandapower_type, wave_speed_km_per_s


def test_geometric_mean_distance():
    np.testing.assert_allclose(gmd(), 10 * 2 ** (1 / 3))
    np.testing.assert_allclose(gmd(), 12.60, atol=5e-3)


def test_bundle_gmr_of_a_pair_and_a_square():
    np.testing.assert_allclose(bundle_gmr(0.01, 2, 0.4), math.sqrt(0.01 * 0.4))
    np.testing.assert_allclose(bundle_gmr(0.01, 4, 0.4), 2 ** (1 / 8) * (0.01 * 0.4**3) ** (1 / 4))


def test_reactance_capacitance_surge_impedance_and_loading():
    p = all_bundles()
    np.testing.assert_allclose([p[n]['x_ohm_per_km'] for n in (1, 2, 4)], [0.4375, 0.3271, 0.2665], atol=5e-5)
    np.testing.assert_allclose([p[n]['c_nf_per_km'] for n in (1, 2, 4)], [8.29, 10.95, 13.31], atol=5e-3)
    np.testing.assert_allclose([p[n]['zc_ohm'] for n in (1, 2, 4)], [410, 308, 252], atol=0.5)
    np.testing.assert_allclose([p[n]['sil_mw'] for n in (1, 2, 4)], [352, 468, 572], atol=0.5)


def test_bundling_lowers_x_and_raises_c_and_the_loading():
    p = all_bundles()
    assert p[1]['x_ohm_per_km'] > p[2]['x_ohm_per_km'] > p[4]['x_ohm_per_km']
    assert p[1]['c_nf_per_km'] < p[2]['c_nf_per_km'] < p[4]['c_nf_per_km']
    assert p[1]['sil_mw'] < p[2]['sil_mw'] < p[4]['sil_mw']


def test_waves_on_the_computed_lines_travel_just_below_the_speed_of_light():
    for p in all_bundles().values():
        assert 290_000 < wave_speed_km_per_s(p['x_ohm_per_km'], p['c_nf_per_km']) < 299_792


def test_pandapower_type_is_faster_than_light():
    t = pandapower_type()
    assert (t['x_ohm_per_km'], t['c_nf_per_km']) == (0.253, 11)
    np.testing.assert_allclose(wave_speed_km_per_s(t['x_ohm_per_km'], t['c_nf_per_km']), 335_984, atol=0.5)
    np.testing.assert_allclose(matching_gmd(t['x_ohm_per_km'], t['c_nf_per_km']), [10.2, 30.3], atol=0.05)
