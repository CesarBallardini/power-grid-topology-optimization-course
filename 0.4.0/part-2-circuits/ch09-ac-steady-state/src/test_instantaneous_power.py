from pathlib import Path

import numpy as np
from instantaneous_power import mean_and_swing, sample_power

from spice import run_netlist, run_spice

NETLIST = Path(__file__).resolve().parent / 'instantaneous_power.cir'
# The netlist's load, 18.4 + j13.8 ohm, draws 10 A at atan(13.8/18.4) = 36.8699 degrees; the exercise rounds it to
# 36.87, which moves P by 2.4 mW. Its .tran uses 10 us steps (trapezoidal rule): p(t) stays within 0.04 W of the
# closed form, 2e-5 of S, so the SPICE checks use 0.1 W.
SPICE_TOL_W = 0.1


def test_mean_is_active_power_and_swing_is_apparent_power():
    for phi in (0.0, 36.87, 60.0, 90.0):
        _, _, _, p = sample_power(230.0, 10.0, phi)
        mean, swing = mean_and_swing(p)
        np.testing.assert_allclose(mean, 2300 * np.cos(np.radians(phi)), atol=1e-6)
        np.testing.assert_allclose(swing, 2300.0, rtol=1e-5)


def test_power_oscillates_at_twice_the_frequency():
    t, _, _, p = sample_power(230.0, 10.0, 30.0, f_hz=50.0, n=4000)
    spectrum = np.abs(np.fft.rfft(p - p.mean()))
    assert np.argmax(spectrum) == 2  # second harmonic of the period
    assert p.min() < 0  # energy flows back to the source twice a period
    assert t[-1] < 0.02


def test_spice_power_matches_the_closed_form_and_sample_power():
    result = run_netlist(NETLIST)
    t, p = result['time'], result['p']
    assert t[0] >= 0.04 - 1e-9 and abs(t[-1] - 0.1) < 1e-9
    phi = np.arctan2(13.8, 18.4)
    w = 2 * np.pi * 50
    np.testing.assert_allclose(p, 2300 * np.cos(phi) + 2300 * np.cos(2 * w * t - phi), atol=SPICE_TOL_W)
    np.testing.assert_allclose(result['vl#branch'], np.sqrt(2) * 10 * np.cos(w * t - phi), atol=1e-4)
    _, _, _, p_py = sample_power(230.0, 10.0, 36.87)
    mean, swing = mean_and_swing(p_py)
    m = result.measures
    assert abs(m['pavg'] - mean) < SPICE_TOL_W and abs(m['pavg'] - 1840.0) < SPICE_TOL_W
    assert abs(m['pmin'] - p_py.min()) < SPICE_TOL_W and abs(m['pmin'] + 460.0) < SPICE_TOL_W
    assert abs((m['pmax'] - m['pmin']) / 2 - swing) < SPICE_TOL_W


def test_spice_resistive_load_never_returns_energy():
    text = NETLIST.read_text(encoding='utf-8')
    old_r, old_l = 'R1 a b 18.4', '\nL1 b 0 '
    assert old_r in text and old_l in text
    result = run_spice(text.replace(old_r, 'R1 a 0 18.4').replace(old_l, '\n*L1 b 0 '))
    m = result.measures
    assert abs(m['pmin']) < SPICE_TOL_W and abs(m['pavg'] - 230**2 / 18.4) < SPICE_TOL_W


def test_spice_start_up_transient_dies_out():
    text = NETLIST.read_text(encoding='utf-8')
    old = '.tran 10u 100m 40m 10u'
    assert old in text
    result = run_spice(text.replace(old, '.tran 10u 100m 0 10u'))
    t, i = result['time'], result['vl#branch']
    # at t = 0 the DC operating point puts the full peak voltage on R: 230 sqrt(2) / 18.4 A, not 10 sqrt(2) cos(phi)
    assert abs(i[0] - 230 * np.sqrt(2) / 18.4) < 1e-6
    assert result.measures == run_netlist(NETLIST).measures
    assert t[0] == 0.0
