import cmath
import math
from pathlib import Path

import numpy as np
import pytest
from complex_plane import polar_deg
from coupler_voltage import (
    BASE_KV,
    LIMIT_DEG,
    V1,
    V2,
    V_LL_KV,
    coupler_phasor,
    equal_magnitude_gap,
    gap_angle_deg,
    gap_table,
    sampled_rms_difference,
)

from spice import run_netlist, run_spice


def test_coupler_phasor_in_pu_and_kv():
    mod, arg = polar_deg(coupler_phasor(V1, V2))
    assert mod == pytest.approx(0.3152, abs=5e-5)
    assert arg == pytest.approx(72.0, abs=0.05)
    assert mod * BASE_KV == pytest.approx(72.8, abs=0.05)


def test_sampled_rms_matches_the_phasor_magnitude():
    assert sampled_rms_difference(V1, V2) == pytest.approx(abs(V1 - V2), abs=1e-12)
    assert sampled_rms_difference(V1, V1) == pytest.approx(0.0, abs=1e-12)


def test_equal_magnitudes_give_two_sines_of_half_the_angle():
    expected = {10: 0.1743, 20: 0.3473, 30: 0.5176, 60: 1.0000}
    radians = {10: 0.1745, 20: 0.3491, 30: 0.5236, 60: 1.0472}
    for a, gap, direct, rad in gap_table():
        assert gap == pytest.approx(expected[a], abs=5e-5)
        assert direct == pytest.approx(gap, abs=1e-12)
        assert rad == pytest.approx(radians[a], abs=5e-5)
        assert gap < rad  # the chord is shorter than the arc


def test_breaker_voltage_reaches_the_phase_voltage_at_sixty_degrees():
    assert gap_angle_deg(1.0) == pytest.approx(60.0)
    assert equal_magnitude_gap(60) == pytest.approx(1.0)


def test_twenty_degree_limit_in_kilovolts():
    gap = equal_magnitude_gap(LIMIT_DEG)
    assert gap == pytest.approx(0.3473, abs=5e-5)
    assert gap * BASE_KV == pytest.approx(80.2, abs=0.05)
    assert gap * V_LL_KV == pytest.approx(138.9, abs=0.05)
    assert abs(1 - cmath.exp(-1j * math.radians(LIMIT_DEG))) == pytest.approx(gap)


# The solution's SPICE netlists: the phasors at 50 Hz (.ac), and the waveforms over one period (.tran)
NETLIST = Path(__file__).resolve().parent / 'coupler_voltage.cir'
NETLIST_TRAN = Path(__file__).resolve().parent / 'coupler_voltage_tran.cir'
V1_AC = 'V1 1 0 DC 0 AC 1.02 0'
V2_AC = 'V2 2 0 DC 0 AC 0.97 -18'


def _replaced(path: Path, *pairs: tuple[str, str]) -> str:
    text = path.read_text(encoding='utf-8')
    for old, new in pairs:
        assert old in text
        text = text.replace(old, new)
    return text


def test_spice_coupler_phasor_in_pu_and_kv():
    result = run_netlist(NETLIST)
    d = coupler_phasor(V1, V2)
    assert abs(result.value('cb') - d) < 1e-9 * abs(d)
    assert abs(result.value('kv') - d * BASE_KV) < 1e-9 * abs(d) * BASE_KV
    assert abs(result.value('kv')) == pytest.approx(72.79, abs=5e-3)


@pytest.mark.parametrize('angle_deg', [LIMIT_DEG, 60.0])
def test_spice_equal_magnitudes(angle_deg):
    v2_line = f'V2 2 0 DC 0 AC 1 {-angle_deg:g}'
    result = run_spice(_replaced(NETLIST, (V1_AC, 'V1 1 0 DC 0 AC 1 0'), (V2_AC, v2_line)))
    gap = equal_magnitude_gap(angle_deg)
    assert abs(abs(result.value('cb')) - gap) < 1e-9
    assert abs(abs(result.value('kv')) - gap * BASE_KV) < 1e-9 * BASE_KV


def _tran_rms(result) -> float:
    # The RMS of v(cb) over the period from the vectors, by the trapezoidal rule on ngspice's time points.
    t, v = result['time'], result['cb']
    return float(np.sqrt(np.trapezoid(v**2, t) / (t[-1] - t[0])))


def test_spice_waveforms_rms_is_the_phasor_magnitude():
    result = run_netlist(NETLIST_TRAN)
    d = abs(coupler_phasor(V1, V2))
    # The time step is at most 20 us, 1000 points per period; the integrated RMS of the sampled sinusoid then
    # agrees with |V1 - V2| to about 1e-8 relative, so 1e-6 leaves room. The .meas values carry six digits.
    assert _tran_rms(result) == pytest.approx(d, rel=1e-6)
    assert result.measures['vcb_rms'] == pytest.approx(d, rel=5e-6)
    assert result.measures['v1_rms'] == pytest.approx(1.02, rel=5e-6)


def test_spice_waveforms_at_the_twenty_degree_limit():
    text = _replaced(
        NETLIST_TRAN,
        ('SIN(0 {sqrt(2)*1.02} 50 0 0 90)', 'SIN(0 {sqrt(2)*1} 50 0 0 90)'),
        ('SIN(0 {sqrt(2)*0.97} 50 0 0 72)', 'SIN(0 {sqrt(2)*1} 50 0 0 70)'),
    )
    result = run_spice(text)
    assert _tran_rms(result) == pytest.approx(equal_magnitude_gap(LIMIT_DEG), rel=1e-6)
