from pathlib import Path

import numpy as np
import pytest
from dc_offset import RX, X_OHM, fault_current, kappa_iec, peak_current, peak_factor, source_peak_v, station

from spice import run_netlist, run_spice


def test_the_current_starts_from_zero_and_settles_to_the_steady_sine():
    vm, r, x = 100.0, 1.0, 10.0
    assert fault_current(0.0, vm, r, x) == pytest.approx(0.0, abs=1e-12)
    # after many time constants only the steady-state sine of amplitude Vm / |Z| is left
    t = np.linspace(1.0, 1.02, 2001)
    assert np.abs(fault_current(t, vm, r, x)).max() == pytest.approx(vm / np.hypot(r, x), rel=1e-6)


def test_closing_at_phi_gives_no_offset_and_at_zero_the_highest_peak():
    phi_deg = np.degrees(np.arctan2(1.0, RX))
    assert peak_factor(RX, phi_deg) == pytest.approx(1.0, abs=1e-6)
    scan = [peak_factor(RX, a) for a in np.linspace(-45, 45, 91)]
    assert max(scan) == pytest.approx(peak_factor(RX, 0.0), rel=1e-9)


def test_iec_kappa_is_within_one_and_a_half_percent_of_the_closed_form():
    for rx in (0.05, 0.1, 0.2, 0.3, 0.5):
        assert kappa_iec(rx) == pytest.approx(peak_factor(rx), rel=0.015)
    assert peak_factor(0.3) == pytest.approx(1.415, abs=5e-4) and kappa_iec(0.3) == pytest.approx(1.418, abs=5e-4)
    # for a purely inductive circuit the full offset doubles the peak, and IEC gives 2.0 as well
    assert peak_factor(1e-6) == pytest.approx(2.0, abs=1e-4)
    assert kappa_iec(0.0) == pytest.approx(2.0)


def test_station_numbers_quoted_on_the_page():
    s = station()
    assert s['vm_v'] == pytest.approx(197.59e3, abs=5)
    assert s['l_h'] == pytest.approx(42.69e-3, abs=5e-6)
    assert s['tau_s'] == pytest.approx(31.8e-3, abs=5e-5)
    assert s['ik_ka'] == pytest.approx(10.37, abs=0.005)
    assert s['ip_ka'] == pytest.approx(25.46, abs=0.005)
    assert s['kappa'] == pytest.approx(1.737, abs=5e-4)
    assert s['kappa_iec'] == pytest.approx(1.746, abs=5e-4)
    assert s['ip_no_offset_ka'] == pytest.approx(14.66, abs=0.005)


# The page's SPICE netlist of the same fault, simulated in the browser's engine
NETLIST = Path(__file__).resolve().parent / 'dc_offset.cir'
ALPHA_LINE, RX_LINE = 'alpha = 0', 'RX = 0.1'


def _check(result, rx: float, alpha_deg: float) -> None:
    vm, x = source_peak_v(), X_OHM
    expected = fault_current(result['time'], vm, rx * x, x, alpha_deg)
    # Trapezoidal integration with a step of at most 20 us (omega dt = 0.0063): its error is of order
    # (omega dt)^2 / 12 = 3e-6 of the peak, so 1e-4 of the steady peak leaves a wide margin.
    np.testing.assert_allclose(result['vf#branch'], expected, rtol=0, atol=1e-4 * vm / np.hypot(rx * x, x))
    # .meas prints six significant digits, and the peak is read on the time points (a 20 us grid misses
    # the top of the sine by at most (omega dt / 2)^2 / 2 = 5e-6 of it)
    assert result.measures['ipeak'] == pytest.approx(peak_current(vm, rx * x, x, alpha_deg), rel=2e-5)
    assert result.measures['kappa'] == pytest.approx(peak_factor(rx, alpha_deg), rel=2e-5)


def test_spice_fault_current_matches_the_closed_form():
    result = run_netlist(NETLIST)
    _check(result, RX, 0.0)
    assert result.measures['ipeak'] == pytest.approx(station()['ip_ka'] * 1e3, rel=2e-5)


def test_spice_closing_at_phi_removes_the_offset():
    text = NETLIST.read_text(encoding='utf-8')
    assert ALPHA_LINE in text
    result = run_spice(text.replace(ALPHA_LINE, 'alpha = 84.29'))
    _check(result, RX, 84.29)
    assert result.measures['kappa'] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize('rx', [0.05, 0.3])
def test_spice_other_r_over_x(rx):
    text = NETLIST.read_text(encoding='utf-8')
    assert RX_LINE in text
    _check(run_spice(text.replace(RX_LINE, f'RX = {rx}')), rx, 0.0)
