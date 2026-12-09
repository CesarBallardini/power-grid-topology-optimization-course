import cmath
import math
from pathlib import Path

from phasor_power import complex_power, load_current

from spice import run_netlist, run_spice


def test_current_magnitude_and_angle():
    i = load_current(230, 40 + 30j)
    assert math.isclose(abs(i), 4.6)
    assert math.isclose(math.degrees(cmath.phase(i)), -36.87, abs_tol=0.005)


def test_complex_power_components():
    s = complex_power(230, load_current(230, 40 + 30j))
    assert math.isclose(s.real, 846.4) and math.isclose(s.imag, 634.8)
    assert math.isclose(abs(s), 1058.0)
    assert math.isclose(abs(s), math.hypot(s.real, s.imag))


# The page's SPICE netlist of the same load, simulated at 50 Hz in the browser's engine
NETLIST = Path(__file__).resolve().parent / 'phasor_power.cir'
R_LINE = 'R1 2 3 40'
L_LINE = 'L1 3 0 {30/(2*pi*50)}'


def test_spice_load_current_matches_the_phasor_solve():
    result = run_netlist(NETLIST)
    i_python = load_current(230, 40 + 30j)
    # i(vi) is the load current, from node 1 into the load
    assert abs(result.value('vi#branch') - i_python) < 1e-9 * abs(i_python)
    assert abs(result.value('v#branch') + i_python) < 1e-9 * abs(i_python)  # into V's + terminal, so -I
    s = complex_power(result.value('1'), result.value('vi#branch'))
    assert abs(s - complex_power(230, i_python)) < 1e-9 * abs(s)


def _variant_current(old: str, new: str) -> complex:
    text = NETLIST.read_text(encoding='utf-8')
    assert old in text
    return run_spice(text.replace(old, new)).value('vi#branch')


def test_spice_variants_move_the_phase_angle():
    i_r30 = _variant_current(R_LINE, 'R1 2 3 30')
    assert abs(i_r30 - load_current(230, 30 + 30j)) < 1e-9 * abs(i_r30)
    assert math.isclose(math.degrees(cmath.phase(i_r30)), -45.0, abs_tol=1e-9)
    i_r = _variant_current(L_LINE, 'L1 3 0 1e-12')
    assert abs(i_r - 230 / 40) < 1e-9 and abs(cmath.phase(i_r)) < 1e-9
    i_c = _variant_current(L_LINE, 'C1 3 0 {1/(2*pi*50*30)}')
    assert abs(i_c - load_current(230, 40 - 30j)) < 1e-9 * abs(i_c)
    assert math.isclose(math.degrees(cmath.phase(i_c)), 36.87, abs_tol=0.005)
