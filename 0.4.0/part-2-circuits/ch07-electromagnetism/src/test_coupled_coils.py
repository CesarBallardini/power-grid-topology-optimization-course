import math
from pathlib import Path

import numpy as np
import pytest
from coupled_coils import (
    L1,
    L2,
    M,
    coupling_coefficient,
    energy_minimum,
    mutual_from_series,
    reactance,
    series_inductance,
    short_circuit_inductance,
    stored_energy,
)

from spice import run_netlist, run_spice


def test_coupling_coefficient():
    assert abs(coupling_coefficient(L1, L2, M) - 0.9) < 1e-12
    assert abs(math.sqrt(L1 * L2) - 60e-3) < 1e-15


def test_series_connections_give_m():
    l_aid = series_inductance(L1, L2, M, aiding=True)
    l_opp = series_inductance(L1, L2, M, aiding=False)
    assert abs(l_aid - 238e-3) < 1e-12 and abs(l_opp - 22e-3) < 1e-12
    assert abs(mutual_from_series(l_aid, l_opp) - M) < 1e-12


def test_stored_energy_aiding_and_opposing():
    assert abs(stored_energy(L1, L2, M, 10.0, 4.0) - 4.88) < 1e-12
    assert abs(stored_energy(L1, L2, M, 10.0, -4.0) - 0.56) < 1e-12


def test_energy_minimum_is_the_parabola_vertex():
    i2, w = energy_minimum(L1, L2, M, 10.0)
    assert abs(i2 + 6.0) < 1e-12 and abs(w - 0.38) < 1e-12
    grid = np.linspace(-15, 15, 3001)
    assert stored_energy(L1, L2, M, 10.0, grid).min() >= w - 1e-12
    assert abs(w - 0.5 * short_circuit_inductance(L1, L2, M) * 10.0**2) < 1e-12


def test_impossible_pair_has_negative_energy():
    i2, w = energy_minimum(L1, L2, 70e-3, 10.0)
    assert abs(i2 + 7.78) < 5e-3 and abs(w + 0.72) < 5e-3
    assert w < 0


def test_short_circuit_reactance():
    x1 = reactance(L1)
    x_sc = reactance(short_circuit_inductance(L1, L2, M))
    assert abs(x1 - 12.57) < 5e-3 and abs(x_sc - 2.39) < 5e-3
    assert abs(x_sc / x1 - (1 - 0.9**2)) < 1e-12
    x_099 = reactance(short_circuit_inductance(L1, L2, 0.99 * math.sqrt(L1 * L2)))
    assert abs(x_099 - 0.2501) < 5e-5


# The solution's SPICE netlist: 1 A at 50 Hz into the coils, so v(1) is j times the reactance
NETLIST = Path(__file__).resolve().parent / 'coupled_coils.cir'
OPPOSING = ('L2 2 0 90m', 'L2 0 2 90m')
SHORTED = ('* Rsh 2 0 1u', 'Rsh 2 0 1u')


def _run(*pairs: tuple[str, str]):
    text = NETLIST.read_text(encoding='utf-8')
    for old, new in pairs:
        assert old in text
        text = text.replace(old, new)
    return run_spice(text)


def _assert_reactance(result, x: float, rel: float = 1e-9):
    v = result.value('1')
    assert abs(v.imag - x) < rel * x and abs(v.real) < rel * x
    # node lmh is v(1) / (w * 1 A) in mH
    assert abs(result.value('lmh') - v * 1e3 / (2 * math.pi * 50)) < 1e-9 * abs(v)


def test_spice_series_aiding():
    result = run_netlist(NETLIST)
    _assert_reactance(result, reactance(series_inductance(L1, L2, M, aiding=True)))
    assert result.value('lmh').imag == pytest.approx(238.0, rel=1e-9)


def test_spice_series_opposing():
    result = _run(OPPOSING)
    _assert_reactance(result, reactance(series_inductance(L1, L2, M, aiding=False)))
    assert result.value('lmh').imag == pytest.approx(22.0, rel=1e-9)


@pytest.mark.parametrize('k', [0.9, 0.99, 0.999])
def test_spice_coil_2_short_circuited(k):
    result = _run(SHORTED, ('K1 L1 L2 0.9', f'K1 L1 L2 {k}'))
    x_sc = reactance(short_circuit_inductance(L1, L2, k * math.sqrt(L1 * L2)))
    # The 1 uohm short adds a resistance of a few uohm, (1 + M/L2)^2 x 1 uohm, and shifts the reactance by
    # about 1e-13 relative: compare the reactance at 1e-9 and the resistance at 1e-5 ohm.
    v = result.value('1')
    assert abs(v.imag - x_sc) < 1e-9 * x_sc
    assert 0 < v.real < 1e-5
    if k == 0.9:
        assert v.imag == pytest.approx(2.39, abs=5e-3)
        assert result.value('lmh').imag == pytest.approx(7.6, rel=1e-9)
