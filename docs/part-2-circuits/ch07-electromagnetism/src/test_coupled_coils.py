import math

import numpy as np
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
