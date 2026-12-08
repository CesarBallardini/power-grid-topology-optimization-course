import numpy as np
import pytest
from coupled_coil_transformer import (
    L1_H,
    L2_H,
    M_H,
    OMEGA,
    R_LOAD,
    V1_V,
    A,
    coupling_coefficient,
    mesh_solution,
    no_load_current,
    series_reactance_solution,
    short_circuit_reactance,
    t_equivalent,
)


def deg(z: complex) -> float:
    return float(np.degrees(np.angle(z)))


def test_coupling_and_turns_ratio():
    assert coupling_coefficient(L1_H, L2_H, M_H) == pytest.approx(0.99977, abs=5e-6)
    assert np.sqrt(L1_H / L2_H) == pytest.approx(A)
    assert np.isclose(R_LOAD, 1.6)


def test_t_equivalent():
    leak1, leak2, mag = t_equivalent(L1_H, L2_H, M_H, A)
    np.testing.assert_allclose([leak1, leak2], [0.075, 0.075], atol=1e-12)
    assert mag == pytest.approx(319.925)
    np.testing.assert_allclose([OMEGA * leak1, OMEGA * mag / 1e3], [23.56, 100.51], atol=5e-3)
    assert leak1 + mag == pytest.approx(L1_H)  # open-circuit inductance seen from side 1


def test_short_circuit_and_no_load():
    x_sc = short_circuit_reactance(L1_H, L2_H, M_H)
    assert x_sc == pytest.approx(47.12, abs=5e-3)
    assert x_sc / 1000 == pytest.approx(0.0471, abs=5e-5)
    # leakage of side 1 plus leakage of side 2 in parallel with the magnetizing branch
    leak1, leak2, mag = t_equivalent(L1_H, L2_H, M_H, A)
    assert x_sc == pytest.approx(OMEGA * (leak1 + leak2 * mag / (leak2 + mag)))
    i0 = no_load_current(V1_V, L1_H)
    assert i0 == pytest.approx(0.0995, abs=5e-5)
    assert 100 * i0 / 10 == pytest.approx(0.99, abs=5e-3)


def test_mesh_solution_against_the_quoted_numbers():
    i1, i2, v2 = mesh_solution(V1_V, L1_H, L2_H, M_H, R_LOAD)
    assert abs(i1) == pytest.approx(9.989, abs=5e-4)
    assert deg(i1) == pytest.approx(-3.27, abs=5e-3)
    assert abs(i2) == pytest.approx(249.66, abs=5e-3)
    assert abs(v2) == pytest.approx(399.46, abs=5e-3)
    assert 100 * (abs(v2) / 400 - 1) == pytest.approx(-0.13, abs=5e-3)
    # the first mesh equation holds
    assert 1j * OMEGA * L1_H * i1 - 1j * OMEGA * M_H * i2 == pytest.approx(V1_V)


def test_series_reactance_only():
    x_sc = short_circuit_reactance(L1_H, L2_H, M_H)
    i1, v2 = series_reactance_solution(V1_V, x_sc, A, R_LOAD)
    assert abs(i1) == pytest.approx(9.989, abs=5e-4)
    assert deg(i1) == pytest.approx(-2.70, abs=5e-3)
    assert abs(v2) == pytest.approx(399.56, abs=5e-3)
    assert v2 == pytest.approx(A * R_LOAD * i1)  # V2 is the load voltage of the referred current


def test_ideal_limit():
    """With k → 1 (M² = L₁ L₂) and huge inductances, the coupled coils become the ideal transformer."""
    scale = 1e6
    i1, i2, v2 = mesh_solution(V1_V, L1_H * scale, L2_H * scale, np.sqrt(L1_H * L2_H) * scale, R_LOAD)
    np.testing.assert_allclose([i1, i2, v2], [10.0, 250.0, 400.0], rtol=1e-6)
