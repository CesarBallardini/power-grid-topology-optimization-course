import cmath
import math

import numpy as np
import pytest
from bus_stiffness import (
    S_SC_STRONG_MVA,
    S_SC_WEAK_MVA,
    bank_capacitance_uf,
    bus_voltage,
    study,
    thevenin_pu,
)


@pytest.fixture(scope='module')
def strong():
    return study(S_SC_STRONG_MVA)


@pytest.fixture(scope='module')
def weak():
    return study(S_SC_WEAK_MVA)


def test_thevenin_impedance_from_the_short_circuit_power():
    z = thevenin_pu(2500.0)
    np.testing.assert_allclose(abs(z), 100 / 2500)
    np.testing.assert_allclose(z.imag / z.real, 8.0)
    np.testing.assert_allclose([z.real, z.imag], [0.00496, 0.03969], atol=5e-6)


def test_strong_bus_with_the_load(strong):
    z_ohm = strong['z_th_ohm']
    np.testing.assert_allclose([z_ohm.real, z_ohm.imag], [0.600, 4.803], atol=5e-4)
    np.testing.assert_allclose(abs(strong['v_load']), 0.9793, atol=5e-5)
    np.testing.assert_allclose(math.degrees(cmath.phase(strong['v_load'])), -1.74, atol=5e-3)
    np.testing.assert_allclose([strong['drop'], strong['drop_approx']], [0.0207, 0.0198], atol=5e-5)


def test_the_solution_satisfies_the_bus_equation(strong):
    z = thevenin_pu(S_SC_STRONG_MVA)
    v = strong['v_bank']
    i = (0.8 + 0.4j) / v
    np.testing.assert_allclose(v, 1 - z * (i.conjugate() + 0.4j * v), atol=1e-11)
    np.testing.assert_allclose(bus_voltage(z, 0j), 1.0)  # no load, no drop


def test_bank_capacitance_per_phase():
    c_y, c_delta = bank_capacitance_uf(40.0)
    np.testing.assert_allclose([c_y, c_delta], [10.52, 3.51], atol=5e-3)
    # the Y bank at the phase voltage and the delta bank at the line voltage give the same 40 Mvar
    w = 2 * math.pi * 50
    np.testing.assert_allclose(3 * w * c_y * 1e-6 * (110e3 / math.sqrt(3)) ** 2, 40e6)
    np.testing.assert_allclose(3 * w * c_delta * 1e-6 * 110e3**2, 40e6)


def test_strong_bus_with_the_bank(strong):
    np.testing.assert_allclose(abs(strong['v_bank']), 0.9954, atol=5e-5)
    np.testing.assert_allclose(strong['bank_mvar'], 39.63, atol=5e-3)
    np.testing.assert_allclose([strong['rise'], strong['rise_approx']], [0.0161, 0.016], atol=5e-5)


def test_weak_bus(weak):
    z, z_ohm = weak['z_th_pu'], weak['z_th_ohm']
    np.testing.assert_allclose([z.real, z.imag], [0.0248, 0.1985], atol=5e-5)
    np.testing.assert_allclose([z_ohm.real, z_ohm.imag], [3.00, 24.01], atol=5e-3)
    np.testing.assert_allclose(abs(weak['v_load']), 0.8714, atol=5e-5)
    np.testing.assert_allclose(math.degrees(cmath.phase(weak['v_load'])), -9.83, atol=5e-3)
    np.testing.assert_allclose([weak['drop'], weak['drop_approx']], [0.129, 0.099], atol=5e-4)
    np.testing.assert_allclose(abs(weak['v_bank']), 0.9590, atol=5e-5)
    np.testing.assert_allclose(weak['bank_mvar'], 36.79, atol=5e-3)
    np.testing.assert_allclose([weak['rise'], weak['rise_approx']], [0.088, 0.08], atol=5e-4)


def test_the_weak_bus_reacts_more_to_the_same_bank(strong, weak):
    assert weak['rise'] / strong['rise'] > 5
