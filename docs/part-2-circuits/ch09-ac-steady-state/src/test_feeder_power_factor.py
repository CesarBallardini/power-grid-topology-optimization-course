import numpy as np
from feeder_power_factor import (
    F_HZ,
    P_LOAD,
    POWER_FACTORS,
    V_LOAD,
    Z_FEEDER,
    capacitor_relief,
    feeder_state,
    pf_table,
)


def test_exercise_7_table():
    table = pf_table(P_LOAD, V_LOAD, Z_FEEDER, POWER_FACTORS)
    expected = np.array(
        [
            [1224.2, 155.84, 36.43, 72.86, 11498.6, 498.6, 497.5],
            [743.7, 128.34, 24.71, 49.42, 11368.7, 368.7, 366.5],
            [394.4, 114.83, 19.78, 39.56, 11274.5, 274.5, 271.2],
            [0.0, 109.09, 17.85, 35.70, 11168.4, 168.4, 163.6],
        ]
    )
    np.testing.assert_allclose(table.iloc[:, 1:].to_numpy(), expected, atol=0.06)


def test_complex_power_is_conserved_along_the_feeder():
    for pf in POWER_FACTORS:
        st = feeder_state(P_LOAD, pf, V_LOAD, Z_FEEDER)
        assert st['balance_error'] < 1e-6
    s_s = feeder_state(P_LOAD, 0.70, V_LOAD, Z_FEEDER)['s_s']
    np.testing.assert_allclose([s_s.real / 1e3, s_s.imag / 1e3], [1236.4, 1297.1], atol=0.05)


def test_losses_scale_as_inverse_square_of_power_factor():
    unity = feeder_state(P_LOAD, 1.0, V_LOAD, Z_FEEDER)['s_loss'].real
    for pf in POWER_FACTORS:
        loss = feeder_state(P_LOAD, pf, V_LOAD, Z_FEEDER)['s_loss'].real
        np.testing.assert_allclose(loss / unity, 1 / pf**2, rtol=1e-12)


def test_capacitor_from_070_to_095():
    q_c, c, before, after = capacitor_relief(P_LOAD, 0.70, 0.95, V_LOAD, Z_FEEDER, F_HZ)
    np.testing.assert_allclose(q_c / 1e3, 829.8, atol=0.05)
    np.testing.assert_allclose(c * 1e6, 21.8, atol=0.05)
    np.testing.assert_allclose([before / 1e3, after / 1e3, (before - after) / 1e3], [36.43, 19.78, 16.65], atol=0.005)
