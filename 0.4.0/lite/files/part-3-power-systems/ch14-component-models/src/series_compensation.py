"""Series compensation of a long line as a cascade of two-ports (Chapter 14, Exercise 8).

Two two-ports in cascade have the product of their ABCD matrices, in the order the power flows through them. A
series capacitor of reactance X_C is the two-port [[1, −j X_C], [0, 1]]; the line is the exact long-line ABCD of
long_line.abcd. With the capacitor at mid-line the compensated line is half · capacitor · half, with the capacitor
at the sending end capacitor · line. Every passive two-port is reciprocal, AD − BC = 1.

An ABCD matrix is an equivalent pi with series impedance B, shunt admittance (D − 1)/B at the sending end and
(A − 1)/B at the receiving end; it is symmetric only when A = D. The maximum transfer of a lossless line is about
V² / X' with X' = Im(B), and with the receiving end open (I_R = 0) the receiving-end voltage is V_S / |A|.
"""

import numpy as np
from long_line import abcd

V_KV = 400.0
R_PER_KM = 0.03  # ohm/km
X_PER_KM = 0.32  # ohm/km
B_PER_KM = 3.6e-6  # S/km
LENGTH_KM = 300.0
COMPENSATION = 0.5  # share of the nominal series reactance the capacitor cancels
X_C = COMPENSATION * X_PER_KM * LENGTH_KM  # 48 ohm


def line_abcd(length_km: float = LENGTH_KM) -> np.ndarray:
    """The exact ABCD matrix of the exercise's line over the given length."""
    return abcd(length_km, R_PER_KM, X_PER_KM, B_PER_KM)


def capacitor_abcd(x_c: float = X_C) -> np.ndarray:
    """The ABCD matrix of a series capacitor of reactance x_c ohm: a series impedance −j x_c."""
    return np.array([[1, -1j * x_c], [0, 1]])


def compensated_abcd(placement: str, x_c: float = X_C) -> np.ndarray:
    """The ABCD matrix of the line with a series capacitor 'mid' (at mid-line) or at the 'sending' end."""
    if placement == 'mid':
        half = line_abcd(LENGTH_KM / 2)
        return half @ capacitor_abcd(x_c) @ half
    if placement == 'sending':
        return capacitor_abcd(x_c) @ line_abcd()
    raise ValueError(f'unknown placement {placement!r}')


def equivalent_pi(m: np.ndarray) -> tuple[complex, complex, complex]:
    """Series impedance B, sending-end shunt (D − 1)/B and receiving-end shunt (A − 1)/B of a two-port."""
    (a, b), (_, d) = m
    return b, (d - 1) / b, (a - 1) / b


def max_transfer_mw(m: np.ndarray, v_kv: float = V_KV) -> float:
    """The transfer limit V² / X' (MW), with X' = Im(B) the series reactance of the equivalent pi."""
    return v_kv**2 / m[0, 1].imag


def no_load_voltage_pu(m: np.ndarray) -> float:
    """The receiving-end voltage (pu) with the receiving end open and 1 pu at the sending end: 1/|A|."""
    return 1 / abs(m[0, 0])


def cases() -> dict[str, np.ndarray]:
    """The three two-ports of the exercise: the bare line and the line compensated at mid-line or at the end."""
    return {
        'uncompensated': line_abcd(),
        'mid-line': compensated_abcd('mid'),
        'sending end': compensated_abcd('sending'),
    }


def main() -> None:
    """Print the ABCD matrices, their equivalent pi, the transfer limits and the no-load voltages."""
    z_nom = (R_PER_KM + 1j * X_PER_KM) * LENGTH_KM
    print(f'(a) nominal series impedance z l = {z_nom:.2f} ohm, X_C = {X_C:.0f} ohm')
    print(f'    exact X / nominal X - 1 = {100 * (line_abcd()[0, 1].imag / z_nom.imag - 1):+.1f} %')
    for name, m in cases().items():
        (a, b), (c, d) = m
        series, shunt_s, shunt_r = equivalent_pi(m)
        print(f'{name}:')
        print(f'  A = {a:.4f}, B = {b:.2f} ohm, C = {1e3 * c:.4f} mS, D = {d:.4f}')
        print(f'  |AD - BC - 1| = {abs(a * d - b * c - 1):.1e}, A - D = {a - d:.4f}')
        print(f"  pi: X' = {series.imag:.2f} ohm, sending shunt = {1e3 * shunt_s:.3f} mS, ", end='')
        print(f'receiving shunt = {1e3 * shunt_r:.3f} mS')
        print(f"  V^2/X' = {max_transfer_mw(m):.0f} MW, no-load receiving voltage = {no_load_voltage_pu(m):.3f} pu")
    base = max_transfer_mw(line_abcd())
    for name in ('mid-line', 'sending end'):
        print(f'transfer ratio {name} / uncompensated = {max_transfer_mw(cases()[name]) / base:.2f}')
    x_dc = X_PER_KM * LENGTH_KM - X_C
    print(f'DC model: x = {X_PER_KM * LENGTH_KM:.0f} - {X_C:.0f} = {x_dc:.0f} ohm')
    for name in ('mid-line', 'sending end'):
        print(f"  X' / x_DC - 1 ({name}): {100 * (cases()[name][0, 1].imag / x_dc - 1):+.1f} %")
    (a, _), (_, d) = line_abcd() @ capacitor_abcd()
    print(f'line . capacitor (capacitor at the receiving end): A = {a:.4f}, D = {d:.4f}')


if __name__ == '__main__':
    main()
