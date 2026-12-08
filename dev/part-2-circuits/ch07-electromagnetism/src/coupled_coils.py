"""Mutual inductance and the energy of two coupled coils (Chapter 7, Exercise 6).

Currents are signed with the dot convention: positive when they enter the dotted terminal. Then

- coupling coefficient k = M / √(L1 L2);
- series connection L = L1 + L2 + 2M (aiding) or L1 + L2 − 2M (opposing), so M = (L_aid − L_opp) / 4;
- stored energy w = ½ L1 i1² + ½ L2 i2² + M i1 i2;
- for a fixed i1, w is smallest at i2 = −M i1 / L2, where w_min = ½ (L1 − M² / L2) i1², which is negative when
  M > √(L1 L2): a passive pair cannot do that, so k ≤ 1;
- with coil 2 short-circuited, coil 1 shows the inductance L1 − M² / L2 = L1 (1 − k²), a reactance
  ω L1 (1 − k²) that vanishes as k → 1.
"""

import math

import numpy as np

L1 = 40e-3  # H
L2 = 90e-3  # H
M = 54e-3  # H
M_IMPOSSIBLE = 70e-3  # H, more than √(L1 L2) = 60 mH
I1 = 10.0  # A
I2 = 4.0  # A
FREQUENCY = 50.0  # Hz


# --8<-- [start:coils]
def coupling_coefficient(l1: float, l2: float, m: float) -> float:
    """Coupling coefficient k = M / √(L1 L2)."""
    return m / math.sqrt(l1 * l2)


def series_inductance(l1: float, l2: float, m: float, aiding: bool = True) -> float:
    """L1 + L2 ± 2M: + when the current enters both dotted terminals (aiding), − otherwise (opposing)."""
    return l1 + l2 + (2 * m if aiding else -2 * m)


def mutual_from_series(l_aiding: float, l_opposing: float) -> float:
    """M = (L_aid − L_opp) / 4 from two series measurements."""
    return (l_aiding - l_opposing) / 4


def stored_energy(l1: float, l2: float, m: float, i1, i2):
    """Stored energy w = ½ L1 i1² + ½ L2 i2² + M i1 i2 in joules, currents signed by the dot convention.

    The currents may be arrays, to draw w against i2.
    """
    return 0.5 * l1 * np.square(i1) + 0.5 * l2 * np.square(i2) + m * np.multiply(i1, i2)


def energy_minimum(l1: float, l2: float, m: float, i1: float) -> tuple[float, float]:
    """The i2 = −M i1 / L2 that minimises w for a fixed i1, and w_min = ½ (L1 − M² / L2) i1²."""
    i2 = -m * i1 / l2
    return i2, float(stored_energy(l1, l2, m, i1, i2))


def short_circuit_inductance(l1: float, l2: float, m: float) -> float:
    """Inductance seen from coil 1 with coil 2 short-circuited: L1 − M² / L2 = L1 (1 − k²)."""
    return l1 - m**2 / l2


def reactance(inductance: float, frequency: float = FREQUENCY) -> float:
    """X = ω L = 2π f L in ohms."""
    return 2 * math.pi * frequency * inductance


# --8<-- [end:coils]


def main() -> None:
    """Print every number quoted in the solution of Exercise 6."""
    k = coupling_coefficient(L1, L2, M)
    l_aid = series_inductance(L1, L2, M, aiding=True)
    l_opp = series_inductance(L1, L2, M, aiding=False)
    print(f'(a) k = {k:.2f}; sqrt(L1 L2) = {math.sqrt(L1 * L2) * 1e3:.0f} mH')
    m_measured = mutual_from_series(l_aid, l_opp)
    print(f'(b) aiding {l_aid * 1e3:.0f} mH, opposing {l_opp * 1e3:.0f} mH, M = {m_measured * 1e3:.0f} mH')
    w_aid = stored_energy(L1, L2, M, I1, I2)
    w_opp = stored_energy(L1, L2, M, I1, -I2)
    terms = (0.5 * L1 * I1**2, 0.5 * L2 * I2**2, M * I1 * I2)
    print(f'(c) terms {terms[0]:.2f} J + {terms[1]:.2f} J +/- {terms[2]:.2f} J')
    print(f'    i2 = +4 A: w = {w_aid:.2f} J; i2 = -4 A: w = {w_opp:.2f} J')
    for m in (M, M_IMPOSSIBLE):
        i2, w = energy_minimum(L1, L2, m, I1)
        print(f'(d) M = {m * 1e3:.0f} mH: minimum at i2 = {i2:.2f} A, w_min = {w:.2f} J')
    x1 = reactance(L1)
    l_sc = short_circuit_inductance(L1, L2, M)
    print(f'(e) X1 = {x1:.2f} ohm; L1 - M^2/L2 = {l_sc * 1e3:.1f} mH, X_sc = {reactance(l_sc):.2f} ohm')
    print(f'    X_sc / X1 = {reactance(l_sc) / x1:.2f} = 1 - k^2 = {1 - k**2:.2f}')
    for kk in (0.9, 0.99, 0.999):
        x_sc = reactance(short_circuit_inductance(L1, L2, kk * math.sqrt(L1 * L2)))
        print(f'    k = {kk}: X_sc = {x_sc:.4f} ohm ({x_sc / x1 * 100:.2f} % of X1)')


if __name__ == '__main__':
    main()
