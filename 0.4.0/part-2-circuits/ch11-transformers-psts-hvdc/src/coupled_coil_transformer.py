"""A transformer as two coupled coils: coupling, T equivalent, short-circuit reactance and a loaded solution.

Two lossless coils L₁, L₂ with mutual inductance M have coupling k = M / √(L₁ L₂). With the turns ratio a, the
T equivalent referred to side 1 has leakage inductances L₁ − aM and a² L₂ − aM and magnetizing inductance aM.
With side 2 short-circuited, side 1 sees ω(L₁ − M² / L₂); with side 2 open it draws V₁ / (ω L₁). Loaded with Z,
the mesh equations are V₁ = jωL₁ I₁ − jωM I₂ and 0 = −jωM I₁ + (jωL₂ + Z) I₂, with V₂ = Z I₂
(Chapter 11, Exercise 9).
"""

import numpy as np

S_VA, V1_V, V2_V, F_HZ = 100e3, 10e3, 400.0, 50.0  # rating of the exercise's transformer
L1_H, L2_H, M_H = 320.0, 0.512, 12.797  # self and mutual inductances
A = V1_V / V2_V  # turns ratio, 25
R_LOAD = V2_V**2 / S_VA  # 1.6 ohm: rated power at rated voltage
OMEGA = 2 * np.pi * F_HZ


def coupling_coefficient(l1: float, l2: float, m: float) -> float:
    """Coupling coefficient k = M / √(L₁ L₂)."""
    return m / np.sqrt(l1 * l2)


def t_equivalent(l1: float, l2: float, m: float, a: float) -> tuple[float, float, float]:
    """Leakage inductances (L₁ − aM, a² L₂ − aM) and magnetizing inductance aM, referred to side 1, in henries."""
    return l1 - a * m, a**2 * l2 - a * m, a * m


def short_circuit_reactance(l1: float, l2: float, m: float, omega: float = OMEGA) -> float:
    """Reactance seen from side 1 with side 2 short-circuited, ω(L₁ − M² / L₂), in ohms."""
    return omega * (l1 - m**2 / l2)


def no_load_current(v1: float, l1: float, omega: float = OMEGA) -> float:
    """Current drawn at side 1 with side 2 open, V₁ / (ω L₁), in amperes."""
    return v1 / (omega * l1)


def mesh_solution(
    v1: float, l1: float, l2: float, m: float, z_load: complex, omega: float = OMEGA
) -> tuple[complex, complex, complex]:
    """I₁, I₂ and V₂ = Z I₂ of the coupled coils with V₁ applied and Z on side 2, from the two mesh equations."""
    lhs = np.array([[1j * omega * l1, -1j * omega * m], [-1j * omega * m, 1j * omega * l2 + z_load]])
    i1, i2 = np.linalg.solve(lhs, np.array([v1, 0.0], dtype=complex))
    return complex(i1), complex(i2), complex(z_load * i2)


def series_reactance_solution(v1: float, x_sc: float, a: float, z_load: complex) -> tuple[complex, complex]:
    """I₁ and V₂ when the transformer is only an ideal ratio a behind the series reactance x_sc (side 1, ohms)."""
    i1 = v1 / (1j * x_sc + a**2 * z_load)
    return complex(i1), complex((v1 - 1j * x_sc * i1) / a)


def polar(z: complex) -> str:
    """Magnitude and angle in degrees, as text."""
    return f'{abs(z):.3f} at {np.degrees(np.angle(z)):+.2f} deg'


def main() -> None:
    """Print the numbers of Exercise 9."""
    print(f'(a) k = {coupling_coefficient(L1_H, L2_H, M_H):.5f}, sqrt(L1/L2) = {np.sqrt(L1_H / L2_H):.4f}')
    leak1, leak2, mag = t_equivalent(L1_H, L2_H, M_H, A)
    print(
        f'(b) leakage {1e3 * leak1:.2f} mH ({OMEGA * leak1:.2f} ohm) and {1e3 * leak2:.2f} mH '
        f'({OMEGA * leak2:.2f} ohm); magnetizing {mag:.3f} H ({OMEGA * mag / 1e3:.2f} kohm)'
    )
    z_base = V1_V**2 / S_VA
    i_rated = S_VA / V1_V
    x_sc = short_circuit_reactance(L1_H, L2_H, M_H)
    i0 = no_load_current(V1_V, L1_H)
    print(f'(c) x_sc = {x_sc:.2f} ohm = {x_sc / z_base:.4f} pu (Zbase = {z_base:.0f} ohm)')
    print(f'    no-load current {i0:.4f} A = {100 * i0 / i_rated:.2f} % of {i_rated:.0f} A')
    i1, i2, v2 = mesh_solution(V1_V, L1_H, L2_H, M_H, R_LOAD)
    print(f'(d) load {R_LOAD:.2f} ohm; coupled coils: I1 = {polar(i1)} A, I2 = {polar(i2)} A, V2 = {polar(v2)} V')
    print(f'    V2 is {100 * (abs(v2) / V2_V - 1):+.3f} % from 400 V')
    print(f'    ideal transformer: I1 = {V2_V / R_LOAD / A:.3f} A, I2 = {V2_V / R_LOAD:.2f} A, V2 = {V2_V:.2f} V')
    j1, w2 = series_reactance_solution(V1_V, x_sc, A, R_LOAD)
    print(f'    series reactance only: I1 = {polar(j1)} A, V2 = {polar(w2)} V')
    print(
        f'    I1 angle difference {np.degrees(np.angle(i1 / j1)):+.2f} deg; '
        f'no-load current over |I1|: {np.degrees(i0 / abs(i1)):.2f} deg'
    )


if __name__ == '__main__':
    main()
