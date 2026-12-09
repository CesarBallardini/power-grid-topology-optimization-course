"""How stiff a bus is: its Thevenin equivalent from the short-circuit power, a load and a capacitor bank (Chapter 10).

Behind a bus with short-circuit power S_k'' (MVA) and ratio X/R sits a source of 1.0 pu and an impedance of
magnitude |z_th| = S_base / S_k'' in per unit, split as r = |z_th| / √(1 + (X/R)²) and x = (X/R) r. A
constant-power load S = P + jQ (pu) sets the bus voltage V = 1 − z_th (S/V)*, solved here by fixed-point
iteration; to first order the drop is r P + x Q. A capacitor bank of Q_C Mvar at V_LL kV and f Hz has a
capacitance per phase C_Y = Q_C / (2πf V_LL²) in Y and C_Δ = C_Y / 3 in Δ, and as a constant susceptance
b = Q_C / S_base it delivers b |V|² pu; the voltage rise it gives is about Q_C / S_k''.
"""

import cmath
import math

from per_unit import S_BASE_MVA, z_base

V_KV = 110.0
F_HZ = 50.0
X_OVER_R = 8.0
S_SC_STRONG_MVA = 2500.0
S_SC_WEAK_MVA = 500.0
LOAD_MVA = complex(80.0, 40.0)  # 80 MW + 40 Mvar
BANK_MVAR = 40.0


def thevenin_pu(s_sc_mva: float, x_over_r: float = X_OVER_R, s_base_mva: float = S_BASE_MVA) -> complex:
    """Thevenin impedance r + jx in per unit, of magnitude S_base / S_k'' and ratio x / r = X/R."""
    z_abs = s_base_mva / s_sc_mva
    r = z_abs / math.sqrt(1 + x_over_r**2)
    return complex(r, x_over_r * r)


def bus_voltage(z_th: complex, s_load_pu: complex, b_shunt_pu: float = 0.0, tol: float = 1e-12) -> complex:
    """Bus voltage behind 1∠0 pu and z_th, with a constant-power load and a constant shunt susceptance.

    The bus draws I = (S / V)* + j b V (the bank is the admittance jb), so V = 1 − z_th I; the iteration starts
    at V = 1 and stops when two successive values differ by less than ``tol``.
    """
    v = 1.0 + 0j
    for _ in range(200):
        v_new = 1.0 - z_th * ((s_load_pu / v).conjugate() + 1j * b_shunt_pu * v)
        if abs(v_new - v) < tol:
            return v_new
        v = v_new
    raise RuntimeError('the fixed-point iteration did not converge')


def bank_capacitance_uf(q_mvar: float, v_kv: float = V_KV, f_hz: float = F_HZ) -> tuple[float, float]:
    """Capacitance per phase in microfarad of a three-phase bank rated q_mvar at v_kv: (C_Y, C_Δ)."""
    c_y = q_mvar * 1e6 / (2 * math.pi * f_hz * (v_kv * 1e3) ** 2)
    return 1e6 * c_y, 1e6 * c_y / 3


def study(s_sc_mva: float) -> dict:
    """Thevenin impedance, the bus voltage with the load and with the load plus the bank, and the bank's Mvar."""
    z_th = thevenin_pu(s_sc_mva)
    s_load = LOAD_MVA / S_BASE_MVA
    b_bank = BANK_MVAR / S_BASE_MVA
    v_load = bus_voltage(z_th, s_load)
    v_bank = bus_voltage(z_th, s_load, b_bank)
    return {
        'z_th_pu': z_th,
        'z_th_ohm': z_th * z_base(V_KV),
        'v_load': v_load,
        'drop': 1.0 - abs(v_load),
        'drop_approx': z_th.real * s_load.real + z_th.imag * s_load.imag,
        'v_bank': v_bank,
        'bank_mvar': b_bank * abs(v_bank) ** 2 * S_BASE_MVA,
        'rise': abs(v_bank) - abs(v_load),
        'rise_approx': BANK_MVAR / s_sc_mva,
    }


def report(name: str, s_sc_mva: float) -> None:
    """Print the numbers of one bus."""
    r = study(s_sc_mva)
    z, z_ohm = r['z_th_pu'], r['z_th_ohm']
    print(f'{name} bus, S_k = {s_sc_mva:.0f} MVA:')
    print(f'  z_th = {z.real:.5f} + j{z.imag:.5f} pu = {z_ohm.real:.3f} + j{z_ohm.imag:.3f} ohm')
    angle = math.degrees(cmath.phase(r['v_load']))
    print(f'  load: |V| = {abs(r["v_load"]):.4f} pu at {angle:.2f} deg', end='')
    print(f', drop {r["drop"]:.4f} pu against rP + xQ = {r["drop_approx"]:.4f} pu')
    s_load = LOAD_MVA / S_BASE_MVA
    short = 100 * (1 - r['drop_approx'] / r['drop'])
    print(f'  rP = {z.real * s_load.real:.4f}, xQ = {z.imag * s_load.imag:.4f} pu; rP + xQ is {short:.0f} % short')
    angle = math.degrees(cmath.phase(r['v_bank']))
    print(
        f'  load + bank: |V| = {abs(r["v_bank"]):.4f} pu at {angle:.2f} deg, bank delivers {r["bank_mvar"]:.2f} Mvar'
    )
    print(f'  rise {r["rise"]:.4f} pu against Q / S_k = {r["rise_approx"]:.4f} pu')


def main() -> None:
    """Print the numbers of Chapter 10, Exercise 7."""
    c_y, c_delta = bank_capacitance_uf(BANK_MVAR)
    print(f'Z_base = {z_base(V_KV):.0f} ohm at {V_KV:.0f} kV on {S_BASE_MVA:.0f} MVA')
    print(f'bank of {BANK_MVAR:.0f} Mvar at {V_KV:.0f} kV: C_Y = {c_y:.2f} uF, C_delta = {c_delta:.2f} uF per phase')
    report('strong', S_SC_STRONG_MVA)
    report('weak', S_SC_WEAK_MVA)
    ratio = study(S_SC_WEAK_MVA)['rise'] / study(S_SC_STRONG_MVA)['rise']
    print(f'the same bank raises the weak bus {ratio:.1f} times as much as the strong one')


if __name__ == '__main__':
    main()
