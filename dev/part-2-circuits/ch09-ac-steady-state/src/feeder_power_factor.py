"""Losses and voltage drop of a single-phase feeder against the power factor of its load (Chapter 9).

The load draws P at power factor pf (lagging) with its voltage Vr held at angle zero, so
Q = P tan(acos pf), I = (P − jQ) / Vr, and the sending end sees Vs = Vr + Z I and Ss = Vs I*.
Complex power is conserved along the feeder: Ss = Sload + |I|² Z, so the losses are |I|² R and |I|² X.
At fixed P and Vr, |I| = P / (Vr pf), hence the losses scale as 1 / pf². The magnitude drop
|Vs| − |Vr| is close to (R P + X Q) / Vr, the part of Z I in phase with Vr; the part in quadrature,
(X P − R Q) / Vr, adds roughly its square over 2 Vr. A capacitor at the load end that raises pf to a target
supplies Qc = P (tan φ1 − tan φ2), C = Qc / (ω Vr²) (rl_load.correction_capacitor).
"""

import math

import pandas as pd
from rl_load import correction_capacitor

V_LOAD = 11e3  # V, held at the load end
P_LOAD = 1.2e6  # W
Z_FEEDER = 1.5 + 3.0j  # ohm
F_HZ = 50.0
POWER_FACTORS = (0.70, 0.85, 0.95, 1.0)


def feeder_state(p_w: float, pf: float, v_r: float, z: complex) -> dict[str, complex | float]:
    """Load Q, current, sending-end voltage and power, losses, and the drop and its approximation."""
    q_var = p_w * math.tan(math.acos(pf))
    s_load = complex(p_w, q_var)
    i = (s_load / v_r).conjugate()
    v_s = v_r + z * i
    s_s = v_s * i.conjugate()
    s_loss = abs(i) ** 2 * z
    return {
        'q_var': q_var,
        'i_a': abs(i),
        's_load': s_load,
        's_s': s_s,
        's_loss': s_loss,
        'balance_error': abs(s_s - (s_load + s_loss)),
        'v_s': abs(v_s),
        'drop_v': abs(v_s) - v_r,
        'drop_approx_v': (z.real * p_w + z.imag * q_var) / v_r,
        'quadrature_v': (z.imag * p_w - z.real * q_var) / v_r,
    }


def pf_table(p_w: float, v_r: float, z: complex, pfs: tuple[float, ...]) -> pd.DataFrame:
    """One row per power factor with the quantities of part (a) and the drop of part (c), in kvar, A, kW, V."""
    rows = []
    for pf in pfs:
        st = feeder_state(p_w, pf, v_r, z)
        rows.append(
            {
                'pf': pf,
                'Q (kvar)': st['q_var'] / 1e3,
                '|I| (A)': st['i_a'],
                'P_loss (kW)': st['s_loss'].real / 1e3,
                'Q_loss (kvar)': st['s_loss'].imag / 1e3,
                '|Vs| (V)': st['v_s'],
                'drop (V)': st['drop_v'],
                '(RP+XQ)/V (V)': st['drop_approx_v'],
            }
        )
    return pd.DataFrame(rows)


def capacitor_relief(
    p_w: float, pf_from: float, pf_to: float, v_r: float, z: complex, f_hz: float
) -> tuple[float, float, float, float]:
    """Capacitor (var, farad) at the load end that raises pf_from to pf_to, and the losses (W) before and after."""
    q_c, c = correction_capacitor(complex(p_w, p_w * math.tan(math.acos(pf_from))), pf_to, v_r, f_hz)
    before = feeder_state(p_w, pf_from, v_r, z)['s_loss'].real
    after = feeder_state(p_w, pf_to, v_r, z)['s_loss'].real
    return q_c, c, before, after


def main() -> None:
    """Print every number of Exercise 7."""
    table = pf_table(P_LOAD, V_LOAD, Z_FEEDER, POWER_FACTORS)
    print('(a), (c) 1.2 MW at 11 kV through Z = 1.5 + j3 ohm')
    print(table.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    for pf in POWER_FACTORS:
        st = feeder_state(P_LOAD, pf, V_LOAD, Z_FEEDER)
        s_s = st['s_s'] / 1e3
        balanced = st['balance_error'] < 1e-6
        print(
            f'pf {pf:.2f}: Ss = {s_s.real:.1f} + j{s_s.imag:.1f} kVA, Ss = Sload + |I|^2 Z: {balanced}, '
            f'quadrature part of the drop (XP - RQ)/V = {st["quadrature_v"]:.1f} V'
        )
    loss = table['P_loss (kW)']
    print(f'(b) losses at 0.70 / at 1.0 = {loss.iloc[0] / loss.iloc[-1]:.3f}, 1 / 0.70^2 = {1 / 0.7**2:.3f}')
    q_c, c, before, after = capacitor_relief(P_LOAD, 0.70, 0.95, V_LOAD, Z_FEEDER, F_HZ)
    print(f'(d) Qc = {q_c / 1e3:.1f} kvar, C = {c * 1e6:.1f} uF')
    print(f'    losses {before / 1e3:.2f} kW -> {after / 1e3:.2f} kW, saved {(before - after) / 1e3:.2f} kW')


if __name__ == '__main__':
    main()
