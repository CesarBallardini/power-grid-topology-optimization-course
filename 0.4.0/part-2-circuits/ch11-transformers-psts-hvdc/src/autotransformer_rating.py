"""A two-winding transformer reconnected as an autotransformer: rating, currents, reactance and flow share.

The windings of a V_s / V_c transformer rated S₂w, connected in series, give a V_H / V_L autotransformer with
V_H = V_s + V_c and V_L = V_c. With every winding at its rated current, the rating is S = S₂w V_H / (V_H − V_L):
S V_L / V_H passes by conduction and S (1 − V_L / V_H) = S₂w by induction. The common winding carries the
difference of the two terminal currents. The short-circuit reactance in ohms is the two-winding one referred
to the series winding, so in per unit on the autotransformer's rating it is x₂w (1 − V_L / V_H). In the DC
model, parallel branches share a flow in inverse proportion to their reactances (Chapter 11, Exercise 10).
"""

import numpy as np

S_2W_MVA, V_SERIES_KV, V_COMMON_KV, X_2W_PU = 225.0, 180.0, 220.0, 0.12  # the two-winding transformer
S_OTHER_MVA, X_OTHER_PU = 500.0, 0.12  # the 400/220 kV two-winding unit in parallel
BASE_MVA, TOTAL_MW = 100.0, 600.0


def line_current_a(s_mva: float, v_kv: float) -> float:
    """Three-phase line current in amperes, S / (√3 V)."""
    return s_mva * 1e3 / (np.sqrt(3) * v_kv)


def auto_rating(s_2w_mva: float, v_series_kv: float, v_common_kv: float) -> tuple[float, float, float]:
    """(V_H, V_L, S) of the autotransformer: V_H = V_s + V_c, V_L = V_c, S = S₂w V_H / V_s."""
    v_h = v_series_kv + v_common_kv
    return v_h, v_common_kv, s_2w_mva * v_h / v_series_kv


def terminal_currents(s_mva: float, v_h_kv: float, v_l_kv: float) -> tuple[float, float, float]:
    """Currents (A) at the high and low terminals and in the common winding, their difference."""
    i_h, i_l = line_current_a(s_mva, v_h_kv), line_current_a(s_mva, v_l_kv)
    return i_h, i_l, i_l - i_h


def conduction_induction(s_mva: float, v_h_kv: float, v_l_kv: float) -> tuple[float, float]:
    """Power passed by conduction, S V_L / V_H, and by induction, S (1 − V_L / V_H), in MVA."""
    return s_mva * v_l_kv / v_h_kv, s_mva * (1 - v_l_kv / v_h_kv)


def auto_reactance(
    x_2w_pu: float, s_2w_mva: float, v_series_kv: float, s_auto_mva: float, v_h_kv: float
) -> tuple[float, float]:
    """Short-circuit reactance from the high terminal: ohms (two-winding x referred to V_s) and pu on S_auto."""
    x_ohm = x_2w_pu * v_series_kv**2 / s_2w_mva
    return x_ohm, x_ohm / (v_h_kv**2 / s_auto_mva)


def dc_shares(x_pu: np.ndarray, total: float) -> np.ndarray:
    """Flows of parallel branches carrying ``total`` together in the DC model: total (1/x_k) / Σ(1/x)."""
    b = 1 / np.asarray(x_pu, dtype=float)
    return total * b / b.sum()


def total_at_first_limit(x_pu: np.ndarray, rating: np.ndarray) -> tuple[float, int]:
    """The total flow at which the first parallel branch reaches its rating, and which branch it is."""
    share = dc_shares(x_pu, 1.0)
    totals = np.asarray(rating, dtype=float) / share
    k = int(np.argmin(totals))
    return float(totals[k]), k


def main() -> None:
    """Print the numbers of Exercise 10."""
    v_h, v_l, s = auto_rating(S_2W_MVA, V_SERIES_KV, V_COMMON_KV)
    w_s, w_c = line_current_a(S_2W_MVA, V_SERIES_KV), line_current_a(S_2W_MVA, V_COMMON_KV)
    print(f'two-winding rated currents: {w_s:.1f} A in the {V_SERIES_KV:.0f} kV winding, {w_c:.1f} A in the other')
    i_h, i_l, i_c = terminal_currents(s, v_h, v_l)
    print(f'(a) {v_h:.0f}/{v_l:.0f} kV autotransformer rated {s:.1f} MVA')
    print(f'    {i_h:.1f} A at {v_h:.0f} kV, {i_l:.1f} A at {v_l:.0f} kV, {i_c:.1f} A in the common winding')
    cond, ind = conduction_induction(s, v_h, v_l)
    print(f'(b) {cond:.1f} MVA by conduction, {ind:.1f} MVA by induction')
    x_ohm, x_pu = auto_reactance(X_2W_PU, S_2W_MVA, V_SERIES_KV, s, v_h)
    x_auto_100 = x_pu * BASE_MVA / s
    print(
        f'(c) {x_ohm:.2f} ohm = {x_pu:.4f} pu on {s:.0f} MVA = {X_2W_PU:.2f} x (1 - {v_l:.0f}/{v_h:.0f}); '
        f'{x_auto_100:.4f} pu on {BASE_MVA:.0f} MVA'
    )
    x_other_ohm = X_OTHER_PU * v_h**2 / S_OTHER_MVA
    x_other_100 = X_OTHER_PU * BASE_MVA / S_OTHER_MVA
    print(f'    two-winding {S_OTHER_MVA:.0f} MVA unit: {x_other_ohm:.2f} ohm = {x_other_100:.4f} pu on 100 MVA')
    x = np.array([x_auto_100, x_other_100])
    flows = dc_shares(x, TOTAL_MW)
    print(
        f'(d) {TOTAL_MW:.0f} MW: {flows[0]:.1f} MW through the autotransformer ({100 * flows[0] / TOTAL_MW:.1f} %), '
        f'{flows[1]:.1f} MW through the other ({100 * flows[1] / TOTAL_MW:.1f} %)'
    )
    total, k = total_at_first_limit(x, np.array([s, S_OTHER_MVA]))
    at_limit = dc_shares(x, total)
    print(
        f'    first limit: {"the autotransformer" if k == 0 else "the other unit"} at a total of {total:.1f} MW '
        f'({at_limit[0]:.1f} + {at_limit[1]:.1f} MW)'
    )


if __name__ == '__main__':
    main()
