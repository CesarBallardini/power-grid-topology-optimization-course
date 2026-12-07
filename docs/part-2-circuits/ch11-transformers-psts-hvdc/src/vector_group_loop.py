"""Two transformers of different vector groups in parallel: a fixed phase shifter in a loop (Chapter 11, Exercise 8).

Both units join the same two buses; the second one's ideal part shifts the voltage by α (30° for a Dyn11 unit
against a YNyn0 one). With nothing connected on the low-voltage side, the loop has a driving voltage 1 − e^{−jα}
and no load to feed, so a current |1 − e^{jα}| / (x1 + x2) = 2 sin(α/2) / (x1 + x2) circulates. The DC model
sees the same loop as the worked example's PST with P = 0 and predicts α / (x1 + x2) (α in radians); the AC
active power is sin α / (x1 + x2), and its linearization is only good for small α.
"""

import numpy as np
import pandapower as pp
from pst_flows import two_path_flows

X1, X2 = 0.12, 0.12  # pu on 100 MVA, the two units
SN_MVA = 100.0


def dc_estimate(shift_deg: float, x1: float = X1, x2: float = X2) -> float:
    """Loop flow of the DC model in pu, α / (x1 + x2): the worked example's formula with P = 0."""
    f_a, _ = two_path_flows(shift_deg, p=0.0, x_a=x1, x_b=x2)
    return float(f_a)


def exact_loop(shift_deg: float, x1: float = X1, x2: float = X2) -> dict[str, float]:
    """Phasor solution with 1 pu on the high-voltage side and no load on the low-voltage side.

    The second unit's internal voltage is e^{−jα} (its low-voltage side lags by the shift, pandapower's
    convention). Returns the circulating current |I| (pu), the active and reactive power entering the first
    unit on its high-voltage side (pu), the same for the second unit, and the low-voltage bus voltage.
    """
    e0, e1 = 1.0 + 0j, np.exp(-1j * np.radians(shift_deg))
    v_lv = (e0 / x1 + e1 / x2) / (1 / x1 + 1 / x2)
    i0 = (e0 - v_lv) / (1j * x1)  # current through unit 1 towards the low-voltage bus
    i1 = (e1 - v_lv) / (1j * x2)  # current through unit 2, on the low-voltage side of its ideal phase shifter
    s0 = e0 * np.conj(i0)
    s1 = e1 * np.conj(i1)  # the ideal phase shifter is lossless: the same power enters its high-voltage side
    return {
        'current': float(abs(i0)),
        'p1': float(s0.real),
        'q1': float(s0.imag),
        'p2': float(s1.real),
        'q2': float(s1.imag),
        'vm_lv': float(abs(v_lv)),
        'va_lv_deg': float(np.degrees(np.angle(v_lv))),
    }


def circulating_current(shift_deg: float, x1: float = X1, x2: float = X2) -> float:
    """Closed form of the circulating current, |1 − e^{jα}| / (x1 + x2) pu."""
    return float(abs(1 - np.exp(1j * np.radians(shift_deg))) / (x1 + x2))


def pandapower_loop(shift_deg: float, calculate_voltage_angles: bool = True) -> dict[str, np.ndarray]:
    """``res_trafo`` of the two units in pandapower (100 MVA, 220/110 kV, vk = 12 %, no losses, no load).

    With ``calculate_voltage_angles=False`` pandapower drops the shift and sees two plain parallel reactances.
    """
    net = pp.create_empty_network(sn_mva=SN_MVA)
    hv = pp.create_bus(net, 220.0)
    lv = pp.create_bus(net, 110.0)
    pp.create_ext_grid(net, hv)
    for shift, x in ((0.0, X1), (shift_deg, X2)):
        pp.create_transformer_from_parameters(
            net,
            hv,
            lv,
            sn_mva=SN_MVA,
            vn_hv_kv=220.0,
            vn_lv_kv=110.0,
            vkr_percent=0.0,
            vk_percent=100 * x,
            pfe_kw=0.0,
            i0_percent=0.0,
            shift_degree=shift,
        )
    pp.runpp(net, calculate_voltage_angles=calculate_voltage_angles, numba=False)
    res = net.res_trafo
    return {
        'p_hv_mw': res.p_hv_mw.to_numpy(),
        'q_hv_mvar': res.q_hv_mvar.to_numpy(),
        'loading_percent': res.loading_percent.to_numpy(),
        'vm_lv_pu': res.vm_lv_pu.to_numpy(),
    }


def main() -> None:
    """Print the numbers of Exercise 8."""
    for shift in (30.0, 150.0):
        dc, exact = dc_estimate(shift), exact_loop(shift)
        print(
            f'shift {shift:.0f} deg: DC estimate {dc:.3f} pu; exact |I| = {circulating_current(shift):.3f} pu '
            f'({100 * exact["current"]:.1f} % of each unit), '
            f'P into the units = {exact["p1"]:.4f} / {exact["p2"]:.4f} pu, '
            f'Q into the units = {exact["q1"]:.4f} / {exact["q2"]:.4f} pu, '
            f'LV bus {exact["vm_lv"]:.4f} pu at {exact["va_lv_deg"]:.1f} deg; DC/exact = {dc / exact["current"]:.3f}'
        )
        res = pandapower_loop(shift)
        print(
            f'  pandapower: P_hv = {res["p_hv_mw"].round(1)} MW, Q_hv = {res["q_hv_mvar"].round(1)} Mvar, '
            f'loading {res["loading_percent"].round(1)} %, vm_lv {res["vm_lv_pu"].round(4)} pu'
        )
    no_angles = pandapower_loop(30.0, calculate_voltage_angles=False)
    print(f'pandapower without voltage angles, 30 deg: loading {no_angles["loading_percent"].round(1)} %')


if __name__ == '__main__':
    main()
