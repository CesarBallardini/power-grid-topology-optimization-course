"""A transformer's equivalent circuit from its short-circuit and open-circuit tests, and the same data in pandapower.

Short-circuit test at rated current: the applied voltage, in percent of rated, is |z| in percent, and the input
power, divided by the rating, is r in per unit; x = √(|z|² − r²). Open-circuit test at rated voltage: the current,
in percent of rated, is |y_m| in percent, and the input power, divided by the rating, is g in per unit;
b = √(|y_m|² − g²). These are the nameplate numbers that pandapower takes as ``vk_percent``, ``vkr_percent``,
``i0_percent`` and ``pfe_kw`` (Chapter 11, Exercise 7).
"""

import numpy as np
import pandapower as pp
from pandapower.pypower.idx_brch import BR_B, BR_G, BR_R, BR_X

SN_MVA, VN_HV_KV, VN_LV_KV = 250.0, 220.0, 110.0  # rating of the exercise's transformer
VK_PERCENT, P_SC_KW = 11.5, 600.0  # short-circuit test: voltage in % of rated, input power
I0_PERCENT, P_OC_KW = 0.25, 120.0  # open-circuit test: current in % of rated, input power
BASE_MVA = 100.0  # system base


def series_from_short_circuit(vk_percent: float, p_sc_kw: float, sn_mva: float) -> tuple[float, float]:
    """Series (r, x) in pu on the rating from the short-circuit test voltage (% of rated) and input power (kW)."""
    z = vk_percent / 100
    r = p_sc_kw / (1000 * sn_mva)
    return r, float(np.sqrt(z**2 - r**2))


def shunt_from_open_circuit(i0_percent: float, p_oc_kw: float, sn_mva: float) -> tuple[float, float]:
    """Magnetizing (g, b) in pu on the rating from the open-circuit test current (% of rated) and input power (kW).

    b is returned as a positive magnitude: the magnetizing branch is inductive, its admittance is g − jb.
    """
    y = i0_percent / 100
    g = p_oc_kw / (1000 * sn_mva)
    return g, float(np.sqrt(y**2 - g**2))


def base_impedance(v_kv: float, s_mva: float) -> float:
    """Base impedance in ohms, V² / S."""
    return v_kv**2 / s_mva


def impedance_on_new_base(z_pu: float, s_old_mva: float, s_new_mva: float) -> float:
    """An impedance in pu moved to another power base at the same voltage: z S_new / S_old."""
    return z_pu * s_new_mva / s_old_mva


def admittance_on_new_base(y_pu: float, s_old_mva: float, s_new_mva: float) -> float:
    """An admittance in pu moved to another power base at the same voltage: y S_old / S_new."""
    return y_pu * s_old_mva / s_new_mva


def all_forms() -> dict[str, tuple[float, float, float]]:
    """r, x, g, b of the exercise, each as (pu on the rating, ohms or siemens at 220 kV, pu on 100 MVA)."""
    r, x = series_from_short_circuit(VK_PERCENT, P_SC_KW, SN_MVA)
    g, b = shunt_from_open_circuit(I0_PERCENT, P_OC_KW, SN_MVA)
    z_base = base_impedance(VN_HV_KV, SN_MVA)
    forms = {}
    for name, z in (('r', r), ('x', x)):
        forms[name] = (z, z * z_base, impedance_on_new_base(z, SN_MVA, BASE_MVA))
    for name, y in (('g', g), ('b', b)):
        forms[name] = (y, y / z_base, admittance_on_new_base(y, SN_MVA, BASE_MVA))
    return forms


def pandapower_branch(trafo_model: str = 't') -> dict[str, float]:
    """R, X, G, B of the transformer's row in ``net._ppc['branch']`` (pu on 100 MVA) after an AC power flow.

    The 110 kV side feeds a 100 MW, 20 Mvar load; the load does not change the branch parameters.
    """
    net = pp.create_empty_network(sn_mva=BASE_MVA)
    hv = pp.create_bus(net, VN_HV_KV)
    lv = pp.create_bus(net, VN_LV_KV)
    pp.create_ext_grid(net, hv)
    pp.create_transformer_from_parameters(
        net,
        hv,
        lv,
        sn_mva=SN_MVA,
        vn_hv_kv=VN_HV_KV,
        vn_lv_kv=VN_LV_KV,
        vkr_percent=100 * P_SC_KW / (1000 * SN_MVA),
        vk_percent=VK_PERCENT,
        pfe_kw=P_OC_KW,
        i0_percent=I0_PERCENT,
    )
    pp.create_load(net, lv, p_mw=100.0, q_mvar=20.0)
    pp.runpp(net, trafo_model=trafo_model, numba=False)
    row = net._ppc['branch'][0]  # noqa: SLF001  (pandapower exposes the ppc only as a private attribute)
    return {name: float(row[col].real) for name, col in (('R', BR_R), ('X', BR_X), ('G', BR_G), ('B', BR_B))}


def main() -> None:
    """Print the numbers of Exercise 7."""
    forms = all_forms()
    units = {'r': 'ohm', 'x': 'ohm', 'g': 'uS', 'b': 'uS'}
    for name, (pu, physical, pu100) in forms.items():
        scale = 1e6 if units[name] == 'uS' else 1.0
        print(
            f'{name}: {pu:.5f} pu on {SN_MVA:.0f} MVA, {scale * physical:.3f} {units[name]} at {VN_HV_KV:.0f} kV, '
            f'{pu100:.5f} pu on {BASE_MVA:.0f} MVA'
        )
    print(f'vkr_percent = {100 * forms["r"][0]:.2f}')
    for model in ('t', 'pi'):
        branch = pandapower_branch(model)
        print(
            f'pandapower ppc branch, trafo_model={model!r}: ' + ', '.join(f'{k} = {v:.6f}' for k, v in branch.items())
        )
    r, x = forms['r'][0], forms['x'][0]
    z = np.hypot(r, x)
    print(f'r/x = {100 * r / x:.2f} %; dropping r changes |z| = {z:.5f} to x = {x:.6f}, by {100 * (z - x) / z:.3f} %')


if __name__ == '__main__':
    main()
