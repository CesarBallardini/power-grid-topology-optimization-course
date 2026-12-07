"""The zero-sequence network under topology changes (Chapter 20, Exercise 8).

A 220 kV bus 2 is fed from an external grid at bus 1 over a 60 km line; at bus 2 a 250 MVA, 220/20 kV transformer
feeds a passive load. In positive sequence the transformer leads only to the load, which IEC 60909 neglects, so
Z1 does not depend on it. In zero sequence a YNd transformer closes a path to ground (the delta lets the
zero-sequence current circulate, so the star side sees the leakage reactance to ground), a YNyn transformer with
an ungrounded low-voltage neutral does not, and an out-of-service one neither. All impedances in ohm at 220 kV,
currents in kA; I''k1 = sqrt(3) c Un / |2 Z1 + Z0| with Z2 = Z1.
"""

import warnings

import numpy as np
import pandapower as pp
import pandapower.shortcircuit as sc
from fault_levels import feeder_impedance, ikss_ka, slg_current

UN_KV, C = 220.0, 1.1
SKQ_MVA, Z0_GRID = 10_000.0, 8j  # external grid: S''kQ and its zero-sequence impedance
KM, Z1_KM, Z0_KM = 60.0, 0.4j, 1.2j  # the line 1-2
SN_MVA, X_PU, UN_LV_KV = 250.0, 0.12, 20.0  # the transformer at bus 2, x on its own rating
STATES = ('out of service', 'YNd', 'YNyn, LV neutral ungrounded')


def parallel(a: complex, b: complex) -> complex:
    """Two impedances in parallel."""
    return a * b / (a + b)


def transformer_reactance() -> float:
    """Leakage reactance x Un^2 / Sn in ohm at 220 kV (positive and zero sequence alike for a core-type unit)."""
    return X_PU * UN_KV**2 / SN_MVA


def sequence_impedances(state: str) -> tuple[complex, complex]:
    """(Z1, Z0) seen from bus 2 with the transformer in the given state, one of ``STATES``."""
    z1 = 1j * feeder_impedance(SKQ_MVA, UN_KV, C) + KM * Z1_KM
    z0_line = Z0_GRID + KM * Z0_KM
    z0 = parallel(z0_line, 1j * transformer_reactance()) if state == 'YNd' else z0_line
    return z1, z0


def fault_currents(state: str) -> dict[str, float]:
    """Z1, Z0 (magnitudes, ohm), I''k for a three-phase and a single line-to-ground fault at bus 2 (kA), ratio."""
    z1, z0 = sequence_impedances(state)
    e_kv = C * UN_KV / np.sqrt(3)
    i3 = ikss_ka(abs(z1), UN_KV, C)
    i1 = abs(slg_current(e_kv, z1, z1, z0))
    return {'z1_ohm': abs(z1), 'z0_ohm': abs(z0), 'ik3_ka': i3, 'ik1_ka': i1, 'ratio': i1 / i3}


def correction_factor() -> float:
    """IEC 60909 network-transformer correction K_T = 0.95 c_max / (1 + 0.6 x_T), applied by pandapower."""
    return 0.95 * C / (1 + 0.6 * X_PU)


def pandapower_net(vector_group: str | None) -> pp.pandapowerNet:
    """The same grid in pandapower, without the transformer (``None``) or with the given vector group."""
    net = pp.create_empty_network(sn_mva=100)
    b1, b2, b3 = (pp.create_bus(net, vn_kv=v) for v in (UN_KV, UN_KV, UN_LV_KV))
    zq = feeder_impedance(SKQ_MVA, UN_KV, C)
    pp.create_ext_grid(net, b1, s_sc_max_mva=SKQ_MVA, rx_max=0.0, x0x_max=Z0_GRID.imag / zq, r0x0_max=0.0)
    pp.create_line_from_parameters(
        net,
        b1,
        b2,
        length_km=KM,
        r_ohm_per_km=0.0,
        x_ohm_per_km=Z1_KM.imag,
        c_nf_per_km=0.0,
        max_i_ka=1.0,
        r0_ohm_per_km=0.0,
        x0_ohm_per_km=Z0_KM.imag,
        c0_nf_per_km=0.0,
    )
    if vector_group is not None:
        pp.create_transformer_from_parameters(
            net,
            b2,
            b3,
            sn_mva=SN_MVA,
            vn_hv_kv=UN_KV,
            vn_lv_kv=UN_LV_KV,
            vkr_percent=0.0,
            vk_percent=100 * X_PU,
            pfe_kw=0.0,
            i0_percent=0.0,
            vector_group=vector_group,
            vk0_percent=100 * X_PU,
            vkr0_percent=0.0,
            mag0_percent=1e6,  # zero-sequence magnetizing impedance practically open, as in the hand model
            mag0_rx=0.0,
            si0_hv_partial=0.5,
        )
        net.trafo['power_station_unit'] = False  # a network transformer (K_T applies); bool, not NaN
    pp.create_load(net, b3, p_mw=50.0)
    return net


def pandapower_currents(vector_group: str | None) -> tuple[float, float]:
    """(three-phase, single line-to-ground) I''k at bus 2 in kA from ``calc_sc``, maximum case."""
    net = pandapower_net(vector_group)
    out = []
    for fault in ('3ph', '1ph'):
        with warnings.catch_warnings():
            # In zero sequence the 20 kV bus behind the transformer has no path to ground (delta, or an
            # ungrounded star): its row of Y0 is nearly empty and scipy warns while pandapower inverts Y0.
            # The 220 kV results are unaffected; the 20 kV bus gets 0 kA, which is right.
            warnings.filterwarnings('ignore', message='An ill-conditioned matrix detected')
            sc.calc_sc(net, fault=fault, case='max', branch_results=False)
        out.append(float(net.res_bus_sc.ikss_ka.iloc[1]))
    return out[0], out[1]


def main() -> None:
    """Print Z1, Z0 and both fault currents in the three states, then the pandapower check."""
    print(
        f'feeder Z_Q = {feeder_impedance(SKQ_MVA, UN_KV, C):.3f} ohm, '
        f'transformer x = {transformer_reactance():.3f} ohm'
    )
    results = {state: fault_currents(state) for state in STATES}
    for state, r in results.items():
        print(
            f'{state:30s} Z1 = {r["z1_ohm"]:.2f}, Z0 = {r["z0_ohm"]:.2f} ohm; '
            f"I''k3 = {r['ik3_ka']:.3f} kA, I''k1 = {r['ik1_ka']:.2f} kA (I''k1 / I''k3 = {r['ratio']:.2f})"
        )
    gain = results['YNd']['ik1_ka'] / results['out of service']['ik1_ka']
    print(f"switching the YNd transformer in multiplies I''k1 by {gain:.2f} and leaves I''k3 unchanged")
    kt = correction_factor()
    z1, z0_line = sequence_impedances('out of service')
    z0_kt = parallel(z0_line, 1j * kt * transformer_reactance())
    i1_kt = abs(slg_current(C * UN_KV / np.sqrt(3), z1, z1, z0_kt))
    print(
        f'K_T = {kt:.4f}: transformer x = {kt * transformer_reactance():.2f} ohm, Z0 = {abs(z0_kt):.2f} ohm '
        f"and I''k1 = {i1_kt:.2f} kA with the YNd transformer"
    )
    for group in (None, 'YNd', 'YNy'):
        i3, i1 = pandapower_currents(group)
        print(f"pandapower, transformer {group or 'out'}: I''k3 = {i3:.3f} kA, I''k1 = {i1:.2f} kA")


if __name__ == '__main__':
    main()
