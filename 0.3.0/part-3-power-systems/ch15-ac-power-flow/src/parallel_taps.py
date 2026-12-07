"""Two parallel transformers, one with a tap changer: ratio taps move Q, phase taps move P (Chapter 15, Exercise 8).

A 220 kV source at 1.0 pu feeds a 110 kV load of 150 MW + 50 Mvar through two identical 200 MVA, 220/110 kV
transformers (vk = 12 %, vkr = 0.3 %, no magnetizing branch). The first one gets a tap changer on its HV side:
either a ratio tap of 1.25 % per step or a pure phase-shifting tap of 1.5 degrees per step (``Ideal`` in
pandapower 3). The second one stays at its nominal ratio, so any tap step on the first drives a flow that
circulates through both.
"""

import numpy as np
import pandapower as pp
import pandas as pd

SN_MVA, VK_PERCENT, VKR_PERCENT = 200.0, 12.0, 0.3
LOAD_MW, LOAD_MVAR = 150.0, 50.0
RATIO_STEP_PERCENT, PHASE_STEP_DEGREE = 1.25, 1.5


def two_transformers(tap_pos: int = 0, kind: str = 'ratio') -> pp.pandapowerNet:
    """The grid with the first transformer at ``tap_pos``; ``kind`` is ``'ratio'`` or ``'phase'``."""
    net = pp.create_empty_network(sn_mva=100.0)
    hv = pp.create_bus(net, vn_kv=220.0, name='220 kV')
    lv = pp.create_bus(net, vn_kv=110.0, name='110 kV')
    pp.create_ext_grid(net, hv, vm_pu=1.0)
    pp.create_load(net, lv, p_mw=LOAD_MW, q_mvar=LOAD_MVAR)
    common = dict(
        sn_mva=SN_MVA, vn_hv_kv=220.0, vn_lv_kv=110.0, vk_percent=VK_PERCENT, vkr_percent=VKR_PERCENT, pfe_kw=0.0
    )
    if kind == 'ratio':
        tap = dict(tap_step_percent=RATIO_STEP_PERCENT, tap_step_degree=0.0, tap_changer_type='Ratio')
    elif kind == 'phase':
        tap = dict(tap_step_percent=0.0, tap_step_degree=PHASE_STEP_DEGREE, tap_changer_type='Ideal')
    else:
        raise ValueError(f'kind must be "ratio" or "phase", not {kind!r}')
    pp.create_transformer_from_parameters(
        net, hv, lv, i0_percent=0.0, tap_side='hv', tap_neutral=0, tap_min=-8, tap_max=8, tap_pos=tap_pos,
        name='T1', **common, **tap,
    )  # fmt: skip
    pp.create_transformer_from_parameters(net, hv, lv, i0_percent=0.0, name='T2', **common)
    return net


def tap_table(kind: str, steps: range = range(-4, 5)) -> pd.DataFrame:
    """P and Q into each transformer at its HV side (MW, Mvar) and |V| at 110 kV, one row per tap step."""
    rows = []
    for k in steps:
        net = two_transformers(k, kind)
        pp.runpp(net, tolerance_mva=1e-9, numba=False)
        t = net.res_trafo
        rows.append(
            {
                'step': k,
                'P1 (MW)': t.p_hv_mw[0],
                'Q1 (Mvar)': t.q_hv_mvar[0],
                'P2 (MW)': t.p_hv_mw[1],
                'Q2 (Mvar)': t.q_hv_mvar[1],
                '|V| 110 kV (pu)': net.res_bus.vm_pu[1],
            }
        )
    return pd.DataFrame(rows).set_index('step')


def reactance_pu(base_mva: float = 100.0) -> float:
    """Reactance of each transformer on the system base (pu), taken as vk: the DC model neglects vkr."""
    return VK_PERCENT / 100 * base_mva / SN_MVA


def dc_loop_flow_mw(steps: int, base_mva: float = 100.0) -> float:
    """Chapter 11's DC estimate of the circulating flow, alpha / (x1 + x2), for ``steps`` phase steps, in MW."""
    alpha = np.deg2rad(steps * PHASE_STEP_DEGREE)
    return alpha / (2 * reactance_pu(base_mva)) * base_mva


def main() -> None:
    """Print every number quoted in the solution of Exercise 8."""
    pd.set_option('display.float_format', '{:.1f}'.format)
    ratio, phase = tap_table('ratio'), tap_table('phase')
    print('(a) ratio tap on T1 (1.25 % per step, HV side):')
    print(ratio.to_string(formatters={'|V| 110 kV (pu)': '{:.3f}'.format}))
    print(f'    P1 moves by at most {(ratio["P1 (MW)"] - ratio.loc[0, "P1 (MW)"]).abs().max():.1f} MW')
    dq = ratio['Q1 (Mvar)'] - ratio.loc[0, 'Q1 (Mvar)']
    print(f'    Q1 swing at -4 / +4 steps: {dq[-4]:+.1f} / {dq[4]:+.1f} Mvar;', end='')
    print(f' estimate (t - 1) / (x1 + x2) = {4 * RATIO_STEP_PERCENT / 100 / (2 * reactance_pu()) * 100:.1f} Mvar')
    print('(b) phase tap on T1 (1.5 degrees per step):')
    print(phase.to_string(formatters={'|V| 110 kV (pu)': '{:.3f}'.format}))
    swing = phase['P1 (MW)'] - phase.loc[0, 'P1 (MW)']
    print(f'    P1 swing at -4 / +4 steps: {swing[-4]:+.1f} / {swing[4]:+.1f} MW;', end='')
    print(f' Q1 moves by at most {(phase["Q1 (Mvar)"] - phase.loc[0, "Q1 (Mvar)"]).abs().max():.1f} Mvar')
    alpha, x = np.deg2rad(4 * PHASE_STEP_DEGREE), reactance_pu()
    print(f'(c) DC: alpha / (x1 + x2) = {alpha:.4f} / {2 * x:.2f} pu = {dc_loop_flow_mw(4):.1f} MW (100 MVA base)')
    print(f'    AC/DC ratio: {np.mean(np.abs(swing[[-4, 4]])) / dc_loop_flow_mw(4):.3f}')


if __name__ == '__main__':
    main()
