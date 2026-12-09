"""Per unit across three voltage zones, and the off-nominal tap a nameplate mismatch creates (Chapter 10).

A 20 kV generator feeds a 380 kV line through a 600 MVA, 20/400 kV step-up transformer (x = 0.14 pu on its own
rating); a 120 km line (0.03 + j0.3 ohm/km, no charging) ends at a 300 MVA, 380/110 kV transformer (x = 0.12 pu)
that feeds 200 MW at power factor 0.9 lagging, held at 110 kV. With 100 MVA and 380 kV in the line zone as the
system base, the zone bases follow the turns ratios: 380 × 20/400 = 19 kV and 380 × 110/380 = 110 kV.
``per_unit_solution`` solves the circuit by hand-style per unit; ``pandapower_solution`` builds the same grid
with bus nominal voltages 20, 380, 380 and 110 kV, where the 400 kV nameplate becomes an off-nominal tap.
"""

import cmath
import math

import pandapower as pp
from pandapower.pypower.idx_brch import BR_R, BR_X, TAP
from per_unit import S_BASE_MVA, change_base, i_base, z_base
from scipy.optimize import brentq

V_LINE_KV = 380.0
T1 = {'s_mva': 600.0, 'v_hv_kv': 400.0, 'v_lv_kv': 20.0, 'x_pu': 0.14}
T2 = {'s_mva': 300.0, 'v_hv_kv': 380.0, 'v_lv_kv': 110.0, 'x_pu': 0.12}
LINE = {'length_km': 120.0, 'r_ohm_per_km': 0.03, 'x_ohm_per_km': 0.3}
LOAD_P_MW = 200.0
LOAD_PF = 0.9
LOAD_Q_MVAR = LOAD_P_MW * math.tan(math.acos(LOAD_PF))


# --8<-- [start:per_unit]
def zone_bases(v_line_kv: float = V_LINE_KV) -> dict[str, float]:
    """Voltage bases (kV) of the generator, line and load zones, carried through the turns ratios."""
    return {
        'gen': v_line_kv * T1['v_lv_kv'] / T1['v_hv_kv'],
        'line': v_line_kv,
        'load': v_line_kv * T2['v_lv_kv'] / T2['v_hv_kv'],
    }


def series_pu() -> dict[str, complex]:
    """The three series elements in per unit on the system base (100 MVA, 380 kV in the line zone)."""
    v_line = zone_bases()['line']
    z_line_ohm = complex(LINE['r_ohm_per_km'], LINE['x_ohm_per_km']) * LINE['length_km']
    return {
        # each transformer's x is on its own rating at its own high-voltage nameplate: move it to the line base
        't1': 1j * change_base(T1['x_pu'], T1['v_hv_kv'], T1['s_mva'], v_line, S_BASE_MVA),
        'line': z_line_ohm / z_base(v_line),
        't2': 1j * change_base(T2['x_pu'], T2['v_hv_kv'], T2['s_mva'], v_line, S_BASE_MVA),
    }


def per_unit_solution() -> dict:
    """Load bus at 1∠0 pu; one series current; generator voltage and power, currents in ampere in each zone."""
    bases = zone_bases()
    z = series_pu()
    v_load = 1.0 + 0j
    s_load = complex(LOAD_P_MW, LOAD_Q_MVAR) / S_BASE_MVA
    i_pu = (s_load / v_load).conjugate()  # the same per-unit current flows through all three zones
    v_gen = v_load + i_pu * (z['t1'] + z['line'] + z['t2'])
    return {
        'bases_kv': bases,
        'z_pu': z,
        'i_pu': i_pu,
        'i_a': {zone: abs(i_pu) * i_base(v_kv) for zone, v_kv in bases.items()},
        'v_gen_pu': v_gen,
        'v_gen_kv': abs(v_gen) * bases['gen'],
        'angle_deg': math.degrees(cmath.phase(v_gen) - cmath.phase(v_load)),
        's_gen_mva': v_gen * i_pu.conjugate() * S_BASE_MVA,
    }


# --8<-- [end:per_unit]


# --8<-- [start:pandapower]
def build_net(vm_gen_pu: float = 1.0) -> tuple[pp.pandapowerNet, dict[str, int]]:
    """The same grid in pandapower, with bus nominal voltages 20, 380, 380 and 110 kV and the generator as slack."""
    net = pp.create_empty_network(sn_mva=S_BASE_MVA, f_hz=50.0)
    b = {
        'gen': pp.create_bus(net, vn_kv=20.0, name='gen'),
        'hv1': pp.create_bus(net, vn_kv=380.0, name='hv1'),
        'hv2': pp.create_bus(net, vn_kv=380.0, name='hv2'),
        'load': pp.create_bus(net, vn_kv=110.0, name='load'),
    }
    pp.create_ext_grid(net, b['gen'], vm_pu=vm_gen_pu, va_degree=0.0)
    for name, t, hv, lv in (('T1', T1, b['hv1'], b['gen']), ('T2', T2, b['hv2'], b['load'])):
        pp.create_transformer_from_parameters(
            net, hv, lv, sn_mva=t['s_mva'], vn_hv_kv=t['v_hv_kv'], vn_lv_kv=t['v_lv_kv'],
            vk_percent=100 * t['x_pu'], vkr_percent=0.0, pfe_kw=0.0, i0_percent=0.0, name=name,
        )  # fmt: skip
    pp.create_line_from_parameters(
        net, b['hv1'], b['hv2'], length_km=LINE['length_km'], r_ohm_per_km=LINE['r_ohm_per_km'],
        x_ohm_per_km=LINE['x_ohm_per_km'], c_nf_per_km=0.0, max_i_ka=1.0, name='line',
    )  # fmt: skip
    pp.create_load(net, b['load'], p_mw=LOAD_P_MW, q_mvar=LOAD_Q_MVAR)
    return net, b


def pandapower_solution() -> dict:
    """Run the power flow with the generator voltage set so the load bus sits at 1.0 pu; read τ and x from the ppc."""

    def run(vm_gen_pu: float) -> tuple[pp.pandapowerNet, dict[str, int]]:
        net, b = build_net(vm_gen_pu)
        pp.runpp(net, tolerance_mva=1e-10, numba=False)  # a four-bus grid needs no numba
        return net, b

    def load_voltage_error(vm_gen_pu: float) -> float:
        net, b = run(vm_gen_pu)
        return net.res_bus.vm_pu.at[b['load']] - 1.0

    # the generator's voltage regulator: the setpoint that holds the far-end bus at 110 kV
    vm = brentq(load_voltage_error, 1.0, 1.2, xtol=1e-12)
    net, b = run(vm)
    lookup = net._pd2ppc_lookups['branch']
    branch = net._ppc['branch']
    rows = {'line': lookup['line'][0], 'T1': lookup['trafo'][0], 'T2': lookup['trafo'][0] + 1}
    va = net.res_bus.va_degree
    return {
        'tap': {name: branch[row, TAP].real for name, row in rows.items()},
        'r_pu': {name: branch[row, BR_R].real for name, row in rows.items()},
        'x_pu': {name: branch[row, BR_X].real for name, row in rows.items()},
        'vm_gen_pu': vm,
        'v_gen_kv': vm * net.bus.vn_kv.at[b['gen']],
        'angle_deg': va.at[b['gen']] - va.at[b['load']],
        'i_a': {
            'gen': 1e3 * net.res_trafo.i_lv_ka.iat[0],
            'line': 1e3 * net.res_line.i_ka.iat[0],
            'load': 1e3 * net.res_trafo.i_lv_ka.iat[1],
        },
        's_gen_mva': complex(net.res_ext_grid.p_mw.iat[0], net.res_ext_grid.q_mvar.iat[0]),
    }


# --8<-- [end:pandapower]


def main() -> None:
    """Print every number of the solution: (a) bases and per-unit elements, (b) currents and generator, (c) τ."""
    pu = per_unit_solution()
    bases, z = pu['bases_kv'], pu['z_pu']
    print('(a) voltage bases: ' + ', '.join(f'{k} {v:.0f} kV' for k, v in bases.items()))
    print('    base impedances: ' + ', '.join(f'{k} {z_base(v):.2f} ohm' for k, v in bases.items()))
    print('    base currents: ' + ', '.join(f'{k} {i_base(v):.1f} A' for k, v in bases.items()))
    print(
        f'    x_T1 = {z["t1"].imag:.4f} pu, z_line = {z["line"].real:.4f} + j{z["line"].imag:.4f} pu, '
        f'x_T2 = {z["t2"].imag:.4f} pu'
    )
    print(
        f'(b) load S = {LOAD_P_MW:.1f} + j{LOAD_Q_MVAR:.2f} MVA; I = {pu["i_pu"]:.4f} pu, |I| = {abs(pu["i_pu"]):.4f}'
    )
    print('    currents: ' + ', '.join(f'{k} {v:.1f} A' for k, v in pu['i_a'].items()))
    print(
        f'    V_G = {abs(pu["v_gen_pu"]):.4f} pu on {bases["gen"]:.0f} kV = {pu["v_gen_kv"]:.3f} kV, '
        f'{pu["angle_deg"]:.2f} deg ahead of the load bus'
    )
    s = pu['s_gen_mva']
    print(
        f'    S_G = {s.real:.2f} + j{s.imag:.2f} MVA '
        f'(losses {s.real - LOAD_P_MW:.2f} MW, {s.imag - LOAD_Q_MVAR:.2f} Mvar)'
    )
    ppr = pandapower_solution()
    for name in ('T1', 'line', 'T2'):
        print(
            f'(c) {name:4s} TAP = {ppr["tap"][name]:.4f}, '
            f'BR_R = {ppr["r_pu"][name]:.4f}, BR_X = {ppr["x_pu"][name]:.4f}'
        )
    tau = ppr['tap']['T1']
    print(
        f'    T1: 400/380 = {400 / 380:.4f}; x on its own rating moved for power only: 0.14 * 100/600 = '
        f'{0.14 * 100 / 600:.4f}; tau^2 * x = {tau**2 * ppr["x_pu"]["T1"]:.4f}'
    )
    print(
        f'    generator bus {ppr["vm_gen_pu"]:.4f} pu of 20 kV = {ppr["v_gen_kv"]:.3f} kV, '
        f'{ppr["angle_deg"]:.2f} deg ahead of the load bus'
    )
    print('    currents: ' + ', '.join(f'{k} {v:.1f} A' for k, v in ppr['i_a'].items()))
    s = ppr['s_gen_mva']
    print(f'    S_G = {s.real:.2f} + j{s.imag:.2f} MVA')


if __name__ == '__main__':
    main()
