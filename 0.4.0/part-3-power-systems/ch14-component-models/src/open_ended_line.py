"""A line or a cable energized from one end and open at the other, and its compensating shunt reactor (Chapter 14).

For a lossless line of length l the exact two-port has A = cos βl and C = j sin(βl) / Zc. With the far end open,
I_R = 0, so V_R = V_S / cos βl (the Ferranti rise) and the source sees the input admittance C / A = j tan(βl) / Zc:
the line delivers V² tan(βl) / Zc of reactive power into the source. A shunt reactor X at the open end gives
V_S = V_R (cos βl + Zc sin(βl) / X), so |V_R| = |V_S| when X = Zc / tan(βl/2). The overhead line is the 4-bundle
of ``line_parameters``; the cable has x = 0.12 ohm/km and c = 200 nF/km. ``pandapower_open_end`` checks the line
with one pi section and with twenty.
"""

import math

import pandapower as pp
from line_parameters import F_HZ, line_parameters
from long_line import abcd

V_KV = 400.0
LINE_KM = 200.0
CABLE_KM = 40.0
CABLE = {'x_ohm_per_km': 0.12, 'c_nf_per_km': 200.0}


def overhead_line() -> dict[str, float]:
    """The x and c per km of the 4-conductor bundle of the line-parameters exercise."""
    p = line_parameters(4, 0.4)
    return {'x_ohm_per_km': p['x_ohm_per_km'], 'c_nf_per_km': p['c_nf_per_km']}


def susceptance(c_nf_per_km: float) -> float:
    """Shunt susceptance per km (S/km) of a capacitance in nF/km."""
    return 2 * math.pi * F_HZ * 1e-9 * c_nf_per_km


def open_end(length_km: float, x_ohm_per_km: float, c_nf_per_km: float, v_kv: float = V_KV) -> dict[str, float]:
    """Open-end voltage (pu of the source), βl (deg), surge impedance and the reactive power the line delivers."""
    b = susceptance(c_nf_per_km)
    m = abcd(length_km, r=0.0, x=x_ohm_per_km, b=b)
    y_in = m[1, 0] / m[0, 0]  # I_S / V_S with I_R = 0
    return {
        'v_open_pu': abs(1 / m[0, 0]),
        'beta_l_deg': math.degrees(math.sqrt(x_ohm_per_km * b) * length_km),
        'zc_ohm': math.sqrt(x_ohm_per_km / b),
        'q_charging_mvar': v_kv**2 * y_in.imag,  # three-phase: |V_LL|² times the input susceptance
    }


def shunt_reactor(length_km: float, x_ohm_per_km: float, c_nf_per_km: float, v_kv: float = V_KV) -> dict[str, float]:
    """The reactor at the open end that brings its voltage back to the source's: X = Zc / tan(βl/2), Q = V²/X."""
    b = susceptance(c_nf_per_km)
    beta_l = math.sqrt(x_ohm_per_km * b) * length_km
    x_ohm = math.sqrt(x_ohm_per_km / b) / math.tan(beta_l / 2)
    m = abcd(length_km, r=0.0, x=x_ohm_per_km, b=b)
    v_s_over_v_r = m[0, 0] + m[0, 1] / (1j * x_ohm)  # V_S / V_R with I_R = V_R / (jX)
    return {'x_ohm': x_ohm, 'q_mvar': v_kv**2 / x_ohm, 'v_open_pu': abs(1 / v_s_over_v_r)}


def build_net(sections: int, reactor_mvar: float = 0.0) -> tuple[pp.pandapowerNet, int]:
    """The 200 km line as `sections` equal pi sections, fed at 400 kV, nothing (or a reactor) at its end."""
    p = overhead_line()
    net = pp.create_empty_network(sn_mva=100.0, f_hz=F_HZ)
    buses = [pp.create_bus(net, vn_kv=V_KV) for _ in range(sections + 1)]
    pp.create_ext_grid(net, buses[0], vm_pu=1.0, va_degree=0.0)
    for k in range(sections):
        pp.create_line_from_parameters(
            net, buses[k], buses[k + 1], length_km=LINE_KM / sections, r_ohm_per_km=0.0,
            x_ohm_per_km=p['x_ohm_per_km'], c_nf_per_km=p['c_nf_per_km'], max_i_ka=4.0,
        )  # fmt: skip
    if reactor_mvar:
        pp.create_shunt(net, buses[-1], q_mvar=reactor_mvar, p_mw=0.0)  # positive q: absorbs, inductive
    return net, buses[-1]


def pandapower_open_end(sections: int, reactor_mvar: float = 0.0) -> dict[str, float]:
    """Open-end voltage (pu) and the reactive power the source absorbs (Mvar) from pandapower's power flow."""
    net, far = build_net(sections, reactor_mvar)
    pp.runpp(net, tolerance_mva=1e-10, numba=False)
    return {'v_open_pu': net.res_bus.vm_pu.at[far], 'q_source_mvar': -net.res_ext_grid.q_mvar.iat[0]}


def main() -> None:
    """Print (a) the open line, (b) its reactor, (c) the cable and (d) pandapower's one- and twenty-section check."""
    p = overhead_line()
    line = open_end(LINE_KM, **p)
    print(f'(a) line {LINE_KM:.0f} km, x = {p["x_ohm_per_km"]:.4f} ohm/km, c = {p["c_nf_per_km"]:.2f} nF/km: '
          f'beta l = {line["beta_l_deg"]:.2f} deg, Zc = {line["zc_ohm"]:.1f} ohm')  # fmt: skip
    print(f'    open-end voltage {line["v_open_pu"]:.4f} pu = {line["v_open_pu"] * V_KV:.1f} kV; '
          f'charging {line["q_charging_mvar"]:.1f} Mvar absorbed by the source')  # fmt: skip
    nominal_q = V_KV**2 * susceptance(p['c_nf_per_km']) * LINE_KM
    print(f'    V^2 * b * l at 400 kV (no voltage rise): {nominal_q:.1f} Mvar')
    reactor = shunt_reactor(LINE_KM, **p)
    print(f'(b) reactor X = {reactor["x_ohm"]:.0f} ohm, {reactor["q_mvar"]:.1f} Mvar at {V_KV:.0f} kV; '
          f'open-end voltage with it {reactor["v_open_pu"]:.6f} pu')  # fmt: skip
    cable = open_end(CABLE_KM, **CABLE)
    q_cable, q_line = cable['q_charging_mvar'], line['q_charging_mvar']
    print(f'(c) cable {CABLE_KM:.0f} km: beta l = {cable["beta_l_deg"]:.2f} deg, Zc = {cable["zc_ohm"]:.1f} ohm, '
          f'open-end voltage {cable["v_open_pu"]:.4f} pu, charging {q_cable:.1f} Mvar '
          f'({q_cable / q_line:.2f} times the line), '
          f'{q_cable / CABLE_KM:.2f} Mvar/km against {q_line / LINE_KM:.3f}')  # fmt: skip
    print(f'    V^2 * b * l of the cable: {V_KV**2 * susceptance(CABLE["c_nf_per_km"]) * CABLE_KM:.1f} Mvar')
    cable_reactor = shunt_reactor(CABLE_KM, **CABLE)
    print(f'    cable reactor X = {cable_reactor["x_ohm"]:.0f} ohm, {cable_reactor["q_mvar"]:.1f} Mvar')
    for sections in (1, 20):
        r = pandapower_open_end(sections)
        print(f'(d) pandapower, {sections:2d} section(s): open-end voltage {r["v_open_pu"]:.4f} pu, '
              f'source absorbs {r["q_source_mvar"]:.1f} Mvar')  # fmt: skip
    r = pandapower_open_end(20, reactor['q_mvar'])
    print(f'    20 sections with the {reactor["q_mvar"]:.1f} Mvar reactor: open-end voltage {r["v_open_pu"]:.4f} pu, '
          f'source absorbs {r["q_source_mvar"]:.1f} Mvar')  # fmt: skip


if __name__ == '__main__':
    main()
