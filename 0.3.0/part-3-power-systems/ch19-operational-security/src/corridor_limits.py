"""Transfer limits of a corridor of identical long lines: heat against angle, before and after an outage (Exercise 11).

A lossless line of length ℓ with series reactance x and capacitance c per kilometre has the surge impedance
Z_c = √(x / (ωc)) and the phase constant β = √(x ωc). Its exact π equivalent has the series reactance
X' = Z_c sin(βℓ), slightly below the nominal x ℓ, and the shunt elements carry no active power, so the transfer
between two buses held at V_s and V_r is exactly P = V_s V_r sin δ / X'. A thermal limit I_max gives
P = √3 V I_max at unity power factor and rated voltage. With n identical lines in parallel both limits scale
with the number of lines in service; the DC model of the corridor sees only the thermal one.
"""

import numpy as np
import pandapower as pp
from metrics import critical_branch_count_n1, overload_energy_n1

X_OHM_PER_KM, C_NF_PER_KM, F_HZ = 0.2665, 13.3, 50.0  # the 4-conductor bundle of Chapter 14
V_KV, I_MAX_KA = 400.0, 2.5  # rated voltage, thermal limit of each line
VS_PU, VR_PU, DELTA_MAX_DEG = 1.0, 0.95, 35.0  # the practical criterion
N_LINES, LENGTH_KM, SHORT_KM, SCHEDULE_MW = 3, 300.0, 150.0, 2800.0


def line_constants(
    x_ohm_per_km: float = X_OHM_PER_KM, c_nf_per_km: float = C_NF_PER_KM, f_hz: float = F_HZ
) -> tuple[float, float]:
    """Surge impedance Z_c in ohms and phase constant β in rad/km of a lossless line."""
    b_s_per_km = 2 * np.pi * f_hz * c_nf_per_km * 1e-9
    return float(np.sqrt(x_ohm_per_km / b_s_per_km)), float(np.sqrt(x_ohm_per_km * b_s_per_km))


def equivalent_reactance(length_km: float, **constants: float) -> float:
    """Series reactance X' = Z_c sin(βℓ) of the exact π equivalent, in ohms."""
    zc_ohm, beta_rad_per_km = line_constants(**constants)
    return zc_ohm * float(np.sin(beta_rad_per_km * length_km))


def thermal_limit_mw(v_kv: float = V_KV, i_max_ka: float = I_MAX_KA) -> float:
    """Three-phase power at the thermal limit, unity power factor and rated voltage: √3 V I."""
    return float(np.sqrt(3) * v_kv * i_max_ka)


def angle_limit_mw(
    x_ohm: float, v_kv: float = V_KV, vs_pu: float = VS_PU, vr_pu: float = VR_PU, delta_max_deg: float = DELTA_MAX_DEG
) -> float:
    """Transfer at the largest allowed angle, V_s V_r V² sin δ_max / X', in MW."""
    return vs_pu * vr_pu * v_kv**2 * float(np.sin(np.radians(delta_max_deg))) / x_ohm


def angle_for_transfer_deg(
    p_mw: float, x_ohm: float, v_kv: float = V_KV, vs_pu: float = VS_PU, vr_pu: float = VR_PU
) -> float:
    """Angle across a reactance x_ohm carrying p_mw between the two voltages; NaN beyond the steady-state limit."""
    s = p_mw * x_ohm / (vs_pu * vr_pu * v_kv**2)
    return float(np.degrees(np.arcsin(s))) if s <= 1 else float('nan')


def corridor_capability(length_km: float, n_in_service: int) -> dict[str, float]:
    """Transfer capability of n_in_service parallel lines by heat and by angle, in MW."""
    return {
        'heat': n_in_service * thermal_limit_mw(),
        'angle': n_in_service * angle_limit_mw(equivalent_reactance(length_km)),
    }


def crossover_length_km(**constants: float) -> float:
    """Line length at which the angle limit equals the thermal one; shorter lines are limited by heat."""
    zc_ohm, beta_rad_per_km = line_constants(**constants)
    x_star_ohm = VS_PU * VR_PU * V_KV**2 * np.sin(np.radians(DELTA_MAX_DEG)) / thermal_limit_mw()
    return float(np.arcsin(x_star_ohm / zc_ohm) / beta_rad_per_km)


def dc_n1_flows(p_mw: float, n_lines: int = N_LINES) -> np.ndarray:
    """DC N-1 flow matrix (timesteps, contingencies, branches) of identical parallel lines: the rest share p_mw."""
    flows = np.full((1, n_lines, n_lines), p_mw / (n_lines - 1))
    flows[0, np.arange(n_lines), np.arange(n_lines)] = 0.0
    return flows


def dc_n1_check(p_mw: float, n_lines: int = N_LINES) -> dict[str, float]:
    """ToOp-style thermal N-1 metrics of the corridor and the worst post-contingency loading."""
    flows = dc_n1_flows(p_mw, n_lines)
    f_max = np.full(n_lines, thermal_limit_mw())
    return {
        'overload_energy_n_1': overload_energy_n1(flows, f_max),
        'critical_branch_count_n_1': critical_branch_count_n1(flows, f_max),
        'worst_loading': float(np.abs(flows).max() / thermal_limit_mw()),
    }


def contingency_report(p_mw: float, length_km: float, n_lines: int = N_LINES) -> dict[str, float]:
    """With one line out: flow per remaining line, its loading, the angle across the corridor, and δ ≤ δ_max."""
    per_line_mw = p_mw / (n_lines - 1)
    angle_deg = angle_for_transfer_deg(per_line_mw, equivalent_reactance(length_km))
    return {
        'per_line_mw': per_line_mw,
        'loading': per_line_mw / thermal_limit_mw(),
        'angle_deg': angle_deg,
        'angle_ok': bool(angle_deg <= DELTA_MAX_DEG),
    }


def pandapower_corridor(
    p_mw: float, length_km: float, out: int | None = None, sections: int = 1, n_lines: int = N_LINES
) -> pp.pandapowerNet:
    """AC model of the corridor in pandapower, with line ``out`` out of service; returns the solved net.

    Bus 0 (the generation area) is the slack at V_s; the load area is a load of p_mw at the last bus, held at
    V_r by a generator with no active power (a reactive power source). Each line is a chain of ``sections``
    nominal π sections, which tends to the exact distributed line as ``sections`` grows.
    """
    net = pp.create_empty_network(sn_mva=100.0, f_hz=F_HZ)
    send = pp.create_bus(net, V_KV)
    receive = pp.create_bus(net, V_KV)
    pp.create_ext_grid(net, send, vm_pu=VS_PU)
    pp.create_gen(net, receive, p_mw=0.0, vm_pu=VR_PU)
    pp.create_load(net, receive, p_mw=p_mw)
    for k in range(n_lines):
        buses = [send] + [pp.create_bus(net, V_KV) for _ in range(sections - 1)] + [receive]
        for a, b in zip(buses[:-1], buses[1:], strict=True):
            pp.create_line_from_parameters(
                net,
                a,
                b,
                length_km=length_km / sections,
                r_ohm_per_km=0.0,
                x_ohm_per_km=X_OHM_PER_KM,
                c_nf_per_km=C_NF_PER_KM,
                max_i_ka=I_MAX_KA,
                in_service=k != out,
                name=f'L{k + 1}',
            )
    pp.runpp(net, calculate_voltage_angles=True, numba=False)
    return net


def pandapower_n1(p_mw: float, length_km: float, sections: int = 1, n_lines: int = N_LINES) -> list[dict[str, float]]:
    """AC N-1 with the angle across the corridor as the monitored quantity, one row per line outage."""
    rows = []
    for out in range(n_lines):
        net = pandapower_corridor(p_mw, length_km, out, sections, n_lines)
        angle_deg = float(net.res_bus.va_degree.iloc[0] - net.res_bus.va_degree.iloc[1])
        rows.append(
            {
                'out': f'L{out + 1}',
                'angle_deg': angle_deg,
                'max_loading_pct': float(net.res_line.loading_percent.max()),
            }
        )
    return rows


def main() -> None:
    """Print the numbers of Exercise 11."""
    zc_ohm, beta_rad_per_km = line_constants()
    x_ohm = equivalent_reactance(LENGTH_KM)
    beta_l_rad = beta_rad_per_km * LENGTH_KM
    print(f'(a) Z_c = {zc_ohm:.1f} ohm, beta = {1e3 * beta_rad_per_km:.4f} rad/1000 km, beta l = {beta_l_rad:.4f} rad')
    print(f"    X' = {x_ohm:.1f} ohm (nominal x l = {X_OHM_PER_KM * LENGTH_KM:.1f} ohm)")
    print(f'    per line: heat {thermal_limit_mw():.0f} MW, angle {angle_limit_mw(x_ohm):.0f} MW')
    for n, label in ((N_LINES, 'N-0'), (N_LINES - 1, 'N-1')):
        cap = corridor_capability(LENGTH_KM, n)
        print(f'(b) {label}: heat {cap["heat"]:.0f} MW, angle {cap["angle"]:.0f} MW')
    n0_angle_deg = angle_for_transfer_deg(SCHEDULE_MW / N_LINES, x_ohm)
    print(f'(c) N-0 at {SCHEDULE_MW:.0f} MW: {SCHEDULE_MW / N_LINES:.0f} MW per line, angle {n0_angle_deg:.1f} deg')
    dc = dc_n1_check(SCHEDULE_MW)
    print(
        f'(c) DC N-1 at {SCHEDULE_MW:.0f} MW: overload_energy_n_1 = {dc["overload_energy_n_1"]:.0f} MW, '
        f'critical_branch_count_n_1 = {dc["critical_branch_count_n_1"]}, '
        f'worst loading {100 * dc["worst_loading"]:.1f} %'
    )
    for length_km, item in ((LENGTH_KM, '(c)'), (SHORT_KM, '(d)')):
        r = contingency_report(SCHEDULE_MW, length_km)
        verdict = 'passes' if r['angle_ok'] else 'fails'
        print(
            f'{item} {length_km:.0f} km, one line out: {r["per_line_mw"]:.0f} MW per line, '
            f'{100 * r["loading"]:.1f} % of the thermal limit, angle {r["angle_deg"]:.1f} deg ({verdict})'
        )
    crossover_km = crossover_length_km()
    print(f"(d) crossover length {crossover_km:.1f} km (X' = {equivalent_reactance(crossover_km):.1f} ohm)")
    for length_km in (LENGTH_KM, SHORT_KM):
        for sections in (1, 10):
            worst = max(pandapower_n1(SCHEDULE_MW, length_km, sections), key=lambda row: row['angle_deg'])
            print(
                f'(e) pandapower AC N-1, {length_km:.0f} km, {sections} section(s) per line: worst angle '
                f'{worst["angle_deg"]:.1f} deg, worst line loading {worst["max_loading_pct"]:.1f} %'
            )


if __name__ == '__main__':
    main()
