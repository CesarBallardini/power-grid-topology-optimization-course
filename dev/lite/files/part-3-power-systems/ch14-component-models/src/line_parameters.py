"""From tower geometry to per-kilometre reactance, capacitance and surge impedance loading (Chapter 14).

A 380 kV, 50 Hz single-circuit line with its three phases in a horizontal row, 10 m apart, fully transposed;
each sub-conductor is 30.6 mm across. For a bundle of n sub-conductors at the corners of a regular polygon of
side d (radius R = d / (2 sin(π/n))), the geometric mean radius is (n ρ R^(n−1))^(1/n), with ρ = e^(−1/4) r for
the inductance and ρ = r for the capacitance. Per phase and per metre,

    L = (μ0 / 2π) ln(GMD / GMR_L),    C = 2π ε0 / ln(GMD / GMR_C),

the surge impedance of the lossless line is Zc = √(L/C) and its surge impedance loading V² / Zc. The results are
compared with pandapower's standard type "490-AL1/64-ST1A 380.0".
"""

import math

import pandapower as pp
import pandapower.std_types as st

F_HZ = 50.0
V_KV = 380.0
PHASE_SPACING_M = 10.0
DIAMETER_MM = 30.6
BUNDLES = {1: 0.0, 2: 0.4, 4: 0.4}  # sub-conductors per phase: spacing between neighbours (m)
PP_TYPE = '490-AL1/64-ST1A 380.0'
MU0_OVER_2PI = 2e-7  # H/m
EPS0 = 8.8541878128e-12  # F/m


def gmd(spacing_m: float = PHASE_SPACING_M) -> float:
    """Geometric mean distance of three phases in a horizontal row: (d · d · 2d)^(1/3)."""
    return (spacing_m * spacing_m * 2 * spacing_m) ** (1 / 3)


def bundle_gmr(rho_m: float, n: int, spacing_m: float) -> float:
    """Geometric mean radius of n sub-conductors of radius rho_m on a regular polygon of side spacing_m."""
    if n == 1:
        return rho_m
    radius = spacing_m / (2 * math.sin(math.pi / n))
    return (n * rho_m * radius ** (n - 1)) ** (1 / n)


def line_parameters(n: int, spacing_m: float, v_kv: float = V_KV) -> dict[str, float]:
    """GMR (m), x (ohm/km), c (nF/km), surge impedance (ohm) and surge impedance loading (MW) of one bundle."""
    r = DIAMETER_MM / 2000
    gmr_l = bundle_gmr(math.exp(-0.25) * r, n, spacing_m)
    gmr_c = bundle_gmr(r, n, spacing_m)
    l_h_per_km = 1e3 * MU0_OVER_2PI * math.log(gmd() / gmr_l)
    c_f_per_km = 1e3 * 2 * math.pi * EPS0 / math.log(gmd() / gmr_c)
    zc = math.sqrt(l_h_per_km / c_f_per_km)
    return {
        'gmr_l_m': gmr_l,
        'gmr_c_m': gmr_c,
        'x_ohm_per_km': 2 * math.pi * F_HZ * l_h_per_km,
        'c_nf_per_km': 1e9 * c_f_per_km,
        'zc_ohm': zc,
        'sil_mw': v_kv**2 / zc,
    }


def all_bundles() -> dict[int, dict[str, float]]:
    """The parameters of the three bundles of the exercise, keyed by sub-conductors per phase."""
    return {n: line_parameters(n, d) for n, d in BUNDLES.items()}


def wave_speed_km_per_s(x_ohm_per_km: float, c_nf_per_km: float) -> float:
    """Propagation speed 1/√(LC) of a lossless line; for an overhead line it is just below the speed of light."""
    return 1 / math.sqrt(x_ohm_per_km / (2 * math.pi * F_HZ) * 1e-9 * c_nf_per_km)


def matching_gmd(x_ohm_per_km: float, c_nf_per_km: float, n: int = 4) -> tuple[float, float]:
    """The phase GMD (m) that gives this x, and the one that gives this c, with the exercise's n-bundle."""
    p = line_parameters(n, BUNDLES[n])
    gmd_x = p['gmr_l_m'] * math.exp(x_ohm_per_km / (2 * math.pi * F_HZ * 1e3 * MU0_OVER_2PI))
    gmd_c = p['gmr_c_m'] * math.exp(1e3 * 2 * math.pi * EPS0 / (1e-9 * c_nf_per_km))
    return gmd_x, gmd_c


def pandapower_type() -> dict:
    """The pandapower standard line type for the 380 kV conductor (per phase, per km)."""
    return st.load_std_type(pp.create_empty_network(), PP_TYPE, 'line')


def main() -> None:
    """Print the geometric mean distance, the parameters of each bundle and pandapower's standard type."""
    print(f'GMD = {gmd():.2f} m; sub-conductor radius {DIAMETER_MM / 2:.1f} mm, e^(-1/4) r = '
          f'{math.exp(-0.25) * DIAMETER_MM / 2:.2f} mm')  # fmt: skip
    print(f'x = {2 * math.pi * F_HZ * 1e3 * MU0_OVER_2PI:.4f} ln(GMD/GMR_L) ohm/km, '
          f'c = {1e12 * 2 * math.pi * EPS0:.2f} / ln(GMD/GMR_C) nF/km')  # fmt: skip
    for n, p in all_bundles().items():
        speed = wave_speed_km_per_s(p['x_ohm_per_km'], p['c_nf_per_km'])
        print(
            f'{n} per phase: GMR_L = {1e3 * p["gmr_l_m"]:.2f} mm, GMR_C = {1e3 * p["gmr_c_m"]:.2f} mm, '
            f'x = {p["x_ohm_per_km"]:.4f} ohm/km, c = {p["c_nf_per_km"]:.2f} nF/km, '
            f'Zc = {p["zc_ohm"]:.0f} ohm, SIL = {p["sil_mw"]:.0f} MW at {V_KV:.0f} kV, wave speed {speed:.0f} km/s'
        )
    t = pandapower_type()
    x, c = t['x_ohm_per_km'], t['c_nf_per_km']
    zc = math.sqrt(x / (2 * math.pi * F_HZ) / (1e-9 * c))
    print(
        f'pandapower "{PP_TYPE}": x = {x} ohm/km, c = {c} nF/km, r = {t["r_ohm_per_km"]} ohm/km, '
        f'max_i = {t["max_i_ka"]} kA; Zc = {zc:.0f} ohm, SIL = {V_KV**2 / zc:.0f} MW, '
        f'wave speed {wave_speed_km_per_s(x, c):.0f} km/s'
    )
    gmd_x, gmd_c = matching_gmd(x, c)
    print(f'  with the 4-bundle, x = {x} needs GMD = {gmd_x:.1f} m and c = {c} needs GMD = {gmd_c:.1f} m')


if __name__ == '__main__':
    main()
