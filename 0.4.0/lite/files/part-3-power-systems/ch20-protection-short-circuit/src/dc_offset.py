"""The DC offset of a fault current (Chapter 20, Lab Part A step 2): an R-L circuit switched onto a sine.

A bolted fault closes the source v(t) = Vm sin(ωt + α) onto the grid's impedance R + jX, X = ωL, with no current
before the fault. The current is the steady-state sine plus a decaying DC term that makes it start from zero:

    i(t) = (Vm / |Z|) [sin(ωt + α − φ) − sin(α − φ) e^(−t/τ)],   φ = arctan(X / R),   τ = L / R = X / (ωR).

Closing at a voltage zero (α = 0) gives the highest first peak, closing at α = φ no offset at all. The peak i_p,
divided by the peak √2 I''k of the steady-state current, is the peak factor κ; IEC 60909 approximates it by
κ = 1.02 + 0.98 e^(−3R/X). The values are those of the chapter's coupled station (Z_k = 13.41 ohm at 220 kV,
c = 1.1) with R/X = 0.1, as the lab's external grids; currents in A, times in s.
"""

import numpy as np

UN_KV, C, F_HZ = 220.0, 1.1, 50.0
X_OHM, RX = 13.41, 0.1  # the coupled station's Z_k from the worked example, and R / X


def source_peak_v(un_kv: float = UN_KV, c: float = C) -> float:
    """Peak of the equivalent phase source, √2 c Un / √3, in V."""
    return np.sqrt(2) * c * un_kv * 1e3 / np.sqrt(3)


def fault_current(
    t_s: np.ndarray, vm_v: float, r_ohm: float, x_ohm: float, alpha_deg: float = 0.0, f_hz: float = F_HZ
) -> np.ndarray:
    """Current of v = Vm sin(ωt + α) switched onto R + jX at t = 0 with zero initial current, in A."""
    w = 2 * np.pi * f_hz
    z = np.hypot(r_ohm, x_ohm)
    phi = np.arctan2(x_ohm, r_ohm)
    alpha = np.radians(alpha_deg)
    tau_s = x_ohm / (w * r_ohm)
    t_s = np.asarray(t_s, dtype=float)
    return vm_v / z * (np.sin(w * t_s + alpha - phi) - np.sin(alpha - phi) * np.exp(-t_s / tau_s))


def peak_current(
    vm_v: float, r_ohm: float, x_ohm: float, alpha_deg: float = 0.0, f_hz: float = F_HZ, cycles: float = 3.0
) -> float:
    """Largest |i(t)| over the first ``cycles`` periods, from the closed form sampled every 1/2000 period (A)."""
    t_s = np.linspace(0.0, cycles / f_hz, int(2000 * cycles) + 1)
    i = fault_current(t_s, vm_v, r_ohm, x_ohm, alpha_deg, f_hz)
    # refine around the sampled maximum: a parabola through the three neighbouring samples
    k = int(np.clip(np.argmax(np.abs(i)), 1, len(i) - 2))
    y0, y1, y2 = np.abs(i[k - 1 : k + 2])
    return float(y1 + (y2 - y0) ** 2 / (8 * (2 * y1 - y0 - y2))) if 2 * y1 - y0 - y2 > 0 else float(y1)


def peak_factor(r_over_x: float, alpha_deg: float = 0.0) -> float:
    """κ = i_p / (√2 I''k): the first peak over the steady-state peak, closing at ``alpha_deg``."""
    return peak_current(np.hypot(r_over_x, 1.0), r_over_x, 1.0, alpha_deg)  # Vm = |Z|: a steady peak of 1


def kappa_iec(r_over_x: float) -> float:
    """IEC 60909's approximation κ = 1.02 + 0.98 e^(−3 R/X)."""
    return 1.02 + 0.98 * np.exp(-3 * r_over_x)


def station() -> dict[str, float]:
    """The coupled station's fault: Vm, R, L, τ, φ, I''k, and the peak current closing at 0° and at φ."""
    vm = source_peak_v()
    r = RX * X_OHM
    z = np.hypot(r, X_OHM)
    phi_deg = np.degrees(np.arctan2(X_OHM, r))
    return {
        'vm_v': vm,
        'r_ohm': r,
        'l_h': X_OHM / (2 * np.pi * F_HZ),
        'tau_s': X_OHM / (2 * np.pi * F_HZ * r),
        'phi_deg': phi_deg,
        'ik_ka': vm / np.sqrt(2) / z / 1e3,
        'ip_ka': peak_current(vm, r, X_OHM) / 1e3,
        'ip_no_offset_ka': peak_current(vm, r, X_OHM, phi_deg) / 1e3,
        'kappa': peak_factor(RX),
        'kappa_iec': kappa_iec(RX),
    }


def main() -> None:
    """Print the station's fault current peak and κ against IEC's formula for several R/X."""
    s = station()
    print(
        f'Vm = {s["vm_v"] / 1e3:.2f} kV, R = {s["r_ohm"]:.3f} ohm, L = {s["l_h"] * 1e3:.2f} mH, '
        f'tau = {s["tau_s"] * 1e3:.1f} ms, phi = {s["phi_deg"]:.2f} deg'
    )
    print(
        f"I''k = {s['ik_ka']:.2f} kA; closing at 0 deg: i_p = {s['ip_ka']:.2f} kA, kappa = {s['kappa']:.3f} "
        f'(IEC {s["kappa_iec"]:.3f}); closing at phi: i_p = {s["ip_no_offset_ka"]:.2f} kA'
    )
    for rx in (0.05, 0.1, 0.2, 0.3, 0.5):
        print(f'R/X = {rx:4.2f}: kappa = {peak_factor(rx):.3f}, IEC {kappa_iec(rx):.3f}')


if __name__ == '__main__':
    main()
