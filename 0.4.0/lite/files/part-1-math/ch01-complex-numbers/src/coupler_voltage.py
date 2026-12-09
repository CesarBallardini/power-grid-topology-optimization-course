"""The voltage across an open bus coupler after a busbar split, as a difference of phasors (Chapter 1, Exercise 6).

The two halves of a 400 kV substation sit at V1 = 1.02∠0° pu and V2 = 0.97∠−18° pu, phase to neutral, on the base
400/√3 kV. The open coupler between them sees v1(t) − v2(t), a sinusoid of the same frequency whose phasor is
V1 − V2. Phasor magnitudes are RMS values: v(t) = √2 |V| cos(ω t + θ). For equal magnitudes of 1 pu,
|V1 − V2| = |1 − exp(−j Δθ)| = 2 sin(Δθ/2), close to Δθ in radians for small angles. ToOp flags an angle
difference above ``critical_va_diff_degree = 20``. ``python coupler_voltage.py`` prints every number the solution
quotes.
"""

import cmath
import math

import numpy as np
from complex_plane import polar_deg

V_LL_KV = 400.0  # line-to-line nominal voltage of the substation, kV
BASE_KV = V_LL_KV / math.sqrt(3)  # phase-to-neutral voltage base, kV
V1 = cmath.rect(1.02, 0.0)  # pu, first busbar half
V2 = cmath.rect(0.97, math.radians(-18.0))  # pu, second busbar half
F_HZ = 50.0
ANGLES_DEG = (10, 20, 30, 60)  # Δθ of part (c)
LIMIT_DEG = 20.0  # ToOp's critical_va_diff_degree


def coupler_phasor(v1: complex, v2: complex) -> complex:
    """Phasor of the voltage across the open coupler, V1 − V2 (both sinusoids share one frequency)."""
    return v1 - v2


def sampled_rms_difference(v1: complex, v2: complex, f_hz: float = F_HZ, samples: int = 1000) -> float:
    """RMS of v1(t) − v2(t) sampled at ``samples`` equally spaced instants over one period.

    Each waveform is v(t) = √2 |V| cos(2π f t + arg V); the RMS is the square root of the mean of the squared
    difference. Equally spaced samples over a whole period give the exact RMS of a sinusoid.
    """
    t = np.arange(samples) / (samples * f_hz)
    omega = 2 * math.pi * f_hz
    w1 = math.sqrt(2) * abs(v1) * np.cos(omega * t + cmath.phase(v1))
    w2 = math.sqrt(2) * abs(v2) * np.cos(omega * t + cmath.phase(v2))
    return float(np.sqrt(np.mean((w1 - w2) ** 2)))


def equal_magnitude_gap(dtheta_deg: float) -> float:
    """|V1 − V2| in pu for |V1| = |V2| = 1 pu and an angle difference Δθ: 2 sin(Δθ/2)."""
    return 2 * math.sin(math.radians(dtheta_deg) / 2)


def gap_angle_deg(gap_pu: float) -> float:
    """The angle difference at which two 1 pu voltages differ by ``gap_pu``: 2 asin(gap/2), in degrees."""
    return math.degrees(2 * math.asin(gap_pu / 2))


def gap_table(angles_deg: tuple[float, ...] = ANGLES_DEG) -> list[tuple[float, float, float, float]]:
    """Rows (Δθ in degrees, 2 sin(Δθ/2), |1 − exp(−j Δθ)|, Δθ in radians) for part (c)."""
    return [
        (
            a,
            equal_magnitude_gap(a),
            abs(coupler_phasor(1, cmath.rect(1, -math.radians(a)))),
            math.radians(a),
        )
        for a in angles_deg
    ]


def main() -> None:
    """Print the numbers quoted in the solution of Exercise 6."""
    d = coupler_phasor(V1, V2)
    mod, arg = polar_deg(d)
    print(f'(a) V2 = {V2:.5f} pu   V1 - V2 = {d:.5f} pu = {mod:.4f} at {arg:.2f} deg')
    print(f'    base {BASE_KV:.2f} kV: |V1 - V2| = {mod * BASE_KV:.2f} kV phase to neutral')
    rms = sampled_rms_difference(V1, V2)
    print(f'(b) RMS of the sampled v1(t) - v2(t), 1000 samples over 20 ms: {rms:.4f} pu')
    print(f'    equal to |V1 - V2| of (a) within 1e-12 pu: {abs(rms - mod) < 1e-12}')
    print('(c) dtheta  2 sin(dtheta/2)  |1 - exp(-j dtheta)|  dtheta in rad')
    for a, gap, direct, rad in gap_table():
        print(f'    {a:4.0f}    {gap:.4f}           {direct:.4f}                {rad:.4f}')
    print(f'    |V1 - V2| = 1 pu (the phase voltage) at dtheta = {gap_angle_deg(1.0):.2f} deg')
    gap = equal_magnitude_gap(LIMIT_DEG)
    print(
        f'(d) at {LIMIT_DEG:.0f} deg: {gap:.4f} pu = {gap * BASE_KV:.1f} kV phase to neutral, '
        f'{gap * V_LL_KV:.1f} kV line to line'
    )


if __name__ == '__main__':
    main()
