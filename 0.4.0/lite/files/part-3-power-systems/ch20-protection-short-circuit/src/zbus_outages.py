"""Fault levels over single-branch outages by rank-one updates of Z_bus (Chapter 20, Exercise 7).

Removing branch i-j of reactance x changes Y_bus by -a a^T / x, with a the incidence column (+1 at i, -1 at j).
Sherman-Morrison then gives the new Z_bus without inverting anything:

    Z' = Z + (Z a)(Z a)^T / (x - a^T Z a),

where a^T Z a is the Thevenin impedance between i and j with the branch in service. The denominator is zero
when the branch is the only path between its ends, ground included: removing it leaves part of the grid without
a source and Y_bus singular. Buses are 0-based in the code and 1-based in the book's text.
"""

from __future__ import annotations

import numpy as np
from fault_levels import FIVE_BUS, Grid, ikss_ka

# Exercise 2's grid plus a radial 15 ohm line from bus 4 (0-based 3) to a new, source-free bus 6 (0-based 5)
RADIAL = Grid(branches=[*FIVE_BUS.branches, (3, 5, 15.0)], sources=dict(FIVE_BUS.sources), n_bus=6)


def outage_update(z: np.ndarray, i: int, j: int, x: float, tol: float = 1e-9) -> tuple[np.ndarray | None, float]:
    """Z_bus after removing branch i-j (reactance x) and the update's denominator x - a^T Z a.

    Returns ``(None, denominator)`` when the denominator is zero to within ``tol * x``: the branch is a bridge
    to a source-free part of the grid and the new Y_bus is singular.
    """
    za = z[:, i] - z[:, j]  # Z a: a has only two non-zeros, so this is a column difference
    den = x - (za[i] - za[j])  # x - a^T Z a
    if abs(den) <= tol * x:
        return None, den
    return z + np.outer(za, za) / den, den


def outage_screen(grid: Grid = RADIAL, un_kv: float = 110.0, c: float = 1.1) -> dict:
    """I''k at every bus for every single-branch outage, by update, checked against a fresh inversion.

    Keys: ``base`` (kA per bus), ``after`` (kA, one row per outage; NaN rows for bridges), ``den`` (ohm per
    outage), ``bridge`` (bool per outage) and ``max_error_ohm`` (largest |Z' - inv(Y')| over all non-bridges).
    """
    z = grid.zbus()
    n_branch = len(grid.branches)
    after = np.full((n_branch, grid.n_bus), np.nan)
    den = np.zeros(n_branch)
    bridge = np.zeros(n_branch, dtype=bool)
    max_error = 0.0
    for k, (i, j, x) in enumerate(grid.branches):
        z_new, den[k] = outage_update(z, i, j, x)
        if z_new is None:
            bridge[k] = True
            continue
        fresh = Grid(
            branches=[b for m, b in enumerate(grid.branches) if m != k], sources=grid.sources, n_bus=grid.n_bus
        ).zbus()
        max_error = max(max_error, float(np.max(np.abs(z_new - fresh))))
        after[k] = ikss_ka(np.diag(z_new), un_kv, c)
    return {
        'base': ikss_ka(np.diag(z), un_kv, c),
        'after': after,
        'den': den,
        'bridge': bridge,
        'max_error_ohm': max_error,
    }


def worst_outage_per_bus(screen: dict) -> list[tuple[int, int, float, float]]:
    """For every bus: (bus, outage that lowers its I''k most, new I''k in kA, change in %). Bridges are skipped."""
    change = 100 * (screen['after'] - screen['base']) / screen['base']
    rows = []
    for bus in range(len(screen['base'])):
        k = int(np.nanargmin(change[:, bus]))
        rows.append((bus, k, float(screen['after'][k, bus]), float(change[k, bus])))
    return rows


def operation_counts(n: int) -> dict[str, int]:
    """Multiply-adds per outage: the full rank-one update, its diagonal alone, and a dense re-inversion (~n^3)."""
    return {'update_full': n * n + n, 'update_diagonal': 2 * n, 'inversion': n**3}


def label(branch: tuple[int, int, float]) -> str:
    """A branch as the book writes it, 1-based: '4-5'."""
    return f'{branch[0] + 1}-{branch[1] + 1}'


def main() -> None:
    """Print the base fault levels, every outage's denominator and fault levels, the worst cases and the counts."""
    s = outage_screen()
    print("base I''k at buses 1-6 (kA):", np.round(s['base'], 2))
    print(f'largest |update - fresh inversion| over all non-bridge outages: {s["max_error_ohm"]:.1e} ohm')
    for k, branch in enumerate(RADIAL.branches):
        text = 'bridge: Y_bus singular' if s['bridge'][k] else np.round(s['after'][k], 2)
        print(f"line {label(branch)} out: denominator {s['den'][k]:9.2e} ohm, I''k (kA): {text}")
    for bus, k, ik, pct in worst_outage_per_bus(s):
        print(f"bus {bus + 1}: worst outage line {label(RADIAL.branches[k])}, I''k {ik:.2f} kA ({pct:+.1f} %)")
    for n in (6, 10_000):
        counts = operation_counts(n)
        ratio = counts['inversion'] / counts['update_full']
        print(f'n = {n}: update {counts["update_full"]:.3g}, diagonal only {counts["update_diagonal"]:.3g},', end=' ')
        print(f'inversion {counts["inversion"]:.3g} multiply-adds (inversion / update = {ratio:.3g})')


if __name__ == '__main__':
    main()
