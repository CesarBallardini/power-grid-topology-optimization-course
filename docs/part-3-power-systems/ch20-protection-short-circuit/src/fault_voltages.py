"""What the relays see: bus voltages and branch currents during a fault, before and after a split (Exercise 9).

With no load current before the fault, every bus is at the prefault voltage V_pre = c Un / sqrt(3), and a bolted
three-phase fault at bus k injects -I''k there. Superposition gives every bus voltage from column k of Z_bus,

    V_i = V_pre (1 - Z_ik / Z_kk),

so the retained voltage is the fraction 1 - Z_ik / Z_kk. Each branch carries (V_i - V_j) / x_ij and each source
(V_pre - V_i) / x_source. Impedances in ohm, voltages in kV, currents in kA; buses 0-based in the code.
"""

from __future__ import annotations

import numpy as np
from fault_levels import FIVE_BUS, Grid, ikss_ka


def retained_voltages(grid: Grid, k: int) -> np.ndarray:
    """Every bus voltage during a bolted fault at bus ``k``, as a fraction of the prefault voltage."""
    z = grid.zbus()
    return 1 - z[:, k] / z[k, k]


def contributions(grid: Grid, k: int, un_kv: float, c: float = 1.1) -> dict:
    """I''k at ``k``, retained voltages, branch currents i -> j and source currents into their buses (kA)."""
    v_pre = c * un_kv / np.sqrt(3)
    r = retained_voltages(grid, k)
    v = v_pre * r
    branch = np.array([(v[i] - v[j]) / x for i, j, x in grid.branches])
    source = {bus: (v_pre - v[bus]) / x for bus, x in grid.sources.items()}
    return {'ik_ka': ikss_ka(grid.zbus()[k, k], un_kv, c), 'retained': r, 'branch_ka': branch, 'source_ka': source}


def into_bus(grid: Grid, result: dict, k: int) -> float:
    """Sum of the branch and source currents flowing into bus ``k`` (kA): equals I''k at a faulted bus."""
    total = result['source_ka'].get(k, 0.0)
    for (i, j, _), ib in zip(grid.branches, result['branch_ka'], strict=True):
        total += ib if j == k else -ib if i == k else 0.0
    return total


def split_case(grid: Grid = FIVE_BUS, bus: int = 2, moved: list[int] | None = None) -> Grid:
    """Exercise 2's split: branches 3-4 and 1-3 (indices 2 and 5) move from bus 3 to a new node 6."""
    return grid.split(bus, [2, 5] if moved is None else moved)


def label(branch: tuple[int, int, float]) -> str:
    """A branch as the book writes it, 1-based: '1-3'."""
    return f'{branch[0] + 1}-{branch[1] + 1}'


def report(grid: Grid, k: int, un_kv: float = 110.0, title: str = '') -> dict:
    """Print the fault at bus ``k`` of ``grid``: I''k, retained voltages, branch and source currents."""
    res = contributions(grid, k, un_kv)
    print(f"{title}: I''k at bus {k + 1} = {res['ik_ka']:.2f} kA, sum into the bus {into_bus(grid, res, k):.2f} kA")
    print('  retained voltage at buses 1..n:', np.round(res['retained'], 2))
    print(
        '  branch currents (kA):',
        ', '.join(f'{label(b)} {i:.2f}' for b, i in zip(grid.branches, res['branch_ka'], strict=True)),
    )
    print('  source currents (kA):', ', '.join(f'bus {bus + 1} {i:.2f}' for bus, i in res['source_ka'].items()))
    low = np.flatnonzero(res['retained'] < 0.5)
    print('  buses below 50 % retained voltage:', [int(b) + 1 for b in low])
    return res


def main() -> None:
    """Exercise 9: the fault at bus 3 before the split and on the half of bus 3 that keeps branch 2-3."""
    report(FIVE_BUS, 2, title='base grid')
    report(split_case(), 2, title='bus 3 split (branches 3-4 and 1-3 on the new node 6)')


if __name__ == '__main__':
    main()
