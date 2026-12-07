"""Reactive power limits of PV buses with automatic PV->PQ switching (Chapter 15, Exercise 7).

The Newton-Raphson of ``nr_power_flow`` treats a PV bus as able to produce any reactive power. Here an outer loop
checks, after each converged solution, the reactive output of every PV bus against its generator's limits (the
``QMAX`` and ``QMIN`` columns of the generator table, in Mvar); a bus out of range becomes a PQ bus with its output
fixed at the limit, and Newton-Raphson runs again from the last solution, until no PV bus is out of range. A bus
switched to PQ is not switched back, as in MATPOWER's ``pf.enforce_q_lims``.
"""

import numpy as np
import pandapower as pp
from ac_jacobian import injections
from nr_power_flow import (
    CASE5,
    PQ,
    PV,
    flat_start,
    make_ybus,
    newton_pf,
    pandapower_net,
    scaled_loads,
    solve,
    specified,
)
from scipy.optimize import brentq

QMAX, QMIN = 3, 4  # generator table columns (Mvar)
QD = 3  # bus table column of the reactive load (Mvar)


def with_q_limits(ppc: dict, bus: int, qmax_mvar: float, qmin_mvar: float = -300.0) -> dict:
    """A copy of the case where the generators at ``bus`` (1-based) have the reactive limits given, in Mvar."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ppc.items()}
    rows = out['gen'][:, 0] == bus
    out['gen'][rows, QMAX] = qmax_mvar
    out['gen'][rows, QMIN] = qmin_mvar
    return out


def generator_q(ppc: dict, theta: np.ndarray, vm: np.ndarray) -> np.ndarray:
    """Reactive power produced at each bus (Mvar): the computed injection plus the bus's own reactive load."""
    s = injections(theta, vm, make_ybus(ppc))
    return s.imag * ppc['baseMVA'] + ppc['bus'][:, QD]


def bus_q_limits(ppc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Sum of the reactive limits (Mvar) of the in-service generators at each bus; zero where there is none."""
    n = len(ppc['bus'])
    gen = ppc['gen'][ppc['gen'][:, 7] > 0]
    rows = gen[:, 0].astype(int) - 1
    qmax, qmin = np.zeros(n), np.zeros(n)
    np.add.at(qmax, rows, gen[:, QMAX])
    np.add.at(qmin, rows, gen[:, QMIN])
    return qmax, qmin


def solve_q_limited(ppc: dict, max_outer: int = 10, **kwargs) -> tuple[np.ndarray, np.ndarray, bool, dict[int, float]]:
    """Newton-Raphson with reactive limits: angles, magnitudes, a converged flag and the switched buses.

    The last item maps each bus switched to PQ (1-based) to the limit it was fixed at, in Mvar. ``kwargs`` go to
    ``nr_power_flow.newton_pf``.
    """
    types, p, q, _ = specified(ppc)
    ybus, base, qd = make_ybus(ppc), ppc['baseMVA'], ppc['bus'][:, QD]
    qmax, qmin = bus_q_limits(ppc)
    theta, vm = flat_start(ppc)
    switched: dict[int, float] = {}
    for _ in range(max_outer):
        theta, vm, _hist, ok = newton_pf(ybus, types, p, q, theta, vm, **kwargs)
        if not ok:
            return theta, vm, False, switched
        qg = generator_q(ppc, theta, vm)
        pv = np.flatnonzero(types == PV)
        out_of_range = [(i, qmax[i]) for i in pv if qg[i] > qmax[i]] + [(i, qmin[i]) for i in pv if qg[i] < qmin[i]]
        if not out_of_range:
            return theta, vm, True, switched
        for i, limit in out_of_range:
            types[i] = PQ
            q[i] = (limit - qd[i]) / base
            switched[int(i) + 1] = float(limit)
    return theta, vm, False, switched


def limit_multiple(ppc: dict, bus: int, qmax_mvar: float) -> float:
    """The load multiple at which the unlimited generator at ``bus`` produces exactly ``qmax_mvar``."""

    def excess(factor: float) -> float:
        theta, vm, _, _ = solve(scaled_loads(ppc, factor))
        return generator_q(ppc, theta, vm)[bus - 1] - qmax_mvar

    return brentq(excess, 0.5, 3.0, xtol=1e-6)


def max_loading_q_limited(ppc: dict, step: float = 0.05, limit: float = 10.0) -> float:
    """The largest load multiple (in steps of ``step``) for which the Q-limited power flow converges."""
    factor = 1.0
    while factor + step <= limit and solve_q_limited(scaled_loads(ppc, round(factor + step, 10)))[2]:
        factor = round(factor + step, 10)
    return factor


def pandapower_q_limited(ppc: dict) -> np.ndarray:
    """Voltage magnitudes (pu) of ``pandapower.runpp(enforce_q_lims=True)`` with the case's generator limits."""
    net = pandapower_net(ppc)
    for g in ppc['gen'][ppc['gen'][:, 7] > 0]:
        rows = net.gen.bus == int(g[0]) - 1
        net.gen.loc[rows, 'max_q_mvar'] = g[QMAX]
        net.gen.loc[rows, 'min_q_mvar'] = g[QMIN]
    pp.runpp(net, enforce_q_lims=True, tolerance_mva=1e-10, init='flat', numba=False)
    return net.res_bus.vm_pu.to_numpy()


def main() -> None:
    """Print every number quoted in the solution of Exercise 7."""
    case = with_q_limits(CASE5, 2, 40.0)
    theta, vm, _, ok = solve(case)
    print(f'Nominal load: Q_G2 = {generator_q(case, theta, vm)[1]:.1f} Mvar (no limit), converged {ok}')
    print(f'(a) Q_G2 reaches 40 Mvar at a load multiple of {limit_multiple(case, 2, 40.0):.3f}')
    doubled = scaled_loads(case, 2.0)
    th_free, vm_free, _, _ = solve(doubled)
    th_lim, vm_lim, ok_lim, switched = solve_q_limited(doubled)
    print(f'(b) loads x 2: Q_G2 without the limit {generator_q(doubled, th_free, vm_free)[1]:.1f} Mvar;')
    print(f'    with the limit converged {ok_lim}, switched to PQ (bus: Mvar) {switched}')
    for name, v in (('without the limit:', vm_free), ('with the limit:   ', vm_lim)):
        print(f'    |V| {name}', np.round(v, 3), f' lowest {v.min():.3f} at bus {v.argmin() + 1}')
    print(f'(c) largest load multiple with the limit: {max_loading_q_limited(case):.2f}')
    vm_pp = pandapower_q_limited(doubled)
    print('(d) pandapower enforce_q_lims |V|:', np.round(vm_pp, 3), f' max |dV| = {np.abs(vm_pp - vm_lim).max():.1e}')


if __name__ == '__main__':
    main()
