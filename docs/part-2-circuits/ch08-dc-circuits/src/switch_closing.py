"""Thévenin equivalent across an open switch, and the currents after it closes (Chapter 8, Exercise 7).

A ground node 0 and nodes 1–4 joined by six conductances; 6 A enter at node 1, 2 A and 3 A leave at nodes 2 and
4 and ground absorbs the remaining 1 A. A switch of resistance r = 0.5 Ω between nodes 2 and 3 is open.

Seen from the switch, the network is a source V_oc = v_a − v_b (the open-case voltage across it) behind
R_th (the voltage v_a − v_b of a test solve with +1 A at a and −1 A at b). Closing the switch makes
I = V_oc / (R_th + r) flow from a to b through it, which is the same as withdrawing I at a and injecting it at b,
so by superposition every branch current becomes i_closed = i_open − I · i_test.
"""

import numpy as np
from nodal import nodal_solve

# the network: branch k runs from SW_FR[k] to SW_TO[k]; SW_INJ lists the ground's share (−1 A) too
SW_FR = [0, 1, 1, 2, 3, 0]
SW_TO = [1, 2, 3, 4, 4, 4]
SW_G = [5.0, 2.0, 4.0, 3.0, 1.0, 2.0]
SW_INJ = [-1.0, 6.0, -2.0, 0.0, -3.0]
SW_N = 5
SWITCH_A, SWITCH_B, SWITCH_R = 2, 3, 0.5


# --8<-- [start:thevenin_across]
def thevenin_across(fr, to, g, inj, n: int, a: int, b: int) -> dict[str, np.ndarray | float]:
    """Thévenin equivalent between nodes a and b, neither of them ground, from two linear solves.

    The open solve gives the voltages and branch currents with the switch open and V_oc = v_a − v_b; the test
    solve (+1 A at a, −1 A at b, no other source) gives R_th = v_a − v_b and the branch currents per ampere
    sent from a to b through the network.
    """
    v_open, i_open = nodal_solve(fr, to, g, inj, n)
    test = np.zeros(n)
    test[a], test[b] = 1.0, -1.0
    v_test, i_test = nodal_solve(fr, to, g, test, n)
    return {
        'v_open': v_open,
        'i_open': i_open,
        'voc': float(v_open[a] - v_open[b]),
        'rth': float(v_test[a] - v_test[b]),
        'i_test': i_test,
    }


def closing_current(voc: float, rth: float, r: float) -> float:
    """Current through a switch of resistance r once it closes, positive from a to b: I = V_oc / (R_th + r)."""
    return voc / (rth + r)


def predicted_after_closing(i_open: np.ndarray, i_test: np.ndarray, i_switch: float) -> np.ndarray:
    """Branch currents after closing, by superposition: i_open − I · i_test (withdraw I at a, inject it at b)."""
    return i_open - i_switch * i_test


# --8<-- [end:thevenin_across]


def closed_solve(r: float = SWITCH_R) -> tuple[np.ndarray, np.ndarray]:
    """Node voltages and branch currents with the switch closed: the six branches plus (a, b) of conductance 1/r."""
    return nodal_solve([*SW_FR, SWITCH_A], [*SW_TO, SWITCH_B], [*SW_G, 1 / r], SW_INJ, SW_N)


def exercise() -> dict[str, np.ndarray | float]:
    """Every number of the solution: Thévenin pair, switch current, closed and predicted branch currents."""
    th = thevenin_across(SW_FR, SW_TO, SW_G, SW_INJ, SW_N, SWITCH_A, SWITCH_B)
    i_switch = closing_current(th['voc'], th['rth'], SWITCH_R)
    v_closed, i_closed = closed_solve()
    return {
        **th,
        'i_switch': i_switch,
        'v_closed': v_closed,
        'i_closed': i_closed,
        'i_pred': predicted_after_closing(th['i_open'], th['i_test'], i_switch),
        'i_ideal': closing_current(th['voc'], th['rth'], 0.0),
    }


def main() -> None:
    """Print the numbers quoted in the solution of Exercise 7."""
    np.set_printoptions(suppress=True)
    s = exercise()
    print('(a) open-switch voltages v0..v4 =', np.round(s['v_open'], 4), 'V')
    print('    open-switch branch currents =', np.round(s['i_open'], 4), 'A')
    print(f'    V_oc = v2 - v3 = {s["voc"]:.4f} V, R_th = {s["rth"]:.4f} ohm')
    print('    test-solve branch currents (per A from 2 to 3) =', np.round(s['i_test'], 4))
    print(
        f'(b) predicted switch current I = {s["i_switch"]:.4f} A (positive from 2 to 3), '
        f'that is {-s["i_switch"]:.4f} A from node 3 to node 2; closed solve {s["i_closed"][-1]:.4f} A'
    )
    print('(c) predicted branch currents =', np.round(s['i_pred'], 4), 'A')
    print('    closed-solve branch currents =', np.round(s['i_closed'][:-1], 4), 'A')
    print(f'    max |predicted - closed| = {np.max(np.abs(s["i_pred"] - s["i_closed"][:-1])):.1e} A')
    print(f'(d) ideal coupler (r = 0): I = {s["i_ideal"]:.4f} A, that is {-s["i_ideal"]:.4f} A from node 3 to node 2')


if __name__ == '__main__':
    main()
