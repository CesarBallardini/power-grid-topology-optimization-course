"""Eliminating the centre of a star is a Schur complement: the star-delta transformation (Chapter 2, Exercise 7).

A star joins n outer nodes to an internal node s by conductances g₁ … gₙ. With the nodes ordered
(outer nodes | s), its Laplacian is partitioned into blocks G_kk, G_ks, G_sk, G_ss, and eliminating s
leaves the Schur complement

    G_red = G_kk − G_ks G_ss⁻¹ G_sk = diag(g) − g gᵀ / Σg,

the Laplacian of a complete graph whose branch (i, j) has conductance gᵢ gⱼ / Σg. The eliminated
voltage comes back from the row of s: v_s = (i_s − G_sk v_k) / G_ss = (i_s + Σ gᵢ vᵢ) / Σg.
"""

import numpy as np
from laplacian import incidence, laplacian, nodal_voltages

G_ARMS = np.array([2.0, 3.0, 5.0])  # conductances of the arms a-s, b-s, c-s in S
I_OUTER = np.array([1.0, -0.4, -0.6])  # injections at a, b, c in A (none at s)
G_FOUR = np.array([1.0, 2.0, 3.0, 4.0])  # the four-arm star of part (d), in S


def star_laplacian(g_arms: np.ndarray) -> np.ndarray:
    """Laplacian of a star, nodes ordered (outer nodes 0 … n−1 | centre n); arm k runs from node k to the centre."""
    n = len(g_arms)
    a = incidence(np.arange(n), np.full(n, n), n + 1)
    return laplacian(a, g_arms)


def schur_complement(gmat: np.ndarray, n_keep: int) -> np.ndarray:
    """G_kk − G_ks G_ss⁻¹ G_sk, eliminating every node from index n_keep on."""
    gkk, gks = gmat[:n_keep, :n_keep], gmat[:n_keep, n_keep:]
    gsk, gss = gmat[n_keep:, :n_keep], gmat[n_keep:, n_keep:]
    return gkk - gks @ np.linalg.solve(gss, gsk)


def branches(gmat: np.ndarray, tol: float = 1e-12) -> dict[tuple[int, int], float]:
    """Branch conductances read off a Laplacian: g_ij = −G_ij for every pair i < j with a non-zero entry."""
    n = len(gmat)
    return {(i, j): -gmat[i, j] for i in range(n) for j in range(i + 1, n) if abs(gmat[i, j]) > tol}


def delta_formula(g_arms: np.ndarray) -> dict[tuple[int, int], float]:
    """The star-delta rule g_ij = gᵢ gⱼ / Σg for every pair of outer nodes."""
    n, total = len(g_arms), g_arms.sum()
    return {(i, j): g_arms[i] * g_arms[j] / total for i in range(n) for j in range(i + 1, n)}


def solve_both(g_arms: np.ndarray, i_outer: np.ndarray, ref: int) -> dict[str, np.ndarray | float]:
    """Node voltages from the reduced (delta) system and from the full star system, both with node ref at 0 V.

    The full solve keeps the centre as an unknown; the reduced one eliminates it first and recovers it by
    back-substitution from its own row, v_s = (i_s − G_sk v_k) / G_ss with i_s = 0.
    """
    n = len(g_arms)
    gfull = star_laplacian(g_arms)
    v_full = nodal_voltages(gfull, np.append(i_outer, 0.0), ground=ref)
    v_red = nodal_voltages(schur_complement(gfull, n), i_outer, ground=ref)
    v_s = float(-gfull[n, :n] @ v_red / gfull[n, n])
    return {'v_full': v_full, 'v_reduced': v_red, 'v_s': v_s}


def main() -> None:
    """Print every number quoted in the solution of Exercise 7."""
    np.set_printoptions(precision=4, suppress=True)
    names = 'abc'
    gfull = star_laplacian(G_ARMS)
    print('(a) star Laplacian, nodes (a, b, c | s):')
    print(gfull)
    gred = schur_complement(gfull, 3)
    print('    Schur complement G_kk - G_ks G_ss^-1 G_sk:')
    print(gred)
    print(f'(b) largest row sum of the reduced matrix: {np.abs(gred.sum(axis=1)).max():.1e}')
    for (i, j), gij in branches(gred).items():
        print(f'    g_{names[i]}{names[j]} = {gij:.4f} S, formula {delta_formula(G_ARMS)[(i, j)]:.4f} S')
    sol = solve_both(G_ARMS, I_OUTER, ref=2)
    print('(c) reduced 2x2 solve, v_a v_b v_c:', sol['v_reduced'])
    print('    full 3x3 solve, v_a v_b v_c v_s:', sol['v_full'])
    print(f'    max difference: {np.abs(sol["v_full"][:3] - sol["v_reduced"]).max():.1e} V')
    print(f'    v_s by back-substitution: {sol["v_s"]:.4f} V')
    g4 = branches(schur_complement(star_laplacian(G_FOUR), 4))
    print(f'(d) four-arm star: {len(G_FOUR)} branches become {len(g4)}')
    for (i, j), gij in g4.items():
        print(f'    g_{i + 1}{j + 1} = {gij:.4f} S')
    counts = {n: len(branches(schur_complement(star_laplacian(np.ones(n)), n))) for n in range(2, 9)}
    print('    arms -> branches of the equivalent, n = 2 ... 8:', counts)


if __name__ == '__main__':
    main()
