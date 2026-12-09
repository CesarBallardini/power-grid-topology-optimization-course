import numpy as np
import pytest
from star_delta import (
    G_ARMS,
    G_FOUR,
    I_OUTER,
    branches,
    delta_formula,
    main,
    schur_complement,
    solve_both,
    star_laplacian,
)


def test_star_laplacian_orders_the_centre_last():
    gmat = star_laplacian(G_ARMS)
    np.testing.assert_allclose(gmat, [[2, 0, 0, -2], [0, 3, 0, -3], [0, 0, 5, -5], [-2, -3, -5, 10]])


def test_schur_complement_is_the_triangle_laplacian():
    gred = schur_complement(star_laplacian(G_ARMS), 3)
    np.testing.assert_allclose(gred, [[1.6, -0.6, -1.0], [-0.6, 2.1, -1.5], [-1.0, -1.5, 2.5]])
    np.testing.assert_allclose(gred.sum(axis=1), 0, atol=1e-12)  # again a Laplacian
    np.testing.assert_allclose(gred, gred.T)
    got = branches(gred)
    assert list(got) == [(0, 1), (0, 2), (1, 2)]
    np.testing.assert_allclose(list(got.values()), [0.6, 1.0, 1.5])


@pytest.mark.parametrize('g_arms', [G_ARMS, G_FOUR, np.array([0.7, 1.9, 4.2, 0.3, 2.5])])
def test_schur_complement_matches_the_star_delta_rule(g_arms):
    got = branches(schur_complement(star_laplacian(g_arms), len(g_arms)))
    want = delta_formula(g_arms)
    assert got.keys() == want.keys()
    np.testing.assert_allclose(list(got.values()), list(want.values()))


def test_reduced_and_full_solves_agree_and_back_substitution_recovers_the_centre():
    sol = solve_both(G_ARMS, I_OUTER, ref=2)
    np.testing.assert_allclose(sol['v_reduced'], [0.62, -1 / 75, 0.0], atol=1e-12)
    np.testing.assert_allclose(sol['v_full'][:3], sol['v_reduced'], atol=1e-12)
    assert sol['v_s'] == pytest.approx(0.12)
    assert sol['v_full'][3] == pytest.approx(sol['v_s'])
    v_outer = sol['v_reduced']
    assert sol['v_s'] == pytest.approx(G_ARMS @ v_outer / G_ARMS.sum())


def test_four_arm_star_becomes_a_complete_graph():
    got = branches(schur_complement(star_laplacian(G_FOUR), 4))
    assert len(got) == 6
    np.testing.assert_allclose(list(got.values()), [0.2, 0.3, 0.4, 0.6, 0.8, 1.2])


@pytest.mark.parametrize('n', range(2, 9))
def test_an_n_arm_star_gives_n_choose_2_branches(n):
    assert len(branches(schur_complement(star_laplacian(np.ones(n)), n))) == n * (n - 1) // 2


def test_main_prints_the_quoted_numbers(capsys):
    main()
    out = capsys.readouterr().out
    for text in ('g_ab = 0.6000 S', 'g_bc = 1.5000 S', 'v_s by back-substitution: 0.1200 V', '4 branches become 6'):
        assert text in out
