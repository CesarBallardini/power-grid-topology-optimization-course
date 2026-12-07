import numpy as np
import pytest
from trafo_test_data import (
    admittance_on_new_base,
    all_forms,
    base_impedance,
    impedance_on_new_base,
    pandapower_branch,
    series_from_short_circuit,
    shunt_from_open_circuit,
)


def test_series_and_shunt_from_the_tests():
    r, x = series_from_short_circuit(11.5, 600.0, 250.0)
    np.testing.assert_allclose([r, x], [0.0024, 0.114975], atol=5e-7)
    np.testing.assert_allclose(np.hypot(r, x), 0.115)
    g, b = shunt_from_open_circuit(0.25, 120.0, 250.0)
    np.testing.assert_allclose([g, b], [0.00048, 0.002453], atol=5e-7)
    np.testing.assert_allclose(np.hypot(g, b), 0.0025)


def test_bases_round_trip():
    assert base_impedance(220.0, 250.0) == pytest.approx(193.6)
    np.testing.assert_allclose(impedance_on_new_base(impedance_on_new_base(0.1, 250, 100), 100, 250), 0.1)
    np.testing.assert_allclose(admittance_on_new_base(admittance_on_new_base(0.1, 250, 100), 100, 250), 0.1)


@pytest.mark.parametrize(
    ('name', 'quoted', 'half_last_digit'),
    [
        ('r', [0.0024, 0.465, 0.00096], [5e-8, 5e-4, 5e-8]),
        ('x', [0.11497, 22.259, 0.04599], [5e-6, 5e-4, 5e-6]),
        ('g', [0.00048, 2.479e-6, 0.0012], [5e-9, 5e-10, 5e-9]),
        ('b', [0.00245, 12.673e-6, 0.00613], [5e-6, 5e-10, 5e-6]),
    ],
)
def test_all_forms_match_the_solution(name, quoted, half_last_digit):
    """Each value quoted in the solution is the computed one rounded to the digits shown."""
    assert np.all(np.abs(np.array(all_forms()[name]) - quoted) <= half_last_digit)


@pytest.mark.parametrize('model', ['t', 'pi'])
def test_pandapower_branch_holds_the_four_numbers(model):
    forms = all_forms()
    branch = pandapower_branch(model)
    expected = [forms[k][2] for k in ('r', 'x', 'g', 'b')]
    # the pi model stores the numbers as computed; the T model, converted to a pi branch, differs below 1e-3 relative
    rtol = 1e-9 if model == 'pi' else 1e-3
    np.testing.assert_allclose([branch['R'], branch['X'], branch['G'], -branch['B']], expected, rtol=rtol)
    assert branch['B'] < 0  # inductive magnetizing branch: negative susceptance in the pi branch
