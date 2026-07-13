"""Validation against numbers explicitly published in the papers.

The k=4 worked example in Section 2 of Jolliffe & Primo (2008) gives
exact statistics for two observed count vectors, which we reproduce
here as a numerical regression test of the whole pipeline (contrasts,
Gram-Schmidt, chi2_decompose).
"""
import numpy as np
import pytest

from jolliffe_primo import (
    ContrastSet,
    FlatnessTest,
    check_contrast,
    chi2_decompose,
    is_contrast,
)
from jolliffe_primo.contrasts import (
    ends_contrast,
    linear_contrast,
    u_shape_contrast,
    v_shape_contrast,
    wave_contrast,
)


def test_linear_contrast_k4():
    # Section 2: proportional to (-3,-1,1,3), normalised to unit norm here.
    v = linear_contrast(4)
    direction = np.array([-3.0, -1.0, 1.0, 3.0])
    expected = direction / np.linalg.norm(direction)
    np.testing.assert_allclose(v, expected)
    assert is_contrast(v)


def test_ends_contrast_k4():
    # Section 2: proportional to (-1, 1, 1, -1) up to sign, unit norm here.
    v = ends_contrast(4)
    assert abs(abs(v[0]) - abs(v[1])) < 1e-12
    assert np.isclose(v[0], -v[1]) or np.isclose(v[0], v[1])
    np.testing.assert_allclose(np.abs(v), [0.5, 0.5, 0.5, 0.5])
    assert is_contrast(v)


@pytest.mark.parametrize("k", [4, 5, 8, 15, 16, 51])
@pytest.mark.parametrize(
    "builder", [linear_contrast, ends_contrast, v_shape_contrast, u_shape_contrast]
)
def test_builtin_contrasts_are_valid_contrasts(builder, k):
    if builder is ends_contrast and k < 3:
        pytest.skip("ends_contrast requires k >= 3")
    v = builder(k)
    check = check_contrast(v)
    assert check.zero_sum, f"sum={check.sum}"
    assert check.unit_norm, f"norm={check.norm}"
    assert check.is_valid
    assert bool(check) is True


@pytest.mark.parametrize("k", [4, 8, 16])
def test_wave_contrast_is_valid_contrast(k):
    assert is_contrast(wave_contrast(k))


def test_check_contrast_detects_violations():
    # sums to zero but norm != 1
    not_unit_norm = check_contrast([1.0, -1.0, 0.0])
    assert not_unit_norm.zero_sum
    assert not not_unit_norm.unit_norm
    assert not not_unit_norm.is_valid
    assert bool(not_unit_norm) is False

    # unit norm but sum != 0
    not_zero_sum = check_contrast([1.0, 0.0, 0.0])
    assert not not_zero_sum.zero_sum
    assert not_zero_sum.unit_norm
    assert not not_zero_sum.is_valid

    assert is_contrast([1 / np.sqrt(2), -1 / np.sqrt(2)])


@pytest.mark.parametrize(
    "counts, expected_T, expected_u1sq, expected_u2sq, expected_u3sq",
    [
        # Section 2, first example: clear trend/bias
        ([15, 22, 28, 35], 8.72, 8.712, 0.0, 0.008),
        # Section 2, second example: underdispersion
        ([31, 18, 19, 32], 6.80, 0.032, 6.76, 0.008),
    ],
)
def test_worked_example_k4(counts, expected_T, expected_u1sq, expected_u2sq, expected_u3sq):
    test = FlatnessTest(k=4, shapes=("linear", "ends"))
    result = test.fit(np.asarray(counts, dtype=float))

    assert result.T == pytest.approx(expected_T, abs=5e-3)
    assert result.components["linear"].statistic == pytest.approx(expected_u1sq, abs=5e-3)
    assert result.components["ends"].statistic == pytest.approx(expected_u2sq, abs=5e-3)
    # third (residual) component, k-1-2 = 1 df
    assert result.residual.statistic == pytest.approx(expected_u3sq, abs=5e-3)
    # decomposition must sum exactly back to T
    total = (
        result.components["linear"].statistic
        + result.components["ends"].statistic
        + result.residual.statistic
    )
    assert total == pytest.approx(result.T, rel=1e-10)


def test_v_shape_orthogonal_to_linear():
    k = 16
    cs = ContrastSet(["linear", "v_shape"], k)
    # rows of L must be orthonormal
    gram = cs.L @ cs.L.T
    np.testing.assert_allclose(gram, np.eye(2), atol=1e-10)


def test_ends_and_v_shape_not_mutually_orthogonal_but_each_orthogonal_to_linear():
    k = 16
    ends = ends_contrast(k) / np.linalg.norm(ends_contrast(k))
    v = v_shape_contrast(k) / np.linalg.norm(v_shape_contrast(k))
    lin = linear_contrast(k) / np.linalg.norm(linear_contrast(k))
    assert abs(np.dot(ends, lin)) < 1e-10
    assert abs(np.dot(v, lin)) < 1e-10
    # Ends and V-shape themselves are not orthogonal (paper's remark)
    assert abs(np.dot(ends, v)) > 1e-3


def test_residual_df_and_pvalue_nan_when_saturated():
    # k=4, using all k-1=3 independent contrasts leaves 0 residual df
    k = 4
    cs = ContrastSet(["linear", "ends", np.array([1.0, -3.0, 3.0, -1.0])], k)
    result = chi2_decompose(np.array([15.0, 22.0, 28.0, 35.0]), cs)
    assert result.residual.df == 0
    assert np.isnan(result.residual.pvalue)
