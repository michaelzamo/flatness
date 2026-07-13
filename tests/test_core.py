import dask.array as da
import numpy as np
import pytest

from jolliffe_primo import (
    ContrastSet,
    FlatnessTest,
    benjamini_hochberg,
    chi2_decompose,
    pool_counts,
    rank_histogram,
)
from jolliffe_primo.contrasts import ContrastCollinearityError


# --------------------------------------------------------------------
# rank_histogram
# --------------------------------------------------------------------

def test_rank_histogram_no_ties_basic():
    rng = np.random.default_rng(0)
    n, M = 5000, 8
    members = rng.normal(size=(n, M))
    obs = rng.normal(size=n)  # same distribution as members -> should be ~flat
    w = rank_histogram(obs, members, tie_break="average")
    counts = pool_counts(w)
    assert counts.shape == (M + 1,)
    assert counts.sum() == pytest.approx(n)
    # roughly flat: no bin should be wildly off n/(M+1)
    expected = n / (M + 1)
    assert np.all(np.abs(counts - expected) < 0.25 * expected)


def test_rank_histogram_exact_ranks_average():
    # deterministic tiny example, no ties
    members = np.array([[1.0, 2.0, 3.0]])  # M=3 -> k=4
    obs = np.array([2.5])  # falls between member 2 and 3 -> rank index 2
    w = rank_histogram(obs, members, tie_break="average")
    np.testing.assert_allclose(w, [[0, 0, 1, 0]])


def test_rank_histogram_tie_average_splits_weight():
    members = np.array([[1.0, 2.0, 2.0, 3.0]])  # M=4 -> k=5
    obs = np.array([2.0])  # ties with 2 members -> spans 3 rank bins, weight 1/3 each
    w = rank_histogram(obs, members, tie_break="average")
    np.testing.assert_allclose(w.sum(), 1.0)
    nz = np.flatnonzero(w[0])
    assert len(nz) == 3
    np.testing.assert_allclose(w[0, nz], [1 / 3, 1 / 3, 1 / 3])


def test_rank_histogram_tie_random_reproducible_with_seed():
    members = np.array([[1.0, 2.0, 2.0, 3.0]] * 100)
    obs = np.full(100, 2.0)
    w1 = rank_histogram(obs, members, tie_break="random", seed=42)
    w2 = rank_histogram(obs, members, tie_break="random", seed=42)
    np.testing.assert_array_equal(w1, w2)
    assert np.all(w1.sum(axis=-1) == 1.0)


def test_pool_counts_keeps_selected_axis():
    rng = np.random.default_rng(1)
    n_loc, n_time, M = 3, 200, 5
    members = rng.normal(size=(n_loc, n_time, M))
    obs = rng.normal(size=(n_loc, n_time))
    w = rank_histogram(obs, members, tie_break="average", axis=-1)
    assert w.shape == (n_loc, n_time, M + 1)
    counts_per_loc = pool_counts(w, axis=1)  # pool over time only
    assert counts_per_loc.shape == (n_loc, M + 1)
    np.testing.assert_allclose(counts_per_loc.sum(axis=-1), n_time)


# --------------------------------------------------------------------
# chi2_decompose: batching + dask
# --------------------------------------------------------------------

def test_chi2_decompose_batched_numpy():
    k = 8
    rng = np.random.default_rng(2)
    counts = rng.multinomial(100, [1 / k] * k, size=(5, 3)).astype(float)  # shape (5,3,8)
    test = FlatnessTest(k=k, shapes=("linear", "v_shape"))
    result = test.fit(counts)
    assert result.T.shape == (5, 3)
    assert result.components["linear"].statistic.shape == (5, 3)
    assert result.residual.df == k - 1 - 2


def test_chi2_decompose_dask_matches_numpy():
    k = 8
    rng = np.random.default_rng(3)
    counts_np = rng.multinomial(200, [1 / k] * k, size=(10,)).astype(float)
    counts_da = da.from_array(counts_np, chunks=(4, k))

    test = FlatnessTest(k=k, shapes=("linear", "ends"))
    result_np = test.fit(counts_np)
    result_da = test.fit(counts_da).compute()

    np.testing.assert_allclose(result_np.T, result_da.T)
    np.testing.assert_allclose(
        result_np.components["linear"].statistic, result_da.components["linear"].statistic
    )
    np.testing.assert_allclose(result_np.residual.statistic, result_da.residual.statistic)


def test_custom_contrast_and_collinearity_error():
    k = 6
    custom = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    custom = custom - custom.mean()  # ensure zero-sum
    cs = ContrastSet(["linear", custom], k)
    assert len(cs) == 2

    with pytest.raises(ContrastCollinearityError):
        ContrastSet(["linear", "linear"], k)


def test_too_many_contrasts_raises():
    with pytest.raises(ValueError):
        ContrastSet(["linear", "ends", "v_shape", "wave"], k=4)  # k-1=3 max


# --------------------------------------------------------------------
# benjamini_hochberg
# --------------------------------------------------------------------

def test_benjamini_hochberg_basic():
    # m=4, alpha=0.05 -> thresholds i/4*0.05 = 0.0125, 0.025, 0.0375, 0.05
    # sorted p: 0.001, 0.008, 0.039, 0.041 -> rank3 fails (0.039>0.0375) but
    # rank4 succeeds (0.041<=0.05), so BH rejects all 4 (largest satisfying rank wins).
    pvals = np.array([0.041, 0.001, 0.039, 0.008])
    reject, adj = benjamini_hochberg(pvals, alpha=0.05)
    assert reject.all()
    assert np.all(adj >= pvals)
    assert np.all((adj <= 1.0) | np.isnan(adj))

    # with more (clearly non-significant) tests added, the same four
    # p-values are no longer all rejected, since the BH threshold for
    # them shrinks as m grows.
    pvals_large_m = np.concatenate([pvals, np.full(20, 0.9)])
    reject_large_m, _ = benjamini_hochberg(pvals_large_m, alpha=0.05)
    assert reject_large_m.sum() < reject.sum()
    assert not reject_large_m[4:].any()


def test_benjamini_hochberg_nan_handling():
    pvals = np.array([0.001, np.nan, 0.5, 0.9])
    reject, adj = benjamini_hochberg(pvals, alpha=0.1)
    assert not reject[1]
    assert np.isnan(adj[1])


def test_benjamini_hochberg_all_reject_when_all_significant():
    pvals = np.full(20, 1e-6)
    reject, adj = benjamini_hochberg(pvals, alpha=0.01)
    assert reject.all()
