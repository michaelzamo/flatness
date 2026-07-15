"""Tests for the optional xarray compatibility layer: verifies that
public dispatching functions (rank_histogram, pool_counts,
chi2_decompose, benjamini_hochberg) recognise xr.DataArray input and
preserve dimensions/coordinates end to end, and that results match
the plain numpy path exactly.
"""
import dask.array as da
import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from jolliffe_primo import (  # noqa: E402
    FlatnessTest,
    benjamini_hochberg,
    chi2_decompose,
    pool_counts,
    rank_histogram,
)


def _make_ensemble_data(n_loc=4, n_time=50, M=8, seed=0):
    rng = np.random.default_rng(seed)
    members = rng.normal(size=(n_loc, n_time, M))
    obs = rng.normal(size=(n_loc, n_time))
    return obs, members


def test_rank_histogram_xr_matches_numpy_and_keeps_coords():
    obs_np, members_np = _make_ensemble_data()
    lat = np.array([10.0, 20.0, 30.0, 40.0])
    time = np.arange(50)

    obs_xr = xr.DataArray(obs_np, dims=["location", "time"], coords={"lat": ("location", lat), "time": time})
    members_xr = xr.DataArray(
        members_np, dims=["location", "time", "member"], coords={"lat": ("location", lat), "time": time}
    )

    w_np = rank_histogram(obs_np, members_np, tie_break="average", axis=-1)
    w_xr = rank_histogram(obs_xr, members_xr, tie_break="average", axis="member")

    assert isinstance(w_xr, xr.DataArray)
    assert "bin" in w_xr.dims
    assert w_xr.sizes["bin"] == members_np.shape[-1] + 1
    # coordinates preserved
    np.testing.assert_allclose(w_xr["lat"].values, lat)
    np.testing.assert_allclose(w_xr["time"].values, time)
    # values match the plain numpy path exactly
    np.testing.assert_allclose(w_xr.transpose("location", "time", "bin").values, w_np)


def test_pool_counts_xr_default_and_named_dims():
    obs_np, members_np = _make_ensemble_data()
    obs_xr = xr.DataArray(obs_np, dims=["location", "time"])
    members_xr = xr.DataArray(members_np, dims=["location", "time", "member"])

    weights = rank_histogram(obs_xr, members_xr, tie_break="average", axis="member")

    # default: pool everything except bin
    pooled_all = pool_counts(weights)
    assert set(pooled_all.dims) == {"bin"}
    assert pooled_all.sum().item() == pytest.approx(obs_np.size)

    # keep "location", pool only over "time"
    pooled_per_loc = pool_counts(weights, axis="time")
    assert set(pooled_per_loc.dims) == {"location", "bin"}
    np.testing.assert_allclose(pooled_per_loc.sum(dim="bin").values, np.full(4, 50.0))


def test_chi2_decompose_xr_matches_numpy_and_keeps_coords():
    rng = np.random.default_rng(1)
    k = 8
    counts_np = rng.multinomial(100, [1 / k] * k, size=(5, 3)).astype(float)
    lat = np.arange(5) * 1.0
    lead_time = np.array([6, 12, 18])

    counts_xr = xr.DataArray(
        counts_np,
        dims=["location", "lead_time", "bin"],
        coords={"lat": ("location", lat), "lead_time": lead_time},
    )

    test = FlatnessTest(k=k, shapes=("linear", "v_shape"))
    result_np = test.fit(counts_np)
    result_xr = test.fit(counts_xr)

    assert isinstance(result_xr.T, xr.DataArray)
    assert set(result_xr.T.dims) == {"location", "lead_time"}
    np.testing.assert_allclose(result_xr.T.values, result_np.T)
    np.testing.assert_allclose(
        result_xr.components["linear"].statistic.values, result_np.components["linear"].statistic
    )
    np.testing.assert_allclose(result_xr.residual.statistic.values, result_np.residual.statistic)
    # coordinates preserved
    np.testing.assert_allclose(result_xr.T["lat"].values, lat)
    np.testing.assert_allclose(result_xr.T["lead_time"].values, lead_time)


def test_chi2_decompose_xr_wrong_bin_dim_raises():
    counts_xr = xr.DataArray(np.ones((3, 8)), dims=["location", "rank"])
    test = FlatnessTest(k=8, shapes=("linear",))
    with pytest.raises(ValueError, match="bin_dim"):
        test.fit(counts_xr)  # default bin_dim="bin" not present
    # explicit bin_dim works
    result = test.fit(counts_xr, bin_dim="rank")
    assert set(result.T.dims) == {"location"}


def test_summary_xr_expands_coordinates_as_columns():
    rng = np.random.default_rng(2)
    k = 8
    counts_np = rng.multinomial(100, [1 / k] * k, size=(3, 2)).astype(float)
    counts_xr = xr.DataArray(
        counts_np,
        dims=["location", "lead_time", "bin"],
        coords={"location": ["A", "B", "C"], "lead_time": [6, 12]},
    )
    test = FlatnessTest(k=k, shapes=("linear", "v_shape"))
    result = test.fit(counts_xr)
    summary = result.summary()

    assert "location" in summary.columns
    assert "lead_time" in summary.columns
    assert "shape" in summary.columns
    # 4 "shape" groups (total_chi2, linear, v_shape, residual) x 3x2 grid points
    assert summary.height == 4 * 3 * 2
    assert set(summary["shape"].unique().to_list()) == {
        "total_chi2",
        "linear",
        "v_shape",
        "residual",
    }


def test_to_dataset_returns_xr_dataset_with_expected_variables():
    rng = np.random.default_rng(3)
    k = 8
    counts_np = rng.multinomial(100, [1 / k] * k, size=(4,)).astype(float)
    counts_xr = xr.DataArray(counts_np, dims=["location", "bin"])
    test = FlatnessTest(k=k, shapes=("linear", "ends"))
    result = test.fit(counts_xr)

    ds = result.to_dataset()
    assert isinstance(ds, xr.Dataset)
    expected_vars = {
        "T",
        "T_pvalue",
        "linear_statistic",
        "linear_pvalue",
        "ends_statistic",
        "ends_pvalue",
        "residual_statistic",
        "residual_pvalue",
    }
    assert expected_vars.issubset(set(ds.data_vars))
    assert ds.sizes["location"] == 4


def test_to_dataset_raises_for_non_xarray_result():
    rng = np.random.default_rng(4)
    counts_np = rng.multinomial(100, [1 / 8] * 8, size=(4,)).astype(float)
    test = FlatnessTest(k=8, shapes=("linear",))
    result = test.fit(counts_np)
    with pytest.raises(TypeError, match="xarray"):
        result.to_dataset()


def test_benjamini_hochberg_xr_preserves_dims_and_coords():
    pvals_np = np.array([0.001, 0.5, 0.6, 0.7])
    locs = ["A", "B", "C", "D"]
    pvals_xr = xr.DataArray(pvals_np, dims=["location"], coords={"location": locs})

    reject, adj = benjamini_hochberg(pvals_xr, alpha=0.05)
    assert isinstance(reject, xr.DataArray)
    assert isinstance(adj, xr.DataArray)
    np.testing.assert_array_equal(reject["location"].values, locs)

    reject_np, adj_np = benjamini_hochberg(pvals_np, alpha=0.05)
    np.testing.assert_array_equal(reject.values, reject_np)
    np.testing.assert_allclose(adj.values, adj_np, equal_nan=True)


def test_dask_backed_xr_input_computes_correctly():
    rng = np.random.default_rng(5)
    k = 8
    counts_np = rng.multinomial(100, [1 / k] * k, size=(6, 4)).astype(float)
    counts_dask = da.from_array(counts_np, chunks=(3, 4, k))
    counts_xr = xr.DataArray(counts_dask, dims=["location", "lead_time", "bin"])

    test = FlatnessTest(k=k, shapes=("linear", "v_shape"))
    result = test.fit(counts_xr)
    computed = result.compute()

    assert isinstance(computed.T, xr.DataArray)
    result_np = test.fit(counts_np)
    np.testing.assert_allclose(computed.T.values, result_np.T)


def test_rank_histogram_xr_requires_both_or_neither_xarray():
    obs_np, members_np = _make_ensemble_data()
    obs_xr = xr.DataArray(obs_np, dims=["location", "time"])
    with pytest.raises(TypeError):
        rank_histogram(obs_xr, members_np, axis=-1)
    with pytest.raises(TypeError):
        rank_histogram(obs_np, xr.DataArray(members_np, dims=["location", "time", "member"]), axis=-1)
