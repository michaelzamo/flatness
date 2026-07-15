"""End-to-end example: simulate an ensemble forecasting system at
several grid points over time, build rank histograms per grid point,
test flatness with the Jolliffe-Primo decomposition, and control the
false discovery rate across grid points with Benjamini-Hochberg.
"""
import numpy as np

from jolliffe_primo import (
    FlatnessTest,
    benjamini_hochberg,
    compare_decompositions,
    pool_counts,
    rank_histogram,
)

rng = np.random.default_rng(0)

n_loc, n_time, M = 50, 300, 14  # 50 grid points, 300 dates, 14-member ensemble
k = M + 1

# Simulate: most locations well-calibrated, a few biased (too-high forecasts)
members = rng.normal(loc=0.0, scale=1.0, size=(n_loc, n_time, M))
obs = rng.normal(loc=0.0, scale=1.0, size=(n_loc, n_time))
biased_locations = [3, 17, 42]
obs[biased_locations] -= 0.6  # obs systematically lower than the (unbiased) members

# 1) rank histogram per grid point (pooled over time)
weights = rank_histogram(obs, members, tie_break="average", axis=-1)
counts = pool_counts(weights, axis=1)  # shape (n_loc, k)

# 2) flatness test, decomposed into linear (bias) + v_shape (dispersion) + residual
test = FlatnessTest(k=k, shapes=("linear", "v_shape"))
result = test.fit(counts)  # batched over n_loc

print("Per-location linear-component p-values (first 10):")
print(result.components["linear"].pvalue[:10])

# 3) control the false discovery rate across the 50 locations
reject, qvalues = benjamini_hochberg(result.components["linear"].pvalue, alpha=0.01)
flagged = np.flatnonzero(reject)
print("\nLocations flagged as biased (BH, alpha=0.01):", flagged.tolist())
print("(ground truth biased locations were:", biased_locations, ")")

# 4) full summary table (flattened across locations) as a polars DataFrame
print("\nsummary() head:")
print(result.summary().head(8))

# 5) Table-1-style side-by-side comparison for one single location's histogram
single_counts = counts[biased_locations[0]]
cmp = compare_decompositions(
    single_counts,
    {"decomp_A": ["linear", "ends"], "decomp_B": ["linear", "v_shape"]},
)
print("\ncompare_decompositions() for one biased location:")
print(cmp)


# --- 6) same workflow, but with xarray input: dims/coords are preserved
#        automatically end to end (requires xarray to be installed) ---
try:
    import xarray as xr

    obs_xr = xr.DataArray(
        obs, dims=["location", "time"], coords={"location": np.arange(n_loc), "time": np.arange(n_time)}
    )
    members_xr = xr.DataArray(
        members,
        dims=["location", "time", "member"],
        coords={"location": np.arange(n_loc), "time": np.arange(n_time)},
    )
    weights_xr = rank_histogram(obs_xr, members_xr, tie_break="average", axis="member")
    counts_xr = pool_counts(weights_xr, axis="time")  # -> dims (location, bin)

    result_xr = test.fit(counts_xr)  # same FlatnessTest instance as above
    print("\nxarray path — result.T is an xr.DataArray with 'location' preserved:")
    print(result_xr.T)

    reject_xr, _ = benjamini_hochberg(result_xr.components["linear"].pvalue, alpha=0.01)
    flagged_locations = result_xr.T["location"].values[reject_xr.values]
    print("\nFlagged locations (xarray path):", flagged_locations.tolist())

    print("\nresult_xr.to_dataset() — native xr.Dataset:")
    print(result_xr.to_dataset())
except ImportError:
    print("\n(xarray not installed -- skipping the xarray section of this example)")
