# jolliffe_primo

Flatness tests for histograms (rank histograms, or any count
histogram) via decomposition of the chi-square statistic into
orthogonal components associated with chosen deviation shapes
(linear bias/trend, over/under-dispersion at the ends or "V"-shaped,
convexity, "wave").

References:
- Jolliffe, I. T., & Primo, C. (2008). *Evaluating rank histograms using
  decompositions of the chi-square test statistic.* Monthly Weather
  Review, 136(6), 2133–2139.
- Zamo, Michaël, Liliane Bel, and Olivier Mestre. "Sequential aggregation
  of probabilistic forecasts—Application to wind speed ensemble
  forecasts." *Journal of the Royal Statistical Society Series C:
  Applied Statistics* 70.1 (2021): 202–225 ("wave" contrast and
  operational use of the test with Benjamini-Hochberg correction).

## Installation

```bash
pip install -e .
```

Dependencies: `numpy`, `scipy`, `dask[array]`, `polars`. `xarray` is an
optional extra (`pip install jolliffe_primo[xarray]` or
`pip install xarray`) -- see the "xarray support" section below.

## Quick start

```python
import numpy as np
from jolliffe_primo import FlatnessTest, rank_histogram, pool_counts

# 1. Rank histogram from an ensemble forecast
#    obs: shape (n_loc, n_time) ; members: shape (n_loc, n_time, M)
weights = rank_histogram(obs, members, tie_break="average")
counts = pool_counts(weights, axis=1)  # one histogram per grid point

# 2. Flatness test: bias (linear) + V-shaped over/under-dispersion
test = FlatnessTest(k=members.shape[-1] + 1, shapes=("linear", "v_shape"))
result = test.fit(counts)

result.T                                   # overall chi2, shape (n_loc,)
result.components["linear"].pvalue          # bias p-value, per location
result.residual.statistic                    # unexplained deviation
result.summary()                              # polars.DataFrame summary
```

For any count histogram (not necessarily a rank histogram), just skip
step 1 and call `chi2_decompose` (or `FlatnessTest.fit`) directly on
`(..., k)`-shaped counts, with custom contrasts if needed:

```python
from jolliffe_primo import ContrastSet, chi2_decompose
import numpy as np

my_shape = np.array([...])  # vector of length k, will be orthonormalised
cs = ContrastSet(["linear", my_shape], k=len(my_shape))
result = chi2_decompose(counts, cs, expected=my_expected_counts)
```

### Gram-Schmidt adjustment warning

`ContrastSet` always orthonormalises the requested shape vectors in
the order given (Gram-Schmidt): if a vector is not already orthogonal
to the earlier ones, it is silently corrected... but a
`ContrastAdjustedWarning` is raised to let you know, with the cosine
similarity / angle between the requested shape and the shape actually
tested:

```python
import warnings
from jolliffe_primo import ContrastSet

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    ContrastSet(["ends", "v_shape"], k=16)  # ends and v_shape are not orthogonal
    # ContrastAdjustedWarning: Contrast 'v_shape' was not orthogonal to the
    # earlier contrast(s) ['ends'] and was adjusted via Gram-Schmidt
    # (cosine similarity ...: 0.8165, ~35.3° away from it).
```

The order of the `shapes` list determines which vector gets corrected
(the later of the two non-orthogonal ones). Configurable via
`warn_tol` (default `1e-6`), or disable it entirely with
`warn_tol=None`. Once the `ContrastSet` is built, `cs.L` holds the
vectors actually used (orthonormal) — compare them against
`describe_contrasts()` or the raw `*_contrast()` functions to see
what changed.

`ContrastSet` also corrects, with the same warning, any input vector
that is not itself a valid contrast (non-zero sum and/or norm
different from 1): it is first centered (sum brought back to zero),
then rescaled — using the norm of the *centered* vector, not the
original one, to guarantee a final norm of exactly 1.

## xarray support (optional)

If `xarray` is installed, every public function (`rank_histogram`,
`pool_counts`, `chi2_decompose`/`FlatnessTest.fit`,
`benjamini_hochberg`) automatically recognises `xr.DataArray` input
and preserves all dimensions/coordinates other than the bin/ensemble
one -- no separate API to learn:

```python
import xarray as xr
from jolliffe_primo import FlatnessTest, rank_histogram, pool_counts, benjamini_hochberg

# obs: (location, time) ; members: (location, time, member) -- with real coords
weights = rank_histogram(obs_xr, members_xr, tie_break="average", axis="member")
counts = pool_counts(weights, axis="time")           # -> dims (location, bin)

test = FlatnessTest(k=members_xr.sizes["member"] + 1, shapes=("linear", "v_shape"))
result = test.fit(counts)                              # bin_dim="bin" by default

result.T                          # xr.DataArray, dims=(location,), coords preserved
result.components["linear"].pvalue # idem
result.summary()                    # polars.DataFrame with lat/lon/... as real columns
result.to_dataset()                  # native xr.Dataset (T, <shape>_statistic, ...)

reject, qvalues = benjamini_hochberg(result.components["linear"].pvalue, alpha=0.01)
flagged = result.T["location"].values[reject.values]     # reject is also an xr.DataArray
```

Notes:
- `axis`/`bin_dim` accept dimension **names** (not just positions) for
  xarray input: e.g. `rank_histogram(..., axis="member")`,
  `FlatnessTest.fit(counts, bin_dim="rank")` if your bin dimension
  isn't called `"bin"`.
- `xr.DataArray` wrapping a `dask.array` works too (chunked
  computation, same as plain dask input); `tie_break="random"` is then
  reproducible but chunking-dependent -- use `tie_break="average"` for
  a fully deterministic result.
- `DecompositionResult.to_dataset()` requires xarray-backed results
  (raises `TypeError` otherwise); `.summary()` works for both, but
  expands dimensions into real columns only for xarray-backed results.
- xarray is never a hard dependency: without it installed, everything
  above simply isn't reachable (no `xr.DataArray` can exist to trigger
  it), and the rest of the package is completely unaffected.

## Scalability

- All operations in `decomposition.py` are vectorised over the axes
  preceding the bin axis (last axis): a single call handles thousands
  of grid points / lead times at once.
- Native `dask.array` support: pass `counts`/`expected` as
  `dask.array.Array` to parallelise/chunk the computation (the bin
  axis must remain a single chunk).
- `benjamini_hochberg` controls the false discovery rate across
  multiple tests (one test per grid point, lead time, etc.), as in
  Zamo et al. (2021).

## Correcting across several shapes at once

`benjamini_hochberg` has no notion of "shape": it applies the
correction globally to every element of whatever array you pass it
(flattened internally, then reshaped back). To control the FDR
*jointly* across several shapes (e.g. `linear` and `v_shape`) rather
than separately for each, stack their p-values into a single array
before calling it:

```python
import numpy as np
from jolliffe_primo import benjamini_hochberg

pvals_linear = result.components["linear"].pvalue    # shape (n_loc,)
pvals_vshape = result.components["v_shape"].pvalue     # shape (n_loc,)

stacked = np.stack([pvals_linear, pvals_vshape], axis=0)  # shape (2, n_loc)
reject, qvalues = benjamini_hochberg(stacked, alpha=0.01)   # joint correction

reject_linear, reject_vshape = reject[0], reject[1]
```

With xarray, `xr.concat` does the same while keeping coordinates:

```python
import xarray as xr
from jolliffe_primo import benjamini_hochberg

pvals = xr.concat(
    [result.components["linear"].pvalue, result.components["v_shape"].pvalue],
    dim=xr.DataArray(["linear", "v_shape"], dims="shape", name="shape"),
)
reject, qvalues = benjamini_hochberg(pvals, alpha=0.01)  # dims=(shape, location)
reject_linear = reject.sel(shape="linear")
```

**Interpretation matters here, and it's a methodological choice, not
a technical detail:**
- **Joint correction** (one call on the stacked shapes, as above)
  controls the FDR over the whole `n_locations × n_shapes` family of
  tests taken together. More conservative (more tests -> stricter
  thresholds), and appropriate if you treat `linear` and `v_shape` as
  two facets of the same underlying question ("is this histogram flat,
  under any of these deviation shapes?").
- **Separate correction per shape** (one `benjamini_hochberg` call per
  shape, as in the xarray example above) controls the FDR
  independently within each shape's family of tests. Less conservative
  per shape, but does not guarantee joint control across shapes.

There is no universally correct choice -- it depends on what you
consider "the family of tests" to be in your study.

## Structure

```
jolliffe_primo/
├── contrasts.py       # named contrast vectors + ContrastSet
├── rankhist.py         # rank histogram (with tie handling)
├── decomposition.py    # core: chi2_decompose (numpy + dask)
├── results.py          # DecompositionResult / ComponentResult
├── api.py               # FlatnessTest, compare_decompositions
├── multitest.py          # Benjamini-Hochberg (internal implementation)
└── xr_compat.py           # optional xarray layer (lazy-imported)

tests/
├── test_paper_examples.py  # exact numerical validation against the paper
├── test_core.py             # rank histogram, dask, batching, BH
└── test_xarray.py            # xarray layer (skipped if xarray absent)

examples/
└── end_to_end.py            # full simulation + bias detection (numpy + xarray)
```

## Validation

`tests/test_paper_examples.py` exactly reproduces the numerical example
from Section 2 of Jolliffe & Primo (2008, k=4): T=8.72, u₁²=8.712,
u₂²=0 for the first case; T=6.80, u₁²=0.032, u₂²=6.76 for the second.

```bash
pytest tests/ -v
```
