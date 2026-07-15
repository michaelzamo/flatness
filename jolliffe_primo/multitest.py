"""Multiple-testing correction, implemented internally (no statsmodels
dependency), following Benjamini & Hochberg (1995) — used e.g. by Zamo,
Bel & Mestre (2021) to control the false discovery rate across the many
rank-histogram flatness tests run at each grid point / lead time."""
from __future__ import annotations

import numpy as np

from ._array_utils import compute as _compute
from ._array_utils import is_xarray


def benjamini_hochberg(pvalues, alpha: float = 0.05):
    """Benjamini-Hochberg step-up FDR procedure.

    Parameters
    ----------
    pvalues:
        Array-like of p-values, any shape. May be a dask array (it is
        materialized: multiple-testing correction is inherently a
        global operation over all tests, not embarrassingly parallel).
        May also be an `xr.DataArray` (if xarray is installed): the
        outputs are then returned as `xr.DataArray` too, with the same
        dimensions/coordinates, for direct use as a mask.
        NaNs are ignored: excluded from the ranking, and returned as
        (False, NaN) in the outputs.
    alpha:
        Target false discovery rate.

    Returns
    -------
    reject : same type as `pvalues` (bool)
        True where the null hypothesis is rejected at level `alpha`.
    pvalues_adjusted : same type as `pvalues` (float)
        BH-adjusted p-values (q-values): reject == (pvalues_adjusted <= alpha),
        wherever pvalues_adjusted is not NaN.
    """
    if is_xarray(pvalues):
        materialized = _compute(pvalues)  # xr.DataArray, numpy-backed
        reject_arr, adj_arr = _benjamini_hochberg_array(materialized.data, alpha=alpha)
        return materialized.copy(data=reject_arr), materialized.copy(data=adj_arr)
    return _benjamini_hochberg_array(pvalues, alpha=alpha)


def _benjamini_hochberg_array(pvalues, alpha: float = 0.05):
    """Pure numpy/dask implementation; see `benjamini_hochberg` for the
    public, dispatching entry point."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1].")

    p = np.asarray(_compute(pvalues), dtype=float)
    shape = p.shape
    flat = p.ravel()
    n_total = flat.size

    valid = ~np.isnan(flat)
    n = int(valid.sum())

    reject_flat = np.zeros(n_total, dtype=bool)
    adj_flat = np.full(n_total, np.nan)

    if n == 0:
        return reject_flat.reshape(shape), adj_flat.reshape(shape)

    idx_valid = np.flatnonzero(valid)
    pv = flat[idx_valid]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    m = pv.size

    ranks = np.arange(1, m + 1)
    thresholds = (ranks / m) * alpha
    below = ranked <= thresholds

    reject_sorted = np.zeros(m, dtype=bool)
    if below.any():
        k_max = int(np.max(np.flatnonzero(below)))
        reject_sorted[: k_max + 1] = True

    # Standard BH step-up adjusted p-values, enforced monotone non-increasing
    # when scanned from the largest rank down (then clipped to [0, 1]).
    adj_sorted = ranked * m / ranks
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    reject_valid = np.empty(m, dtype=bool)
    adj_valid = np.empty(m, dtype=float)
    reject_valid[order] = reject_sorted
    adj_valid[order] = adj_sorted

    reject_flat[idx_valid] = reject_valid
    adj_flat[idx_valid] = adj_valid

    return reject_flat.reshape(shape), adj_flat.reshape(shape)
