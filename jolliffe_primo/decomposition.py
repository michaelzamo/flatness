"""Core chi-square decomposition (Jolliffe & Primo, 2008, Mon. Wea. Rev.).

Given observed bin counts `n_i` and expected counts `e_i` under the
null of a flat histogram, the standard chi-square statistic
    T = sum_i (n_i - e_i)^2 / e_i
can be decomposed as T = sum_r u_r^2 over an orthonormal basis of the
(k-1)-dimensional "deviation from flatness" subspace. Each u_r^2 is
asymptotically chi-square(1) under the null, and mutually independent
across r (Kendall & Stuart, 1967). This module computes T, one such
component per user-selected contrast, and the residual capturing all
remaining deviation from flatness.

Fully vectorised over arbitrary leading ("batch") dimensions, and
backend-agnostic: `counts`/`expected` may be numpy, dask, or (if
xarray is installed) xr.DataArray -- the latter is handled by
`xr_compat.chi2_decompose_xr`, dispatched to automatically below so
that dimension/coordinate metadata is preserved end to end.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats

from ._array_utils import get_array_namespace, is_dask, is_xarray
from .contrasts import ContrastSet
from .results import ComponentResult, DecompositionResult


def chi2_decompose(
    counts,
    contrasts: ContrastSet,
    expected: Optional[object] = None,
    bin_dim: str = "bin",
) -> DecompositionResult:
    """Decompose the chi-square goodness-of-fit statistic into components
    associated with the given contrasts, plus a residual.

    Parameters
    ----------
    counts:
        Array of shape (..., k) of observed bin counts. The last axis
        must match `contrasts.k`. May be a numpy array, a dask array,
        or (if xarray is installed) an `xr.DataArray` with a `bin_dim`
        dimension of size k -- in that case all other dimensions and
        coordinates are preserved on the returned statistics. May be
        non-integer (e.g. fractional counts from tie-broken rank
        histograms).
    contrasts:
        A fitted `ContrastSet` (k must match the bin axis of `counts`).
    expected:
        Expected counts per bin, broadcastable to `counts`. If None,
        the uniform null n_i = n/k is used, with n = counts.sum(-1).
    bin_dim:
        Name of the bin dimension in `counts`, used only when `counts`
        is an `xr.DataArray` (ignored for numpy/dask input).

    Returns
    -------
    DecompositionResult
        `.T`, each component's `.statistic`/`.pvalue`, and the
        residual's `.statistic`/`.pvalue` share the type of `counts`:
        numpy/dask arrays of shape `counts.shape[:-1]`, or
        `xr.DataArray` with `counts`'s dimensions minus `bin_dim`.
    """
    if is_xarray(counts):
        from .xr_compat import chi2_decompose_xr

        return chi2_decompose_xr(counts, contrasts, bin_dim=bin_dim, expected=expected)
    return _chi2_decompose_array(counts, contrasts, expected=expected)


def _chi2_decompose_array(
    counts,
    contrasts: ContrastSet,
    expected: Optional[object] = None,
) -> DecompositionResult:
    """Pure numpy/dask implementation (no xarray involved); see
    `chi2_decompose` for the public, dispatching entry point."""
    xp = get_array_namespace(counts)
    counts = counts.astype(float) if is_dask(counts) else np.asarray(counts, dtype=float)
    k = counts.shape[-1]
    if k != contrasts.k:
        raise ValueError(f"counts last axis ({k}) != contrasts.k ({contrasts.k}).")

    n = xp.sum(counts, axis=-1, keepdims=True)
    if expected is None:
        e = n / k
    else:
        e = expected.astype(float) if is_dask(expected) else np.asarray(expected, dtype=float)
        e = xp.broadcast_to(e, counts.shape)

    x = (counts - e) / xp.sqrt(e)  # standardised deviations, shape (..., k)
    T = xp.sum(x ** 2, axis=-1)  # overall chi-square statistic, shape (...)

    L = contrasts.L  # (m, k), always a small numpy array
    # U[..., r] = sum_i L[r, i] * x[..., i]
    U = xp.tensordot(x, L, axes=([-1], [1]))  # shape (..., m)
    U2 = U ** 2

    components: dict[str, ComponentResult] = {}
    for r, name in enumerate(contrasts.names):
        stat = U2[..., r]
        components[name] = ComponentResult(statistic=stat, df=1, pvalue=_chi2_sf(stat, 1))

    m = len(contrasts)
    resid_stat = T - xp.sum(U2, axis=-1)
    resid_df = k - 1 - m
    if resid_df < 0:
        raise ValueError("Residual degrees of freedom is negative: too many contrasts for k.")
    residual = ComponentResult(statistic=resid_stat, df=resid_df, pvalue=_chi2_sf(resid_stat, resid_df))

    return DecompositionResult(
        T=T,
        T_df=k - 1,
        T_pvalue=_chi2_sf(T, k - 1),
        components=components,
        residual=residual,
        contrast_names=list(contrasts.names),
        k=k,
    )


def _chi2_sf(stat, df: int):
    """Vectorised chi-square survival function (p-value), dask-aware.

    Returns NaN (same shape as `stat`) when df <= 0, since no test is
    defined in that case (e.g. a fully-saturated decomposition with
    m = k-1 contrasts leaves a residual with 0 degrees of freedom).
    """
    if df <= 0:
        return stat * 0.0 + np.nan
    if is_dask(stat):
        import dask.array as da

        return da.map_blocks(lambda b: stats.chi2.sf(b, df), stat, dtype=float)
    return stats.chi2.sf(np.asarray(stat), df)
