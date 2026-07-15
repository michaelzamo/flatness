"""Rank-histogram construction for ensemble forecasts.

Fully vectorised (no scatter loops): for each observation, a weight
vector over the k = M+1 rank bins is computed via broadcasting only,
so it works transparently on numpy and dask arrays. xr.DataArray
input (if xarray is installed) is dispatched to `xr_compat`, which
preserves dimension/coordinate metadata end to end.
"""
from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np

from ._array_utils import get_array_namespace, is_dask, is_xarray


def rank_histogram(
    obs,
    members,
    tie_break: Literal["random", "average"] = "random",
    seed: Optional[int] = None,
    axis: Union[int, str] = -1,
    bin_dim: str = "bin",
):
    """Compute per-observation rank-bin weights for ensemble forecasts.

    Parameters
    ----------
    obs:
        Verifying observations, array-like of shape (...,). May be an
        `xr.DataArray` (if xarray is installed), in which case
        `members` must be one too.
    members:
        Ensemble member values, array-like of shape (..., M) with the
        ensemble dimension at position `axis`; leading dimensions must
        match `obs.shape`. If `obs`/`members` are `xr.DataArray`,
        `members` must have all of `obs`'s dimensions plus the
        ensemble dimension.
    tie_break:
        How to handle exact ties between the observation and one or
        more members:
          - "average": deterministic, splits weight 1/(n_ties+1)
            fractionally across all tied rank positions.
          - "random": draws one of the tied rank positions uniformly
            at random (classic approach, e.g. Hamill 2001);
            reproducible via `seed`. For dask- or xarray+dask-backed
            input, this draws independently per chunk using `seed` as
            a base seed: reproducible, but chunking-dependent. Use
            "average" for a fully deterministic, chunk-independent
            result.
    seed:
        Seed for the random tie-break. Ignored if tie_break="average".
    axis:
        Axis of `members` holding the ensemble dimension. An int
        position for numpy/dask input; either an int position or a
        dimension name (str) for `xr.DataArray` input.
    bin_dim:
        Name to give the new rank-bin dimension in the output, used
        only when `obs`/`members` are `xr.DataArray` (ignored for
        numpy/dask input).

    Returns
    -------
    weights : ndarray, dask.array, or xr.DataArray, shape (*obs.shape, k)
        `weights[..., r]` (or `weights.isel({bin_dim: r})` for xarray
        input) is the weight assigned to rank bin r for each
        observation. Not pooled: use `pool_counts` to obtain actual
        bin counts, optionally keeping some batch axes/dims (e.g. a
        spatial one) un-pooled to get one rank histogram per grid
        point, directly usable by `chi2_decompose`.
    """
    if is_xarray(obs) or is_xarray(members):
        if not (is_xarray(obs) and is_xarray(members)):
            raise TypeError(
                "obs and members must both be xr.DataArray, or neither "
                f"(got {type(obs)} and {type(members)})."
            )
        from .xr_compat import rank_histogram_xr

        member_dim = axis if isinstance(axis, str) else members.dims[axis]
        return rank_histogram_xr(
            obs, members, member_dim=member_dim, bin_dim=bin_dim, tie_break=tie_break, seed=seed
        )
    if not isinstance(axis, int):
        raise TypeError(
            f"axis must be an int for numpy/dask input, got {type(axis)}."
        )
    return _rank_histogram_array(obs, members, tie_break=tie_break, seed=seed, axis=axis)


def _rank_histogram_array(obs, members, tie_break="random", seed=None, axis=-1):
    """Pure numpy/dask implementation; see `rank_histogram` for the
    public, dispatching entry point."""
    xp = get_array_namespace(members) if is_dask(members) else get_array_namespace(obs)
    members = xp.moveaxis(members, axis, -1)
    if members.shape[:-1] != obs.shape:
        raise ValueError(
            f"obs shape {obs.shape} incompatible with members shape {members.shape} "
            "(leading dimensions must match)."
        )
    M = members.shape[-1]
    k = M + 1

    sorted_members = xp.sort(members, axis=-1)
    obs_ = obs[..., None]
    lower = xp.sum(sorted_members < obs_, axis=-1)  # members strictly below obs
    upper = xp.sum(sorted_members <= obs_, axis=-1)  # members <= obs
    n_ties = upper - lower

    r_idx_shape = (1,) * lower.ndim + (k,)
    r_idx = xp.arange(k).reshape(r_idx_shape)
    lower_b = lower[..., None]
    span_b = (lower + n_ties)[..., None]

    if tie_break == "average":
        in_range = (r_idx >= lower_b) & (r_idx <= span_b)
        weights = in_range.astype(float) / (n_ties[..., None].astype(float) + 1.0)
    elif tie_break == "random":
        if is_dask(members):
            import dask.array as da

            u = da.random.RandomState(seed).random(size=n_ties.shape, chunks=n_ties.chunks)
        else:
            u = np.random.default_rng(seed).random(size=n_ties.shape)
        jitter = xp.floor(u * (n_ties.astype(float) + 1.0))
        jitter = xp.minimum(jitter, n_ties.astype(float)).astype(int)
        chosen = (lower + jitter)[..., None]
        weights = (r_idx == chosen).astype(float)
    else:
        raise ValueError(f"Unknown tie_break '{tie_break}'.")

    return weights


def pool_counts(weights, axis=None, bin_dim: str = "bin"):
    """Pool per-observation rank weights (from `rank_histogram`) into
    bin counts.

    Parameters
    ----------
    weights:
        Array of shape (..., k) as returned by `rank_histogram`, or an
        `xr.DataArray` with a `bin_dim` dimension.
    axis:
        Axis (or axes) to sum over. For numpy/dask `weights`: an int
        or tuple of ints, defaulting to all axes except the last (a
        single pooled histogram of shape (k,)). For `xr.DataArray`
        `weights`: a dimension name or sequence of names, defaulting
        to every dimension except `bin_dim`. Pass a subset (e.g. only
        a "time" axis/dim, keeping a "location" one) to get one
        histogram per remaining batch element, directly usable by
        `chi2_decompose`.
    bin_dim:
        Name of the bin dimension, used only when `weights` is an
        `xr.DataArray` (ignored for numpy/dask input).
    """
    if is_xarray(weights):
        from .xr_compat import pool_counts_xr

        return pool_counts_xr(weights, dim=axis, bin_dim=bin_dim)
    ndim = weights.ndim
    if axis is None:
        axis = tuple(range(ndim - 1))
    xp = get_array_namespace(weights)
    return xp.sum(weights, axis=axis)
