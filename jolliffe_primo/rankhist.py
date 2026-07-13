"""Rank-histogram construction for ensemble forecasts.

Fully vectorised (no scatter loops): for each observation, a weight
vector over the k = M+1 rank bins is computed via broadcasting only,
so it works transparently on numpy and dask arrays.
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from ._array_utils import get_array_namespace, is_dask


def rank_histogram(
    obs,
    members,
    tie_break: Literal["random", "average"] = "random",
    seed: Optional[int] = None,
    axis: int = -1,
):
    """Compute per-observation rank-bin weights for ensemble forecasts.

    Parameters
    ----------
    obs:
        Verifying observations, array-like of shape (...,).
    members:
        Ensemble member values, array-like of shape (..., M) with the
        ensemble dimension at position `axis` (default: last axis);
        leading dimensions must match `obs.shape`.
    tie_break:
        How to handle exact ties between the observation and one or
        more members:
          - "average": deterministic, splits weight 1/(n_ties+1)
            fractionally across all tied rank positions.
          - "random": draws one of the tied rank positions uniformly
            at random (classic approach, e.g. Hamill 2001);
            reproducible via `seed`.
    seed:
        Seed for the random tie-break. Ignored if tie_break="average".
    axis:
        Axis of `members` holding the ensemble dimension.

    Returns
    -------
    weights : ndarray or dask.array, shape (*obs.shape, k), k = M + 1
        `weights[..., r]` is the weight assigned to rank bin r for
        each observation. Not pooled: use `pool_counts` (or your own
        `.sum(axis=...)`) to obtain actual bin counts, optionally
        keeping some batch axes (e.g. a spatial axis) un-pooled to get
        one rank histogram per grid point, directly usable by
        `chi2_decompose`.
    """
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


def pool_counts(weights, axis=None):
    """Pool per-observation rank weights (from `rank_histogram`) into
    bin counts.

    Parameters
    ----------
    weights:
        Array of shape (..., k) as returned by `rank_histogram`.
    axis:
        Axis or tuple of axes to sum over. Defaults to all axes except
        the last (i.e. a single pooled histogram of shape (k,)). Pass
        a subset (e.g. only a "time" axis, keeping a "location" axis)
        to get one histogram per remaining batch element, directly
        usable by `chi2_decompose`.
    """
    ndim = weights.ndim
    if axis is None:
        axis = tuple(range(ndim - 1))
    xp = get_array_namespace(weights)
    return xp.sum(weights, axis=axis)
