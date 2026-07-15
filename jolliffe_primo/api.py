"""High-level, ergonomic API on top of `decomposition.chi2_decompose`."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import polars as pl

from ._array_utils import is_dask, is_xarray
from .contrasts import ContrastLike, ContrastSet, check_contrast, get_contrast, known_contrasts
from .decomposition import chi2_decompose
from .results import DecompositionResult


def describe_contrasts(k: int, names: Sequence[str] | None = None) -> pl.DataFrame:
    """Display the registered contrasts, built for a given number of
    bins k, as a table.

    Parameters
    ----------
    k:
        Number of bins to build each contrast vector for.
    names:
        Subset of contrast names to describe. Defaults to all
        currently registered contrasts (`known_contrasts()`).

    Returns
    -------
    pl.DataFrame with columns `name`, `vector`, `sum`, `norm`,
    `is_valid` (the latter three from `check_contrast`).

    Example
    -------
    >>> describe_contrasts(k=5)
    shape: (7, 5)
    ┌──────────┬─────────────────────────────────┬──────┬──────┬──────────┐
    │ name     ┆ vector                          ┆ sum  ┆ norm ┆ is_valid │
    │ ...
    """
    names = list(names) if names is not None else known_contrasts()
    rows = {"name": [], "vector": [], "sum": [], "norm": [], "is_valid": []}
    for name in names:
        vec = get_contrast(name, k)
        check = check_contrast(vec)
        rows["name"].append(name)
        rows["vector"].append(vec.tolist())
        rows["sum"].append(check.sum)
        rows["norm"].append(check.norm)
        rows["is_valid"].append(check.is_valid)
    return pl.DataFrame(rows)


class FlatnessTest:
    """Convenience wrapper: build a `ContrastSet` once for a given k,
    and reuse it to decompose many count arrays.

    Example
    -------
    >>> test = FlatnessTest(k=16, shapes=("linear", "v_shape"))
    >>> result = test.fit(counts)          # counts: shape (..., 16)
    >>> result.summary()
    """

    def __init__(self, k: int, shapes: Sequence[ContrastLike] = ("linear", "v_shape")):
        self.contrasts = ContrastSet(shapes, k)

    def fit(self, counts, expected=None, bin_dim: str = "bin") -> DecompositionResult:
        """Decompose `counts` (numpy, dask, or -- if xarray is
        installed -- `xr.DataArray` with a `bin_dim` dimension)."""
        return chi2_decompose(counts, self.contrasts, expected=expected, bin_dim=bin_dim)

    def __repr__(self) -> str:
        return f"FlatnessTest(k={self.contrasts.k}, shapes={self.contrasts.names})"


def compare_decompositions(
    counts,
    decompositions: dict[str, Sequence[ContrastLike]],
    expected=None,
) -> pl.DataFrame:
    """Compute several named decompositions of the *same* single
    histogram and lay them out side by side, reproducing the layout of
    Table 1 / Table 2 of Jolliffe & Primo (2008): e.g. Linear + Ends +
    Resid_1 next to Linear + V-shape + Resid_2.

    Parameters
    ----------
    counts:
        A single histogram, array-like of shape (k,) (not batched).
        May be an `xr.DataArray` of shape (k,); its coordinates are
        not preserved (this function always returns a flat table).
    decompositions:
        Mapping from a label to a sequence of contrast shapes, e.g.
        {"decomp_A": ["linear", "ends"], "decomp_B": ["linear", "v_shape"]}.
    expected:
        Expected counts per bin (shape (k,)), or None for the uniform
        null.

    Returns
    -------
    pl.DataFrame with one row per shape appearing in any decomposition
    (+ "residual" + "total_chi2"), and two columns per decomposition
    label (`<label>_statistic`, `<label>_pvalue`). Cells are null
    where a shape doesn't apply to a given decomposition.
    """
    if is_xarray(counts):
        counts = counts.values
    counts_arr = np.asarray(counts, dtype=float)
    if counts_arr.ndim != 1:
        raise ValueError(
            "compare_decompositions expects a single (k,)-shaped histogram; "
            "for batched inputs, call chi2_decompose directly for each decomposition."
        )
    k = counts_arr.shape[-1]

    all_results: dict[str, DecompositionResult] = {}
    all_shape_names: list[str] = []
    for label, shapes in decompositions.items():
        cs = ContrastSet(shapes, k)
        res = chi2_decompose(counts_arr, cs, expected=expected)
        if is_dask(res.T):
            res = res.compute()
        all_results[label] = res
        for name in res.contrast_names:
            if name not in all_shape_names:
                all_shape_names.append(name)

    row_names = all_shape_names + ["residual", "total_chi2"]
    columns: dict[str, list] = {"shape": row_names}
    for label, res in all_results.items():
        stats_col: list = []
        pvals_col: list = []
        for name in all_shape_names:
            if name in res.components:
                c = res.components[name]
                stats_col.append(float(np.asarray(c.statistic)))
                pvals_col.append(float(np.asarray(c.pvalue)))
            else:
                stats_col.append(None)
                pvals_col.append(None)
        stats_col.append(float(np.asarray(res.residual.statistic)))
        pvals_col.append(float(np.asarray(res.residual.pvalue)))
        stats_col.append(float(np.asarray(res.T)))
        pvals_col.append(float(np.asarray(res.T_pvalue)))
        columns[f"{label}_statistic"] = stats_col
        columns[f"{label}_pvalue"] = pvals_col

    return pl.DataFrame(columns)
