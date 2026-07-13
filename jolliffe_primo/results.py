"""Result containers for the Jolliffe-Primo chi-square decomposition."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ._array_utils import compute as _compute


@dataclass
class ComponentResult:
    """Statistic, degrees of freedom and p-value for a single contrast
    (or the residual). `statistic` and `pvalue` may be numpy or dask
    arrays, with shape equal to the batch shape of the input counts
    (i.e. `counts.shape[:-1]`)."""

    statistic: object
    df: int
    pvalue: object

    def compute(self) -> "ComponentResult":
        return ComponentResult(_compute(self.statistic), self.df, _compute(self.pvalue))


@dataclass
class DecompositionResult:
    """Full output of `chi2_decompose`: the overall chi-square statistic
    T, one `ComponentResult` per requested contrast, and the residual
    (deviation from flatness not explained by the requested contrasts).
    """

    T: object
    T_df: int
    T_pvalue: object
    components: dict
    residual: ComponentResult
    contrast_names: list
    k: int

    def compute(self) -> "DecompositionResult":
        """Materialize all (possibly dask) arrays to numpy, returning a
        new `DecompositionResult`. No-op cost for numpy inputs."""
        return DecompositionResult(
            T=_compute(self.T),
            T_df=self.T_df,
            T_pvalue=_compute(self.T_pvalue),
            components={name: c.compute() for name, c in self.components.items()},
            residual=self.residual.compute(),
            contrast_names=self.contrast_names,
            k=self.k,
        )

    def summary(self) -> pl.DataFrame:
        """Tabular summary: one row per shape (+ residual + total_chi2),
        columns `statistic`, `df`, `pvalue`.

        For batched inputs (counts with leading dimensions beyond the
        bin axis), all batch elements are flattened row-major into
        repeated blocks of rows, in the same order for every shape;
        for per-location bookkeeping, keep track of the batch shape
        yourself (`result.T.shape`) or subset `counts` before calling
        `chi2_decompose` for a single location at a time.
        """
        result = self.compute()
        rows = {"shape": [], "statistic": [], "df": [], "pvalue": []}

        def _add(name, stat, df, pval):
            stat = np.atleast_1d(np.asarray(stat)).ravel()
            pval = np.atleast_1d(np.asarray(pval)).ravel()
            for s, p in zip(stat, pval):
                rows["shape"].append(name)
                rows["statistic"].append(float(s))
                rows["df"].append(df)
                rows["pvalue"].append(float(p))

        _add("total_chi2", result.T, result.T_df, result.T_pvalue)
        for name in result.contrast_names:
            c = result.components[name]
            _add(name, c.statistic, c.df, c.pvalue)
        _add("residual", result.residual.statistic, result.residual.df, result.residual.pvalue)

        return pl.DataFrame(rows)
