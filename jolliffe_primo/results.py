"""Result containers for the Jolliffe-Primo chi-square decomposition."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from ._array_utils import compute as _compute
from ._array_utils import is_xarray


@dataclass
class ComponentResult:
    """Statistic, degrees of freedom and p-value for a single contrast
    (or the residual). `statistic` and `pvalue` may be numpy, dask, or
    (if xarray is installed and the input `counts` was an
    `xr.DataArray`) `xr.DataArray`, with shape/dims equal to the batch
    shape of the input counts (i.e. `counts.shape[:-1]` / all
    dimensions except the bin one)."""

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
        """Materialize all (possibly dask-backed) arrays to numpy,
        returning a new `DecompositionResult`. No-op cost for numpy
        (or already-materialized xarray) inputs. xr.DataArray fields
        stay xr.DataArray (dims/coords preserved), only their
        underlying dask data (if any) is computed."""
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

        If the result is backed by `xr.DataArray` (i.e. `counts` was
        an `xr.DataArray`), the original dimensions/coordinates are
        expanded into their own columns (e.g. `lat`, `lon`, `time`)
        instead of being flattened away -- see `to_dataset()` for a
        native `xr.Dataset` instead of a flat table.

        For plain numpy/dask-backed results with batched input (counts
        with leading dimensions beyond the bin axis), all batch
        elements are flattened row-major into repeated blocks of rows,
        in the same order for every shape; for per-location
        bookkeeping in that case, keep track of the batch shape
        yourself (`result.T.shape`), or use xarray input instead.
        """
        result = self.compute()
        if is_xarray(result.T):
            return _xr_summary(result)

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

    def to_dataset(self):
        """Assemble all fields into a single `xr.Dataset`, with data
        variables `T`, `T_pvalue`, `<shape>_statistic`,
        `<shape>_pvalue` (one pair per requested contrast),
        `residual_statistic`, `residual_pvalue` -- all sharing the
        original coordinates of the input `counts` (minus the bin
        dimension).

        Requires the result to be backed by `xr.DataArray`, i.e. built
        via `chi2_decompose`/`FlatnessTest.fit` on `xr.DataArray`
        input.
        """
        if not is_xarray(self.T):
            raise TypeError(
                "to_dataset() requires xarray-backed results: pass an "
                "xr.DataArray as `counts` to chi2_decompose/FlatnessTest.fit."
            )
        import xarray as xr

        result = self.compute()
        data_vars = {"T": result.T, "T_pvalue": result.T_pvalue}
        for name, c in result.components.items():
            data_vars[f"{name}_statistic"] = c.statistic
            data_vars[f"{name}_pvalue"] = c.pvalue
        data_vars["residual_statistic"] = result.residual.statistic
        data_vars["residual_pvalue"] = result.residual.pvalue
        return xr.Dataset(data_vars)


def _xr_summary(result: DecompositionResult) -> pl.DataFrame:
    """Build a tidy polars table from xarray-backed results, expanding
    the original coordinates into columns."""
    frames = []

    def _add(name, stat, df, pval):
        ds = stat.to_dataset(name="statistic")
        ds["pvalue"] = pval
        pdf = ds.to_dataframe().reset_index()
        # Build via plain numpy columns rather than pl.from_pandas(pdf):
        # pl.from_pandas requires pyarrow for non-"simple" dtypes (e.g.
        # string/object coordinate columns), which we don't want to add
        # as a hard dependency just for this.
        frame = pl.DataFrame({col: pdf[col].to_numpy() for col in pdf.columns})
        frame = frame.with_columns(pl.lit(name).alias("shape"), pl.lit(df).alias("df"))
        frames.append(frame)

    _add("total_chi2", result.T, result.T_df, result.T_pvalue)
    for name in result.contrast_names:
        c = result.components[name]
        _add(name, c.statistic, c.df, c.pvalue)
    _add("residual", result.residual.statistic, result.residual.df, result.residual.pvalue)

    return pl.concat(frames, how="diagonal")
