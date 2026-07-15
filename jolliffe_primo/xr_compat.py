"""Optional xarray compatibility layer.

`jolliffe_primo`'s core (`decomposition.py`, `rankhist.py`) is written
against numpy/dask only. This module is a thin layer on top: it
accepts `xr.DataArray` input, delegates the actual computation to that
same numpy/dask core (via `.data`), and wraps the results back into
`xr.DataArray`/`xr.Dataset`, preserving every dimension and coordinate
of the input other than the bin/ensemble-member one.

xarray is NOT a hard dependency of `jolliffe_primo`: this module is
only imported lazily, from inside the public dispatching functions
(`rank_histogram`, `pool_counts`, `chi2_decompose`,
`benjamini_hochberg`), when they detect `xr.DataArray` input. Install
it with `pip install xarray` or `pip install jolliffe_primo[xarray]`.
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

try:
    import xarray as xr
except ImportError as exc:  # pragma: no cover - only reached if mis-imported directly
    raise ImportError(
        "xarray is required for jolliffe_primo.xr_compat. Install it with "
        "`pip install xarray` or `pip install jolliffe_primo[xarray]`."
    ) from exc

from .contrasts import ContrastSet
from .decomposition import _chi2_decompose_array
from .rankhist import _rank_histogram_array
from .results import DecompositionResult


def rank_histogram_xr(
    obs: "xr.DataArray",
    members: "xr.DataArray",
    member_dim: str,
    bin_dim: str = "bin",
    tie_break: str = "random",
    seed: Optional[int] = None,
) -> "xr.DataArray":
    """xarray-aware `rank_histogram`: returns per-observation rank-bin
    weights as a `DataArray`, with a new `bin_dim` dimension appended
    and all of `obs`'s original dimensions/coordinates preserved.

    Parameters
    ----------
    obs, members:
        DataArrays; `members` must have all of `obs`'s dimensions plus
        `member_dim`.
    member_dim:
        Name of the ensemble-member dimension in `members`.
    bin_dim:
        Name to give the new rank-bin dimension in the output.
    tie_break, seed:
        See `jolliffe_primo.rank_histogram`.

    Notes
    -----
    For dask-backed input, this uses `xr.apply_ufunc(..., dask="parallelized")`:
    the ensemble-member dimension is required to sit in a single chunk
    (rechunked automatically if needed). `tie_break="random"` then
    draws independently *per chunk* of the remaining (broadcast)
    dimensions, each using the same base `seed`: reproducible run to
    run, but dependent on the chunking. Use `tie_break="average"` for
    a fully deterministic, chunk-independent result.
    """
    if member_dim not in members.dims:
        raise ValueError(f"member_dim '{member_dim}' not found in members.dims={members.dims}.")
    extra = set(members.dims) - set(obs.dims) - {member_dim}
    if extra:
        raise ValueError(f"members has unexpected extra dimension(s) {extra} not present in obs.")

    k = members.sizes[member_dim] + 1

    weights = xr.apply_ufunc(
        _rank_histogram_array,
        obs,
        members,
        input_core_dims=[[], [member_dim]],
        output_core_dims=[[bin_dim]],
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {bin_dim: k}, "allow_rechunk": True},
        output_dtypes=[float],
        kwargs={"tie_break": tie_break, "seed": seed, "axis": -1},
    )
    weights = weights.assign_coords({bin_dim: np.arange(k)})
    weights.name = "rank_weights"
    return weights


def pool_counts_xr(
    weights: "xr.DataArray",
    dim: Union[str, Sequence[str], None] = None,
    bin_dim: str = "bin",
) -> "xr.DataArray":
    """Pool per-observation rank weights (from `rank_histogram_xr`)
    into bin counts, summing over `dim` (default: every dimension
    except `bin_dim`)."""
    if dim is None:
        dim = [d for d in weights.dims if d != bin_dim]
    counts = weights.sum(dim=dim)
    counts.name = "rank_counts"
    return counts


def chi2_decompose_xr(
    counts: "xr.DataArray",
    contrasts: ContrastSet,
    bin_dim: str = "bin",
    expected: Optional[object] = None,
) -> DecompositionResult:
    """xarray-aware `chi2_decompose`: same statistics as the array
    core, but `T`, each component's `statistic`/`pvalue`, and the
    residual's `statistic`/`pvalue` are returned as `xr.DataArray`,
    preserving every dimension/coordinate of `counts` other than
    `bin_dim`.
    """
    if bin_dim not in counts.dims:
        raise ValueError(
            f"bin_dim '{bin_dim}' not found in counts.dims={counts.dims}. "
            "Pass the correct dimension name explicitly."
        )
    counts_t = counts.transpose(..., bin_dim)
    if counts_t.sizes[bin_dim] != contrasts.k:
        raise ValueError(
            f"counts.sizes['{bin_dim}']={counts_t.sizes[bin_dim]} != contrasts.k={contrasts.k}."
        )
    # A batch-shaped template (all dims/coords of counts_t except bin_dim),
    # reused below to wrap every raw numpy/dask output back into a
    # DataArray. `template` still carries `counts`'s own name/attrs at
    # this point, which _wrap() overrides per output field below so
    # results aren't mislabelled with e.g. counts's own name.
    template = counts_t.isel({bin_dim: 0}, drop=True)

    expected_data = None
    if expected is not None:
        expected_t = expected.transpose(..., bin_dim) if hasattr(expected, "transpose") else expected
        expected_data = expected_t.data if hasattr(expected_t, "data") else expected_t

    raw = _chi2_decompose_array(counts_t.data, contrasts, expected=expected_data)

    def _wrap(arr, out_name):
        da_out = template.copy(data=arr)
        da_out.name = out_name
        da_out.attrs = {}
        return da_out

    components = {
        name: type(comp)(
            statistic=_wrap(comp.statistic, f"{name}_statistic"),
            df=comp.df,
            pvalue=_wrap(comp.pvalue, f"{name}_pvalue"),
        )
        for name, comp in raw.components.items()
    }
    residual = type(raw.residual)(
        statistic=_wrap(raw.residual.statistic, "residual_statistic"),
        df=raw.residual.df,
        pvalue=_wrap(raw.residual.pvalue, "residual_pvalue"),
    )
    return DecompositionResult(
        T=_wrap(raw.T, "T"),
        T_df=raw.T_df,
        T_pvalue=_wrap(raw.T_pvalue, "T_pvalue"),
        components=components,
        residual=residual,
        contrast_names=raw.contrast_names,
        k=raw.k,
    )
