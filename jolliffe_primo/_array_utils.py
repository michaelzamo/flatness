"""Array-backend-agnostic helpers (numpy / dask.array / xarray).

The decomposition core is written against a small subset of the array
API (elementwise ops, `sum`, `tensordot`, broadcasting) that numpy and
dask.array share, so the same code path handles both backends. xarray
support is a thin, optional layer on top (see `xr_compat.py`): this
module only provides detection helpers so the public, dispatching
functions (`rank_histogram`, `pool_counts`, `chi2_decompose`,
`benjamini_hochberg`) can recognise xr.DataArray input and hand off to
that layer, without xarray ever being a hard dependency.
"""
from __future__ import annotations

import numpy as np

try:
    import dask.array as da

    _HAS_DASK = True
except ImportError:  # pragma: no cover - dask is a hard dependency, but be defensive
    da = None
    _HAS_DASK = False

try:
    import xarray as xr

    _HAS_XARRAY = True
except ImportError:  # xarray is optional
    xr = None
    _HAS_XARRAY = False


def is_dask(x) -> bool:
    """True if x is a dask.array.Array."""
    return _HAS_DASK and isinstance(x, da.Array)


def is_xarray(x) -> bool:
    """True if x is an xr.DataArray (xarray is an optional dependency;
    always False if it is not installed)."""
    return _HAS_XARRAY and isinstance(x, xr.DataArray)


def get_array_namespace(x):
    """Return the array module (numpy or dask.array) matching x.

    Not meant for xr.DataArray: unwrap with `.data` first (xarray
    itself dispatches numpy/dask operations internally).
    """
    return da if is_dask(x) else np


def compute(x):
    """Materialize any dask-backed data to numpy.

    - xr.DataArray: computed in place if dask-backed, returned as-is
      (still an xr.DataArray, dims/coords preserved) otherwise.
    - dask.array.Array: computed to a numpy array.
    - anything else (numpy arrays, plain numbers): passed through
      `np.asarray`.
    """
    if is_xarray(x):
        return x.compute() if is_dask(x.data) else x
    if is_dask(x):
        return x.compute()
    return np.asarray(x)
