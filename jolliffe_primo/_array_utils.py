"""Array-backend-agnostic helpers (numpy / dask.array).

The decomposition core is written against a small subset of the array
API (elementwise ops, `sum`, `tensordot`, broadcasting) that numpy and
dask.array share, so the same code path handles both backends.
"""
from __future__ import annotations

import numpy as np

try:
    import dask.array as da

    _HAS_DASK = True
except ImportError:  # pragma: no cover - dask is a hard dependency, but be defensive
    da = None
    _HAS_DASK = False


def is_dask(x) -> bool:
    """True if x is a dask.array.Array."""
    return _HAS_DASK and isinstance(x, da.Array)


def get_array_namespace(x):
    """Return the array module (numpy or dask.array) matching x."""
    return da if is_dask(x) else np


def compute(x):
    """Materialize a dask array to numpy; no-op (but still np.asarray'd)
    for anything else, including plain numbers and numpy arrays."""
    if is_dask(x):
        return x.compute()
    return np.asarray(x)
