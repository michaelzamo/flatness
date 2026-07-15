"""jolliffe_primo: flatness tests for rank (and other) histograms via
decomposition of the chi-square goodness-of-fit statistic.

References
----------
Jolliffe, I. T., & Primo, C. (2008). Evaluating rank histograms using
decompositions of the chi-square test statistic. Monthly Weather
Review, 136(6), 2133-2139.

Zamo, Michaël, Liliane Bel, and Olivier Mestre. "Sequential aggregation
of probabilistic forecasts—Application to wind speed ensemble
forecasts." Journal of the Royal Statistical Society Series C:
Applied Statistics 70.1 (2021): 202-225.
"""
from .api import FlatnessTest, compare_decompositions, describe_contrasts
from .contrasts import (
    ContrastAdjustedWarning,
    ContrastCheck,
    ContrastCollinearityError,
    ContrastSet,
    check_contrast,
    ends_contrast,
    get_contrast,
    is_contrast,
    known_contrasts,
    linear_contrast,
    register_contrast,
    u_shape_contrast,
    v_shape_contrast,
    wave_contrast,
)
from .decomposition import chi2_decompose
from .multitest import benjamini_hochberg
from .rankhist import pool_counts, rank_histogram
from .results import ComponentResult, DecompositionResult

try:
    from .xr_compat import chi2_decompose_xr, pool_counts_xr, rank_histogram_xr

    _HAS_XARRAY = True
except ImportError:
    _HAS_XARRAY = False

__version__ = "0.1.0"

__all__ = [
    "ContrastSet",
    "ContrastCollinearityError",
    "ContrastAdjustedWarning",
    "ContrastCheck",
    "check_contrast",
    "is_contrast",
    "register_contrast",
    "known_contrasts",
    "get_contrast",
    "describe_contrasts",
    "linear_contrast",
    "ends_contrast",
    "v_shape_contrast",
    "u_shape_contrast",
    "wave_contrast",
    "rank_histogram",
    "pool_counts",
    "chi2_decompose",
    "ComponentResult",
    "DecompositionResult",
    "FlatnessTest",
    "compare_decompositions",
    "benjamini_hochberg",
]

if _HAS_XARRAY:
    __all__ += ["rank_histogram_xr", "pool_counts_xr", "chi2_decompose_xr"]
