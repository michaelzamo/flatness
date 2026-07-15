"""Named contrast vectors for the Jolliffe-Primo chi-square decomposition.

Formulas for "linear" (bias/trend), "ends" (over/under-dispersion),
"v_shape" and "u_shape" (convexity) follow Jolliffe & Primo (2008,
Mon. Wea. Rev., Appendix A and Table A1). The "wave" contrast follows
Zamo, Bel & Mestre (2021, J. R. Stat. Soc. Series C, 70.1: 202-225),
built by Gram-Schmidt of a sine wave against the linear (slope)
contrast.

All built-in contrasts are, by construction, orthogonal to the
constant vector (they sum to zero), so they live directly in the
(k-1)-dimensional "deviation from flatness" subspace used by the
decomposition; no explicit handling of the constant direction is
needed elsewhere in the package.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence, Union

import numpy as np

ContrastLike = Union[str, np.ndarray]

_REGISTRY: dict[str, Callable[[int], np.ndarray]] = {}


def register_contrast(name: str, builder) -> None:
    """Register a named contrast, resolvable by string in `ContrastSet`.

    Parameters
    ----------
    name:
        Name used to refer to this contrast.
    builder:
        Either a callable `k -> np.ndarray` of length k (preferred,
        works for any k), or a fixed 1-D array (only valid for the
        specific k it was built for; a `ValueError` is raised if used
        with a different k).
    """
    if callable(builder):
        _REGISTRY[name] = builder
    else:
        vec = np.asarray(builder, dtype=float)

        def _fixed(k: int, _vec=vec, _name=name) -> np.ndarray:
            if k != _vec.size:
                raise ValueError(
                    f"Contrast '{_name}' was registered as a fixed vector of "
                    f"length {_vec.size}, but k={k} was requested."
                )
            return _vec.copy()

        _REGISTRY[name] = _fixed


def known_contrasts() -> list[str]:
    """Names currently available in the registry (built-in + any custom
    contrast registered via `register_contrast`)."""
    return sorted(_REGISTRY)


def get_contrast(name: str, k: int) -> np.ndarray:
    """Build the vector for a registered contrast by name, for a given k.

    Equivalent to what `ContrastSet` resolves internally, but usable
    standalone to inspect a contrast without building a full set.

    Raises
    ------
    KeyError
        If `name` is not in `known_contrasts()`.
    """
    if name not in _REGISTRY:
        raise KeyError(f"Unknown contrast '{name}'. Known: {known_contrasts()}.")
    return np.asarray(_REGISTRY[name](k), dtype=float)


@dataclass
class ContrastCheck:
    """Result of `check_contrast`: the measured sum and L2 norm of a
    vector, and whether each of the two defining properties of a
    contrast holds within tolerance."""

    sum: float
    norm: float
    zero_sum: bool
    unit_norm: bool

    @property
    def is_valid(self) -> bool:
        return self.zero_sum and self.unit_norm

    def __bool__(self) -> bool:
        return self.is_valid


def check_contrast(vector, atol: float = 1e-8) -> ContrastCheck:
    """Check whether `vector` satisfies the two defining properties of a
    contrast: its components sum to zero, and it has unit L2 norm.

    Parameters
    ----------
    vector:
        1-D array-like to check.
    atol:
        Absolute tolerance used for both checks.

    Returns
    -------
    ContrastCheck
        Truthy (`bool(result)` / `result.is_valid`) iff both properties
        hold within `atol`. Also exposes the measured `sum` and `norm`
        for diagnostics.

    Examples
    --------
    >>> check_contrast(linear_contrast(5)).is_valid
    True
    >>> check_contrast([1.0, -1.0, 0.0]).is_valid  # sums to 0 but norm != 1
    False
    """
    v = np.asarray(vector, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"Expected a 1-D vector, got shape {v.shape}.")
    s = float(np.sum(v))
    n = float(np.linalg.norm(v))
    return ContrastCheck(
        sum=s,
        norm=n,
        zero_sum=abs(s) <= atol,
        unit_norm=abs(n - 1.0) <= atol,
    )


def is_contrast(vector, atol: float = 1e-8) -> bool:
    """Convenience boolean wrapper around `check_contrast`."""
    return check_contrast(vector, atol=atol).is_valid


# --------------------------------------------------------------------------
# Built-in contrasts (Jolliffe & Primo 2008, Table A1 and Appendix A)
# --------------------------------------------------------------------------

def _unit_norm(v: np.ndarray) -> np.ndarray:
    """Rescale a zero-sum vector to unit L2 norm (i.e. turn a proportional
    "shape" vector into a proper contrast)."""
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        raise ValueError("Cannot normalize a (near-)zero vector into a contrast.")
    return v / norm


def _linear_ab(k: int) -> tuple[float, float]:
    if k % 2 == 1:
        h = (k - 1) // 2
        return -float(h), 1.0
    h = k // 2
    return -float(2 * h - 1), 2.0


def linear_contrast(k: int) -> np.ndarray:
    """Sensitive to a linear trend / bias in the histogram.

    Returns a proper contrast: sums to zero and has unit L2 norm.
    """
    a, b = _linear_ab(k)
    v = a + b * np.arange(k, dtype=float)
    return _unit_norm(v)


def _ends_ab(k: int) -> tuple[float, float]:
    if k % 2 == 1:
        h = (k - 1) // 2
        return float(2 * h - 1), 2.0
    h = k // 2
    return float(h - 1), 1.0


def ends_contrast(k: int) -> np.ndarray:
    """Contrasts the two end bins against all middle bins; sensitive to
    over- or under-dispersion concentrated at the extremes.

    Returns a proper contrast: sums to zero and has unit L2 norm.
    """
    if k < 3:
        raise ValueError("Ends contrast requires k >= 3.")
    a, b = _ends_ab(k)
    v = np.full(k, -b, dtype=float)
    v[0] = a
    v[-1] = a
    return _unit_norm(v)


def v_shape_contrast(k: int) -> np.ndarray:
    """Sensitive to a V- or inverted-V-shaped deviation spread across all
    bins (over/under-dispersion not concentrated only at the ends).

    Returns a proper contrast: sums to zero and has unit L2 norm.
    """
    if k % 2 == 1:
        h = (k - 1) // 2
        a, b = float(h) ** 2, float(2 * h + 1)
        i = np.arange(h + 1, dtype=float)
        half = a - i * b  # length h+1, includes the centre bin once
        v = np.concatenate([half[:-1], half[::-1]])
    else:
        h = k // 2
        a, b = float(h - 1), 2.0
        i = np.arange(h, dtype=float)
        half = a - i * b  # length h
        v = np.concatenate([half, half[::-1]])
    return _unit_norm(v)


def u_shape_contrast(k: int) -> np.ndarray:
    """Quadratic ("U-shaped") contrast, an alternative to `ends`/`v_shape`
    for convexity, following the Discussion section of Jolliffe & Primo.

    Returns a proper contrast: sums to zero and has unit L2 norm.
    """
    if k % 2 == 1:
        h = (k - 1) // 2
        beta = h * (h + 1) / 3.0
        pos = np.arange(-h, h + 1, dtype=float)
    else:
        h = k // 2
        beta = (4 * h ** 2 - 1) / 3.0
        pos = np.arange(-(2 * h - 1), 2 * h, 2, dtype=float)
    v = pos ** 2 - beta
    return _unit_norm(v)


def wave_contrast(k: int) -> np.ndarray:
    """"Tilde"-shaped deviation (Zamo, Bel & Mestre 2021): a sine wave
    made orthogonal to the linear contrast via Gram-Schmidt."""
    if k < 4:
        raise ValueError("Wave contrast requires k >= 4.")
    t = 2.0 * np.pi * np.arange(k) / (k - 1)
    base = np.sin(t)
    base[0] = 0.0
    base[-1] = 0.0
    slope = linear_contrast(k)
    slope_hat = slope / np.linalg.norm(slope)
    base = base - np.dot(base, slope_hat) * slope_hat
    norm = np.linalg.norm(base)
    if norm < 1e-12:
        raise ValueError("Wave contrast degenerated to zero for this k.")
    return base / norm


register_contrast("linear", linear_contrast)
register_contrast("slope", linear_contrast)  # alias (Zamo et al. terminology)
register_contrast("ends", ends_contrast)
register_contrast("v_shape", v_shape_contrast)
register_contrast("u_shape", u_shape_contrast)
register_contrast("convexity", u_shape_contrast)  # alias
register_contrast("wave", wave_contrast)


class ContrastCollinearityError(ValueError):
    """Raised when a requested contrast is (numerically) collinear with
    contrasts already selected: it cannot be added while preserving
    orthonormality, which breaks the asymptotic independence of the
    resulting u_r / chi-square components."""


class ContrastAdjustedWarning(UserWarning):
    """Warned when a requested shape vector was not orthogonal to
    earlier contrasts in the same `ContrastSet` and had to be adjusted
    via Gram-Schmidt: the shape actually tested may differ from the
    one you intended. See the warning message for how much it moved
    (cosine similarity / angle with the originally requested vector)."""


class ContrastSet:
    """An ordered, orthonormalised set of contrast vectors of length k.

    Every requested vector is Gram-Schmidt orthogonalised against all
    previously added vectors, *whether or not it was already
    orthogonal to them*: its projection onto each earlier (orthonormal)
    vector is subtracted before it is renormalised to unit length. If a
    vector is already orthogonal to the earlier ones, this subtraction
    is a no-op (zero projection) and the vector is kept as-is (up to
    renormalisation). If it is not, it is corrected in place so that
    the final set is truly orthonormal.

    The only case this cannot resolve is when a vector is *exactly
    collinear* with the subspace already spanned by earlier vectors:
    after removing all projections nothing remains, and no direction
    is left to turn into a new, independent contrast. That is the only
    situation in which `ContrastCollinearityError` is raised; mere
    non-orthogonality (e.g. Jolliffe & Primo note that `ends` and
    `v_shape` are not mutually orthogonal) is corrected silently, not
    rejected.

    Also, if an input vector is not itself a proper contrast (its
    components do not sum to zero and/or its L2 norm is not one), it
    is first corrected (centered to zero-sum, then rescaled to unit
    norm) before Gram-Schmidt is applied. This does not change the
    "shape" (relative pattern) of the vector, only its offset and
    scale. A `ContrastAdjustedWarning` is issued in this case too.

    Parameters
    ----------
    shapes:
        Sequence of contrast names (resolved through the registry)
        and/or raw 1-D arrays of length k. Order matters: Gram-Schmidt
        is applied sequentially, so if two requested shapes are not
        mutually orthogonal, the *later* one in the list is the one
        that gets adjusted (e.g. `ends` combined with `v_shape`: the
        second one in the list absorbs the correction, either can be
        combined with `linear` without any adjustment since both are
        already orthogonal to it).
    k:
        Number of bins/classes.
    tol:
        Norm threshold below which a vector is considered to have
        collapsed onto the span of the previous ones (true
        collinearity, not mere non-orthogonality).
    warn_tol:
        A `ContrastAdjustedWarning` is issued whenever a requested
        shape's direction, after Gram-Schmidt, differs from its
        originally requested direction by more than `warn_tol` in
        cosine similarity (i.e. it was not already orthogonal to the
        earlier shapes and had to be corrected). Set to `None` to
        disable this check.
    """

    def __init__(
        self,
        shapes: Sequence[ContrastLike],
        k: int,
        tol: float = 1e-8,
        warn_tol: float | None = 1e-6,
    ):
        if k < 2:
            raise ValueError("k must be >= 2.")
        if len(shapes) == 0:
            raise ValueError("At least one contrast shape must be given.")
        if len(shapes) > k - 1:
            raise ValueError(
                f"At most k-1={k - 1} independent contrasts are available for k={k} bins."
            )

        names: list[str] = []
        raw: list[np.ndarray] = []
        for i, shape in enumerate(shapes):
            if isinstance(shape, str):
                if shape not in _REGISTRY:
                    raise KeyError(
                        f"Unknown contrast '{shape}'. Known: {known_contrasts()}. "
                        "Pass a raw np.ndarray of length k for a custom contrast."
                    )
                vec = np.asarray(_REGISTRY[shape](k), dtype=float)
                names.append(shape)
            else:
                vec = np.asarray(shape, dtype=float)
                if vec.shape != (k,):
                    raise ValueError(
                        f"Custom contrast at position {i} has shape {vec.shape}, "
                        f"expected ({k},)."
                    )
                names.append(f"custom_{i}")
            contrast_check_result = check_contrast(vec)
            if not contrast_check_result.is_valid:
                warnings.warn(
                    f"Vector '{names[i]}' is not a contrast (components' sum: "
                    f"{contrast_check_result.sum}, vector norm: "
                    f"{contrast_check_result.norm}). It has been adjusted.",
                    ContrastAdjustedWarning,
                    stacklevel=2,
                )
                centered = vec - contrast_check_result.sum / len(vec)
                vec = _unit_norm(centered)  # norm recomputed AFTER centering
            raw.append(vec)

        L = np.empty((len(raw), k), dtype=float)
        for r, vec in enumerate(raw):
            raw_norm = np.linalg.norm(vec)
            if raw_norm < tol:
                raise ValueError(f"Contrast '{names[r]}' is the zero vector.")
            requested_direction = vec / raw_norm

            v = vec.astype(float).copy()
            for s in range(r):
                v -= np.dot(v, L[s]) * L[s]
            norm = np.linalg.norm(v)
            if norm < tol:
                raise ContrastCollinearityError(
                    f"Contrast '{names[r]}' is collinear with earlier contrasts "
                    f"{names[:r]} after Gram-Schmidt (residual norm={norm:.2e}). "
                    "Reorder the shapes, or drop one of them."
                )
            L[r] = v / norm

            if warn_tol is not None and r > 0:
                cos_sim = float(np.dot(requested_direction, L[r]))
                if abs(cos_sim - 1.0) > warn_tol:
                    angle_deg = np.degrees(np.arccos(np.clip(abs(cos_sim), -1.0, 1.0)))
                    warnings.warn(
                        f"Contrast '{names[r]}' was not orthogonal to the earlier "
                        f"contrast(s) {names[:r]} and was adjusted via Gram-Schmidt "
                        f"(cosine similarity with the originally requested shape: "
                        f"{cos_sim:.4f}, ~{angle_deg:.1f}\N{DEGREE SIGN} away from it). "
                        "The shape actually tested for this component may therefore "
                        "differ from what you intended; reorder the `shapes` list, "
                        "or inspect the adjusted vector via `contrast_set.L` / "
                        "`describe_contrasts`.",
                        ContrastAdjustedWarning,
                        stacklevel=2,
                    )

        self.k = k
        self.names = names
        self.L = L  # shape (m, k); rows orthonormal, each a contrast

    def __len__(self) -> int:
        return len(self.names)

    def __repr__(self) -> str:
        return f"ContrastSet(k={self.k}, shapes={self.names})"
