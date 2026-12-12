"""Weighted one-feature empirical laws and continuous hurdle quantiles."""

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator


def _validate(x: np.ndarray, w: np.ndarray) -> None:
    if (
        x.ndim != 1
        or not x.size
        or x.shape != w.shape
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or w.dtype != np.float64
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-12
    ):
        raise ValueError("expected finite values and aligned float64 probability masses")


def _check_support(upper: np.ndarray) -> None:
    """Distinct positive-mass values must each occupy a nonempty interval ending by one."""
    if upper[0] <= 0 or np.any(upper[1:] <= upper[:-1]):
        raise ValueError("unresolved cumulative probability interval")


def intervals(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted empirical rank interval for each edge, pooling exact ties."""
    _validate(x, w)
    order = np.argsort(x, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(x[order])) + 1]
    mass = np.add.reduceat(w[order], start)
    bounds = np.r_[0.0, np.cumsum(mass)]
    positive = np.flatnonzero(mass > 0)
    # Close the last atom at one, including any trailing zero-mass groups.
    bounds[positive[-1] + 1 :] = 1.0
    _check_support(bounds[positive + 1])
    group = np.empty_like(order)
    group[order] = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(x)]))
    return bounds[group], bounds[group + 1]


def positive_quantile(x: np.ndarray, u: np.ndarray, p: float) -> CubicHermiteSpline:
    """Rebuild the frozen endpoint positive-expression quantile at assigned ranks."""
    if (
        x.ndim != 1
        or not x.size
        or x.shape != u.shape
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not np.isfinite(u).all()
        or ((u < 0) | (u > 1)).any()
        or not 0 <= p <= 1
        or (p == 1) != bool(np.all(x == 0))
        or (u[x == 0] > p).any()
    ):
        raise ValueError("invalid expression, assigned ranks or zero probability")
    mask = x > 0
    ranks = (u[mask] - p) / (1 - p)
    order = np.argsort(ranks)
    knots = np.r_[0.0, ranks[order], 1.0]
    values = np.r_[0.0, x[mask][order], x.max()]
    if np.any(np.diff(values) < 0) or np.any(np.diff(knots) <= 0):
        raise ValueError("invalid frozen marginal knots")
    derivative = PchipInterpolator(knots, values).derivative()(knots)
    derivative[0] = 0
    return CubicHermiteSpline(knots, values, derivative)


def midranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Return each tied atom's interval midpoint in input order."""
    lower, upper = intervals(x, w)
    return (lower + upper) / 2


def empirical_quantile(x: np.ndarray, w: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate the left inverse on [0,1], extending the minimum to zero."""
    _validate(x, w)
    if not np.isfinite(u).all() or ((u < 0) | (u > 1)).any():
        raise ValueError("invalid quantile probabilities")
    order = np.argsort(x, kind="stable")
    order = order[w[order] > 0]
    cum = np.cumsum(w[order])
    cum[-1] = 1.0
    # Preserve row-wise summation, but only distinct values need distinct bounds.
    values = x[order]
    ends = np.r_[values[1:] != values[:-1], True]
    cum = cum[ends]
    _check_support(cum)
    return values[ends][np.searchsorted(cum, u, side="left")]


def zero_mass(p0: float, p1: float, t: float) -> float:
    """Interpolate endpoint probabilities of exact zero at progress t."""
    if not (0 <= p0 <= 1 and 0 <= p1 <= 1 and 0 <= t <= 1):
        raise ValueError("expected probabilities and progress in [0,1]")
    return (1 - t) * p0 + t * p1


def hurdle_quantile(
    t: float,
    u: np.ndarray,
    zero: tuple[float, float],
    quantiles: tuple[CubicHermiteSpline, CubicHermiteSpline],
) -> np.ndarray:
    """Evaluate a pair of endpoint positive quantiles above the interpolated zero mass."""
    p = zero_mass(*zero, t)
    if not np.isfinite(u).all() or ((u < 0) | (u > 1)).any():
        raise ValueError("invalid quantile probabilities")
    out = np.zeros(u.shape, dtype=np.float64)
    active = u > p
    if active.any():
        z = np.clip((u[active] - p) / (1 - p), 0, 1)
        f, h = quantiles
        out[active] = (1 - t) * f(z) + t * h(z)
    return out
