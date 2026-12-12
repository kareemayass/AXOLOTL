"""One full-support feature at a time, with persistent assignments across progress."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline

from ..auxiliary import assigned_ranks
from ..marginals import hurdle_quantile, intervals, positive_quantile


@dataclass(frozen=True)
class FeaturePath:
    """Prepared feature in coupling order. Treat stored arrays as read-only."""

    weights: np.ndarray
    bounds: tuple[np.ndarray, ...]
    endpoint_ranks: tuple[np.ndarray, np.ndarray]
    zero: tuple[float, float]
    quantiles: tuple[Callable, Callable]
    modes: np.ndarray | None
    xi: np.ndarray
    noise: np.ndarray
    anchored: bool
    midranks: tuple[np.ndarray, np.ndarray]

    def prescribed(self, t: float, u: np.ndarray) -> np.ndarray:
        """Evaluate the prescribed marginal at probabilities u."""
        return hurdle_quantile(t, u, self.zero, self.quantiles)

    def _coordinates(self, t: float, s: float, corrected: bool) -> tuple[np.ndarray, ...]:
        a, b, c, d = self.bounds
        k = t * (1 - t)
        modes = self.modes if corrected else None
        if self.anchored:
            left = (1 - t) * a + t * c
            right = (1 - t) * b + t * d
            query = left + self.xi * (right - left) + s * self.noise
            if modes is None:
                return left, right, query
            shift = k * (modes[:, 0] + (2 * t - 1) * modes[:, 1])
            return left + shift, right + shift, query + shift
        # Rank bounds store endpoint centres and widths.
        centre = a + t * (c - a)
        width = b + t * (d - b)
        mean = self.weights @ centre
        shifted = centre if modes is None else centre + k * modes
        centered = shifted - self.weights @ shifted
        ref = self.weights @ ((centre - mean) ** 2 + width**2 / 12)
        factor = np.sqrt(ref / (self.weights @ (centered**2 + width**2 / 12)))
        left = mean + factor * (centered - width / 2)
        right = mean + factor * (centered + width / 2)
        return left, right, left + self.xi * (right - left) + s * self.noise

    def ranks(
        self, t: float, cdf: Callable, *, edges: np.ndarray | None = None, corrected: bool = True
    ) -> np.ndarray:
        """Return ranks in requested ordinal order after full mixture correction."""
        if not 0 <= t <= 1:
            raise ValueError("invalid progress")
        w = self.weights
        if edges is not None and (
            edges.ndim != 1
            or edges.dtype.kind not in "iu"
            or (edges < 0).any()
            or (edges >= len(w)).any()
        ):
            raise ValueError("invalid edge ordinals")
        if t in (0, 1):
            u = self.endpoint_ranks[int(t)]
        else:
            s = 0.16 * t * t * (1 - t) * (1 - t)
            left, right, query = self._coordinates(t, s, corrected)
            if (
                s <= 0
                or np.any(right <= left)
                or np.any(left + s == left)
                or np.any(right + s == right)
            ):
                raise ArithmeticError("unresolved auxiliary interval or smoothing")
            u = np.empty_like(w)
            mass = cdf(len(w), left, right, w, s, query, u)
            tol = 1e-7 if self.anchored else 1e-9
            lower, upper = (-1e-7, 1 + 1e-7) if self.anchored else (0, 1 + 1e-12)
            if (
                not np.isfinite(mass)
                or abs(mass - 1) > tol
                or not np.all((u >= lower) & (u <= upper))
            ):
                raise ArithmeticError("invalid mixture CDF")
            if self.anchored:
                np.clip(u, 0, 1, out=u)
        if edges is not None:
            u = u[edges]
        return u

    def evaluate(
        self, t: float, cdf: Callable, *, edges: np.ndarray | None = None, corrected: bool = True
    ) -> np.ndarray:
        """Return raw expression in requested edge order."""
        u = self.ranks(t, cdf, edges=edges, corrected=corrected)
        if not self.anchored and (u > 1).any():
            # Preserve rank production's permitted upper roundoff and spline extrapolation.
            p = (1 - t) * self.zero[0] + t * self.zero[1]
            if p == 1:
                raise ArithmeticError("rank exceeds all-zero support")
            active = u > p
            z = (u[active] - p) / (1 - p)
            q = np.zeros_like(u)
            f, h = self.quantiles
            q[active] = (1 - t) * f(z) + t * h(z)
        else:
            q = self.prescribed(t, u)
        if not np.all(np.isfinite(q) & (q >= 0)):
            raise ArithmeticError("invalid expression")
        return q


def _prepare(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    xi: np.ndarray,
    noise: np.ndarray,
    *,
    scale: float | None = None,
    context: np.ndarray | None = None,
    theta: np.ndarray | None = None,
) -> FeaturePath:
    """Build one column after the caller has verified the ordered parameter binding."""
    if (
        np.any(w <= 0)
        or noise.shape != w.shape
        or not np.all(abs(noise) <= 1)
        or any(v.dtype != np.float64 for v in (xi, noise, w))
    ):
        raise ValueError("expected positive support and float64 assignments")
    a, b = intervals(x, w)
    c, d = intervals(y, w)
    ranks = assigned_ranks(a, b, xi), assigned_ranks(c, d, xi)
    zero = max(b[x == 0], default=0.0), max(d[y == 0], default=0.0)
    quantiles = positive_quantile(x, ranks[0], zero[0]), positive_quantile(y, ranks[1], zero[1])
    c0, c1 = (a + b) / 2, (c + d) / 2
    if scale is None:
        bounds = c0, b - a, c1, d - c
        if context is not None:
            raise ValueError("unexpected rank context")
    else:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid feature scale")
        bounds = (
            x / scale + 0.01 * a,
            x / scale + 0.01 * b,
            y / scale + 0.01 * c,
            y / scale + 0.01 * d,
        )
    modes = None
    if theta is not None:
        basis = rank_basis(c0, c1, w)
        if scale is not None:
            if (
                context is None
                or context.ndim != 2
                or len(context) != len(w)
                or not np.isfinite(context).all()
            ):
                raise ValueError("invalid context")
            basis = np.column_stack((basis, context))
        expected = (basis.shape[1], 2) if scale is not None else (36,)
        if theta.shape != expected or not np.isfinite(theta).all():
            raise ValueError("invalid coefficient axes")
        modes = basis @ theta
    return FeaturePath(
        w, bounds, ranks, zero, quantiles, modes, xi, noise, scale is not None, (c0, c1)
    )


def rank_basis(c0: np.ndarray, c1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted-centred tensor spline design on aligned endpoint midranks."""
    spline = BSpline(np.r_[[0.0] * 4, 1 / 3, 2 / 3, [1.0] * 4], np.eye(6), 3)
    basis = (spline(c0)[:, :, None] * spline(c1)[:, None, :]).reshape(len(w), 36)
    basis -= w @ basis
    return basis
