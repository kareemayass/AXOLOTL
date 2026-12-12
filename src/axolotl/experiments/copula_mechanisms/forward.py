"""Matched expression-anchored benchmark midpoints."""

from ...copulas.forward import _prepare
from ..sampling import benchmark_draws


def anchored_midpoints(x, y, w, scale, context, theta, j, features, cdf):
    """Return uncorrected and selected columns in benchmark edge order."""
    if theta.shape != (52, 2) or context.shape != (len(w), 16):
        raise ValueError("invalid frozen parameter axes")
    path = _prepare(
        x, y, w, *benchmark_draws(j, features, len(w)), scale=scale, context=context, theta=theta
    )
    return path.evaluate(0.5, cdf, corrected=False), path.evaluate(0.5, cdf)
