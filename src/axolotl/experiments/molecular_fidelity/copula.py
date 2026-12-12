"""Benchmark assignment stream and fitted rank midpoint."""

from ...copulas.forward import _prepare
from ..sampling import benchmark_draws


def midpoint(x, y, w, theta, j, n_genes, cdf):
    """Evaluate the full fitted rank population before sampling panel rows."""
    path = _prepare(x, y, w, *benchmark_draws(j, n_genes, len(w)), theta=theta)
    return path.evaluate(0.5, cdf)
