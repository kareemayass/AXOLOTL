"""Matched linear and anchored columns for the dynamics benchmark."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ...copulas.forward import FeaturePath, _prepare
from ..sampling import benchmark_draws


@dataclass
class Comparison:
    source: np.ndarray
    target: np.ndarray
    path: FeaturePath

    def evaluate(self, t: float, w: np.ndarray, cdf: Callable) -> tuple[np.ndarray, ...]:
        if w is not self.path.weights and not np.array_equal(w, self.path.weights):
            raise ValueError("changed transport masses")
        linear = (1 - t) * self.source + t * self.target
        base = self.path.evaluate(t, cdf, corrected=False)
        return linear, base, base if t in (0, 1) else self.path.evaluate(t, cdf)


def prepare(x, y, w, scale, context, theta, j, features) -> Comparison:
    """Prepare all three benchmark columns with one common marginal state."""
    if theta.shape != (52, 2) or context.shape != (len(w), 16):
        raise ValueError("invalid frozen parameter axes")
    return Comparison(
        x,
        y,
        _prepare(
            x,
            y,
            w,
            *benchmark_draws(j, features, len(w)),
            scale=scale,
            context=context,
            theta=theta,
        ),
    )
