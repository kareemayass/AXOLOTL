"""Persistent auxiliary draws in one feature's ordered edge axis."""

import numpy as np


def sample_auxiliaries(
    size: int, uniform: np.random.Generator, triangular: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one uniform and one difference of independent uniforms per edge."""
    if type(size) is not int or size < 1:
        raise ValueError("expected a positive edge count")
    xi = uniform.random(size)
    return xi, triangular.random(size) - triangular.random(size)


def assigned_ranks(lower: np.ndarray, upper: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Apply the same stored within-interval fractions to either endpoint."""
    if (
        lower.ndim != 1
        or not lower.size
        or lower.shape != upper.shape
        or lower.shape != xi.shape
        or not np.all((0 <= lower) & (lower <= upper) & (upper <= 1) & (0 <= xi) & (xi < 1))
    ):
        raise ValueError("invalid rank intervals or uniform assignments")
    return lower + xi * (upper - lower)
