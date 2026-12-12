"""Application-specific programme summaries."""

import numpy as np


def programme(c: np.ndarray, scale: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Variance of the raw equal-gene mean: diagonal and signed cross-gene terms."""
    raw = c[np.ix_(idx, idx)] * np.outer(scale[idx], scale[idx]) / len(idx) ** 2
    diagonal = float(np.trace(raw))
    cross = float(2 * np.triu(raw, 1).sum())
    return diagonal, cross, diagonal + cross
