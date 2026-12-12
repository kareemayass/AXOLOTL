"""Equally sampled configuration statistics; genes occupy the second matrix axis."""

import numpy as np


def covariance(x: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    """Population covariance after pooled or within-group centering, denominator N."""
    if x.ndim != 2 or not len(x) or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("expected a finite float64 configuration-by-feature matrix")
    if labels is None:
        centered = x - x.mean(0)
        centered[:, np.ptp(x, axis=0) == 0] = 0
    else:
        if labels.shape != (len(x),):
            raise ValueError("group labels must align with configurations")
        centered = np.empty_like(x)
        for key in np.unique(labels):
            mask = labels == key
            block = x[mask]
            residual = block - block.mean(0)
            residual[:, np.ptp(block, axis=0) == 0] = 0
            centered[mask] = residual
    return centered.T @ centered / len(x)


def association(c: np.ndarray) -> np.ndarray:
    """Pearson matrix; use archived SD-product validity cutoff."""
    s = np.sqrt(c.diagonal())
    den = np.outer(s, s)
    return np.divide(c, den, out=np.full_like(c, np.nan), where=den > 1e-24)


def programme(c: np.ndarray, scale: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    """Variance of the raw equal-gene mean: diagonal and signed cross-gene terms."""
    raw = c[np.ix_(idx, idx)] * np.outer(scale[idx], scale[idx]) / len(idx) ** 2
    diagonal = float(np.trace(raw))
    cross = float(2 * np.triu(raw, 1).sum())
    return diagonal, cross, diagonal + cross


def chord_rms(x: np.ndarray, chord: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Per-configuration RMS across genes, in endpoint-scaled expression units."""
    if (
        x.shape != chord.shape
        or x.ndim != 2
        or scale.shape != (x.shape[1],)
        or not np.all(scale > 0)
    ):
        raise ValueError("invalid chord, scale or configuration axes")
    return np.sqrt(np.mean(((x - chord) / scale) ** 2, axis=1))
