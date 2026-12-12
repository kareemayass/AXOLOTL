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
        _labels(labels, len(x))
        centered = np.empty_like(x)
        for key in np.unique(labels):
            mask = labels == key
            block = x[mask]
            residual = block - block.mean(0)
            residual[:, np.ptp(block, axis=0) == 0] = 0
            centered[mask] = residual
    return centered.T @ centered / len(x)


def _denominator(c: np.ndarray) -> np.ndarray:
    if (
        c.ndim != 2
        or c.shape[0] != c.shape[1]
        or not np.isfinite(c).all()
        or (c.diagonal() < 0).any()
    ):
        raise ValueError("invalid covariance")
    s = np.sqrt(c.diagonal())
    return np.outer(s, s)


def eligible_pairs(c: np.ndarray) -> np.ndarray:
    """Pearson denominator eligibility before diagonal or common-mask restrictions."""
    return _denominator(c) > 1e-24


def association(c: np.ndarray) -> np.ndarray:
    """Pearson correlation with undefined SD products marked NaN."""
    den = _denominator(c)
    return np.divide(c, den, out=np.full_like(c, np.nan), where=den > 1e-24)


def validate_law(x: np.ndarray, w: np.ndarray) -> None:
    """Require finite feature rows and a float64 probability vector in the same order."""
    if (
        x.ndim != 2
        or not x.size
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or w.shape != (len(x),)
        or w.dtype != np.float64
        or not np.isfinite(w).all()
        or (w < 0).any()
        or abs(w.sum() - 1) > 1e-12
    ):
        raise ValueError("invalid weighted population")


def feature_statistics(x: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted mean, population variance and exact zero mass in supplied coordinates."""
    validate_law(x, w)
    mean = w @ x
    variance = w @ ((x - mean) ** 2)
    variance[np.ptp(x[w > 0], axis=0) == 0] = 0
    return dict(mean=mean, variance=variance, zero_mass=w @ (x == 0))


def weighted_covariance(x: np.ndarray, w: np.ndarray, *, labels: np.ndarray | None) -> np.ndarray:
    """Centre by mass within each group and retain original group masses."""
    validate_law(x, w)
    if labels is not None:
        _labels(labels, len(x))
    z = np.zeros_like(x)
    for key in [None] if labels is None else np.unique(labels):
        ix = w > 0 if labels is None else (labels == key) & (w > 0)
        if not ix.any():
            continue
        rows = x[ix]
        residual = rows - (w[ix] @ rows) / w[ix].sum()
        residual[:, np.ptp(rows, axis=0) == 0] = 0
        z[ix] = residual * np.sqrt(w[ix, None])
    return z.T @ z


def _labels(labels: np.ndarray, n: int) -> None:
    if (
        labels.shape != (n,)
        or labels.dtype.kind not in "iufUSO"
        or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
        or (
            labels.dtype.kind in "OUS"
            and not all(isinstance(v, (str, bytes)) and v for v in labels)
        )
    ):
        raise ValueError("expected aligned original group labels")


def paired_changes(start: np.ndarray, end: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize matched signed increments in the caller's common coordinate system."""
    if start.shape != end.shape:
        raise ValueError("different paired axes")
    validate_law(start, w)
    validate_law(end, w)
    delta = end - start
    moments = feature_statistics(delta, w)
    return dict(change=delta, mean=moments["mean"], std=np.sqrt(moments["variance"]))
