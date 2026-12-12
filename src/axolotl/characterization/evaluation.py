"""Reference comparisons in declared feature order and units."""

import numpy as np
from scipy.stats import wasserstein_distance

from ..population import ordered_ids
from .statistics import feature_statistics, validate_law


def distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Euclidean distances using the benchmark's float64 Gram formula."""
    xx = np.einsum("ij,ij->i", x, x)
    yy = np.einsum("ij,ij->i", y, y)
    return np.sqrt(np.maximum(xx[:, None] + yy - 2 * (x @ y.T), 0))


def _pairs(x, y, wx, wy, block, k, within=False):
    total = 0.0
    support = np.empty(len(x)) if k else None
    best = np.full((len(y), k), np.inf) if k else None
    for i in range(0, len(x), block):
        sl = slice(i, i + block)
        d = distances(x[sl], y)
        if within:
            rows = np.arange(len(d))
            d[rows, i + rows] = 0
        total += d.sum() if wx is None else wx[sl] @ (d @ wy)
        if k:
            candidates = np.concatenate((best, d.T), axis=1)
            candidates.partition(k - 1, axis=1)
            best[:] = candidates[:, :k]
            d.partition(k - 1, axis=1)
            support[sl] = d[:, :k].mean(1)
    return (
        (total / (len(x) * len(y)) if wx is None else total),
        support,
        (best.mean(1) if k else None),
    )


def compare(
    x: np.ndarray,
    y: np.ndarray,
    *,
    features: tuple[str, ...],
    reference_features: tuple[str, ...],
    scale: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray] | None,
    neighbours: int | None,
    block: int = 256,
):
    """Compare raw populations. None weights count every sampled row including duplicates."""
    if (
        x.ndim != 2
        or y.ndim != 2
        or not x.size
        or not y.size
        or ordered_ids(features, x.shape[1]) != ordered_ids(reference_features, y.shape[1])
        or scale.shape != (x.shape[1],)
        or not np.all(scale > 0)
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x, y, scale))
        or (x < 0).any()
        or (y < 0).any()
        or type(block) is not int
        or block < 1
    ):
        raise ValueError("invalid expression axes, scale or block")
    if neighbours is not None and (
        weights is not None
        or type(neighbours) is not int
        or not 0 < neighbours <= min(len(x), len(y))
    ):
        raise ValueError("neighbour benchmark requires sufficient sampled rows")
    wx, wy = (None, None) if weights is None else weights
    a, b = x / scale, y / scale
    if weights is not None:
        validate_law(x, wx)
        validate_law(y, wy)

    def variance(z, w):
        if w is not None:
            return feature_statistics(z, w)["variance"]
        v = z.var(0)
        v[np.ptp(z, axis=0) == 0] = 0
        return v

    def w1(u, v):
        if weights is None and len(u) == len(v):
            return abs(np.sort(u, axis=0) - np.sort(v, axis=0)).mean(0)
        if u.ndim == 1:
            return wasserstein_distance(u, v, wx, wy)
        return np.array([wasserstein_distance(s, t, wx, wy) for s, t in zip(u.T, v.T, strict=True)])

    va, vb = variance(a, wx), variance(b, wy)
    if vb.sum() == 0:
        raise ValueError("zero reference variance")
    gene = w1(a, b)
    totals = x.sum(1), y.sum(1)
    zeros = (x == 0).mean(1), (y == 0).mean(1)
    cross, support, coverage = _pairs(a, b, wx, wy, block, neighbours)
    energy = (
        2 * cross
        - _pairs(a, a, wx, wx, block, None, True)[0]
        - _pairs(b, b, wy, wy, block, None, True)[0]
    )
    scores = dict(
        gene_w1=gene.mean(),
        variance_ratio=va.sum() / vb.sum(),
        total_w1=w1(*totals),
        zero_w1=w1(*zeros),
        energy=energy,
    )
    details = dict(
        gene_w1=gene,
        variance=va,
        reference_variance=vb,
        total=totals[0],
        reference_total=totals[1],
        zero=zeros[0],
        reference_zero=zeros[1],
    )
    if neighbours:
        for name, v in (("support", support), ("coverage", coverage)):
            scores[name + "50"], scores[name + "90"] = np.quantile(v, [0.5, 0.9])
            details[name] = v
    return scores, details


def common_mask(reference: np.ndarray, *others: np.ndarray) -> np.ndarray:
    """Strict upper triangle finite in every supplied Pearson matrix."""
    if (
        reference.ndim != 2
        or reference.shape[0] != reference.shape[1]
        or any(c.shape != reference.shape for c in others)
    ):
        raise ValueError("incompatible correlation axes")
    mask = np.triu(np.isfinite(reference), 1)
    for c in others:
        mask &= np.isfinite(c)
    return mask


def pearson_mae(actual: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    """Evaluate exactly the requested pairs. Undefined selected pairs propagate NaN."""
    if (
        mask.dtype != bool
        or mask.shape != actual.shape
        or mask.shape != reference.shape
        or mask.ndim != 2
        or mask.shape[0] != mask.shape[1]
        or np.tril(mask).any()
    ):
        raise ValueError("expected a strict upper triangle mask")
    return float(np.mean(abs(actual[mask] - reference[mask]))) if mask.any() else np.nan
