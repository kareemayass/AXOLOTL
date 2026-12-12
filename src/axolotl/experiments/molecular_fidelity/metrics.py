"""Midpoint metrics for equally weighted Monte Carlo configurations (rows by genes)."""

import numpy as np


def distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ordinary Euclidean norms in endpoint-scaled molecular coordinates."""
    xx = np.einsum("ij,ij->i", x, x)
    yy = np.einsum("ij,ij->i", y, y)
    return np.sqrt(np.maximum(xx[:, None] + yy - 2 * (x @ y.T), 0))


def measure(x: np.ndarray, y: np.ndarray, scale: np.ndarray, *, neighbours: bool = False):
    """Return scalar metrics and ordered gene and configuration statistics."""
    if (
        x.ndim != 2
        or x.shape != y.shape
        or min(x.shape) < 1
        or scale.shape != (x.shape[1],)
        or not np.all(scale > 0)
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (x, y, scale))
        or np.any(x < 0)
        or np.any(y < 0)
    ):
        raise ValueError("invalid aligned raw molecular populations or feature scale")
    a, b = x / scale, y / scale
    d = distances(a, b)

    def within(z):
        v = distances(z, z)
        np.fill_diagonal(v, 0)
        return v.mean()

    def variance(z):
        v = z.var(axis=0)
        v[np.ptp(z, axis=0) == 0] = 0
        return v

    def w1(u, v):
        return np.abs(np.sort(u, axis=0) - np.sort(v, axis=0)).mean(axis=0)

    va, vb = variance(a), variance(b)
    if vb.sum() == 0:
        raise ValueError("zero reference variance")
    wx = w1(a, b)
    totals = x.sum(1), y.sum(1)
    zeros = (x == 0).mean(1), (y == 0).mean(1)
    scores = dict(
        gene_w1=wx.mean(),
        variance_ratio=va.sum() / vb.sum(),
        total_w1=w1(*totals),
        zero_w1=w1(*zeros),
        energy=2 * d.mean() - within(a) - within(b),
    )
    if neighbours:
        if len(a) < 15:
            raise ValueError("15 configurations required for neighbourhood metrics")
        for name, v in (("support", d), ("coverage", d.T)):
            m = np.partition(v, 14, axis=1)[:, :15].mean(1)
            scores[name + "50"], scores[name + "90"] = np.quantile(m, [0.5, 0.9])
    return scores, dict(
        gene_w1=wx,
        variance=va,
        reference_variance=vb,
        total=totals[0],
        reference_total=totals[1],
        zero=zeros[0],
        reference_zero=zeros[1],
    )
