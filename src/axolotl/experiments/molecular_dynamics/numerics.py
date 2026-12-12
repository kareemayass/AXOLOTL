"""Numerical diagnostics for matched configurations in standardized expression coordinates."""

from collections.abc import Callable

import numpy as np


def derivative(times: np.ndarray, k: int, read: Callable[[int], np.ndarray]):
    """Quadratic three-point derivative and roundoff scale, including one-sided endpoints."""
    if len(times) < 3 or not np.all(np.diff(times) > 0) or not 0 <= k < len(times):
        raise ValueError("invalid numerical time grid")
    start = max(0, min(k - 1, len(times) - 3))
    ids = np.arange(start, start + 3)
    h = times[ids] - times[k]
    coeff = np.linalg.solve(np.stack((np.ones(3), h, h * h)), [0.0, 1.0, 0.0])
    x = [read(int(i)) for i in ids]
    v = sum(w * (a - x[k - start]) for w, a in zip(coeff, x, strict=True))
    noise = np.finfo(float).eps * sum(
        abs(w) * np.linalg.norm(a, axis=1) for w, a in zip(coeff, x, strict=True)
    )
    return v, noise


def unit(x: np.ndarray, floor: np.ndarray):
    """Return unit rows with NaNs for directions indistinguishable from zero at the given scale."""
    norm = np.linalg.norm(x, axis=1)
    return np.divide(x, norm[:, None], out=np.full_like(x, np.nan), where=(norm > floor)[:, None])


def geometry(v: np.ndarray, chord: np.ndarray, floor: np.ndarray, chord_floor: np.ndarray):
    """Speed, signed chord alignment, transverse vector and unit velocity fields."""
    c = unit(chord, chord_floor)
    direction = unit(v, floor)
    projection = np.einsum("ij,ij->i", v, c)
    transverse = v - projection[:, None] * c
    transverse_floor = floor + np.finfo(float).eps * np.linalg.norm(v, axis=1) * v.shape[1]
    return (
        dict(
            speed=np.linalg.norm(v, axis=1),
            cosine=np.einsum("ij,ij->i", direction, c),
            transverse_speed=np.linalg.norm(transverse, axis=1),
        ),
        direction,
        unit(transverse, transverse_floor),
    )


def neighbour_indices(x: np.ndarray, k: int, block: int = 64) -> np.ndarray:
    """Exact Euclidean kNN by query blocks on sorted distinct edge ordinals."""
    from scipy.spatial.distance import cdist

    if x.ndim != 2 or not np.isfinite(x).all() or not 0 < k < len(x) or block < 1:
        raise ValueError("invalid neighbourhood problem")
    out = np.empty((len(x), k), dtype=np.int64)
    for i in range(0, len(x), block):
        d = cdist(x[i : i + block], x, "sqeuclidean")
        rows = np.arange(len(d))
        d[rows, i + rows] = np.inf
        out[i : i + len(d)] = np.argsort(d, axis=1, kind="stable")[:, :k]
    return out


def random_pairs(n: int, k: int, seed: int) -> np.ndarray:
    """Fixed distinct nonself controls per query for paired method comparisons."""
    if not 0 < k < n:
        raise ValueError("invalid random control count")
    rng = np.random.default_rng(seed)
    out = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        r = rng.choice(n - 1, k, replace=False)
        out[i] = r + (r >= i)
    return out


def coherence(u: np.ndarray, pairs: np.ndarray):
    """Neighbour cosine mean and defined count per focal edge, bounded by neighbour slot."""
    total = np.zeros(len(u))
    count = np.zeros(len(u), dtype=int)
    for slot in pairs.T:
        cos = np.einsum("ij,ij->i", u, u[slot])
        valid = np.isfinite(cos)
        total[valid] += cos[valid]
        count += valid
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0), count
