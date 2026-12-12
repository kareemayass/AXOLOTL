"""Numerical diagnostics for matched configurations in standardized expression coordinates."""

from collections.abc import Callable
from functools import lru_cache

import numpy as np


def derivative(times: np.ndarray, k: int, read: Callable[[int], np.ndarray]):
    """Quadratic three-point derivative and roundoff scale, including one-sided endpoints."""
    if (
        times.ndim != 1
        or not np.isfinite(times).all()
        or len(times) < 3
        or not np.all(np.diff(times) > 0)
        or not 0 <= k < len(times)
    ):
        raise ValueError("invalid numerical time grid")
    start = max(0, min(k - 1, len(times) - 3))
    ids = np.arange(start, start + 3)
    h = times[ids] - times[k]
    coeff = np.linalg.solve(np.stack((np.ones(3), h, h * h)), [0.0, 1.0, 0.0])
    x = [read(int(i)) for i in ids]
    if any(
        y.ndim != 2 or y.shape != x[0].shape or y.dtype != np.float64 or not np.isfinite(y).all()
        for y in x
    ):
        raise ValueError("expected aligned finite float64 state matrices")
    v = sum(w * (a - x[k - start]) for w, a in zip(coeff, x, strict=True))
    noise = np.finfo(float).eps * sum(
        abs(w) * np.linalg.norm(a, axis=1) for w, a in zip(coeff, x, strict=True)
    )
    return v, noise


def unit(x: np.ndarray, floor: np.ndarray):
    """Return unit rows with NaNs for directions indistinguishable from zero at the given scale."""
    if x.ndim != 2 or floor.shape != (len(x),) or not np.isfinite(floor).all() or (floor < 0).any():
        raise ValueError("expected one finite nonnegative directional floor per row")
    norm = np.linalg.norm(x, axis=1)
    return np.divide(x, norm[:, None], out=np.full_like(x, np.nan), where=(norm > floor)[:, None])


def geometry(v: np.ndarray, chord: np.ndarray, floor: np.ndarray, chord_floor: np.ndarray):
    """Speed, signed chord alignment, transverse vector and unit velocity fields."""
    if v.ndim != 2 or v.shape != chord.shape:
        raise ValueError("velocity and chord must have identical row and feature axes")
    c = unit(chord, chord_floor)
    direction = unit(v, floor)
    transverse = v - np.einsum("ij,ij->i", v, c)[:, None] * c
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
    if (
        pairs.ndim != 2
        or len(pairs) != len(u)
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= len(u)).any()
        or (pairs == np.arange(len(u))[:, None]).any()
        or (np.diff(np.sort(pairs, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("expected distinct nonself neighbour indices")
    total = np.zeros(len(u))
    count = np.zeros(len(u), dtype=int)
    for slot in pairs.T:
        cos = np.einsum("ij,ij->i", u, u[slot])
        valid = np.isfinite(cos)
        total[valid] += cos[valid]
        count += valid
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0), count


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


def refinement(
    times: np.ndarray,
    i: int,
    read: Callable[[int], np.ndarray],
    *,
    endpoints: tuple[np.ndarray, np.ndarray],
    strides: tuple[int, ...],
    linear: bool = False,
) -> dict[str, np.ndarray]:
    """Compare nested three-point stencils at the same knot in one coordinate system."""
    if not strides or not 0 <= i < len(times):
        raise ValueError("invalid refinement knot")
    if any(
        type(s) is not int or s <= 0 or (len(times) - 1) % s or (len(times) - 1) // s < 2
        for s in strides
    ) or any(a <= b or a % b for a, b in zip(strides[:-1], strides[1:], strict=True)):
        raise ValueError("expected nested strides including endpoints")
    if i % strides[-1] or times[0] != 0 or times[-1] != 1 or not np.all(np.diff(times) > 0):
        raise ValueError("expected increasing progress from zero to one")

    @lru_cache(maxsize=7)
    def state(index):
        return read(index)

    result = {}
    previous = None
    a, b = endpoints
    if (
        a.shape != b.shape
        or a.shape != state(i).shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("misaligned endpoints")
    chord = b - a
    cf = np.finfo(float).eps * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))
    direction = unit(chord, cf)
    for stride in strides:
        if i % stride:
            continue
        grid = times[::stride]
        loc = i // stride
        n = len(grid)
        v, floor = derivative(grid, loc, lambda k, stride=stride: state(k * stride))
        speed = np.linalg.norm(v, axis=1)
        u = unit(v, floor)
        result[f"speed_{n}"] = speed
        result[f"roundoff_{n}"] = floor
        result[f"cosine_{n}"] = np.einsum("ij,ij->i", u, direction)
        transverse = v - np.einsum("ij,ij->i", v, direction)[:, None] * direction
        result[f"transverse_speed_{n}"] = np.linalg.norm(transverse, axis=1)
        if 0 < loc < n - 1:
            before, middle, after = (state(k) for k in (i - stride, i, i + stride))
            left = (middle - before) / (grid[loc] - grid[loc - 1])
            right = (after - middle) / (grid[loc + 1] - grid[loc])
            result[f"left_speed_{n}"] = np.linalg.norm(left, axis=1)
            result[f"right_speed_{n}"] = np.linalg.norm(right, axis=1)
            result[f"slope_gap_{n}"] = np.linalg.norm(left - right, axis=1)
            result[f"slope_cosine_{n}"] = np.einsum(
                "ij,ij->i", unit(left, floor), unit(right, floor)
            )
            result[f"stencil_zero_switches_{n}"] = np.count_nonzero(
                ((before == 0) != (middle == 0)) | ((middle == 0) != (after == 0)), axis=1
            )
        if previous is not None:
            old, old_v, old_u = previous
            diff = np.linalg.norm(v - old_v, axis=1)
            result[f"delta_{old}_{n}"] = diff
            result[f"cosine_{old}_{n}"] = np.einsum("ij,ij->i", old_u, u)
            result[f"speed_above_refinement_difference_{old}_{n}"] = speed > diff
        if linear:
            result[f"linear_derivative_error_{n}"] = np.linalg.norm(v - chord, axis=1)
        previous = n, v, u
    return result


def transverse_velocity(v: np.ndarray, chord: np.ndarray, chord_floor: np.ndarray) -> np.ndarray:
    """Project out the endpoint chord. Undefined chord directions propagate NaN."""
    if v.shape != chord.shape or v.ndim != 2 or chord_floor.shape != (len(v),):
        raise ValueError("incompatible velocity and chord axes")
    c = unit(chord, chord_floor)
    return v - np.einsum("ij,ij->i", v, c)[:, None] * c


def distinct_neighbours(
    x: np.ndarray, edges: np.ndarray, k: int, *, block: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted unique edge ordinals and neighbour positions within that axis."""
    if edges.shape != (len(x),) or edges.dtype.kind not in "iu" or (edges < 0).any():
        raise ValueError("invalid edge ordinals")
    ids, first, inverse = np.unique(edges, return_index=True, return_inverse=True)
    if len(ids) != len(x) and not np.array_equal(x, x[first[inverse]]):
        raise ValueError("repeated edge has conflicting coordinates")
    return ids, neighbour_indices(x[first], k, block)


def verify_derivative(
    times: np.ndarray,
    k: int,
    read: Callable[[int], np.ndarray],
    reference: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> tuple[np.ndarray, bool]:
    """Check a selected stencil against an aligned analytical or refined derivative."""
    if not all(np.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("invalid derivative tolerances")
    value, _ = derivative(times, k, read)
    if reference.shape != value.shape or not np.isfinite(reference).all():
        raise ValueError("invalid derivative reference")
    error = np.abs(value - reference)
    return error, bool(np.all(error <= atol + rtol * np.abs(reference)))
