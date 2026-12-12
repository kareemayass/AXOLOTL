"""Read frozen expression states and reconstruct gene-level velocity without model assets."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .numerics import derivative, unit


class Continuum:
    """Float64 configurations. Public state and velocity rows are transport edges."""

    def __init__(self, root: Path):
        self.folder = root / "generate"
        with np.load(root / "validate" / "axes.npz", allow_pickle=False) as axes:
            self.axes = {name: axes[name] for name in axes.files}
        self.t = self.axes["progress"]
        self.scale = self.axes["scale"]
        self.endpoints = np.load(root / "validate" / "endpoint-expression.npy", mmap_mode="r")
        self._arrays = {
            (method, i): np.load(self.folder / f"{method}-{i}.npy", mmap_mode="r")
            for method in ("Mol-Copula", "Dep-Copula")
            for i in range(len(self.t))
            if method == "Mol-Copula" or i not in (0, len(self.t) - 1)
        }

    def ends(self, edges, genes=slice(None)):
        a = self.axes
        return tuple(
            self.endpoints[a[key][edges], genes] for key in ("source_index", "target_index")
        )

    def state(self, method: str, i: int, edges=slice(None), genes=slice(None)):
        """Raw aggregate expression. Supply a slice for at least one of edges or genes."""
        if method == "OT-Linear":
            a, b = self.ends(edges, genes)
            return (1 - self.t[i]) * a + self.t[i] * b
        if method == "Dep-Copula" and i in (0, len(self.t) - 1):
            method = "Mol-Copula"
        return self._arrays[method, i][genes, edges].T

    def velocity(self, method: str, i: int, edges=slice(None), stride: int = 1):
        """Scaled full and transverse velocity vectors, with the numerical direction floor."""
        if stride not in (1, 2, 4) or i % stride:
            raise ValueError("knot absent from requested grid")
        a, b = self.ends(edges)
        chord = (b - a) / self.scale
        cf = np.finfo(float).eps * (
            np.linalg.norm(a / self.scale, axis=1) + np.linalg.norm(b / self.scale, axis=1)
        )
        if method == "OT-Linear":
            v = chord
            floor = cf
        else:
            v, floor = derivative(
                self.t[::stride],
                i // stride,
                lambda k: self.state(method, k * stride, edges) / self.scale,
            )
        direction = unit(chord, cf)
        transverse = v - np.einsum("ij,ij->i", v, direction)[:, None] * direction
        if method == "OT-Linear":
            transverse[np.isfinite(direction).all(axis=1)] = 0
        return v, transverse, floor


def diagnostics(data: Continuum, method: str, edges, i: int):
    """Evaluate nested stencils at a shared knot, caching states only within an edge block."""

    @lru_cache(maxsize=7)
    def state(index):
        return data.state(method, index, edges) / data.scale

    result = {}
    previous = None
    a, b = data.ends(edges)
    chord = (b - a) / data.scale
    cf = np.finfo(float).eps * (
        np.linalg.norm(a / data.scale, axis=1) + np.linalg.norm(b / data.scale, axis=1)
    )
    direction = unit(chord, cf)
    for stride in (4, 2, 1):
        if i % stride:
            continue
        grid = data.t[::stride]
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
            result[f"speed_above_refinement_difference_{old}_{n}"] = speed > diff
            result[f"cosine_{old}_{n}"] = np.einsum("ij,ij->i", old_u, u)
            result[f"speed_above_refinement_difference_{old}_{n}"] = speed > diff
        if method == "OT-Linear":
            result[f"linear_derivative_error_{n}"] = np.linalg.norm(v - chord, axis=1)
        previous = n, v, u
    return result
