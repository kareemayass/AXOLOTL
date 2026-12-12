"""Read frozen expression states and reconstruct gene-level velocity without model assets."""

from pathlib import Path

import numpy as np

from ...characterization.dynamics import derivative, refinement, transverse_velocity, unit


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
        transverse = transverse_velocity(v, chord, cf)
        if method == "OT-Linear":
            transverse[np.isfinite(direction).all(axis=1)] = 0
        return v, transverse, floor


def diagnostics(data: Continuum, method: str, edges, i: int):
    """Evaluate nested stencils at a shared knot, caching states only within an edge block."""

    a, b = data.ends(edges)
    return refinement(
        data.t,
        i,
        lambda k: data.state(method, k, edges) / data.scale,
        endpoints=(a / data.scale, b / data.scale),
        strides=(4, 2, 1),
        linear=method == "OT-Linear",
    )
