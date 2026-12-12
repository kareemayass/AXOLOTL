"""Panel-level normalized motion, excursion and conditional Pearson discrepancy."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Guards:
    trace_min: float
    trace_max: float
    variance_l1: float
    rms_ratio: float
    motion_ratio: float
    minimum_drop: float
    refined_drop: float

    def __post_init__(self):
        if (
            not all(np.isfinite(x) and x >= 0 for x in vars(self).values())
            or self.trace_min > self.trace_max
        ):
            raise ValueError("invalid update guards")


def groups(labels: np.ndarray) -> list[np.ndarray]:
    """Partition using the supplied original conditioning labels."""
    if (
        labels.ndim != 1
        or not labels.size
        or labels.dtype.kind not in "iufUS"
        or (labels.dtype.kind == "f" and not np.isfinite(labels).all())
        or (labels.dtype.kind in "US" and np.any(labels.astype(str) == ""))
    ):
        raise ValueError("invalid conditioning labels")
    return [np.flatnonzero(labels == v) for v in np.unique(labels)]


def endpoint_correlation(x: np.ndarray, w: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Weighted within-group Pearson matrix with NaN for undefined pairs."""
    if (
        x.ndim != 2
        or w.shape != (len(x),)
        or labels.shape != w.shape
        or not np.isfinite(x).all()
        or not (w > 0).all()
        or abs(w.sum() - 1) > 1e-12
    ):
        raise ValueError("invalid reference axes or masses")
    z = x.astype(float)
    for i in groups(labels):
        z[i] -= (w[i] @ z[i]) / w[i].sum()
    z *= np.sqrt(w[:, None])
    cov = z.T @ z
    sd = np.sqrt(np.maximum(cov.diagonal(), 0))
    den = np.outer(sd, sd)
    return np.divide(cov, den, out=np.full_like(cov, np.nan), where=den > 1e-24)


def center(x, partition):
    z = x.copy()
    for i in partition:
        z[i] -= z[i].mean(0)
    return z


class Objective:
    """Freeze pair eligibility, component denominators and guards on the unshifted panel."""

    def __init__(
        self,
        baseline: np.ndarray,
        grid: np.ndarray,
        labels: tuple[np.ndarray, np.ndarray],
        references: tuple[np.ndarray, np.ndarray],
        mask: np.ndarray,
        weights: np.ndarray,
        guards: Guards,
    ):
        if baseline.ndim != 3 or baseline.dtype != np.float64 or not np.isfinite(baseline).all():
            raise ValueError("expected finite float64 time by draw by feature panel")
        k, n, g = baseline.shape
        if (
            grid.shape != (k,)
            or k < 3
            or grid[0] != 0
            or grid[-1] != 1
            or not (np.diff(grid) > 0).all()
            or len(labels) != 2
            or any(x.shape != (n,) for x in labels)
        ):
            raise ValueError("invalid progress or label axes")
        if (
            mask.shape != (g, g)
            or mask.dtype != bool
            or not np.array_equal(mask, mask.T)
            or len(references) != 2
            or any(
                r.shape != mask.shape
                or not np.allclose(r, r.T, equal_nan=True, rtol=0, atol=1e-12)
                or np.isinf(r).any()
                or (abs(r) > 1 + 1e-12).any()
                for r in references
            )
        ):
            raise ValueError("invalid symmetric pair mask or reference correlations")
        if (
            weights.shape != (3,)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not weights.sum()
        ):
            raise ValueError("invalid objective weights")
        self.grid = grid
        self.partition = list(map(groups, labels))
        self.references = references
        self.guards = guards
        self.lo = np.minimum(baseline[0], baseline[-1])
        self.hi = np.maximum(baseline[0], baseline[-1])
        self.tw = np.zeros(k)
        self.tw[:-1] += np.diff(grid) / 2
        self.tw[1:] += np.diff(grid) / 2
        self.mask = mask & np.isfinite(references[0]) & np.isfinite(references[1])
        np.fill_diagonal(self.mask, False)
        self.valid = np.array(
            [
                [np.mean(center(row, p) ** 2, axis=0) > 1e-12 for p in self.partition]
                for row in baseline
            ]
        )
        raw, _, self.var0, self.exc0 = self._raw(baseline, None)
        self.norm = np.maximum(raw, 1e-12)
        self.weights = weights / self.norm

    def _raw(self, q, weights):
        dt = np.diff(self.grid)
        diff = np.diff(q, axis=0)
        motion = np.sum(np.mean(diff**2, axis=(1, 2)) / dt)
        e = q - np.clip(q, self.lo, self.hi)
        ex = np.mean(e * e, axis=(1, 2))
        dep = 0.0
        grad = None
        if weights is not None:
            grad = weights[1] * 2 * e * self.tw[:, None, None] / q[0].size
            delta = weights[0] * 2 * diff / dt[:, None, None] / q[0].size
            grad[:-1] -= delta
            grad[1:] += delta
        var = np.empty(self.valid.shape)
        for k, t in enumerate(self.grid):
            if t in (0, 1):
                continue
            target = (1 - t) * self.references[0] + t * self.references[1]
            for j, partition in enumerate(self.partition):
                factor = self.tw[k] * (1 - t if j == 0 else t)
                z = center(q[k], partition)
                var[k, j] = np.mean(z * z, axis=0)
                sd = np.sqrt(var[k, j] + 1e-20)
                z /= sd
                valid = self.valid[k, j]
                mask = self.mask & valid[:, None] & valid[None, :]
                err = np.where(mask, z.T @ z / len(z) - target, 0.0)
                den = max(1, int(mask.sum()))
                dep += factor * np.sum(err**2) / den
                if grad is not None:
                    dz = 4 * (z @ err) / (len(z) * den)
                    grad[k] += (
                        weights[2]
                        * factor
                        * center((dz - z * np.mean(dz * z, axis=0)) / sd, partition)
                    )
        return np.array([motion, self.tw @ ex, dep]), grad, var[1:-1], ex[1:-1]

    def evaluate(self, q: np.ndarray, *, gradient: bool = False) -> tuple[dict, np.ndarray | None]:
        """Return raw components, normalized objective, guard statistics and optional adjoint."""
        if (
            q.shape != (len(self.grid), *self.lo.shape)
            or q.dtype != np.float64
            or not np.isfinite(q).all()
        ):
            raise ValueError("invalid evaluation panel")
        raw, g, var, exc = self._raw(q, self.weights if gradient else None)
        den = np.maximum(self.var0.sum(-1), 1e-12)
        trace = var.sum(-1) / den
        l1 = (abs(var - self.var0).sum(-1) / den).max()
        rms = np.sqrt(exc / np.maximum(self.exc0, 1e-20)).max()
        guards = self.guards
        ok = (
            trace.min() >= guards.trace_min
            and trace.max() <= guards.trace_max
            and l1 <= guards.variance_l1
            and rms <= guards.rms_ratio
        )
        return dict(
            objective=raw @ self.weights,
            motion=raw[0],
            excursion=raw[1],
            dependence=raw[2],
            motion_ratio=raw[0] / self.norm[0],
            dependence_ratio=raw[2] / self.norm[2],
            trace_min=trace.min(),
            trace_max=trace.max(),
            variance_l1=l1,
            rms_ratio=rms,
            guard=bool(ok),
        ), g
