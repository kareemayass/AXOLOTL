"""Centre-only rank-energy optimization with stratified time quadrature."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .forward import FeaturePath, rank_basis
from .native import FittingKernels
from .population import FittedFeature, PopulationPair


def normalized_fields(
    t: float, bounds: tuple[Tensor, ...], w: Tensor, alpha: Tensor
) -> tuple[Tensor, ...]:
    """Return normalized lower/upper coordinates and their time derivatives."""
    a, b, c, d = bounds
    dc, dwidth = c - a, d - b
    centre, width = a + t * dc, b + t * dwidth
    mean, dm = w @ centre, w @ dc
    shifted = centre + t * (1 - t) * alpha
    velocity = dc + (1 - 2 * t) * alpha
    z, dz = shifted - w @ shifted, velocity - w @ velocity
    ref = w @ ((centre - mean) ** 2 + width**2 / 12)
    var = w @ (z**2 + width**2 / 12)
    dr = w @ (2 * (centre - mean) * (dc - dm) + width * dwidth / 6)
    dv = w @ (2 * z * dz + width * dwidth / 6)
    scale = (ref / var).sqrt()
    ds = scale * (dr / ref - dv / var) / 2
    return (
        mean + scale * (z - width / 2),
        mean + scale * (z + width / 2),
        dm + scale * (dz - dwidth / 2) + ds * (z - width / 2),
        dm + scale * (dz + dwidth / 2) + ds * (z + width / 2),
    )


def rank_energy(
    path: FeaturePath, alpha: np.ndarray, times: np.ndarray, kernels: FittingKernels
) -> tuple[float, np.ndarray]:
    """Mean integrated spatial energy and edge-centre gradient on equally weighted interior nodes."""
    if (
        path.anchored
        or alpha.shape != path.weights.shape
        or alpha.dtype != np.float64
        or times.ndim != 1
        or not times.size
        or not np.all((times > 0) & (times < 1))
    ):
        raise ValueError("expected a rank path, edge coefficients and interior nodes")
    bounds = tuple(map(torch.from_numpy, path.bounds))
    w = torch.from_numpy(path.weights)
    z = torch.from_numpy(alpha).requires_grad_()
    values = []
    for t in times:
        fields = normalized_fields(float(t), bounds, w, z)
        value, adj = kernels.energy(
            *(v.detach().numpy() for v in fields),
            path.weights,
            0.16 * t * t * (1 - t) ** 2,
            0.32 * t * (1 - t) * (1 - 2 * t),
        )
        torch.autograd.backward(fields, tuple(map(torch.from_numpy, adj)))
        values.append(value)
    return float(np.mean(values)), z.grad.numpy() / len(times)


@dataclass(frozen=True)
class RankFit:
    """Final feature, requested intermediate states and pre-update quadrature records."""

    fitted: FittedFeature
    checkpoints: dict[int, FittedFeature]
    history: list[tuple[np.ndarray, float, float]]
    step: float
    seed: int | tuple[int, ...]


def fit_rank(
    pair: PopulationPair,
    feature: str,
    xi: np.ndarray,
    noise: np.ndarray,
    kernels: FittingKernels,
    *,
    updates: int,
    strata: int,
    step: float,
    seed: int | tuple[int, ...],
    save: tuple[int, ...],
) -> RankFit:
    """Run normalized gradient steps in the retained left-singular subspace."""
    if (
        any(type(i) is not int or i < 1 for i in (updates, strata))
        or not np.isfinite(step)
        or step <= 0
        or any(type(i) is not int or not 0 <= i <= updates for i in save)
    ):
        raise ValueError("invalid rank settings")
    path = pair.prepare("rank_copula", feature, xi, noise)
    a, _, c, _ = path.bounds
    design = rank_basis(a, c, path.weights)
    u, s, v = np.linalg.svd(design, full_matrices=False)
    keep = s > s[0] * len(a) * np.finfo(float).eps
    if not keep.any():
        raise ValueError("empty centre subspace")
    basis = torch.from_numpy(u[:, keep])
    coef = torch.zeros(int(keep.sum()), dtype=torch.float64)
    fingerprint = pair.fingerprint(feature)
    rng = np.random.default_rng(seed)
    history = []
    states = {}
    for i in range(updates + 1):
        if i in save or i == updates:
            theta = v[keep].T @ (coef.numpy() / s[keep])
            states[i] = FittedFeature("rank_energy_copula", feature, fingerprint, theta)
        if i == updates:
            break
        times = (np.arange(strata) + rng.random(strata)) / strata
        value, g = rank_energy(path, (basis @ coef).numpy(), times, kernels)
        gradient = basis.T @ torch.from_numpy(g)
        norm = gradient.norm()
        if not torch.isfinite(norm) or norm <= 0 or not np.isfinite(value):
            raise ArithmeticError("undefined rank update")
        history.append((times, value, float(norm)))
        coef -= step * gradient / norm
    return RankFit(states[updates], states, history, step, seed)
