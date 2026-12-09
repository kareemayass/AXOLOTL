"""Finite-budget spectral projected gradients in standardized molecular coordinates."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from .paths import historical_chord_measures, straight_path


@dataclass(frozen=True)
class OptimizationResult:
    """Final molecular knots and per-pair normalized objective and stationarity."""

    molecular: Tensor
    objective: Tensor
    projected_gradient: Tensor
    updates: int


def historical_optimize_path(
    source,
    target,
    encoder,
    geometry,
    *,
    nodes: int,
    scale: Tensor,
    lower: Tensor,
    upper: Tensor,
    molecular_weight: float,
    budget: int,
    tolerance: float | None,
) -> OptimizationResult:
    """Minimize E/E(line) + weight M/M(line), keeping endpoints fixed.

    Bounds are per-pair molecular feature boxes. The infinity norm of the
    unit-step projected gradient defines stationarity in standardized coordinates.
    A tolerance ends the batch once all pairs satisfy it. None uses the full budget.
    """
    if (
        type(budget) is not int
        or budget < 0
        or not isfinite(molecular_weight)
        or molecular_weight < 0
    ):
        raise ValueError("invalid budget or molecular weight")
    if tolerance is not None and (not isfinite(tolerance) or tolerance < 0):
        raise ValueError("invalid stationarity tolerance")
    base = straight_path(source.detach(), target.detach(), nodes)
    for bound in (lower, upper):
        if (
            bound.shape != source.shape
            or bound.dtype != source.dtype
            or bound.device != source.device
            or not torch.isfinite(bound).all()
        ):
            raise ValueError("bounds must be finite and aligned with the endpoints")
    if (lower > torch.minimum(source, target)).any() or (
        upper < torch.maximum(source, target)
    ).any():
        raise ValueError("bounds exclude an endpoint")
    with torch.no_grad():
        baseline = historical_chord_measures(base, encoder, geometry, scale)
        if (baseline.latent_energy <= 0).any() or (baseline.molecular_energy <= 0).any():
            raise ValueError("straight-path normalization requires positive energies")
        lo = (lower[:, None] - base) / scale
        hi = (upper[:, None] - base) / scale
        lo[:, [0, -1]] = 0
        hi[:, [0, -1]] = 0

    def objective(u):
        measures = historical_chord_measures(base + u * scale, encoder, geometry, scale)
        return (
            measures.latent_energy / baseline.latent_energy
            + molecular_weight * measures.molecular_energy / baseline.molecular_energy
        )

    u = torch.zeros_like(base)
    step = torch.ones_like(base[:, :1, :1])
    previous = previous_grad = None
    for iteration in range(budget + 1):
        with torch.enable_grad():
            u = u.detach().requires_grad_()
            value = objective(u)
            (grad,) = torch.autograd.grad(value.sum(), u)
        with torch.no_grad():
            residual = (u - (u - grad).clamp(lo, hi)).abs().amax((1, 2))
            if not torch.isfinite(residual).all():
                raise ValueError("nonfinite projected gradient")
            if iteration == budget or (tolerance is not None and residual.max() <= tolerance):
                return OptimizationResult(base + u * scale, value.detach(), residual, iteration)
            if previous is not None and previous_grad is not None:
                du = u - previous
                dg = grad - previous_grad
                step = (du.square().sum((1, 2)) / (du * dg).sum((1, 2)).clamp_min(1e-24)).clamp(
                    1e-5, 1000
                )[:, None, None]
            previous, previous_grad = u, grad
            for _ in range(45):
                candidate = (u - step * grad).clamp(lo, hi)
                accepted = (
                    objective(candidate)
                    <= value + 1e-4 * (grad * (candidate - u)).sum((1, 2)) + 1e-13
                )
                if accepted.all():
                    break
                step[~accepted] *= 0.5
            else:
                raise RuntimeError("projected line search exhausted")
            u = candidate
    raise RuntimeError("unreachable optimizer state")


def optimize_path(*args, **kwargs):
    """Compatibility entry point for the superseded historical optimizer."""
    from warnings import warn

    warn(
        "optimize_path minimizes the historical latent-chord objective", FutureWarning, stacklevel=2
    )
    return historical_optimize_path(*args, **kwargs)
