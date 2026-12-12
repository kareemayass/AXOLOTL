"""Straight and piecewise-linear expression paths."""

from collections.abc import Iterator

import torch
from torch import Tensor

from ..optimal_transport.support import CouplingSupport
from ..population import ExpressionPopulation


def _coordinates(q):
    if (
        q.ndim != 3
        or q.shape[1] < 2
        or not q.numel()
        or q.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(q).all()
    ):
        raise ValueError("expected finite paths (pairs, nodes >= 2, features)")


def reference_scale(reference: Tensor) -> Tensor:
    """Historical diagonal scale: sample SD floored at the lower median positive SD."""
    if (
        reference.ndim != 2
        or len(reference) < 2
        or not reference.is_floating_point()
        or not torch.isfinite(reference).all()
    ):
        raise ValueError("invalid reference for expression scaling")
    sd = reference.std(0)
    positive = sd[sd > 0]
    if not positive.numel() or not torch.isfinite(sd).all():
        raise ValueError("reference has no usable spread")
    return sd.clamp_min(positive.median())


def straight_path(source: Tensor, target: Tensor, nodes: int) -> Tensor:
    """Return aligned line segments in expression space with exact endpoints."""
    if (
        source.ndim != 2
        or target.shape != source.shape
        or target.dtype != source.dtype
        or target.device != source.device
        or type(nodes) is not int
        or nodes < 2
    ):
        raise ValueError("expected paired expression matrices and at least two nodes")
    _coordinates(torch.stack((source, target), dim=1))
    t = torch.linspace(0, 1, nodes, dtype=source.dtype, device=source.device)
    q = torch.lerp(source[:, None], target[:, None], t[None, :, None])
    q[:, 0], q[:, -1] = source, target
    return q


def sample_path(q: Tensor, times: Tensor) -> Tensor:
    """Interpolate expression nodes on uniform time knots, with one grid per pair."""
    _coordinates(q)
    if (
        times.ndim != 2
        or times.shape[0] != len(q)
        or not times.shape[1]
        or times.dtype != q.dtype
        or times.device != q.device
        or not torch.isfinite(times).all()
        or ((times < 0) | (times > 1)).any()
    ):
        raise ValueError("times must be aligned, finite and in [0,1]")
    position = times * (q.shape[1] - 1)
    left = position.long().clamp(max=q.shape[1] - 2)
    row = torch.arange(len(q), device=q.device)[:, None]
    return torch.lerp(q[row, left], q[row, left + 1], (position - left).unsqueeze(-1))


def straight_batches(
    support: CouplingSupport,
    source: ExpressionPopulation,
    target: ExpressionPopulation,
    times: Tensor,
    *,
    batch_size: int,
    mass_tolerance: float,
) -> Iterator[tuple[slice, Tensor]]:
    """Yield support slices and (edges, times, features) states in plan order."""
    support.validate_populations(source, target, mass_tolerance=mass_tolerance)
    if times.ndim != 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("invalid parameter grid or batch size")
    for start in range(0, len(support.mass), batch_size):
        sl = slice(start, min(start + batch_size, len(support.mass)))
        knots = straight_path(
            source.expression[support.source[sl]], target.expression[support.target[sl]], 2
        )
        yield sl, sample_path(knots, times.expand(len(knots), -1))
