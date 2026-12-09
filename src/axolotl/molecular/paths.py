"""Piecewise-linear molecular paths with pointwise encoding and per-pair progress."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..geometry import Geometry
from .population import encode_states


def _coordinates(q):
    if (
        q.ndim != 3
        or q.shape[1] < 2
        or not q.numel()
        or q.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(q).all()
    ):
        raise ValueError("expected finite paths (pairs, nodes >= 2, features)")


def _scale(q, scale):
    if (
        scale.shape != (q.shape[-1],)
        or scale.dtype != q.dtype
        or scale.device != q.device
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("scale must be positive, finite and feature aligned")


def reference_scale(reference: Tensor) -> Tensor:
    """Historical diagonal scale: sample SD floored at the lower median positive SD."""
    if (
        reference.ndim != 2
        or len(reference) < 2
        or not reference.is_floating_point()
        or not torch.isfinite(reference).all()
    ):
        raise ValueError("invalid reference for molecular scaling")
    sd = reference.std(0)
    positive = sd[sd > 0]
    if not positive.numel() or not torch.isfinite(sd).all():
        raise ValueError("reference has no usable spread")
    return sd.clamp_min(positive.median())


def straight_path(source: Tensor, target: Tensor, nodes: int) -> Tensor:
    """Return aligned line segments in molecular space with exact endpoints."""
    if (
        source.ndim != 2
        or target.shape != source.shape
        or target.dtype != source.dtype
        or target.device != source.device
        or type(nodes) is not int
        or nodes < 2
    ):
        raise ValueError("expected paired molecular matrices and at least two nodes")
    _coordinates(torch.stack((source, target), dim=1))
    t = torch.linspace(0, 1, nodes, dtype=source.dtype, device=source.device)
    q = torch.lerp(source[:, None], target[:, None], t[None, :, None])
    q[:, 0], q[:, -1] = source, target
    return q


def sample_path(q: Tensor, times: Tensor) -> Tensor:
    """Interpolate molecular nodes on uniform time knots, with one grid per pair."""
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


@dataclass(frozen=True)
class PathMeasures:
    """Per-pair integrated energies and individual segment lengths."""

    latent_energy: Tensor
    molecular_energy: Tensor
    geometric_steps: Tensor
    molecular_steps: Tensor


def historical_chord_measures(
    q: Tensor, encoder, geometry: Geometry, scale: Tensor
) -> PathMeasures:
    """Evaluate midpoint metric energies on uniform parameter nodes."""
    _coordinates(q)
    _scale(q, scale)
    z = encode_states(q, encoder)
    # Preserve the producer's autograd accumulation order for finite-budget replay.
    displacement = z.diff(dim=1)
    steps = geometry.squared_norm((z[:, 1:] + z[:, :-1]) / 2, displacement)
    if (
        steps.shape != q.shape[:1] + (q.shape[1] - 1,)
        or not torch.isfinite(steps).all()
        or (steps < 0).any()
    ):
        raise ValueError("geometry returned invalid squared norms")
    dq = q.diff(dim=1) / scale
    intervals = q.shape[1] - 1
    e = steps.sum(1) * intervals
    m = dq.square().sum((1, 2)) * intervals
    if not torch.isfinite(e).all() or not torch.isfinite(m).all():
        raise ValueError("nonfinite path energy")
    return PathMeasures(e, m, steps.sqrt(), dq.norm(dim=-1))


@dataclass(frozen=True)
class ProgressSamples:
    """Per-pair parameter times, sampled molecular states and recomputed encodings."""

    times: Tensor
    molecular: Tensor
    latent: Tensor


def sample_progress(q: Tensor, encoder, *, steps: Tensor, levels: Tensor) -> ProgressSamples:
    """Invert normalized per-path arc on a uniform evaluation grid, then encode.

    Supply geometric steps on a refined grid or molecular steps on the original
    knots. Interior plateaus follow the historical rightmost-knot convention.
    """
    _coordinates(q)
    if (
        steps.ndim != 2
        or len(steps) != len(q)
        or not steps.shape[1]
        or levels.ndim != 1
        or not len(levels)
    ):
        raise ValueError("invalid arc grid or levels")
    for v in (steps, levels):
        if (
            v.dtype != q.dtype
            or v.device != q.device
            or not torch.isfinite(v).all()
            or (v < 0).any()
        ):
            raise ValueError("invalid arc lengths or progress")
    if (levels > 1).any() or (levels.diff() < 0).any():
        raise ValueError("progress levels must be ordered in [0,1]")
    cumulative = steps.cumsum(1)
    if not torch.isfinite(cumulative).all() or (cumulative[:, -1] <= 0).any():
        raise ValueError("progress requires positive finite total length for every path")
    arc = torch.cat((torch.zeros_like(steps[:, :1]), cumulative / cumulative[:, -1:]), 1)
    target = levels.expand(len(q), -1).contiguous()
    right = torch.searchsorted(arc, target, right=True).clamp(max=steps.shape[1])
    left = right - 1
    low = arc.gather(1, left)
    width = arc.gather(1, right) - low
    fraction = (target - low) / torch.where(width > 0, width, torch.ones_like(width))
    times = (left + fraction) / steps.shape[1]
    times = torch.where(target == 1, 1.0, times)
    sampled = sample_path(q, times)
    return ProgressSamples(times, sampled, encode_states(sampled, encoder))


def historical_chord_progress(
    q: Tensor, encoder, geometry: Geometry, scale: Tensor, *, grid_nodes: int, levels: Tensor
) -> ProgressSamples:
    """Encode a uniform molecular time grid, integrate midpoint arc and sample requested levels."""
    if type(grid_nodes) is not int or grid_nodes < 2:
        raise ValueError("geometric evaluation requires at least two nodes")
    times = torch.linspace(0, 1, grid_nodes, dtype=q.dtype, device=q.device).expand(len(q), -1)
    measures = historical_chord_measures(sample_path(q, times), encoder, geometry, scale)
    return sample_progress(q, encoder, steps=measures.geometric_steps, levels=levels)


def path_measures(*args, **kwargs):
    """Compatibility entry point for the archived chord approximation."""
    from warnings import warn

    warn(
        "path_measures uses historical latent chords; use integrate_energy for continuous energy",
        FutureWarning,
        stacklevel=2,
    )
    return historical_chord_measures(*args, **kwargs)


def geometric_progress(*args, **kwargs):
    """Compatibility entry point for archived chord-based arc inversion."""
    from warnings import warn

    warn("geometric_progress uses historical latent chord lengths", FutureWarning, stacklevel=2)
    return historical_chord_progress(*args, **kwargs)
