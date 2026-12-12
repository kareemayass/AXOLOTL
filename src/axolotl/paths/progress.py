"""Per-path progress and shared population boundary times."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .energy import encode_states
from .interpolation import _coordinates, sample_path


@dataclass(frozen=True)
class ProgressSamples:
    """Per-pair parameter times, sampled expression states and recomputed encodings."""

    times: Tensor
    expression: Tensor
    latent: Tensor


def sample_progress(q: Tensor, encoder, *, steps: Tensor, levels: Tensor) -> ProgressSamples:
    """Invert normalized per-path arc on a uniform evaluation grid, then encode.

    Supply geometric steps on a refined grid or expression steps on the original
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


def _validate_tensor(tensor: Tensor, ndim: int, name: str) -> None:
    if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
        raise TypeError(f"{name} must be a dense tensor")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if tensor.ndim != ndim or not tensor.numel():
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional tensor")


def _validate_grid(times: Tensor, values: Tensor) -> None:
    _validate_tensor(times, 1, "times")
    if times.dtype != values.dtype or times.device != values.device:
        raise ValueError("times and values must share dtype and device")
    if len(times) != len(values):
        raise ValueError("times must match the leading time axis")
    if (
        len(times) < 2
        or not torch.isfinite(times).all()
        or times[0] != 0
        or times[-1] != 1
        or (times[1:] <= times[:-1]).any()
    ):
        raise ValueError("times must increase strictly from 0 to 1 and be finite")


def _validate_segments(n_segments: int) -> None:
    if type(n_segments) is not int or n_segments <= 0:
        raise ValueError("n_segments must be a positive integer")


def cumulative_arc_lengths(times: Tensor, speeds: Tensor) -> Tensor:
    """Integrate per-cell speeds (T, N) by the cumulative trapezoid rule."""
    _validate_tensor(speeds, 2, "speeds")
    _validate_grid(times, speeds)
    if not torch.isfinite(speeds).all() or (speeds < 0).any():
        raise ValueError("speeds must be finite and nonnegative")
    lengths = torch.cumulative_trapezoid(speeds, times, dim=0)
    if not torch.isfinite(lengths).all():
        raise ValueError("Cumulative arc lengths overflowed")
    return torch.cat((speeds.new_zeros((1, speeds.shape[1])), lengths), dim=0)


def population_progress(cumulative_lengths: Tensor) -> tuple[Tensor, Tensor]:
    """Return population mean length and normalized progress, each shape (T,)."""
    _validate_tensor(cumulative_lengths, 2, "cumulative_lengths")
    if (
        len(cumulative_lengths) < 2
        or not torch.isfinite(cumulative_lengths).all()
        or (cumulative_lengths[0] != 0).any()
        or (cumulative_lengths[1:] < cumulative_lengths[:-1]).any()
    ):
        raise ValueError("Cumulative lengths must be finite, start at zero and be nondecreasing")
    mean = cumulative_lengths.mean(dim=1)
    if not torch.isfinite(mean).all():
        raise ValueError("Mean cumulative length overflowed")
    if mean[-1] <= 0:
        raise ValueError("Cannot normalize population progress with zero total average movement")
    progress = mean / mean[-1]
    if (progress[1:] < progress[:-1]).any():
        raise ValueError("Normalized population progress must be nondecreasing")
    return mean, progress


def select_boundary_times(times: Tensor, progress: Tensor, n_segments: int) -> Tensor:
    """Invert sampled progress linearly, using the earliest interior plateau time."""
    _validate_segments(n_segments)
    _validate_tensor(progress, 1, "progress")
    _validate_grid(times, progress)
    if (
        not torch.isfinite(progress).all()
        or progress[0] != 0
        or progress[-1] != 1
        or (progress[1:] < progress[:-1]).any()
    ):
        raise ValueError("progress must be finite and nondecreasing from zero to one")

    levels = torch.arange(1, n_segments, dtype=progress.dtype, device=progress.device) / n_segments
    if (levels <= 0).any() or (levels >= 1).any() or (levels[1:] <= levels[:-1]).any():
        raise ValueError("Segment progress levels are not distinct in the input dtype")
    right = torch.searchsorted(progress.contiguous(), levels, right=False)
    left = right - 1
    fraction = (levels - progress[left]) / (progress[right] - progress[left])
    inside = torch.lerp(times[left], times[right], fraction)
    inside = torch.where(levels == progress[right], times[right], inside)
    boundaries = torch.cat((times[:1], inside, times[-1:]))
    if (boundaries[1:] <= boundaries[:-1]).any():
        raise ValueError("Boundary times are not strictly increasing in the input dtype")
    return boundaries
