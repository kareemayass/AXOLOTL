"""Measure population progress and reconstruct shared segment boundaries."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .._module_modes import evaluation_mode
from ..geometry import Geometry
from ..ode_integration import Dopri5Config, IntegrationResult, RK4Config, integrate


@dataclass(frozen=True)
class SegmentationResult:
    """Sampled arc lengths and the independent boundary integration."""

    speeds: Tensor
    cumulative_lengths: Tensor
    mean_cumulative_length: Tensor
    progress: Tensor
    boundary_integration: IntegrationResult

    @property
    def boundary_times(self) -> Tensor:
        """Shared normalized times with shape (S+1,)."""
        return self.boundary_integration.times

    @property
    def boundary_states(self) -> Tensor:
        """Reintegrated states in input population order, shape (S+1, N, d)."""
        return self.boundary_integration.states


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


@torch.no_grad()
def geometric_speeds(
    times: Tensor,
    states: Tensor,
    *,
    vector_field: Callable[[Tensor, Tensor], Tensor],
    geometry: Geometry,
    batch_size: int | None = None,
) -> Tensor:
    """Return speed (T, N) from sampled states (T, N, d), using scalar field times."""
    _validate_tensor(states, 3, "states")
    _validate_grid(times, states)
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError("batch_size must be a positive integer or None")

    n = states.shape[1]
    limit = n if batch_size is None else min(batch_size, n)
    speeds = states.new_empty((len(times), n))
    with evaluation_mode(vector_field, geometry):
        for time_index, time in enumerate(times.detach()):
            for start in range(0, n, limit):
                stop = min(start + limit, n)
                position = states[time_index, start:stop].detach()
                if not torch.isfinite(position).all():
                    raise ValueError(f"Nonfinite trajectory states at time index {time_index}")
                velocity = vector_field(time, position)
                if (
                    not isinstance(velocity, Tensor)
                    or velocity.layout != torch.strided
                    or velocity.shape != position.shape
                    or velocity.dtype != position.dtype
                    or velocity.device != position.device
                ):
                    raise ValueError(
                        "Velocity must match trajectory position shape, dtype and device"
                    )
                if not torch.isfinite(velocity).all():
                    raise ValueError(f"Nonfinite velocity at time index {time_index}")
                speed = geometry.norm(position, velocity)
                if (
                    not isinstance(speed, Tensor)
                    or speed.layout != torch.strided
                    or speed.shape != (stop - start,)
                    or speed.dtype != position.dtype
                    or speed.device != position.device
                ):
                    raise ValueError(
                        "Geometry norm must return one speed per cell with matching dtype and device"
                    )
                if not torch.isfinite(speed).all() or (speed < 0).any():
                    raise ValueError(
                        f"Geometry returned nonfinite or negative speeds at time index {time_index}"
                    )
                speeds[time_index, start:stop] = speed
    return speeds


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


def reconstruct_boundaries(
    boundary_times: Tensor,
    initial_states: Tensor,
    *,
    vector_field: Callable[[Tensor, Tensor], Tensor],
    solver: Dopri5Config | RK4Config,
    batch_size: int | None = None,
) -> IntegrationResult:
    """Reintegrate original initial states at supplied boundary times."""
    return integrate(
        vector_field=vector_field,
        initial_states=initial_states,
        times=boundary_times,
        solver=solver,
        batch_size=batch_size,
    )


@torch.no_grad()
def segment_trajectories(
    trajectories: IntegrationResult,
    *,
    vector_field: Callable[[Tensor, Tensor], Tensor],
    geometry: Geometry,
    n_segments: int,
    solver: Dopri5Config | RK4Config,
    evaluation_batch_size: int | None = None,
    integration_batch_size: int | None = None,
) -> SegmentationResult:
    """Measure arc length on the sampled grid and reintegrate at shared boundaries."""
    _validate_segments(n_segments)
    times, states = trajectories.times, trajectories.states
    speeds = geometric_speeds(
        times,
        states,
        vector_field=vector_field,
        geometry=geometry,
        batch_size=evaluation_batch_size,
    )
    cumulative = cumulative_arc_lengths(times, speeds)
    mean, progress = population_progress(cumulative)
    boundaries = select_boundary_times(times, progress, n_segments)
    result = reconstruct_boundaries(
        boundaries,
        states[0],
        vector_field=vector_field,
        solver=solver,
        batch_size=integration_batch_size,
    )
    return SegmentationResult(speeds, cumulative, mean, progress, result)
