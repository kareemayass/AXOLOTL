"""Model-independent batched integration in normalized time."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import torch
from torch import Tensor

from .._module_modes import evaluation_mode


@dataclass(frozen=True)
class Dopri5Config:
    """Adaptive Dormand–Prince tolerances and trial-step budget per batch."""

    rtol: float
    atol: float
    max_internal_steps: int

    def __post_init__(self) -> None:
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.max_internal_steps) is not int or not 0 < self.max_internal_steps < 2**31:
            raise ValueError("max_internal_steps must be a positive int32 integer")


@dataclass(frozen=True)
class RK4Config:
    """Fixed internal step size in normalized time, independent of output times."""

    step_size: float

    def __post_init__(self) -> None:
        if isinstance(self.step_size, bool) or not isfinite(self.step_size) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")


class IntegrationError(RuntimeError):
    """A field or numerical solver returned an invalid integration."""


@dataclass(frozen=True)
class IntegrationDiagnostics:
    """Numerical provenance and field-call counts for the requested solve."""

    method: str
    solver: Dopri5Config | RK4Config
    population_size: int
    latent_dim: int
    batch_size: int
    batch_sizes: tuple[int, ...]
    evaluations_per_batch: tuple[int, ...]
    total_evaluations: int
    cell_evaluations: int
    runtime_seconds: float
    dtype: torch.dtype
    device: torch.device
    backend_version: str


@dataclass(frozen=True)
class IntegrationResult:
    """Integrated states (T, N, d), requested times (T,), and diagnostics."""

    states: Tensor
    times: Tensor
    diagnostics: IntegrationDiagnostics


class _CheckedField:
    def __init__(
        self, field: Callable[[Tensor, Tensor], Tensor], end_time: Tensor, max_steps: int | None
    ) -> None:
        self.field = field
        self.end_time = end_time
        self.max_steps = max_steps
        self.evaluations = 0
        self.steps = 0

    def __call__(self, time: Tensor, states: Tensor) -> Tensor:
        if not (torch.isfinite(time) & (time >= 0) & (time <= self.end_time)):
            raise IntegrationError(
                f"Solver evaluation outside the requested time interval: {time.item():g}"
            )
        if not torch.isfinite(states).all():
            raise IntegrationError("Solver produced a nonfinite internal state")
        self.evaluations += 1
        velocity = self.field(time, states)
        if (
            not isinstance(velocity, Tensor)
            or velocity.layout != torch.strided
            or velocity.shape != states.shape
            or velocity.dtype != states.dtype
            or velocity.device != states.device
        ):
            raise IntegrationError(
                "Velocity must be a dense tensor matching state shape, dtype and device"
            )
        if not torch.isfinite(velocity).all():
            raise IntegrationError("Velocity field returned nonfinite values")
        return velocity

    def callback_step(self, time: Tensor, states: Tensor, step: Tensor) -> None:
        self.steps += 1
        if self.max_steps is not None and self.steps > self.max_steps:
            raise IntegrationError("DOPRI5 exceeded max_internal_steps for the population batch")


def _validate_inputs(initial_states: Tensor, times: Tensor) -> None:
    for name, tensor in (("initial_states", initial_states), ("times", times)):
        if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
            raise TypeError(f"{name} must be a dense tensor")
        if tensor.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"{name} must use float32 or float64")
    if initial_states.ndim != 2 or not initial_states.numel():
        raise ValueError("initial_states requires nonempty shape (N, d)")
    if times.ndim != 1 or not len(times):
        raise ValueError("times requires nonempty shape (T,)")
    if initial_states.dtype != times.dtype or initial_states.device != times.device:
        raise ValueError("initial_states and times must share dtype and device")
    if not torch.isfinite(initial_states).all() or not torch.isfinite(times).all():
        raise ValueError("initial_states and times must be finite")
    if times[0] != 0 or times[-1] > 1 or (times[1:] <= times[:-1]).any():
        raise ValueError("times must start at zero and increase strictly within [0, 1]")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def integrate(
    *,
    vector_field: Callable[[Tensor, Tensor], Tensor],
    initial_states: Tensor,
    times: Tensor,
    solver: Dopri5Config | RK4Config,
    batch_size: int | None = None,
) -> IntegrationResult:
    """Integrate a read-only field and assemble states in their original order.

    Supply float32 or float64 states (N, d) and matching times (T,).
    A batch size of None uses one solve for the entire population.
    """
    _validate_inputs(initial_states, times)
    if not callable(vector_field):
        raise TypeError("vector_field must be callable")
    n, d = initial_states.shape
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError("batch_size must be a positive integer or None")
    limit = min(batch_size, n) if batch_size is not None else n
    import torchdiffeq

    initial_states, times = initial_states.detach(), times.detach().clone()
    max_steps = None
    if isinstance(solver, Dopri5Config):
        method = "dopri5"
        max_steps = solver.max_internal_steps
        kwargs = {
            "rtol": solver.rtol,
            "atol": solver.atol,
            "options": {"first_step": times[-1], "step_t": times[-1:], "max_num_steps": max_steps},
        }
    elif isinstance(solver, RK4Config):
        method = "rk4"
        step = times.new_tensor(solver.step_size)
        if not torch.isfinite(step) or (len(times) > 1 and times[-1] + step == times[-1]):
            raise ValueError("RK4 step_size is outside the usable range of the time dtype")
        kwargs = {"options": {"step_size": solver.step_size, "interp": "linear"}}
    else:
        raise TypeError("solver must be Dopri5Config or RK4Config")

    batch_sizes, counts = [], []
    states = None if limit == n else initial_states.new_empty((len(times), n, d))
    _synchronize(times.device)
    started = perf_counter()
    with evaluation_mode(vector_field):
        for start in range(0, n, limit):
            stop = min(start + limit, n)
            field = _CheckedField(vector_field, times[-1], max_steps)
            batch = initial_states[start:stop].clone()
            try:
                integrated = (
                    torchdiffeq.odeint(field, batch, times, method=method, **kwargs)
                    if len(times) > 1
                    else batch.unsqueeze(0)
                )
                if not torch.isfinite(integrated).all():
                    raise IntegrationError("Solver returned nonfinite output states")
            except (AssertionError, IntegrationError) as exc:
                raise IntegrationError(
                    f"{method} failed for population rows [{start}, {stop}): {exc}"
                ) from exc
            if states is None:
                states = integrated
            else:
                states[:, start:stop].copy_(integrated)
                del integrated
            batch_sizes.append(stop - start)
            counts.append(field.evaluations)
    _synchronize(times.device)
    diagnostics = IntegrationDiagnostics(
        method=method,
        solver=solver,
        population_size=n,
        latent_dim=d,
        batch_size=limit,
        batch_sizes=tuple(batch_sizes),
        evaluations_per_batch=tuple(counts),
        total_evaluations=sum(counts),
        cell_evaluations=sum(b * c for b, c in zip(batch_sizes, counts, strict=False)),
        runtime_seconds=perf_counter() - started,
        dtype=times.dtype,
        device=times.device,
        backend_version=torchdiffeq.__version__,
    )
    return IntegrationResult(states, times, diagnostics)
