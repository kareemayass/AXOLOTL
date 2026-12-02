"""Population velocity regression against frozen conditional supervision."""

from contextlib import contextmanager
from dataclasses import asdict
from math import isfinite

import torch
from torch import Tensor, nn

from ..conditional_interpolant import Interpolant, TrainingConfig
from ..geometry import EuclideanGeometry, Geometry
from ..optimal_transport import Coupling
from .model import MLPVelocityField


@contextmanager
def _evaluation_mode(*modules: nn.Module):
    modes = [(child, child.training) for module in modules for child in module.modules()]
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for child, mode in modes:
            child.training = mode


@torch.no_grad()
def _supervision(
    source: Tensor, target: Tensor, coupling: Coupling, interpolant: Interpolant,
    count: int, pairs: torch.Generator, times: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    i, j = coupling.sample(count, generator=pairs)
    t = torch.rand(count, dtype=source.dtype, device=source.device, generator=times)
    z, u = interpolant.position_and_velocity(t, source[i.to(source.device)], target[j.to(target.device)])
    for value in (z, u):
        if value.shape != (count, source.shape[1]) or value.dtype != t.dtype or value.device != t.device:
            raise ValueError("Interpolant must return positions and velocities matching the endpoint batch")
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite conditional position or target velocity")
    return t, z.detach(), u.detach()


def _losses(model: MLPVelocityField, geometry: Geometry, batch: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    t, position, target = batch
    residual = model(t, position) - target
    if not torch.isfinite(residual).all():
        raise FloatingPointError("Nonfinite velocity regression residual")
    return geometry.squared_norm(position, residual)


@torch.no_grad()
def _validation_loss(model, geometry, samples, batch_size):
    count = len(samples[0])
    total = samples[0].new_zeros(())
    for start in range(0, count, batch_size):
        chunk = tuple(x[start:start + batch_size] for x in samples)
        total += _losses(model, geometry, chunk).sum() / count
    return total.item()


def _validate_populations(model, source, target, coupling):
    weight = next(model.parameters())
    for name, states, indices in (
        ("source", source, coupling.source_positions), ("target", target, coupling.target_positions),
    ):
        if not isinstance(states, Tensor) or states.layout != torch.strided:
            raise TypeError(f"{name} population must be a dense tensor")
        if states.ndim != 2 or not len(states) or states.shape[1] != model.config.latent_dim:
            raise ValueError(f"{name} population requires nonempty shape (population, latent_dim)")
        if states.dtype != weight.dtype or states.device != weight.device:
            raise ValueError(f"{name} population must match model dtype and device")
        if not torch.isfinite(states).all():
            raise ValueError(f"{name} population must be finite")
        if indices.max().item() >= len(states):
            raise ValueError(f"Coupling {name} positions exceed the supplied population")


@torch.enable_grad()
def fit_velocity_field(
    model: MLPVelocityField, source: Tensor, target: Tensor, *,
    interpolant: Interpolant, coupling: Coupling, config: TrainingConfig,
    geometry: Geometry | None = None,
) -> dict:
    """Fit in place with Adam and return the report for the restored best model.

    Source and target are ordered (population, latent_dim) tensors. The
    default regression geometry is Euclidean. Only model weights are updated.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Velocity field fitting requires inference mode to be disabled")
    _validate_populations(model, source, target, coupling)
    regression_geometry = EuclideanGeometry() if geometry is None else geometry
    with _evaluation_mode(interpolant, regression_geometry):
        return _fit(model, source, target, interpolant, coupling, config, regression_geometry)


def _fit(model, source, target, interpolant, coupling, config, geometry):
    seeds = [(config.seed + offset) % 2**63 for offset in range(4)]
    train_pairs, train_times, val_pairs, val_times = (
        torch.Generator(device=device).manual_seed(seed)
        for device, seed in zip(("cpu", source.device, "cpu", source.device), seeds)
    )
    # Chunk the one-time interpolant evaluation to bound its working memory.
    validation = (source.new_empty(config.validation_samples),
                  source.new_empty((config.validation_samples, source.shape[1])),
                  source.new_empty((config.validation_samples, source.shape[1])))
    for start in range(0, config.validation_samples, config.batch_size):
        stop = min(start + config.batch_size, config.validation_samples)
        samples = _supervision(source, target, coupling, interpolant, stop - start, val_pairs, val_times)
        for destination, values in zip(validation, samples):
            destination[start:stop].copy_(values)

    def validate(step):
        model.eval()
        try:
            value = _validation_loss(model, geometry, validation, config.batch_size)
        except FloatingPointError as exc:
            raise FloatingPointError(f"Invalid validation loss at step {step}: {exc}") from exc
        if not isfinite(value):
            raise FloatingPointError(f"Nonfinite validation loss at step {step}")
        return value

    best_loss = patience_reference = validate(0)
    best_step = stale_checks = 0
    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    validation_history = [{"step": 0, "loss": best_loss}]
    training_history = []
    stopping_reason = "max_steps"
    parameters = tuple(model.parameters())
    model.training_metadata = None
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    for step in range(1, config.max_steps + 1):
        model.train()
        try:
            batch = _supervision(source, target, coupling, interpolant, config.batch_size,
                                 train_pairs, train_times)
            loss = _losses(model, geometry, batch).mean()
        except FloatingPointError as exc:
            raise FloatingPointError(f"Invalid training loss at step {step}: {exc}") from exc
        value = loss.item()
        if not isfinite(value):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss, inputs=parameters)
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Missing or nonfinite gradient for {name} at step {step}")
        optimizer.step()
        training_history.append({"step": step, "loss": value})
        if step % config.validation_frequency and step != config.max_steps:
            continue
        value = validate(step)
        validation_history.append({"step": step, "loss": value})
        if value < best_loss:
            best_loss, best_step = value, step
            best_state = {key: weight.clone() for key, weight in model.state_dict().items()}
        if patience_reference - value > config.min_improvement:
            patience_reference, stale_checks = value, 0
        else:
            stale_checks += 1
            if config.patience is not None and stale_checks >= config.patience:
                stopping_reason = "early_stopping"
                break
    model.load_state_dict(best_state)
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    report = {
        "config": asdict(config), "training_history": training_history,
        "validation_history": validation_history, "best_step": best_step,
        "best_validation_loss": best_loss, "steps_completed": step,
        "stopping_reason": stopping_reason, "geometry": type(geometry).__name__,
        "interpolant": type(interpolant).__name__,
        "runtime": {
            "torch_version": str(torch.__version__), "device": str(source.device),
            "dtype": str(source.dtype), "generator_seeds": seeds,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
        },
    }
    model.training_metadata = report
    return report
