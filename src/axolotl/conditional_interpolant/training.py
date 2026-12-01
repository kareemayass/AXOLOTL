"""Fit only the deformation network under a caller-supplied fixed coupling."""

from dataclasses import asdict, dataclass
from math import isfinite

import torch
from torch import Tensor

from ..geometry import Geometry
from ..optimal_transport import Coupling
from .model import Interpolant, LearnedInterpolant, LinearInterpolant, _validate_seed


@dataclass(frozen=True)
class TrainingConfig:
    """Explicit Adam, fixed-validation and early-stopping settings."""

    batch_size: int
    learning_rate: float
    max_steps: int
    validation_frequency: int
    validation_samples: int
    patience: int | None
    min_improvement: float
    seed: int

    def __post_init__(self) -> None:
        _validate_seed(self.seed)
        for name in ("batch_size", "max_steps", "validation_frequency", "validation_samples"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.patience is not None and (type(self.patience) is not int or self.patience < 1):
            raise ValueError("patience must be None or a positive integer")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("min_improvement must be finite and nonnegative")


def _sample_batch(
    source: Tensor, target: Tensor, coupling: Coupling, count: int,
    pair_generator: torch.Generator, time_generator: torch.Generator,
) -> tuple[Tensor, Tensor, Tensor]:
    source_indices, target_indices = coupling.sample(count, generator=pair_generator)
    time = torch.rand(count, device=source.device, dtype=source.dtype, generator=time_generator)
    return time, source[source_indices.to(source.device)], target[target_indices.to(target.device)]


def _energy(
    model: Interpolant, geometry: Geometry, batch: tuple[Tensor, Tensor, Tensor],
) -> Tensor:
    position, velocity = model.position_and_velocity(*batch)
    return geometry.squared_norm(position, velocity)


@torch.no_grad()
def _validation_energy(
    model: Interpolant, geometry: Geometry, samples: tuple[Tensor, Tensor, Tensor],
    batch_size: int, step: int,
) -> float:
    total = samples[0].new_zeros(())
    count = len(samples[0])
    for start in range(0, count, batch_size):
        stop = start + batch_size
        batch = (samples[0][start:stop], samples[1][start:stop], samples[2][start:stop])
        # Weight by the number of samples even for the last partial chunk.
        total += _energy(model, geometry, batch).sum() / count
    value = total.item()
    if not isfinite(value):
        raise FloatingPointError(f"Nonfinite validation energy at step {step}")
    return value


def _validate_populations(
    model: LearnedInterpolant, source: Tensor, target: Tensor, coupling: Coupling,
) -> None:
    parameter = next(model.parameters())
    for name, states, positions in (
        ("source", source, coupling.source_positions), ("target", target, coupling.target_positions),
    ):
        if not isinstance(states, Tensor) or states.layout != torch.strided:
            raise TypeError(f"{name} must be a dense tensor")
        if states.ndim != 2 or not len(states) or states.shape[1] != model.config.latent_dim:
            raise ValueError(f"{name} must have nonempty shape (population, latent_dim)")
        if states.device != parameter.device or states.dtype != parameter.dtype:
            raise ValueError(f"{name} must share network dtype and device")
        if not torch.isfinite(states).all():
            raise ValueError(f"{name} states must be finite")
        if positions.max().item() >= len(states):
            raise ValueError(f"Coupling {name} positions exceed the supplied population")


@torch.enable_grad()
def fit_interpolant(
    model: LearnedInterpolant, source: Tensor, target: Tensor, *,
    geometry: Geometry, coupling: Coupling, config: TrainingConfig,
) -> dict:
    """Fit in place, restore the best validation state and return its training report.

    Population tensors have shape (population, latent_dim) and are read only.
    The fitted model is left in evaluation mode after normal completion.
    """
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Interpolant fitting requires inference mode to be disabled")
    _validate_populations(model, source, target, coupling)
    source, target = source.detach(), target.detach()
    seeds = [(config.seed + offset) % 2**63 for offset in range(4)]
    train_pairs, train_times, val_pairs, val_times = (
        torch.Generator(device=device).manual_seed(seed)
        for device, seed in zip(("cpu", source.device, "cpu", source.device), seeds)
    )
    validation = _sample_batch(source, target, coupling, config.validation_samples, val_pairs, val_times)
    model.eval()
    linear_energy = _validation_energy(LinearInterpolant(), geometry, validation, config.batch_size, 0)
    initial_energy = _validation_energy(model, geometry, validation, config.batch_size, 0)
    validation_history = [{"step": 0, "energy": initial_energy}]
    training_history = []
    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    best_energy = patience_reference = initial_energy
    best_step = checks_without_improvement = 0
    stopping_reason = "max_steps"
    parameters = tuple(model.parameters())
    model.training_metadata = None
    optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
    for step in range(1, config.max_steps + 1):
        model.train()
        batch = _sample_batch(source, target, coupling, config.batch_size, train_pairs, train_times)
        optimizer.zero_grad(set_to_none=True)
        loss = _energy(model, geometry, batch).mean()
        value = loss.item()
        if not isfinite(value):
            raise FloatingPointError(f"Nonfinite training energy at step {step}")
        torch.autograd.backward(loss, inputs=parameters)
        for name, parameter in model.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(f"Missing or nonfinite gradient for {name} at step {step}")
        optimizer.step()
        training_history.append({"step": step, "energy": value})
        if step % config.validation_frequency != 0 and step != config.max_steps:
            continue
        model.eval()
        energy = _validation_energy(model, geometry, validation, config.batch_size, step)
        validation_history.append({"step": step, "energy": energy})
        if energy < best_energy:
            best_energy, best_step = energy, step
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if patience_reference - energy > config.min_improvement:
            patience_reference, checks_without_improvement = energy, 0
        else:
            checks_without_improvement += 1
            if config.patience is not None and checks_without_improvement >= config.patience:
                stopping_reason = "early_stopping"
                break
    model.load_state_dict(best_state)
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    report = {
        "config": asdict(config), "training_history": training_history,
        "validation_history": validation_history, "linear_validation_energy": linear_energy,
        "best_step": best_step, "best_validation_energy": best_energy,
        "steps_completed": step, "stopping_reason": stopping_reason,
        "runtime": {
            "torch_version": str(torch.__version__), "device": str(source.device),
            "dtype": str(source.dtype), "generator_seeds": seeds,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
            "geometry_training_mode": geometry.training,
        },
    }
    model.training_metadata = report
    return report
