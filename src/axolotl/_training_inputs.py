"""Shared endpoint and random-stream contracts for population training."""

import torch
from torch import Tensor

from .optimal_transport import Coupling


def validate_populations(
    source: Tensor,
    target: Tensor,
    coupling: Coupling,
    *,
    latent_dim: int,
    parameter: Tensor,
) -> None:
    for name, states, positions in (
        ("source", source, coupling.source_positions),
        ("target", target, coupling.target_positions),
    ):
        if not isinstance(states, Tensor) or states.layout != torch.strided:
            raise TypeError(f"{name} population must be a dense tensor")
        if states.ndim != 2 or not len(states) or states.shape[1] != latent_dim:
            raise ValueError(f"{name} population requires nonempty shape (population, latent_dim)")
        if states.dtype != parameter.dtype or states.device != parameter.device:
            raise ValueError(f"{name} population must match model dtype and device")
        if not torch.isfinite(states).all():
            raise ValueError(f"{name} population must be finite")
        if positions.max().item() >= len(states):
            raise ValueError(f"Coupling {name} positions exceed the supplied population")


def training_streams(
    seed: int,
    device: torch.device,
) -> tuple[list[int], tuple[torch.Generator, ...]]:
    """Return seeds and generators in train-pair/time, validation-pair/time order."""
    seeds = [(seed + offset) % 2**63 for offset in range(4)]
    generators = tuple(
        torch.Generator(device=placement).manual_seed(value)
        for placement, value in zip(("cpu", device, "cpu", device), seeds, strict=False)
    )
    return seeds, generators
