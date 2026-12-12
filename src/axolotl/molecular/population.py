"""Paired, ordered molecular and latent observations."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..population import ordered_ids


def encode_states(q: Tensor, encoder: Callable[[Tensor], Tensor]) -> Tensor:
    """Encode pointwise through a row-matrix interface, preserving leading axes and gradients."""
    if (
        q.ndim < 2
        or not q.numel()
        or q.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(q).all()
    ):
        raise ValueError("expected finite floating molecular coordinates")
    flat = q.reshape(-1, q.shape[-1])
    z = encoder(flat)
    if (
        z.ndim != 2
        or z.shape[0] != len(flat)
        or not z.shape[1]
        or z.device != q.device
        or z.dtype != q.dtype
        or not torch.isfinite(z).all()
    ):
        raise ValueError(
            "encoder must preserve rows, device and precision and return finite coordinates"
        )
    return z.reshape(*q.shape[:-1], z.shape[-1])


@dataclass(frozen=True)
class MolecularPopulation:
    """Aggregates and their recomputed coordinates with original ordered axes."""

    q: Tensor
    z: Tensor
    observations: tuple[str, ...]
    genes: tuple[str, ...]

    @classmethod
    def encode(cls, q, encoder, observations, genes):
        """Construct a population from a row-aligned molecular matrix."""
        if q.ndim != 2:
            raise ValueError("expected a molecular matrix")
        obs = ordered_ids(observations, len(q))
        features = ordered_ids(genes, q.shape[1])
        return cls(q, encode_states(q, encoder), obs, features)
