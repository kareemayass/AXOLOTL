"""Common local operations for Riemannian metrics."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


def validate_tensors(*tensors: Tensor) -> torch.Size:
    """Validate coordinate tensors and return their broadcast batch shape."""
    for tensor in tensors:
        if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
            raise TypeError("Geometry inputs must be dense PyTorch tensors")
        if tensor.dtype not in (torch.float32, torch.float64):
            raise TypeError("Geometry inputs must have dtype float32 or float64")
        if tensor.ndim == 0 or tensor.shape[-1] == 0:
            raise ValueError("Geometry inputs require a nonempty final coordinate axis")
        if tensor.shape[-1] != tensors[0].shape[-1]:
            raise ValueError("Geometry inputs must match along the final coordinate axis")
        if tensor.dtype != tensors[0].dtype:
            raise TypeError("Geometry inputs must have the same dtype")
        if tensor.device != tensors[0].device:
            raise ValueError("Geometry inputs must be on the same device")
        if not torch.isfinite(tensor).all():
            raise ValueError("Geometry inputs must be finite")
    try:
        return torch.broadcast_shapes(*(tensor.shape[:-1] for tensor in tensors))
    except RuntimeError as exc:
        raise ValueError("Geometry input leading dimensions cannot broadcast") from exc


class Geometry(nn.Module, ABC):
    """Local Riemannian operations on tensors with coordinates on the last axis."""

    @abstractmethod
    def squared_norm(self, z: Tensor, v: Tensor) -> Tensor:
        """Return vᵀ G(z) v over the broadcast leading dimensions."""

    def norm(self, z: Tensor, v: Tensor) -> Tensor:
        """Return the local norm over the broadcast leading dimensions."""
        return self.squared_norm(z, v).sqrt()

    def inner_product(self, z: Tensor, u: Tensor, v: Tensor) -> Tensor:
        """Return uᵀ G(z) v over the broadcast leading dimensions."""
        validate_tensors(z, u, v)
        return (self.squared_norm(z, u + v) - self.squared_norm(z, u - v)) / 4


class EuclideanGeometry(Geometry):
    """Identity metric in any positive latent dimension."""

    def squared_norm(self, z: Tensor, v: Tensor) -> Tensor:
        """Sum squared coordinates of v with zero positional gradient."""
        validate_tensors(z, v)
        return v.square().sum(dim=-1) + z[..., 0] * 0

    def inner_product(self, z: Tensor, u: Tensor, v: Tensor) -> Tensor:
        """Return the direct Euclidean dot product with zero positional gradient."""
        validate_tensors(z, u, v)
        return (u * v).sum(dim=-1) + z[..., 0] * 0
