"""Nonnegative conditional expression interpolation with encoder-induced velocities."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .energy import encoded_velocity


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")


@dataclass(frozen=True)
class InterpolantConfig:
    """Network shape, activation and private initialization seed."""

    feature_dim: int
    seed: int
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    activation: str = "selu"

    def __post_init__(self) -> None:
        _validate_seed(self.seed)
        if type(self.feature_dim) is not int or self.feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        if (
            not isinstance(self.hidden_dims, tuple)
            or not self.hidden_dims
            or any(type(width) is not int or width < 1 for width in self.hidden_dims)
        ):
            raise ValueError("hidden_dims must be a nonempty tuple of positive integers")
        if self.activation not in ("selu", "silu"):
            raise ValueError("activation must be selu or silu")


class _Linear(nn.Linear):
    def reset_parameters(self) -> None:
        # The enclosing MLP initializes with its private generator.
        pass


def _network(
    config: InterpolantConfig, *, device: torch.device, dtype: torch.dtype
) -> nn.Sequential:
    generator = torch.Generator(device=device).manual_seed(config.seed)

    dims = (2 * config.feature_dim + 1, *config.hidden_dims, config.feature_dim)
    activation = nn.SELU if config.activation == "selu" else nn.SiLU
    layers: list[nn.Module] = []
    for n_in, n_out in zip(dims[:-2], dims[1:-1], strict=False):
        layer = _Linear(n_in, n_out, device=device, dtype=dtype)
        bound = 1 / sqrt(n_in)
        with torch.no_grad():
            layer.weight.uniform_(-bound, bound, generator=generator)
            layer.bias.uniform_(-bound, bound, generator=generator)
        layers.extend((layer, activation()))
    final = _Linear(dims[-2], dims[-1], device=device, dtype=dtype)
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


class ExpressionInterpolant(nn.Module):
    """Shared residual MLP on standardized expression endpoint pairs and scalar time."""

    def __init__(self, scale: Tensor, config: InterpolantConfig, *, epsilon: float):
        super().__init__()
        if (
            scale.shape != (config.feature_dim,)
            or scale.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
            or not math.isfinite(epsilon)
            or epsilon <= 0
        ):
            raise ValueError("expected aligned positive scales and smoothing coefficient")
        self.register_buffer("scale", scale.detach().clone())
        self.epsilon = epsilon
        self.network = _network(config, device=scale.device, dtype=scale.dtype)

    def forward(self, t: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """Return expression positions for row-aligned pairs at times of shape (pairs,)."""
        if (
            a.ndim != 2
            or a.shape != b.shape
            or a.shape[1:] != self.scale.shape
            or t.shape != a.shape[:1]
            or not t.numel()
            or any(v.dtype != self.scale.dtype or v.device != self.scale.device for v in (a, b, t))
            or not all(torch.isfinite(v).all() for v in (a, b, t))
            or (a < 0).any()
            or (b < 0).any()
            or (t < 0).any()
            or (t > 1).any()
        ):
            raise ValueError("invalid expression endpoints or interpolation times")
        t = t[:, None]
        r = self.scale * self.network(torch.cat((a / self.scale, b / self.scale, t), -1))
        window = t * (1 - t)
        x = torch.lerp(a, b, t) + window * r
        width = self.epsilon * self.scale
        tau = window * width
        # Outside the representable exponential range the correction rounds to zero.
        cutoff = -math.log(torch.finfo(x.dtype).tiny) + 40
        active = (tau > 0) & (x >= -cutoff * tau) & (x <= 36 * tau)
        ratio = torch.where(active, x, 0) / torch.where(active, tau, 1)
        interior = torch.where(active, tau * F.softplus(ratio, threshold=36), x.clamp_min(0))
        # Use the analytic one-sided derivatives at zero-valued endpoint features.
        left = b - a + r
        right = b - a - r
        left = torch.where(a == 0, width * F.softplus(left / width), left)
        right = torch.where(b == 0, -width * F.softplus(-right / width), right)
        return torch.where(t == 0, a + t * left, torch.where(t == 1, b + (t - 1) * right, interior))

    def position_and_velocity(self, t: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
        """Return q and its row-wise time derivative, retaining parameter gradients."""
        t = t.contiguous()
        return torch.func.jvp(lambda u: self(u, a, b), (t,), (torch.ones_like(t),))

    def encoded_state(
        self, t: Tensor, a: Tensor, b: Tensor, encoder: Callable[[Tensor], Tensor]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return expression position, expression velocity, encoded position and latent velocity."""
        q, u = self.position_and_velocity(t, a, b)
        z, v = encoded_velocity(q, u, encoder)
        return q, u, z, v
