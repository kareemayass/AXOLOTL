"""Nonnegative conditional molecular interpolation with encoder-induced velocities."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..conditional_interpolant import InterpolantConfig, LearnedInterpolant
from .energy import encoded_velocity


class MolecularInterpolant(nn.Module):
    """Shared residual MLP on standardized molecular endpoint pairs and scalar time."""

    def __init__(self, scale: Tensor, config: InterpolantConfig, *, epsilon: float):
        super().__init__()
        if (
            scale.shape != (config.latent_dim,)
            or scale.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
            or not math.isfinite(epsilon)
            or epsilon <= 0
        ):
            raise ValueError("expected aligned positive scales and smoothing coefficient")
        self.register_buffer("scale", scale.detach().clone())
        self.epsilon = epsilon
        self.network = LearnedInterpolant(config, device=scale.device, dtype=scale.dtype).network

    def forward(self, t: Tensor, a: Tensor, b: Tensor) -> Tensor:
        """Return molecular positions for row-aligned pairs at times of shape (pairs,)."""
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
            raise ValueError("invalid molecular endpoints or interpolation times")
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

    def position_and_velocity(self, t, a, b):
        """Return q and its row-wise time derivative, retaining parameter gradients."""
        t = t.contiguous()
        return torch.func.jvp(lambda u: self(u, a, b), (t,), (torch.ones_like(t),))

    def encoded_state(self, t, a, b, encoder):
        """Return molecular position, molecular velocity, encoded position and latent velocity."""
        q, u = self.position_and_velocity(t, a, b)
        z, v = encoded_velocity(q, u, encoder)
        return q, u, z, v
