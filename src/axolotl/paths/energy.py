"""Continuous expression and latent energy on an explicitly supplied quadrature rule."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..geometry import Geometry


def encode_states(q: Tensor, encoder: Callable[[Tensor], Tensor]) -> Tensor:
    """Encode pointwise through a row-matrix interface, preserving leading axes and gradients."""
    if (
        q.ndim < 2
        or not q.numel()
        or q.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(q).all()
    ):
        raise ValueError("expected finite floating expression coordinates")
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
class Energy:
    """Per-row latent and standardized expression squared speeds, or their integrals."""

    latent: Tensor
    expression: Tensor


def straight_state(t: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Exact expression line and constant velocity, one time per endpoint pair."""
    if a.ndim != 2 or not a.numel() or a.shape != b.shape or t.shape != a.shape[:1]:
        raise ValueError("expected paired matrices and one time per row")
    if any(x.dtype != a.dtype or x.device != a.device for x in (t, b)):
        raise ValueError("incompatible endpoint or time precision/device")
    if (
        a.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
    ):
        raise ValueError("expected finite floating endpoints")
    if not torch.isfinite(t).all() or (t < 0).any() or (t > 1).any():
        raise ValueError("expected finite times in [0,1]")
    return torch.lerp(a, b, t[:, None]), b - a


def encoded_velocity(q: Tensor, velocity: Tensor, encoder: Callable) -> tuple[Tensor, Tensor]:
    """Return the pointwise frozen encoder value and its JVP along an expression velocity."""
    if (
        q.ndim != 2
        or velocity.shape != q.shape
        or velocity.dtype != q.dtype
        or velocity.device != q.device
        or not torch.isfinite(velocity).all()
    ):
        raise ValueError("invalid expression velocity")
    z, v = torch.func.jvp(lambda x: encode_states(x, encoder), (q,), (velocity,))
    if not torch.isfinite(v).all():
        raise ValueError("nonfinite encoder-induced velocity")
    return z, v


def instantaneous_energy(
    q: Tensor, velocity: Tensor, encoder: Callable, geometry: Geometry, scale: Tensor
) -> Energy:
    """Evaluate speeds at F(q) through a differentiable pointwise encoder JVP.

    The caller supplies frozen deterministic encoder and metric dependencies.
    Autograd remains enabled for the path and its trainable parameters.
    """
    if (
        q.ndim != 2
        or scale.shape != q.shape[1:]
        or scale.dtype != q.dtype
        or scale.device != q.device
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("invalid expression state, velocity or feature scale")
    z, v = encoded_velocity(q, velocity, encoder)
    latent = geometry.squared_norm(z, v)
    expression = (velocity / scale).square().sum(-1)
    if (
        latent.shape != q.shape[:1]
        or latent.dtype != q.dtype
        or latent.device != q.device
        or not torch.isfinite(latent).all()
        or (latent < 0).any()
        or not torch.isfinite(expression).all()
    ):
        raise ValueError("invalid squared speed")
    return Energy(latent, expression)


def gauss_legendre(order: int, panels: int, *, like: Tensor) -> tuple[Tensor, Tensor]:
    """Composite Gauss–Legendre times and probability weights on [0,1]."""
    if (
        type(order) is not int
        or type(panels) is not int
        or min(order, panels) < 1
        or like.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("expected positive quadrature dimensions and floating precision")
    x, w = np.polynomial.legendre.leggauss(order)
    return (
        like.new_tensor(((np.arange(panels)[:, None] + (x + 1) / 2) / panels).ravel()),
        like.new_tensor(np.tile(w / (2 * panels), panels)),
    )


def integrate_energy(
    state: Callable,
    a: Tensor,
    b: Tensor,
    encoder: Callable,
    geometry: Geometry,
    scale: Tensor,
    *,
    order: int,
    panels: int,
) -> Energy:
    """Integrate a row-wise (q, dq/dt) callable for each supplied endpoint pair.

    Each evaluation batches pairs at a single quadrature time. Refine order or
    panel count independently and inspect each pair before using normalization.
    """
    if (
        a.ndim != 2
        or not a.numel()
        or b.shape != a.shape
        or b.dtype != a.dtype
        or b.device != a.device
    ):
        raise ValueError("expected aligned endpoint matrices")
    t, w = gauss_legendre(order, panels, like=a)
    latent = expression = a.new_zeros(len(a))
    for time, weight in zip(t, w, strict=True):
        q, u = state(time.expand(len(a)), a, b)
        if q.shape != a.shape or q.dtype != a.dtype or q.device != a.device:
            raise ValueError("path must preserve endpoint axes, device and precision")
        speed = instantaneous_energy(q, u, encoder, geometry, scale)
        latent = latent + weight * speed.latent
        expression = expression + weight * speed.expression
    return Energy(latent, expression)


def piecewise_energy(
    knots: Tensor,
    encoder: Callable,
    geometry: Geometry,
    scale: Tensor,
    *,
    order: int,
    panels_per_segment: int,
) -> Energy:
    """Continuous energy of uniform piecewise-linear expression knots, split at corners.

    A unit-time integral on each segment is multiplied by the number of segments
    to account for the derivative and duration in global time.
    """
    if knots.ndim != 3 or knots.shape[1] < 2:
        raise ValueError("expected (pairs, at least two knots, features)")
    count = knots.shape[1] - 1
    latent = expression = knots.new_zeros(len(knots))
    for i in range(count):
        segment = integrate_energy(
            straight_state,
            knots[:, i],
            knots[:, i + 1],
            encoder,
            geometry,
            scale,
            order=order,
            panels=panels_per_segment,
        )
        latent = latent + count * segment.latent
        expression = expression + count * segment.expression
    return Energy(latent, expression)
