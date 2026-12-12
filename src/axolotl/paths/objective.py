"""Pair-normalized continuous expression training objective."""

from collections.abc import Callable
from math import isfinite

import torch
from torch import Tensor

from ..geometry import Geometry
from .energy import Energy, instantaneous_energy
from .interpolant import ExpressionInterpolant


def sampled_objective(
    model: ExpressionInterpolant,
    t: Tensor,
    a: Tensor,
    b: Tensor,
    encoder: Callable,
    geometry: Geometry,
    straight_energy: Energy,
    *,
    expression_weight: float,
) -> Tensor:
    """Mean over sampled pairs and times of the normalized instantaneous cost.

    Sample pairs by transport mass and times uniformly on [0,1]. Supply fixed
    straight integrals for the same ordered pairs, scale, encoder and metric.
    Both per-pair denominators must be strictly positive even at zero weight.
    """
    if not isfinite(expression_weight) or expression_weight < 0:
        raise ValueError("invalid expression regularization weight")
    for value in (straight_energy.latent, straight_energy.expression):
        if (
            value.shape != t.shape
            or value.device != t.device
            or value.dtype != t.dtype
            or value.requires_grad
            or not torch.isfinite(value).all()
            or (value <= 0).any()
        ):
            raise ValueError("expected fixed positive finite straight energies for each pair")
    q, u = model.position_and_velocity(t, a, b)
    e = instantaneous_energy(q, u, encoder, geometry, model.scale)
    return (
        e.latent / straight_energy.latent
        + expression_weight * e.expression / straight_energy.expression
    ).mean()
