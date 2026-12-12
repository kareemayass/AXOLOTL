"""Continuous mixtures joined by observed population boundaries."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from ..optimal_transport.support import CouplingSupport
from ..population import ExpressionPopulation
from .energy import encode_states, straight_state


@dataclass(frozen=True)
class LandscapeBatch:
    """Positions in the two named grade axes, or one observed axis at a boundary."""

    source_grade: int
    target_grade: int
    source: Tensor
    target: Tensor
    mass: Tensor
    expression: Tensor
    latent: Tensor | None


def _configurations(
    a: Tensor, b: Tensor, time: float, interpolant: Callable | None, encoder: Callable | None
) -> tuple[Tensor, Tensor | None]:
    """Evaluate row-aligned endpoints at one local parameter."""
    t = a.new_full((len(a),), time)
    q = straight_state(t, a, b)[0] if interpolant is None else interpolant(t, a, b)
    if (
        q.shape != a.shape
        or q.dtype != a.dtype
        or q.device != a.device
        or not torch.isfinite(q).all()
        or (q < 0).any()
    ):
        raise ValueError("invalid expression configurations")
    return q, encode_states(q, encoder) if encoder is not None else None


class WeightedLandscape:
    """Equal-width intervals with original observation identities and fixed joint laws."""

    def __init__(
        self,
        populations: tuple[ExpressionPopulation, ...],
        plans: tuple[CouplingSupport, ...],
        *,
        mass_tolerance: float,
    ):
        if not plans or len(populations) != len(plans) + 1 or not 0 < mass_tolerance < 1:
            raise ValueError("expected one plan per adjacent pair and a positive mass tolerance")
        boundaries = []
        for j, plan in enumerate(plans):
            a, b = populations[j : j + 2]
            plan.validate_populations(a, b, mass_tolerance=mass_tolerance)
            if (
                a.expression.dtype != b.expression.dtype
                or a.expression.device != b.expression.device
            ):
                raise ValueError("endpoint precision or device mismatch")
            law = plan.as_sparse_coupling()
            left = torch.bincount(law.rows, weights=law.probabilities, minlength=law.shape[0])
            right = torch.bincount(law.columns, weights=law.probabilities, minlength=law.shape[1])
            if j and not torch.allclose(left, boundaries[-1], atol=mass_tolerance, rtol=0):
                raise ValueError("shared observed marginal differs between intervals")
            if not j:
                boundaries.append(left)
            boundaries.append(right)
        self.populations = populations
        self.plans = plans
        self.boundaries = tuple(boundaries)

    def batches(
        self,
        severity: float,
        *,
        interpolant: Callable | None,
        encoder: Callable | None,
        batch_size: int,
    ) -> Iterator[LandscapeBatch]:
        """Yield observed atoms at grade boundaries or all weighted edge states inside."""
        if (
            not isfinite(severity)
            or not 0 <= severity <= 1
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("expected severity in [0,1] and a positive integer batch size")
        intervals = len(self.plans)
        for grade, pop in enumerate(self.populations):
            if severity == grade / intervals:
                mass = self.boundaries[grade]
                rows = torch.nonzero(mass > 0).flatten()
                for idx in rows.split(batch_size):
                    yield LandscapeBatch(
                        grade,
                        grade,
                        idx,
                        idx,
                        mass[idx],
                        pop.expression[idx],
                        encode_states(pop.expression[idx], encoder)
                        if encoder is not None
                        else None,
                    )
                return
        j = next(i for i in range(intervals) if severity < (i + 1) / intervals)
        time = (severity - j / intervals) * intervals
        plan = self.plans[j]
        a, b = self.populations[j : j + 2]
        for start in range(0, len(plan.mass), batch_size):
            sl = slice(start, start + batch_size)
            i, h = plan.source[sl], plan.target[sl]
            q, z = _configurations(a.expression[i], b.expression[h], time, interpolant, encoder)
            yield LandscapeBatch(j, j + 1, i, h, plan.mass[sl], q, z)
