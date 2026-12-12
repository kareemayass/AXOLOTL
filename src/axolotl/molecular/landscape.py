"""Continuous mixtures joined by observed population boundaries."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from ..optimal_transport.support import CouplingSupport
from .energy import straight_state
from .population import MolecularPopulation, encode_states


@dataclass(frozen=True)
class LandscapeBatch:
    """Positions in the two named grade axes, or one observed axis at a boundary."""

    source_grade: int
    target_grade: int
    source: Tensor
    target: Tensor
    mass: Tensor
    molecular: Tensor
    latent: Tensor


def configurations(a, b, time, interpolant, encoder):
    """Evaluate row-aligned endpoints at one local parameter."""
    t = a.new_full((len(a),), time)
    q = straight_state(t, a, b)[0] if interpolant is None else interpolant(t, a, b)
    if q.shape != a.shape or q.dtype != a.dtype or q.device != a.device or (q < 0).any():
        raise ValueError("invalid molecular configurations")
    return q, encode_states(q, encoder)


class WeightedLandscape:
    """Equal-width intervals with original observation identities and fixed joint laws."""

    def __init__(
        self,
        populations: tuple[MolecularPopulation, ...],
        plans: tuple[CouplingSupport, ...],
        *,
        mass_tolerance: float,
    ):
        if not plans or len(populations) != len(plans) + 1 or not 0 < mass_tolerance < 1:
            raise ValueError("expected one plan per adjacent pair and a positive mass tolerance")
        boundaries = []
        for j, plan in enumerate(plans):
            a, b = populations[j : j + 2]
            if (
                a.observations != plan.source_ids
                or b.observations != plan.target_ids
                or a.genes != b.genes
            ):
                raise ValueError("misaligned observation or gene identities")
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

    def batches(self, severity, *, interpolant, encoder, batch_size):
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
                    yield LandscapeBatch(grade, grade, idx, idx, mass[idx], pop.q[idx], pop.z[idx])
                return
        j = next(i for i in range(intervals) if severity < (i + 1) / intervals)
        time = (severity - j / intervals) * intervals
        plan = self.plans[j]
        a, b = self.populations[j : j + 2]
        for start in range(0, len(plan.mass), batch_size):
            sl = slice(start, start + batch_size)
            i, h = plan.source[sl], plan.target[sl]
            q, z = configurations(a.q[i], b.q[h], time, interpolant, encoder)
            yield LandscapeBatch(j, j + 1, i, h, plan.mass[sl], q, z)
