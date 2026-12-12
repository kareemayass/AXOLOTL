"""Observation and feature axes for weighted expression populations."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def ordered_ids(values: Sequence[str], size: int) -> tuple[str, ...]:
    """Validate an ordered axis without filtering or relabeling identifiers."""
    ids = tuple(values)
    if (
        isinstance(values, str)
        or len(ids) != size
        or len(set(ids)) != size
        or not all(isinstance(s, str) and s for s in ids)
    ):
        raise ValueError("expected one unique nonempty identifier per axis position")
    return ids


def population_weights(observations, *, donors=None, dtype=torch.float64):
    """Within one selected grade, give equal mass to cells or to donors.

    donors maps original observation identifiers to original donor identifiers.
    A donor represented at multiple grades enters each grade separately.
    """
    ids = ordered_ids(observations, len(observations))
    if not ids or dtype not in (torch.float32, torch.float64):
        raise ValueError("expected a nonempty population and floating precision")
    if donors is None:
        return torch.full((len(ids),), 1 / len(ids), dtype=dtype)
    if any(obs not in donors for obs in ids):
        raise ValueError("missing observation in donor mapping")
    groups = [donors[obs] for obs in ids]
    if not all(
        (isinstance(g, str) and g) or (isinstance(g, (int, np.integer)) and not isinstance(g, bool))
        for g in groups
    ):
        raise ValueError("expected original integer or nonempty string donor identifiers")
    counts = Counter(groups)
    return torch.tensor([1 / (len(counts) * counts[g]) for g in groups], dtype=dtype)


@dataclass(frozen=True)
class ExpressionPopulation:
    """Observed expression (rows by ordered features), row masses and optional aligned coordinates.

    All arrays share the observation axis. Supply encoded coordinates in the original
    row order and identify their representation explicitly. Treat tensors as read-only.
    """

    expression: Tensor
    observations: tuple[str, ...]
    features: tuple[str, ...]
    weights: Tensor
    encoded: Tensor | None = None
    coordinate_system: str | None = None

    def __post_init__(self) -> None:
        x, w = self.expression, self.weights
        if (
            x.ndim != 2
            or not x.numel()
            or x.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("expected finite nonnegative expression")
        object.__setattr__(self, "observations", ordered_ids(self.observations, len(x)))
        object.__setattr__(self, "features", ordered_ids(self.features, x.shape[1]))
        if (
            w.shape != (len(x),)
            or w.dtype not in (torch.float32, torch.float64)
            or w.device != x.device
            or not torch.isfinite(w).all()
            or (w < 0).any()
            or abs(float(w.double().sum()) - 1) > max(1e-12, torch.finfo(w.dtype).eps)
        ):
            raise ValueError("expected aligned probability weights")
        z = self.encoded
        if z is None:
            if self.coordinate_system is not None:
                raise ValueError("unexpected coordinate system without coordinates")
        elif (
            z.ndim != 2
            or z.shape[0] != len(x)
            or not z.shape[1]
            or z.device != x.device
            or z.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(z).all()
            or not isinstance(self.coordinate_system, str)
            or not self.coordinate_system.strip()
        ):
            raise ValueError("expected aligned finite coordinates and their representation name")
