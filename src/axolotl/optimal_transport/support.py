"""Ordered positive-mass support of a sparse joint probability law."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..population import ExpressionPopulation, ordered_ids


@dataclass(frozen=True)
class CouplingSupport:
    """Canonical row-major edges. The edge ordinal identifies a path within this plan."""

    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    source: Tensor
    target: Tensor
    mass: Tensor

    def __post_init__(self) -> None:
        for name in ("source_ids", "target_ids"):
            ids = getattr(self, name)
            object.__setattr__(self, name, ordered_ids(ids, len(ids)))
        if self.mass.dtype != torch.float64:
            raise ValueError("support requires float64 probabilities")
        self.as_sparse_coupling()

    def validate_populations(
        self, source: ExpressionPopulation, target: ExpressionPopulation, *, mass_tolerance: float
    ) -> None:
        """Check both ordered observation axes, shared feature order and plan marginals."""
        if source.features != target.features or not 0 <= mass_tolerance < 1:
            raise ValueError("inconsistent features or invalid marginal tolerance")
        for population, ids, indices in (
            (source, self.source_ids, self.source),
            (target, self.target_ids, self.target),
        ):
            marginal = torch.bincount(indices, weights=self.mass, minlength=len(ids))
            if population.observations != ids or not torch.allclose(
                marginal, population.weights.cpu().double(), rtol=0, atol=mass_tolerance
            ):
                raise ValueError("population identities or masses differ from transport support")

    @classmethod
    def from_coupling(cls, coupling, source_ids: Sequence[str], target_ids: Sequence[str]):
        """Read a sparse joint probability matrix on the two supplied observation axes."""
        from scipy import sparse

        if not sparse.issparse(coupling) or coupling.ndim != 2:
            raise ValueError("expected a sparse transport matrix")
        sources = ordered_ids(source_ids, coupling.shape[0])
        targets = ordered_ids(target_ids, coupling.shape[1])
        entries = coupling.tocoo(copy=True)
        if (
            entries.dtype != np.float64
            or not np.isfinite(entries.data).all()
            or (entries.data < 0).any()
            or not np.isclose(entries.data.sum(), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("expected finite nonnegative float64 joint probability mass")
        entries.sum_duplicates()
        entries.eliminate_zeros()
        order = np.lexsort((entries.col, entries.row))
        return cls(
            sources,
            targets,
            torch.from_numpy(entries.row[order].astype(np.int64)),
            torch.from_numpy(entries.col[order].astype(np.int64)),
            torch.from_numpy(entries.data[order]),
        )

    def as_sparse_coupling(self):
        """Expose the existing mass sampler; sampled rows index the two ordered ID axes."""
        from .coupling import SparseCoupling

        return SparseCoupling(
            self.mass,
            self.source,
            self.target,
            (len(self.source_ids), len(self.target_ids)),
            mass_tolerance=1e-12,
        )
