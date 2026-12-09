"""Identity-preserving straight molecular paths on sparse transport support."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .paths import sample_path, straight_path
from .population import ordered_ids


@dataclass(frozen=True)
class WeightedPaths:
    """Canonical row-major edges. The edge ordinal identifies a path within this plan."""

    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    source: Tensor
    target: Tensor
    mass: Tensor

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
        from ..optimal_transport.coupling import SparseCoupling

        return SparseCoupling(
            self.mass,
            self.source,
            self.target,
            (len(self.source_ids), len(self.target_ids)),
            mass_tolerance=1e-12,
        )

    def batches(self, source, target, times, *, batch_size):
        """Yield (path slice, molecular states) on a shared parameter grid.

        Source and target MolecularPopulation objects supply ordered observations
        and genes. Their latent fields are never interpolated. Use encode_states
        on a yielded batch when recomputed encoder coordinates are required.
        """
        if source.observations != self.source_ids or target.observations != self.target_ids:
            raise ValueError("observation order differs from the coupling")
        if (
            source.genes != target.genes
            or source.q.shape != (len(self.source_ids), len(source.genes))
            or target.q.shape != (len(self.target_ids), len(target.genes))
            or times.ndim != 1
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError("invalid molecular axes, parameter grid or batch size")
        for start in range(0, len(self.mass), batch_size):
            sl = slice(start, min(start + batch_size, len(self.mass)))
            knots = straight_path(source.q[self.source[sl]], target.q[self.target[sl]], 2)
            yield sl, sample_path(knots, times.expand(len(knots), -1))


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
