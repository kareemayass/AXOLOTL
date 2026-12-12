"""Batched straight paths on ordered transport support."""

from ..optimal_transport.support import CouplingSupport
from .paths import sample_path, straight_path


def straight_batches(support: CouplingSupport, source, target, times, *, batch_size):
    """Yield (path slice, molecular states) on a shared parameter grid.

    Source and target MolecularPopulation objects supply ordered observations
    and genes. Their latent fields are never interpolated. Use encode_states
    on a yielded batch when recomputed encoder coordinates are required.
    """
    if source.observations != support.source_ids or target.observations != support.target_ids:
        raise ValueError("observation order differs from the coupling")
    if (
        source.genes != target.genes
        or source.q.shape != (len(support.source_ids), len(source.genes))
        or target.q.shape != (len(support.target_ids), len(target.genes))
        or times.ndim != 1
        or type(batch_size) is not int
        or batch_size < 1
    ):
        raise ValueError("invalid molecular axes, parameter grid or batch size")
    for start in range(0, len(support.mass), batch_size):
        sl = slice(start, min(start + batch_size, len(support.mass)))
        knots = straight_path(source.q[support.source[sl]], target.q[support.target[sl]], 2)
        yield sl, sample_path(knots, times.expand(len(knots), -1))
