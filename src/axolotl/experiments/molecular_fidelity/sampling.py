"""Matched development midpoint sampling following the archived draw sequence."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class MidpointDraws:
    """Endpoint row identifiers for mixture, edge ordinals, and reference row identifiers."""

    mixture: NDArray[np.int64]
    edges: NDArray[np.int64]
    reference: NDArray[np.int64]


def donor_weights(donors: NDArray) -> NDArray[np.float64]:
    """Assign equal donor mass and equal conditional cell mass within each donor."""
    if donors.ndim != 1 or donors.size == 0 or donors.dtype.kind not in "USiu":
        raise ValueError("expected a nonempty vector of original donor identifiers")
    if donors.dtype.kind in "US" and np.any(np.char.str_len(donors) == 0):
        raise ValueError("missing donor identifier")
    unique, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    return 1 / (len(unique) * counts[inverse])


def midpoint_draws(
    source: NDArray,
    target: NDArray,
    reference: NDArray,
    donors: NDArray,
    edge_mass: NDArray,
    *,
    seed: int,
    size: int,
) -> MidpointDraws:
    """Draw with replacement, reproducing the development mixture and B2 RNG branches.

    Row arrays index a common observation axis. Edge mass follows the verified B2
    edge order. Population identities must be unique and mutually disjoint.
    """
    rows = (source, target, reference)
    for r in rows:
        if r.ndim != 1 or not r.size or r.dtype.kind not in "iu":
            raise ValueError("invalid observation row vector")
        if np.any(r < 0) or np.any(r >= len(donors)):
            raise ValueError("observation outside donor axis")
    joined = np.concatenate(rows)
    if len(np.unique(joined)) != len(joined):
        raise ValueError("duplicate or overlapping observation identities")
    if (
        edge_mass.ndim != 1
        or not np.isfinite(edge_mass).all()
        or np.any(edge_mass <= 0)
        or abs(edge_mass.sum(dtype=np.float64) - 1) > 1e-12
        or size < 1
    ):
        raise ValueError("invalid edge probabilities or sample size")
    rng = np.random.default_rng(seed)
    a, b = [rng.choice(r, size, p=donor_weights(donors[r])) for r in rows[:2]]
    mixture_rng = np.random.default_rng(seed)
    mixture_rng.bit_generator.state = rng.bit_generator.state
    mixture = np.where(mixture_rng.random(size) < 0.5, b, a)
    edges = rng.choice(len(edge_mass), size, p=edge_mass)
    ref = np.random.default_rng(seed + 100).choice(
        reference, size, p=donor_weights(donors[reference])
    )
    return MidpointDraws(mixture, edges, ref)
