"""Identity-aware neighbour and population discrepancy estimators."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor


def _matrix(values: Tensor, name: str) -> None:
    if (
        not isinstance(values, Tensor)
        or values.ndim != 2
        or not all(values.shape)
        or values.dtype not in (torch.float32, torch.float64)
        or values.layout != torch.strided
        or not torch.isfinite(values).all()
    ):
        raise ValueError(f"{name} must be a nonempty, finite, dense floating matrix")


def _matching_matrices(first: Tensor, second: Tensor) -> None:
    _matrix(first, "first population")
    _matrix(second, "second population")
    if first.shape[1] != second.shape[1] or first.device != second.device:
        raise ValueError("population feature dimensions and devices must match")


@dataclass(frozen=True)
class Neighbours:
    """Exact Euclidean distances and positions in the caller's reference order."""

    distances: Tensor
    indices: Tensor

    @property
    def mean_distance(self) -> Tensor:
        """Calculate each query's mean neighbour distance."""
        return self.distances.mean(dim=1)

    def fraction(self, reference_mask: Tensor) -> Tensor:
        """Calculate neighbour membership for a Boolean mask over reference rows."""
        if (
            reference_mask.ndim != 1
            or reference_mask.dtype != torch.bool
            or reference_mask.device != self.indices.device
            or len(reference_mask) <= int(self.indices.max())
        ):
            raise ValueError("membership must be a Boolean mask over the reference rows")
        return reference_mask[self.indices].double().mean(dim=1)


@torch.no_grad()
def nearest_neighbours(
    query: Tensor,
    reference: Tensor,
    *,
    k: int,
    exclude: Tensor | None = None,
    batch_size: int = 64,
) -> Neighbours:
    """Find exact Euclidean neighbours, resolving ties by reference order.

    Exclude gives one positional reference index per query, with -1 for a
    query having no positional match. Exclusions are identity-based.
    """
    _matching_matrices(query, reference)
    if type(k) is not int or not 1 <= k <= len(reference):
        raise ValueError("k must lie in [1, reference count]")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if exclude is not None and (
        exclude.shape != (len(query),)
        or exclude.dtype != torch.int64
        or exclude.device != query.device
        or ((exclude < -1) | (exclude >= len(reference))).any()
        or (k == len(reference) and (exclude >= 0).any())
    ):
        raise ValueError("invalid reference exclusions or insufficient eligible neighbours")
    distances, positions = [], []
    reference = reference.double()
    for start in range(0, len(query), batch_size):
        block = query[start : start + batch_size].double()
        d = torch.cdist(block, reference, compute_mode="donot_use_mm_for_euclid_dist")
        if not torch.isfinite(d).all():
            raise ValueError("neighbour distances exceed the supported range")
        if exclude is not None:
            omitted = exclude[start : start + len(block)]
            nonmissing = (omitted >= 0).nonzero(as_tuple=True)[0]
            d[nonmissing, omitted[nonmissing]] = torch.inf
        indices = d.argsort(dim=1, stable=True)[:, :k]
        positions.append(indices.contiguous())
        distances.append(d.gather(1, indices))
    return Neighbours(torch.cat(distances), torch.cat(positions))


@torch.no_grad()
def reference_bandwidth(reference: Tensor) -> float:
    """Return the median Euclidean distance over unordered, off-diagonal pairs."""
    _matrix(reference, "bandwidth reference")
    if len(reference) < 2:
        raise ValueError("bandwidth needs at least two sampled reference states")
    distances = torch.pdist(reference.double()).sort().values
    middle = len(distances) // 2
    median = distances[middle] if len(distances) % 2 else distances[middle - 1 : middle + 1].mean()
    if not torch.isfinite(distances).all() or median <= 0:
        raise ValueError("reference bandwidth is zero or nonfinite")
    return float(median)


@dataclass(frozen=True)
class MMD:
    """Squared Gaussian kernel discrepancies at each bandwidth and their mean."""

    bandwidths: tuple[float, ...]
    squared: tuple[float, ...]
    mean_squared: float


def _kernel_sum(left, right, bandwidths, batch_size, *, within):
    sums = left.new_zeros(len(bandwidths))
    for i in range(0, len(left), batch_size):
        for j in range(0, len(right), batch_size):
            distances = torch.cdist(
                left[i : i + batch_size],
                right[j : j + batch_size],
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            if not torch.isfinite(distances).all():
                raise ValueError("MMD distances exceed the supported range")
            for k, scale in enumerate(bandwidths):
                kernel = (-0.5 * (distances / distances.new_tensor(scale)).square()).exp()
                if within and i == j:
                    kernel.fill_diagonal_(0)
                sums[k] += kernel.sum()
    return sums


@torch.no_grad()
def gaussian_mmd(
    generated: Tensor, reference: Tensor, *, bandwidths: tuple[float, ...], batch_size: int = 256
) -> MMD:
    """Compute quadratic-time MMD²ᵤ with exact blockwise float64 kernel sums.

    Each population needs at least two observations. The caller verifies
    observation disjointness. Negative estimates are preserved.
    """
    _matching_matrices(generated, reference)
    m, n = len(generated), len(reference)
    if min(m, n) < 2:
        raise ValueError("MMD²ᵤ needs at least two observations per population")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not bandwidths or any(not isfinite(s) or s <= 0 for s in bandwidths):
        raise ValueError("bandwidths must be finite and positive")
    generated, reference = generated.double(), reference.double()
    g = _kernel_sum(generated, generated, bandwidths, batch_size, within=True) / (m * (m - 1))
    r = _kernel_sum(reference, reference, bandwidths, batch_size, within=True) / (n * (n - 1))
    cross = _kernel_sum(generated, reference, bandwidths, batch_size, within=False) / (m * n)
    values = g + r - 2 * cross
    return MMD(tuple(bandwidths), tuple(values.tolist()), float(values.mean()))
