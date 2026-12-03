"""Ordered tensor contracts for perturbation evaluation."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Real

import torch
from torch import Tensor


def identifiers(values: Iterable[str], name: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError(f"{name} must be a collection of identifiers")
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{name} must contain nonempty strings")
    if (not allow_empty and not result) or len(set(result)) != len(result):
        raise ValueError(f"{name} must contain unique identifiers")
    return result


def real_value(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def nonnegative(value: float, name: str) -> float:
    result = real_value(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def float_tensor(values: Tensor, ndim: int, name: str) -> None:
    if not isinstance(values, Tensor) or values.layout != torch.strided:
        raise TypeError(f"{name} must be a dense tensor")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have float32 or float64 dtype")
    if values.ndim != ndim or not values.numel():
        raise ValueError(f"{name} must be a nonempty {ndim}-dimensional tensor")
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} must be finite")


def axis_mask(mask: Tensor | None, size: int, device: torch.device, name: str) -> Tensor:
    if mask is None:
        return torch.ones(size, dtype=torch.bool, device=device)
    if (
        not isinstance(mask, Tensor)
        or mask.layout != torch.strided
        or mask.shape != (size,)
        or mask.dtype != torch.bool
        or mask.device != device
    ):
        raise ValueError(f"{name} must be a dense boolean vector of length {size} on {device}")
    return mask.clone()


def same_order(actual: Sequence[str], expected: Sequence[str], axis: str) -> None:
    if actual != expected:
        raise ValueError(f"{axis} identifiers and ordering must match exactly")


@dataclass(frozen=True)
class ExpressionPopulation:
    """Nonnegative expression (cells, genes) with ordered gene and optional cell IDs."""

    values: Tensor
    gene_ids: tuple[str, ...]
    cell_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        float_tensor(self.values, 2, "expression")
        if (self.values < 0).any():
            raise ValueError("expression must be nonnegative")
        genes = identifiers(self.gene_ids, "gene_ids")
        if len(genes) != self.values.shape[1]:
            raise ValueError("expression columns must match gene_ids")
        object.__setattr__(self, "gene_ids", genes)
        if self.cell_ids is not None:
            cells = identifiers(self.cell_ids, "cell_ids")
            if len(cells) != len(self.values):
                raise ValueError("expression rows must match cell_ids")
            object.__setattr__(self, "cell_ids", cells)


@dataclass(frozen=True)
class ResponseVector:
    """Finite signed expression response (genes,) in explicitly labeled order."""

    values: Tensor
    gene_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        float_tensor(self.values, 1, "response")
        genes = identifiers(self.gene_ids, "gene_ids")
        if len(genes) != self.values.numel():
            raise ValueError("response length must match gene_ids")
        object.__setattr__(self, "gene_ids", genes)


@dataclass(frozen=True)
class Intervention:
    """Finite signed intervention (targets,) in explicitly labeled order."""

    values: Tensor
    target_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        float_tensor(self.values, 1, "intervention")
        targets = identifiers(self.target_ids, "target_ids")
        if len(targets) != self.values.numel():
            raise ValueError("intervention length must match target_ids")
        object.__setattr__(self, "target_ids", targets)


@dataclass(frozen=True)
class TargetUniverse:
    """Ordered eligible targets and optional target-to-expression-gene identities.

    When ``gene_ids`` is omitted, use the target IDs for exact gene matches.
    In an explicit mapping, ``None`` records a target with no modeled gene.
    Measurements over the target universe itself need no gene mapping.
    """

    target_ids: tuple[str, ...]
    gene_ids: tuple[str | None, ...] | None = None

    def __post_init__(self) -> None:
        targets = identifiers(self.target_ids, "target_ids")
        object.__setattr__(self, "target_ids", targets)
        if self.gene_ids is not None:
            if isinstance(self.gene_ids, str):
                raise TypeError("gene_ids must be a collection of gene identifiers or None")
            genes = tuple(self.gene_ids)
            if len(genes) != len(targets) or any(
                gene is not None and (not isinstance(gene, str) or not gene) for gene in genes
            ):
                raise ValueError("gene_ids must provide one gene ID or None per target")
            object.__setattr__(self, "gene_ids", genes)

    def gene_positions(self, modeled_genes: Sequence[str]) -> tuple[int | None, ...]:
        """Map each target to a modeled gene position, retaining unmatched entries."""
        positions = {gene: index for index, gene in enumerate(modeled_genes)}
        return tuple(
            positions.get(gene) if gene is not None else None
            for gene in (self.target_ids if self.gene_ids is None else self.gene_ids)
        )
