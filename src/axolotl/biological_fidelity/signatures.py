"""Condition-specific distinguishability of candidate response signatures."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .contracts import (
    ExpressionPopulation,
    Intervention,
    float_tensor,
    identifiers,
    nonnegative,
    same_order,
)
from .response import Forward, _ForwardRun


@dataclass(frozen=True)
class ResponseMatrix:
    """Signed response matrix (genes, targets), optionally with probe interventions."""

    values: Tensor
    gene_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    intervention_levels: Intervention | None = None

    def __post_init__(self) -> None:
        float_tensor(self.values, 2, "response matrix")
        genes = identifiers(self.gene_ids, "gene_ids")
        targets = identifiers(self.target_ids, "target_ids")
        if self.values.shape != (len(genes), len(targets)):
            raise ValueError("response matrix axes must match gene_ids and target_ids")
        if self.intervention_levels is not None:
            same_order(self.intervention_levels.target_ids, targets, "probe target")
        object.__setattr__(self, "gene_ids", genes)
        object.__setattr__(self, "target_ids", targets)


@dataclass(frozen=True)
class SignatureDiagnostics:
    """Pairwise similarities and singular spectrum of a labeled response matrix.

    Undefined similarities are NaN and identified by ``defined_pairs``. Rank
    deficiency refers to the target column space, including wide matrices.
    """

    target_ids: tuple[str, ...]
    cosine_similarity: Tensor
    absolute_similarity: Tensor
    defined_pairs: Tensor
    mutual_coherence: float | None
    zero_response_targets: tuple[str, ...]
    singular_values: Tensor
    numerical_rank: int
    rank_deficient: bool
    condition_number: float | None
    rank_atol: float
    rank_rtol: float
    undefined: dict[str, str]


def probe_signatures(
    forward: Forward,
    population: ExpressionPopulation,
    intervention_levels: Intervention,
    *,
    recipient_mask: Tensor | None = None,
    evaluation_mask: Tensor | None = None,
) -> ResponseMatrix:
    """Probe one signed level per target with other targets zero and shared F(X, 0).

    Each column is the realized population response at the supplied level.
    Zero levels are permitted. For nonlinear F, the resulting matrix describes
    this population, recipient/evaluation scope, and set of signed levels.
    """
    x, levels = population.values, intervention_levels.values
    if levels.dtype != x.dtype or levels.device != x.device:
        raise ValueError("probe intervention levels must match expression dtype and device")
    targets = intervention_levels.target_ids
    run = _ForwardRun(forward, population, targets, recipient_mask, evaluation_mask)
    matrix = x.new_empty((len(population.gene_ids), len(targets)), dtype=torch.float64)
    for col in range(len(targets)):
        u = torch.zeros_like(levels)
        u[col] = levels[col].detach()
        matrix[:, col] = run.evaluate(Intervention(u, targets)).response.values
    return ResponseMatrix(
        matrix,
        population.gene_ids,
        targets,
        Intervention(levels.detach().clone(), targets),
    )


@torch.no_grad()
def signature_diagnostics(
    matrix: ResponseMatrix, *, rank_atol: float = 0.0, rank_rtol: float | None = None
) -> SignatureDiagnostics:
    """Compute pairwise cosine, coherence and SVD diagnostics in float64.

    Count singular values strictly above max(atol, rtol * largest). The
    default rtol is max(G, K) times the epsilon of the supplied dtype.
    The condition number is infinite for a nonzero, column-deficient matrix.
    """
    atol = nonnegative(rank_atol, "rank_atol")
    rtol = (
        max(matrix.values.shape) * torch.finfo(matrix.values.dtype).eps
        if rank_rtol is None
        else nonnegative(rank_rtol, "rank_rtol")
    )
    values = matrix.values.double()
    scales = values.abs().amax(dim=0)
    nonzero = scales != 0
    scaled_cols = values / torch.where(nonzero, scales, 1.0)
    norms = torch.linalg.vector_norm(scaled_cols, dim=0)
    directions = scaled_cols / torch.where(nonzero, norms, 1.0)
    defined = nonzero[:, None] & nonzero[None, :]
    similarities = (directions.T @ directions).clamp(-1.0, 1.0)
    similarities = similarities.masked_fill(~defined, torch.nan)
    absolute = similarities.abs()
    pairs = absolute[defined.triu(diagonal=1)]
    coherence = float(pairs.max()) if pairs.numel() else None

    scale = float(scales.max())
    spectrum = (
        torch.linalg.svdvals(values / values.new_tensor(scale))
        if scale
        else values.new_zeros(min(values.shape))
    )
    cutoff = max(atol / scale, rtol * float(spectrum[0])) if scale else 0.0
    rank = int((spectrum > cutoff).sum())
    deficient = rank < len(matrix.target_ids)
    condition = (
        None if scale == 0 else (math.inf if deficient else float(spectrum[0] / spectrum[-1]))
    )
    singular_values = spectrum * scale
    if not torch.isfinite(singular_values).all():
        raise ValueError("singular values exceed the supported float64 range")
    undefined = {}
    if coherence is None:
        undefined["mutual_coherence"] = "fewer_than_two_nonzero_columns"
    if condition is None:
        undefined["condition_number"] = "zero_response_matrix"
    elif not deficient and not math.isfinite(condition):
        undefined["condition_number"] = "outside_float64_range"
        condition = None

    return SignatureDiagnostics(
        matrix.target_ids,
        similarities,
        absolute,
        defined,
        coherence,
        tuple(
            name
            for name, valid in zip(matrix.target_ids, nonzero.tolist(), strict=True)
            if not valid
        ),
        singular_values,
        rank,
        deficient,
        condition,
        atol,
        rtol,
        undefined,
    )
