"""Evaluate forward methods and compare signed transcriptional responses."""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, cast

import torch
from torch import Tensor

from .._module_modes import evaluation_mode
from .contracts import (
    ExpressionPopulation,
    Intervention,
    ResponseVector,
    TargetUniverse,
    axis_mask,
    nonnegative,
    same_order,
)


class _ScopedForward(Protocol):
    def __call__(
        self, x: Tensor, u: Tensor, /, *, recipient_mask: Tensor
    ) -> Tensor | ExpressionPopulation: ...


Forward = Callable[[Tensor, Tensor], Tensor | ExpressionPopulation] | _ScopedForward


@dataclass(frozen=True)
class ForwardResult:
    """Absolute predictions on all context rows and the response on evaluation rows."""

    intervention: Intervention
    baseline_prediction: ExpressionPopulation
    perturbed_prediction: ExpressionPopulation
    response: ResponseVector
    recipient_mask: Tensor
    evaluation_mask: Tensor


def _paired_mean(perturbed: Tensor, baseline: Tensor, rows: Tensor) -> Tensor:
    """Combine bounded row blocks in float64, scaled per feature for summation."""
    scale = perturbed.new_zeros(perturbed.shape[1], dtype=torch.float64)
    total = torch.zeros_like(scale)
    for block in rows.split(512):
        change = perturbed[block].double() - baseline[block].double()
        next_scale = torch.maximum(scale, change.abs().amax(dim=0))
        divisor = torch.where(next_scale > 0, next_scale, 1.0)
        total = total * (scale / divisor) + (change / divisor).sum(dim=0)
        scale = next_scale
    return (total / len(rows)) * scale


class _ForwardRun:
    """Reuse one zero-intervention prediction on a fixed population and row scope."""

    def __init__(
        self,
        forward: Forward,
        population: ExpressionPopulation,
        target_ids: tuple[str, ...],
        recipient_mask: Tensor | None,
        evaluation_mask: Tensor | None,
    ) -> None:
        self.forward = forward
        self.population = population
        self.target_ids = target_ids
        self.scoped = recipient_mask is not None
        n, device = len(population.values), population.values.device
        self.recipients = axis_mask(recipient_mask, n, device, "recipient_mask")
        self.evaluation = axis_mask(evaluation_mask, n, device, "evaluation_mask")
        self.rows = self.evaluation.nonzero(as_tuple=True)[0]
        if not len(self.rows):
            raise ValueError("evaluation_mask must select at least one cell")
        self.baseline = self._predict(population.values.new_zeros(len(target_ids)))

    @torch.no_grad()
    def _predict(self, values: Tensor) -> ExpressionPopulation:
        pop = self.population
        expression = pop.values.detach().clone()
        u = values.detach().clone()
        with evaluation_mode(self.forward):
            if self.scoped:
                scoped = cast(_ScopedForward, self.forward)
                output = scoped(expression, u, recipient_mask=self.recipients.clone())
            else:
                full = cast(Callable[[Tensor, Tensor], Tensor | ExpressionPopulation], self.forward)
                output = full(expression, u)
        if isinstance(output, ExpressionPopulation):
            same_order(output.gene_ids, pop.gene_ids, "forward gene")
            if output.cell_ids != pop.cell_ids:
                raise ValueError("forward cell identifiers and ordering must match exactly")
            output = output.values
        if (
            not isinstance(output, Tensor)
            or output.shape != pop.values.shape
            or output.dtype != pop.values.dtype
            or output.device != pop.values.device
        ):
            raise ValueError("forward predictions must match expression shape, dtype and device")
        return ExpressionPopulation(output.detach().clone(), pop.gene_ids, pop.cell_ids)

    @torch.no_grad()
    def evaluate(self, intervention: Intervention) -> ForwardResult:
        same_order(intervention.target_ids, self.target_ids, "intervention target")
        x, u = self.population.values, intervention.values
        if u.device != x.device or u.dtype != x.dtype:
            raise ValueError("intervention must match expression dtype and device")
        perturbed = self._predict(u) if torch.count_nonzero(u) else self.baseline
        change = (
            _paired_mean(perturbed.values, self.baseline.values, self.rows)
            if perturbed is not self.baseline
            else x.new_zeros(x.shape[1], dtype=torch.float64)
        )
        return ForwardResult(
            Intervention(u.detach().clone(), self.target_ids),
            self.baseline,
            perturbed,
            ResponseVector(change, self.population.gene_ids),
            self.recipients.clone(),
            self.evaluation.clone(),
        )


def evaluate_forward(
    forward: Forward,
    population: ExpressionPopulation,
    intervention: Intervention,
    *,
    recipient_mask: Tensor | None = None,
    evaluation_mask: Tensor | None = None,
) -> ForwardResult:
    """Evaluate F(X, u) relative to F(X, 0) on the same full population.

    Parameters
    ----------
    forward : callable
        Receives full X and ordered u. When a recipient mask is supplied,
        also receives it as the keyword ``recipient_mask``. Bind any model
        context in this callable. Return expression in input row and gene order.
    population : ExpressionPopulation
        Full input, including graph or other context cells.
    intervention : Intervention
        Signed target values with the dtype and device of X.
    recipient_mask, evaluation_mask : Tensor or None
        Boolean vectors over the full cell axis. None means all cells.
        Evaluation selection affects aggregation only.

    Returns
    -------
    ForwardResult
        Both absolute predictions and the float64 paired mean response.
    """
    if intervention.values.dtype != population.values.dtype or (
        intervention.values.device != population.values.device
    ):
        raise ValueError("intervention must match expression dtype and device")
    run = _ForwardRun(forward, population, intervention.target_ids, recipient_mask, evaluation_mask)
    return run.evaluate(intervention)


def intervened_gene_mask(
    intervention: Intervention,
    response: ResponseVector,
    *,
    universe: TargetUniverse | None = None,
) -> Tensor | None:
    """Mark genes of nonzero targets, or return None if an active mapping is unknown."""
    universe = TargetUniverse(intervention.target_ids) if universe is None else universe
    same_order(intervention.target_ids, universe.target_ids, "intervention target")
    positions = universe.gene_positions(response.gene_ids)
    active = intervention.values.nonzero(as_tuple=True)[0].tolist()
    mapped = [positions[i] for i in active]
    if None in mapped:
        return None
    mask = response.values.new_zeros(len(response.gene_ids), dtype=torch.bool)
    mask[mapped] = True
    return mask


@dataclass(frozen=True)
class ResponseMetrics:
    """Individual metrics for one gene subset, with a reason for each missing value."""

    gene_count: int | None
    pearson: float | None = None
    spearman: float | None = None
    cosine_similarity: float | None = None
    rmse: float | None = None
    relative_l2_error: float | None = None
    magnitude_ratio: float | None = None
    directional_agreement: float | None = None
    undefined: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ResponseFidelity:
    """Full-panel, shared-panel, intervention-specific and observed-change metrics."""

    all_genes: ResponseMetrics
    shared_genes: ResponseMetrics | None
    intervened_genes: ResponseMetrics
    non_intervened_genes: ResponseMetrics
    responsive_genes: ResponseMetrics
    small_change_genes: ResponseMetrics
    shared_mask: Tensor | None
    intervened_mask: Tensor | None
    change_threshold: float


_METRICS = (
    "pearson",
    "spearman",
    "cosine_similarity",
    "rmse",
    "relative_l2_error",
    "magnitude_ratio",
    "directional_agreement",
)


def _average_ranks(values: Tensor) -> Tensor:
    indices = values.argsort(stable=True)
    counts = values[indices].unique_consecutive(return_counts=True)[1]
    middle = counts.cumsum(0).double() - (counts - 1).double() / 2
    ranks = values.new_empty(len(values))
    ranks[indices] = middle.repeat_interleave(counts)
    return ranks


def _unit(vector: Tensor, *, center: bool = False) -> Tensor | None:
    scale = vector.abs().max()
    if scale == 0:
        return None
    scaled = vector / scale
    if center:
        scaled = scaled - scaled[0]
        scaled = scaled - scaled.mean()
    norm = torch.linalg.vector_norm(scaled)
    return None if norm == 0 else scaled / norm


def _correlation(first: Tensor, second: Tensor, *, center: bool = False) -> float | None:
    a, b = _unit(first, center=center), _unit(second, center=center)
    if a is None or b is None:
        return None
    return float(torch.dot(a, b).clamp(-1.0, 1.0))


def _norm_parts(values: Tensor) -> tuple[float, float]:
    scale = float(values.abs().max())
    norm = float(torch.linalg.vector_norm(values / values.new_tensor(scale))) if scale else 0.0
    return scale, norm


def _error_norm_parts(predicted: Tensor, observed: Tensor) -> tuple[float, float]:
    difference = predicted - observed
    if torch.isfinite(difference).all():
        return _norm_parts(difference)
    scale = torch.maximum(predicted.abs().max(), observed.abs().max())
    return float(scale), float(torch.linalg.vector_norm(predicted / scale - observed / scale))


def _norm_ratio(numerator: tuple[float, float], denominator: tuple[float, float]) -> float:
    left, left_exp = math.frexp(numerator[0])
    right, right_exp = math.frexp(denominator[0])
    try:
        return math.ldexp((left * numerator[1]) / (right * denominator[1]), left_exp - right_exp)
    except OverflowError:
        return math.inf


def _metric_subset(predicted: Tensor, observed: Tensor) -> ResponseMetrics:
    n = len(observed)
    if n == 0:
        return ResponseMetrics(0, undefined=dict.fromkeys(_METRICS, "empty_gene_subset"))

    observed_norm, predicted_norm = _norm_parts(observed), _norm_parts(predicted)
    error_norm = _error_norm_parts(predicted, observed)

    values = dict(
        pearson=_correlation(predicted, observed, center=True),
        spearman=_correlation(_average_ranks(predicted), _average_ranks(observed), center=True),
        cosine_similarity=_correlation(predicted, observed),
        rmse=error_norm[0] * (error_norm[1] / math.sqrt(n)),
        relative_l2_error=_norm_ratio(error_norm, observed_norm) if observed_norm[0] else None,
        magnitude_ratio=_norm_ratio(predicted_norm, observed_norm) if observed_norm[0] else None,
        directional_agreement=float((predicted.sign() == observed.sign()).double().mean()),
    )
    reasons = {
        "pearson": "fewer_than_two_genes_or_constant_vector",
        "spearman": "fewer_than_two_genes_or_constant_vector",
        "cosine_similarity": "zero_norm_vector",
        "relative_l2_error": "zero_observed_norm",
        "magnitude_ratio": "zero_observed_norm",
    }
    undefined = {}
    for name, value in values.items():
        if value is None:
            undefined[name] = reasons[name]
        elif not math.isfinite(value):
            undefined[name] = "outside_float64_range"
            values[name] = None
    return ResponseMetrics(n, **values, undefined=undefined)


@torch.no_grad()
def response_fidelity(
    predicted: ResponseVector,
    observed: ResponseVector,
    *,
    change_threshold: float,
    intervened_mask: Tensor | None = None,
    shared_mask: Tensor | None = None,
) -> ResponseFidelity:
    """Compare signed responses across all genes and explicitly partitioned subsets.

    Require matching gene order and device. A supplied shared mask also
    restricts the intervention and observed-change subsets. The full panel
    always uses every gene. Responsive genes have absolute observed change
    strictly above the threshold. Directional agreement compares exact signs.
    """
    same_order(predicted.gene_ids, observed.gene_ids, "response gene")
    if predicted.values.device != observed.values.device:
        raise ValueError("response devices must match")
    threshold = nonnegative(change_threshold, "change_threshold")
    p, y = predicted.values.double(), observed.values.double()
    common = axis_mask(shared_mask, len(y), y.device, "shared_mask")
    responsive = y.abs() > threshold
    if intervened_mask is None:
        intervened = None
        direct = indirect = ResponseMetrics(
            None, undefined=dict.fromkeys(_METRICS, "intervened_gene_mask_unavailable")
        )
    else:
        intervened = axis_mask(intervened_mask, len(y), y.device, "intervened_mask")
        direct = _metric_subset(p[common & intervened], y[common & intervened])
        indirect = _metric_subset(p[common & ~intervened], y[common & ~intervened])

    return ResponseFidelity(
        _metric_subset(p, y),
        _metric_subset(p[common], y[common]) if shared_mask is not None else None,
        direct,
        indirect,
        _metric_subset(p[common & responsive], y[common & responsive]),
        _metric_subset(p[common & ~responsive], y[common & ~responsive]),
        common if shared_mask is not None else None,
        intervened,
        threshold,
    )
