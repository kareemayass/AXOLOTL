"""Decode trajectory boundaries and summarize their paired expression changes."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Real

import torch
from torch import Tensor

from .._module_modes import evaluation_mode


@dataclass(frozen=True)
class CharacterizationResult:
    """Population summaries in decoder gene order and optional cellular profiles.

    Attributes
    ----------
    mean_boundary_expression, boundary_expression_std : Tensor
        Mean and population standard deviation across cells, shape (S+1, G).
    mean_expression_change, expression_change_std : Tensor
        Mean signed change and population standard deviation of paired cellular
        changes, shape (S, G), in decoder expression units.
    log2_fold_change : Tensor
        Pseudocount-adjusted log2 fold change of population means, shape (S, G).
    increased_fraction, decreased_fraction, negligible_fraction : Tensor
        Fractions of paired changes above, below or within the threshold band,
        each of shape (S, G).
    directional_agreement : Tensor
        Fraction in the threshold category of the corresponding mean change,
        shape (S, G).
    individual_expression : Tensor or None
        Optional decoded profiles in original cell order, shape (S+1, N, G).
    pseudocount, change_threshold : float
        Caller's log-fold-change offset and directional classification threshold.
    """

    mean_boundary_expression: Tensor
    boundary_expression_std: Tensor
    mean_expression_change: Tensor
    expression_change_std: Tensor
    log2_fold_change: Tensor
    increased_fraction: Tensor
    decreased_fraction: Tensor
    negligible_fraction: Tensor
    directional_agreement: Tensor
    individual_expression: Tensor | None
    pseudocount: float
    change_threshold: float


class _PopulationMoments:
    """Combine batch population moments around a fixed per-gene origin."""

    def __init__(self, rows: int, genes: int, reference: Tensor) -> None:
        self.origin = reference.new_empty((rows, genes))
        self.scale = torch.empty_like(self.origin)
        self.value_sum = torch.empty_like(self.origin)
        self.offset_sum = torch.empty_like(self.origin)
        self.variance = torch.empty_like(self.origin)

    def update(self, row: int, values: Tensor, prior_count: int) -> None:
        # Use a power of two, bounded below by the smallest normal float64 scale.
        magnitude = values.abs().amax(dim=0)
        _, exponent = torch.frexp(magnitude)
        exponent = torch.where(magnitude > 0, (exponent - 1).clamp_min(-1022), -1022)
        batch_scale = torch.exp2(exponent.to(values.dtype))
        if prior_count == 0:
            self.origin[row] = values[0]
            self.scale[row] = batch_scale
        scale = torch.maximum(self.scale[row], batch_scale)
        scaled_values = values / scale
        offsets = scaled_values - self.origin[row] / scale
        batch_variance = offsets.var(dim=0, correction=0)
        batch_sum = offsets.sum(dim=0)
        value_sum = scaled_values.sum(dim=0)
        if prior_count == 0:
            self.value_sum[row] = value_sum
            self.offset_sum[row] = batch_sum
            self.variance[row] = batch_variance
            return

        # Chan combination, storing population variance instead of a sum of squares.
        total = prior_count + len(values)
        prior_weight = prior_count / total
        batch_weight = len(values) / total
        ratio = self.scale[row] / scale
        prior_sum = self.offset_sum[row] * ratio
        shift = batch_sum / len(values) - prior_sum / prior_count
        self.variance[row] = (
            prior_weight * (self.variance[row] * ratio.square())
            + batch_weight * batch_variance
            + (math.sqrt(prior_weight * batch_weight) * shift).square()
        )
        self.value_sum[row] = self.value_sum[row] * ratio + value_sum
        self.offset_sum[row] = prior_sum + batch_sum
        self.scale[row] = scale

    def mean(self, count: int) -> Tensor:
        # Sum the values directly to avoid cancellation when adding back the origin.
        return (self.value_sum / count) * self.scale

    def std(self) -> Tensor:
        return self.variance.sqrt() * self.scale


def _finite_scalar(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number")
    try:
        scalar = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be a finite real number")
    return scalar


def _log_fold_change(means: Tensor, pseudocount: float) -> Tensor:
    previous, current = means[:-1], means[1:]
    epsilon = means.new_tensor(pseudocount)
    log_adjusted = torch.logaddexp(means.log(), epsilon.log())
    difference = log_adjusted[1:] - log_adjusted[:-1]
    # Use log1p for close ratios to avoid cancellation of nearly equal logarithms.
    scale = previous.clamp_min(pseudocount)
    relative_change = ((current - previous) / scale) / (previous / scale + epsilon / scale)
    close = relative_change.abs() <= 0.5
    return torch.where(close, relative_change.log1p(), difference) / math.log(2.0)


@torch.no_grad()
def characterize_transcription(
    boundary_states: Tensor,
    *,
    decoder: Callable[[Tensor], Tensor],
    pseudocount: float,
    change_threshold: float,
    batch_size: int | None = 256,
    retain_individual: bool = False,
) -> CharacterizationResult:
    """Summarize conditional expected expression at shared trajectory boundaries.

    Parameters
    ----------
    boundary_states : Tensor
        Finite, dense float32 or float64 states of shape (S+1, N, D), with
        identical cell ordering at every boundary.
    decoder : callable
        Deterministic, row-wise map from (B, D) to finite, nonnegative expected
        expression (B, G). Keep gene order, input dtype and device fixed.
        PyTorch modules are evaluated temporarily in evaluation mode.
    pseudocount : float
        Finite positive offset, in the supplied expression scale, used only
        for log-fold change.
    change_threshold : float
        Finite nonnegative magnitude, in the supplied expression scale, used
        only for directional fractions and agreement. Equality is negligible.
    batch_size : int or None, default=256
        Maximum cells per decoder call. None uses the full population per call.
    retain_individual : bool, default=False
        Retain decoded profiles, allowing paired changes to be recovered later.

    Returns
    -------
    CharacterizationResult
        Summaries accumulated in float64, returned on the input device and in
        the input dtype. Optional profiles retain their decoded values.
    """
    if not isinstance(boundary_states, Tensor) or boundary_states.layout != torch.strided:
        raise TypeError("boundary_states must be a dense tensor")
    if boundary_states.dtype not in (torch.float32, torch.float64):
        raise TypeError("boundary_states must have float32 or float64 dtype")
    if boundary_states.ndim != 3 or len(boundary_states) < 2 or not boundary_states.numel():
        raise ValueError("boundary_states must have shape (S+1, N, D) with S, N and D positive")
    if not callable(decoder):
        raise TypeError("decoder must be callable")
    if batch_size is not None and (type(batch_size) is not int or batch_size <= 0):
        raise ValueError("batch_size must be a positive integer or None")
    if type(retain_individual) is not bool:
        raise TypeError("retain_individual must be a bool")
    epsilon = _finite_scalar(pseudocount, "pseudocount")
    threshold = _finite_scalar(change_threshold, "change_threshold")
    if epsilon <= 0:
        raise ValueError("pseudocount must be positive")
    if threshold < 0:
        raise ValueError("change_threshold must be nonnegative")

    boundaries, cells, _ = boundary_states.shape
    limit = cells if batch_size is None else min(batch_size, cells)
    genes = None
    individual = None
    with evaluation_mode(decoder):
        for start in range(0, cells, limit):
            stop = min(start + limit, cells)
            previous = None
            for boundary in range(boundaries):
                states = boundary_states[boundary, start:stop].detach().clone()
                if not torch.isfinite(states).all():
                    raise ValueError(f"Nonfinite boundary_states at boundary {boundary}")
                decoded = decoder(states)
                if (
                    not isinstance(decoded, Tensor)
                    or decoded.layout != torch.strided
                    or decoded.ndim != 2
                    or len(decoded) != len(states)
                    or decoded.shape[1] == 0
                    or decoded.dtype != states.dtype
                    or decoded.device != states.device
                ):
                    raise ValueError(
                        "Decoder must return dense (B, G) with matching dtype and device"
                    )
                if genes is not None and decoded.shape[1] != genes:
                    raise ValueError("Decoder gene dimension must be consistent")
                if not torch.isfinite(decoded).all() or (decoded < 0).any():
                    raise ValueError("Decoder expected expression must be finite and nonnegative")
                current = decoded.to(dtype=torch.float64, copy=True)
                if genes is None:
                    genes = current.shape[1]
                    boundary_moments = _PopulationMoments(boundaries, genes, current)
                    change_moments = _PopulationMoments(boundaries - 1, genes, current)
                    increased = current.new_zeros((boundaries - 1, genes), dtype=torch.int64)
                    decreased = torch.zeros_like(increased)
                    if retain_individual:
                        individual = decoded.new_empty((boundaries, cells, genes))
                if individual is not None:
                    individual[boundary, start:stop] = decoded
                boundary_moments.update(boundary, current, start)
                if previous is not None:
                    segment = boundary - 1
                    change = current - previous
                    change_moments.update(segment, change, start)
                    increased[segment] += (change > threshold).sum(dim=0)
                    decreased[segment] += (change < -threshold).sum(dim=0)
                previous = current

    mean_expression = boundary_moments.mean(cells)
    mean_change = change_moments.mean(cells)
    negligible = cells - increased - decreased
    agreement = torch.where(
        mean_change > threshold,
        increased,
        torch.where(mean_change < -threshold, decreased, negligible),
    )

    def output(values: Tensor) -> Tensor:
        converted = values.to(boundary_states.dtype)
        if not torch.isfinite(converted).all():
            raise ValueError("Transcriptional summary exceeded the supported numerical range")
        return converted

    return CharacterizationResult(
        mean_boundary_expression=output(mean_expression),
        boundary_expression_std=output(boundary_moments.std()),
        mean_expression_change=output(mean_change),
        expression_change_std=output(change_moments.std()),
        log2_fold_change=output(_log_fold_change(mean_expression, epsilon)),
        increased_fraction=output(increased.to(torch.float64) / cells),
        decreased_fraction=output(decreased.to(torch.float64) / cells),
        negligible_fraction=output(negligible.to(torch.float64) / cells),
        directional_agreement=output(agreement.to(torch.float64) / cells),
        individual_expression=individual,
        pseudocount=epsilon,
        change_threshold=threshold,
    )
