"""Score inverse predictions and independent target-ranking baselines."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import groupby

import torch
from torch import Tensor

from .contracts import (
    ExpressionPopulation,
    Intervention,
    ResponseVector,
    TargetUniverse,
    identifiers,
    nonnegative,
    same_order,
)
from .response import (
    ResponseFidelity,
    _error_norm_parts,
    _norm_parts,
    _norm_ratio,
    response_fidelity,
)


@dataclass(frozen=True)
class RankedTargets:
    """An ordered candidate list or a list of candidates with descending-priority scores.

    Without scores the supplied order is strict. With scores the evaluator
    orders by score and uses the eligible axis as a secondary key. Partial
    lists can omit candidates, including reference targets.
    """

    target_ids: tuple[str, ...]
    scores: Tensor | None = None

    def __post_init__(self) -> None:
        targets = identifiers(self.target_ids, "ranked targets", allow_empty=True)
        if self.scores is not None and (
            not isinstance(self.scores, Tensor)
            or self.scores.layout != torch.strided
            or self.scores.shape != (len(targets),)
            or self.scores.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(self.scores).all()
        ):
            raise ValueError(
                "scores must be a finite floating-point vector aligned to ranked targets"
            )
        object.__setattr__(self, "target_ids", targets)


@dataclass(frozen=True)
class TargetCoverage:
    """Reference target coverage in the declared eligible universe."""

    reference_count: int
    eligible_count: int
    represented_targets: tuple[str, ...]
    missing_targets: tuple[str, ...]
    fraction: float | None

    @property
    def represented_count(self) -> int:
        """Number of reference targets eligible for recovery."""
        return len(self.represented_targets)


@dataclass(frozen=True)
class SetRecovery:
    """Set recovery against represented reference annotations."""

    coverage: TargetCoverage
    recovered_targets: tuple[str, ...]
    true_positives: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True)
class RankInterval:
    """Inclusive one-based positions occupied by an equal-score group."""

    first: int
    last: int


@dataclass(frozen=True)
class CutoffRecovery:
    """Target recovery at a requested cutoff in the eligible universe."""

    hits: int
    precision: float
    recall: float | None
    enrichment: float | None


@dataclass(frozen=True)
class RankingRecovery:
    """Ranking recovery with absent references and undefined metrics reported."""

    coverage: TargetCoverage
    ranked_targets: tuple[str, ...]
    reference_ranks: dict[str, RankInterval | None]
    at_k: dict[int, CutoffRecovery]
    average_precision: float | None
    auroc: float | None
    undefined: dict[str, str]


def _coverage(reference: Iterable[str], universe: TargetUniverse) -> TargetCoverage:
    names = set(identifiers(reference, "reference targets", allow_empty=True))
    eligible = set(universe.target_ids)
    represented = tuple(name for name in universe.target_ids if name in names)
    missing = tuple(sorted(names - eligible))
    return TargetCoverage(
        len(names),
        len(eligible),
        represented,
        missing,
        len(represented) / len(names) if names else None,
    )


def _eligible_selection(selection: Iterable[str], universe: TargetUniverse) -> tuple[str, ...]:
    names = set(identifiers(selection, "selected targets", allow_empty=True))
    if not names <= set(universe.target_ids):
        raise ValueError("selected targets must belong to the eligible target universe")
    return tuple(name for name in universe.target_ids if name in names)


def target_support(intervention: Intervention, *, threshold: float) -> tuple[str, ...]:
    """Return targets with absolute intervention strictly greater than threshold."""
    level = nonnegative(threshold, "support_threshold")
    mask = intervention.values.detach().double().abs() > level
    return tuple(
        name for name, active in zip(intervention.target_ids, mask.tolist(), strict=True) if active
    )


def target_set_recovery(
    reference_targets: Iterable[str], recovered_targets: Iterable[str], *, universe: TargetUniverse
) -> SetRecovery:
    """Report coverage, precision, recall and F1 within a declared target universe."""
    coverage = _coverage(reference_targets, universe)
    selected = _eligible_selection(recovered_targets, universe)
    positives = coverage.represented_count
    hits = len(set(selected).intersection(coverage.represented_targets))
    return SetRecovery(
        coverage,
        selected,
        hits,
        hits / len(selected) if selected else None,
        hits / positives if positives else None,
        2 * hits / (len(selected) + positives) if selected or positives else None,
    )


def ranking_recovery(
    reference_targets: Iterable[str],
    ranking: RankedTargets,
    *,
    universe: TargetUniverse,
    cutoffs: Iterable[int] = (),
) -> RankingRecovery:
    """Score ranked targets, respecting exact score ties and partial lists.

    Top-k breaks ties by eligible order. AP uses precision at each score
    threshold, with unreturned reference targets contributing zero recall.
    AUROC needs a complete ranking and gives an equal-score pair half credit.
    """
    coverage = _coverage(reference_targets, universe)
    _eligible_selection(ranking.target_ids, universe)
    ks = tuple(cutoffs)
    if any(type(k) is not int or not 1 <= k <= coverage.eligible_count for k in ks):
        raise ValueError("each cutoff must be an integer in [1, eligible target count]")
    if len(set(ks)) != len(ks):
        raise ValueError("cutoffs must be unique")

    if ranking.scores is None:
        groups = [(name,) for name in ranking.target_ids]
    else:
        order = {name: i for i, name in enumerate(universe.target_ids)}
        entries = sorted(
            zip(ranking.target_ids, ranking.scores.detach().tolist(), strict=True),
            key=lambda pair: (-pair[1], order[pair[0]]),
        )
        groups = [
            tuple(name for name, _ in group)
            for _, group in groupby(entries, key=lambda pair: pair[1])
        ]
    ordered = tuple(name for group in groups for name in group)
    references = set(coverage.represented_targets)
    ranks: dict[str, RankInterval | None] = dict.fromkeys(
        (*coverage.represented_targets, *coverage.missing_targets)
    )
    positives = len(references)
    negatives = coverage.eligible_count - positives
    ap_sum, auc_wins = 0.0, 0.0
    seen, true_seen = 0, 0
    for group in groups:
        interval = RankInterval(seen + 1, seen + len(group))
        true_group = references.intersection(group)
        true_count = len(true_group)
        auc_wins += (len(group) - true_count) * (true_seen + 0.5 * true_count)
        seen += len(group)
        true_seen += true_count
        ap_sum += true_count * true_seen / seen
        for name in true_group:
            ranks[name] = interval

    at_k = {}
    for k in ks:
        hits = len(references.intersection(ordered[:k]))
        at_k[k] = CutoffRecovery(
            hits,
            hits / k,
            hits / positives if positives else None,
            hits * coverage.eligible_count / (k * positives) if positives else None,
        )
    undefined = {}
    if not positives:
        undefined["average_precision"] = "no_represented_reference_targets"
        if ks:
            undefined["recall_at_k"] = undefined["enrichment_at_k"] = undefined["average_precision"]
    if not positives or not negatives:
        undefined["auroc"] = "auroc_requires_positive_and_negative_targets"
    elif seen < coverage.eligible_count:
        undefined["auroc"] = "incomplete_ranking"
    return RankingRecovery(
        coverage,
        ordered,
        ranks,
        at_k,
        ap_sum / positives if positives else None,
        None if "auroc" in undefined else auc_wins / (positives * negatives),
        undefined,
    )


@dataclass(frozen=True)
class InverseResult:
    """Supplied inverse prediction and its target-recovery assessment."""

    prediction: Intervention | RankedTargets
    recovery: SetRecovery | RankingRecovery


Inverse = Callable[[Tensor, Tensor], Tensor | Intervention | RankedTargets]


def evaluate_inverse(
    inverse: Inverse,
    population: ExpressionPopulation,
    desired: ResponseVector,
    *,
    universe: TargetUniverse,
    reference_targets: Iterable[str],
    support_threshold: float | None = None,
    cutoffs: Iterable[int] = (),
) -> InverseResult:
    """Call H(X, d), then score its vector or ranking against external references.

    The method receives only copies of X and d. A bare tensor is positional
    in the declared target universe. A labeled intervention must match the
    declared order. The caller controls any inference or optimization context.
    """
    same_order(desired.gene_ids, population.gene_ids, "desired response gene")
    if desired.values.device != population.values.device:
        raise ValueError("desired response must be on the population device")
    prediction = inverse(population.values.detach().clone(), desired.values.detach().clone())
    if isinstance(prediction, RankedTargets):
        snapshot = RankedTargets(
            prediction.target_ids,
            prediction.scores.detach().clone() if prediction.scores is not None else None,
        )
        return InverseResult(
            snapshot,
            ranking_recovery(reference_targets, snapshot, universe=universe, cutoffs=cutoffs),
        )
    if isinstance(prediction, Intervention):
        same_order(prediction.target_ids, universe.target_ids, "inverse target")
        prediction = prediction.values
    if not isinstance(prediction, Tensor):
        raise TypeError("inverse must return an intervention tensor, Intervention or RankedTargets")
    if support_threshold is None:
        raise ValueError("support_threshold is required for intervention-vector recovery")
    if tuple(cutoffs):
        raise ValueError("cutoffs apply only to ranked predictions")
    result = Intervention(prediction.detach().clone(), universe.target_ids)
    recovered = target_support(result, threshold=support_threshold)
    return InverseResult(
        result, target_set_recovery(reference_targets, recovered, universe=universe)
    )


@dataclass(frozen=True)
class SyntheticRecovery:
    """Independent support, magnitude, direction and optional response recovery."""

    support: SetRecovery
    magnitude_rmse: float
    relative_intervention_l2: float | None
    direction_recovery: float | None
    direction_on_shared_support: float | None
    response: ResponseFidelity | None
    support_threshold: float
    undefined: dict[str, str]


@torch.no_grad()
def synthetic_recovery(
    truth: Intervention,
    recovered: Intervention,
    *,
    support_threshold: float,
    observed_response: ResponseVector | None = None,
    predicted_response: ResponseVector | None = None,
    change_threshold: float | None = None,
) -> SyntheticRecovery:
    """Evaluate intervention vectors and, when supplied, their realized responses.

    Magnitude RMSE compares absolute values over the full eligible axis.
    Direction recovery counts missing true targets as misses. The response
    reference can be generated by a different method and include supplied noise.
    """
    same_order(recovered.target_ids, truth.target_ids, "synthetic target")
    if truth.values.device != recovered.values.device:
        raise ValueError("intervention devices must match")
    threshold = nonnegative(support_threshold, "support_threshold")
    support = target_set_recovery(
        target_support(truth, threshold=threshold),
        target_support(recovered, threshold=threshold),
        universe=TargetUniverse(truth.target_ids),
    )
    actual, predicted = truth.values.double(), recovered.values.double()
    true_active = actual.abs() > threshold
    shared = true_active & (predicted.abs() > threshold)
    matched = int((shared & (actual.sign() == predicted.sign())).sum())
    true_count, shared_count = int(true_active.sum()), int(shared.sum())
    size, norm = _norm_parts(predicted.abs() - actual.abs())
    magnitude_rmse = size * (norm / math.sqrt(len(actual)))
    observed_norm = _norm_parts(actual)
    relative = (
        _norm_ratio(_error_norm_parts(predicted, actual), observed_norm)
        if observed_norm[0]
        else None
    )
    undefined = {}
    if relative is None:
        undefined["relative_intervention_l2"] = "zero_reference_norm"
    elif not math.isfinite(relative):
        undefined["relative_intervention_l2"] = "outside_float64_range"
        relative = None
    if not true_count:
        undefined["direction_recovery"] = "empty_reference_support"
    if not shared_count:
        undefined["direction_on_shared_support"] = "empty_shared_support"
    response = None
    if observed_response is not None or predicted_response is not None:
        if observed_response is None or predicted_response is None or change_threshold is None:
            raise ValueError(
                "both responses and change_threshold are required for response recovery"
            )
        response = response_fidelity(
            predicted_response, observed_response, change_threshold=change_threshold
        )
    return SyntheticRecovery(
        support,
        magnitude_rmse,
        relative,
        matched / true_count if true_count else None,
        matched / shared_count if shared_count else None,
        response,
        threshold,
        undefined,
    )


def _ranking_from_scores(scores: Tensor, universe: TargetUniverse) -> RankedTargets:
    order = scores.argsort(descending=True, stable=True)
    return RankedTargets(tuple(universe.target_ids[i] for i in order.tolist()), scores[order])


def rank_by_expression_change(
    observed: ResponseVector, *, universe: TargetUniverse
) -> RankedTargets:
    """Score each eligible target by the absolute measured change of its mapped gene."""
    positions = universe.gene_positions(observed.gene_ids)
    if None in positions:
        raise ValueError("every eligible target needs a modeled gene for expression ranking")
    return _ranking_from_scores(observed.values[list(positions)].detach().abs(), universe)


def rank_by_network_degree(degree: Intervention, *, universe: TargetUniverse) -> RankedTargets:
    """Score each eligible target by a supplied nonnegative network degree."""
    same_order(degree.target_ids, universe.target_ids, "degree target")
    if (degree.values < 0).any():
        raise ValueError("network degree must be nonnegative")
    return _ranking_from_scores(degree.values.detach(), universe)


def no_intervention(population: ExpressionPopulation, *, universe: TargetUniverse) -> Intervention:
    """Create the zero vector for a measured F(X, 0) reconstruction baseline."""
    return Intervention(population.values.new_zeros(len(universe.target_ids)), universe.target_ids)
