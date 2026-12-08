"""Reproducible matched comparison interventions and their individual evaluations."""

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .contracts import (
    ExpressionPopulation,
    Intervention,
    ResponseVector,
    TargetUniverse,
    axis_mask,
    identifiers,
    nonnegative,
    same_order,
)
from .response import (
    Forward,
    ResponseFidelity,
    _ForwardRun,
    intervened_gene_mask,
    response_fidelity,
)


@dataclass(frozen=True)
class MatchingConfig:
    """Absolute tolerances, repetition count and private CPU random seed."""

    mean_expression_atol: float
    detection_frequency_atol: float
    repetitions: int
    seed: int
    degree_atol: float | None = None
    direction: Literal["fixed", "randomized"] = "fixed"

    def __post_init__(self) -> None:
        for name in ("mean_expression_atol", "detection_frequency_atol", "degree_atol"):
            value = getattr(self, name)
            if name != "degree_atol" or value is not None:
                object.__setattr__(self, name, nonnegative(value, name))
        if type(self.repetitions) is not int or self.repetitions <= 0:
            raise ValueError("repetitions must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        if self.direction not in ("fixed", "randomized"):
            raise ValueError("direction must be fixed or randomized")


@dataclass(frozen=True)
class MatchedPair:
    """Source and sampled targets and the absolute differences used for matching."""

    source: str
    sampled: str
    mean_expression_difference: float
    detection_frequency_difference: float
    degree_difference: float | None


@dataclass(frozen=True)
class ComparisonSample:
    """A retained randomized intervention and its slot-by-slot matches."""

    intervention: Intervention
    matches: tuple[MatchedPair, ...]


@dataclass(frozen=True)
class MatchingResult:
    """Matched samples or an explicit failure with feasibility diagnostics."""

    config: MatchingConfig
    samples: tuple[ComparisonSample, ...]
    eligible_pool: tuple[str, ...]
    candidate_counts: dict[str, int]
    maximum_matched_targets: int
    unmatched_targets: tuple[str, ...]
    failure: str | None

    @property
    def interventions(self) -> tuple[Intervention, ...]:
        """Return the sampled vectors for reuse across forward methods."""
        return tuple(sample.intervention for sample in self.samples)


def _maximum_matching(options: Sequence[Sequence[int]], priority: Sequence[int]) -> dict[int, int]:
    """Find a maximum bipartite matching by searching augmenting paths."""
    match: dict[int, int] = {}
    owner: dict[int, int] = {}
    for start in priority:
        pending = deque([start])
        previous_slot: dict[int, int] = {}
        free = None
        while pending and free is None:
            slot = pending.popleft()
            for candidate in options[slot]:
                if candidate in previous_slot:
                    continue
                previous_slot[candidate] = slot
                if candidate not in owner:
                    free = candidate
                    break
                pending.append(owner[candidate])

        while free is not None:
            slot = previous_slot[free]
            prior = match.get(slot)
            match[slot] = free
            owner[free] = slot
            free = prior
    return match


@torch.no_grad()
def sample_matched_interventions(
    population: ExpressionPopulation,
    intervention: Intervention,
    *,
    universe: TargetUniverse,
    known_targets: Iterable[str],
    config: MatchingConfig,
    eligible_mask: Tensor | None = None,
    degree: Intervention | None = None,
) -> MatchingResult:
    """Match nonzero intervention slots to distinct alternative eligible targets.

    Match mean expression and nonzero detection on the supplied baseline
    population. An optional aligned degree vector adds a third tolerance.
    The pool excludes supplied reference targets and all active source targets.
    Randomized directions use independent fair signs at unchanged magnitudes.
    """
    names = universe.target_ids
    same_order(intervention.target_ids, names, "intervention target")
    if (degree is None) != (config.degree_atol is None):
        raise ValueError("degree and degree_atol must be supplied together")
    if degree is not None:
        same_order(degree.target_ids, names, "degree target")
        if (degree.values < 0).any():
            raise ValueError("network degree must be nonnegative")
    blocked = set(identifiers(known_targets, "known targets", allow_empty=True))
    allowed = axis_mask(eligible_mask, len(names), intervention.values.device, "eligible_mask")
    active = intervention.values.nonzero(as_tuple=True)[0].tolist()
    blocked.update(names[position] for position in active)
    candidates = [
        position
        for position in allowed.nonzero(as_tuple=True)[0].tolist()
        if names[position] not in blocked
    ]
    pool_names = tuple(names[index] for index in candidates)
    if not active:
        empty = tuple(
            ComparisonSample(Intervention(intervention.values.clone(), names), ())
            for _ in range(config.repetitions)
        )
        return MatchingResult(config, empty, pool_names, {}, 0, (), None)

    gene_positions = universe.gene_positions(population.gene_ids)
    mapped = [gene_positions[index] for index in (*active, *candidates)]
    if None in mapped:
        raise ValueError(
            "each active or eligible comparison target needs a modeled expression gene"
        )
    values = population.values[:, mapped].double()
    scales = values.amax(dim=0)
    means = (values / torch.where(scales > 0, scales, 1.0)).mean(dim=0) * scales
    detection = (values > 0).double().mean(dim=0)
    n = len(active)
    mean_difference = (means[:n, None] - means[None, n:]).abs().cpu()
    detection_difference = (detection[:n, None] - detection[None, n:]).abs().cpu()
    accepted = (mean_difference <= config.mean_expression_atol) & (
        detection_difference <= config.detection_frequency_atol
    )
    degree_difference = None
    if degree is not None:
        degree_values = degree.values.double().cpu()
        degree_difference = (degree_values[active, None] - degree_values[None, candidates]).abs()
        accepted &= degree_difference <= config.degree_atol
    options = [row.nonzero(as_tuple=True)[0].tolist() for row in accepted]
    counts = {names[target]: len(choices) for target, choices in zip(active, options, strict=True)}
    possible = _maximum_matching(options, range(n))
    if len(possible) < n:
        unmatched = tuple(
            names[target] for slot, target in enumerate(active) if slot not in possible
        )
        return MatchingResult(
            config, (), pool_names, counts, len(possible), unmatched, "no_complete_matching"
        )

    assignments = torch.Generator(device="cpu").manual_seed(config.seed)
    signs = torch.Generator(device="cpu").manual_seed((config.seed + 1) % (2**64))
    source_values = intervention.values[active]
    samples = []
    for _ in range(config.repetitions):
        shuffled = [
            [choices[i] for i in torch.randperm(len(choices), generator=assignments).tolist()]
            for choices in options
        ]
        match = _maximum_matching(shuffled, torch.randperm(n, generator=assignments).tolist())
        destinations = [candidates[match[slot]] for slot in range(n)]
        values = torch.zeros_like(intervention.values)
        chosen = source_values
        if config.direction == "randomized":
            signs_sampled = 2 * torch.randint(2, (n,), generator=signs) - 1
            chosen = source_values.abs() * signs_sampled.to(source_values)
        values[destinations] = chosen
        pairs = tuple(
            MatchedPair(
                names[target],
                names[destinations[slot]],
                float(mean_difference[slot, match[slot]]),
                float(detection_difference[slot, match[slot]]),
                None if degree_difference is None else float(degree_difference[slot, match[slot]]),
            )
            for slot, target in enumerate(active)
        )
        samples.append(ComparisonSample(Intervention(values, names), pairs))
    return MatchingResult(config, tuple(samples), pool_names, counts, n, (), None)


def reverse_directions(intervention: Intervention) -> Intervention:
    """Reverse nonzero directions at fixed targets and unchanged magnitudes."""
    return Intervention(-intervention.values.detach(), intervention.target_ids)


@dataclass(frozen=True)
class ComparisonEvaluation:
    """One method's response and fidelity for a retained intervention vector."""

    intervention: Intervention
    response: ResponseVector
    fidelity: ResponseFidelity


def evaluate_comparisons(
    methods: Mapping[str, Forward],
    population: ExpressionPopulation,
    observed: ResponseVector,
    interventions: Iterable[Intervention],
    *,
    universe: TargetUniverse,
    change_threshold: float,
    shared_mask: Tensor | None = None,
    recipient_mask: Tensor | None = None,
    evaluation_mask: Tensor | None = None,
) -> dict[str, tuple[ComparisonEvaluation, ...]]:
    """Evaluate each method on identical retained vectors and population scopes.

    Compute a baseline prediction once per method. Retain each evaluated
    vector and its population metrics without retaining every cell prediction.
    """
    vectors = tuple(interventions)
    if not methods or not vectors:
        raise ValueError("comparison requires at least one method and one intervention")
    same_order(observed.gene_ids, population.gene_ids, "observed response gene")
    if observed.values.device != population.values.device:
        raise ValueError("observed response must be on the population device")
    threshold = nonnegative(change_threshold, "change_threshold")
    if shared_mask is not None:
        shared_mask = axis_mask(
            shared_mask, len(observed.gene_ids), observed.values.device, "shared_mask"
        )
    for vector in vectors:
        same_order(vector.target_ids, universe.target_ids, "comparison target")
        if (
            vector.values.device != population.values.device
            or vector.values.dtype != population.values.dtype
        ):
            raise ValueError("intervention must match expression dtype and device")
    result = {}
    for name, method in methods.items():
        run = _ForwardRun(method, population, universe.target_ids, recipient_mask, evaluation_mask)
        evaluations = []
        for vector in vectors:
            output = run.evaluate(vector)
            direct = intervened_gene_mask(vector, observed, universe=universe)
            metrics = response_fidelity(
                output.response,
                observed,
                change_threshold=threshold,
                intervened_mask=direct,
                shared_mask=shared_mask,
            )
            evaluations.append(ComparisonEvaluation(output.intervention, output.response, metrics))
        result[name] = tuple(evaluations)
    return result
