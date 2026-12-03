"""Retain externally specified experiments and summarize target-set stability."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import torch
from torch import Tensor

from .contracts import TargetUniverse, identifiers
from .recovery import _eligible_selection


def _jaccard(first: set[str], second: set[str]) -> float | None:
    union = first | second
    return len(first & second) / len(union) if union else None


def target_jaccard(first: Iterable[str], second: Iterable[str]) -> float | None:
    """Return intersection over union, or None when both target sets are empty."""
    return _jaccard(
        set(identifiers(first, "first target set", allow_empty=True)),
        set(identifiers(second, "second target set", allow_empty=True)),
    )


@dataclass(frozen=True)
class StabilityRun:
    """One configuration, its selected target IDs and associated result."""

    configuration: Mapping[str, object]
    selected_targets: tuple[str, ...]
    result: object


@dataclass(frozen=True)
class StabilityResult:
    """Retained experiments, per-target selection frequencies and pairwise overlap."""

    runs: tuple[StabilityRun, ...]
    selection_frequency: dict[str, float]
    pairwise_jaccard: Tensor
    defined_pairs: Tensor


def summarize_stability(
    runs: Iterable[StabilityRun], *, universe: TargetUniverse
) -> StabilityResult:
    """Summarize selections over supplied results, including every eligible target."""
    retained = tuple(
        StabilityRun(
            dict(run.configuration), _eligible_selection(run.selected_targets, universe), run.result
        )
        for run in runs
    )
    if not retained:
        raise ValueError("stability requires at least one run")
    selected = [set(run.selected_targets) for run in retained]
    counts = Counter(target for targets in selected for target in targets)
    pairs = torch.full((len(retained), len(retained)), torch.nan, dtype=torch.float64, device="cpu")
    for i, first in enumerate(selected):
        for j in range(i, len(selected)):
            score = _jaccard(first, selected[j])
            if score is not None:
                pairs[i, j] = pairs[j, i] = score
    frequencies = {target: counts[target] / len(retained) for target in universe.target_ids}
    return StabilityResult(retained, frequencies, pairs, ~pairs.isnan())


def run_sensitivity(
    configurations: Iterable[Mapping[str, object]],
    evaluate: Callable[[Mapping[str, object]], tuple[Iterable[str], object]],
    *,
    universe: TargetUniverse,
) -> StabilityResult:
    """Evaluate each supplied configuration once, retaining its selection and result.

    The callback supplies all experimental behavior. Configuration mappings
    are shallow-copied and their values must be treated as read-only.
    """
    runs = []
    for configuration in configurations:
        targets, result = evaluate(dict(configuration))
        runs.append(StabilityRun(dict(configuration), tuple(targets), result))
    return summarize_stability(runs, universe=universe)
