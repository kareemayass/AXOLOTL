"""Compose a population strategy, a cost function and an OT solver."""

from collections.abc import Callable

import torch
from torch import Tensor

from .cost import squared_euclidean_cost
from .coupling import Coupling, validate_generator
from .solver import OTSolver


def global_coupling(
    source: Tensor,
    target: Tensor,
    *,
    solver: OTSolver,
    source_weights: Tensor | None = None,
    target_weights: Tensor | None = None,
    cost_function: Callable[[Tensor, Tensor], Tensor] = squared_euclidean_cost,
) -> Coupling:
    """Couple complete source and target populations in their original order."""
    cost = _cost_matrix(source, target, cost_function)
    if source_weights is None and target_weights is None:
        coupling = solver.solve(cost)
    else:
        coupling = solver.solve(cost, source_weights=source_weights, target_weights=target_weights)
    coupling.metadata["strategy"] = "global"
    return coupling


def minibatch_coupling(
    source: Tensor,
    target: Tensor,
    *,
    solver: OTSolver,
    source_size: int,
    target_size: int,
    generator: torch.Generator,
    cost_function: Callable[[Tensor, Tensor], Tensor] = squared_euclidean_cost,
) -> Coupling:
    """Solve over independent uniform subsets drawn without replacement."""
    validate_generator(generator)
    for states, size in ((source, source_size), (target, target_size)):
        if (
            not isinstance(states, Tensor)
            or states.ndim != 2
            or type(size) is not int
            or not 0 < size <= len(states)
        ):
            raise ValueError("Each subset size must be a positive integer within its population")
    source_positions = torch.randperm(len(source), generator=generator, device="cpu")[
        :source_size
    ].clone()
    target_positions = torch.randperm(len(target), generator=generator, device="cpu")[
        :target_size
    ].clone()
    cost = _cost_matrix(source[source_positions], target[target_positions], cost_function)
    coupling = solver.solve(
        cost, source_positions=source_positions, target_positions=target_positions
    )
    coupling.metadata["strategy"] = "minibatch"
    coupling.metadata["population_sizes"] = (len(source), len(target))
    return coupling


def _cost_matrix(
    source: Tensor, target: Tensor, cost_function: Callable[[Tensor, Tensor], Tensor]
) -> Tensor:
    cost = cost_function(source, target)
    if not isinstance(cost, Tensor) or cost.shape != (len(source), len(target)):
        raise ValueError("Cost function must retain source and target axis sizes in order")
    return cost
