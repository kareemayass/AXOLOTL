"""Common-contributor aggregate responses and position-specific recovery diagnostics."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..molecular.population import MolecularPopulation, encode_states
from ..optimal_transport import ConditionalTransport, DenseCoupling, ExactOT, squared_euclidean_cost
from ..trajectory_evaluation import nearest_neighbours
from .contracts import float_tensor, nonnegative, real_value, same_order


@dataclass(frozen=True)
class AggregateResponse:
    """Paired changes, in aggregate units and latent coordinates, in source order."""

    source: MolecularPopulation
    molecular: Tensor
    latent: Tensor


@torch.no_grad()
def aggregate_response(
    source, encoder, *, genes, signature: Tensor, strength: float
) -> AggregateResponse:
    """Multiply each aggregate feature by exp(log-fold strength × signed feature weight)."""
    same_order(tuple(genes), source.genes, "signature gene")
    float_tensor(signature, 1, "signature")
    if (
        signature.shape != (source.q.shape[1],)
        or signature.dtype != source.q.dtype
        or signature.device != source.q.device
    ):
        raise ValueError("signature must match aggregate feature count, precision and device")
    log_fold = signature * real_value(strength, "strength")
    dq = source.q * log_fold.expm1()
    float_tensor(dq, 2, "aggregate change")
    # Use the same encoder batch for both evaluations. Historical saved states
    # can differ at roundoff when encoded in a larger population batch.
    baseline = encode_states(source.q, encoder)
    dz = encode_states(source.q * log_fold.exp(), encoder) - baseline
    torch.testing.assert_close(baseline, source.z)
    return AggregateResponse(source, dq, dz)


def molecular_residual(
    change: Tensor, objective: Tensor, *, scale: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return residual vector in original units and before/after norms in supplied scale units."""
    for v in (change, objective):
        float_tensor(v, 2, "molecular displacement")
    float_tensor(scale, 1, "feature scale")
    if (
        change.shape != objective.shape
        or scale.shape != (change.shape[1],)
        or (scale <= 0).any()
        or any(v.dtype != change.dtype or v.device != change.device for v in (objective, scale))
    ):
        raise ValueError("objective, change and positive scale must align")
    residual = objective - change
    return residual, (objective / scale).norm(dim=1), (residual / scale).norm(dim=1)


def _row_costs(law, cost):
    plan = law.plan
    if isinstance(plan, DenseCoupling):
        return (plan.probabilities * cost).sum(1) / law.source_mass
    return (
        cost.new_zeros(plan.shape[0]).index_add_(
            0, plan.rows, plan.probabilities * cost[plan.rows, plan.columns]
        )
        / law.source_mass
    )


def _optimal_cost(cost, solver):
    plan = solver.solve(cost)
    return (cost[plan.rows, plan.columns] * plan.probabilities).sum()


def healthy_radius(reference: Tensor, quantile: float) -> float:
    """Quantile of nearest other healthy-reference distances, excluding each row by position."""
    distances = nearest_neighbours(
        reference, reference, k=1, exclude=torch.arange(len(reference), device=reference.device)
    ).mean_distance
    return float(torch.quantile(distances, real_value(quantile, "quantile")))


@torch.no_grad()
def evaluate_aggregate(
    law: ConditionalTransport,
    response: AggregateResponse,
    *,
    radius: float,
    rematch_solver: ExactOT | None,
    coverage_tolerance: float,
) -> dict[str, Tensor]:
    """Evaluate a paired position-specific law. Row outputs follow the plan's local source order.

    Rematching uses two independent uniform balanced solves on the same populations.
    Cost gains are in squared latent units. Distance closure is in latent units.
    """
    radius = nonnegative(radius, "radius")
    tolerance = nonnegative(coverage_tolerance, "coverage tolerance")
    if law.source is not response.source:
        raise ValueError("response must be bound to the evaluated source population")
    rows = law.plan.source_positions
    targets = law.target.z[law.plan.target_positions]
    start = law.source.z[rows]
    float_tensor(response.latent, 2, "latent response")
    float_tensor(response.molecular, 2, "molecular response")
    if (
        response.latent.dtype != start.dtype
        or response.latent.device != start.device
        or response.molecular.dtype != start.dtype
        or response.molecular.device != start.device
        or response.latent.shape != law.source.z.shape
        or response.molecular.shape != law.source.q.shape
    ):
        raise ValueError("response axes must match source states")
    dz = response.latent[rows]
    end = start + dz
    before = squared_euclidean_cost(start, targets)
    after = squared_euclidean_cost(end, targets)
    expected = law.objectives()
    distance = _row_costs(law, before.sqrt())
    closure = distance - _row_costs(law, after.sqrt())
    direction = expected.latent_displacement
    length = direction.norm(dim=1)
    projection = (dz * (direction / torch.where(length > 0, length, 1.0)[:, None])).sum(1)
    pre = nearest_neighbours(start, targets, k=1).mean_distance
    post = nearest_neighbours(end, targets, k=1).mean_distance
    inside = pre <= radius
    final = post <= radius
    residual = expected.molecular_displacement - response.molecular[rows]
    out = dict(
        magnitude=dz.norm(dim=1),
        projection=projection,
        direction_defined=length > 0,
        conditional_distance=distance,
        closure=closure,
        fraction_closed=torch.where(distance > 0, closure / distance, torch.nan),
        responder=closure > tolerance,
        coverage=law.source_mass @ (closure > tolerance).to(start.dtype),
        source_mass=law.source_mass,
        nearest_before=pre,
        nearest_after=post,
        inside_before=inside,
        inside_after=final,
        new_inside=~inside & final,
        lost=inside & ~final,
        molecular_objective=expected.molecular_displacement,
        molecular_residual=residual,
        paired_cost_gain=law.source_mass @ (_row_costs(law, before) - _row_costs(law, after)),
    )
    if rematch_solver is not None:
        out["rematched_balanced_gain"] = _optimal_cost(before, rematch_solver) - _optimal_cost(
            after, rematch_solver
        )
    return out
