"""Conditional molecular and latent recovery objectives for a single starting population."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..molecular.population import MolecularPopulation
from ..population import ordered_ids
from .coupling import Coupling, DenseCoupling, SparseCoupling
from .solver import OTSolver
from .strategy import global_coupling


def nearest_coupling(cost: Tensor, source_mass: Tensor, *, mass_tolerance: float) -> SparseCoupling:
    """Assign each positive source mass to its first minimum-cost target in reference order."""
    if (
        cost.ndim != 2
        or not cost.numel()
        or cost.layout != torch.strided
        or cost.device.type != "cpu"
        or cost.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(cost).all()
    ):
        raise ValueError("expected a finite rectangular CPU cost matrix")
    if (
        source_mass.shape != (len(cost),)
        or source_mass.device != cost.device
        or source_mass.dtype != cost.dtype
    ):
        raise ValueError("source masses must align with the cost rows and precision")
    return SparseCoupling(
        source_mass,
        torch.arange(len(cost)),
        cost.argmin(1),
        tuple(cost.shape),
        mass_tolerance=mass_tolerance,
        metadata={"strategy": "nearest"},
    )


def _validate_population(population: MolecularPopulation, dtype: torch.dtype) -> None:
    for matrix in (population.q, population.z):
        if (
            matrix.ndim != 2
            or matrix.shape[0] != len(population.observations)
            or not matrix.numel()
            or matrix.device.type != "cpu"
            or matrix.dtype != dtype
            or matrix.layout != torch.strided
            or not torch.isfinite(matrix).all()
        ):
            raise ValueError(
                "expected aligned finite CPU population matrices matching plan precision"
            )
    ordered_ids(population.observations, len(population.q))
    ordered_ids(population.genes, population.q.shape[1])


@dataclass(frozen=True)
class Objectives:
    """Conditional mean destinations and target-minus-source displacements in local row order."""

    molecular_destination: Tensor
    latent_destination: Tensor
    molecular_displacement: Tensor
    latent_displacement: Tensor


@dataclass(frozen=True)
class MolecularChange:
    """Signed additive components of the change in conditional molecular displacement."""

    source_movement: Tensor
    destination_movement: Tensor

    @property
    def total(self) -> Tensor:
        return self.source_movement + self.destination_movement


class ConditionalTransport:
    """Bind a read-only joint plan to ordered populations using its original position maps."""

    def __init__(self, source: MolecularPopulation, target: MolecularPopulation, plan: Coupling):
        for pop, positions in ((source, plan.source_positions), (target, plan.target_positions)):
            _validate_population(pop, plan.probabilities.dtype)
            if positions.max() >= len(pop.q):
                raise ValueError("plan positions exceed the original population")
        if source.genes != target.genes or source.z.shape[1] != target.z.shape[1]:
            raise ValueError("source and target require common ordered molecular and latent axes")
        self.source = source
        self.target = target
        self.plan = plan
        weights = plan.probabilities
        if isinstance(plan, SparseCoupling):
            mass = weights.new_zeros(plan.shape[0]).index_add_(0, plan.rows, weights)
        elif isinstance(plan, DenseCoupling):
            mass = weights.sum(1)
        else:
            raise TypeError("unsupported coupling representation")
        if (mass <= 0).any():
            raise ValueError("a conditional distribution needs positive mass on every source row")
        self.source_mass = mass

    @classmethod
    def fit(
        cls,
        source: MolecularPopulation,
        target: MolecularPopulation,
        *,
        solver: OTSolver,
        cost_function: Callable[[Tensor, Tensor], Tensor],
    ):
        """Solve a fresh global coupling using this position's latent coordinates."""
        plan = global_coupling(source.z, target.z, solver=solver, cost_function=cost_function)
        return cls(source, target, plan)

    def with_fixed_correspondence(self, source: MolecularPopulation):
        """Carry the bound correspondence to new states of the same ordered sources."""
        if source.observations != self.source.observations:
            raise ValueError("fixed correspondence requires the same ordered source identities")
        return type(self)(source, self.target, self.plan)

    def destinations(self, local_row: int) -> tuple[Tensor, Tensor]:
        """Return all positive-support original target positions and their conditional probabilities."""
        plan = self.plan
        if type(local_row) is not int or not 0 <= local_row < plan.shape[0]:
            raise ValueError("invalid local source row")
        if isinstance(plan, SparseCoupling):
            lo, hi = torch.searchsorted(
                plan.rows, torch.tensor([local_row, local_row + 1])
            ).tolist()
            cols = plan.columns[lo:hi]
            weights = plan.probabilities[lo:hi]
        else:
            row = plan.probabilities[local_row]
            cols = row.nonzero(as_tuple=True)[0]
            weights = row[cols]
        return plan.target_positions[cols], weights / self.source_mass[local_row]

    def objectives(self) -> Objectives:
        """Average actual target q and z separately; preserve every source row."""
        plan = self.plan
        if isinstance(plan, SparseCoupling):
            weights = torch.sparse_coo_tensor(
                torch.stack((plan.rows, plan.columns)),
                plan.probabilities / self.source_mass[plan.rows],
                plan.shape,
            ).coalesce()
        else:
            weights = plan.probabilities / self.source_mass[:, None]
        molecular = weights @ self.target.q[plan.target_positions]
        latent = weights @ self.target.z[plan.target_positions]
        return Objectives(
            molecular,
            latent,
            molecular - self.source.q[plan.source_positions],
            latent - self.source.z[plan.source_positions],
        )


def molecular_change(
    previous: ConditionalTransport, current: ConditionalTransport
) -> MolecularChange:
    """Decompose current minus previous objective over matched sources and one frozen reference."""
    if (
        previous.source.observations != current.source.observations
        or not torch.equal(previous.plan.source_positions, current.plan.source_positions)
        or previous.target.observations != current.target.observations
        or previous.target.genes != current.target.genes
        or previous.target.q.dtype != current.target.q.dtype
        or not torch.equal(previous.target.q, current.target.q)
        or not torch.equal(previous.target.z, current.target.z)
    ):
        raise ValueError("decomposition requires aligned sources and identical reference states")
    rows = current.plan.source_positions
    return MolecularChange(
        previous.source.q[rows] - current.source.q[rows],
        current.objectives().molecular_destination - previous.objectives().molecular_destination,
    )
