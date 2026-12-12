"""Balanced optimal transport solvers backed by Python Optimal Transport."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from .coupling import Coupling, DenseCoupling, SparseCoupling


class OTSolver(Protocol):
    """Solve balanced transport over an independently computed cost."""

    def solve(
        self,
        cost: Tensor,
        *,
        source_weights: Tensor | None = None,
        target_weights: Tensor | None = None,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
    ) -> Coupling:
        """Couple cost rows and columns with optional ordered probability vectors.

        Each omitted marginal is uniform. Supplied vectors share the cost
        dtype and CPU device. Positions map local indices to original rows.
        """
        ...


class OTConvergenceError(RuntimeError):
    """The backend did not produce a converged, valid transport plan."""


def _validate_configuration(max_iterations: int, marginal_tolerance: float) -> None:
    if type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if not isfinite(marginal_tolerance) or not 0 < marginal_tolerance < 1:
        raise ValueError("marginal_tolerance must be finite and between zero and one")


def _marginal(weights: Tensor | None, size: int, cost: Tensor) -> np.ndarray:
    """Keep ordered probabilities in the solver precision, without renormalization."""
    if weights is None:
        return np.full(
            size, 1 / size, dtype=np.float64 if cost.dtype == torch.float64 else np.float32
        )
    if (
        not isinstance(weights, Tensor)
        or weights.layout != torch.strided
        or weights.dtype != cost.dtype
        or weights.device != cost.device
    ):
        raise TypeError("Marginals must be dense tensors matching cost precision and device")
    if (
        weights.shape != (size,)
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or abs(float(weights.detach().double().sum()) - 1)
        > max(1e-12, torch.finfo(weights.dtype).eps)
    ):
        raise ValueError(
            "Expected one finite nonnegative probability per axis entry summing to one"
        )
    return weights.detach().numpy().copy()


def _inputs(
    cost: Tensor, source_weights: Tensor | None, target_weights: Tensor | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(cost, Tensor) or cost.layout != torch.strided:
        raise TypeError("Cost must be a dense PyTorch tensor")
    if cost.device.type != "cpu":
        raise ValueError("POT solvers require an explicitly placed CPU cost matrix")
    if cost.dtype not in (torch.float32, torch.float64):
        raise TypeError("Cost must have dtype float32 or float64")
    if cost.ndim != 2 or min(cost.shape) == 0:
        raise ValueError("Cost must have nonempty shape (n_source, n_target)")
    low, high = torch.aminmax(cost)
    if not torch.isfinite(high) or low < 0:
        raise ValueError("Costs must be finite and nonnegative")
    matrix = cost.detach().contiguous().numpy()
    n, m = matrix.shape
    return (
        matrix,
        _marginal(source_weights, n, cost),
        _marginal(target_weights, m, cost),
    )


def _diagnostics(
    plan: np.ndarray, costs: np.ndarray, a: np.ndarray, b: np.ndarray, tolerance: float
) -> dict[str, float]:
    if plan.shape != costs.shape or plan.dtype != costs.dtype:
        raise OTConvergenceError("POT returned an unexpected plan shape or dtype")
    if not np.isfinite(plan.max()) or plan.min() < 0:
        raise OTConvergenceError("POT returned nonfinite or negative probabilities")
    source_error = float(np.abs(plan.sum(axis=1, dtype=np.float64) - a).max())
    target_error = float(np.abs(plan.sum(axis=0, dtype=np.float64) - b).max())
    mass_error = abs(float(plan.sum(dtype=np.float64)) - 1)
    if max(source_error, target_error, mass_error) > tolerance:
        raise OTConvergenceError(
            f"Plan violates marginal/total-mass tolerance {tolerance:g} "
            f"(source={source_error:g}, target={target_error:g}, mass={mass_error:g})"
        )
    objective = float(np.einsum("ij,ij->", plan, costs, dtype=np.float64))
    if not isfinite(objective):
        raise OTConvergenceError("Transport cost is nonfinite")
    return {
        "source_max_error": source_error,
        "target_max_error": target_error,
        "total_mass_error": mass_error,
        "transport_cost": objective,
    }


def _pot():
    try:
        import ot
    except ModuleNotFoundError as exc:
        if exc.name != "ot":
            raise
        raise ModuleNotFoundError(
            "Optimal transport solving requires the approved POT environment"
        ) from exc
    return ot


@dataclass(frozen=True)
class ExactOT:
    """Unregularized POT network simplex with sparse retained output."""

    max_iterations: int
    marginal_tolerance: float
    num_threads: int

    def __post_init__(self) -> None:
        _validate_configuration(self.max_iterations, self.marginal_tolerance)
        if type(self.num_threads) is not int or self.num_threads <= 0:
            raise ValueError("num_threads must be a positive integer")

    def solve(
        self,
        cost: Tensor,
        *,
        source_weights: Tensor | None = None,
        target_weights: Tensor | None = None,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
    ) -> SparseCoupling:
        """Solve a CPU float64 cost matrix and retain every positive entry."""
        if isinstance(cost, Tensor) and cost.dtype != torch.float64:
            raise TypeError("Exact OT requires an explicitly supplied float64 cost matrix")
        matrix, a, b = _inputs(cost, source_weights, target_weights)
        pot = _pot()
        plan, log = pot.emd(
            a, b, matrix, numItermax=self.max_iterations, numThreads=self.num_threads, log=True
        )
        if log["warning"] is not None or not isfinite(log["cost"]):
            raise OTConvergenceError(f"POT exact OT failed with status {log['result_code']}")
        diagnostics = _diagnostics(plan, matrix, a, b, self.marginal_tolerance)
        dense = torch.from_numpy(plan)
        rows, columns = dense.nonzero(as_tuple=True)
        return SparseCoupling(
            dense[rows, columns],
            rows,
            columns,
            tuple(dense.shape),
            mass_tolerance=self.marginal_tolerance,
            source_positions=source_positions,
            target_positions=target_positions,
            metadata={
                "solver": "exact",
                "config": asdict(self),
                "pot_version": pot.__version__,
                "diagnostics": {**diagnostics, "result_code": int(log["result_code"])},
            },
        )


@dataclass(frozen=True)
class SinkhornOT:
    """Log-domain entropic POT with dense retained output."""

    regularization: float
    max_iterations: int
    stopping_threshold: float
    marginal_tolerance: float

    def __post_init__(self) -> None:
        _validate_configuration(self.max_iterations, self.marginal_tolerance)
        for name in ("regularization", "stopping_threshold"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def solve(
        self,
        cost: Tensor,
        *,
        source_weights: Tensor | None = None,
        target_weights: Tensor | None = None,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
    ) -> DenseCoupling:
        """Solve a CPU float32 or float64 cost matrix with explicit convergence checks."""
        matrix, a, b = _inputs(cost, source_weights, target_weights)
        pot = _pot()
        # Zero-mass axes have identically zero transport. Avoid log(0) in POT.
        active = np.ix_(a > 0, b > 0) if (a == 0).any() or (b == 0).any() else None
        plan, log = pot.bregman.sinkhorn_log(
            a if active is None else a[a > 0],
            b if active is None else b[b > 0],
            matrix if active is None else matrix[active],
            self.regularization,
            numItermax=self.max_iterations,
            stopThr=self.stopping_threshold,
            log=True,
            warn=True,
        )
        if active is not None:
            if plan.shape != tuple(index.size for index in active) or plan.dtype != matrix.dtype:
                raise OTConvergenceError("Unexpected reduced Sinkhorn plan")
            full = np.zeros_like(matrix)
            full[active] = plan
            plan = full
        residual = float(log["err"][-1])
        if not isfinite(residual) or residual >= self.stopping_threshold:
            raise OTConvergenceError(
                f"POT Sinkhorn did not converge after {log['niter'] + 1} iterations "
                f"(target L2 error={residual:g}, threshold={self.stopping_threshold:g})"
            )
        diagnostics = _diagnostics(plan, matrix, a, b, self.marginal_tolerance)
        return DenseCoupling(
            torch.from_numpy(plan),
            mass_tolerance=self.marginal_tolerance,
            source_positions=source_positions,
            target_positions=target_positions,
            metadata={
                "solver": "sinkhorn_log",
                "config": asdict(self),
                "pot_version": pot.__version__,
                "diagnostics": {
                    **diagnostics,
                    "iterations": int(log["niter"]) + 1,
                    "target_l2_error": residual,
                },
            },
        )
