"""Opt-in paired quadrature and directional checks for a supplied population."""

from dataclasses import dataclass, replace

import numpy as np

from .dependence import DependenceProblem
from .forward import FeaturePath
from .native import FittingKernels
from .objective import Objective
from .rank_energy import rank_energy


@dataclass(frozen=True)
class EnergyCheck:
    """One paired estimate per repetition, with uncertainty of the mean reduction."""

    baseline: np.ndarray
    fitted: np.ndarray
    reductions: np.ndarray
    mean_reduction: float
    standard_error: float | None
    lower_bound: float
    excess_fraction: float | None


def verify_rank_energy(
    path: FeaturePath,
    kernels: FittingKernels,
    *,
    seed: int | tuple[int, ...],
    strata: int,
    repetitions: int,
) -> EnergyCheck:
    """Compare a fitted rank path with its neutral counterpart on common fresh nodes."""
    if (
        path.anchored
        or path.modes is None
        or any(type(n) is not int or n < 1 for n in (strata, repetitions))
        or seed is None
    ):
        raise ValueError("expected fitted rank path, explicit seed and positive counts")
    rng = np.random.default_rng(seed)
    baseline = np.empty(repetitions)
    fitted = np.empty_like(baseline)
    zero = np.zeros_like(path.modes)
    for i in range(repetitions):
        times = (np.arange(strata) + rng.random(strata)) / strata
        baseline[i] = rank_energy(path, zero, times, kernels)[0]
        fitted[i] = rank_energy(path, path.modes, times, kernels)[0]
    delta = baseline - fitted
    a, b, c, d = path.bounds
    bound = float(path.weights @ ((c - a) ** 2 + (d - b) ** 2 / 12))
    excess = baseline.mean() - bound
    se = float(delta.std(ddof=1) / np.sqrt(repetitions)) if repetitions > 1 else None
    return EnergyCheck(
        baseline,
        fitted,
        delta,
        float(delta.mean()),
        se,
        bound,
        float(delta.mean() / excess) if excess > 0 else None,
    )


@dataclass(frozen=True)
class GradientCheck:
    """Central differences in supplied step order and the best-step decision."""

    analytic: float
    steps: tuple[float, ...]
    differences: np.ndarray
    relative_errors: np.ndarray
    passed: bool


def _check(analytic, steps, differences, floor, tolerance):
    fd = np.asarray(differences)
    errors = abs(fd - analytic) / np.maximum(np.maximum(abs(fd), abs(analytic)), floor)
    if not np.isfinite(errors).all():
        raise ArithmeticError("nonfinite directional comparison")
    return GradientCheck(float(analytic), steps, fd, errors, bool(errors.min() < tolerance))


def _direction(direction, shape, steps, tolerance):
    if (
        direction.shape != shape
        or direction.dtype != np.float64
        or not steps
        or any(not np.isfinite(h) or h <= 0 for h in (*steps, tolerance))
    ):
        raise ValueError("invalid probe shape, steps or tolerance")
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("expected a finite nonzero direction")
    return direction / norm


def verify_population_gradient(
    objective: Objective,
    q: np.ndarray,
    direction: np.ndarray,
    *,
    steps: tuple[float, ...],
    tolerance: float,
) -> GradientCheck:
    """Check the baseline-bound panel objective along an endpoint-fixed unit direction."""
    if direction.shape != q.shape or np.any(direction[[0, -1]]):
        raise ValueError("probe must keep endpoints fixed")
    v = _direction(direction, q.shape, steps, tolerance)
    _, grad = objective.evaluate(q, gradient=True)
    differences = []
    for h in steps:
        plus = objective.evaluate(q + h * v)[0]["objective"]
        minus = objective.evaluate(q - h * v)[0]["objective"]
        differences.append((plus - minus) / (2 * h))
    return _check(np.sum(grad * v), steps, differences, 1e-8, tolerance)


def verify_feature_gradient(
    problem: DependenceProblem,
    feature: str,
    theta: np.ndarray,
    direction: np.ndarray,
    edges: np.ndarray,
    adjoint: np.ndarray,
    *,
    t: float,
    steps: tuple[float, ...],
    tolerance: float,
) -> GradientCheck:
    """Check a two-mode feature VJP at one interior time, allowing repeated queries."""
    j = problem.context.features.index(feature)
    v = _direction(direction, problem.shape[1:], steps, tolerance)
    if (
        theta.shape != v.shape
        or theta.dtype != np.float64
        or not np.isfinite(theta).all()
        or not 0 < t < 1
        or not edges.size
        or adjoint.shape != edges.shape
        or adjoint.dtype != np.float64
        or not np.isfinite(adjoint).all()
    ):
        raise ValueError("invalid feature probe")
    path, design = problem.column(j, theta)
    ranks = path.ranks(t, problem.kernels.cdf, edges=edges)
    gradient = problem.column_gradient(path, design, j, t, edges, ranks, adjoint)

    def evaluate(coefficients):
        trial = replace(path, modes=design @ coefficients)
        return trial.evaluate(t, problem.kernels.cdf, edges=edges) / problem.context.scales[j]

    differences = [
        adjoint @ (evaluate(theta + h * v) - evaluate(theta - h * v)) / (2 * h) for h in steps
    ]
    return _check(np.sum(gradient * v), steps, differences, 1e-5, tolerance)
