"""Joint expression-anchored fitting on an explicit sampled panel."""

import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np

from .forward import FeaturePath, rank_basis
from .native import FittingKernels
from .objective import Guards, Objective
from .population import FittedFeature, PopulationPair, assignment_digest


@dataclass(frozen=True)
class Context:
    """Realized endpoint transformation and its randomized projection settings."""

    scores: np.ndarray
    scales: np.ndarray
    components: int
    sketch: int
    seed: int
    features: tuple[str, ...]
    binding: str


def _binding(pair: PopulationPair) -> str:
    digest = hashlib.sha256()
    plan = pair.support
    digest.update(json.dumps([plan.source_ids, plan.target_ids, pair.source.features]).encode())
    for tensor in (
        plan.source,
        plan.target,
        plan.mass,
        pair.source.expression,
        pair.target.expression,
    ):
        digest.update(str((tensor.shape, tensor.dtype)).encode())
        for chunk in tensor.detach().split(1024):
            digest.update(chunk.cpu().contiguous().numpy().view(np.uint8))
    return digest.hexdigest()


def endpoint_context(
    pair: PopulationPair, scales: np.ndarray, *, components: int, sketch: int, seed: int
) -> Context:
    """Construct separate mass-weighted randomized endpoint PCA scores in edge order."""
    if (
        scales.shape != (len(pair.source.features),)
        or not np.isfinite(scales).all()
        or (scales <= 0).any()
        or type(components) is not int
        or type(sketch) is not int
        or not 0 < components <= sketch
    ):
        raise ValueError("invalid scales or projection dimensions")
    rng = np.random.default_rng(seed)
    w = pair.support.mass.numpy()
    parts = []
    for pop, index in ((pair.source, pair.support.source), (pair.target, pair.support.target)):
        ids, inverse = np.unique(index.numpy(), return_inverse=True)
        x = pop.expression[ids].detach().cpu().double().numpy() / scales
        mass = np.bincount(inverse, weights=w)
        x -= mass @ x
        y = x * np.sqrt(mass[:, None])
        omega = rng.normal(size=(x.shape[1], min(sketch, *y.shape)))
        u, _ = np.linalg.qr(y @ omega)
        u, _ = np.linalg.qr(y @ (y.T @ u))
        _, _, vt = np.linalg.svd(u.T @ y, full_matrices=False)
        z = (x @ vt[:components].T)[inverse]
        z -= w @ z
        z = np.clip(z / np.maximum(np.sqrt(w @ (z * z)), 1e-12), -4, 4)
        z -= w @ z
        parts.append(np.pad(z, ((0, 0), (0, components - z.shape[1]))))
    return Context(
        np.ascontiguousarray(np.column_stack(parts)),
        scales.copy(),
        components,
        sketch,
        seed,
        pair.source.features,
        _binding(pair),
    )


@dataclass(frozen=True)
class Panel:
    """Sampled edge ordinals, endpoint observation labels and ordered target matrices."""

    edges: np.ndarray
    labels: tuple[np.ndarray, np.ndarray]
    references: tuple[np.ndarray, np.ndarray]
    mask: np.ndarray
    features: tuple[str, ...]
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]


@dataclass(frozen=True)
class Settings:
    grid: np.ndarray
    refined: np.ndarray
    weights: np.ndarray
    guards: Guards
    updates: int
    steps: tuple[float, ...]
    gradient_stop: float
    norm_floor: float
    median_fraction: float

    def __post_init__(self):
        if (
            type(self.updates) is not int
            or self.updates < 1
            or not self.steps
            or any(
                not np.isfinite(x) or x <= 0
                for x in (*self.steps, self.gradient_stop, self.norm_floor)
            )
            or not np.isfinite(self.median_fraction)
            or self.median_fraction < 0
            or any(
                g.ndim != 1 or len(g) < 3 or g[0] != 0 or g[-1] != 1 or not (np.diff(g) > 0).all()
                for g in (self.grid, self.refined)
            )
            or len(self.refined) <= len(self.grid)
            or not np.isin(self.grid, self.refined).all()
        ):
            raise ValueError("invalid grids or update settings")


class DependenceProblem:
    """Fixed endpoint design, assignments and target. Evaluate one feature design at a time."""

    def __init__(
        self,
        pair: PopulationPair,
        context: Context,
        xi: np.ndarray,
        noise: np.ndarray,
        panel: Panel,
        kernels: FittingKernels,
        *,
        cache_designs: bool = False,
    ):
        self._cache = {} if cache_designs else None
        self.pair = pair
        self.context = context
        self.panel = panel
        self.kernels = kernels
        self.xi = xi
        self.noise = noise
        support = pair.support
        n, g = len(support.mass), len(pair.source.features)
        ix = panel.edges
        if (
            context.features != pair.source.features
            or panel.features != context.features
            or panel.source_ids != support.source_ids
            or panel.target_ids != support.target_ids
            or context.scales.shape != (g,)
            or not np.all(np.isfinite(context.scales) & (context.scales > 0))
            or context.binding != _binding(pair)
            or context.scores.shape != (n, 2 * context.components)
            or not np.isfinite(context.scores).all()
            or xi.shape != (n, g)
            or noise.shape != xi.shape
            or xi.dtype != np.float64
            or noise.dtype != np.float64
            or ix.ndim != 1
            or ix.dtype.kind not in "iu"
            or not ix.size
            or (ix < 0).any()
            or (ix >= n).any()
            or len(panel.labels) != 2
            or any(
                labels.shape != (len(ids),)
                for labels, ids in zip(
                    panel.labels, (support.source_ids, support.target_ids), strict=True
                )
            )
        ):
            raise ValueError("incompatible context, panel or assignment axes")
        self.labels = (
            panel.labels[0][support.source.numpy()[ix]],
            panel.labels[1][support.target.numpy()[ix]],
        )
        self.shape = (g, 36 + context.scores.shape[1], 2)

    def column(self, j: int, theta: np.ndarray) -> tuple[FeaturePath, np.ndarray]:
        """Prepare one feature across all time nodes without retaining a feature-by-edge basis cube."""
        if self._cache is not None and j in self._cache:
            path, design = self._cache[j]
            return replace(path, modes=design @ theta), design
        name = self.context.features[j]
        path = self.pair.prepare(
            "expression_anchored_copula",
            name,
            self.xi[:, j],
            self.noise[:, j],
            scale=self.context.scales[j],
        )
        design = np.column_stack((rank_basis(*path.midranks, path.weights), self.context.scores))
        if self._cache is not None:
            self._cache[j] = (path, design)
        return replace(path, modes=design @ theta), design

    def generate(self, theta: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return standardized expression and assigned ranks, time by draw by feature."""
        if (
            theta.shape != self.shape
            or theta.dtype != np.float64
            or not np.isfinite(theta).all()
            or grid.ndim != 1
            or not grid.size
        ):
            raise ValueError("invalid fitted axes")
        q = np.empty((len(grid), len(self.panel.edges), len(theta)))
        u = np.empty_like(q)
        for j, row in enumerate(theta):
            path, _ = self.column(j, row)
            for k, t in enumerate(grid):
                rank = path.ranks(t, self.kernels.cdf, edges=self.panel.edges)
                u[k, :, j] = rank
                q[k, :, j] = path.prescribed(t, rank) / self.context.scales[j]
        if not np.isfinite(q).all() or q.min() < -1e-9:
            raise ArithmeticError("invalid generated panel")
        return q, u

    def reverse(
        self, theta: np.ndarray, grid: np.ndarray, ranks: np.ndarray, gradient: np.ndarray
    ) -> np.ndarray:
        """Pull standardized panel adjoints through quantiles, full CDF and both time modes."""
        if (
            theta.shape != self.shape
            or theta.dtype != np.float64
            or ranks.shape != (len(grid), len(self.panel.edges), len(theta))
            or gradient.shape != ranks.shape
            or not np.isfinite(gradient).all()
            or not np.all((ranks >= 0) & (ranks <= 1))
        ):
            raise ValueError("invalid reverse pass inputs")
        out = np.zeros_like(theta)
        ix = self.panel.edges
        for j, row in enumerate(theta):
            path, design = self.column(j, row)
            for k, t in enumerate(grid):
                if t not in (0, 1):
                    out[j] += self.column_gradient(
                        path, design, j, t, ix, ranks[k, :, j], gradient[k, :, j]
                    )
        return out

    def column_gradient(
        self,
        path: FeaturePath,
        design: np.ndarray,
        j: int,
        t: float,
        ix: np.ndarray,
        u: np.ndarray,
        gradient: np.ndarray,
    ) -> np.ndarray:
        """Pull one standardized feature's sampled adjoints through both translation modes."""
        f, h = path.quantiles
        s = 0.16 * t * t * (1 - t) * (1 - t)
        a, b, x = path._coordinates(t, s, True)
        p = (1 - t) * path.zero[0] + t * path.zero[1]
        keep = u > p
        du = np.zeros_like(u)
        v = (u[keep] - p) / (1 - p)
        du[keep] = ((1 - t) * f(v, 1) + t * h(v, 1)) / ((1 - p) * self.context.scales[j])
        adj = self.kernels.translate(a, b, path.weights, s, x[ix], ix, gradient * du)
        return np.outer(design.T @ adj, t * (1 - t) * np.array([1.0, 2 * t - 1]))

    def objective(self, q: np.ndarray, grid: np.ndarray, settings: Settings) -> Objective:
        """Bind the grid-specific baseline and supplied statistical targets."""
        return Objective(
            q,
            grid,
            self.labels,
            self.panel.references,
            self.panel.mask,
            settings.weights,
            settings.guards,
        )


@dataclass(frozen=True)
class DependenceFit:
    selected: tuple[FittedFeature, ...]
    candidate: np.ndarray
    context: Context
    settings: Settings
    history: list[dict]
    refinement: tuple[dict, dict]
    accepted: bool
    velocity_errors: tuple[float, float] | None
    checks: "VelocityChecks"
    panel: Panel


def fit_dependence(
    problem: DependenceProblem, settings: Settings, checks: "VelocityChecks"
) -> DependenceFit:
    """First admissible descent per update, followed by nested refinement and velocity gates."""
    theta = np.zeros(problem.shape)
    grid = settings.grid
    baseline, ranks = problem.generate(theta, grid)
    obj = problem.objective(baseline, grid, settings)
    for k, endpoint, index in (
        (0, problem.pair.source, problem.pair.support.source),
        (-1, problem.pair.target, problem.pair.support.target),
    ):
        observed = (
            endpoint.expression[index[problem.panel.edges.astype(np.int64)]]
            .detach()
            .cpu()
            .double()
            .numpy()
        )
        if np.max(abs(baseline[k] - observed / problem.context.scales)) > 1e-7:
            raise ArithmeticError("scaled panel endpoint mismatch")
    current = baseline
    row, _ = obj.evaluate(current)
    history = [dict(update=0, **row)]
    accepted = False
    guards = settings.guards
    for update in range(1, settings.updates + 1):
        _, grad = obj.evaluate(current, gradient=True)
        g = problem.reverse(theta, grid, ranks, grad)
        del grad
        if not np.isfinite(g).all():
            raise ArithmeticError("invalid dependence gradient")
        if np.linalg.norm(g) < settings.gradient_stop:
            break
        norm = np.sqrt(np.sum(g * g, axis=(1, 2), keepdims=True))
        direction = -g / np.maximum(
            norm, max(settings.norm_floor, np.median(norm) * settings.median_fraction)
        )
        for step in settings.steps:
            trial = theta + step * direction
            q, u = problem.generate(trial, grid)
            score, _ = obj.evaluate(q)
            ok = bool(
                score["guard"]
                and score["objective"] < row["objective"] - guards.minimum_drop
                and score["dependence"] < row["dependence"]
            )
            history.append(dict(update=update, step=step, accepted=ok, **score))
            if ok:
                accepted = True
                theta, current, ranks, row = trial, q, u, score
                break
        else:
            break
    fine = settings.refined
    old = np.isin(fine, grid)

    def refine(coarse, coeff):
        result = np.empty((len(fine), *coarse.shape[1:]))
        result[old] = coarse
        result[~old] = problem.generate(coeff, fine[~old])[0]
        return result

    base = refine(baseline, np.zeros_like(theta))
    target = problem.objective(base, fine, settings)
    before, _ = target.evaluate(base)
    after, _ = target.evaluate(refine(current, theta)) if accepted else (before, None)
    errors = checks.evaluate(problem, theta) if accepted else None
    passed = bool(
        accepted
        and after["guard"]
        and after["dependence_ratio"] < 1 - guards.refined_drop
        and after["motion_ratio"] <= guards.motion_ratio
        and after["objective"] < before["objective"]
        and errors[0] <= checks.velocity_limit
        and errors[1] <= checks.cdf_limit
    )
    ctx = problem.context
    selected = tuple(
        FittedFeature(
            "dependence_regularized_copula",
            name,
            problem.pair.fingerprint(name, scale=ctx.scales[j], context=ctx.scores),
            theta[j].copy() if passed else np.zeros_like(theta[j]),
            assignment_digest(problem.xi[:, j], problem.noise[:, j]),
        )
        for j, name in enumerate(ctx.features)
    )
    return DependenceFit(
        selected,
        theta,
        ctx,
        settings,
        history,
        (before, after),
        passed,
        errors,
        checks,
        problem.panel,
    )


def _direct(x, a, b, da, db, w, s, ds):
    # Independent exact quadrature over each triangular-noise half; stable use of x-a.
    width = b - a
    if s == 0:
        return float(w @ np.clip((x - a) / width, 0, 1)), np.nan, np.nan
    cdf = rho = flux = 0.0
    for sign in (-1, 1):
        zl, zr = (-1.0, 0.0) if sign == -1 else (0.0, 1.0)
        lower = np.maximum((x - b) / s, zl)
        r = np.minimum((x - a) / s, zr)
        length = np.maximum(r - lower, 0.0)
        L = np.clip((x - b) / s, zl, zr)
        cdf += w @ ((L - zl) - sign * (L - zl) * (L + zl) / 2)
        for n in (0.2113248654051871, 0.7886751345948129):
            z = np.where(length > 0, lower + length * n, 0.0)
            f = np.clip(((x - a) - s * z) / width, 0, 1)
            mass = w * length / 2 * (1 - sign * z)
            cdf += mass @ f
            den = mass / width
            rho += den.sum()
            flux += den @ (da + f * (db - da) + ds * z)
    return float(cdf), float(rho), float(flux)


def _fields(path, t):
    s = 0.16 * t * t * (1 - t) * (1 - t)
    ds = 0.32 * t * (1 - t) * (1 - 2 * t)
    a, b, x = path._coordinates(t, s, True)
    lower, r, h, k = path.bounds
    shift = (1 - 2 * t) * path.modes[:, 0] + (
        (1 - 2 * t) * (2 * t - 1) + 2 * t * (1 - t)
    ) * path.modes[:, 1]
    da, db = h - lower + shift, k - r + shift
    return x, (a, b, da, db, path.weights, s, ds), da + path.xi * (db - da) + ds * path.noise


@dataclass(frozen=True)
class VelocityChecks:
    """Explicit feature-specific edge probes, time nodes and finite-difference criteria."""

    probes: dict[str, np.ndarray]
    times: tuple[float, ...]
    steps: tuple[float, ...]
    early_stop: float
    velocity_limit: float
    cdf_limit: float

    def evaluate(self, problem: DependenceProblem, theta: np.ndarray) -> tuple[float, float]:
        if (
            not self.probes
            or not self.times
            or not self.steps
            or any(not 0 < h < min(t, 1 - t) for h in self.steps for t in self.times)
            or any(
                not np.isfinite(v) or v < 0
                for v in (self.early_stop, self.velocity_limit, self.cdf_limit)
            )
        ):
            raise ValueError("invalid velocity gate")
        worst = discrepancy = 0.0
        for feature, ix in self.probes.items():
            if not ix.size:
                raise ValueError("empty probe")
            j = problem.context.features.index(feature)
            scale = problem.context.scales[j]
            for coefficients in (np.zeros_like(theta[j]), theta[j]):
                path, _ = problem.column(j, coefficients)
                f, g = path.quantiles
                p0, p1 = path.zero
                for t in self.times:
                    ranks = path.ranks(t, problem.kernels.cdf, edges=ix)
                    x, args, dx = _fields(path, t)
                    p = (1 - t) * p0 + t * p1
                    for i, u in zip(ix, ranks, strict=True):
                        c, rho, flux = _direct(x[i], *args)
                        discrepancy = max(discrepancy, abs(c - u))
                        velocity = 0.0
                        if u > p:
                            v = (u - p) / (1 - p)
                            dv = (rho * dx[i] - flux + (v - 1) * (p1 - p0)) / (1 - p)
                            velocity = (
                                g(v) - f(v) + ((1 - t) * f(v, 1) + t * g(v, 1)) * dv
                            ) / scale
                        best = np.inf
                        for step in self.steps:
                            values = []
                            for tt in (t - step, t + step):
                                query, fields, _ = _fields(path, tt)
                                rank = _direct(query[i], *fields)[0]
                                if not -1e-7 <= rank <= 1 + 1e-7:
                                    raise ArithmeticError("invalid direct CDF")
                                values.append(
                                    path.prescribed(tt, np.array([np.clip(rank, 0, 1)]))[0] / scale
                                )
                            fd = (values[1] - values[0]) / (2 * step)
                            best = min(best, abs(velocity - fd) / max(1.0, abs(velocity), abs(fd)))
                            if best < self.early_stop:
                                break
                        worst = max(worst, best)
        return worst, discrepancy
