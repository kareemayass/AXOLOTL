"""Identity-bound preparation from observed populations and ordered transport edges."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ..optimal_transport.support import CouplingSupport
from ..population import ExpressionPopulation
from .forward import FeaturePath, _prepare


@dataclass(frozen=True)
class FittedFeature:
    """Coefficients and the input fingerprint recorded when fitting this feature."""

    method: str
    feature: str
    fingerprint: str
    coefficients: np.ndarray
    assignment_digest: str | None = None


def assignment_digest(xi: np.ndarray, noise: np.ndarray) -> str:
    """Fingerprint the ordered float64 uniform and triangular feature vectors."""
    if (
        xi.ndim != 1
        or not xi.size
        or xi.shape != noise.shape
        or xi.dtype != np.float64
        or noise.dtype != np.float64
    ):
        raise ValueError("expected aligned float64 auxiliary vectors")
    digest = hashlib.sha256()
    for vector in (xi, noise):
        digest.update(np.ascontiguousarray(vector).view(np.uint8))
    return digest.hexdigest()


@dataclass(frozen=True)
class PopulationPair:
    """Validated observation axes and full transport support shared across features."""

    source: ExpressionPopulation
    target: ExpressionPopulation
    support: CouplingSupport
    mass_tolerance: float

    def __post_init__(self) -> None:
        self.support.validate_populations(
            self.source, self.target, mass_tolerance=self.mass_tolerance
        )

    def _columns(self, feature: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.source.features.index(feature)
        return tuple(
            pop.expression[idx, j].detach().cpu().double().numpy()
            for pop, idx in ((self.source, self.support.source), (self.target, self.support.target))
        )

    def fingerprint(
        self, feature: str, *, scale: float | None = None, context: np.ndarray | None = None
    ) -> str:
        """Bind ordered plan, feature axes, feature values, scale and ordered context columns."""
        return self._digest(feature, self._columns(feature), scale, context)

    def _digest(
        self,
        feature: str,
        columns: tuple[np.ndarray, np.ndarray],
        scale: float | None,
        context: np.ndarray | None,
    ) -> str:
        plan = self.support
        digest = hashlib.sha256(
            json.dumps(
                [
                    plan.source_ids,
                    plan.target_ids,
                    self.source.features,
                    feature,
                    None if scale is None else float(scale),
                ]
            ).encode()
        )
        arrays = [
            plan.source.numpy(),
            plan.target.numpy(),
            plan.mass.numpy(),
            *columns,
        ]
        if context is not None:
            arrays.append(context)
        for array in arrays:
            digest.update(str((array.dtype.str, array.shape)).encode())
            digest.update(np.ascontiguousarray(array).view(np.uint8))
        return digest.hexdigest()

    def prepare(
        self,
        method: str,
        feature: str,
        xi: np.ndarray,
        noise: np.ndarray,
        *,
        scale: float | None = None,
        context: np.ndarray | None = None,
        fitted: FittedFeature | None = None,
        allow_new_assignments: bool = False,
    ) -> FeaturePath:
        """Prepare one named feature with edge-aligned assignments and optional fitted state."""
        if method not in (
            "rank_copula",
            "rank_energy_copula",
            "expression_anchored_copula",
            "dependence_regularized_copula",
        ):
            raise ValueError("unknown construction")
        anchored = method in ("expression_anchored_copula", "dependence_regularized_copula")
        if anchored != (scale is not None) or (method == "dependence_regularized_copula") != (
            context is not None
        ):
            raise ValueError("incompatible feature scale or context")
        if (method in ("rank_energy_copula", "dependence_regularized_copula")) != (
            fitted is not None
        ):
            raise ValueError("incompatible fitted state")
        columns = self._columns(feature)
        if context is not None and (
            context.dtype != np.float64 or context.ndim != 2 or not context.shape[1]
        ):
            raise ValueError("expected float64 edge-by-context matrix")
        if fitted is not None and (
            fitted.method != method
            or fitted.feature != feature
            or fitted.coefficients.dtype != np.float64
            or fitted.fingerprint != self._digest(feature, columns, scale, context)
        ):
            raise ValueError("incompatible fitted feature or plan")
        if method == "dependence_regularized_copula":
            if fitted.assignment_digest is None:
                raise ValueError("missing original dependence assignments fingerprint")
            if (
                fitted.assignment_digest != assignment_digest(xi, noise)
                and allow_new_assignments is not True
            ):
                raise ValueError("changed dependence assignments require explicit opt-in")
        return _prepare(
            *columns,
            self.support.mass.numpy(),
            xi.copy(),
            noise.copy(),
            scale=scale,
            context=context,
            theta=None if fitted is None else fitted.coefficients,
        )
