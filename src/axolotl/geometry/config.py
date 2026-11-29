"""Explicit configuration for isotropic RBF fitting."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RBFConfig:
    """Fit settings with an optional training-objective stopping rule.

    A single seed initializes independent scikit-learn and PyTorch RNGs.
    A patience of None runs all epochs. The initialization and clamp
    defaults match the released RBF implementation.
    """

    n_centroids: int
    kappa: float
    epsilon: float
    learning_rate: float
    max_epochs: int
    batch_size: int
    seed: int
    weight_init_upper: float = 1.0
    min_weight: float = 1e-4
    patience: int | None = None
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        for name in ("n_centroids", "max_epochs", "batch_size", "patience"):
            value = getattr(self, name)
            if name == "patience" and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("kappa", "epsilon", "learning_rate", "weight_init_upper"):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("min_weight", "min_delta"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
