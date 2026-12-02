"""Conditional linear and learned interpolants over latent endpoint pairs."""

from .model import Interpolant, InterpolantConfig, LearnedInterpolant, LinearInterpolant
from .training import TrainingConfig, fit_interpolant

__all__ = [
    "Interpolant",
    "InterpolantConfig",
    "LearnedInterpolant",
    "LinearInterpolant",
    "TrainingConfig",
    "fit_interpolant",
]
