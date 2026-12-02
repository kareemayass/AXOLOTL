"""Model-independent balanced optimal transport."""

from .cost import squared_euclidean_cost
from .coupling import Coupling, DenseCoupling, SparseCoupling
from .solver import ExactOT, OTConvergenceError, OTSolver, SinkhornOT
from .strategy import global_coupling, minibatch_coupling

__all__ = [
    "Coupling",
    "DenseCoupling",
    "ExactOT",
    "OTConvergenceError",
    "OTSolver",
    "SinkhornOT",
    "SparseCoupling",
    "global_coupling",
    "minibatch_coupling",
    "squared_euclidean_cost",
]
