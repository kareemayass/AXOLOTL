"""Compare straight and rank-based paths on a synthetic weighted transport plan."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from axolotl.auxiliary import sample_auxiliaries
from axolotl.copulas.native import build, native_cdf
from axolotl.copulas.population import PopulationPair
from axolotl.optimal_transport import ExactOT, global_coupling
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.paths.energy import straight_state
from axolotl.population import ExpressionPopulation


def main() -> None:
    features = ("gene-a", "gene-b")
    source = ExpressionPopulation(
        torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64),
        ("a", "b"),
        features,
        torch.tensor([0.4, 0.6], dtype=torch.float64),
    )
    target = ExpressionPopulation(
        torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 4.0]], dtype=torch.float64),
        ("c", "d", "e"),
        features,
        torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64),
    )

    plan = global_coupling(
        source.expression,
        target.expression,
        solver=ExactOT(max_iterations=100, marginal_tolerance=1e-12, num_threads=1),
        source_weights=source.weights,
        target_weights=target.weights,
    )
    support = CouplingSupport(
        source.observations, target.observations, plan.rows, plan.columns, plan.probabilities
    )
    pair = PopulationPair(source, target, support, mass_tolerance=1e-12)
    a, b = source.expression[support.source], target.expression[support.target]
    w = support.mass

    # Draw once per feature and edge. The same assignments persist across time.
    uniform, triangular = np.random.default_rng(13), np.random.default_rng(14)
    paths = []
    for feature in features:
        xi, noise = sample_auxiliaries(len(w), uniform, triangular)
        paths.append(pair.prepare("rank_copula", feature, xi, noise))

    with TemporaryDirectory() as folder:
        lib = Path(folder) / "cdf.so"
        build(lib)
        cdf = native_cdf(lib)
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            line, _ = straight_state(torch.full_like(w, t), a, b)
            rank = np.column_stack([path.evaluate(t, cdf) for path in paths])
            if t in (0.0, 1.0):
                np.testing.assert_allclose(rank, line.numpy(), atol=1e-12, rtol=0)
            print(
                f"t={t:g} weighted means: straight {w.numpy() @ line.numpy()}, rank {w.numpy() @ rank}"
            )


if __name__ == "__main__":
    main()
