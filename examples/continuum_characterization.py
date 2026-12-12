"""Store and inspect a synthetic straight continuum on a nested time grid."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.characterization.dynamics import derivative, refinement
from axolotl.characterization.evaluation import compare
from axolotl.characterization.statistics import feature_statistics
from axolotl.continuum import Axes, Continuum, save
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.paths.interpolation import straight_batches
from axolotl.population import ExpressionPopulation


def main() -> None:
    features = ("gene-a", "gene-b")
    a = ExpressionPopulation(
        torch.tensor([[0.0, 2.0], [2.0, 1.0]], dtype=torch.float64),
        ("a", "b"),
        features,
        torch.tensor([0.25, 0.75], dtype=torch.float64),
    )
    b = ExpressionPopulation(
        torch.tensor([[1.0, 0.0], [3.0, 2.0]], dtype=torch.float64),
        ("c", "d"),
        features,
        torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    support = CouplingSupport.from_coupling(
        coo_matrix([[0.25, 0.0], [0.25, 0.5]]), a.observations, b.observations
    )
    grid = np.linspace(0, 1, 9)
    scale = np.array([2.0, 0.5])
    axes = Axes(support, features, grid, scale)
    # One small batch. Storage takes a time-by-edge matrix per feature.
    states = torch.cat(
        [
            q
            for _, q in straight_batches(
                support, a, b, torch.from_numpy(grid), batch_size=3, mass_tolerance=0.0
            )
        ]
    )
    with TemporaryDirectory() as folder:
        root = Path(folder) / "continuum"
        save(root, axes, ((name, states[:, :, j].numpy().T) for j, name in enumerate(features)))
        data = Continuum(root, expected=axes)
        subset = data.selection(coordinates="raw", rows=np.array([2, 0]), features=("gene-b",))
        print("Selected midpoint values", subset.read(data, 4).ravel())

        # Keep the complete weighted law for distributional comparisons.
        mid = data.state(4, coordinates="raw")
        start = data.state(0, coordinates="raw")
        w = data.axes.weights
        print("Midpoint variances", feature_statistics(mid, w)["variance"])
        scores, _ = compare(
            mid,
            start,
            features=features,
            reference_features=features,
            scale=scale,
            weights=(w, w),
            neighbours=None,
        )
        print("Energy distance to start", scores["energy"])

        selection = data.selection(coordinates="standardized")

        def read(i: int) -> np.ndarray:
            return selection.read(data, i)

        velocity, _ = derivative(grid, 4, read)
        # For a straight path the derivative must equal the standardized chord.
        np.testing.assert_allclose(velocity, read(8) - read(0), atol=1e-12, rtol=0)
        checks = refinement(grid, 4, read, endpoints=(read(0), read(8)), strides=(4, 2, 1))
        print("Midpoint velocities", velocity)
        print("Largest 5-to-9 knot velocity change", checks["delta_5_9"].max())


if __name__ == "__main__":
    main()
