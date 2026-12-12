"""Tiny CPU fits on synthetic data. The settings illustrate software behavior only."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.copulas.dependence import (
    DependenceProblem,
    Panel,
    Settings,
    VelocityChecks,
    endpoint_context,
    fit_dependence,
)
from axolotl.copulas.native import FittingKernels, build
from axolotl.copulas.objective import Guards, endpoint_correlation
from axolotl.copulas.population import PopulationPair
from axolotl.copulas.rank_energy import fit_rank
from axolotl.copulas.verification import verify_rank_energy
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation


def main() -> None:
    rng = np.random.default_rng(31)
    features = ("x", "y", "z")
    # A fixed synthetic joint law defines both endpoint marginals.
    joint = rng.random((4, 5))
    joint[joint < 0.35] = 0
    joint /= joint.sum()

    def population(weights: np.ndarray, prefix: str) -> ExpressionPopulation:
        values = rng.random((len(weights), len(features)))
        values[0, 0] = 0
        ids = tuple(f"{prefix}{i}" for i in range(len(weights)))
        return ExpressionPopulation(
            torch.from_numpy(values), ids, features, torch.from_numpy(weights)
        )

    a, b = population(joint.sum(1), "a"), population(joint.sum(0), "b")
    support = CouplingSupport.from_coupling(coo_matrix(joint), a.observations, b.observations)
    pair = PopulationPair(a, b, support, mass_tolerance=1e-12)
    shape = (len(support.mass), len(features))
    xi = rng.random(shape)
    noise = rng.random(shape) - rng.random(shape)

    with TemporaryDirectory() as folder:
        lib = Path(folder) / "fit.so"
        build(lib, fitting=True)
        kernels = FittingKernels(lib)
        rank = []
        for j, name in enumerate(features):
            fit = fit_rank(
                pair,
                name,
                xi[:, j],
                noise[:, j],
                kernels,
                updates=2,
                strata=8,
                step=0.001,
                seed=71 + j,
                save=(0, 1),
            )
            path = pair.prepare(
                "rank_energy_copula", name, xi[:, j], noise[:, j], fitted=fit.fitted
            )
            rank.append(path)
            # Paired independent quadrature, separate from optimization.
            check = verify_rank_energy(path, kernels, seed=81 + j, strata=8, repetitions=3)
            print(
                name, "mean energy reduction", check.reductions.mean(), "SE", check.standard_error
            )

        # Synthetic groups define within-group endpoint correlation targets.
        scale = np.ones(len(features))
        context = endpoint_context(pair, scale, components=2, sketch=4, seed=23)
        labels = (np.arange(4) % 2, np.arange(5) % 2)
        targets = tuple(
            endpoint_correlation(p.expression.numpy(), p.weights.numpy(), groups)
            for p, groups in zip((a, b), labels, strict=True)
        )
        # Panel rows count equally, including two extra occurrences of edge zero.
        panel = Panel(
            np.r_[np.arange(len(xi)), 0, 0],
            labels,
            targets,
            np.ones((3, 3), bool),
            features,
            a.observations,
            b.observations,
        )
        problem = DependenceProblem(pair, context, xi, noise, panel, kernels)
        settings = Settings(
            grid=np.linspace(0, 1, 5),
            refined=np.linspace(0, 1, 9),
            weights=np.array([0.1, 0.1, 1.0]),  # motion, excursion, dependence
            guards=Guards(
                trace_min=0.95,
                trace_max=1.05,
                variance_l1=0.1,
                rms_ratio=1.05,
                motion_ratio=1.05,
                minimum_drop=1e-8,
                refined_drop=1e-6,
            ),
            updates=1,
            steps=(0.00008,),
            gradient_stop=1e-12,
            norm_floor=1e-14,
            median_fraction=0.1,
        )
        probes = VelocityChecks(
            {"y": np.array([0, 1])},
            times=(0.31, 0.68),
            steps=(1e-6, 1e-7),
            early_stop=0.001,
            velocity_limit=0.02,
            cdf_limit=2e-6,
        )
        result = fit_dependence(problem, settings, probes)
        print("Dependence update accepted:", result.accepted)
        # Selection returns the uncorrected state if the candidate fails its gates.
        dependent = [
            pair.prepare(
                "dependence_regularized_copula",
                name,
                xi[:, j],
                noise[:, j],
                scale=scale[j],
                context=context.scores,
                fitted=result.selected[j],
            )
            for j, name in enumerate(features)
        ]
        for t in (0.37, 0.82):
            for method, paths in (
                ("rank_energy_copula", rank),
                ("dependence_regularized_copula", dependent),
            ):
                q = np.column_stack([path.evaluate(t, kernels.cdf) for path in paths])
                print(t, method, "weighted means", support.mass.numpy() @ q)


if __name__ == "__main__":
    main()
