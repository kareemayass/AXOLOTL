"""Read-only replay of the four archived healthy-reference laws on one molecular panel."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from axolotl.molecular.population import MolecularPopulation
from axolotl.optimal_transport import ExactOT, SinkhornOT, squared_euclidean_cost
from axolotl.optimal_transport.conditional import (
    ConditionalTransport,
    molecular_change,
    nearest_coupling,
)
from axolotl.replay import verified_member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    definitions = Path(__file__).resolve().parents[1] / "replay"
    cfg = json.loads((definitions / "conditional_transport.json").read_text())
    member = partial(
        verified_member, args.results, json.loads((definitions / "bundles.json").read_text())
    )
    torch.set_num_threads(1)
    with (
        np.load(member(cfg["population_bundle"], "inputs.npz")) as p,
        np.load(member(cfg["population_bundle"], "pairs.npz")) as pairs,
    ):
        a, b = pairs["1"]
        ids = tuple(p["cell_ids"][a])
        healthy = p["reference"][0]
        target_ids = tuple(p["cell_ids"][healthy])
        genes = tuple(p["genes"])
        first, last, healthy_q = p["q"][a], p["q"][b], p["q"][healthy]
    with np.load(member(cfg["bundle"], cfg["transport_archive"])) as archive:
        arrays = {
            k: torch.from_numpy(archive[k])
            for k in (
                "q",
                "z",
                "healthy_q",
                "healthy_z",
                "source_mass",
                "target_mass",
                "plan",
                "dz",
            )
        }
    with np.load(member(cfg["bundle"], cfg["molecular_archive"])) as archive:
        expected_q = torch.from_numpy(archive["dq"])
    q, z = arrays["q"], arrays["z"]
    np.testing.assert_array_equal(q[:, 0], first)
    np.testing.assert_array_equal(q[:, -1], last)
    np.testing.assert_array_equal(arrays["healthy_q"], healthy_q)
    reference = MolecularPopulation(arrays["healthy_q"], arrays["healthy_z"], target_ids, genes)
    worst = {}

    def check(name, actual, expected):
        err = (actual - expected).abs().max().item()
        worst[name] = max(worst.get(name, 0.0), err)
        torch.testing.assert_close(actual, expected, rtol=0, atol=cfg["absolute_replay_tolerance"])

    previous = []
    exact_solver = ExactOT(cfg["exact_max_iterations"], cfg["marginal_tolerance"], 1)
    for k in range(q.shape[1]):
        source = MolecularPopulation(q[:, k], z[:, k], ids, genes)
        cost = squared_euclidean_cost(source.z, reference.z)
        exact = ConditionalTransport(source, reference, exact_solver.solve(cost))
        if k == 0:
            initial = exact
        plan = exact.plan
        optimal = (cost[plan.rows, plan.columns] * plan.probabilities).sum().item()
        solver = SinkhornOT(
            cfg["entropy_fraction_of_optimal_cost"] * optimal,
            cfg["entropy_iterations"],
            cfg["entropy_stop"],
            cfg["marginal_tolerance"],
        )
        laws = [
            exact,
            initial.with_fixed_correspondence(source),
            ConditionalTransport(source, reference, solver.solve(cost)),
            ConditionalTransport(
                source,
                reference,
                nearest_coupling(
                    cost, arrays["source_mass"], mass_tolerance=cfg["marginal_tolerance"]
                ),
            ),
        ]
        for j, law in enumerate(laws):
            joint = torch.zeros_like(cost)
            for i in range(len(q)):
                positions, weights = law.destinations(i)
                joint[i, positions] = weights * law.source_mass[i]
            check("joint probability", joint, arrays["plan"][k, j])
            check("source mass", law.source_mass, arrays["source_mass"])
            if j < 3:
                check("balanced target mass", joint.sum(0), arrays["target_mass"])
            obj = law.objectives()
            check("latent displacement", obj.latent_displacement, arrays["dz"][k, j])
            check("molecular displacement", obj.molecular_displacement, expected_q[k, j])
            if k:
                change = molecular_change(previous[j], law)
                check("molecular change", change.total, expected_q[k, j] - expected_q[k - 1, j])
        previous = laws
    print(f"{len(q)} sources, {len(reference.q)} targets, {q.shape[1]} positions, four laws")
    for label, error in worst.items():
        print(f"{label}: maximum absolute discrepancy {error:.12g}")


if __name__ == "__main__":
    main()
