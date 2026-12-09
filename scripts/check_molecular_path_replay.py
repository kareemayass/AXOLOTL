"""Compare one archived optimization pilot and its progress grids with the extracted implementation."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from check_historical_encoding import historical_encoder

from axolotl.adapters.historical_unagi import released_latent
from axolotl.geometry import EuclideanGeometry, RBFGeometry
from axolotl.molecular.optimization import historical_optimize_path
from axolotl.molecular.paths import (
    historical_chord_measures,
    historical_chord_progress,
    reference_scale,
    sample_progress,
)
from axolotl.replay import verified_member
from axolotl.trajectory_evaluation import nearest_neighbours


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "reports", "assets"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    definitions = Path(__file__).resolve().parents[1] / "replay"
    config = json.loads((definitions / "molecular_pilot.json").read_text())
    member = partial(
        verified_member, args.results, json.loads((definitions / "bundles.json").read_text())
    )
    parent = config["population_bundle"]
    frozen = config["geometry_bundle"]
    follow = config["optimized_bundle"]
    torch.set_num_threads(config["threads"])
    encoder = partial(released_latent, historical_encoder(args.reports, args.assets))
    with np.load(member(frozen, "private/geometry.npz")) as geometry:
        state = {k: torch.from_numpy(v) for k, v in geometry.items()}
    state["_extra_state"] = json.loads(member(frozen, "results/geometry.json").read_text())[
        "metadata"
    ]
    geometry = RBFGeometry.from_state_dict(state).eval().requires_grad_(False)
    with (
        np.load(member(parent, "inputs.npz")) as inputs,
        np.load(member(parent, "pairs.npz")) as pairs,
    ):
        q = torch.from_numpy(inputs["q"])
        reference = inputs["reference"][2:].ravel()
        scale = reference_scale(q[reference])
        reference_z = encoder(q)[reference]
        a, b = pairs["0"]
        source, target = q[a], q[b]

    def solve(source, target, metric, budget):
        return historical_optimize_path(
            source,
            target,
            encoder,
            metric,
            nodes=config["optimization_nodes"],
            scale=scale,
            lower=torch.minimum(source, target),
            upper=torch.maximum(source, target),
            molecular_weight=config["comparison_weight"],
            budget=budget,
            tolerance=config["stationarity_tolerance"],
        ).molecular

    def compare(label, actual, expected):
        err = (actual.detach() - torch.from_numpy(expected)).abs().max().item()
        print(f"{label}: maximum absolute discrepancy {err:.12g}")
        if not np.isfinite(err) or err > 1e-10:
            raise ValueError(f"{label} differs from the archived path")

    knots = solve(source, target, geometry, config["pilot_updates"])
    with np.load(member(follow, "panel0_rbf_1.npz")) as expected:
        compare("molecular knots", knots, expected["q"])
        compare("encoded knots", encoder(knots), expected["z"])
    levels = torch.linspace(0, 1, config["progress_positions"], dtype=knots.dtype)
    samples = historical_chord_progress(
        knots, encoder, geometry, scale, grid_nodes=config["geometric_arc_nodes"], levels=levels
    )
    with np.load(member(follow, "values_panel0_rbf_1.npz")) as expected:
        compare("geometric times", samples.times, expected["time"])
        compare("geometric molecular states", samples.molecular, expected["q"])
        compare("geometric latent states", samples.latent, expected["z"])
    with member(follow, "support.csv").open() as table:
        expected = np.array(
            [float(row["d15"]) for row in csv.DictReader(table) if row["tag"] == "panel0_rbf_1"]
        )
    support = torch.stack(
        [
            nearest_neighbours(frame, reference_z, k=15).mean_distance.median()
            for frame in samples.latent.unbind(1)
        ]
    )
    compare("latent D15 support", support, expected)
    steps = historical_chord_measures(knots, encoder, geometry, scale).molecular_steps
    with np.load(member(follow, "mol_arc_panel0_rbf_1.npz")) as expected:
        compare(
            "molecular times",
            sample_progress(knots, encoder, steps=steps, levels=levels).times,
            expected["time"],
        )

    with np.load(member(follow, "panel0_eu_1.npz")) as expected:
        compare(
            "Euclidean control knots",
            solve(source, target, EuclideanGeometry(), config["pilot_updates"]),
            expected["q"],
        )
    # Reuse the archived middle-position source and assigned healthy identity.
    # No coupling or destination law is constructed during this check.
    with (
        np.load(member(follow, "ids_recovery4_modal.npz")) as ids,
        np.load(member(follow, "transport_panel1_rbf_1.npz")) as saved,
    ):
        start = torch.from_numpy(saved["q"][ids["sel"], 4])
        end = q[ids["healthy"]]
    with np.load(member(follow, "recovery4_modal.npz")) as expected:
        compare(
            "midpoint recovery knots",
            solve(start, end, geometry, config["recovery_updates"]),
            expected["q"],
        )


if __name__ == "__main__":
    main()
