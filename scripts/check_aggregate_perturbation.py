"""Bounded replay of previously saved common-contributor responses and diagnostic scalars."""

import argparse
import csv
import json
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from axolotl.molecular.population import MolecularPopulation
from axolotl.optimal_transport import ConditionalTransport, DenseCoupling, ExactOT
from axolotl.perturbation_evaluation.aggregate import (
    AggregateResponse,
    aggregate_response,
    evaluate_aggregate,
)
from axolotl.replay import verified_member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "reports", "assets", "inference"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--emit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    catalog = json.loads((Path(__file__).resolve().parents[1] / "replay/bundles.json").read_text())
    member = partial(verified_member, args.results, catalog)
    parent = "ipf-encoder-consistent-populations-20261207-01"
    follow = "ipf-molecular-optimization-transport-recovery-20261207-01"
    with (
        np.load(member(parent, "inputs.npz")) as data,
        np.load(member(parent, "pairs.npz")) as pairs,
    ):
        genes = tuple(data["genes"])
        names = data["names"].tolist()
        doses = data["doses"]
        signs = torch.from_numpy(data["signs"]).double()
        ids = tuple(data["cell_ids"][pairs["1"][0]])
        healthy = tuple(data["cell_ids"][data["reference"][0]])
    with np.load(member(follow, "transport_panel1_rbf_1.npz")) as saved:
        source = MolecularPopulation(
            torch.from_numpy(saved["q"][:, 4]), torch.from_numpy(saved["z"][:, 4]), ids, genes
        )
        target = MolecularPopulation(
            torch.from_numpy(saved["healthy_q"]),
            torch.from_numpy(saved["healthy_z"]),
            healthy,
            genes,
        )
        plans = torch.from_numpy(saved["plan"][4])
        radius = float(saved["healthy_region_radius"])
    if args.emit:
        from check_historical_encoding import historical_encoder

        from axolotl.adapters.historical_unagi import released_latent

        encoder = partial(released_latent, historical_encoder(args.reports, args.assets))
        with np.load(member(follow, "values_panel1_rbf_1.npz")) as archive:
            expected = archive["geometric"][:, :, :, 4]
        changes = []
        vectors = []
        for j, dose in enumerate(doses):
            for i, sign in enumerate(signs):
                response = aggregate_response(
                    source, encoder, genes=genes, signature=sign, strength=dose
                )
                np.testing.assert_allclose(
                    response.latent.numpy(), expected[j, i], atol=1e-10, rtol=0
                )
                changes.append(response.molecular.numpy())
                vectors.append(response.latent.numpy())
        np.savez(args.emit, dq=changes, dz=vectors)
        return
    with TemporaryDirectory() as tmp:
        file = Path(tmp) / "responses.npz"
        subprocess.run(
            [str(args.inference), "-B", __file__, *sys.argv[1:], "--emit", str(file)], check=True
        )
        with np.load(file) as response:
            dq, dz = map(torch.from_numpy, (response["dq"], response["dz"]))
    with member(follow, "interventions.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["tag"] == "panel1_rbf_1" and r["k"] == "4"]
    largest = 0.0
    for row in rows:
        i = names.index(row["signature"]) + len(names) * doses.tolist().index(
            float(row["strength"])
        )
        law = ConditionalTransport(
            source,
            target,
            DenseCoupling(
                plans[("balanced", "fixed", "entropy", "nearest").index(row["law"])],
                mass_tolerance=1e-8,
            ),
        )
        out = evaluate_aggregate(
            law,
            AggregateResponse(source, dq[i], dz[i]),
            radius=radius,
            rematch_solver=ExactOT(100000, 1e-8, 1),
            coverage_tolerance=1e-12,
        )
        measures = {k: out[k].mean() for k in ("projection", "closure", "fraction_closed")}
        largest = max(
            largest,
            *[
                abs(float(val) - float(row[k]))
                for k, val in dict(
                    measures,
                    coverage=out["coverage"],
                    pre_inside=out["inside_before"].sum(),
                    new_inside=out["new_inside"].sum(),
                    lost=out["lost"].sum(),
                    paired_cost_gain=out["paired_cost_gain"],
                    refit_balanced_gain=out["rematched_balanced_gain"],
                    residual_norm=out["molecular_residual"].norm(dim=1).mean(),
                ).items()
            ],
        )
    if len(rows) != len(names) * len(doses) * 4 or not np.isfinite(largest) or largest > 1e-10:
        raise ValueError(f"aggregate replay failed: {len(rows)} conditions, error {largest}")
    print(f"{len(rows)} conditions; maximum scalar discrepancy {largest:.12g}")


if __name__ == "__main__":
    main()
