"""Compare completed private panel-1 workflow products with their verified frozen controls."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path

import numpy as np

from axolotl.replay import verified_member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "landscape", "evaluate", "recovery"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    catalog = json.loads((Path(__file__).resolve().parents[1] / "replay/bundles.json").read_text())
    member = partial(
        verified_member,
        args.results,
        catalog,
        "ipf-molecular-optimization-transport-recovery-20261207-01",
    )
    errors = {}

    def compare(name, a, b):
        if a.shape != b.shape:
            raise ValueError(f"{name}: shape mismatch")
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)
        errors[name] = max(errors.get(name, 0), float(np.max(abs(a - b))))

    for folder, label, archive in (
        (args.landscape, "landscape", "panel1_rbf_1"),
        (args.recovery, "recovery", "recovery4_modal_rbf"),
    ):
        with (
            np.load(folder / "path.npz") as actual,
            np.load(member("values_" + archive + ".npz")) as saved,
        ):
            for key in ("q", "z", "times"):
                compare(label + " " + key, actual[key], saved["time" if key == "times" else key])
            # Read compressed response arrays once per construction.
            original = saved["geometric"]
            for k in range(actual["q"].shape[1]):
                with np.load(folder / f"response-{k}.npz") as r:
                    for j in range(len(actual["strengths"])):
                        for i in range(len(actual["names"])):
                            compare(label + " dz", r[f"d{j}_s{i}_dz"], original[j, i, :, k])
    with np.load(member("transport_panel1_rbf_1.npz")) as saved:
        plans = saved["plan"]
        for k, frame in enumerate(plans):
            with np.load(args.evaluate / f"position-{k}.npz") as actual:
                for i, law in enumerate(("balanced", "fixed", "entropy", "nearest")):
                    compare(
                        "law mass",
                        actual["conditional_" + law] * actual[law + "_mass"][:, None],
                        frame[i],
                    )
    with (
        np.load(args.recovery / "profiles.npz") as actual,
        member("recovery_profiles.csv").open() as f,
    ):
        profiles = actual["profiles"]
        names = actual["programmes"].tolist()
        count = 0
        for r in csv.DictReader(f):
            if r["source"] == "recovery4_modal" and r["path"] == "rbf":
                a = profiles[
                    names.index(r["programme"]), int(r["pair"]), int(r["progress_eighths"])
                ]
                compare("programme profile", a, np.asarray(float(r["aggregate"])))
                count += 1
        if count != profiles.size:
            raise ValueError("incomplete profile comparison")
    with (
        np.load(
            verified_member(
                args.results,
                catalog,
                "ipf-encoder-consistent-populations-20261207-01",
                "inputs.npz",
            )
        ) as inputs,
        np.load(member("ids_recovery4_modal.npz")) as selected,
        np.load(args.recovery / "path.npz") as actual,
    ):
        for field, rows in (("source_ids", "a"), ("endpoint_ids", "healthy")):
            np.testing.assert_array_equal(actual[field], inputs["cell_ids"][selected[rows]])
    with (
        np.load(args.evaluate / "position-4.npz") as actual,
        member("interventions.csv").open() as stream,
    ):
        names = actual["names"].tolist()
        doses = actual["strengths"].tolist()
        count = 0
        for row in csv.DictReader(stream):
            if row["tag"] != "panel1_rbf_1" or row["k"] != "4":
                continue
            key = f"d{doses.index(float(row['strength']))}_s{names.index(row['signature'])}_"
            prefix = row["law"] + "_" + key
            weights = actual[row["law"] + "_mass"]
            for label in ("projection", "closure", "fraction_closed", "residual_norm"):
                compare(label, weights @ actual[prefix + label], np.asarray(float(row[label])))
            for label, column in (
                ("paired_cost_gain", prefix + "paired_cost_gain"),
                ("refit_balanced_gain", "balanced_" + key + "rematched_balanced_gain"),
                ("coverage", prefix + "coverage"),
            ):
                compare(label, actual[column], np.asarray(float(row[label])))
            count += 1
        if count != 4 * len(names) * len(doses):
            raise ValueError("incomplete intervention comparison")
    with (
        np.load(args.recovery / "response-4.npz") as actual,
        member("recovery_residuals.csv").open() as stream,
    ):
        count = 0
        for row in csv.DictReader(stream):
            if row["key"] != "recovery4_modal_rbf" or row["k"] != "4":
                continue
            goal = {"next_segment": "next", "endpoint": "endpoint"}[row["objective"]]
            prefix = f"d{doses.index(float(row['dose']))}_s{names.index(row['signature'])}_{goal}_"
            for label in ("before", "after"):
                compare(
                    "recovery residual " + label,
                    actual[prefix + label].mean(),
                    np.asarray(float(row[label])),
                )
            count += 1
        if count != 2 * len(names) * len(doses):
            raise ValueError("incomplete residual comparison")
    print(json.dumps(errors, indent=2))


if __name__ == "__main__":
    main()
