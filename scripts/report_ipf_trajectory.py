"""Report a completed evaluation from the original IPF latent-space trajectory pilot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = {"ot_linear": "OT linear", "ot_cfm": "OT-CFM", "mfm": "MFM"}
COLORS = {"ot_linear": "#657089", "ot_cfm": "#146eac", "mfm": "#ba5624"}
GRADES = ("Healthy", "Mild", "Intermediate", "Advanced")


def _table(report, out):
    with (out / "progress_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "progress",
                "time",
                "absolute_arc_length",
                "reference",
                "metric",
                "setting",
                "q25",
                "median",
                "q75",
                "value",
            ]
        )
        for name, method in report["methods"].items():
            for frame in method["frames"]:
                base = [name, frame["progress"], frame["time"], frame["geometric_mean_arc_length"]]
                for reference in ("all", "alveolar"):
                    for k, metrics in frame[reference].items():
                        for metric, s in metrics.items():
                            writer.writerow(
                                [*base, reference, metric, k, s["q25"], s["median"], s["q75"], ""]
                            )
                for grade, values in zip(GRADES, frame["mmd_by_grade"], strict=True):
                    for setting, value in zip(
                        ("0.5σ", "σ", "2σ", "mean"),
                        [*values["squared"], values["mean_squared"]],
                        strict=True,
                    ):
                        writer.writerow([*base, grade, "MMD²ᵤ", setting, "", "", "", value])
    with (out / "geometry_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "metric", "q25", "median", "q75"))
        for name, method in report["methods"].items():
            for metric in ("euclidean_length", "riemannian_length", "riemannian_energy"):
                s = method[metric]
                writer.writerow([name, metric, s["q25"], s["median"], s["q75"]])


def _support(report, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.65), layout="constrained")
    panels = (
        (
            "all",
            "mean_distance",
            "All-cell support",
            "Mean distance to 15 neighbours",
            "all_on_all",
        ),
        (
            "alveolar",
            "mean_distance",
            "Alveolar support",
            "Mean distance to 15 neighbours",
            "alveolar_on_alveolar",
        ),
        (
            "all",
            "alveolar_fraction",
            "Alveolar identity",
            "Fraction of 15 neighbours",
            "alveolar_on_all",
        ),
    )
    for axis, (reference, metric, title, ylabel, calibration) in zip(axes, panels, strict=True):
        empirical = report["empirical"][calibration]["15"][metric]
        axis.axhspan(empirical["q25"], empirical["q75"], color="0.93", label="Real-cell IQR")
        axis.axhline(empirical["median"], color="0.5", alpha=0.7, linestyle=":", linewidth=1)
        for name, method in report["methods"].items():
            frames = method["frames"]
            x = [f["progress"] for f in frames]
            stats = [f[reference]["15"][metric] for f in frames]
            axis.plot(
                x,
                [s["median"] for s in stats],
                marker="o",
                markersize=3,
                color=COLORS[name],
                label=METHODS[name],
            )
            axis.fill_between(
                x,
                [s["q25"] for s in stats],
                [s["q75"] for s in stats],
                color=COLORS[name],
                alpha=0.12,
                linewidth=0,
            )
        axis.set(title=title, xlabel="Normalized geometric progress", ylabel=ylabel, xlim=(0, 1))
        axis.grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "latent_support_and_identity.png", dpi=180)
    plt.close(fig)


def _mmd(report, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.1), sharex=True, sharey=True, layout="constrained")
    for i, (axis, grade) in enumerate(zip(axes.flat, GRADES, strict=True)):
        real = [r["mean_squared"] for r in report["mmd"]["real_by_grade"][i]]
        lo, mid, hi = np.quantile(real, (0.25, 0.5, 0.75))
        axis.axhspan(lo, hi, alpha=0.6, color="0.87", label="Real–real IQR")
        axis.axhline(mid, color="0.55", linestyle=":", linewidth=1)
        for name, method in report["methods"].items():
            frames = method["frames"]
            axis.plot(
                [f["progress"] for f in frames],
                [f["mmd_by_grade"][i]["mean_squared"] for f in frames],
                color=COLORS[name],
                marker="o",
                markersize=3,
                label=METHODS[name],
            )
        axis.set(title=grade, xlim=(0, 1))
        axis.grid(axis="y", alpha=0.22)
    for axis in axes[-1]:
        axis.set_xlabel("Normalized geometric progress")
    for axis in axes[:, 0]:
        axis.set_ylabel("Mean MMD²ᵤ across bandwidths")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "latent_disease_correspondence.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text())
    if report.get("completed") is not True:
        parser.error("final reporting requires an evaluation with completed=true")
    args.out.mkdir(mode=0o700)
    _table(report, args.out)
    _support(report, args.out)
    _mmd(report, args.out)


if __name__ == "__main__":
    main()
