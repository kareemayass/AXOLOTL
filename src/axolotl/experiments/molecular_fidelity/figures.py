"""Draw experiment figures from saved statistics without loading model weights."""

from pathlib import Path

import numpy as np

from .pipeline import METHODS, read_csv


def plot(out: Path, stage: Path, seeds: list[int]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(stage / (name + ".svg"))
        fig.savefig(stage / (name + ".png"), dpi=160)
        plt.close(fig)

    for field, xlabel in (
        ("gene_w1", "Mean marginal W1 per gene (endpoint SD units)"),
        ("total", "Total molecular aggregate expression"),
        ("zero", "Fraction of exactly zero features"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in METHODS:
            data = []
            for seed in seeds:
                with np.load(out / "metrics" / f"{seed}-{method}.npz") as f:
                    data.append(f[field])
            vals = np.mean(data, axis=0) if field == "gene_w1" else np.concatenate(data)
            ax.plot(np.sort(vals), np.arange(1, len(vals) + 1) / len(vals), label=method)
        if field != "gene_w1":
            refs = []
            for seed in seeds:
                with np.load(out / "metrics" / f"{seed}-Mixture.npz") as f:
                    refs.append(f["reference_" + field])
            vals = np.sort(np.concatenate(refs))
            ax.plot(
                vals, np.arange(1, len(vals) + 1) / len(vals), "k--", label="Observed intermediate"
            )
        ax.set(xlabel=xlabel, ylabel="Cumulative fraction")
        ax.legend()
        save(fig, field)

    fig, axes = plt.subplots(1, len(METHODS), figsize=(16, 4), sharex=True, sharey=True)
    for ax, method in zip(axes, METHODS, strict=True):
        var = []
        ref = []
        for seed in seeds:
            with np.load(out / "metrics" / f"{seed}-{method}.npz") as f:
                var.append(f["variance"])
                ref.append(f["reference_variance"])
        x, y = np.mean(ref, axis=0), np.mean(var, axis=0)
        ax.scatter(x, y, s=4, alpha=0.4)
        lim = max(x.max(), y.max())
        ax.plot([0, lim], [0, lim], "k--", lw=0.7)
        ax.set(title=method, xlabel="Observed variance")
    axes[0].set_ylabel("Generated variance")
    save(fig, "gene-variances")
    rows = read_csv(out / "metrics" / "scores.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    for m in METHODS:
        vals = [float(r["variance_ratio"]) for r in rows if r["method"] == m]
        ax.scatter([m] * len(vals), vals)
    ax.axhline(1, color="black", linestyle="--")
    ax.set_ylabel("Total variance / observed variance")
    save(fig, "variance-ratio")
    rows = read_csv(out / "contraction" / "scores.csv")
    names = list(rows[0])[2:]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, name in zip(axes.flat, names, strict=True):
        for panel in sorted({r["panel"] for r in rows}):
            subset = sorted(
                (r for r in rows if r["panel"] == panel), key=lambda r: float(r["alpha"])
            )
            pooled = panel.startswith("pool")
            ax.plot(
                [float(r["alpha"]) ** 2 for r in subset],
                [float(r[name]) for r in subset],
                color="tab:blue" if pooled else "grey",
                alpha=0.6 if pooled else 0.25,
            )
        ax.set(xlabel="Variance retained", ylabel=name)
    fig.suptitle("Observed contraction by panel (blue pooled, grey donor-held-out)")
    save(fig, "contraction")
