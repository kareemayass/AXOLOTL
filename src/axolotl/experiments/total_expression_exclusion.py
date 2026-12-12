"""Post hoc Experiment 1 comparison of paired raw molecular totals."""

import argparse
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .molecular_fidelity.pipeline import METHODS, read_csv, sha, write_csv

GENES = ("ZG16B", "PRH2", "BPIFB2", "PRB3", "PRB4")


def totals(x: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return full and retained raw row sums and the omitted gene means, in supplied order."""
    if (
        x.ndim != 2
        or not len(x)
        or x.dtype != np.float64
        or indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or len(np.unique(indices)) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= x.shape[1])
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("invalid raw aggregate matrix or exclusion columns")
    keep = np.ones(x.shape[1], dtype=bool)
    keep[indices] = False
    return x.sum(1), np.sum(x, axis=1, where=keep), x[:, indices].mean(0)


def compare(query, reference) -> dict[str, float]:
    """Paired W1 change and signed decomposition of query minus reference mean."""
    x, z, g = query
    y, v, h = reference
    if x.shape != y.shape or z.shape != x.shape or v.shape != y.shape or g.shape != h.shape:
        raise ValueError("expected equal sample sizes and aligned contributions")
    full = np.mean(np.abs(np.sort(x) - np.sort(y)))
    reduced = np.mean(np.abs(np.sort(z) - np.sort(v)))
    change = reduced - full
    delta = x.mean() - y.mean()
    genes = g - h
    return dict(
        full_w1=full,
        reduced_w1=reduced,
        change_units=change,
        absolute_change=abs(change),
        change_percent=100 * change / full if full else np.nan,
        full_mean_gap=delta,
        reduced_mean_gap=z.mean() - v.mean(),
        five_gene_mean_gap=genes.sum(),
        five_gene_percent_of_signed_gap=100 * genes.sum() / delta if delta else np.nan,
        **{f"mean_gap_{gene}": d for gene, d in zip(GENES, genes, strict=True)},
    )


def render(arrays: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for ax, method in zip(axes.flat, (*METHODS, "Real versus real"), strict=True):
        for key, color, label in (
            ("full", "#235789", "All genes"),
            ("reduced", "#ac4426", "Five excluded"),
        ):
            for role, style in (("query", "-"), ("reference", "--")):
                vals = np.sort(np.concatenate(arrays[(method, key, role)]))
                ax.step(
                    vals,
                    np.arange(1, len(vals) + 1) / len(vals),
                    where="post",
                    color=color,
                    linestyle=style,
                    label=f"{label}, {role}",
                )
        ax.set_title(method)
    axes[0, 0].set_ylabel("Cumulative fraction")
    axes[1, 0].set_ylabel("Cumulative fraction")
    for ax in axes[1]:
        ax.set_xlabel("Cell-wise total (raw aggregate units)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("svg", "png"):
        fig.savefig(output / f"total-expression.{ext}", dpi=160)
    plt.close(fig)


def run(run_dir: Path, root: Path, config: Path, output: Path) -> None:
    """Verify and consume historical receipts without writing to the original study."""
    receipts = {}
    for stage in ("validate", "generate", "metrics", "calibrate"):
        receipts[stage] = json.loads((run_dir / stage / "complete.json").read_text())
    binding = receipts["validate"]["binding"]
    if any(r["binding"] != binding for r in receipts.values()) or sha(config) != binding["config"]:
        raise ValueError("inconsistent Experiment 1 receipts or configuration")
    cfg = json.loads(config.read_text())
    checked = {}

    def member(stage, name):
        path = run_dir / stage / name
        expected = receipts[stage]["outputs"][name]
        if sha(path) != expected:
            raise ValueError(f"changed stage artifact: {stage}/{name}")
        checked[f"{stage}/{name}"] = expected
        return path

    def external(bundle, name):
        rel = f"{cfg[bundle]}/{name}"
        path = root / rel
        if sha(path) != cfg["hashes"][rel]:
            raise ValueError(f"changed external input: {rel}")
        return path

    if (
        output.is_relative_to(run_dir)
        or output.is_relative_to(root / cfg["base"])
        or output.is_relative_to(root / cfg["benchmark"])
    ):
        raise ValueError("use a new, separate output directory")
    genes = np.load(member("validate", "genes.npy"), allow_pickle=False)
    if len(genes) != 2484 or len(np.unique(genes)) != len(genes) or not np.isin(GENES, genes).all():
        raise ValueError("missing or ambiguous molecular feature identity")
    indices = np.array([np.flatnonzero(genes == g)[0] for g in GENES])
    with np.load(external("base", "axes.npz"), allow_pickle=False) as axes:
        np.testing.assert_array_equal(genes, axes["genes"])
        eligible = np.flatnonzero((axes["stage"].astype(int) == 2) & (axes["degree"] == 25))
    with np.load(external("benchmark", "dev-fit.npz"), allow_pickle=False) as fit:
        np.testing.assert_array_equal(eligible, fit["k"])
    q = np.load(external("base", "aggregates.npy"), mmap_mode="r", allow_pickle=False)

    def observed(draw):
        if (
            draw.shape != (cfg["size"],)
            or draw.dtype.kind not in "iu"
            or not np.isin(draw, eligible).all()
        ):
            raise ValueError("invalid intermediate draw")
        return totals(q[draw], indices)

    original = {
        (int(r["seed"]), r["method"]): float(r["total_w1"])
        for r in read_csv(member("metrics", "scores.csv"))
    }
    real = "Real versus real"
    for r in read_csv(member("calibrate", "scores.csv")):
        if r["fold"] != "pool":
            raise ValueError("unexpected primary calibration fold")
        original[int(r["seed"]), real] = float(r["total_w1"])
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    arrays = {}

    def record(seed, method, x, y):
        stats = compare(x, y)
        np.testing.assert_array_equal(stats["full_w1"], original[seed, method])
        rows.append(dict(seed=seed, method=method, **stats))
        for role, data in (("query", x), ("reference", y)):
            for key, values in zip(("full", "reduced"), data[:2], strict=True):
                arrays.setdefault((method, key, role), []).append(values)

    for seed in cfg["seeds"]:
        with np.load(member("generate", f"{seed}/draws.npz"), allow_pickle=False) as draws:
            y = observed(draws["reference"])
        for method in METHODS:
            x = np.load(
                member("generate", f"{seed}/{method}.npy"), mmap_mode="r", allow_pickle=False
            )
            if x.shape != (cfg["size"], len(genes)):
                raise ValueError("invalid generated axes")
            record(seed, method, totals(x, indices), y)
    with np.load(member("calibrate", "draws.npz"), allow_pickle=False) as draws:
        for seed in cfg["calibration_seeds"]:
            a, b = draws[f"{seed}_query"], draws[f"{seed}_ref"]
            if np.intersect1d(a, b).size:
                raise ValueError("overlapping real-versus-real identities")
            record(seed, real, observed(a), observed(b))
    write_csv(output / "paired.csv", rows)
    summaries = []
    for method in (*METHODS, real):
        subset = [r for r in rows if r["method"] == method]
        for key in list(subset[0])[2:]:
            vals = np.array([r[key] for r in subset])
            vals = vals[np.isfinite(vals)]
            n = len(vals)
            sd = vals.std(ddof=1) if n > 1 else np.nan
            summaries.append(
                dict(
                    method=method,
                    metric=key,
                    n_defined=n,
                    n_total=len(subset),
                    mean=vals.mean() if n else np.nan,
                    sd=sd,
                    mc_se=sd / np.sqrt(n) if n else np.nan,
                )
            )
    write_csv(output / "summary.csv", summaries)
    np.savez_compressed(
        output / "totals.npz", **{"__".join(k): np.stack(v) for k, v in arrays.items()}
    )
    manifest = dict(
        parent=binding,
        config_sha256=sha(config),
        excluded=GENES,
        command=sys.argv,
        environment=platform.platform(),
        python=sys.version,
        versions={p: version(p) for p in ("numpy",)},
        source_sha256=sha(Path(__file__)),
        revision=os.environ.get("AXOLOTL_REVISION"),
        dirty=os.environ.get("AXOLOTL_DIRTY"),
        inputs=checked,
        root=str(root),
        parent_run=str(run_dir),
        parent_receipts={k: sha(run_dir / k / "complete.json") for k in receipts},
        outputs={p.name: sha(p) for p in output.iterdir()},
    )
    (output / "complete.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    compute = stages.add_parser("compute")
    for key in ("run", "root", "config", "output"):
        compute.add_argument("--" + key, type=Path, required=True)
    plot = stages.add_parser("plot")
    plot.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "plot":
        folder = args.output.resolve()
        manifest = json.loads((folder / "complete.json").read_text())
        path = folder / "totals.npz"
        if sha(path) != manifest["outputs"]["totals.npz"]:
            raise ValueError("diagnostic totals fingerprint mismatch")
        with np.load(path, allow_pickle=False) as data:
            arrays = {tuple(k.split("__")): data[k] for k in data.files}
        dest = folder / "figures"
        dest.mkdir(exist_ok=False)
        render(arrays, dest)
        (dest / "complete.json").write_text(
            json.dumps(
                dict(
                    parent=sha(folder / "complete.json"),
                    source=sha(Path(__file__)),
                    matplotlib=version("matplotlib"),
                    outputs={p.name: sha(p) for p in dest.iterdir()},
                ),
                indent=2,
            )
        )
        return
    run(args.run.resolve(), args.root.resolve(), args.config.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
