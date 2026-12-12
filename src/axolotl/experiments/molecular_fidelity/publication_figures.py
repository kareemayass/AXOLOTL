"""Publication figures from hash-verified Experiment 1 statistics only.

Run as a companion module; do not replace the historical figures.py producer.
No model imports, checkpoint loading, or population/metric recomputation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ("Mixture", "OT-Linear", "OT-Euclidean", "OT-Riemannian", "Dep-Copula")
COLORS = dict(zip(METHODS, ("#777777", "#D55E00", "#0072B2", "#009E73", "#7A5195"), strict=True))
STYLES = dict(zip(METHODS, ("-", "-", "--", "-.", "-"), strict=True))
SHORT = dict(zip(METHODS, ("Mixture", "OT-Linear", "OT-Euclidean", "OT-Riemannian", "Dep-Copula"), strict=True))
METRICS = ("gene_w1", "variance_ratio", "total_w1", "zero_w1", "energy")
STAGES = ("metrics", "calibrate", "contraction", "aggregate")
SEEDS = tuple(range(521209, 521219))
N_CELLS, N_GENES = 2048, 2484


def sha256(path: Path) -> str:
    """Hash bytes without loading large files into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_path(root: Path, relative: str) -> Path:
    """Reject absolute paths, directory traversal and escaping symlinks."""
    part = Path(relative)
    if part.is_absolute() or ".." in part.parts:
        raise ValueError(f"Unsafe receipt path: {relative}")
    path = (root / part).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or escaping receipt path: {path}")
    return path


def verify_inputs(run: Path, config: Path, source_dir: Path) -> dict[str, Any]:
    """Check original stage receipts, exact config and bound source bytes.

    All outputs listed in the four numerical-stage receipts are hashed.
    This is downstream verification, not a replacement for generation gates.
    """
    receipts: dict[str, Any] = {}
    binding: dict[str, Any] | None = None
    verified: dict[str, str] = {}
    for stage in STAGES:
        root = run / stage
        receipt_path = root / "complete.json"
        receipt = json.loads(receipt_path.read_text())
        current = receipt["binding"]
        if binding is None:
            binding = current
        elif current != binding:
            raise ValueError(f"Inconsistent historical binding: {stage}")
        outputs = receipt["outputs"]
        if not isinstance(outputs, dict) or not outputs:
            raise ValueError(f"No output hashes: {stage}")
        for name, expected in outputs.items():
            path = checked_path(root, name)
            actual = sha256(path)
            if actual != expected:
                raise ValueError(f"Output hash mismatch: {path}")
            verified[f"{stage}/{name}"] = actual
        receipts[stage] = sha256(receipt_path)
    if binding is None or sha256(config) != binding["config"]:
        raise ValueError("Frozen configuration hash mismatch")
    sources = binding["source"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Missing historical source hashes")
    for name, expected in sources.items():
        if sha256(checked_path(source_dir, name)) != expected:
            raise ValueError(f"Historical source hash mismatch: {name}")
    required = {"metrics/scores.csv", "calibrate/scores.csv", "contraction/scores.csv"}
    required.update(f"metrics/{seed}-{method}.npz" for seed in SEEDS for method in METHODS)
    if not required.issubset(verified):
        raise ValueError(f"Required statistics are not receipt-bound: {sorted(required - verified.keys())}")
    return {"historical_binding": binding, "receipt_hashes": receipts, "verified_outputs": verified}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def vector(values: Any, n: int, name: str, upper: float | None = None) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError(f"Invalid {name}: expected {n} finite nonnegative values")
    if upper is not None and np.any(a > upper):
        raise ValueError(f"Invalid {name}: values exceed {upper}")
    return a


@dataclass(frozen=True)
class Data:
    scores: dict[str, dict[str, np.ndarray]]
    calibration: dict[str, np.ndarray]
    genes: dict[str, dict[str, np.ndarray]]
    cells: dict[str, dict[str, np.ndarray]]
    observed: dict[str, np.ndarray]
    contraction: dict[str, dict[str, np.ndarray]]


def load_data(run: Path) -> Data:
    """Load only the verified numerical products used by the original plots."""
    scores = read_csv(run / "metrics/scores.csv")
    index = {(int(r["seed"]), r["method"]): r for r in scores}
    expected = {(s, m) for s in SEEDS for m in METHODS}
    if set(index) != expected or len(scores) != len(expected):
        raise ValueError("Expected exactly ten matched seed panels for each method")
    by_method = {
        m: {k: vector([float(index[s, m][k]) for s in SEEDS], len(SEEDS), k) for k in METRICS}
        for m in METHODS
    }
    pooled = [r for r in read_csv(run / "calibrate/scores.csv") if r["fold"] == "pool"]
    if len(pooled) != 100 or len({r["seed"] for r in pooled}) != 100:
        raise ValueError("Expected 100 distinct pooled calibration draws")
    cal = {k: vector([float(r[k]) for r in pooled], 100, k) for k in METRICS}
    genes: dict[str, dict[str, np.ndarray]] = {}
    cells: dict[str, dict[str, np.ndarray]] = {}
    reference: dict[int, dict[str, np.ndarray]] = {}
    for method in METHODS:
        fields = ("gene_w1", "variance", "reference_variance", "total", "zero")
        arrays: dict[str, list[np.ndarray]] = {k: [] for k in fields}
        for seed in SEEDS:
            with np.load(run / "metrics" / f"{seed}-{method}.npz", allow_pickle=False) as f:
                for k in fields:
                    n = N_CELLS if k in ("total", "zero") else N_GENES
                    arrays[k].append(vector(f[k], n, k, 1.0 if k == "zero" else None))
                refs = {k: vector(f["reference_" + k], N_CELLS, k, 1.0 if k == "zero" else None) for k in ("total", "zero") if "reference_" + k in f.files}
                refs["variance"] = arrays["reference_variance"][-1]
                if seed not in reference:
                    if set(refs) != {"total", "zero", "variance"}:
                        raise ValueError(f"Missing reference statistics: {seed}, {method}")
                    reference[seed] = refs
                elif any(not np.array_equal(v, reference[seed][k]) for k, v in refs.items()):
                    raise ValueError(f"Unmatched reference statistics: {seed}, {method}")
            if not np.isclose(arrays["gene_w1"][-1].mean(), by_method[method]["gene_w1"][SEEDS.index(seed)], rtol=1e-7, atol=1e-10):
                raise ValueError(f"Gene W1 summary mismatch: {seed}, {method}")
        genes[method] = {k: np.mean(arrays[k], axis=0) for k in fields[:3]}
        cells[method] = {k: np.concatenate(arrays[k]) for k in ("total", "zero")}
    observed = {k: np.concatenate([reference[s][k] for s in SEEDS]) for k in ("total", "zero")}
    rows = read_csv(run / "contraction/scores.csv")
    contraction: dict[str, dict[str, np.ndarray]] = {}
    for panel in sorted({r["panel"] for r in rows}):
        subset = sorted((r for r in rows if r["panel"] == panel), key=lambda r: float(r["alpha"]))
        keys = ("alpha", *METRICS, "support50", "support90", "coverage50", "coverage90")
        vals = {k: vector([float(r[k]) for r in subset], 4, k) for k in keys}
        if not np.allclose(vals["alpha"], (0.5, 0.706257743320383, 0.9, 1.0), atol=1e-12, rtol=0):
            raise ValueError(f"Unexpected contraction design: {panel}")
        contraction[panel] = vals
    if len(contraction) != 18 or sum(k.startswith("pool") for k in contraction) != 3:
        raise ValueError("Expected three pooled and fifteen donor-held-out contraction panels")
    return Data(by_method, cal, genes, cells, observed, contraction)


def style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8, "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "legend.fontsize": 7, "legend.frameon": False,
        "lines.linewidth": 1.3, "svg.fonttype": "none", "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.formatter.use_mathtext": True,
    })


def panel_label(ax: Any, label: str) -> None:
    ax.text(-0.13, 1.13, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def ecdf(ax: Any, values: np.ndarray, **kwargs: Any) -> None:
    """Exact right-continuous ECDF, including discrete zero mass and ties."""
    x, count = np.unique(values, return_counts=True)
    y = np.cumsum(count) / len(values)
    ax.step(np.r_[x[0], x], np.r_[0.0, y], where="post", **kwargs)


def comparison(ax: Any, data: Data, field: str, xlabel: str, *, labels: bool = True) -> None:
    """Individual Monte Carlo draws, mean ± SD, pooled calibration 95% range."""
    factor = 100.0 if field == "variance_ratio" else 1.0
    cal = data.calibration[field] * factor
    lo, hi = np.quantile(cal, (0.025, 0.975))
    ax.axvspan(lo, hi, color="#DCE5EA", alpha=0.85, zorder=0)
    ax.axvline(100.0 if field == "variance_ratio" else np.mean(cal), color="#59666D", ls=":", lw=1)
    for i, method in enumerate(METHODS):
        v = data.scores[method][field] * factor
        # Deterministic jitter is visual only; no randomized rendering.
        jitter = np.linspace(-0.13, 0.13, len(v))
        ax.scatter(v, i + jitter, s=8, color=COLORS[method], alpha=0.52, linewidths=0, zorder=2)
        ax.errorbar(v.mean(), i, xerr=v.std(ddof=1), color=COLORS[method], fmt="D", ms=4,
                    markeredgecolor="white", markeredgewidth=0.5, capsize=2, lw=1.1, zorder=3)
    ax.set_yticks(range(len(METHODS)), [SHORT[m] if labels else "" for m in METHODS])
    if not labels:
        ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(METHODS) - 0.5, -0.5)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#E9E9E9", lw=0.5)
    ax.set_axisbelow(True)


def contraction_pair(ax: Any, data: Data, fields: tuple[str, ...], *, ratio: bool) -> None:
    """Pooled panel responses, relative to each panel's own uncontracted value."""
    names = {"gene_w1": "Marginal W1", "energy": "Energy distance", "support50": "Support (median)", "coverage50": "Coverage (median)"}
    palette = {"gene_w1": "#0072B2", "energy": "#D55E00", "support50": "#0072B2", "coverage50": "#009E73"}
    panels = [v for k, v in data.contraction.items() if k.startswith("pool")]
    x = panels[0]["alpha"] ** 2 * 100
    for k in fields:
        if any(v[k][-1] <= 0 for v in panels):
            raise ValueError(f"Cannot normalize zero baseline: {k}")
        yy = np.stack([v[k] / v[k][-1] for v in panels])
        if not ratio:
            yy = 100 * (yy - 1)
        for y in yy:
            ax.plot(x, y, color=palette[k], alpha=0.22, lw=0.8)
        ax.plot(x, yy.mean(0), "o-", color=palette[k], ms=3.3, label=names[k])
    ax.axhline(1 if ratio else 0, color="#888888", ls=":", lw=0.8)
    if ratio:
        ax.set_yscale("log")
        ax.set_ylabel("Error / uncontracted error")
    else:
        ax.set_ylabel("Distance change (%)")
    ax.set_xlabel("Variance retained by contraction (%)")
    ax.set_xticks([25, 50, 81, 100])
    ax.set_xlim(22, 103)
    ax.legend(loc="best", handlelength=1.8)


def distribution(ax: Any, data: Data, field: str, *, legend: bool = False) -> None:
    if field == "gene_w1":
        vals = {m: data.genes[m][field] for m in METHODS}
        xlabel = "Per-gene W1 (endpoint-scale units)"
        ax.set_xscale("symlog", linthresh=0.1)
    else:
        factor = 100.0 if field == "zero" else 1.0
        vals = {m: data.cells[m][field] * factor for m in METHODS}
        xlabel = "Zero-expression features (%)" if field == "zero" else "Cell-wise total expression (aggregate units)"
        ecdf(ax, data.observed[field] * factor, color="#1C1C1C", ls=(0, (2, 2)), lw=1.5, label="Observed intermediate", zorder=5)
        if field == "zero":
            ax.set_xscale("symlog", linthresh=2)
        else:
            from matplotlib.ticker import FuncFormatter

            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k"))
    for method, v in vals.items():
        ecdf(ax, v, color=COLORS[method], ls=STYLES[method], label=method, lw=1.3)
    ax.set(xlabel=xlabel, ylabel="Cumulative fraction", ylim=(-0.015, 1.015))
    if field == "zero":
        # Leave a narrow gutter so a point mass at zero is not hidden by the spine.
        ax.set_xlim(left=-0.1)
        ticks = [v for v in (0, 1, 2, 5, 10, 20, 50, 100) if v <= ax.get_xlim()[1]]
        ax.set_xticks(ticks, [str(v) for v in ticks])
    elif field == "gene_w1":
        ax.set_xlim(left=0)
    ax.set_yticks([0, 0.5, 1])
    if legend:
        ax.legend(loc="best", ncol=2)


def variance_scatter(axes: Any, data: Data) -> None:
    """Shared symmetric-log scales retain every gene, including exact zeros."""
    limit = max(float(np.max(data.genes[m][k])) for m in METHODS for k in ("variance", "reference_variance"))
    limit = max(limit * 1.13, 0.1)
    for i, (ax, method) in enumerate(zip(axes, METHODS, strict=True)):
        x, y = (data.genes[method][k] for k in ("reference_variance", "variance"))
        ax.set(xscale="symlog", yscale="symlog", xlim=(-0.002, limit), ylim=(-0.002, limit), title=method)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_yscale("symlog", linthresh=0.01)
        ax.plot([0, limit], [0, limit], ls="--", color="#858585", lw=0.7, zorder=1)
        ax.scatter(x, y, s=3, alpha=0.38, color=COLORS[method], linewidths=0, rasterized=True, zorder=2)
        ticks = [t for t in (0, 0.1, 1, 10, 100) if t <= limit]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.tick_params(labelleft=i == 0, labelsize=6.5)
        ax.set_box_aspect(1)
    axes[0].set_ylabel("Generated variance")


def detailed_contraction(fig: Any, data: Data) -> None:
    labels = {"gene_w1": "Mean gene W1", "variance_ratio": "Variance / reference", "total_w1": "Cell-total W1", "zero_w1": "Sparsity W1", "energy": "Energy distance", "support50": "Support distance (median)", "support90": "Support distance (90th pct.)", "coverage50": "Coverage distance (median)", "coverage90": "Coverage distance (90th pct.)"}
    axes = fig.subplots(3, 3, sharex=True)
    for ax, (field, title) in zip(axes.flat, labels.items(), strict=True):
        for name, vals in sorted(data.contraction.items(), key=lambda kv: kv[0].startswith("pool")):
            pooled = name.startswith("pool")
            ax.plot(vals["alpha"] ** 2 * 100, vals[field], color="#0072B2" if pooled else "#A5A5A5", alpha=0.85 if pooled else 0.45, lw=1 if pooled else 0.75)
        ax.set_ylabel(title)
        ax.set_xticks([25, 50, 81, 100])
    for ax in axes[-1]:
        ax.set_xlabel("Variance retained (%)")
    from matplotlib.lines import Line2D

    fig.legend(handles=[Line2D([], [], color="#0072B2", label="Pooled panels"), Line2D([], [], color="#A5A5A5", label="Donor-held-out panels")], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))


def render(data: Data, stage: Path) -> None:
    """Generate the main figure and independently reusable companion panels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style()

    def save(fig: Any, name: str) -> None:
        fig.savefig(stage / f"{name}.svg", dpi=450, metadata={"Date": None})
        fig.savefig(stage / f"{name}.png", dpi=450)
        plt.close(fig)

    handles = [Line2D([], [], color=COLORS[m], ls=STYLES[m], label=m) for m in METHODS]
    handles.append(Line2D([], [], color="#1C1C1C", ls=(0, (2, 2)), label="Observed intermediate"))
    # 180 mm double-column width; use one shared legend and a dedicated calibration key.
    fig = plt.figure(figsize=(7.087, 8.35), layout="constrained")
    grid = fig.add_gridspec(5, 6, height_ratios=(0.34, 1.1, 1.05, 0.92, 1.1))
    key = fig.add_subplot(grid[0, :])
    key.axis("off")
    key.legend(handles=handles, loc="upper center", ncol=3, columnspacing=1.1, handlelength=1.8)
    key.text(0.5, 0.04, "Dots: sampling seeds   ·   Diamonds: mean ± SD   ·   Shading: real vs real, central 95%", ha="center", va="bottom", fontsize=7, transform=key.transAxes)
    a = fig.add_subplot(grid[1, :3]); b = fig.add_subplot(grid[1, 3:])
    contraction_pair(a, data, ("gene_w1", "energy"), ratio=True)
    contraction_pair(b, data, ("support50", "coverage50"), ratio=False)
    panel_label(a, "a"); panel_label(b, "b")
    for i, (field, xlabel, label) in enumerate((("variance_ratio", "Total variance recovery (%)", "c"), ("gene_w1", "Mean gene W1 (scaled units)", "d"), ("energy", "Energy distance", "e"))):
        ax = fig.add_subplot(grid[2, 2*i:2*i+2])
        comparison(ax, data, field, xlabel, labels=i == 0)
        panel_label(ax, label)
    sub = grid[3, :].subgridspec(1, len(METHODS), wspace=0.08)
    axes = [fig.add_subplot(sub[0, i]) for i in range(len(METHODS))]
    variance_scatter(axes, data)
    axes[2].set_xlabel("Observed variance (symmetric-log axes)")
    panel_label(axes[0], "f")
    a = fig.add_subplot(grid[4, :3]); b = fig.add_subplot(grid[4, 3:])
    distribution(a, data, "total"); distribution(b, data, "zero")
    b.set_xlabel("Zero-expression features (%; symmetric-log)")
    panel_label(a, "g"); panel_label(b, "h")
    save(fig, "figure-1-molecular-fidelity")

    for field, xlabel in (("variance_ratio", "Total variance recovery (%)"), ("gene_w1", "Mean gene-wise W1 (endpoint-scale units)"), ("energy", "Molecular energy distance"), ("total_w1", "Cell-total W1 (aggregate units)"), ("zero_w1", "Cell-sparsity W1 (fraction)")):
        fig, ax = plt.subplots(figsize=(4.2, 2.6), layout="constrained")
        comparison(ax, data, field, xlabel)
        ax.legend(handles=[Patch(facecolor="#DCE5EA", label="Real vs real: central 95%")], loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.6)
        save(fig, f"comparison-{field}")
    for field in ("gene_w1", "total", "zero"):
        fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
        distribution(ax, data, field, legend=True)
        if field in ("gene_w1", "zero"):
            ax.set_xlabel(ax.get_xlabel() + " (symmetric-log axis)")
        save(fig, f"distribution-{field}")
    fig, axes = plt.subplots(1, len(METHODS), figsize=(7.087, 2.15), layout="constrained")
    variance_scatter(axes, data)
    fig.supxlabel("Observed variance (symmetric-log axes)")
    save(fig, "gene-variances")
    fig, axes = plt.subplots(1, 2, figsize=(7.087, 2.65), layout="constrained")
    contraction_pair(axes[0], data, ("gene_w1", "energy"), ratio=True)
    contraction_pair(axes[1], data, ("support50", "coverage50"), ratio=False)
    save(fig, "contraction-summary")
    fig = plt.figure(figsize=(7.087, 6.4), layout="constrained")
    detailed_contraction(fig, data)
    save(fig, "contraction-all-panels")


def git_state() -> dict[str, str | None]:
    def call(*args: str) -> str | None:
        try:
            return subprocess.check_output(["git", *args], cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"revision": call("rev-parse", "HEAD"), "status_porcelain": call("status", "--porcelain")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, config, output = args.run.resolve(), args.config.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(run):
        raise FileExistsError("Use a new output directory outside the historical run")
    provenance = verify_inputs(run, config, Path(__file__).resolve().parent)
    data = load_data(run)
    import matplotlib

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        render(data, stage)
        # Reverify upstream after plotting before publishing an atomic completion receipt.
        if verify_inputs(run, config, Path(__file__).resolve().parent) != provenance:
            raise ValueError("Historical inputs changed during rendering")
        receipt = {
            **provenance, "run": str(run), "config": str(config), "command": sys.argv,
            "plot_source_sha256": sha256(Path(__file__)), "plot_git": git_state(),
            "python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "outputs": {p.name: sha256(p) for p in sorted(stage.iterdir()) if p.is_file()},
        }
        (stage / "complete.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(f"Verified publication figures: {output}")


if __name__ == "__main__":
    main()
