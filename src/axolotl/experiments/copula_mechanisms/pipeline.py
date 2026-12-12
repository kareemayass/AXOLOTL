"""Independent Experiment 2 stages using frozen development inputs."""

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ...characterization.dynamics import chord_rms
from ...characterization.evaluation import pearson_mae
from ...characterization.statistics import association, covariance, eligible_pairs
from ...copulas.native import build, native_cdf
from ..molecular_fidelity.copula import midpoint
from ..molecular_fidelity.pipeline import read_csv, sha, write_csv
from ..sampling import forward_sources
from .forward import anchored_midpoints
from .statistics import programme

REUSED = {"OT-Linear": "OT-Linear", "Rank-Copula-KE": "Dep-Copula"}
NEW = ("Rank-Copula", "Mol-Copula", "Dep-Copula")
METHODS = ("OT-Linear", "Rank-Copula", "Rank-Copula-KE", "Mol-Copula", "Dep-Copula")
PAIRS = ((1, 0), (2, 1), (3, 1), (4, 3))


def verified(path: Path, digest: str) -> Path:
    if sha(path) != digest:
        raise ValueError(f"fingerprint mismatch: {path}")
    return path


class Inputs:
    """Restrict artifact resolution to the selected development run and its bound inputs."""

    def __init__(self, root: Path, parent: Path, config: Path, out: Path):
        self.root, self.parent, self.out = root, parent, out
        self.extra = json.loads(config.read_text())
        if self.extra["progress"] != 0.5:
            raise ValueError("midpoint protocol required")
        self.receipts = {
            k: json.loads((parent / k / "complete.json").read_text())
            for k in ("validate", "generate", "metrics", "calibrate")
        }
        baseline = self.receipts["validate"]["binding"]
        if (
            any(r["binding"] != baseline for r in self.receipts.values())
            or baseline["config"] != self.extra["parent_config"]
        ):
            raise ValueError("inconsistent Experiment 1 bindings")
        self.c = json.loads(
            verified(self.member("validate", "development.json"), baseline["config"]).read_text()
        )
        self.scale = None
        if (
            sha(self.root / self.c["production"] / "dev-fit.npz")
            != self.c["hashes"][self.c["benchmark"] + "/dev-fit.npz"]
        ):
            raise ValueError("historical Block A/B fit differs from development fit")

    def member(self, stage: str, name: str) -> Path:
        return verified(self.parent / stage / name, self.receipts[stage]["outputs"][name])

    def external(self, name: str) -> Path:
        spec = self.extra["inputs"][name]
        return verified(self.root / spec["path"], spec["sha256"])

    def base(self, key: str, name: str) -> Path:
        rel = self.c[key] + "/" + name
        return verified(self.root / rel, self.c["hashes"][rel])

    def load(self):
        self.genes = np.load(self.member("validate", "genes.npy"))
        with np.load(self.base("base", "axes.npz")) as a:
            np.testing.assert_array_equal(self.genes, a["genes"])
            self.don = a["don"]
            self.stage = a["stage"].astype(int)
            degree = a["degree"]
        self.q = np.load(self.base("base", "aggregates.npy"), mmap_mode="r")
        with np.load(self.base("benchmark", "dev-fit.npz")) as f:
            self.scale = f["scale"]
            self.ref = f["k"]
            for key, grade in (("i", 1), ("j", 3), ("k", 2)):
                np.testing.assert_array_equal(
                    f[key], np.flatnonzero((self.stage == grade) & (degree == 25))
                )
        with np.load(self.base("benchmark", "dev-B2.npz")) as p:
            self.src, self.dst, self.w = (p[k] for k in ("source", "target", "mass"))
        if (
            self.w.shape != (15050,)
            or self.scale.shape != (2484,)
            or not np.all(self.scale > 0)
            or not np.all(self.w > 0)
            or abs(self.w.sum() - 1) > 1e-12
        ):
            raise ValueError("invalid frozen axes or weights")
        mem = json.loads(self.external("membership.json").read_text())["sets"]
        lookup = {str(g): i for i, g in enumerate(self.genes)}
        self.panels = {
            k: np.array([lookup[g] for g in v["represented"]])
            for k, v in mem.items()
            if len(v["represented"]) > 1
        }

    def draws(self, seed):
        with np.load(self.member("generate", f"{seed}/draws.npz")) as f:
            e, r = f["edges"], f["reference"]
        if (
            e.shape != (2048,)
            or r.shape != e.shape
            or not np.isin(r, self.ref).all()
            or not np.all((e >= 0) & (e < len(self.w)))
        ):
            raise ValueError("invalid development draws")
        return e, r

    def validate(self, folder: Path) -> None:
        for name in self.extra["inputs"]:
            self.external(name)
        for block, spec in self.extra["statuses"].items():
            status = json.loads(verified(self.root / spec["path"], spec["sha256"]).read_text())
            ok = (
                status.get("full_generation_completed")
                if block.endswith("-A")
                else (
                    status["complete"]
                    and status["selected"] == "block_B_candidate"
                    and status["accepted_updates"] == 3
                )
            )
            if not ok:
                raise ValueError("unselected or incomplete historical construction")
        with np.load(self.external("selected.npz")) as state:
            np.testing.assert_array_equal(state["genes"], self.genes)
            if state["theta"].shape != (2484, 52, 2) or not np.isfinite(state["theta"]).all():
                raise ValueError("invalid selected coefficient axes")
        for seed in self.c["seeds"]:
            self.draws(seed)
            for old_name in REUSED.values():
                self.member("generate", f"{seed}/{old_name}.npy")
        np.save(folder / "genes.npy", self.genes)
        (folder / "programmes.json").write_text(
            json.dumps({k: v.tolist() for k, v in self.panels.items()})
        )

    def generate(self, folder: Path) -> None:
        lib = folder / "cdf.so"
        (folder / "build.json").write_text(json.dumps(build(lib)))
        cdf = native_cdf(lib)
        ctx = np.load(self.external("context.npy"), mmap_mode="r")
        with np.load(self.external("selected.npz")) as f:
            np.testing.assert_array_equal(f["genes"], self.genes)
            theta = f["theta"]
        if theta.shape != (2484, 52, 2) or ctx.shape != (15050, 16) or not np.isfinite(ctx).all():
            raise ValueError("invalid selected Block B axes")
        draws = [self.draws(seed)[0] for seed in self.c["seeds"]]
        panels = [
            {
                m: np.lib.format.open_memmap(
                    folder / f"{seed}-{m}.npy",
                    mode="w+",
                    dtype=np.float64,
                    shape=(2048, 2484),
                    fortran_order=True,
                )
                for m in NEW
            }
            for seed in self.c["seeds"]
        ]
        archived = [
            np.load(self.external(n), mmap_mode="r")
            for n in ("smoothed.npy", "anchor-0.5.npy", "selected-sampled.npy")
        ]
        archived[-1] = archived[-1][1]
        if any(a.shape != (6144, 2484) for a in archived):
            raise ValueError("invalid replay panels")
        errors = np.zeros(3)
        for j in range(len(self.genes)):
            x, y = self.q[self.src, j], self.q[self.dst, j]
            rank = midpoint(x, y, self.w, np.zeros(36), j, 2484, cdf)
            anchor, dep = anchored_midpoints(
                x, y, self.w, self.scale[j], ctx, theta[j], j, 2484, cdf
            )
            for k, (m, z) in enumerate(zip(NEW, (rank, anchor, dep), strict=True)):
                replay = z[np.concatenate(draws[:3])]
                err = float(np.max(abs(replay - archived[k][:, j])) / self.scale[j])
                errors[k] = max(errors[k], err)
                if not np.isfinite(err) or err > (1e-5 if m == "Rank-Copula" else 1e-6):
                    raise ValueError(f"historical replay failed: {m}, feature {j}, error {err}")
                for panel, ix in zip(panels, draws, strict=True):
                    panel[m][:, j] = z[ix]
        (folder / "replay.json").write_text(json.dumps(dict(zip(NEW, errors, strict=True))))

    def additional_metrics(self, folder: Path, calibration: bool) -> None:
        rows = []
        programs = []
        pooled_original = read_csv(
            self.member("calibrate" if calibration else "metrics", "scores.csv")
        )
        originals = {(int(r["seed"]), r.get("method", "Real")): r for r in pooled_original}
        historical = {
            (int(r["seed"]), r["method"]): r
            for r in read_csv(self.external("metrics.csv"))
            if float(r["t"]) == 0.5 and r["conditioning"] == "pooled"
        }
        historical_names = {
            "OT-Linear": "B2",
            "Mol-Copula": "molecular_anchor",
            "Dep-Copula": "block_B_candidate",
            "Rank-Copula-KE": "update8",
        }
        handles = np.load(self.member("calibrate", "draws.npz")) if calibration else None
        for seed in self.c["calibration_seeds" if calibration else "seeds"]:
            if calibration:
                a, r = handles[f"{seed}_query"], handles[f"{seed}_ref"]
                if np.intersect1d(a, r).size or not np.isin(np.r_[a, r], self.ref).all():
                    raise ValueError("invalid calibration panels")
                pop = {"Real": self.q[a]}
                groups = {"pooled": None, "donor": self.don[a]}
            else:
                e, r = self.draws(seed)
                pop = {
                    m: np.load(
                        self.member("generate", f"{seed}/{REUSED[m]}.npy")
                        if m in REUSED
                        else self.out / "generate" / f"{seed}-{m}.npy",
                        mmap_mode="r",
                    )
                    for m in METHODS
                }
                chord = 0.5 * self.q[self.src[e]] + 0.5 * self.q[self.dst[e]]
                np.testing.assert_array_equal(chord, pop["OT-Linear"])
                groups = {
                    "pooled": None,
                    "source": self.don[self.src[e]],
                    "destination": self.don[self.dst[e]],
                }
            observed = self.q[r] / self.scale
            for mode, labels in groups.items():
                if any(raw.shape != observed.shape or np.any(raw < 0) for raw in pop.values()):
                    raise ValueError("invalid generated population shape or domain")
                ref = covariance(observed, None if labels is None else self.don[r])
                matrices = {m: covariance(raw / self.scale, labels) for m, raw in pop.items()}
                refcorr = association(ref)
                mask = np.triu(np.isfinite(refcorr), 1)
                for c in matrices.values():
                    mask &= eligible_pairs(c)
                upper = np.triu_indices(len(self.genes))
                tag = f"{seed}-{mode}"
                np.save(folder / f"{tag}-reference.npy", ref[upper])
                np.save(folder / f"{tag}-mask.npy", mask[upper])
                for method, c in matrices.items():
                    np.save(folder / f"{tag}-{method}.npy", c[upper])
                    mae = pearson_mae(association(c), refcorr, mask)
                    row = dict(
                        seed=seed,
                        method=method,
                        mode=mode,
                        covariance_error=np.linalg.norm(c - ref) / np.linalg.norm(ref),
                        pearson_mae=mae,
                        valid_pairs=int(mask.sum()),
                    )
                    if not np.isfinite(row["covariance_error"]) or not np.isfinite(mae):
                        raise ValueError("undefined covariance or correlation comparison")
                    if mode == "pooled":
                        if method in REUSED or calibration:
                            rec = originals[seed, REUSED.get(method, "Real")]
                            row.update(
                                gene_w1=float(rec["gene_w1"]),
                                variance_ratio=float(rec["variance_ratio"]),
                            )
                        else:
                            per_gene = abs(
                                np.sort(pop[method] / self.scale, axis=0)
                                - np.sort(observed, axis=0)
                            ).mean(0)
                            np.save(folder / f"{seed}-{method}-gene-w1.npy", per_gene)
                            row.update(
                                gene_w1=per_gene.mean(), variance_ratio=np.trace(c) / np.trace(ref)
                            )
                        if not calibration:
                            if method in historical_names and seed in self.c["seeds"][:3]:
                                reference = historical[seed, historical_names[method]]
                                np.testing.assert_allclose(
                                    row["gene_w1"],
                                    float(reference["marginal_w1"]),
                                    rtol=0,
                                    atol=1e-8,
                                )
                            if method in REUSED:
                                with np.load(
                                    self.member("metrics", f"{seed}-{REUSED[method]}.npz")
                                ) as detail:
                                    np.save(
                                        folder / f"{seed}-{method}-gene-w1.npy", detail["gene_w1"]
                                    )
                            per_cell = chord_rms(pop[method], chord, self.scale)
                            row["midpoint_chord_rms"] = np.sqrt(np.mean(per_cell**2))
                            np.save(folder / f"{seed}-{method}-chord-rms.npy", per_cell)
                    rows.append(row)
                    for name, idx in self.panels.items():
                        diag, cross, total = programme(c, self.scale, idx)
                        rd, rc, rt = programme(ref, self.scale, idx)
                        programs.append(
                            dict(
                                seed=seed,
                                method=method,
                                mode=mode,
                                programme=name,
                                diagonal=diag,
                                cross=cross,
                                total=total,
                                reference_diagonal=rd,
                                reference_cross=rc,
                                reference_total=rt,
                            )
                        )
        if handles is not None:
            handles.close()
        # Pooled-only fields remain empty in conditional rows.
        write_csv(folder / "metrics.csv", rows)
        write_csv(folder / "programmes.csv", programs)


def summarize(root: Path, folder: Path) -> None:
    """Summarize per-seed estimates and paired contrasts without biological inference."""
    from collections import defaultdict

    distributions = defaultdict(dict)
    for stage in ("metrics", "calibrate"):
        for filename, keys in (
            ("metrics.csv", ("mode",)),
            ("programmes.csv", ("mode", "programme")),
        ):
            for row in read_csv(root / stage / filename):
                fixed = tuple(row[k] for k in keys)
                for metric, value in row.items():
                    if metric in (*keys, "method", "seed", "valid_pairs") or not value:
                        continue
                    distributions[(stage, *fixed, metric), row["method"]][int(row["seed"])] = float(
                        value
                    )
    summaries = []
    contrasts = []

    def summary(x):
        a = np.asarray(x)
        finite = a[np.isfinite(a)]
        n = len(finite)
        sd = float(finite.std(ddof=1)) if n > 1 else np.nan
        return dict(
            n=n,
            panels=len(a),
            mean=float(finite.mean()) if n else np.nan,
            sd=sd,
            mc_se=sd / np.sqrt(n) if n else np.nan,
        )

    individual = []
    for (key, method), values in distributions.items():
        fields = dict(
            stage=key[0], mode=key[1], programme=key[2] if len(key) == 4 else "", metric=key[-1]
        )
        summaries.append(dict(**fields, method=method, **summary(list(values.values()))))
        for i, j in PAIRS:
            if method != METHODS[i] or key[-1].startswith("reference_"):
                continue
            other = METHODS[j]
            base = distributions[key, other]
            delta = []
            percent = []
            for seed, x in values.items():
                diff = x - base[seed]
                rel = 100 * diff / base[seed] if base[seed] else np.nan
                delta.append(diff)
                percent.append(rel)
                individual.append(
                    dict(
                        **fields,
                        method=method,
                        comparator=other,
                        seed=seed,
                        change_units=diff,
                        change_percent=rel,
                    )
                )
            for units, data in (("original", delta), ("percent", percent)):
                contrasts.append(
                    dict(**fields, method=method, comparator=other, units=units, **summary(data))
                )
    write_csv(folder / "summary.csv", summaries)
    write_csv(folder / "paired.csv", individual)
    write_csv(folder / "paired-summary.csv", contrasts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("validate", "generate", "metrics", "calibrate", "aggregate")
    )
    for arg in ("config", "root", "parent", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    a = parser.parse_args()
    root, parent, out, config = (v.resolve() for v in (a.root, a.parent, a.output, a.config))
    if (
        out.is_relative_to(parent)
        or root.is_relative_to(out)
        or any(out.is_relative_to(p) for p in root.glob("ipf-*"))
    ):
        raise ValueError("use separate external derived output")
    study = Inputs(root, parent, config, out)
    rev = os.environ.get("AXOLOTL_REVISION")
    dirty = os.environ.get("AXOLOTL_DIRTY")
    if not rev or dirty not in ("clean", "dirty"):
        raise ValueError("supply checkout revision and status")
    package = Path(__file__).resolve().parent
    binding = dict(
        config=sha(config),
        forward_sources=forward_sources(),
        source={p.name: sha(p) for p in package.glob("*.py")},
        reused_source={
            name: sha(package.parent / "molecular_fidelity" / name)
            for name in ("pipeline.py", "copula.py", "sampling.py")
        },
        parent={k: sha(parent / k / "complete.json") for k in study.receipts},
        revision=rev,
        dirty=dirty,
    )
    deps = dict(
        validate=[],
        generate=["validate"],
        metrics=["generate"],
        calibrate=["validate"],
        aggregate=["metrics", "calibrate"],
    )
    for dep in deps[a.stage]:
        receipt = json.loads((out / dep / "complete.json").read_text())
        if receipt["binding"] != binding:
            raise ValueError("changed stage binding")
        for name, digest in receipt["outputs"].items():
            verified(out / dep / name, digest)
    folder = out / a.stage
    folder.mkdir(parents=True, exist_ok=False)
    start = time.time()
    if a.stage == "aggregate":
        summarize(out, folder)
    else:
        study.load()
        if a.stage in ("validate", "generate"):
            getattr(study, a.stage)(folder)
        else:
            study.additional_metrics(folder, a.stage == "calibrate")
    record = dict(
        binding=binding,
        outputs={p.name: sha(p) for p in folder.iterdir()},
        command=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        versions={k: version(k) for k in ("numpy", "torch", "scipy")},
        start=start,
        end=time.time(),
        threads={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    )
    (folder / "complete.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
