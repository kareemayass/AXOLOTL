"""Execute one molecular fidelity development stage in a private output directory."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import platform
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from axolotl.conditional_interpolant import InterpolantConfig
from axolotl.molecular.interpolant import MolecularInterpolant

from ...characterization.evaluation import compare
from ...copulas.native import build, native_cdf
from ..sampling import forward_sources
from .copula import midpoint
from .sampling import donor_weights, midpoint_draws

METHODS = ("Mixture", "OT-Linear", "OT-Euclidean", "OT-Riemannian", "Dep-Copula")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Study:
    """Read aligned development arrays from explicit external bundle roots."""

    def __init__(self, c, root, out):
        self.c, self.root, self.out = c, root, out
        self.prod = root / c["production"]
        self.bench = root / c["benchmark"]
        self.control = root / c["control"]
        with np.load(root / c["base"] / "axes.npz", allow_pickle=False) as axes:
            self.genes, self.donors, self.stage, self.degree, self.ids = (
                axes[k] for k in ("genes", "don", "stage", "degree", "ids")
            )
        self.q = np.load(root / c["base"] / "aggregates.npy", mmap_mode="r", allow_pickle=False)
        with np.load(self.bench / "dev-fit.npz", allow_pickle=False) as f:
            self.i, self.j, self.k, self.scale, self.u, self.v = (
                f[k] for k in ("i", "j", "k", "scale", "u", "v")
            )
        with np.load(self.bench / "dev-B2.npz", allow_pickle=False) as p:
            self.source, self.target, self.mass = (p[k] for k in ("source", "target", "mass"))

    def coefficient(self, j: int) -> Path:
        legacy = self.prod / f"{j}-8.npz"
        return legacy if legacy.is_file() else self.prod / "jobs" / str(j) / "8.npz"

    def validate(self) -> None:
        for rel, digest in self.c["hashes"].items():
            if (
                rel == self.c["production"] + "/cdf.cpp"
                and digest == "c538fb269bdf5d9babead6f52167b9d5318c2df51a7e15aff1026442f3701755"
            ):
                # Historical source identity stays in the frozen manifest. build.json
                # records the packaged forward-only source actually compiled.
                continue
            if sha(self.root / rel) != digest:
                raise ValueError(f"input fingerprint mismatch: {rel}")
        ns, ng = self.q.shape
        if (
            ng != self.c["features"]
            or any(axis.shape != (ns,) for axis in (self.ids, self.stage, self.donors, self.degree))
            or self.genes.shape != (ng,)
            or len(np.unique(self.ids)) != ns
            or len(np.unique(self.genes)) != ng
            or np.any(self.genes == "")
            or np.any(self.ids == "")
            or self.q.dtype != np.float64
            or self.scale.shape != (ng,)
            or not np.all(np.isfinite(self.scale) & (self.scale > 0))
        ):
            raise ValueError("molecular axes or scaling mismatch")
        if len(self.mass) != self.c["edges"] or not np.all(
            np.isfinite(self.mass) & (self.mass > 0)
        ):
            raise ValueError("invalid coupling mass")
        if len(np.unique(np.column_stack((self.source, self.target)), axis=0)) != len(self.mass):
            raise ValueError("repeated coupling edge")
        for grade, rows in ((1, self.i), (3, self.j), (2, self.k)):
            np.testing.assert_array_equal(
                rows, np.flatnonzero((self.stage.astype(int) == grade) & (self.degree == 25))
            )
            donor_weights(self.donors[rows])
            for chunk in np.array_split(rows, 32):
                x = self.q[chunk]
                if not np.isfinite(x).all() or np.any(x < 0):
                    raise ValueError("invalid eligible molecular data")
        for rows, edges, w in ((self.i, self.source, self.u), (self.j, self.target, self.v)):
            np.testing.assert_array_equal(np.unique(edges), rows)
            np.testing.assert_array_equal(w, donor_weights(self.donors[rows]))
            np.testing.assert_allclose(
                np.bincount(edges, self.mass, minlength=ns)[rows], w, rtol=0, atol=1e-10
            )
        acc = hashlib.sha256()
        for j in range(ng):
            acc.update(bytes.fromhex(sha(self.coefficient(j))))
        if acc.hexdigest() != self.c["coefficient_set"]:
            raise ValueError("frozen coefficients mismatch")

    def draws(self, seed):
        return midpoint_draws(
            self.i, self.j, self.k, self.donors, self.mass, seed=seed, size=self.c["size"]
        )

    def model(self, name: str) -> MolecularInterpolant:
        net = MolecularInterpolant(
            torch.from_numpy(self.scale),
            InterpolantConfig(
                latent_dim=len(self.scale), seed=521209, hidden_dims=(128, 128), activation="selu"
            ),
            epsilon=0.001,
        )
        with np.load(self.bench / name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["scale"], self.scale)
            net.load_state_dict({k: torch.from_numpy(f[k]) for k in f.files}, strict=True)
        return net.eval().requires_grad_(False)

    def generate(self, stage: Path) -> None:
        lib = stage / "cdf.so"
        (stage / "build.json").write_text(json.dumps(build(lib)))
        cdf = native_cdf(lib)
        nets = [self.model(f"dev-M{k}.npz") for k in (1, 2)]
        draws = [self.draws(seed) for seed in self.c["seeds"]]
        for seed, draw in zip(self.c["seeds"], draws, strict=True):
            folder = stage / str(seed)
            folder.mkdir()
            np.savez(
                folder / "draws.npz",
                mixture=draw.mixture,
                edges=draw.edges,
                reference=draw.reference,
            )
            np.save(folder / "Mixture.npy", self.q[draw.mixture])
            a, b = self.q[self.source[draw.edges]], self.q[self.target[draw.edges]]
            np.save(folder / "OT-Linear.npy", 0.5 * a + 0.5 * b)
            for method, net in zip(METHODS[2:4], nets, strict=True):
                with torch.inference_mode():
                    result = [
                        net(
                            torch.full((len(x),), 0.5, dtype=torch.float64),
                            torch.from_numpy(x),
                            torch.from_numpy(y),
                        ).numpy()
                        for x, y in zip(np.array_split(a, 17), np.array_split(b, 17), strict=True)
                    ]
                np.save(folder / (method + ".npy"), np.concatenate(result))
        panels = [
            np.lib.format.open_memmap(
                stage / str(seed) / "Dep-Copula.npy",
                mode="w+",
                dtype=np.float64,
                shape=(self.c["size"], len(self.genes)),
                fortran_order=True,
            )
            for seed in self.c["seeds"]
        ]
        archive = np.load(self.prod / "update8.npy", mmap_mode="r", allow_pickle=False)
        if archive.shape != (6144, len(self.genes)):
            raise ValueError("unexpected archived midpoint axes")
        for j, gene in enumerate(self.genes):
            with np.load(self.coefficient(j), allow_pickle=False) as cp:
                if str(cp["gene"]) != gene or int(cp["index"]) != j or int(cp["update"]) != 8:
                    raise ValueError("coefficient identity mismatch")
                state = midpoint(
                    self.q[self.source, j],
                    self.q[self.target, j],
                    self.mass,
                    cp["theta"],
                    j,
                    len(self.genes),
                    cdf,
                )
            for panel, draw in zip(panels, draws, strict=True):
                panel[:, j] = state[draw.edges]
            # Archived production replay criterion, in endpoint-standardized units.
            replay = np.concatenate([panel[:, j] for panel in panels[:3]])
            np.testing.assert_allclose(
                replay / self.scale[j], archive[:, j] / self.scale[j], rtol=0, atol=1e-5
            )
        for panel in panels:
            panel.flush()

    def metrics(self, stage: Path) -> None:
        rows = []
        for seed in self.c["seeds"]:
            folder = self.out / "generate" / str(seed)
            y = self.q[self.draws(seed).reference]
            for method in METHODS:
                x = np.load(folder / (method + ".npy"), allow_pickle=False)
                scores, detail = compare(
                    x,
                    y,
                    scale=self.scale,
                    features=self.genes,
                    reference_features=self.genes,
                    weights=None,
                    neighbours=None,
                )
                if seed in self.c["seeds"][:3] and method in METHODS[:4]:
                    archived = ("mix", "B2", "M1", "M2")[METHODS.index(method)]
                    original = json.loads(
                        (
                            self.bench / "dev-scores" / f"pool-{archived}-{seed}-2048-t0.5.json"
                        ).read_text()
                    )
                    for key in ("energy", "variance_ratio"):
                        np.testing.assert_allclose(scores[key], original[key], rtol=0, atol=1e-8)
                np.savez(stage / f"{seed}-{method}.npz", **detail)
                rows.append(dict(seed=seed, method=method, **scores))
        write_csv(stage / "scores.csv", rows)

    def calibrate(self, stage: Path) -> None:
        rows = []
        draws = {}
        for seed in self.c["calibration_seeds"]:
            y = np.random.default_rng(seed + 100).choice(
                self.k, self.c["size"], p=donor_weights(self.donors[self.k])
            )
            pool = self.k[~np.isin(self.k, y)]
            x = np.random.default_rng(seed).choice(
                pool, self.c["size"], p=donor_weights(self.donors[pool])
            )
            scores, _ = compare(
                self.q[x],
                self.q[y],
                scale=self.scale,
                features=self.genes,
                reference_features=self.genes,
                weights=None,
                neighbours=None,
            )
            rows.append(dict(seed=seed, fold="pool", **scores))
            draws[str(seed) + "_query"] = x
            draws[str(seed) + "_ref"] = y
        np.savez_compressed(stage / "draws.npz", **draws)
        write_csv(stage / "scores.csv", rows)

    def contraction(self, stage: Path) -> None:
        rows = []
        with np.load(self.control / "draws.npz", allow_pickle=False) as draws:
            for label in sorted(k[:-6] for k in draws.files if k.endswith("_query")):
                a, b = draws[label + "_query"], draws[label + "_ref"]
                if np.intersect1d(a, b).size:
                    raise ValueError("overlapping contraction identities")
                pooled = label.startswith("pool")
                pool = self.k[
                    ~np.isin(self.k, b) if pooled else ~np.isin(self.donors[self.k], self.donors[b])
                ]
                if not np.isin(a, pool).all() or not np.isin(b, self.k).all():
                    raise ValueError("contraction panel misalignment")
                mu = donor_weights(self.donors[pool]) @ self.q[pool]
                x, y = self.q[a], self.q[b]
                for alpha in self.c["contraction"]:
                    scores, _ = compare(
                        x if alpha == 1 else mu + alpha * (x - mu),
                        y,
                        scale=self.scale,
                        features=self.genes,
                        reference_features=self.genes,
                        weights=None,
                        neighbours=15,
                    )
                    original = next(
                        row
                        for row in read_csv(self.control / "results.csv")
                        if row["fold"] + row["replicate"] == label and float(row["alpha"]) == alpha
                    )
                    for key in (
                        "energy",
                        "variance_ratio",
                        "support50",
                        "support90",
                        "coverage50",
                        "coverage90",
                    ):
                        np.testing.assert_allclose(
                            scores[key], float(original[key]), atol=1e-8, rtol=0
                        )
                    rows.append(dict(panel=label, alpha=alpha, **scores))
        write_csv(stage / "scores.csv", rows)


def aggregate(out: Path, stage: Path) -> None:
    rows = read_csv(out / "metrics" / "scores.csv")
    names = list(rows[0])[2:]
    result = []
    paired = []
    for name in names:
        by = {(r["method"], int(r["seed"])): float(r[name]) for r in rows}
        seeds = sorted({s for _, s in by})
        for i, method in enumerate(METHODS):
            x = np.array([by[method, s] for s in seeds])
            result.append(
                dict(
                    metric=name,
                    method=method,
                    mean=x.mean(),
                    sd=x.std(ddof=1),
                    mc_se=x.std(ddof=1) / np.sqrt(len(x)),
                )
            )
            for other in METHODS[:i]:
                delta = x - np.array([by[other, s] for s in seeds])
                paired.append(
                    dict(
                        metric=name,
                        method=method,
                        comparator=other,
                        mean_difference=delta.mean(),
                        paired_sd=delta.std(ddof=1),
                        mc_se=delta.std(ddof=1) / np.sqrt(len(delta)),
                    )
                )
    write_csv(stage / "benchmark.csv", result)
    write_csv(stage / "paired.csv", paired)
    calibration = read_csv(out / "calibrate" / "scores.csv")
    sensitivity = [
        r
        for r in read_csv(out / "contraction" / "scores.csv")
        if float(r["alpha"]) == 1 and r["panel"].startswith("donor")
    ]
    ranges = []
    for group, rs in [("pooled", calibration)] + [
        (fold, [r for r in sensitivity if r["panel"][:-6] == fold])
        for fold in sorted({r["panel"][:-6] for r in sensitivity})
    ]:
        for name in names:
            vals = [float(r[name]) for r in rs]
            ranges.append(
                dict(
                    panel=group,
                    metric=name,
                    n=len(vals),
                    mean=np.mean(vals),
                    p05=np.quantile(vals, 0.05),
                    p95=np.quantile(vals, 0.95),
                )
            )
    write_csv(stage / "calibration.csv", ranges)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = ("validate", "generate", "metrics", "calibrate", "contraction", "aggregate", "figures")
    parser.add_argument("stage", choices=steps)
    for arg in ("config", "root", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    out = args.output.resolve()
    root = args.root.resolve()
    if (
        out == root
        or root.is_relative_to(out)
        or any(
            out.is_relative_to(root / config[k])
            for k in ("base", "production", "control", "benchmark")
        )
    ):
        raise ValueError("use a separate derived output directory")
    if config["progress"] != 0.5 or config["reference_seed_offset"] != 100:
        raise ValueError(
            "this development protocol supports only midpoint and reference offset 100"
        )
    revision = os.environ.get("AXOLOTL_REVISION")
    dirty = os.environ.get("AXOLOTL_DIRTY")
    if not revision or dirty not in ("clean", "dirty"):
        raise ValueError("set AXOLOTL_REVISION and AXOLOTL_DIRTY to record checkout provenance")
    out.mkdir(parents=True, exist_ok=True)
    binding = dict(
        config=sha(args.config),
        forward_sources=forward_sources(),
        source={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        root=str(root),
        revision=revision,
        dirty=dirty,
    )

    def receipt(step):
        folder = out / step
        rec = json.loads((folder / "complete.json").read_text())
        if rec["binding"] != binding:
            raise ValueError(f"{step} configuration or source changed")
        for name, digest in rec["outputs"].items():
            if sha(folder / name) != digest:
                raise ValueError(f"{step} output changed: {name}")

    dependencies = dict(
        validate=[],
        generate=["validate"],
        metrics=["generate"],
        calibrate=["validate"],
        contraction=["validate"],
        aggregate=["metrics", "calibrate", "contraction"],
        figures=["metrics", "aggregate", "contraction"],
    )
    for dep in dependencies[args.stage]:
        receipt(dep)
    stage = out / args.stage
    stage.mkdir(exist_ok=False)
    start = time.time()
    if args.stage == "figures":
        from .figures import plot

        plot(out, stage, config["seeds"])
    elif args.stage == "aggregate":
        aggregate(out, stage)
    else:
        study = Study(config, root, out)
        study.validate()
        if args.stage != "validate":
            getattr(study, args.stage)(stage)
        else:
            np.save(stage / "genes.npy", study.genes)
            shutil.copyfile(args.config, stage / "development.json")
            shutil.copyfile(
                study.control / "graph-overlap.csv", stage / "historical-graph-overlap.csv"
            )
    hashes = {str(p.relative_to(stage)): sha(p) for p in stage.rglob("*") if p.is_file()}
    record = dict(
        binding=binding,
        outputs=hashes,
        command=sys.argv,
        revision=revision,
        dirty=dirty,
        loaded_interpolant_sha256=sha(Path(inspect.getfile(MolecularInterpolant))),
        python_executable=sys.executable,
        plotting_version=version("matplotlib") if args.stage == "figures" else None,
        start_unix=start,
        end_unix=time.time(),
        platform=platform.platform(),
        python=sys.version,
        dependencies={k: version(k) for k in ("numpy", "scipy", "torch")},
        torch_threads=torch.get_num_threads(),
        torch_build=torch.__config__.show(),
        threads={
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
    )
    (stage / "complete.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
