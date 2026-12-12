"""Run one frozen molecular-dynamics stage. All outputs are external to the checkout."""

import argparse
import json
import os
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ...characterization.dynamics import (
    coherence,
    derivative,
    neighbour_indices,
    random_pairs,
    unit,
)
from ...copulas.native import build, native_cdf
from ...marginals import empirical_quantile, zero_mass
from ..copula_mechanisms.pipeline import Inputs, verified
from ..molecular_fidelity.pipeline import sha, write_csv
from ..sampling import forward_sources
from .artifact import Continuum, diagnostics
from .forward import prepare


def grids(base):
    levels = [np.asarray(base, dtype=np.float64)]
    for _ in range(2):
        t = levels[-1]
        levels.append(np.sort(np.r_[t, (t[1:] + t[:-1]) / 2]))
    return levels


def marginal(q, w, comparison, t, scale, levels, targets=None):
    """Full-edge weighted empirical W1 quadrature and signed excess zero probability."""
    path = comparison.path
    result = {}
    for n in levels:
        u = (np.arange(n) + 0.5) / n
        actual = empirical_quantile(q, w, u)
        result[f"w1_{n}"] = (
            np.mean(abs(actual - (path.prescribed(t, u) if targets is None else targets[n])))
            / scale
        )
    p = zero_mass(*path.zero, t)
    mean = w @ q
    result.update(
        raw_mean=mean,
        raw_variance=w @ ((q - mean) ** 2),
        zero_mass=w[q == 0].sum(),
        target_zero=p,
        zero_error=w[q == 0].sum() - p,
    )
    return result


class Study:
    def __init__(self, args):
        self.config_path = args.config
        self.c = json.loads(args.config.read_text())
        verified(args.parent_config, self.c["parent_config_sha256"])
        self.old = Inputs(args.root, args.first, args.parent_config, args.second)
        # Use only the verified molecular axes and coupling; Experiment 2 also loads biological panels.
        p = self.old
        p.genes = np.load(p.member("validate", "genes.npy"))
        with np.load(p.base("base", "axes.npz")) as axes:
            np.testing.assert_array_equal(axes["genes"], p.genes)
            self.ids = axes["ids"]
            grade = axes["stage"].astype(int)
            degree = axes["degree"]
        with np.load(p.base("benchmark", "dev-fit.npz")) as f:
            for key, g in (("i", 1), ("j", 3), ("k", 2)):
                np.testing.assert_array_equal(f[key], np.flatnonzero((grade == g) & (degree == 25)))
            p.scale = f["scale"]
            p.ref = f["k"]
        p.q = np.load(p.base("base", "aggregates.npy"), mmap_mode="r")
        with np.load(p.base("benchmark", "dev-B2.npz")) as f:
            p.src, p.dst, p.w = (f[k] for k in ("source", "target", "mass"))
        if (
            p.w.shape != (15050,)
            or not np.all(p.w > 0)
            or abs(p.w.sum() - 1) > 1e-12
            or p.scale.shape != (2484,)
            or not np.all(p.scale > 0)
        ):
            raise ValueError("invalid frozen edge weights or scales")
        self.out = args.output
        self.second = args.second
        self.seeds = self.old.c["seeds"]
        self.methods = self.c["methods"]
        self.levels = grids(self.c["coarse"])
        self.t = self.levels[-1]
        self.draws = {s: self.old.draws(s)[0] for s in self.seeds}
        self.edges = np.arange(len(p.w))
        self.parent = json.loads((self.second / "generate" / "complete.json").read_text())
        if self.parent["binding"]["config"] != sha(args.parent_config) or self.parent["binding"][
            "parent"
        ] != {s: sha(args.first / s / "complete.json") for s in self.old.receipts}:
            raise ValueError("inconsistent Experiment 1/2 receipts")
        if self.methods != ["OT-Linear", "Mol-Copula", "Dep-Copula"] or self.c["bisections"] != 2:
            raise ValueError("unexpected method or time-grid specification")

    def midpoint(self, seed, method):
        if method == "OT-Linear":
            return self.old.member("generate", f"{seed}/OT-Linear.npy")
        name = f"{seed}-{method}.npy"
        return verified(self.second / "generate" / name, self.parent["outputs"][name])

    def validate(self, folder: Path) -> None:
        for seed in self.seeds:
            for method in self.methods:
                self.midpoint(seed, method)
        with np.load(self.old.external("selected.npz")) as state:
            np.testing.assert_array_equal(state["genes"], self.old.genes)
        self.old.external("context.npy")
        (folder / "development.json").write_bytes(self.config_path.read_bytes())
        rows = np.unique(np.r_[self.old.src, self.old.dst])
        ends = np.lib.format.open_memmap(
            folder / "endpoint-expression.npy",
            mode="w+",
            dtype=np.float64,
            shape=(len(rows), len(self.old.genes)),
        )
        for i in range(0, len(rows), 128):
            ends[i : i + 128] = self.old.q[rows[i : i + 128]]
        np.savez(
            folder / "axes.npz",
            edges=self.edges,
            source=self.old.src,
            target=self.old.dst,
            mass=self.old.w,
            endpoint_rows=rows,
            endpoint_ids=self.ids[rows],
            source_index=np.searchsorted(rows, self.old.src),
            target_index=np.searchsorted(rows, self.old.dst),
            genes=self.old.genes,
            scale=self.old.scale,
            progress=self.t,
            **{f"draw_{s}": v for s, v in self.draws.items()},
        )

    def generate(self, folder: Path, profiling=False) -> None:
        p = self.old
        lib = folder / "cdf.so"
        (folder / "build.json").write_text(json.dumps(build(lib)))
        fc = native_cdf(lib)
        ctx = np.load(p.external("context.npy"), mmap_mode="r")
        with np.load(p.external("selected.npz")) as state:
            np.testing.assert_array_equal(state["genes"], p.genes)
            theta = state["theta"]
        if profiling:
            return profile_run(p, ctx, theta, fc, self.t, self.c, folder)
        mids = {
            m: [np.load(self.midpoint(seed, m), mmap_mode="r") for seed in self.seeds]
            for m in self.methods
        }
        panels = {
            (m, i): np.lib.format.open_memmap(
                folder / f"{m}-{i}.npy",
                mode="w+",
                dtype=np.float64,
                shape=(len(p.genes), len(self.edges)),
            )
            for m in self.methods[1:]
            for i in range(len(self.t))
            if m == "Mol-Copula" or i not in (0, len(self.t) - 1)
        }
        field = {}
        errors = np.zeros((3, 3))
        by_gene = np.zeros((3, 3, len(p.genes)))
        draw = np.concatenate(list(self.draws.values()))
        for j in range(len(p.genes)):
            x, y = p.q[p.src, j], p.q[p.dst, j]
            comparison = prepare(x, y, p.w, p.scale[j], ctx, theta[j], j, len(p.genes))
            for i, t in enumerate(self.t):
                targets = {
                    n: comparison.path.prescribed(t, (np.arange(n) + 0.5) / n)
                    for n in self.c["quantile_levels"]
                }
                for k, (m, q) in enumerate(
                    zip(self.methods, comparison.evaluate(t, p.w, fc), strict=True)
                ):
                    if (m, i) in panels:
                        panels[m, i][j] = q
                    if m != "Dep-Copula" or t not in (0, 1):
                        vals = marginal(
                            q, p.w, comparison, t, p.scale[j], self.c["quantile_levels"], targets
                        )
                    # At endpoints both copula states are the same evaluated array.

                    for key, val in vals.items():
                        if key not in field:
                            field[key] = np.empty((3, len(self.t), len(p.genes)))
                        field[key][k, i, j] = val
                    if t in (0.0, 0.5, 1.0):
                        slot = int(2 * t)
                        diff = (
                            q - (x if t == 0 else y)
                            if t != 0.5
                            else q[draw] - np.concatenate([a[:, j] for a in mids[m]])
                        )
                        err = np.max(abs(diff)) / p.scale[j]
                        by_gene[k, slot, j] = err
                        errors[k, slot] = max(errors[k, slot], err)
                        if not np.isfinite(err) or err > 1e-6:
                            raise ValueError(
                                f"endpoint/midpoint replay failed: {m}, {j}, {t}, {err}"
                            )
        np.savez(folder / "marginals.npz", **field)
        np.save(folder / "endpoint-midpoint-max-errors.npy", errors)
        np.save(folder / "endpoint-midpoint-by-gene.npy", by_gene)


def profile_run(p, ctx, theta, fc, times, config, folder):
    """Time three full-edge genes on the original grids, without allocating production outputs."""
    rows = []
    for j in np.linspace(0, len(p.genes) - 1, 3, dtype=int):
        start = time.perf_counter()
        comparison = prepare(
            p.q[p.src, j], p.q[p.dst, j], p.w, p.scale[j], ctx, theta[j], j, len(p.genes)
        )
        prep = time.perf_counter() - start
        cdf_seconds = 0.0

        def timed(*args):
            nonlocal cdf_seconds
            now = time.perf_counter()
            value = fc(*args)
            cdf_seconds += time.perf_counter() - now
            return value

        gen = stats = 0.0
        for t in times:
            tick = time.perf_counter()
            states = comparison.evaluate(t, p.w, timed)
            gen += time.perf_counter() - tick
            tick = time.perf_counter()
            targets = {
                n: comparison.path.prescribed(t, (np.arange(n) + 0.5) / n)
                for n in config["quantile_levels"]
            }
            for q in states:
                marginal(q, p.w, comparison, t, p.scale[j], config["quantile_levels"], targets)
            stats += time.perf_counter() - tick
        rows.append(
            dict(
                gene=int(j),
                prepare_s=prep,
                generation_s=gen,
                cdf_subset_s=cdf_seconds,
                marginal_s=stats,
            )
        )
    write_csv(folder / "measured.csv", rows)
    # Exercise the actual full-feature stencils on one measured endpoint block with a known linear path.
    edges = slice(0, config["edge_block"])
    a = p.q[p.src[edges]] / p.scale
    b = p.q[p.dst[edges]] / p.scale
    tick = time.perf_counter()
    for stride in (4, 2, 1):
        grid = times[::stride]
        for i in range(len(grid)):
            derivative(grid, i, lambda k, grid=grid: (1 - grid[k]) * a + grid[k] * b)
    elapsed = time.perf_counter() - tick
    (folder / "cost.json").write_text(
        json.dumps(
            dict(
                extrapolated_generation_and_marginal_cpu_wall_seconds=len(p.genes)
                * np.mean([r["prepare_s"] + r["generation_s"] + r["marginal_s"] for r in rows]),
                measured_linear_stencil_block_seconds=elapsed,
                block_edges=len(a),
                limitations="Three deterministic genes; extrapolation excludes production I/O, integrity scans and downstream stages. Derivative timing uses in-memory OT-linear states.",
            ),
            indent=2,
        )
    )


def profiles(data, config, folder):
    """Compute per-panel moments in bounded feature blocks, using saved configurations."""
    draws = {k: v for k, v in data.axes.items() if k.startswith("draw_")}
    size = config["feature_block"]
    for method in config["methods"]:
        for i in range(len(data.t)):
            result = np.empty((len(draws), 3, len(data.scale)))
            for j in range(0, len(data.scale), size):
                sl = slice(j, j + size)
                all_q = data.state(method, i, genes=sl)
                for panel, ix in enumerate(draws.values()):
                    q = all_q[ix]
                    result[panel, :, sl] = np.stack((q.mean(0), q.var(0), (q == 0).mean(0)))
            np.savez(
                folder / f"{method}-{i}.npz",
                seeds=[int(k[5:]) for k in draws],
                gene_statistics=result,
            )
    # Publish the full-population diagnostics fused with generation, without repeating its sorts.
    import shutil

    shutil.copyfile(data.folder / "marginals.npz", folder / "full-edge-marginals.npz")


def dynamics(data, config, folder):
    edges = np.unique(np.concatenate([v for k, v in data.axes.items() if k.startswith("draw_")]))
    np.save(folder / "edges.npy", edges)
    for method in config["methods"]:
        for i in range(len(data.t)):
            output = {}
            for start in range(0, len(edges), config["edge_block"]):
                ix = edges[start : start + config["edge_block"]]
                for key, value in diagnostics(data, method, ix, i).items():
                    if key not in output:
                        output[key] = np.empty(len(edges), dtype=value.dtype)
                    output[key][start : start + len(ix)] = value
            np.savez_compressed(folder / f"{method}-{i}.npz", **output)


def optional_coherence(data, config, seed, i, folder):
    if not 0 <= i < len(data.t):
        raise ValueError("invalid retained knot")
    edges = np.unique(data.axes[f"draw_{seed}"])
    controls = random_pairs(
        len(edges), config["neighbours"], np.random.SeedSequence([config["random_stream"], seed])
    )
    for m in config["methods"]:
        x = data.state(m, i, edges) / data.scale
        nn = neighbour_indices(x, config["neighbours"])
        v, trans, floor = data.velocity(m, i, edges)
        output = dict(edges=edges, neighbours=edges[nn], controls=edges[controls])
        for label, u in (
            ("full", unit(v, floor)),
            (
                "transverse",
                unit(
                    trans, floor + np.finfo(float).eps * len(data.scale) * np.linalg.norm(v, axis=1)
                ),
            ),
        ):
            for group, pairs in (("local", nn), ("random", controls)):
                output[f"{label}_{group}"], output[f"{label}_{group}_n"] = coherence(u, pairs)
        np.savez(folder / f"{m}.npz", **output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    core = ("validate", "generate", "profiles", "dynamics")
    parser.add_argument("stage", choices=(*core, "profile", "coherence", "check"))
    for key in ("config", "parent-config", "root", "first", "second", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--knot", type=int)
    args = parser.parse_args()
    for key in ("config", "parent_config", "root", "first", "second", "output"):
        setattr(args, key, getattr(args, key).resolve())
    a = args
    if a.root.is_relative_to(a.output) or any(
        a.output.is_relative_to(p) for p in (a.first, a.second, *a.root.glob("ipf-*"))
    ):
        raise ValueError("use separate external storage")
    config = json.loads(a.config.read_text())
    if config["artifact_version"] != 2 or min(config["edge_block"], config["feature_block"]) < 1:
        raise ValueError("invalid revised artifact configuration")
    if a.stage == "coherence" and (a.seed is None or a.knot is None):
        parser.error("coherence requires --seed and --knot")
    receipt_hashes = {}

    def verify_stage(stage):
        path = a.output / stage / "complete.json"
        rec = json.loads(path.read_text())
        if rec["config"] != sha(a.config):
            raise ValueError("configuration mismatch")
        for dep, h in rec["parents"].items():
            verified(a.output / dep / "complete.json", h)
        for name, h in rec["outputs"].items():
            verified(path.parent / name, h)
        receipt_hashes[stage] = sha(path)

    deps = dict(
        validate=(),
        generate=("validate",),
        profile=("validate",),
        profiles=core[:2],
        dynamics=core[:2],
        coherence=core[:2],
        check=core,
    )
    for stage in deps[a.stage]:
        verify_stage(stage)
    if a.stage == "check":
        print("Verified four core stages, upstream receipt links and all retained output hashes.")
        return
    revision = os.environ.get("AXOLOTL_REVISION")
    dirty = os.environ.get("AXOLOTL_DIRTY")
    if not revision or dirty not in ("clean", "dirty"):
        raise ValueError("supply checkout provenance")
    package = Path(__file__).resolve().parent
    source = [
        *package.glob("*.py"),
        package.parent / "copula_mechanisms/pipeline.py",
        *(
            package.parent / "molecular_fidelity" / f
            for f in ("pipeline.py", "copula.py", "sampling.py")
        ),
    ]
    binding = None
    if a.stage in ("validate", "generate", "profile"):
        binding = dict(
            first={
                s: sha(a.first / s / "complete.json")
                for s in ("validate", "generate", "metrics", "calibrate")
            },
            second=sha(a.second / "generate" / "complete.json"),
            parent_config=sha(a.parent_config),
        )
        if (
            a.stage != "validate"
            and binding
            != json.loads((a.output / "validate/complete.json").read_text())["historical"]
        ):
            raise ValueError("frozen parent binding changed")
        study = Study(a)
    folder = a.output / (f"coherence-{a.seed}-{a.knot}" if a.stage == "coherence" else a.stage)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.time()
    if a.stage == "validate":
        study.validate(folder)
    elif a.stage in ("generate", "profile"):
        study.generate(folder, profiling=a.stage == "profile")
    else:
        data = Continuum(a.output)
        if a.stage == "profiles":
            profiles(data, config, folder)
        elif a.stage == "dynamics":
            dynamics(data, config, folder)
        else:
            optional_coherence(data, config, a.seed, a.knot, folder)
    record = dict(
        config=sha(a.config),
        historical=binding,
        parents=receipt_hashes,
        outputs={p.name: sha(p) for p in folder.iterdir()},
        revision=revision,
        dirty=dirty,
        forward_sources=forward_sources(),
        source={str(p.relative_to(package.parent)): sha(p) for p in source},
        command=sys.argv,
        start=start,
        end=time.time(),
        platform=platform.platform(),
        python=sys.version,
        versions={k: version(k) for k in ("numpy", "scipy", "torch")},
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
