"""Replay the historical molecular feasibility workflow (latent-chord approximation)."""

import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

import axolotl
from axolotl.geometry import EuclideanGeometry, RBFGeometry
from axolotl.molecular.optimization import historical_optimize_path
from axolotl.molecular.paths import (
    historical_chord_measures,
    historical_chord_progress,
    reference_scale,
    sample_path,
    sample_progress,
    straight_path,
)
from axolotl.molecular.population import MolecularPopulation, encode_states
from axolotl.optimal_transport import (
    ConditionalTransport,
    ExactOT,
    SinkhornOT,
    nearest_coupling,
    squared_euclidean_cost,
)
from axolotl.perturbation_evaluation.aggregate import (
    AggregateResponse,
    aggregate_response,
    evaluate_aggregate,
    healthy_radius,
    molecular_residual,
)
from axolotl.perturbation_evaluation.contracts import identifiers
from axolotl.replay import external_file, verified_file, verified_member


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(folder, name, **arrays):
    np.savez_compressed(
        folder / name,
        **{k: v.detach().numpy() if isinstance(v, torch.Tensor) else v for k, v in arrays.items()},
    )


def artifact(spec, root):
    if "bundle" in spec:
        catalog = json.loads(
            (Path(__file__).resolve().parents[1] / "replay/bundles.json").read_text()
        )
        return verified_member(root, catalog, spec["bundle"], spec["file"])
    return verified_file(external_file(root, spec["file"]), spec["sha256"])


def indices(rows, n):
    rows = np.asarray(rows)
    if (
        rows.ndim != 1
        or not len(rows)
        or rows.dtype.kind not in "iu"
        or rows.min() < 0
        or rows.max() >= n
    ):
        raise ValueError("invalid ordered population selection")
    return rows


def previous(folder, stage):
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["stage"] != stage or not manifest["completed"]:
        raise ValueError("incomplete or incompatible preceding stage")
    for name, h in manifest["outputs"].items():
        verified_file(external_file(folder, name), h)
    return manifest


def path_series(source, target, encoder, geometry, scale, cfg):
    print(
        "Historical feasibility replay: geometry uses latent chords, not continuous energy.",
        file=sys.stderr,
    )
    settings = cfg["path"]
    nodes = settings["nodes"]
    if settings["method"] == "straight":
        knots = straight_path(source, target, nodes)
        diagnostics = {}
    elif settings["method"] == "optimized":
        lo, hi = torch.minimum(source, target), torch.maximum(source, target)
        opt = historical_optimize_path(
            source,
            target,
            encoder,
            geometry,
            nodes=nodes,
            scale=scale,
            lower=lo,
            upper=hi,
            molecular_weight=settings["weight"],
            budget=settings["updates"],
            tolerance=settings["tolerance"],
        )
        knots = opt.molecular
        diagnostics = {
            "objective": opt.objective,
            "projected_gradient": opt.projected_gradient,
            "updates": opt.updates,
        }
    else:
        raise ValueError("unknown path method")
    levels = source.new_tensor(settings["levels"])
    mode = settings["progress"]
    if mode == "geometric":
        sampled = historical_chord_progress(
            knots, encoder, geometry, scale, grid_nodes=settings["arc_nodes"], levels=levels
        )
        times, q, z = sampled.times, sampled.molecular, sampled.latent
    elif mode == "molecular":
        steps = historical_chord_measures(knots, encoder, geometry, scale).molecular_steps
        sampled = sample_progress(knots, encoder, steps=steps, levels=levels)
        times, q, z = sampled.times, sampled.molecular, sampled.latent
    elif mode == "parameter":
        times = levels.expand(len(source), -1)
        q = sample_path(knots, times)
        z = encode_states(q, encoder)
    else:
        raise ValueError("unknown progress coordinate")
    return (
        q,
        z,
        dict(
            knots=knots,
            encoded_knots=encode_states(knots, encoder),
            times=times,
            levels=levels,
            **diagnostics,
        ),
    )


def paths(args, cfg, out, dependencies):
    def resolve(key):
        f = artifact(cfg[key], args.results)
        dependencies[key] = digest(f)
        return f

    with np.load(resolve("population"), allow_pickle=False) as data:
        Q = torch.from_numpy(data["q"])
        genes = tuple(data["genes"])
        ids = data["cell_ids"]
        ref = data["reference"]
        healthy = indices(ref[cfg["healthy_reference"]], len(Q))
        refrows = indices(ref[cfg["scale_references"]].ravel(), len(Q))
        scale = (
            reference_scale(Q[refrows]) if cfg["scale"] == "reference_sd" else torch.ones_like(Q[0])
        )
        if cfg["scale"] not in ("reference_sd", "unit"):
            raise ValueError("unknown scale")
        allnames = data["names"].tolist()
        identifiers(ids, "population observations")
        identifiers(genes, "genes")
        identifiers(allnames, "input signatures")
        names = identifiers(cfg["signatures"], "selected signatures")
        signs = torch.from_numpy(data["signs"][[allnames.index(n) for n in names]]).to(Q)
        doses = cfg["strengths"]
        if args.stage == "landscape":
            if cfg["pairing"] == "saved":
                with np.load(resolve("pairs")) as pairs:
                    a, b = pairs[cfg["panel"]]
            elif cfg["pairing"] == "ordered":
                a, b = cfg["source_rows"], cfg["target_rows"]
            else:
                raise ValueError("unknown endpoint pairing")
            a, b = indices(a, len(Q)), indices(b, len(Q))
            start, end = Q[a], Q[b]
            src_ids, end_ids = ids[a], ids[b]
        else:
            prev = previous(args.previous, "evaluate")
            dependencies["previous_manifest"] = digest(args.previous / "manifest.json")
            if prev["dependencies"]["population"] != dependencies["population"]:
                raise ValueError("recovery population differs from evaluated landscape")
            sel = cfg["selection"]
            with np.load(args.previous / f"position-{sel['position']}.npz") as frame:
                if "selection_archive" in cfg:
                    with np.load(resolve("selection_archive")) as frozen:
                        selected = frozen["sel"]
                        historical_destinations = frozen["healthy"]
                else:
                    selected = sel["rows"]
                rows = indices(selected, len(frame["q"]))
                start = torch.from_numpy(frame["q"][rows])
                src_ids = frame["source_ids"][rows]
                weights = frame["conditional_" + sel["law"]][rows]
                if not np.array_equal(frame["target_ids"], ids[healthy]):
                    raise ValueError("healthy identities or order differ")
                if sel["destination"] == "modal":
                    choice = weights.argmax(1)
                elif sel["destination"] == "sample":
                    rng = np.random.Generator(np.random.PCG64(sel["seed"]))
                    choice = [rng.choice(len(w), p=w / w.sum()) for w in weights]
                elif sel["destination"] in ("explicit", "archived"):
                    if sel["destination"] == "archived":
                        if "selection_archive" not in cfg:
                            raise ValueError(
                                "archived destinations require a verified selection archive"
                            )
                        lookup = {int(v): i for i, v in enumerate(healthy)}
                        choice = np.array([lookup[int(v)] for v in historical_destinations])
                    else:
                        choice = indices(sel["target_positions"], len(healthy))
                    if len(choice) != len(rows) or np.any(
                        weights[np.arange(len(rows)), choice] <= 0
                    ):
                        raise ValueError("destination outside conditional support")
                else:
                    raise ValueError("unknown destination rule")
                end = Q[healthy[choice]]
                end_ids = ids[healthy[choice]]
                if "selection_archive" in cfg and not np.array_equal(
                    healthy[choice], historical_destinations
                ):
                    raise ValueError("destination identity differs from frozen selection")
    if cfg["encoder"] == "historical":
        from check_historical_encoding import historical_encoder

        from axolotl.adapters.historical_unagi import PINS, released_latent

        encoder = partial(released_latent, historical_encoder(args.reports, args.assets))
        dependencies["historical_binding"] = PINS
    elif cfg["encoder"] == "synthetic_square" and cfg.get("synthetic_fixture") is True:
        encoder = torch.square
    else:
        raise ValueError("unknown encoder")
    if cfg["geometry"] == "rbf":
        with np.load(resolve("geometry_state")) as state:
            payload = {k: torch.from_numpy(v) for k, v in state.items()}
        payload["_extra_state"] = json.loads(resolve("geometry_metadata").read_text())["metadata"]
        geometry = RBFGeometry.from_state_dict(payload).eval().requires_grad_(False)
    elif cfg["geometry"] == "euclidean":
        geometry = EuclideanGeometry()
    else:
        raise ValueError("unknown geometry")
    q, z, info = path_series(start, end, encoder, geometry, scale, cfg)
    save(
        out,
        "path.npz",
        **info,
        q=q,
        z=z,
        source_ids=src_ids,
        endpoint_ids=end_ids,
        endpoint_q=end,
        healthy_q=Q[healthy],
        healthy_z=encode_states(Q[healthy], encoder),
        healthy_ids=ids[healthy],
        genes=genes,
        names=names,
        strengths=doses,
        signatures=signs,
        scale=scale,
    )
    if args.stage == "recovery":
        if "programme_archive" in cfg:
            sets = json.loads(resolve("programme_archive").read_text())["sets"]
            programmes = {k: v["represented"] for k, v in sets.items() if len(v["represented"]) > 1}
        else:
            programmes = cfg["programmes"]
        profiles = []
        for markers in programmes.values():
            positions = [genes.index(g) for g in markers]
            if not positions or len(set(positions)) != len(positions):
                raise ValueError("expected a nonempty unique represented programme")
            profiles.append(q[:, :, positions].mean(-1))
        profiles = torch.stack(profiles)
        increments = profiles.diff(dim=2)
        save(
            out,
            "profiles.npz",
            profiles=profiles,
            increments=increments,
            net=profiles[:, :, -1] - profiles[:, :, 0],
            total_variation=increments.abs().sum(dim=2),
            programmes=list(programmes),
            source_ids=src_ids,
            endpoint_ids=end_ids,
        )
    for k in range(q.shape[1]):
        pop = MolecularPopulation(q[:, k], z[:, k], tuple(src_ids), genes)
        results = {}
        for j, dose in enumerate(doses):
            for i, sign in enumerate(signs):
                r = aggregate_response(pop, encoder, genes=genes, signature=sign, strength=dose)
                key = f"d{j}_s{i}"
                results[key + "_dq"] = r.molecular
                results[key + "_dz"] = r.latent
                if args.stage == "recovery":
                    goals = {"endpoint": end - pop.q}
                    if k + 1 < q.shape[1]:
                        goals["next"] = q[:, k + 1] - pop.q
                    for name, goal in goals.items():
                        _, before, after = molecular_residual(r.molecular, goal, scale=scale)
                        results[key + "_" + name + "_before"] = before
                        results[key + "_" + name + "_after"] = after
        save(out, f"response-{k}.npz", **results)


def evaluate(args, cfg, out, dependencies):
    manifest = previous(args.previous, "landscape")
    dependencies.update(
        population=manifest["dependencies"]["population"],
        previous_manifest=digest(args.previous / "manifest.json"),
    )
    with np.load(args.previous / "path.npz") as path:
        ids = tuple(path["source_ids"])
        genes = tuple(path["genes"])
        target = MolecularPopulation(
            torch.from_numpy(path["healthy_q"]),
            torch.from_numpy(path["healthy_z"]),
            tuple(path["healthy_ids"]),
            genes,
        )
        q, z = torch.from_numpy(path["q"]), torch.from_numpy(path["z"])
        names, doses = path["names"], path["strengths"]
    exact_solver = ExactOT(**cfg["exact"])
    radius = healthy_radius(target.z, cfg["radius_quantile"])
    for k in range(q.shape[1]):
        source = MolecularPopulation(q[:, k], z[:, k], ids, genes)
        cost = squared_euclidean_cost(source.z, target.z)
        balanced = ConditionalTransport(source, target, exact_solver.solve(cost))
        if k == 0:
            initial = balanced
        plan = balanced.plan
        minimum = (cost[plan.rows, plan.columns] * plan.probabilities).sum().item()
        laws = {"balanced": balanced}
        for law in cfg["controls"]:
            if law == "fixed":
                laws[law] = initial.with_fixed_correspondence(source)
            elif law == "entropy":
                solver = SinkhornOT(
                    regularization=cfg["entropy_factor"] * minimum, **cfg["entropy"]
                )
                laws[law] = ConditionalTransport(source, target, solver.solve(cost))
            elif law == "nearest":
                mass = cost.new_full((len(q),), 1 / len(q))
                laws[law] = ConditionalTransport(
                    source,
                    target,
                    nearest_coupling(cost, mass, mass_tolerance=cfg["exact"]["marginal_tolerance"]),
                )
            else:
                raise ValueError("unknown control")
        frame = dict(
            q=source.q,
            z=source.z,
            source_ids=ids,
            target_ids=target.observations,
            target_q=target.q,
            target_z=target.z,
            radius=radius,
            names=names,
            strengths=doses,
        )
        with np.load(args.previous / f"response-{k}.npz") as responses:
            for name, law in laws.items():
                weights = torch.zeros_like(cost)
                for i in range(len(q)):
                    pos, prob = law.destinations(i)
                    weights[i, pos] = prob
                frame["conditional_" + name] = weights
                frame[name + "_mass"] = law.source_mass
                frame.update(
                    {name + "_" + key: value for key, value in asdict(law.objectives()).items()}
                )
                for j in range(len(doses)):
                    for i in range(len(names)):
                        key = f"d{j}_s{i}"
                        response = AggregateResponse(
                            source,
                            torch.from_numpy(responses[key + "_dq"]),
                            torch.from_numpy(responses[key + "_dz"]),
                        )
                        metrics = evaluate_aggregate(
                            law,
                            response,
                            radius=radius,
                            rematch_solver=exact_solver if name == "balanced" else None,
                            coverage_tolerance=cfg["coverage_tolerance"],
                        )
                        # Full residual vectors reconstruct from retained objective and response.
                        metrics["residual_norm"] = metrics.pop("molecular_residual").norm(dim=1)
                        for metric in ("source_mass", "molecular_objective"):
                            metrics.pop(metric)
                        frame.update({name + "_" + key + "_" + m: v for m, v in metrics.items()})
        save(out, f"position-{k}.npz", **frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("landscape", "evaluate", "recovery"))
    for name in ("config", "results", "reports", "assets", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=name in ("config", "results", "out"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.stage != cfg["stage"] or (args.stage != "landscape" and args.previous is None):
        parser.error("configuration stage or preceding output missing")
    started = datetime.now(timezone.utc).isoformat()
    os.umask(0o077)
    args.out.mkdir(mode=0o700)
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    dependencies = {}
    if args.stage == "evaluate":
        evaluate(args, cfg, args.out, dependencies)
    else:
        paths(args, cfg, args.out, dependencies)
    repo = Path(__file__).resolve().parents[1]
    package = Path(axolotl.__file__).resolve().parent
    locks = {p.name: digest(p) for p in (repo / "environment").glob("cpu-*.lock")}
    scripts = [Path(__file__).resolve(), repo / "scripts/check_historical_encoding.py"]
    git_dir = repo / ".git"
    head = (git_dir / "HEAD").read_text().strip() if git_dir.is_dir() else None
    if head and head.startswith("ref: "):
        ref = git_dir / head[5:]
        head = ref.read_text().strip() if ref.is_file() else None
    manifest = dict(
        stage=args.stage,
        workflow_semantics="historical molecular feasibility replay; latent-chord approximation",
        config=cfg,
        dependencies=dependencies,
        command=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        torch=torch.__version__,
        numpy=np.__version__,
        pot=version("POT") if args.stage == "evaluate" else None,
        source_sha256={str(f.relative_to(repo)): digest(f) for f in scripts},
        imported_package_sha256={
            str(f.relative_to(package)): digest(f) for f in package.rglob("*.py")
        },
        candidate_core_locks=locks,
        checkout_head=head,
        dirty_state="unverified; source bytes fingerprinted",
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        device="cpu",
        torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        thread_environment={
            k: os.getenv(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        completed=True,
        outputs={f.name: digest(f) for f in args.out.glob("*.npz")},
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
