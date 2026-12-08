"""Evaluate stored-coordinate trajectories on an explicit training pilot or held-out cohort."""

import argparse
import json
import os
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from prepare_ipf_trajectory import file_hash
from run_ipf_trajectory import FIBROBLAST, _measure, _read_tensors, _source_provenance, _write_json

from axolotl.conditional_interpolant import LinearInterpolant
from axolotl.geometry import RBFGeometry
from axolotl.metric_flow_matching import MLPVelocityField, VelocityFieldConfig
from axolotl.ode_integration import RK4Config, integrate
from axolotl.optimal_transport import ExactOT, global_coupling
from axolotl.trajectory_evaluation import (
    gaussian_mmd,
    geometry_progress,
    nearest_neighbours,
    reference_bandwidth,
)


def _draw(rng, rows, size):
    if len(rows) < size:
        raise ValueError(f"requested {size} matched rows from {len(rows)} eligible rows")
    return np.sort(rng.choice(rows, size=size, replace=False))


def _coupled_targets(x, y, rng):
    coupling = global_coupling(x, y, solver=ExactOT(1_000_000, 1e-9, 1))
    weights = coupling.probabilities.numpy()
    sources, targets = coupling.rows.numpy(), coupling.columns.numpy()
    boundaries = np.searchsorted(sources, np.arange(len(x) + 1))
    choices = np.empty(len(x), dtype=np.int64)
    for row, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        probability = weights[start:stop]
        choices[row] = rng.choice(targets[start:stop], p=probability / probability.sum())
    return choices, coupling.metadata


def _summary(values):
    q = torch.quantile(values.double(), values.new_tensor((0.25, 0.5, 0.75)).double())
    return dict(zip(("q25", "median", "q75"), q.tolist(), strict=True))


def _neighbours(q, z, ref, fibro, *, query_rows=None):
    exclude = None
    if query_rows is not None:
        pooled = {row: i for i, row in enumerate(ref.tolist())}
        exclude = torch.tensor([pooled.get(row, -1) for row in query_rows.tolist()])
    found = nearest_neighbours(q, z[ref], k=30, exclude=exclude)
    membership = torch.from_numpy(fibro[ref])
    return {
        str(k): {
            "mean_distance": _summary(found.distances[:, :k].mean(1)),
            "alveolar_fraction": _summary(membership[found.indices[:, :k]].double().mean(1)),
        }
        for k in (5, 15, 30)
    }


def _distribution_protocol(z, reference, source_n, seed, n, repeats):
    rng = np.random.default_rng(seed)
    source_samples = _draw(rng, np.arange(source_n), n)
    bandwidth_rows = np.concatenate([_draw(rng, group, n) for group in reference])
    scale = reference_bandwidth(z[bandwidth_rows])
    bandwidths = tuple(scale * feature for feature in (0.5, 1, 2))
    refs = [_draw(rng, group, n) for group in reference]
    real = []
    sample_rows = []
    for group in reference:
        repeated, samples = [], []
        for _ in range(repeats):
            rows = rng.choice(group, size=n * 2, replace=False)
            one, two = np.sort(rows[:n]), np.sort(rows[n:])
            samples.append(np.stack((one, two)))
            repeated.append(_mmd_record(z[one], z[two], bandwidths))
        real.append(repeated)
        sample_rows.append(samples)
    return (
        bandwidths,
        source_samples,
        refs,
        real,
        {
            "mmd_source_positions": source_samples,
            "bandwidth_rows": bandwidth_rows,
            "mmd_reference_rows": np.stack(refs),
            "mmd_real_pair_rows": np.array(sample_rows),
        },
    )


def _mmd_record(x, y, bandwidths):
    result = gaussian_mmd(x, y, bandwidths=bandwidths)
    return {"squared": result.squared, "mean_squared": result.mean_squared}


def _trajectory_grid(x, geometry, model, linear_target, increments, convergence):
    if model is None:
        displacement = linear_target - x

        def velocity(_t, states):
            if states.shape != x.shape:
                raise ValueError("linear velocity requires the original paired row order")
            return displacement

        def states_at(times):
            return LinearInterpolant().position(times[:, None], x, linear_target)
    else:
        velocity = model

        def states_at(times):
            return integrate(
                vector_field=model,
                initial_states=x,
                times=times,
                solver=RK4Config(1 / 128),
                batch_size=128,
            ).states

    geometry_records = []
    previous = None
    out = {}
    for samples in convergence:
        times = torch.linspace(0, 1, samples, dtype=x.dtype)
        states = states_at(times)
        (
            progress,
            timing,
        ) = _measure(
            geometry_progress,
            times,
            states,
            vector_field=velocity,
            geometry=geometry,
            increments=increments,
            batch_size=None if model is None else 128,
        )
        difference = (
            float((progress.evaluation_times - previous).abs().max())
            if previous is not None
            else None
        )
        geometry_records.append(
            {
                "grid_size": samples,
                "mean_length": float(progress.mean_absolute_length[-1]),
                "max_evaluation_time_change": difference,
                **timing,
            }
        )
        previous = progress.evaluation_times
        for name in ("times", "normalized_progress", "mean_absolute_length", "evaluation_times"):
            out[f"grid{samples}_{name}"] = getattr(progress, name).numpy()
    evaluated = states_at(progress.evaluation_times)
    return (
        evaluated,
        progress,
        {
            "grid_convergence": geometry_records,
            "euclidean_length": _summary(progress.euclidean_length),
            "riemannian_length": _summary(progress.geometric_length),
            "riemannian_energy": _summary(progress.energy),
        },
        out,
    )


def evaluate(args):
    run_started = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(mode=0o700)
    _source_provenance(args.out)
    cohort = args.cohort
    is_pilot = cohort == "training-pilot"
    fit = args.fit
    partition = args.partition
    saved = json.loads((partition / "partition.json").read_text())
    panel = partition / "private_population.npz"
    config = json.loads((fit / "configuration.json").read_text())
    if (
        file_hash(panel) != saved["population_sha256"]
        or config["partition_sha256"] != saved["population_sha256"]
    ):
        raise ValueError("partition or model input identity mismatch")
    with np.load(panel, allow_pickle=False) as data:
        z = torch.from_numpy(data["z"])
        use = ~data["held_out"] if is_pilot else data["held_out"]
        fibro, grades = data["cell_type"] == FIBROBLAST, data["grade"]
    rng = np.random.default_rng(args.seed)
    source_pool = np.flatnonzero(use & fibro & (grades == "3"))
    healthy_pool = np.flatnonzero(use & fibro & (grades == "0"))
    sources = _draw(rng, source_pool, args.source_size)
    construction = _draw(rng, healthy_pool, args.linear_targets)
    use[sources] = False
    use[construction] = False
    all_reference, alv_reference = np.flatnonzero(use), np.flatnonzero(use & fibro)
    by_grade = [np.flatnonzero(use & fibro & (grades == str(grade))) for grade in range(4)]
    if is_pilot:
        all_reference = _draw(rng, all_reference, min(len(all_reference), 8192))
        alv_reference = _draw(rng, alv_reference, min(len(alv_reference), 4096))
    x = z[sources]
    choices, linear_ot = _coupled_targets(x, z[construction], rng)
    y = z[construction[choices]]
    geometry_state = _read_tensors(fit / "geometry.npz")
    geometry_state["_extra_state"] = json.loads((fit / "geometry.json").read_text())["metadata"]
    geometry = RBFGeometry.from_state_dict(geometry_state)
    paths = {"ot_linear": None}
    if is_pilot or args.include_pilot_flows:
        for name in ("ot_cfm", "mfm"):
            model = json.loads((fit / f"{name}.json").read_text())["model"]
            model["hidden_dims"] = tuple(model["hidden_dims"])
            field = MLPVelocityField(VelocityFieldConfig(**model), device=x.device, dtype=x.dtype)
            field.load_state_dict(_read_tensors(fit / f"{name}.npz"))
            paths[name] = field.eval()

    all_real = _draw(rng, all_reference, min(len(all_reference), 256))
    alv_real = _draw(rng, alv_reference, min(len(alv_reference), 256))
    retained = {
        "source_rows": sources,
        "linear_construction_rows": construction,
        "linear_sampled_target_rows": construction[choices],
        "all_reference_rows": all_reference,
        "alveolar_reference_rows": alv_reference,
        "all_empirical_rows": all_real,
        "alveolar_empirical_rows": alv_real,
    }
    start = perf_counter()
    empirical = {
        "all_on_all": _neighbours(z[all_real], z, all_reference, fibro, query_rows=all_real),
        "alveolar_on_all": _neighbours(z[alv_real], z, all_reference, fibro, query_rows=alv_real),
        "alveolar_on_alveolar": _neighbours(
            z[alv_real], z, alv_reference, fibro, query_rows=alv_real
        ),
    }
    report = {
        "cohort": cohort,
        "seed": args.seed,
        "mmd_estimator": "quadratic_u",
        "increment_count": args.increments,
        "linear_coupling": linear_ot,
        "empirical": empirical,
        "empirical_nn_seconds": perf_counter() - start,
        "training_input_sha256": file_hash(fit / "configuration.json"),
        "artifact_hashes": {
            artifact: file_hash(fit / artifact)
            for artifact in ("geometry.json", "geometry.npz", "ot_cfm.npz", "mfm.npz")
            if (fit / artifact).is_file()
        },
        "ode": {"method": "RK4", "step_size": 1 / 128, "batch_size": 128},
        "counts": {
            "sources": len(sources),
            "linear_construction": len(construction),
            "all_reference": len(all_reference),
            "alveolar_nn_reference": len(alv_reference),
            "alveolar_reference_by_grade": [len(g) for g in by_grade],
            "unique_sampled_linear_targets": len(np.unique(choices)),
        },
        "methods": {},
    }
    bandwidths, process, refs, real_mmd, mmd_rows = _distribution_protocol(
        z,
        by_grade,
        len(x),
        args.seed + 1,
        args.mmd_size,
        args.mmd_repetitions,
    )
    report["mmd"] = {
        "bandwidths": bandwidths,
        "real_by_grade": real_mmd,
        "sample_size": args.mmd_size,
        "repeats": args.mmd_repetitions,
        "seed": args.seed + 1,
    }
    retained.update(mmd_rows)
    for name, model in paths.items():
        states, progress, metrics, times = _trajectory_grid(
            x,
            geometry,
            model,
            y,
            args.increments,
            args.grids,
        )
        retained.update({f"{name}_{key}": value for key, value in times.items()})
        retained[f"{name}_trajectory"] = states.numpy()
        metrics["frames"] = []
        for j, state in enumerate(states):
            start = perf_counter()
            frame = {
                "progress": j / args.increments,
                "time": float(progress.evaluation_times[j]),
                "geometric_mean_arc_length": float(progress.mean_absolute_length[-1])
                * j
                / args.increments,
                "all": _neighbours(state, z, all_reference, fibro),
                "alveolar": _neighbours(state, z, alv_reference, fibro),
                "nn_seconds": perf_counter() - start,
            }
            start = perf_counter()
            frame["mmd_by_grade"] = [
                _mmd_record(state[process], z[ref], bandwidths) for ref in refs
            ]
            frame["mmd_seconds"] = perf_counter() - start
            metrics["frames"].append(frame)
        report["methods"][name] = metrics
        _write_json(args.out / "metrics.json", report)
    np.savez(args.out / "private_evaluation.npz", **retained)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["completed"] = True
    report["runtime"] = {
        "seconds": perf_counter() - run_started,
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
    }
    _write_json(args.out / "metrics.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("training-pilot", "held-out"))
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--source-size", type=int, required=True)
    parser.add_argument("--linear-targets", type=int, required=True)
    parser.add_argument("--increments", type=int, required=True)
    parser.add_argument("--grids", type=int, nargs="+", required=True)
    parser.add_argument("--mmd-size", type=int, default=128)
    parser.add_argument("--mmd-repetitions", type=int, default=20)
    parser.add_argument("--include-pilot-flows", action="store_true")
    args = parser.parse_args()
    if (
        min(args.source_size, args.linear_targets, args.increments, args.mmd_repetitions) < 1
        or args.mmd_size < 2
        or args.grids != sorted(set(args.grids))
        or args.grids[0] < 2
    ):
        parser.error("require positive sample counts and strictly increasing grids of at least two")
    os.umask(0o077)
    evaluate(args)


if __name__ == "__main__":
    main()
