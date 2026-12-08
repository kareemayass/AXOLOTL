"""Run bounded CPU feasibility for the released-coordinate IPF trajectory comparison."""

import argparse
import json
import os
import platform
import resource
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from prepare_ipf_trajectory import file_hash, ordered_hash

from axolotl.conditional_interpolant import (
    InterpolantConfig,
    LearnedInterpolant,
    LinearInterpolant,
    TrainingConfig,
    fit_interpolant,
)
from axolotl.geometry import RBFConfig, RBFGeometry
from axolotl.metric_flow_matching import MLPVelocityField, VelocityFieldConfig, fit_velocity_field
from axolotl.ode_integration import Dopri5Config, RK4Config, integrate
from axolotl.optimal_transport import Coupling, ExactOT, global_coupling

FIBROBLAST = "FibroblastAlveolar"


def _subset(rows, limit, *, seed):
    if limit is None or len(rows) <= limit:
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, limit, replace=False))


def _write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n")


def _measure(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, {
        "seconds": perf_counter() - start,
        "process_peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
    }


def _save_tensors(path, values, **extra):
    np.savez(
        path,
        **{
            name: v.detach().cpu().numpy()
            for name, v in values.items()
            if isinstance(v, torch.Tensor)
        },
        **extra,
    )


def _read_tensors(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {name: torch.from_numpy(arrays[name]) for name in arrays.files}


def _restore(path, manifest, *, transport_hashes=None):
    config = json.loads((path / "configuration.json").read_text())
    if config["partition_sha256"] != manifest["population_sha256"]:
        raise ValueError("restored artifact was created for a different partition")
    if transport_hashes is not None and config["transport_cell_hashes"] != transport_hashes:
        raise ValueError("restored transport populations do not align in their original order")
    return config


def _training(steps, seed):
    return TrainingConfig(
        batch_size=128,
        learning_rate=0.001,
        max_steps=steps,
        validation_frequency=max(1, steps // 4),
        validation_samples=512,
        patience=None,
        min_improvement=0,
        seed=seed,
    )


def _ode_check(fields, x):
    times = torch.linspace(0, 1, 33, dtype=x.dtype)
    settings = (
        ("dopri_reference", Dopri5Config(1e-9, 1e-11, 4096), 128),
        ("dopri_baseline", Dopri5Config(1e-6, 1e-8, 4096), 128),
        ("dopri_batch", Dopri5Config(1e-6, 1e-8, 4096), 32),
        ("rk4_coarse", RK4Config(1 / 32), 128),
        ("rk4_fine", RK4Config(1 / 128), 128),
    )
    results = {}
    for name, model in fields.items():
        reference = None
        results[name] = {}
        for label, solver, batch_size in settings:
            result, timing = _measure(
                integrate,
                vector_field=model,
                initial_states=x,
                times=times,
                solver=solver,
                batch_size=batch_size,
            )
            if reference is None:
                reference = result.states
            discrepancy = torch.linalg.vector_norm(result.states - reference, dim=-1)
            diagnostics = asdict(result.diagnostics)
            diagnostics.update(
                dtype=str(result.diagnostics.dtype), device=str(result.diagnostics.device)
            )
            results[name][label] = {
                **timing,
                "diagnostics": diagnostics,
                "max_cell_l2": float(discrepancy.max()),
                "mean_endpoint_cell_l2": float(discrepancy[-1].mean()),
            }
    return results


def _source_provenance(out):
    repo = Path(__file__).resolve().parents[1]
    files = sorted((repo / "src/axolotl").rglob("*.py"))
    files += sorted((repo / "scripts").glob("*ipf_*.py"))
    files += [
        repo / "pyproject.toml",
        repo / "environment/cpu-macos-arm64.lock",
        repo / "environment/unagi-provenance.json",
    ]
    files = [f for f in files if "__pycache__" not in f.parts]
    unagi = json.loads((repo / "environment/unagi-provenance.json").read_text())
    git_dir = repo / ".git"
    head = (git_dir / "HEAD").read_text().strip() if git_dir.is_dir() else ""
    if head.startswith("ref: refs/"):
        ref = git_dir / head.removeprefix("ref: ")
        commit = ref.read_text().strip() if ref.is_file() else None
    else:
        commit = head or None
    _write_json(
        out / "provenance.json",
        {
            "command": sys.argv,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "dtype": "float64",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop": torch.get_num_interop_threads(),
            "thread_variables": {
                name: os.getenv(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
            "axolotl_head": commit,
            "dirty_state": "unverified; exact working-source hashes below",
            "unagi_provisional_source_pin": unagi["commit"],
            "source_hashes": {str(f.relative_to(repo)): file_hash(f) for f in files},
        },
    )


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = args.out.resolve()
    out.mkdir(mode=0o700)
    _source_provenance(out)
    manifest = json.loads((args.partition / "partition.json").read_text())
    panel_path = args.partition / "private_population.npz"
    if file_hash(panel_path) != manifest["population_sha256"]:
        raise ValueError("prepared population hash mismatch")
    with np.load(panel_path, allow_pickle=False) as panel:
        train = ~panel["held_out"]
        z = torch.from_numpy(panel["z"])
        labels, grades, ids = panel["cell_type"], panel["grade"], panel["cell_ids"]
    if ordered_hash(ids[train]) != manifest["train_ordered_cell_sha256"]:
        raise ValueError("training population identifiers do not match the partition manifest")
    fibro = labels == FIBROBLAST
    source = np.flatnonzero(train & fibro & (grades == "3"))
    target = np.flatnonzero(train & fibro & (grades == "0"))
    x_rows = _subset(source, args.ot_limit, seed=521002)
    y_rows = _subset(target, args.ot_limit, seed=521003)
    x, y = z[x_rows], z[y_rows]
    transport_hashes = [ordered_hash(ids[x_rows]), ordered_hash(ids[y_rows])]
    solver = ExactOT(max_iterations=1_000_000, marginal_tolerance=1e-9, num_threads=1)
    np.savez(out / "training_rows.npz", source=x_rows, target=y_rows)
    _write_json(
        out / "configuration.json",
        {
            "phase": args.phase,
            "dataset_sha256": manifest["input_sha256"],
            "partition_sha256": manifest["population_sha256"],
            "full_training_counts": [len(source), len(target)],
            "transport_counts": [len(x), len(y)],
            "transport_cell_hashes": transport_hashes,
            "subset_seeds": [521002, 521003],
            "solver": asdict(solver),
            "centroids": args.centroids,
            "geometry_epochs": args.geometry_epochs,
            "steps": args.steps,
            "interpolant_steps": args.interpolant_steps or args.steps,
            "geometry_from": str(args.geometry_from) if args.geometry_from else None,
            "coupling_from": str(args.coupling_from) if args.coupling_from else None,
        },
    )
    if args.phase != "geometry":
        if args.coupling_from:
            path = args.coupling_from
            previous = _restore(path, manifest, transport_hashes=transport_hashes)
            if previous["solver"] != asdict(solver):
                raise ValueError("restored transport solver settings differ")
            payload = _read_tensors(path / "coupling.npz")
            original = json.loads((path / "transport.json").read_text())
            payload.update(
                version=1,
                representation="sparse",
                shape=(len(x), len(y)),
                mass_tolerance=solver.marginal_tolerance,
                metadata={
                    key: original[key]
                    for key in ("solver", "config", "pot_version", "diagnostics", "strategy")
                },
            )
            coupling = Coupling.from_state_dict(payload)
            timing = {"restored_from": str(path), "original_seconds": original["seconds"]}
        else:
            coupling, timing = _measure(global_coupling, x, y, solver=solver)
        _write_json(
            out / "transport.json", {"pair_count": len(x) * len(y), **coupling.metadata, **timing}
        )
        _save_tensors(out / "coupling.npz", coupling.state_dict())
        if args.phase == "ot":
            return
    geom_config = RBFConfig(
        n_centroids=args.centroids,
        kappa=1,
        epsilon=0.001,
        learning_rate=0.01,
        max_epochs=args.geometry_epochs,
        batch_size=512,
        seed=521004,
    )
    if args.geometry_from:
        path = args.geometry_from
        _restore(path, manifest)
        original = json.loads((path / "geometry.json").read_text())
        if original["config"] != asdict(geom_config):
            raise ValueError("restored RBF configuration differs")
        payload = _read_tensors(path / "geometry.npz")
        payload["_extra_state"] = original["metadata"]
        geometry = RBFGeometry.from_state_dict(payload)
        timing = {"restored_from": str(path), "original_seconds": original["seconds"]}
    else:
        geometry, timing = _measure(RBFGeometry.fit, z[train], config=geom_config)
    _write_json(
        out / "geometry.json",
        {"config": asdict(geom_config), "metadata": geometry.get_extra_state(), **timing},
    )
    _save_tensors(out / "geometry.npz", geometry.state_dict())
    if args.phase == "geometry":
        return
    interpolant_config = InterpolantConfig(
        latent_dim=z.shape[1], seed=521005, hidden_dims=(128, 128)
    )
    interpolant = LearnedInterpolant(interpolant_config, device=z.device, dtype=z.dtype)
    report, timing = _measure(
        fit_interpolant,
        interpolant,
        x,
        y,
        coupling=coupling,
        geometry=geometry,
        config=_training(args.interpolant_steps or args.steps, 521006),
    )
    _write_json(out / "interpolant.json", {"model": asdict(interpolant_config), **report, **timing})
    _save_tensors(out / "interpolant.npz", interpolant.state_dict())

    velocity_config = VelocityFieldConfig(
        latent_dim=z.shape[1], seed=521007, hidden_dims=(128, 128)
    )
    fields = {}
    for name, interpolator in (("ot_cfm", LinearInterpolant()), ("mfm", interpolant)):
        model = MLPVelocityField(velocity_config, device=z.device, dtype=z.dtype)
        report, timing = _measure(
            fit_velocity_field,
            model,
            x,
            y,
            interpolant=interpolator,
            coupling=coupling,
            config=_training(args.steps, 521008),
        )
        _write_json(out / f"{name}.json", {"model": asdict(velocity_config), **report, **timing})
        _save_tensors(out / f"{name}.npz", model.state_dict())
        fields[name] = model
    ode_rows = x_rows[:256]
    np.save(out / "ode_rows.npy", ode_rows, allow_pickle=False)
    _write_json(out / "ode.json", _ode_check(fields, z[ode_rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("ot", "geometry", "fit"))
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ot-limit", type=int, required=True)
    parser.add_argument("--centroids", type=int, default=100)
    parser.add_argument("--geometry-epochs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--interpolant-steps", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--geometry-from", type=Path)
    parser.add_argument("--coupling-from", type=Path)
    args = parser.parse_args()
    if min(args.ot_limit, args.centroids, args.geometry_epochs, args.steps, args.threads) < 1 or (
        args.interpolant_steps is not None and args.interpolant_steps < 1
    ):
        parser.error("limits, steps and thread counts must be positive")
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
