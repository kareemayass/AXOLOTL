"""Verify the released IPF archive and save a private, aligned trajectory input."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def ordered_hash(values):
    """Hash original UTF-8 values prefixed by their unsigned 64-bit lengths."""
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def stratified_test(grades, cell_types, *, seed):
    """Allocate the nearest global tenth by largest remainder, then sample each stratum."""
    if grades.ndim != 1 or grades.shape != cell_types.shape or len(grades) < 2:
        raise ValueError("expected aligned nonempty grade and cell-type vectors")
    groups = {}
    for row, key in enumerate(zip(grades.tolist(), cell_types.tolist(), strict=True)):
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    sizes = {key: len(groups[key]) for key in keys}
    quota = {key: sizes[key] // 10 for key in keys}
    remaining = (len(grades) + 5) // 10 - sum(quota.values())
    for key in sorted(keys, key=lambda key: (-(sizes[key] % 10), key))[:remaining]:
        quota[key] += 1
    rng = np.random.Generator(np.random.PCG64(seed))
    held_out = np.zeros(len(grades), dtype=bool)
    for key in keys:
        selected = rng.choice(groups[key], quota[key], replace=False)
        held_out[selected] = True
    return held_out


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _strings(node, h5py):
    if isinstance(node, h5py.Group):
        levels = node["categories"].asstr()[:]
        codes = node["codes"][:]
        if codes.dtype.kind != "i" or np.any((codes < 0) | (codes >= len(levels))):
            raise ValueError(f"missing or invalid categorical codes in {node.name}")
        values = levels[codes]
    else:
        values = node.asstr()[:]
    if values.ndim != 1 or not all(isinstance(v, str) and v for v in values):
        raise ValueError(f"expected nonempty strings in {node.name}")
    return np.asarray(values, dtype=str)


def prepare(source, expected_hash, out, seed):
    """Read only latent coordinates and the axes needed to identify the experiment."""
    import h5py

    actual = file_hash(source)
    if actual != expected_hash:
        raise ValueError("source SHA-256 differs from the verified archive")
    with h5py.File(source, "r") as data:
        obs, var = data["obs"], data["var"]
        cell_ids = _strings(obs[obs.attrs["_index"]], h5py)
        feature_ids = _strings(var[var.attrs["_index"]], h5py)
        grade = _strings(obs["stage"], h5py)
        condition = _strings(obs["Disease.Ident"], h5py)
        cell_type = _strings(obs["final.ident"], h5py)
        donor = obs["Subject.ID"][:]
        z = data["obsm/z"][:]
        x = data["X"]
        expression_shape = tuple(x.attrs["shape"]) if isinstance(x, h5py.Group) else x.shape
    n, g = len(cell_ids), len(feature_ids)
    if len(set(cell_ids)) != n or len(set(feature_ids)) != g:
        raise ValueError("duplicate cell or feature identifiers")
    if z.shape != (n, 64) or z.dtype != np.float64 or not np.isfinite(z).all():
        raise ValueError("released obsm/z must be finite with its original float64 axes")
    if donor.dtype.kind != "i" or donor.shape != (n,):
        raise ValueError("expected the original aligned integer subject identifiers")
    if expression_shape != (n, g) or any(len(v) != n for v in (grade, cell_type, condition)):
        raise ValueError("annotation, expression, and latent axes must align")
    if set(grade) != {"0", "1", "2", "3"} or set(condition[grade == "0"]) != {"Control"}:
        raise ValueError("unexpected manuscript grade or control labels")
    if set(condition[grade != "0"]) != {"IPF"} or "FibroblastAlveolar" not in cell_type:
        raise ValueError("unexpected IPF or alveolar annotations")
    held_out = stratified_test(grade, cell_type, seed=seed)
    directory = out.resolve()
    directory.mkdir(mode=0o700)
    panel = directory / "private_population.npz"
    np.savez(
        panel,
        z=z,
        cell_ids=cell_ids,
        feature_ids=feature_ids,
        grade=grade,
        cell_type=cell_type,
        donor=donor,
        held_out=held_out,
    )
    aggregate = []
    for stage, label in sorted(set(zip(grade.tolist(), cell_type.tolist(), strict=True))):
        selected = (grade == stage) & (cell_type == label)
        aggregate.append(
            {
                "grade": stage,
                "cell_type": label,
                "train": int((selected & ~held_out).sum()),
                "held_out": int((selected & held_out).sum()),
            }
        )
    manifest = {
        "input": str(source.resolve()),
        "input_sha256": actual,
        "population_sha256": file_hash(panel),
        "z_path": "obsm/z",
        "z_sha256": hashlib.sha256(z.tobytes(order="C")).hexdigest(),
        "z_dtype": z.dtype.str,
        "z_shape": list(z.shape),
        "ordered_cell_sha256": ordered_hash(cell_ids),
        "ordered_feature_sha256": ordered_hash(feature_ids),
        "train_ordered_cell_sha256": ordered_hash(cell_ids[~held_out]),
        "held_out_ordered_cell_sha256": ordered_hash(cell_ids[held_out]),
        "ordered_hash_format": "sha256-u64be-utf8-v1",
        "train": int((~held_out).sum()),
        "held_out": int(held_out.sum()),
        "seed": seed,
        "generator": "NumPy PCG64",
        "strata": aggregate,
        "stage_field": "stage",
        "cell_type_field": "final.ident",
        "donor_field": "Subject.ID",
        "donor_used_for_split": False,
        "h5py": h5py.__version__,
        "numpy": np.__version__,
    }
    (directory / "partition.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    prepare(args.source, args.expected_sha256, args.out, args.seed)


if __name__ == "__main__":
    main()
