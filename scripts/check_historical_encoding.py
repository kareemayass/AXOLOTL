"""Opt-in read-only parity check on the archived historical encoding pilot."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from axolotl.adapters.historical_unagi import aggregate_rows, load_encoder, released_latent
from axolotl.replay import verified_file


def historical_encoder(reports, assets):
    provenance = reports / "latent-semantics-20261117-01"
    return load_encoder(
        loader=reports
        / "pretrained-validation-20261117-01/source_snapshot/pretrained_inference.py",
        source=provenance / "upstream_source/model-623b975f6fd8039797b337b5de0247535b32784b.py",
        checkpoint=assets / "model_save/mes_4.pth",
        inventory=provenance / "checkpoint_inventory.json",
        lock=provenance / "macos_inference_proposal.lock",
    )


def csr_rows(group, indices, *, graph=False):
    """Read only requested CSR rows; remap graph columns to the retained context."""
    pointers = group["indptr"][:]
    columns = []
    values = []
    offsets = [0]
    for index in indices:
        entries = slice(pointers[index], pointers[index + 1])
        cols = group["indices"][entries]
        vals = group["data"][entries]
        if graph:
            mask = np.isin(cols, indices)
            cols = np.searchsorted(indices, cols[mask])
            vals = vals[mask]
        columns.append(cols)
        values.append(vals)
        offsets.append(offsets[-1] + len(cols))
    width = len(indices) if graph else group.attrs["shape"][1]
    return torch.sparse_csr_tensor(
        offsets,
        np.concatenate(columns).astype(np.int64),
        np.concatenate(values),
        size=(len(indices), width),
        check_invariants=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "reports", "assets"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    enc = historical_encoder(args.reports, args.assets)
    bundle = args.results / "ipf-encoder-consistent-populations-20261207-01"
    release = verified_file(
        args.assets / "dataset.h5ad",
        "86205c6923fed80be31e7db6f71ff6a33d2d7bb6b4c6a49aca2b6da9fb392068",
    )
    with (
        np.load(
            verified_file(
                bundle / "inputs.npz",
                "f0c732547c87bae7dcb809d2a6ed2ca9b6d2044529257831d2ac75d3409e4192",
            ),
            allow_pickle=False,
        ) as p,
        h5py.File(release, "r") as data,
    ):
        obs = data["obs"][data["obs"].attrs["_index"]].asstr()[:]
        genes = data["var"][data["var"].attrs["_index"]].asstr()[:]
        indices = np.unique(p["panel0"])
        rows = p["rows"][indices]
        np.testing.assert_array_equal(obs[rows], p["cell_ids"][indices])
        graph = data["obsp/gcn_connectivities"]
        pointers = graph["indptr"][:]
        context = np.unique(
            np.concatenate([rows, *[graph["indices"][pointers[i] : pointers[i + 1]] for i in rows]])
        )
        q = aggregate_rows(
            csr_rows(data["X"], context),
            csr_rows(graph, context, graph=True),
            np.searchsorted(context, rows),
            observations=obs[context],
            graph_observations=obs[context],
            genes=genes,
            expected_genes=p["genes"],
        )
        err = (q - torch.from_numpy(p["q"][indices])).abs().max().item()
        z = released_latent(enc, q)
        released = (z - torch.from_numpy(p["z"][indices])).norm(dim=1).max().item()
        if err >= 1e-10 or released >= 1e-4:
            raise ValueError(f"aggregate or released-coordinate discrepancy: {err}, {released}")
        print(
            f"{len(rows)} observed endpoints; aggregate max abs {err:.12g}; released max L2 {released:.12g}"
        )


if __name__ == "__main__":
    main()
