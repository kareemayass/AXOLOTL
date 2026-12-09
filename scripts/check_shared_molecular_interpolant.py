"""Bounded comparison with the frozen CPU checkpoint and saved held-out readouts."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from check_historical_encoding import historical_encoder

from axolotl.adapters.historical_unagi import released_latent
from axolotl.conditional_interpolant import InterpolantConfig
from axolotl.geometry import EuclideanGeometry, RBFGeometry
from axolotl.molecular.energy import Energy, integrate_energy, straight_state
from axolotl.molecular.interpolant import MolecularInterpolant
from axolotl.molecular.objective import sampled_objective
from axolotl.replay import verified_member


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "reports", "assets"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay = Path(__file__).resolve().parents[1] / "replay"
    cfg = json.loads((replay / "shared_molecular_interpolant.json").read_text())

    def member(name, bundle=cfg["bundle"]):
        return verified_member(args.results, cfg["inputs"], bundle, name)

    catalog = json.loads((replay / "bundles.json").read_text())
    workflow = json.loads((replay / "workflows/landscape.json").read_text())

    def artifact(key):
        spec = workflow[key]
        return verified_member(args.results, catalog, spec["bundle"], spec["file"])

    with np.load(artifact("geometry_state"), allow_pickle=False) as state:
        payload = {k: torch.from_numpy(v) for k, v in state.items()}
    payload["_extra_state"] = json.loads(artifact("geometry_metadata").read_text())["metadata"]
    metric = RBFGeometry.from_state_dict(payload).eval().requires_grad_(False)
    encoder = partial(released_latent, historical_encoder(args.reports, args.assets))
    with np.load(member("design.npz"), allow_pickle=False) as design:
        edge = int(design["test"][0])
        rows = design["pairs"][edge]
        scale = torch.from_numpy(design["scale"])
        ids = design["ids"][rows]
        genes = design["genes"]
    landscape = "ipf-weighted-straight-landscape-20261209-01"
    with np.load(member("axes.npz", landscape), allow_pickle=False) as axes:
        np.testing.assert_array_equal(axes["genes"], genes)
        np.testing.assert_array_equal(axes["ids"][rows], ids)
    q = np.load(member("aggregates.npy", landscape), allow_pickle=False, mmap_mode="r")
    a, b = torch.from_numpy(q[rows]).split(1)
    with np.load(member("eval-index.npz"), allow_pickle=False) as index:
        pos = int(np.flatnonzero(index["unique"] == edge).item())
    with np.load(member("normalizers.npz"), allow_pickle=False) as saved:
        ref = saved["values"][edge]
        panels = int(saved["panels"][edge])
    t = scale.new_tensor([0.5])
    with torch.no_grad():
        for k, g in enumerate((EuclideanGeometry(), metric)):
            model = MolecularInterpolant(
                scale,
                InterpolantConfig(
                    latent_dim=len(scale),
                    hidden_dims=tuple(cfg["hidden"]),
                    seed=cfg["seed"],
                    activation=cfg["activation"],
                ),
                epsilon=cfg["epsilon"],
            )
            with np.load(member(f"model-{k}.npz"), allow_pickle=False) as state:
                model.load_state_dict({name: torch.from_numpy(v) for name, v in state.items()})
            model.eval().requires_grad_(False)
            base = integrate_energy(straight_state, a, b, encoder, g, scale, order=8, panels=panels)
            archived = scale.new_tensor([ref[1 - k], ref[2]])
            torch.testing.assert_close(
                torch.cat([base.latent, base.molecular]), archived, rtol=1e-10, atol=1e-10
            )
            _, u, z, v = model.encoded_state(t, a, b, encoder)
            with np.load(member(f"eval-{k}.npz"), allow_pickle=False) as saved:
                torch.testing.assert_close(
                    z[0], torch.from_numpy(saved["z"][pos, 8]), rtol=0, atol=1e-10
                )
            loss = sampled_objective(
                model,
                t,
                a,
                b,
                encoder,
                g,
                Energy(archived[:1], archived[1:]),
                molecular_weight=cfg["weight"],
            )
            expected = (
                g.squared_norm(z, v) / archived[0]
                + cfg["weight"] * (u / scale).square().sum(-1) / archived[1]
            )
            torch.testing.assert_close(loss, expected.mean(), rtol=1e-10, atol=1e-10)
            print(
                f"model {k}: held-out midpoint and normalizers passed; instantaneous loss {loss.item():.12g}"
            )


if __name__ == "__main__":
    main()
