"""CLI integration on explicitly synthetic asset-independent arrays."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("numpy"):
    import numpy as np


@unittest.skipUnless(all(find_spec(n) for n in ("numpy", "torch", "ot")), "requires core CPU stack")
class WorkflowTests(unittest.TestCase):
    def test_three_stages_and_private_handoff(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            q = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
            data = root / "fixture.npz"
            np.savez(
                data,
                q=q,
                cell_ids=list("abcdef"),
                genes=["g"],
                reference=[[4, 5], [0, 1]],
                names=["up"],
                signs=[[1.0]],
            )
            base = dict(
                population=dict(
                    file=data.name, sha256=hashlib.sha256(data.read_bytes()).hexdigest()
                ),
                threads=1,
                encoder="synthetic_square",
                synthetic_fixture=True,
                geometry="euclidean",
                scale="unit",
                scale_references=[1],
                healthy_reference=0,
                signatures=["up"],
                strengths=[0.0, 0.1],
                path=dict(method="straight", nodes=5, progress="parameter", levels=[0.0, 0.5, 1.0]),
            )

            def run(stage, config, prior=None):
                out = root / stage
                cfg = root / (stage + ".json")
                cfg.write_text(json.dumps(dict(config, stage=stage)))
                cmd = [
                    sys.executable,
                    "-B",
                    str(repo / "scripts/run_molecular_workflow.py"),
                    stage,
                    "--out",
                    str(out),
                    "--config",
                    str(cfg),
                    "--results",
                    str(root),
                ]
                if prior:
                    cmd += ["--previous", str(prior)]
                subprocess.run(
                    cmd, check=True, capture_output=True, text=True, env=os.environ.copy()
                )
                self.assertTrue(json.loads((out / "manifest.json").read_text())["completed"])
                return out

            path = run(
                "landscape", dict(base, pairing="ordered", source_rows=[0, 1], target_rows=[2, 3])
            )
            with np.load(path / "path.npz") as p:
                np.testing.assert_array_equal(p["z"], p["q"] ** 2)
            ev = json.loads((repo / "replay/workflows/evaluate.json").read_text())
            scored = run("evaluate", ev, path)
            with np.load(scored / "position-1.npz") as p:
                np.testing.assert_allclose(p["conditional_balanced"], np.eye(2))
                np.testing.assert_array_equal(p["balanced_d0_s0_closure"], 0.0)
            recovery = run(
                "recovery",
                dict(
                    base,
                    selection=dict(
                        position=1,
                        rows=[1, 0],
                        law="balanced",
                        destination="explicit",
                        target_positions=[1, 0],
                    ),
                    programmes={"p": ["g"]},
                ),
                scored,
            )
            with (
                np.load(recovery / "path.npz") as p,
                np.load(recovery / "profiles.npz") as profiles,
            ):
                np.testing.assert_array_equal(p["endpoint_ids"], ["f", "e"])
                np.testing.assert_array_equal(p["q"][:, 0, 0], [3, 2])
                np.testing.assert_array_equal(profiles["profiles"][0], p["q"][:, :, 0])
