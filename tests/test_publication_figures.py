"""Asset-independent tests for the companion publication renderer.

Can run beside the module before installation or as a repository test.
"""

import csv
import importlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    p = importlib.import_module("axolotl.experiments.molecular_fidelity.publication_figures")
except ModuleNotFoundError as exc:
    if exc.name not in ("axolotl", "axolotl.experiments.molecular_fidelity.publication_figures"):
        raise
    p = importlib.import_module("publication_figures")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fixture(root):
    """Synthetic arrays of the correct shape, not scientific results."""
    run = root / "run"
    source = root / "source"
    source.mkdir()
    (source / "figures.py").write_text("# historical fixture\n")
    config = root / "config.json"
    config.write_text("{}\n")
    binding = {"config": p.sha256(config), "source": {"figures.py": p.sha256(source / "figures.py")}, "root": str(root), "revision": "synthetic", "dirty": "clean"}
    for name in p.STAGES:
        (run / name).mkdir(parents=True)
    rng = np.random.default_rng(1212)
    rows = []
    for seed in p.SEEDS:
        variance = rng.lognormal(-0.45, 0.8, p.N_GENES)
        variance[:6] = [0, 0.001, 6, 10, 16, 20]
        total = rng.normal(27200, 5400, p.N_CELLS).clip(5000)
        zero = rng.beta(3, 27, p.N_CELLS)
        for i, method in enumerate(p.METHODS):
            w1 = rng.gamma(2.8, (0.09 if i in (0, 4) else 0.18) / 2.8, p.N_GENES)
            vv = variance * (0.97 if i == 0 else 0.94 if i == 4 else 0.5) * rng.lognormal(0, 0.23, p.N_GENES)
            vv[2:6] = 0.8
            tt = rng.normal(29200 if i in (0, 1, 4) else 27800, 7600 if i == 4 else 4500, p.N_CELLS).clip(5000)
            zz = rng.beta(3, 34, p.N_CELLS) if i in (0, 4) else rng.beta(1, 95, p.N_CELLS) if i == 1 else np.zeros(p.N_CELLS)
            np.savez(run / "metrics" / f"{seed}-{method}.npz", gene_w1=w1, variance=vv, reference_variance=variance, total=tt, zero=zz, reference_total=total, reference_zero=zero)
            rows.append(dict(seed=seed, method=method, gene_w1=w1.mean(), variance_ratio=vv.sum()/variance.sum(), total_w1=np.mean(abs(np.sort(tt)-np.sort(total))), zero_w1=np.mean(abs(np.sort(zz)-np.sort(zero))), energy=(0.42 if i == 0 else 0.46 if i == 4 else 1.98)+rng.normal(0,0.015)))
    write_csv(run / "metrics/scores.csv", rows)
    write_csv(run / "calibrate/scores.csv", [dict(seed=524000+i, fold="pool", gene_w1=rng.uniform(.033,.037), variance_ratio=rng.uniform(.98,1.02), total_w1=rng.uniform(130,550), zero_w1=rng.uniform(.001,.005), energy=rng.uniform(.085,.098)) for i in range(100)])
    panels = [f"pool{i}" for i in range(3)] + [f"donor{i}" for i in range(15)]
    contractions = []
    for name in panels:
        pool = name.startswith("pool")
        for alpha in (1.0, .9, .706257743320383, .5):
            gap = 1-alpha**2
            contractions.append(dict(panel=name, alpha=alpha, gene_w1=.035+.22*gap+(0 if pool else .13), variance_ratio=alpha**2, total_w1=260+2600*gap+(0 if pool else 4000), zero_w1=.0025 if alpha==1 else .1, energy=.09+8.5*gap**2+(0 if pool else 1.5), support50=51-22*gap, support90=61-30*gap, coverage50=51-7*gap, coverage90=60-8*gap))
    write_csv(run / "contraction/scores.csv", contractions)
    (run / "aggregate/benchmark.csv").write_text("fixture\n")
    for name in p.STAGES:
        stage = run / name
        outputs = {f.name:p.sha256(f) for f in stage.iterdir() if f.is_file()}
        (stage / "complete.json").write_text(json.dumps(dict(binding=binding, outputs=outputs)))
    return run, config, source


class PublicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.run_dir, cls.config, cls.source = fixture(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_receipts_and_schema(self):
        verified = p.verify_inputs(self.run_dir, self.config, self.source)
        self.assertIn("metrics/521209-Dep-Copula.npz", verified["verified_outputs"])
        data = p.load_data(self.run_dir)
        self.assertEqual(data.cells["Dep-Copula"]["total"].shape, (20480,))
        self.assertEqual(data.genes["OT-Linear"]["variance"].shape, (2484,))
        self.assertEqual(len(data.contraction), 18)

    def test_tampering_fails(self):
        for path in (self.config, self.source / "figures.py", self.run_dir / "metrics/scores.csv"):
            original = path.read_bytes()
            try:
                path.write_bytes(original+b"\n")
                with self.assertRaises(ValueError):
                    p.verify_inputs(self.run_dir, self.config, self.source)
            finally:
                path.write_bytes(original)

    def test_paths_and_invalid_values(self):
        with self.assertRaises(ValueError):
            p.checked_path(self.source, "../config.json")
        for x in ([0, np.nan], [-1, 1], [0, 2]):
            with self.assertRaises(ValueError):
                p.vector(x, 2, "zero", 1)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting environment required")
    def test_ecdf_ties(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        try:
            p.ecdf(ax, np.array([0.,0.,1.,2.]))
            np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0.,.5,.75,1.])
        finally:
            plt.close(fig)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "plotting environment required")
    def test_render(self):
        out = Path(self.tmp.name) / "render"
        out.mkdir()
        p.render(p.load_data(self.run_dir), out)
        self.assertEqual(len(list(out.glob("*.svg"))), 12)
        self.assertEqual(len(list(out.glob("*.png"))), 12)



if __name__ == "__main__":
    unittest.main(verbosity=2)
