"""Synthetic mathematical and historical replay checks for Experiment 3."""

import unittest

import numpy as np
from scipy.integrate import quad

from axolotl.experiments.copula_mechanisms.forward import anchored_midpoints
from axolotl.experiments.molecular_dynamics.forward import prepare
from axolotl.experiments.molecular_dynamics.numerics import (
    coherence,
    derivative,
    geometry,
    neighbour_indices,
    random_pairs,
)
from axolotl.experiments.molecular_dynamics.pipeline import grids, marginal


def scalar_cdf(n, left, right, w, s, x, out):
    for i, v in enumerate(x):
        cuts = (v - np.r_[left, right]) / s
        out[i] = quad(
            lambda z, v=v: (1 - abs(z)) * (w @ np.clip((v - s * z - left) / (right - left), 0, 1)),
            -1.0,
            1.0,
            points=[0.0, *cuts[(cuts > -1) & (cuts < 1)]],
        )[0]
    return w.sum()


class DynamicsTests(unittest.TestCase):
    def test_nested_nonuniform_grid_and_stationary_directions(self):
        levels = grids([0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0])
        self.assertEqual([len(g) for g in levels], [7, 13, 25])
        for grid in levels:
            for i, t in enumerate(grid):
                v, _ = derivative(
                    grid, i, lambda k, grid=grid: np.array([[grid[k] ** 2, grid[k]], [4.0, 4.0]])
                )
                np.testing.assert_allclose(v, [[2 * t, 1.0], [0.0, 0.0]], atol=2e-14)
        c = np.array([[1.0, 0.0], [0.0, 0.0]])
        stats, u, trans = geometry(c, c, np.zeros(2), np.zeros(2))
        self.assertEqual(stats["cosine"][0], 1)
        self.assertTrue(np.isnan(u[1]).all())
        self.assertTrue(np.isnan(trans).all())
        np.testing.assert_array_equal(coherence(trans, np.array([[1], [0]]))[1], [0, 0])

    def test_distinct_edge_ties_and_controls(self):
        x = np.array([[0.0], [0.0], [1.0], [2.0]])
        pairs = neighbour_indices(x, 2, block=1)
        np.testing.assert_array_equal(pairs[2], [0, 1])
        self.assertFalse((pairs == np.arange(4)[:, None]).any())
        r = random_pairs(4, 2, 32)
        np.testing.assert_array_equal(r, random_pairs(4, 2, 32))
        self.assertTrue(np.all(r[:, 0] != r[:, 1]))
        self.assertFalse((r == np.arange(4)[:, None]).any())

    def test_forward_endpoints_midpoint_and_odd_mode(self):
        x = np.array([0.0, 0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0, 1.0])
        w = np.array([0.1, 0.2, 0.3, 0.4])
        ctx = np.zeros((4, 16))
        theta = np.zeros((52, 2))
        theta[:, 0] = np.linspace(-1, 1, 52)
        args = x, y, w, 1.0, ctx, theta, 0, 2484
        path = prepare(*args)
        for t, expected in ((0.0, x), (1.0, y)):
            for q in path.evaluate(t, w, scalar_cdf):
                np.testing.assert_allclose(q, expected, atol=1e-13)
        mid = path.evaluate(0.5, w, scalar_cdf)
        for got, old in zip(mid[1:], anchored_midpoints(*args, scalar_cdf), strict=True):
            np.testing.assert_allclose(got, old, atol=1e-13)
        theta[:, 1] = np.linspace(-100, 100, 52)
        new = prepare(*args)
        np.testing.assert_allclose(new.evaluate(0.5, w, scalar_cdf)[2], mid[2], atol=1e-13)
        self.assertGreater(
            np.max(
                abs(new.evaluate(0.25, w, scalar_cdf)[2] - path.evaluate(0.25, w, scalar_cdf)[2])
            ),
            0,
        )
        m = marginal(x, w, path, 0.0, 1.0, [256, 512])
        self.assertAlmostEqual(m["zero_error"], 0.0)
        self.assertAlmostEqual(m["raw_mean"], w @ x)


class ArtifactTests(unittest.TestCase):
    def test_standalone_reconstruction_and_panel_statistics(self):
        import tempfile
        from pathlib import Path

        from axolotl.experiments.molecular_dynamics.artifact import Continuum, diagnostics
        from axolotl.experiments.molecular_dynamics.pipeline import profiles

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("validate", "generate", "profiles"):
                (root / name).mkdir()
            times = grids([0, 0.125, 0.25, 0.5, 0.75, 0.875, 1])[-1]
            q = np.arange(18, dtype=float).reshape(6, 3)
            src = np.array([0, 0, 2])
            dst = np.array([3, 4, 5])
            draw = np.array([0, 1, 1, 2])
            scale = np.array([1.0, 2.0, 3.0])
            np.save(root / "validate/endpoint-expression.npy", q)
            np.savez(
                root / "validate/axes.npz",
                progress=times,
                scale=scale,
                source_index=src,
                target_index=dst,
                draw_123=draw,
            )
            curve = np.array([1.0, 2.0, 4.0])
            for i, t in enumerate(times):
                line = (1 - t) * q[src] + t * q[dst]
                for name, k in (("Mol-Copula", 1), ("Dep-Copula", 2)):
                    if name == "Dep-Copula" and t in (0.0, 1.0):
                        continue
                    np.save(
                        root / "generate" / f"{name}-{i}.npy", (line + k * t * (1 - t) * curve).T
                    )
            np.savez(root / "generate/marginals.npz", x=np.ones(1))
            data = Continuum(root)
            cfg = dict(methods=["OT-Linear", "Mol-Copula", "Dep-Copula"], feature_block=2)
            profiles(data, cfg, root / "profiles")
            i = 4
            x = data.state("Dep-Copula", i)
            with np.load(root / "profiles" / f"Dep-Copula-{i}.npz") as f:
                np.testing.assert_allclose(f["gene_statistics"][0, 1], x[draw].var(0))
            v, trans, _ = data.velocity("Dep-Copula", i)
            chord = (q[dst] - q[src]) / scale
            np.testing.assert_allclose(v, chord + 2 * (1 - 2 * times[i]) * curve / scale)
            np.testing.assert_allclose(np.sum(trans * chord, axis=1), 0.0, atol=1e-12)
            stat = diagnostics(data, "Dep-Copula", np.arange(3), i)
            np.testing.assert_allclose(stat["delta_13_25"], 0.0, atol=1e-12)
            np.testing.assert_array_equal(data.state("Dep-Copula", 0), q[src])
