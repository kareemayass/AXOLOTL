"""Synthetic mathematical checks independent of benchmark applications."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from axolotl.characterization.dynamics import (
    chord_rms,
    coherence,
    derivative,
    distinct_neighbours,
    geometry,
    neighbour_indices,
    random_pairs,
    refinement,
    transverse_velocity,
    verify_derivative,
)
from axolotl.characterization.evaluation import common_mask, compare, pearson_mae
from axolotl.characterization.statistics import (
    association,
    covariance,
    eligible_pairs,
    feature_statistics,
    paired_changes,
    weighted_covariance,
)
from axolotl.continuum import Axes, Continuum, save
from axolotl.copulas.native import build, native_cdf
from axolotl.copulas.population import PopulationPair
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation


class CharacterizationTests(unittest.TestCase):
    def test_laws(self):
        x = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [1.0, 6.0, 0.0], [3.0, 1.0, 0.0]])
        w = np.array([0.1, 0.2, 0.3, 0.4])
        expanded = np.repeat(x, [1, 2, 3, 4], axis=0)
        stats = feature_statistics(x, w)
        np.testing.assert_allclose(stats["mean"], expanded.mean(0))
        np.testing.assert_allclose(stats["variance"], expanded.var(0))
        np.testing.assert_allclose(stats["zero_mass"], [0.1, 0.0, 1.0])
        pooled = weighted_covariance(x, w, labels=None)
        np.testing.assert_allclose(pooled, np.cov(expanded.T, bias=True))
        for labels in (np.array([0, 0, 1, 1]), np.array(["a", "b", "a", "a"])):
            grouped = weighted_covariance(x, w, labels=labels)
            repeated = np.repeat(labels, [1, 2, 3, 4])
            residual = expanded.copy()
            for key in np.unique(labels):
                residual[repeated == key] -= expanded[repeated == key].mean(0)
            np.testing.assert_allclose(grouped, residual.T @ residual / 10, atol=1e-14)
            self.assertFalse(np.allclose(grouped, pooled))
        changes = paired_changes(x, x[::-1], w)
        np.testing.assert_allclose(changes["mean"], w @ (x[::-1] - x))
        np.testing.assert_allclose(
            changes["std"], np.repeat(x[::-1] - x, [1, 2, 3, 4], axis=0).std(0)
        )
        corr = association(pooled)
        np.testing.assert_array_equal(eligible_pairs(pooled), np.isfinite(corr))
        self.assertTrue(np.isnan(corr[2]).all())
        altered = association(covariance(x))
        fixed = common_mask(corr, altered)
        self.assertEqual(fixed.sum(), 1)
        altered[0, 1] = np.nan
        self.assertTrue(np.isnan(pearson_mae(altered, corr, fixed)))
        self.assertFalse(common_mask(corr, altered).any())
        with self.assertRaises(ValueError):
            covariance(x, np.array([1.0, 1.0, np.nan, 2.0]))

    def test_comparisons(self):
        x = np.array([[0.0, 1.0], [2.0, 3.0], [2.0, 3.0]])
        y = np.array([[1.0, 2.0], [3.0, 2.0]])
        w = np.array([0.5, 0.25, 0.25])
        v = np.array([0.25, 0.75])
        scale = np.array([2.0, 0.5])
        opts = dict(features=("a", "b"), reference_features=("a", "b"), scale=scale, block=1)
        a, b = x / scale, y / scale
        scores, detail = compare(x, y, **opts, weights=(w, v), neighbours=None)
        self.assertAlmostEqual(
            scores["energy"], 2 * w @ cdist(a, b) @ v - w @ cdist(a, a) @ w - v @ cdist(b, b) @ v
        )
        np.testing.assert_allclose(detail["gene_w1"], [0.75, 2.0])
        self.assertAlmostEqual(scores["total_w1"], 1.5)
        sampled, d = compare(x, y, **opts, weights=None, neighbours=1)
        self.assertNotEqual(scores["energy"], sampled["energy"])
        np.testing.assert_allclose(d["support"], cdist(a, b).min(1))
        np.testing.assert_allclose(d["coverage"], cdist(a, b).min(0))
        with self.assertRaises(ValueError):
            compare(x, y, **dict(opts, features=("b", "a")), weights=None, neighbours=None)

    def test_dynamics(self):
        for t in (np.linspace(0, 1, 9), np.linspace(0, 1, 9) ** 2):

            def read(i, t=t):
                return np.array([[t[i], t[i] ** 2], [1.0, 1.0]])

            for i in (0, 3, 8):
                expected = np.array([[1.0, 2 * t[i]], [0.0, 0.0]])
                _, ok = verify_derivative(t, i, read, expected, atol=1e-12, rtol=0.0)
                self.assertTrue(ok)
            result = refinement(t, 4, read, endpoints=(read(0), read(8)), strides=(4, 2, 1))
            self.assertLess(result["delta_5_9"].max(), 1e-12)
            self.assertTrue(np.isnan(result["cosine_5_9"][1]))
            v, floor = derivative(t, 4, read)
            c = read(8) - read(0)
            trans = transverse_velocity(v, c, np.zeros(2))
            np.testing.assert_allclose(trans[0] @ c[0], 0, atol=1e-14)
            self.assertTrue(np.isnan(trans[1]).all())
            self.assertAlmostEqual(
                geometry(v, c, floor, np.zeros(2))[0]["speed"][0], np.hypot(1.0, 2 * t[4])
            )
        ids, nn = distinct_neighbours(
            np.array([[2.0], [0.0], [2.0], [1.0]]), np.array([8, 4, 8, 7]), 1
        )
        np.testing.assert_array_equal(ids, [4, 7, 8])
        np.testing.assert_array_equal(nn[:, 0], [1, 0, 1])
        cos, count = coherence(np.array([[1.0, 0.0], [0.0, 1.0], [np.nan, np.nan]]), nn)
        np.testing.assert_array_equal(count, [1, 1, 0])
        self.assertTrue(np.isnan(cos[-1]))

    def test_geometry_rejects_broadcast_axes(self):
        v = np.ones((3, 2))
        floor = np.zeros(3)
        for chord in (v[:1], v[:, :1]):
            with self.assertRaises(ValueError):
                geometry(v, chord, floor, np.zeros(len(chord)))
            with self.assertRaises(ValueError):
                geometry(chord, v, np.zeros(len(chord)), floor)
        for first, second in ((floor[:1], floor), (floor, floor[:1])):
            with self.assertRaises(ValueError):
                geometry(v, v, first, second)

    def test_metadata_mutation_is_isolated(self):
        support = CouplingSupport.from_coupling(
            coo_matrix([[0.25, 0.0], [0.25, 0.5]]), ("a", "b"), ("c", "d")
        )
        with tempfile.TemporaryDirectory() as folder:
            for name, draws in (("full", None), ("panel", np.array([2, 0, 2]))):
                root = Path(folder) / name
                axes = Axes(support, ("x",), np.array([0.0, 0.4, 1.0]), np.array([2.0]), draws)
                save(root, axes, [("x", np.arange(9.0).reshape(3, 3))])
                data = Continuum(root, expected=axes)
                selection = data.selection(coordinates="standardized")
                before = selection.read(data, 1).copy()
                exposed = data.axes
                exposed.scale[0] = 10
                exposed.progress[1] = 0.9
                if exposed.draws is not None:
                    exposed.draws[0] = 1
                exposed.support.source.fill_(0)
                exposed.support.target.fill_(0)
                exposed.support.mass.zero_()
                data.axes.weights[:] = 0
                data.axes.require_match(axes)
                np.testing.assert_array_equal(selection.read(data, 1), before)
                with self.assertRaises(AttributeError):
                    data.axes = exposed

    def test_storage_and_generation(self):
        a = ExpressionPopulation(
            torch.tensor([[0.0, 2.0], [2.0, 1.0]]),
            ("s", "t"),
            ("x", "y"),
            torch.tensor([0.25, 0.75]),
        )
        b = ExpressionPopulation(
            torch.tensor([[1.0, 0.0], [1.0, 2.0], [3.0, 1.0]]),
            ("a", "b", "c"),
            a.features,
            torch.tensor([0.25, 0.25, 0.5]),
        )
        support = CouplingSupport.from_coupling(
            coo_matrix([[0.25, 0.0, 0.0], [0.0, 0.25, 0.5]]), a.observations, b.observations
        )
        pair = PopulationPair(a, b, support, 1e-12)
        axes = Axes(support, a.features, np.linspace(0, 1, 5), np.array([2.0, 0.5]))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            build(root / "kernel.so")
            cdf = native_cdf(root / "kernel.so")

            def columns():
                for name in a.features:
                    path = pair.prepare(
                        "rank_copula", name, np.array([0.2, 0.6, 0.3]), np.array([0.1, -0.2, 0.3])
                    )
                    yield name, np.stack([path.evaluate(t, cdf) for t in axes.progress])

            save(root / "full", axes, columns())
            full = Continuum(root / "full", expected=axes)
            np.testing.assert_allclose(
                full.state(0, coordinates="raw"), a.expression[support.source].numpy()
            )
            np.testing.assert_allclose(
                full.state(4, coordinates="raw"), b.expression[support.target].numpy()
            )
            np.testing.assert_array_equal(full.axes.weights, [0.25, 0.25, 0.5])
            panel = replace(axes, draws=np.array([2, 0, 2, 1]))
            save(
                root / "sample",
                panel,
                (
                    (name, np.stack([full.state(i, coordinates="raw")[:, j] for i in range(5)]))
                    for j, name in enumerate(a.features)
                ),
            )
            sampled = Continuum(root / "sample", expected=panel)
            np.testing.assert_array_equal(sampled.axes.weights, np.full(4, 0.25))
            sel = sampled.selection(
                coordinates="standardized", rows=np.array([2, 0]), features=("y", "x")
            )
            np.testing.assert_allclose(
                sel.read(sampled, 2),
                (full.state(2, coordinates="raw")[[2, 2]] / axes.scale)[:, ::-1],
            )
            with self.assertRaises(ValueError):
                sel.read(full, 2)
            v, _ = derivative(axes.progress, 2, lambda k: sel.read(sampled, k))
            np.testing.assert_array_equal(v[0], v[1])
            for other in (
                panel,
                replace(axes, scale=axes.scale[::-1]),
                replace(axes, progress=axes.progress**2),
                replace(axes, features=("y", "x")),
                replace(axes, support=replace(support, source_ids=("t", "s"))),
            ):
                with self.assertRaises(ValueError):
                    Continuum(root / "full", expected=other)
            with self.assertRaises(ValueError):
                full.state(1, coordinates="unknown")
            with self.assertRaises(ValueError):
                full.axes.require_match(
                    replace(axes, support=replace(support, mass=support.mass.flip(0)))
                )
            with self.assertRaises(ValueError):
                sampled.axes.require_match(replace(panel, draws=panel.draws[::-1]))
            with self.assertRaises(ValueError):
                save(root / "bad", replace(axes, features=("y", "x")), columns())
            self.assertFalse((root / "bad" / "complete").exists())

    def test_against_scalar_estimators(self):
        rng = np.random.default_rng(42)
        x, y = [rng.integers(0, 6, (18, 4)).astype(float) for _ in range(2)]
        scale = np.array([1.0, 2.0, 3.0, 4.0])
        s, d = compare(
            x,
            y,
            scale=scale,
            features=tuple("abcd"),
            reference_features=tuple("abcd"),
            weights=None,
            neighbours=15,
        )
        a, b = x / scale, y / scale
        ab = np.linalg.norm(a[:, None] - b, axis=2)
        within = [np.linalg.norm(z[:, None] - z, axis=2).mean() for z in (a, b)]
        self.assertAlmostEqual(s["energy"], 2 * ab.mean() - sum(within))
        np.testing.assert_allclose(
            d["gene_w1"], [wasserstein_distance(u, v) for u, v in zip(a.T, b.T, strict=True)]
        )
        self.assertAlmostEqual(s["variance_ratio"], a.var(0).sum() / b.var(0).sum())
        self.assertAlmostEqual(
            s["support90"], np.quantile(np.sort(ab, axis=1)[:, :15].mean(1), 0.9)
        )
        self.assertAlmostEqual(s["coverage50"], np.median(np.sort(ab, axis=0)[:15].mean(0)))
        self.assertAlmostEqual(s["total_w1"], wasserstein_distance(x.sum(1), y.sum(1)))
        self.assertAlmostEqual(
            s["zero_w1"], wasserstein_distance((x == 0).mean(1), (y == 0).mean(1))
        )
        with self.assertRaises(ValueError):
            compare(
                x,
                np.zeros_like(y),
                scale=scale,
                features=tuple("abcd"),
                reference_features=tuple("abcd"),
                weights=None,
                neighbours=None,
            )

    def test_conditioning_and_signed_programme_variance(self):
        x = np.array(
            [[1.0, 3.0, 7.0], [3.0, 1.0, 7.0], [7.0, 9.0, 7.0], [8.0, 8.0, 7.0], [9.0, 7.0, 7.0]]
        )
        labels = np.array([0, 0, 1, 1, 1])
        scale = np.array([2.0, 3.0, 4.0])
        c = covariance(x / scale, labels)
        expected = sum(
            np.cov(x[labels == i].T, bias=True) * np.sum(labels == i) / len(x) for i in [0, 1]
        )
        np.testing.assert_allclose(c * np.outer(scale, scale), expected, atol=1e-14)
        self.assertTrue(np.isnan(association(c)[2]).all())
        raw = c[:2, :2] * np.outer(scale[:2], scale[:2])
        diag, cross, total = raw.trace(), 2 * raw[0, 1], raw.sum()
        self.assertGreater(diag, 0)
        self.assertAlmostEqual(cross, -diag)
        self.assertAlmostEqual(total, 0)
        np.testing.assert_allclose(covariance(x), np.cov(x.T, bias=True))
        with self.assertRaises(ValueError):
            covariance(x, labels[:-1])

    def test_midpoint_chord_inside_endpoint_range(self):
        x = np.array([[0.25, 1.0], [1.0, 2.0]])
        chord = np.array([[0.5, 1.0], [1.0, 2.0]])
        np.testing.assert_allclose(chord_rms(x, chord, np.array([0.5, 1.0])), [0.5 / np.sqrt(2), 0])

    def test_nested_nonuniform_grid_and_stationary_directions(self):
        levels = [np.linspace(0, 1, n) ** 2 for n in (7, 13, 25)]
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
