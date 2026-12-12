"""Bounded synthetic molecular fidelity fixtures, independent of scientific assets."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import wasserstein_distance

from axolotl.characterization.evaluation import compare
from axolotl.experiments.molecular_fidelity.copula import midpoint
from axolotl.marginals import intervals


class MolecularFidelityMetricTests(unittest.TestCase):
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

    def test_frozen_midpoint_with_independent_scalar_cdf(self):
        # Identical endpoints, finite-width smoothing and nonzero centre corrections.
        x = np.array([0.0, 0.0, 1.0, 2.0])
        w = np.array([0.1, 0.2, 0.3, 0.4])
        a, b = intervals(x, w)
        np.testing.assert_allclose(a, [0, 0, 0.3, 0.6])
        np.testing.assert_allclose(b, [0.3, 0.3, 0.6, 1])

        def cdf(n, left, right, mass, s, positions, out):
            for i, v in enumerate(positions):
                points = [(v - k) / s for k in np.r_[left, right]]

                def conditional(z, v=v):
                    return (1 - abs(z)) * (
                        mass @ np.clip((v - s * z - left) / (right - left), 0, 1)
                    )

                out[i] = quad(conditional, -1, 1, points=[0] + [z for z in points if -1 < z < 1])[0]
            return mass.sum()

        args = (x, x, w, np.linspace(0, 0.2, 36), 0, 2484, cdf)
        result = midpoint(*args)
        np.testing.assert_array_equal(result, midpoint(*args))
        # Frozen production molecular.py + native cdf.cpp on this synthetic fixture.
        np.testing.assert_allclose(
            result, [0.0, 0.0, 1.0039944566212369, 1.9994992916786412], rtol=0, atol=1e-12
        )
        self.assertTrue(np.all(np.isfinite(result) & (result >= 0)))
