"""Synthetic checks of the five-gene post hoc diagnostic."""

import unittest

import numpy as np
from scipy.stats import wasserstein_distance

from axolotl.experiments.total_expression_exclusion import compare, totals


class TotalExpressionTests(unittest.TestCase):
    def test_paired_decomposition_and_wasserstein(self):
        rng = np.random.default_rng(126)
        x, y = rng.integers(0, 20, (2, 21, 9)).astype(float)
        cols = np.array([1, 3, 5, 7, 2])
        out = compare(totals(x, cols), totals(y, cols))
        reduced = [np.delete(m, cols, axis=1).sum(1) for m in (x, y)]
        self.assertAlmostEqual(out["full_w1"], wasserstein_distance(x.sum(1), y.sum(1)))
        self.assertAlmostEqual(out["reduced_w1"], wasserstein_distance(*reduced))
        self.assertAlmostEqual(
            out["full_mean_gap"], out["five_gene_mean_gap"] + out["reduced_mean_gap"]
        )
        self.assertAlmostEqual(
            out["change_percent"], 100 * (out["reduced_w1"] / out["full_w1"] - 1)
        )

    def test_cancellation_and_invalid_inputs(self):
        x = np.zeros((2, 6))
        y = x.copy()
        x[:, 0] = 2
        y[:, 5] = 2
        ix = np.arange(5)
        out = compare(totals(x, ix), totals(y, ix))
        self.assertTrue(np.isnan(out["change_percent"]))
        self.assertTrue(np.isnan(out["five_gene_percent_of_signed_gap"]))
        self.assertEqual(out["change_units"], 2)
        with self.assertRaises(ValueError):
            totals(x, np.array([1, 1]))
