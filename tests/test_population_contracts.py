"""Synthetic population and marginal equivalence checks."""

import unittest
from dataclasses import replace

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.auxiliary import assigned_ranks, sample_auxiliaries
from axolotl.marginals import (
    empirical_quantile,
    hurdle_quantile,
    intervals,
    midranks,
    positive_quantile,
)
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation


class PopulationContracts(unittest.TestCase):
    def test_population_alignment(self):
        a = ExpressionPopulation(
            torch.ones(2, 2), ("b", "a"), ("y", "x"), torch.tensor([0.25, 0.75])
        )
        b = ExpressionPopulation(
            torch.ones(3, 2), ("c", "d", "e"), a.features, torch.tensor([0.5, 0.5, 0.0])
        )
        plan = CouplingSupport.from_coupling(
            coo_matrix([[0.25, 0.0, 0.0], [0.25, 0.5, 0.0]]), a.observations, b.observations
        )
        plan.validate_populations(a, b, mass_tolerance=0)
        for invalid in (
            replace(a, features=("x", "y")),
            replace(a, observations=("a", "b")),
            replace(a, weights=a.weights.flip(0)),
        ):
            with self.assertRaises(ValueError):
                plan.validate_populations(invalid, b, mass_tolerance=0)
        with self.assertRaises(ValueError):
            replace(a, encoded=torch.ones(3, 1), coordinate_system="released")
        with self.assertRaises(ValueError):
            replace(plan, target=plan.target.flip(0))

    def test_weighted_law(self):
        x = np.array([2.0, 0.0, 2.0, 1.0, 3.0])
        w = np.array([0.125, 0.25, 0.375, 0.25, 0.0])
        lo, hi = intervals(x, w)
        np.testing.assert_array_equal(lo, [w[x < v].sum() for v in x])
        np.testing.assert_array_equal(hi, [w[x <= v].sum() for v in x])
        np.testing.assert_array_equal(midranks(x, w), [0.75, 0.125, 0.75, 0.375, 1.0])
        np.testing.assert_array_equal(
            empirical_quantile(x, w, np.array([0.0, 0.25, 0.5, 1.0])), [0.0, 0.0, 1.0, 2.0]
        )
        with self.assertRaises(ValueError):
            intervals(x, w * 2)

    def test_terminal_zero_mass(self):
        x = np.array([0.0, 1.0, 2.0])
        for second in (0.5000000000005, 0.4999999999995):
            w = np.array([0.5, second, 0.0])
            lower, upper = intervals(x, w)
            np.testing.assert_array_equal(lower, [0.0, 0.5, 1.0])
            np.testing.assert_array_equal(upper, [0.5, 1.0, 1.0])
            np.testing.assert_array_equal(empirical_quantile(x, w, np.array([1.0])), [1.0])

    def test_unresolved_positive_mass(self):
        x = np.array([0.0, 1.0, 2.0])
        for w in (
            np.array([0.5, 0.5000000000005, 1e-14]),
            np.array([0.5, 0.5, 1e-20]),
            np.array([0.5, 1e-20, 0.5]),
        ):
            with self.subTest(w=w):
                with self.assertRaisesRegex(ValueError, "unresolved"):
                    intervals(x, w)
                with self.assertRaisesRegex(ValueError, "unresolved"):
                    empirical_quantile(x, w, np.array([1.0]))

        # A representable tiny tail remains eligible, without a minimum mass threshold.
        w = np.array([0.5, 0.5 - 1e-14, 1e-14])
        lower, upper = intervals(x, w)
        self.assertLess(lower[-1], upper[-1])
        np.testing.assert_array_equal(empirical_quantile(x, w, np.array([1.0])), [2.0])

    def test_tied_rows_share_one_probability_interval(self):
        x = np.array([1.0, 1.0, 2.0])
        w = np.array([0.5, 1e-20, 0.5])
        np.testing.assert_array_equal(intervals(x, w)[1], [0.5, 0.5, 1.0])
        np.testing.assert_array_equal(empirical_quantile(x, w, np.array([0.5, 1.0])), [1.0, 2.0])

    def test_hurdle(self):
        x = np.array([0.0, 1.0, 1.0, 3.0])
        u = assigned_ranks(*intervals(x, np.full(4, 0.25)), np.array([0.5, 0.25, 0.75, 0.5]))
        f = positive_quantile(x, u, 0.25)
        self.assertEqual(f.derivative()(0), 0)
        g = positive_quantile(np.zeros_like(x), u, 1.0)
        np.testing.assert_allclose(hurdle_quantile(0.0, u, (0.25, 1.0), (f, g)), x)
        np.testing.assert_allclose(
            hurdle_quantile(0.5, np.array([0.0, 0.625, 1.0]), (0.25, 1.0), (f, g)), [0.0, 0.0, 1.5]
        )
        with self.assertRaises(ValueError):
            positive_quantile(x, np.array([0.0, 0.5, 0.5, 0.9]), 0.25)

    def test_persistent_draws(self):
        xi, noise = sample_auxiliaries(5, np.random.default_rng(3), np.random.default_rng(4))
        for offset in (0.0, 0.5):
            a = np.full(5, offset)
            np.testing.assert_array_equal(assigned_ranks(a, a + 0.5, xi), offset + xi * 0.5)
        self.assertTrue((abs(noise) <= 1).all())
        np.testing.assert_array_equal(xi, np.random.default_rng(3).random(5))
        other = np.random.default_rng(4)
        np.testing.assert_array_equal(noise, other.random(5) - other.random(5))
