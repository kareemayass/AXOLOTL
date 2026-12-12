"""Synthetic regression for matched development population sampling."""

import unittest

import numpy as np

from axolotl.experiments.molecular_fidelity.sampling import donor_weights, midpoint_draws


class MolecularFidelitySamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = (np.arange(3), np.arange(3, 5), np.arange(5, 8))
        self.donors = np.array(list("aabbccdd"))
        self.mass = np.array([0.2, 0.5, 0.3])

    def test_matches_archived_independent_streams(self):
        draw = midpoint_draws(*self.rows, self.donors, self.mass, seed=521209, size=27)
        for method in ("mix", "edges"):
            rng = np.random.default_rng(521209)
            a = rng.choice(self.rows[0], 27, p=[0.25, 0.25, 0.5])
            b = rng.choice(self.rows[1], 27, p=[0.5, 0.5])
            if method == "mix":
                np.testing.assert_array_equal(draw.mixture, np.where(rng.random(27) < 0.5, b, a))
            else:
                np.testing.assert_array_equal(draw.edges, rng.choice(3, 27, p=self.mass))
        ref = np.random.default_rng(521309).choice(self.rows[2], 27, p=[0.5, 0.25, 0.25])
        np.testing.assert_array_equal(draw.reference, ref)

    def test_rejects_invalid_data(self):
        with self.assertRaises(ValueError):
            midpoint_draws(*self.rows, self.donors, self.mass / 2, seed=1, size=3)
        with self.assertRaises(ValueError):
            donor_weights(np.array(["", "a"]))
        with self.assertRaises(ValueError):
            midpoint_draws(*self.rows[:2], self.rows[0], self.donors, self.mass, seed=1, size=3)
