"""Asset-independent synthetic checks of Experiment 2 statistics and frozen forwards."""

import unittest

import numpy as np
from scipy.integrate import quad

from axolotl.characterization.dynamics import chord_rms
from axolotl.characterization.statistics import association, covariance
from axolotl.experiments.copula_mechanisms.forward import anchored_midpoints
from axolotl.experiments.copula_mechanisms.statistics import programme


class MechanismTests(unittest.TestCase):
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
        diag, cross, total = programme(c, scale, np.array([0, 1]))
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

    def test_anchor_and_selected_midpoint(self):
        # Direct integration of a triangular density convolved with uniform intervals.
        def cdf(n, left, right, w, s, positions, out):
            for i, v in enumerate(positions):
                breaks = [0] + [z for z in (v - np.r_[left, right]) / s if -1 < z < 1]
                out[i] = quad(
                    lambda z, v=v: (1 - abs(z))
                    * (w @ np.clip((v - s * z - left) / (right - left), 0, 1)),
                    -1,
                    1,
                    points=breaks,
                )[0]
            return w.sum()

        x = np.array([0.0, 0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0, 1.0])
        w = np.array([0.1, 0.2, 0.3, 0.4])
        ctx = np.zeros((4, 16))
        theta = np.zeros((52, 2))
        args = (x, y, w, 1.0, ctx, theta, 0, 2484, cdf)
        a, b = anchored_midpoints(*args)
        np.testing.assert_array_equal(a, b)
        theta[:, 1] = 10  # odd temporal mode is exactly zero at midpoint
        np.testing.assert_array_equal(anchored_midpoints(*args)[1], a)
        theta[:, 0] = np.linspace(-1.0, 1.0, 52)
        new = anchored_midpoints(*args)[1]
        # Historical Block A/B Python forwards and compiled CDF, synthetic inputs only.
        np.testing.assert_allclose(
            a, [0.0, 0.0, 1.7555184907754762, 0.8453069723193491], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            new, [0.0, 0.0, 1.0006557253827193, 1.353672164277993], atol=1e-12, rtol=0
        )
        self.assertGreater(np.max(abs(new - a)), 0.0)
        np.testing.assert_array_equal(new, anchored_midpoints(*args)[1])
