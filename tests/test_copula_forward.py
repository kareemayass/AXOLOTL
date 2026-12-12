"""Small synthetic mixtures only. The reference integrates the conditional uniform CDF."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.sparse import coo_matrix

from axolotl.copulas.native import build, native_cdf
from axolotl.copulas.population import FittedFeature, PopulationPair, assignment_digest
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation


def direct(n, left, right, w, s, query, out):
    for i, x in enumerate(query):
        cuts = (x - np.r_[left, right]) / s
        out[i] = quad(
            lambda z, x=x: (1 - abs(z)) * (w @ np.clip((x - s * z - left) / (right - left), 0, 1)),
            -1,
            1,
            points=[0.0, *cuts[abs(cuts) < 1]],
            epsabs=1e-13,
        )[0]
    return w.sum()


def fixture(n):
    matrix = np.arange(1, 2 * n + 1, dtype=float).reshape(2, n)
    matrix /= matrix.sum()
    features = tuple(f"f{i}" for i in range(n))
    a = ExpressionPopulation(
        torch.arange(2 * n).double().reshape(2, n),
        ("a", "b"),
        features,
        torch.from_numpy(matrix.sum(1)),
    )
    b = ExpressionPopulation(
        torch.eye(n, dtype=torch.float64), features, features, torch.from_numpy(matrix.sum(0))
    )
    support = CouplingSupport.from_coupling(coo_matrix(matrix), a.observations, b.observations)
    return PopulationPair(a, b, support, 1e-12)


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "cdf.so"
        build(lib)
        cls.cdf = staticmethod(native_cdf(lib))

    def test_kernel(self):
        left = np.array([0.0, 0.0, 0.2, 0.7, 0.9])
        right = left + np.array([0.01, 0.01, 0.7, 0.2, 0.1])
        args = (
            5,
            left,
            right,
            np.arange(1.0, 6.0) / 15,
            0.03,
            np.array([-0.1, 0.005, 0.22, 0.89, 1.2]),
        )
        out = np.empty(5)
        ref = np.empty(5)
        direct(*args, ref)
        self.assertAlmostEqual(self.cdf(*args, out), 1.0, places=12)
        np.testing.assert_allclose(out, ref, atol=1e-13, rtol=0)
        for buf in (left, np.empty(4), np.empty(5, dtype=np.float32)):
            with self.assertRaises(ValueError):
                self.cdf(*args, buf)

    def test_full_support_and_fixed_assignments(self):
        for n in (2, 3):
            pair = fixture(n)
            xi = np.linspace(0.1, 0.9, 2 * n)
            noise = np.linspace(-0.8, 0.7, 2 * n)
            for anchored in (False, True):
                method = "dependence_regularized_copula" if anchored else "rank_energy_copula"
                base = "expression_anchored_copula" if anchored else "rank_copula"
                opts = dict(scale=2.0) if anchored else {}
                raw = pair.prepare(base, "f0", xi, noise, **opts)
                if anchored:
                    opts["context"] = np.arange(2 * n, dtype=float)[:, None]
                theta = np.zeros((37, 2) if anchored else 36)
                fit = FittedFeature(
                    method,
                    "f0",
                    pair.fingerprint("f0", **opts),
                    theta,
                    assignment_digest(xi, noise) if anchored else None,
                )
                neutral = pair.prepare(method, "f0", xi, noise, fitted=fit, **opts)
                theta = np.linspace(-0.2, 0.3, theta.size).reshape(theta.shape)
                path = pair.prepare(
                    method, "f0", xi, noise, fitted=replace(fit, coefficients=theta), **opts
                )
                for t in (0.0, 0.25, 0.5, 0.81, 1.0):
                    actual = path.evaluate(t, self.cdf)
                    np.testing.assert_allclose(actual, path.evaluate(t, direct), atol=2e-12, rtol=0)
                    np.testing.assert_array_equal(
                        neutral.evaluate(t, self.cdf), raw.evaluate(t, self.cdf)
                    )
                    edges = np.array([n, 0, n])
                    np.testing.assert_array_equal(
                        path.evaluate(t, self.cdf, edges=edges), actual[edges]
                    )
                    if t in (0, 1):
                        expected = (
                            pair.target.expression[pair.support.target, 0]
                            if t
                            else pair.source.expression[pair.support.source, 0]
                        )
                        np.testing.assert_allclose(actual, expected.numpy(), atol=1e-13)
                with self.assertRaises(ValueError):
                    pair.prepare(method, "f1", xi, noise, fitted=fit, **opts)
                if anchored:
                    with self.assertRaises(ValueError):
                        pair.prepare(
                            method,
                            "f0",
                            xi,
                            noise,
                            fitted=fit,
                            scale=2.0,
                            context=opts["context"][::-1],
                        )

    def test_rank_normalization_and_plan_binding(self):
        pair = fixture(3)
        w = pair.support.mass.numpy()
        xi = np.linspace(0.15, 0.82, len(w))
        noise = np.linspace(-0.6, 0.7, len(w))
        theta = np.linspace(-0.9, 0.7, 36) ** 2
        fit = FittedFeature("rank_energy_copula", "f0", pair.fingerprint("f0"), theta)
        path = pair.prepare(fit.method, "f0", xi, noise, fitted=fit)
        expected = path.evaluate(0.37, self.cdf)
        xi.fill(0)
        noise.fill(0)
        np.testing.assert_array_equal(path.evaluate(0.37, self.cdf), expected)
        self.assertGreater(
            np.max(abs(expected - path.evaluate(0.37, self.cdf, corrected=False))), 1e-6
        )

        def checked(n, left, right, weights, s, query, out):
            a, b, c, d = path.bounds
            centre = 0.63 * a + 0.37 * c
            width = 0.63 * b + 0.37 * d
            np.testing.assert_allclose(w @ ((left + right) / 2), w @ centre, atol=1e-14, rtol=0)
            np.testing.assert_allclose(
                w @ ((left**2 + left * right + right**2) / 3),
                w @ (centre**2 + width**2 / 12),
                atol=1e-14,
                rtol=0,
            )
            self.assertAlmostEqual(s, 0.01 * 16 * 0.37**2 * 0.63**2)
            return direct(n, left, right, weights, s, query, out)

        np.testing.assert_allclose(path.evaluate(0.37, checked), expected, rtol=0, atol=2e-12)
        ids = ("other", "b")
        changed = replace(
            pair,
            source=replace(pair.source, observations=ids),
            support=replace(pair.support, source_ids=ids),
        )
        with self.assertRaises(ValueError):
            changed.prepare(fit.method, "f0", xi, noise, fitted=fit)

    def test_fixed_synthetic_midpoints_and_odd_mode(self):
        # Explicit edge assignments isolate the numerical reference from any RNG.
        xi = np.array(
            [0.017395854095860197, 0.15555457911687864, 0.9069817158532668, 0.7381578779544907]
        )
        noise = np.array(
            [-0.4284202315292711, -0.14918522388654865, 0.11429455188833548, -0.5074244730901243]
        )
        w = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
        ids = tuple("abcd")
        x = ExpressionPopulation(w.new_tensor([[0], [0], [1], [2]]), ids, ("f",), w)
        y = replace(x, expression=w.new_tensor([[0], [1], [2], [1]]))
        support = CouplingSupport.from_coupling(coo_matrix(np.diag(w.numpy())), ids, ids)
        pair = PopulationPair(x, x, support, 1e-12)
        rank = FittedFeature(
            "rank_energy_copula", "f", pair.fingerprint("f"), np.linspace(0, 0.2, 36)
        )
        path = pair.prepare(rank.method, "f", xi, noise, fitted=rank)
        expected = [0.0, 0.0, 1.0039944566212369, 1.9994992916786412]
        for cdf in (direct, self.cdf):
            np.testing.assert_allclose(path.evaluate(0.5, cdf), expected, rtol=0, atol=1e-12)

        pair = PopulationPair(x, y, support, 1e-12)
        opts = dict(scale=1.0, context=np.zeros((4, 16)))
        theta = np.zeros((52, 2))

        def prepare():
            fit = FittedFeature(
                "dependence_regularized_copula",
                "f",
                pair.fingerprint("f", **opts),
                theta.copy(),
                assignment_digest(xi, noise),
            )
            return pair.prepare(fit.method, "f", xi, noise, fitted=fit, **opts)

        base = pair.prepare("expression_anchored_copula", "f", xi, noise, scale=1.0).evaluate(
            0.5, self.cdf
        )
        np.testing.assert_allclose(
            base, [0.0, 0.0, 1.7555184907754762, 0.8453069723193491], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(prepare().evaluate(0.5, self.cdf), base)
        theta[:, 0] = np.linspace(-1, 1, 52)
        even = prepare()
        theta[:, 1] = np.linspace(-100, 100, 52)
        both = prepare()
        for path in (even, both):
            np.testing.assert_allclose(
                path.evaluate(0.5, self.cdf),
                [0.0, 0.0, 1.0006557253827193, 1.353672164277993],
                atol=1e-12,
                rtol=0,
            )
        self.assertGreater(
            np.max(abs(even.evaluate(0.25, self.cdf) - both.evaluate(0.25, self.cdf))), 0
        )
