"""Bounded synthetic checks for the forward and reverse fitting kernels."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.copulas.dependence import (
    DependenceProblem,
    Panel,
    Settings,
    VelocityChecks,
    endpoint_context,
    fit_dependence,
)
from axolotl.copulas.forward import rank_basis
from axolotl.copulas.native import FittingKernels, build
from axolotl.copulas.objective import Guards, endpoint_correlation
from axolotl.copulas.population import PopulationPair
from axolotl.copulas.rank_energy import fit_rank, normalized_fields, rank_energy
from axolotl.copulas.verification import (
    verify_feature_gradient,
    verify_population_gradient,
    verify_rank_energy,
)
from axolotl.optimal_transport.support import CouplingSupport
from axolotl.population import ExpressionPopulation


def fixture(n, g):
    rng = np.random.default_rng(31)
    p = rng.random((n, n + 1))
    p[p < 0.35] = 0
    p /= p.sum()
    features = tuple(f"feature-{g}-{i}" for i in range(g))

    def population(w):
        x = rng.random((len(w), g))
        x[0, 0] = 0
        return ExpressionPopulation(
            torch.from_numpy(x), tuple(map(str, range(len(w)))), features, torch.from_numpy(w)
        )

    a, b = population(p.sum(1)), population(p.sum(0))
    pair = PopulationPair(
        a, b, CouplingSupport.from_coupling(coo_matrix(p), a.observations, b.observations), 1e-12
    )
    shape = (len(pair.support.mass), g)
    return pair, rng.random(shape), rng.random(shape) - rng.random(shape)


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "fit.so"
        build(lib, fitting=True)
        cls.native = FittingKernels(lib)

    def test_kernel(self):
        a = np.array([0.1, 0.2, 0.3])
        b = a + 0.45
        w = np.array([0.2, 0.3, 0.5])
        ix = np.array([0, 1, 0])
        x = np.array([0.31, 0.44, 0.57])
        adj = np.array([0.8, -0.2, 0.1])
        actual = self.native.translate(a, b, w, 0.07, x[ix], ix, adj)

        def loss(delta):
            out = np.empty(3)
            self.native.cdf(3, a + delta, b + delta, w, 0.07, x + delta, out)
            return adj @ out[ix]

        ref = [(loss(d) - loss(-d)) / 2e-6 for d in np.eye(3) * 1e-6]
        np.testing.assert_allclose(actual, ref, atol=2e-8)
        # Constant per-edge velocities. Integrate the linear mixture moments
        # independently with split Gaussian quadrature on both noise halves.
        v = np.array([1.0, -0.5, 0.4])
        value, _ = self.native.energy(a, b, v, v, w, 0.07, 0.0)
        cuts = np.unique((np.r_[a, b][:, None] + np.array([-0.07, 0.0, 0.07])).ravel())

        def primitive(z):
            z = np.clip(z, -1, 1)
            return 0.5 + z - 0.5 * z * abs(z)

        nodes, weights = np.polynomial.legendre.leggauss(8)
        total = 0.0
        for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
            z = (lo + hi) / 2 + (hi - lo) * nodes[:, None] / 2
            m = w * (primitive((z - a) / 0.07) - primitive((z - b) / 0.07)) / (b - a)
            rho = m.sum(1)
            total += (hi - lo) / 2 * (weights @ (rho**2 * (m @ (v * v)) - rho * (m @ v) ** 2))
        self.assertAlmostEqual(value, total, places=11)

    def test_rank(self):
        for n, g in ((4, 3), (6, 4)):
            pair, xi, noise = fixture(n, g)
            name = pair.source.features[0]
            args = pair, name, xi[:, 0], noise[:, 0]
            path = pair.prepare("rank_copula", *args[1:])
            bounds = tuple(map(torch.from_numpy, path.bounds))
            w = torch.from_numpy(path.weights)
            z = torch.linspace(-0.2, 0.2, len(w), dtype=torch.float64)
            fields = normalized_fields(0.35, bounds, w, z)
            left = normalized_fields(0.35 - 1e-6, bounds, w, z)
            right = normalized_fields(0.35 + 1e-6, bounds, w, z)
            for i in (0, 1):
                torch.testing.assert_close(
                    (right[i] - left[i]) / 2e-6, fields[i + 2], atol=1e-9, rtol=0
                )
            for count in (8, 16):
                t = (np.arange(count) + 0.5) / count

                def energy(scale, path=path, z=z, t=t):
                    return rank_energy(path, z.numpy() * scale, t, self.native)

                _, grad = energy(1.0)
                fd = (energy(1 + 1e-6)[0] - energy(1 - 1e-6)[0]) / 2e-6
                np.testing.assert_allclose(grad @ z.numpy(), fd, rtol=2e-5, atol=1e-7)
            result = fit_rank(
                *args, self.native, updates=2, strata=8, step=0.001, seed=71, save=(0, 1)
            )
            fitted = pair.prepare("rank_energy_copula", *args[1:], fitted=result.fitted)
            self.assertTrue(np.isfinite(fitted.evaluate(0.42, self.native.cdf)).all())
            self.assertEqual(len(result.checkpoints), 3)
            changed = pair.prepare(
                "rank_energy_copula", name, xi[::-1, 0], noise[::-1, 0], fitted=result.fitted
            )
            check = verify_rank_energy(fitted, self.native, seed=81, strata=5, repetitions=3)
            repeat = verify_rank_energy(changed, self.native, seed=81, strata=5, repetitions=3)
            np.testing.assert_array_equal(check.fitted, repeat.fitted)
            np.testing.assert_array_equal(check.reductions, check.baseline - check.fitted)
            self.assertAlmostEqual(
                check.standard_error, np.std(check.reductions, ddof=1) / np.sqrt(3)
            )
            single = verify_rank_energy(fitted, self.native, seed=81, strata=5, repetitions=1)
            self.assertIsNone(single.standard_error)
            nodes = (np.arange(5) + np.random.default_rng(81).random(5)) / 5
            self.assertEqual(
                single.baseline[0], rank_energy(path, np.zeros(len(w)), nodes, self.native)[0]
            )
            self.assertEqual(single.fitted[0], check.fitted[0])
            design = rank_basis(*path.midranks, path.weights)
            np.testing.assert_allclose(path.weights @ design, 0, atol=1e-14)
            independent = (np.arange(64) + 0.5) / 64
            initial = rank_energy(path, np.zeros(len(w)), independent, self.native)[0]
            final = rank_energy(
                path, design @ result.fitted.coefficients, independent, self.native
            )[0]
            self.assertLess(final, initial)

    def test_dependence(self):
        for n, g in ((4, 3), (6, 4)):
            pair, xi, noise = fixture(n, g)
            ctx = endpoint_context(pair, np.ones(g), components=2, sketch=4, seed=23)
            np.testing.assert_allclose(pair.support.mass.numpy() @ ctx.scores, 0, atol=1e-14)
            labels = (np.arange(n) % 2, np.arange(n + 1) % 2)
            refs = tuple(
                endpoint_correlation(p.expression.numpy(), p.weights.numpy(), d)
                for p, d in zip((pair.source, pair.target), labels, strict=True)
            )
            panel = Panel(
                np.r_[np.arange(len(xi)), 0, 0],
                labels,
                refs,
                np.ones((g, g), bool),
                ctx.features,
                pair.source.observations,
                pair.target.observations,
            )
            problem = DependenceProblem(
                pair, ctx, xi, noise, panel, self.native, cache_designs=True
            )
            settings = Settings(
                np.linspace(0, 1, 5),
                np.linspace(0, 1, 9),
                np.array([0.1, 0.1, 1.0]),
                Guards(0.95, 1.05, 0.1, 1.05, 1.05, 1e-8, 1e-6),
                1,
                (0.00008,),
                1e-12,
                1e-14,
                0.1,
            )
            probe = VelocityChecks(
                {ctx.features[1]: np.array([0, 1])},
                (
                    0.31,
                    0.68,
                ),
                (1e-6, 1e-7),
                0.001,
                0.02,
                2e-6,
            )
            theta = np.zeros(problem.shape)
            for t in (settings.grid, settings.refined):
                q, u = problem.generate(theta, t)
                obj = problem.objective(q, t, settings)
                base, adj = obj.evaluate(q, gradient=True)
                self.assertAlmostEqual(
                    base["motion"],
                    (np.mean(np.diff(q, axis=0) ** 2, axis=(1, 2)) / np.diff(t)).sum(),
                )
                excursion = q - np.clip(q, np.minimum(q[0], q[-1]), np.maximum(q[0], q[-1]))
                self.assertAlmostEqual(
                    base["excursion"], np.trapz(np.mean(excursion**2, axis=(1, 2)), t)
                )
                losses = np.zeros(len(t))
                for k, progress in enumerate(t[1:-1], 1):
                    expected = (1 - progress) * refs[0] + progress * refs[1]
                    for partition, factor in zip(
                        problem.labels, (1 - progress, progress), strict=True
                    ):
                        z = q[k].copy()
                        for label in np.unique(partition):
                            z[partition == label] -= z[partition == label].mean(0)
                        off = np.triu_indices(g, 1)
                        losses[k] += factor * np.mean((np.corrcoef(z.T)[off] - expected[off]) ** 2)
                self.assertAlmostEqual(base["dependence"], np.trapz(losses, t))
                grad = problem.reverse(theta, t, u, adj)
                for mode in (0, 1):
                    direction = np.zeros_like(theta)
                    direction[:, :, mode] = np.random.default_rng(91).normal(size=theta.shape[:2])

                    def value(h, obj=obj, problem=problem, direction=direction, t=t):
                        return obj.evaluate(problem.generate(h * direction, t)[0])[0]["objective"]

                    fd = (value(1e-7) - value(-1e-7)) / 2e-7
                    np.testing.assert_allclose((grad * direction).sum(), fd, rtol=1e-4, atol=1e-6)
            rng = np.random.default_rng(341)
            direction = rng.normal(size=q.shape)
            direction[[0, -1]] = 0
            panel_check = verify_population_gradient(
                obj, q, direction, steps=(1e-3, 1e-4, 1e-5), tolerance=0.005
            )
            self.assertTrue(panel_check.passed)
            self.assertEqual(len(panel_check.differences), 3)
            with self.assertRaises(ValueError):
                verify_population_gradient(obj, q, np.ones_like(q), steps=(1e-4,), tolerance=0.005)
            vjp = verify_feature_gradient(
                problem,
                ctx.features[1],
                rng.normal(0, 0.002, problem.shape[1:]),
                rng.normal(size=problem.shape[1:]),
                panel.edges,
                rng.normal(size=len(panel.edges)) / len(panel.edges),
                t=0.375,
                steps=(1e-5, 1e-6, 1e-7, 1e-8),
                tolerance=0.02,
            )
            self.assertTrue(vjp.passed, vjp)
            result = fit_dependence(problem, settings, probe)
            for uniform, triangular in ((xi[::-1, 0], noise[:, 0]), (xi[:, 0], noise[::-1, 0])):
                args = ("dependence_regularized_copula", ctx.features[0], uniform, triangular)
                opts = dict(scale=1.0, context=ctx.scores, fitted=result.selected[0])
                with self.assertRaisesRegex(ValueError, "assignments"):
                    pair.prepare(*args, **opts)
                alternate = pair.prepare(*args, **opts, allow_new_assignments=True)
                np.testing.assert_array_equal(alternate.xi, uniform)
                np.testing.assert_array_equal(alternate.noise, triangular)
                with self.assertRaises(ValueError):
                    pair.prepare(*args, **dict(opts, scale=2.0), allow_new_assignments=True)
            self.assertTrue(result.history[1]["accepted"], result.history)
            self.assertTrue(result.accepted, result.refinement)
            path = pair.prepare(
                "dependence_regularized_copula",
                ctx.features[0],
                xi[:, 0],
                noise[:, 0],
                scale=1.0,
                context=ctx.scores,
                fitted=result.selected[0],
            )
            np.testing.assert_allclose(
                path.evaluate(0.35, self.native.cdf, edges=panel.edges),
                problem.generate(result.candidate, np.array([0.35]))[0][0, :, 0],
            )
            for guards in (
                replace(settings.guards, minimum_drop=100.0),
                replace(settings.guards, refined_drop=1.0),
            ):
                rejected = fit_dependence(problem, replace(settings, guards=guards), probe)
                self.assertFalse(rejected.accepted)
                self.assertFalse(rejected.selected[0].coefficients.any())
            with self.assertRaises(ValueError):
                DependenceProblem(
                    pair, ctx, xi, noise, replace(panel, features=ctx.features[::-1]), self.native
                )
