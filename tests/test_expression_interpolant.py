"""Synthetic correctness checks for continuous expression configurations and velocities."""

import unittest

import torch

from axolotl.paths.interpolant import ExpressionInterpolant, InterpolantConfig


class ExpressionInterpolationTests(unittest.TestCase):
    def test_sampled_objective_and_frozen_dependencies(self):
        from axolotl.geometry import EuclideanGeometry
        from axolotl.paths.energy import Energy, integrate_energy, straight_state
        from axolotl.paths.objective import sampled_objective

        a = torch.tensor([[0.0, 1.0], [3.0, 2.0]], dtype=torch.float64)
        b = a + torch.tensor([1.0, 2.0], dtype=a.dtype)
        scale = a.new_tensor([0.5, 2.0])
        t = a.new_tensor([0.25, 0.7])
        model = ExpressionInterpolant(
            scale, InterpolantConfig(feature_dim=2, seed=10, hidden_dims=(4,)), epsilon=1e-3
        )
        enc = torch.nn.Linear(2, 2, dtype=a.dtype).eval().requires_grad_(False)
        with torch.no_grad():
            enc.weight.copy_(torch.eye(2, dtype=a.dtype))
            enc.bias.zero_()
        geom = EuclideanGeometry()
        originals = [v.clone() for v in [a, b, scale, enc.weight]]
        normal = integrate_energy(straight_state, a, b, enc, geom, scale, order=2, panels=2)
        loss = sampled_objective(model, t, a, b, enc, geom, normal, expression_weight=0.5)
        self.assertAlmostEqual(loss.item(), 1.5)
        loss.backward()
        self.assertGreater(model.network[-1].weight.grad.norm().item(), 0)
        self.assertIsNone(enc.weight.grad)
        for v, original in zip([a, b, scale, enc.weight], originals, strict=True):
            self.assertTrue(torch.equal(v, original))
        for invalid in (normal.latent * 0, normal.latent[:1], normal.latent.float()):
            with self.assertRaises(ValueError):
                sampled_objective(
                    model,
                    t,
                    a,
                    b,
                    enc,
                    geom,
                    Energy(invalid, normal.expression),
                    expression_weight=1.0,
                )

    def test_large_positive_softplus_ratio(self):
        a = torch.tensor([[0.18, 0.0]], dtype=torch.float64)
        model = ExpressionInterpolant(
            torch.ones_like(a[0]),
            InterpolantConfig(feature_dim=2, seed=1, hidden_dims=(4,)),
            epsilon=1e-3,
        )
        q, u = model.position_and_velocity(a.new_tensor([0.5]), a, a)
        self.assertEqual(q[0, 0], a[0, 0])
        self.assertTrue(torch.isfinite(q).all() and torch.isfinite(u).all())
        (q.sum() + u.sum()).backward()
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in model.parameters()))

    def test_position_velocity_and_gradients(self):
        a = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
        b = torch.tensor([[0.0, 0.0, 2.0]], dtype=a.dtype)
        model = ExpressionInterpolant(
            torch.ones_like(a[0]),
            InterpolantConfig(feature_dim=3, seed=7, hidden_dims=(8,)),
            epsilon=1e-3,
        )
        t = a.new_tensor([0.36])

        def pos(u):
            return model(u, a, b)

        self.assertLess((pos(t) - torch.lerp(a, b, t)).abs().max(), 0.00018)
        with torch.no_grad():
            model.network[-1].bias[0] = 2
        self.assertGreater(pos(t)[0, 0], 0.4)

        def encode(x):
            return torch.sin(x) + x.square()

        q, u, z, v = model.encoded_state(t, a, b, encode)
        h = 1e-6
        torch.testing.assert_close(u, (pos(t + h) - pos(t - h)) / (2 * h))
        torch.testing.assert_close(v, (encode(pos(t + h)) - encode(pos(t - h))) / (2 * h))
        torch.testing.assert_close(z, encode(q))
        (v.square().sum() * (1 + z.square().sum())).backward()
        self.assertGreater(model.network[-1].bias.grad.norm(), 0)
        for time, endpoint, step in [(0, a, h), (1, b, -h)]:
            ts = t.new_tensor([time])
            q, u = model.position_and_velocity(ts, a, b)
            self.assertTrue(torch.equal(q, endpoint))
            torch.testing.assert_close(u, (pos(ts + step) - q) / step, atol=1e-5, rtol=1e-5)
        for time in (1e-300, 0.5, 1 - 1e-12):
            q, u = model.position_and_velocity(t.new_tensor([time]), a, b)
            self.assertTrue(torch.isfinite(u).all() and torch.isfinite(q).all() and (q >= 0).all())

    def test_private_initialization(self):
        scale = torch.ones(3, dtype=torch.float64)
        initial = torch.random.get_rng_state()
        for activation in ("selu", "silu"):
            config = InterpolantConfig(3, 32, (7, 4), activation)
            first, second = [ExpressionInterpolant(scale, config, epsilon=0.01) for _ in range(2)]
            for x, y in zip(first.parameters(), second.parameters(), strict=True):
                self.assertTrue(torch.equal(x, y))
            self.assertEqual(first.network[-1].weight.count_nonzero(), 0)
            self.assertEqual(first.network[-1].bias.count_nonzero(), 0)
        self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
