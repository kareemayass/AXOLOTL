import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl.geometry import EuclideanGeometry
    from axolotl.molecular.optimization import optimize_path
    from axolotl.molecular.paths import (
        path_measures,
        reference_scale,
        sample_path,
        sample_progress,
        straight_path,
    )


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class MolecularPathTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
        self.y = self.x + torch.tensor([2.0, -1.0])
        self.scale = self.x.new_tensor([2.0, 0.5])
        self.line = straight_path(self.x, self.y, 5)
        self.metric = EuclideanGeometry()
        self.encoder = lambda x: x.square()

    def test_energy_and_gradient_in_original_units(self):
        q = self.line.clone().requires_grad_()
        m = path_measures(q, self.encoder, self.metric, self.scale)
        expected_e = 4 * q.square().diff(dim=1).square().sum((1, 2))
        expected_m = 4 * (q.diff(dim=1).square() / self.scale.square()).sum((1, 2))
        torch.testing.assert_close(m.latent_energy, expected_e)
        torch.testing.assert_close(m.molecular_energy, expected_m)
        g = torch.autograd.grad((m.latent_energy + m.molecular_energy).sum(), q)[0]
        delta = torch.zeros_like(q)
        delta[0, 2, 0] = 1e-5

        def energy(v):
            return (
                4 * (v.square().diff(dim=1).square() + (v.diff(dim=1) / self.scale).square()).sum()
            )

        self.assertAlmostEqual(
            g[0, 2, 0].item(), ((energy(q + delta) - energy(q - delta)) / 2e-5).item(), places=7
        )

    def test_constrained_optimizer_and_zero_budget(self):
        opts = dict(
            nodes=5,
            scale=self.scale,
            lower=torch.minimum(self.x, self.y),
            upper=torch.maximum(self.x, self.y),
            molecular_weight=1.0,
            tolerance=None,
        )

        def solve(budget, encoder):
            return optimize_path(self.x, self.y, encoder, self.metric, budget=budget, **opts)

        first = solve(0, self.encoder)
        fit = solve(32, self.encoder)
        torch.testing.assert_close(first.molecular, self.line, rtol=0, atol=0)
        self.assertTrue((fit.objective < first.objective).all())
        self.assertTrue(
            (fit.molecular >= opts["lower"][:, None]).all()
            and (fit.molecular <= opts["upper"][:, None]).all()
        )
        torch.testing.assert_close(fit.molecular[:, [0, -1]], self.line[:, [0, -1]], rtol=0, atol=0)
        opts["tolerance"] = 1e-10
        self.assertEqual(solve(32, lambda x: x).updates, 0)
        with self.assertRaises(ValueError):
            solve(1, lambda x: x * 0)

    def test_progress_encodes_interpolated_state_and_plateaus(self):
        q = self.x.new_tensor([[[0.0], [1.0], [1.0], [3.0]]])
        steps = self.x.new_tensor([[1.0, 0.0, 8.0]])
        levels = self.x.new_tensor([0.0, 1 / 9, 5 / 9, 1.0])
        s = sample_progress(q, self.encoder, steps=steps, levels=levels)
        torch.testing.assert_close(s.times, self.x.new_tensor([[0.0, 2 / 3, 5 / 6, 1.0]]))
        torch.testing.assert_close(s.latent, self.x.new_tensor([[[0.0], [1.0], [4.0], [9.0]]]))
        torch.testing.assert_close(sample_path(q, s.times), s.molecular)
        with self.assertRaises(ValueError):
            sample_progress(q, self.encoder, steps=steps * 0, levels=levels)
        sd = reference_scale(self.x.new_tensor([[0, 2, 0], [1, 2, 10], [2, 2, 20]]))
        torch.testing.assert_close(sd, self.x.new_tensor([1, 1, 10]))
