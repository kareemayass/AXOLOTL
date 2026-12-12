import unittest

import torch

from axolotl.geometry import RBFGeometry
from axolotl.paths.energy import (
    instantaneous_energy,
    integrate_energy,
    piecewise_energy,
    straight_state,
)
from axolotl.paths.interpolation import straight_path


class CurvedMetric:
    def squared_norm(self, z, v):
        return v.square().sum(-1) / (1 + 16 * (z[..., 1] - z[..., 0].square()).square())


class ExpressionEnergyTests(unittest.TestCase):
    def test_chord_leaves_encoded_curve(self):
        def encoder(q):
            return torch.cat((q, q.square()), -1)

        a = torch.tensor([[0.0]], dtype=torch.float64)
        b = a + 1
        scale = a.new_tensor([2.0])
        old = CurvedMetric().squared_norm((encoder(a) + encoder(b)) / 2, encoder(b) - encoder(a))
        current = integrate_energy(
            straight_state, a, b, encoder, CurvedMetric(), scale, order=2, panels=1
        )
        self.assertAlmostEqual(old.item(), 1.0)
        self.assertAlmostEqual(current.latent.item(), 7 / 3)
        self.assertAlmostEqual(current.expression.item(), 0.25)
        for nodes in (2, 5):
            split = piecewise_energy(
                straight_path(a, b, nodes),
                encoder,
                CurvedMetric(),
                scale,
                order=2,
                panels_per_segment=1,
            )
            torch.testing.assert_close(split.latent, current.latent)
            torch.testing.assert_close(split.expression, current.expression)
        with self.assertRaises(ValueError):
            instantaneous_energy(a, b, encoder, CurvedMetric(), scale * 0)

    def test_encoder_induced_rbf_energy_and_gradient(self):
        q = torch.tensor([[0.5], [1.0]], dtype=torch.float64, requires_grad=True)
        geometry = RBFGeometry(
            q.new_zeros((1, 1)), q.new_tensor([2.0]), q.new_ones(1), epsilon=q.new_tensor(0.2)
        )
        u = q.new_tensor([[1.0], [-2.0]])
        result = instantaneous_energy(q, u, torch.square, geometry, q.new_tensor([2.0]))
        expected = ((2 * q * u).square() / ((-(q**4)).exp() + 0.2)).flatten()
        torch.testing.assert_close(result.latent, expected)
        torch.testing.assert_close(result.expression, (u.flatten() / 2).square())
        torch.testing.assert_close(
            torch.autograd.grad(result.latent.sum(), q)[0],
            torch.autograd.grad(expected.sum(), q)[0],
        )
        with self.assertRaises(ValueError):
            instantaneous_energy(q, u, lambda x: x[:1], geometry, q.new_ones(1))
        with self.assertRaises(ValueError):
            straight_state(q.new_zeros(2), q, q.detach() * float("nan"))
