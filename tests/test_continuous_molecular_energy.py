import unittest

import torch

from axolotl.molecular.energy import (
    instantaneous_energy,
    integrate_energy,
    piecewise_energy,
    straight_state,
)
from axolotl.molecular.paths import historical_chord_measures, straight_path


class CurvedMetric:
    def squared_norm(self, z, v):
        return v.square().sum(-1) / (1 + 16 * (z[..., 1] - z[..., 0].square()).square())


class MolecularEnergyTests(unittest.TestCase):
    def test_chord_leaves_encoded_curve(self):
        def encoder(q):
            return torch.cat((q, q.square()), -1)

        a = torch.tensor([[0.0]], dtype=torch.float64)
        b = a + 1
        scale = a.new_tensor([2.0])
        old = historical_chord_measures(straight_path(a, b, 2), encoder, CurvedMetric(), scale)
        current = integrate_energy(
            straight_state, a, b, encoder, CurvedMetric(), scale, order=2, panels=1
        )
        self.assertAlmostEqual(old.latent_energy.item(), 1.0)
        self.assertAlmostEqual(current.latent.item(), 7 / 3)
        self.assertAlmostEqual(current.molecular.item(), 0.25)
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
            torch.testing.assert_close(split.molecular, current.molecular)
        with self.assertRaises(ValueError):
            instantaneous_energy(a, b, encoder, CurvedMetric(), scale * 0)
