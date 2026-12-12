"""Synthetic regression for sparse weighted path support."""

import unittest

import numpy as np
import torch
from scipy.sparse import coo_matrix

from axolotl.optimal_transport.support import CouplingSupport
from axolotl.paths.energy import encode_states
from axolotl.paths.interpolation import straight_batches, straight_path
from axolotl.population import ExpressionPopulation, population_weights


class WeightedExpressionTests(unittest.TestCase):
    def test_marginals_and_weighted_sampler(self):
        ids = ("c", "a", "b")
        donors = {"a": 23, "b": 23, "c": 9}
        np.testing.assert_allclose(population_weights(ids), [1 / 3] * 3)
        np.testing.assert_array_equal(population_weights(ids, donors=donors), [0.5, 0.25, 0.25])
        with self.assertRaises(ValueError):
            population_weights(ids, donors={"a": 1})
        paths = CouplingSupport.from_coupling(
            coo_matrix(([0.25, 0.75], ([1, 0], [0, 1])), shape=(2, 3)), ids[:2], ids
        )
        i, j = paths.as_sparse_coupling().sample(8000, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(i + j, torch.ones_like(i)))
        self.assertLess(abs((i == 1).double().mean().item() - 0.25), 0.025)

    def test_rectangular_repeated_endpoints_and_batches(self):
        src = torch.tensor([[1.0], [3.0]], dtype=torch.float64)
        dst = torch.tensor([[2.0], [5.0], [7.0]], dtype=torch.float64)
        a = ExpressionPopulation(src, ("a", "b"), ("gene",), src.new_tensor([0.5, 0.5]))
        b = ExpressionPopulation(
            dst, ("c", "d", "e"), ("gene",), dst.new_tensor([0.25, 0.375, 0.375])
        )
        mat = coo_matrix(([0.125, 0.125, 0.25, 0.125, 0.375], ([0, 0, 0, 1, 1], [0, 0, 1, 1, 2])))
        paths = CouplingSupport.from_coupling(mat, a.observations, b.observations)
        self.assertEqual(len(paths.mass), 4)
        for ix, expected in [(paths.source, [0.5, 0.5]), (paths.target, [0.25, 0.375, 0.375])]:
            np.testing.assert_array_equal(torch.bincount(ix, weights=paths.mass), expected)
        t = torch.linspace(0, 1, 5, dtype=src.dtype)
        reference = straight_path(src[paths.source], dst[paths.target], len(t))
        for batch in (1, 3, 4):
            actual = torch.cat(
                [q for _, q in straight_batches(paths, a, b, t, mass_tolerance=0, batch_size=batch)]
            )
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            torch.testing.assert_close(encode_states(actual, torch.square), reference.square())
        with self.assertRaises(ValueError):
            list(straight_batches(paths, b, a, t, mass_tolerance=0, batch_size=1))
        mat.data[0] = -1
        with self.assertRaises(ValueError):
            CouplingSupport.from_coupling(mat, a.observations, b.observations)
