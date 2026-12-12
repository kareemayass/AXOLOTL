import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from axolotl.molecular.landscape import WeightedLandscape
from axolotl.molecular.population import MolecularPopulation
from axolotl.optimal_transport.support import CouplingSupport


class WeightedLandscapeTests(unittest.TestCase):
    def test_boundary_consolidation_and_arbitrary_query(self):
        def population(values, names):
            return MolecularPopulation.encode(
                torch.tensor(values, dtype=torch.float64)[:, None], torch.square, names, ["gene"]
            )

        pops = (population([1], ["a"]), population([2, 3], ["b", "c"]), population([4], ["d"]))

        def law(matrix, j):
            return CouplingSupport.from_coupling(
                csr_matrix(np.array(matrix)), pops[j].observations, pops[j + 1].observations
            )

        plans = (law([[0.25, 0.75]], 0), law([[0.25], [0.75]], 1))
        landscape = WeightedLandscape(pops, plans, mass_tolerance=1e-12)

        def query(s, batch):
            return list(
                landscape.batches(s, interpolant=None, encoder=torch.square, batch_size=batch)
            )

        mid = query(0.5, 2)[0]
        self.assertEqual((mid.source_grade, mid.target_grade), (1, 1))
        torch.testing.assert_close(mid.molecular, pops[1].q)
        np.testing.assert_array_equal(mid.mass, [0.25, 0.75])
        single = query(0.173, 1)
        joint = query(0.173, 3)[0]
        torch.testing.assert_close(torch.cat([r.latent for r in single]), joint.molecular.square())
        torch.testing.assert_close(joint.molecular, 1 + 0.346 * (pops[1].q - 1))
        with self.assertRaises(ValueError):
            WeightedLandscape(pops, (plans[0], law([[0.75], [0.25]], 1)), mass_tolerance=1e-12)
        with self.assertRaises(ValueError):
            query(1.1, 2)
