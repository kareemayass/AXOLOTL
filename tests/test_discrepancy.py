import math
import unittest

import torch

from axolotl.characterization.discrepancy import (
    gaussian_mmd,
    nearest_neighbours,
    reference_bandwidth,
)


class DiscrepancyTests(unittest.TestCase):
    def test_nearest_neighbours_self_exclusion_order_and_identity(self):
        ref = torch.tensor([[0.0], [2.0], [-2.0], [3.0]], dtype=torch.float64)
        result = nearest_neighbours(ref[:2], ref, k=2, exclude=torch.tensor([0, 1]), batch_size=1)
        torch.testing.assert_close(result.indices, torch.tensor([[1, 2], [3, 0]]))
        torch.testing.assert_close(result.distances, ref.new_tensor([[2, 2], [1, 2]]))
        torch.testing.assert_close(result.mean_distance, ref.new_tensor([2, 1.5]))
        torch.testing.assert_close(
            result.fraction(torch.tensor([True, True, False, True])), ref.new_tensor([0.5, 1])
        )
        with self.assertRaises(ValueError):
            nearest_neighbours(ref[:2], ref, k=4, exclude=torch.tensor([0, -1]))

    def test_mmd_unequal_sizes_against_explicit_kernel_matrix(self):
        x = torch.tensor([[0.0], [1.0]])
        y = torch.tensor([[0.0], [2.0], [3.0]])
        bandwidths = (0.5, 1.0, 2.0)
        expected = []
        for sigma in bandwidths:
            a, b, c = (math.exp(-d * d / (2 * sigma * sigma)) for d in (1, 2, 3))
            # Within X [[1,a],[a,1]], within Y [[1,b,c],[b,1,a],[c,a,1]],
            # and cross [[1,b,c],[a,a,b]], including the cross equality.
            expected.append(a + (a + b + c) / 3 - (1 + 2 * b + c + 2 * a) / 3)
        for batch in (1, 2, 9):
            result = gaussian_mmd(x, y, bandwidths=bandwidths, batch_size=batch)
            self.assertEqual(result.bandwidths, bandwidths)
            for got, want in zip(result.squared, expected, strict=True):
                self.assertAlmostEqual(got, want, places=14)
            self.assertAlmostEqual(result.mean_squared, sum(expected) / 3, places=14)

    def test_signed_mmd_and_degenerate_inputs(self):
        first = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
        # These two samples have equal coordinates but may have distinct observation IDs.
        second = first.clone()
        result = gaussian_mmd(first, second, bandwidths=(1.0,), batch_size=1)
        self.assertAlmostEqual(result.mean_squared, math.exp(-0.5) - 1)
        separated = second + 100
        self.assertAlmostEqual(
            gaussian_mmd(first, separated, bandwidths=(1.0,)).mean_squared,
            2 * math.exp(-0.5),
        )
        for inputs in ((first[:1], second, (1.0,)), (first, second, (0.0,))):
            with self.assertRaises(ValueError):
                gaussian_mmd(inputs[0], inputs[1], bandwidths=inputs[2])
        with self.assertRaises(ValueError):
            gaussian_mmd(first, torch.empty((2, 2)), bandwidths=(1.0,))
        with self.assertRaisesRegex(ValueError, "zero"):
            reference_bandwidth(torch.zeros((3, 1)))
        reference = torch.tensor([[0.0], [1.0], [2.0], [4.0]])
        # Unordered distances are 1, 1, 2, 2, 3 and 4.
        self.assertEqual(reference_bandwidth(reference), 2.0)
