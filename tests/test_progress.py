import unittest

import torch

from axolotl.paths.interpolation import reference_scale, sample_path
from axolotl.paths.progress import (
    cumulative_arc_lengths,
    population_progress,
    sample_progress,
    select_boundary_times,
)


class ArcLengthTests(unittest.TestCase):
    def test_constant_speed_and_stationary_cell(self):
        for dtype in (torch.float32, torch.float64):
            times = torch.tensor([0, 0.1, 0.4, 0.8, 1], dtype=dtype)
            speeds = times.new_tensor([2.0, 0.0, 4.0]).expand(len(times), -1)
            lengths = cumulative_arc_lengths(times, speeds)
            torch.testing.assert_close(lengths, times[:, None] * times.new_tensor([2.0, 0.0, 4.0]))
            mean, progress = population_progress(lengths)
            torch.testing.assert_close(mean, 2 * times)
            boundaries = select_boundary_times(times, progress, 4)
            torch.testing.assert_close(boundaries, times.new_tensor([0, 0.25, 0.5, 0.75, 1]))
            torch.testing.assert_close(torch.diff(boundaries * mean[-1]), times.new_full((4,), 0.5))

    def test_average_absolute_lengths_before_normalization(self):
        times = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        # Cell 0 moves early and totals 1. Cell 1 moves late and totals 3.
        lengths = times.new_tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 3.0]])
        mean, progress = population_progress(lengths)
        torch.testing.assert_close(mean, times.new_tensor([0.0, 0.5, 2.0]))
        torch.testing.assert_close(progress, times.new_tensor([0.0, 0.25, 1.0]))
        torch.testing.assert_close(
            select_boundary_times(times, progress, 2), times.new_tensor([0.0, 2 / 3, 1.0])
        )

    def test_variable_speed_and_boundary_convergence(self):
        dtype = torch.float64
        exact = torch.linspace(0, 1, 9, dtype=dtype).sqrt()
        errors = []
        for count in (9, 33, 129):
            # Nonuniform samples of t with analytical speed 2*t and progress t**2.
            times = torch.linspace(0, 1, count, dtype=dtype).pow(1.5)
            speeds = 2 * times[:, None]
            _, progress = population_progress(cumulative_arc_lengths(times, speeds))
            torch.testing.assert_close(progress, times.square(), atol=1e-14, rtol=0)
            boundary_times = select_boundary_times(times, progress, 8)
            errors.append((boundary_times - exact).abs().max().item())
        self.assertLess(errors[0], 0.02)
        self.assertLess(errors[1], errors[0] / 4)
        self.assertLess(errors[2], errors[1] / 4)
        print("synthetic quadratic boundary max errors:", errors)

    def test_plateaus_and_endpoints(self):
        times = torch.tensor([0.0, 0.1, 0.2, 0.3, 0.6, 0.8, 1.0], dtype=torch.float64)
        progress = times.new_tensor([0, 0, 0.5, 0.5, 0.5, 1, 1])
        self.assertTrue(torch.equal(select_boundary_times(times, progress, 2), times[[0, 2, -1]]))
        self.assertTrue(torch.equal(select_boundary_times(times, progress, 1), times[[0, -1]]))

    def test_bad_inputs_and_zero_progress(self):
        times = torch.tensor([0.0, 0.4, 1.0], dtype=torch.float64)
        for bad in (0, -1, True, 2.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                select_boundary_times(times, times, bad)
        for grid in ([0.0, 0.0, 1.0], [0.0, 0.3, 0.9], [0.1, 0.5, 1.0], [0.0, float("nan"), 1.0]):
            with self.assertRaisesRegex(ValueError, "increase strictly"):
                cumulative_arc_lengths(times.new_tensor(grid), times.new_ones((3, 1)))
        for progress in ([0.0, 1.1, 1.0], [0.0, float("inf"), 1.0]):
            with self.assertRaisesRegex(ValueError, "nondecreasing"):
                select_boundary_times(times, times.new_tensor(progress), 2)
        with self.assertRaisesRegex(ValueError, "zero total average movement"):
            population_progress(times.new_zeros((3, 2)))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            cumulative_arc_lengths(times, -times.new_ones((3, 1)))

    def test_progress_encodes_interpolated_state_and_plateaus(self):
        base = torch.empty(0, dtype=torch.float64)
        q = base.new_tensor([[[0.0], [1.0], [1.0], [3.0]]])
        steps = base.new_tensor([[1.0, 0.0, 8.0]])
        levels = base.new_tensor([0.0, 1 / 9, 5 / 9, 1.0])
        s = sample_progress(q, torch.square, steps=steps, levels=levels)
        torch.testing.assert_close(s.times, base.new_tensor([[0.0, 2 / 3, 5 / 6, 1.0]]))
        torch.testing.assert_close(s.latent, base.new_tensor([[[0.0], [1.0], [4.0], [9.0]]]))
        torch.testing.assert_close(sample_path(q, s.times), s.expression)
        with self.assertRaises(ValueError):
            sample_progress(q, torch.square, steps=steps * 0, levels=levels)
        sd = reference_scale(base.new_tensor([[0, 2, 0], [1, 2, 10], [2, 2, 20]]))
        torch.testing.assert_close(sd, base.new_tensor([1, 1, 10]))
