"""Trajectory segmentation checks on deterministic synthetic software fixtures."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl.geometry import EuclideanGeometry, RBFConfig, RBFGeometry
    from axolotl.ode_integration import Dopri5Config, integrate
    from axolotl.trajectory_segmentation import (
        cumulative_arc_lengths,
        geometric_speeds,
        population_progress,
        segment_trajectories,
        select_boundary_times,
    )


@unittest.skipUnless(find_spec("torch"), "Segmentation requires PyTorch")
class ArcLengthTests(unittest.TestCase):
    def test_constant_speed_and_stationary_cell(self):
        for dtype in (torch.float32, torch.float64):
            times = torch.tensor([0, 0.1, 0.4, 0.8, 1], dtype=dtype)
            initial = times.new_tensor([[2.0, 1.0], [0.0, 3.0], [-1.0, 0.0]])
            velocity = times.new_tensor([[2.0, 0.0], [0.0, 0.0], [4.0, 0.0]])
            states = initial + times[:, None, None] * velocity
            sizes = []

            # Encode speed independently through the invariant second coordinate.
            def field(t, z, *, sizes=sizes):
                self.assertEqual(t.ndim, 0)
                sizes.append(len(z))
                speed = torch.where(
                    z[:, 1] == 1,
                    z.new_tensor(2.0),
                    torch.where(z[:, 1] == 3, z.new_tensor(0.0), z.new_tensor(4.0)),
                )
                return torch.stack((speed, torch.zeros_like(speed)), dim=-1)

            speeds = geometric_speeds(
                times, states, vector_field=field, geometry=EuclideanGeometry(), batch_size=2
            )
            self.assertEqual(sizes, [2, 1] * len(times))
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
            states = times[:, None, None].square()
            speeds = geometric_speeds(
                times,
                states,
                vector_field=lambda t, z: (2 * t).expand_as(z),
                geometry=EuclideanGeometry(),
            )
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
        with self.assertRaisesRegex(ValueError, "Nonfinite trajectory"):
            geometric_speeds(
                times,
                times.new_full((3, 1, 1), float("nan")),
                vector_field=lambda t, z: z,
                geometry=EuclideanGeometry(),
            )
        with self.assertRaisesRegex(ValueError, "Nonfinite velocity"):
            geometric_speeds(
                times,
                times.new_ones((3, 1, 1)),
                vector_field=lambda t, z: z * float("inf"),
                geometry=EuclideanGeometry(),
            )

    def test_rbf_low_support_increases_geometric_arc_length(self):
        times = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
        states = times.new_tensor([[[0.0, 0.0], [5.0, 0.0]]]).expand(3, -1, -1)
        geometry = RBFGeometry(
            times.new_zeros((1, 2)),
            times.new_ones(1),
            times.new_ones(1),
            epsilon=times.new_tensor(0.1),
        )

        def field(t, z):
            return z.new_tensor([1.0, 0.0]).expand_as(z)

        rbf = geometric_speeds(times, states, vector_field=field, geometry=geometry)
        euclidean = geometric_speeds(
            times, states, vector_field=field, geometry=EuclideanGeometry()
        )
        torch.testing.assert_close(euclidean, times.new_ones((3, 2)))
        lengths = cumulative_arc_lengths(times, rbf)
        self.assertGreater(lengths[-1, 1].item(), lengths[-1, 0].item())
        self.assertGreater(lengths[-1, 1].item(), 1.0)


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchdiffeq"), "Boundary reconstruction requires torchdiffeq"
)
class ReconstructionTests(unittest.TestCase):
    def test_reintegration_preserves_order_and_frozen_inputs(self):
        class QuadraticField(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
                self.register_buffer("direction", torch.tensor([1.0, -0.5], dtype=torch.float64))
                self.child = torch.nn.Identity()
                self.child.eval()

            def forward(self, t, z):
                assert not self.training and not self.child.training and not torch.is_grad_enabled()
                return (self.scale * t * self.direction).expand_as(z)

        field = QuadraticField()
        field.scale.grad = field.scale.detach().new_tensor(7.0)
        z0 = torch.tensor([[2.0, -1.0], [-1.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
        times = z0.new_tensor([0.0, 0.3, 0.75, 1.0])
        solver = Dopri5Config(1e-8, 1e-10, 1000)
        trajectories = integrate(vector_field=field, initial_states=z0, times=times, solver=solver)
        geometry = EuclideanGeometry()
        original = trajectories.states.clone()
        result = segment_trajectories(
            trajectories,
            vector_field=field,
            geometry=geometry,
            n_segments=4,
            solver=solver,
            evaluation_batch_size=2,
            integration_batch_size=2,
        )
        exact = z0 + result.boundary_times[:, None, None].square() * field.direction
        torch.testing.assert_close(result.boundary_states, exact, rtol=0, atol=1e-12)
        self.assertEqual(result.boundary_integration.diagnostics.batch_sizes, (2, 1))
        self.assertTrue(torch.equal(trajectories.states, original))
        self.assertTrue(torch.equal(trajectories.times, times))
        self.assertTrue(torch.equal(result.boundary_states[0], z0))
        self.assertTrue(field.training and geometry.training)
        self.assertFalse(field.child.training)
        self.assertEqual(field.scale.item(), 2.0)
        self.assertEqual(field.scale.grad.item(), 7.0)
        torch.testing.assert_close(field.direction, z0.new_tensor([1.0, -0.5]))
        interpolated = torch.lerp(
            original[1], original[2], (result.boundary_times[1] - times[1]) / (times[2] - times[1])
        )
        self.assertFalse(torch.allclose(result.boundary_states[1], interpolated))

    @unittest.skipUnless(find_spec("sklearn"), "Synthetic RBF fitting requires sklearn")
    def test_synthetic_semicircle_with_fitted_rbf(self):
        initial = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        times = torch.linspace(0, 1, 65, dtype=initial.dtype)
        angles = torch.pi * times
        cloud = torch.stack((angles.cos(), angles.sin()), dim=-1)
        geometry = RBFGeometry.fit(
            cloud,
            config=RBFConfig(
                n_centroids=3,
                kappa=1.0,
                epsilon=0.05,
                learning_rate=0.05,
                max_epochs=80,
                batch_size=12,
                seed=17,
                min_weight=0.0,
            ),
        )
        frozen = [x.clone() for x in geometry.buffers()]

        def field(t, z):
            return torch.pi * torch.stack((-z[:, 1], z[:, 0]), dim=-1)

        solver = Dopri5Config(1e-9, 1e-11, 1000)
        trajectories = integrate(
            vector_field=field, initial_states=initial, times=times, solver=solver
        )
        result = segment_trajectories(
            trajectories, vector_field=field, geometry=geometry, n_segments=4, solver=solver
        )
        angles = torch.pi * result.boundary_times
        exact = torch.stack((angles.cos(), angles.sin()), dim=-1)
        error = (result.boundary_states[:, 0] - exact).abs().max().item()
        self.assertLess(error, 1e-8)
        self.assertFalse(torch.allclose(result.boundary_times, times[::16], atol=1e-3))
        for before, after in zip(frozen, geometry.buffers(), strict=False):
            self.assertTrue(torch.equal(before, after))
        print(f"synthetic semicircle boundary state max error: {error:.9g}")
