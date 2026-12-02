"""Conditional interpolant tests on explicitly synthetic software fixtures."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from axolotl.conditional_interpolant import (
        InterpolantConfig,
        LearnedInterpolant,
        LinearInterpolant,
        TrainingConfig,
        fit_interpolant,
    )
    from axolotl.geometry import EuclideanGeometry, RBFConfig, RBFGeometry
    from axolotl.optimal_transport import DenseCoupling


def learned(seed=73, activation="selu", dtype=None):
    return LearnedInterpolant(
        InterpolantConfig(2, seed, (16, 16), activation),
        device="cpu",
        dtype=torch.float64 if dtype is None else dtype,
    )


def config(**overrides):
    base = TrainingConfig(48, 0.01, 160, 10, 512, None, 0.0, 16)
    return replace(base, **overrides)


@unittest.skipUnless(find_spec("torch"), "Interpolant tests require PyTorch")
class InterpolantTests(unittest.TestCase):
    def test_linear_and_zero_initialized_learned_path(self):
        for dtype in (torch.float32, torch.float64):
            source = torch.tensor([[1.0, 2.0], [0.0, 1.0]], dtype=dtype)
            target = source.new_tensor([[5.0, 6.0], [8.0, 9.0]])
            t = source.new_tensor([[0.0], [0.25], [1.0]])
            rng = torch.get_rng_state()
            model = learned(dtype=dtype)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            linear = LinearInterpolant()
            p, v = model.position_and_velocity(t, source, target)
            self.assertEqual(p.shape, (3, 2, 2))
            self.assertEqual(v.dtype, dtype)
            self.assertEqual(p.device.type, "cpu")
            self.assertTrue(torch.equal(v, (target - source).expand(3, 2, 2)))
            self.assertTrue(torch.equal(p[1], source + 0.25 * (target - source)))
            for actual, expected in zip(
                (p, v), linear.position_and_velocity(t, source, target), strict=False
            ):
                self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(model.velocity(t, source, target), v))
            self.assertTrue(torch.equal(linear.position(t, source, target), p))

    def test_learned_jvp_analytic_and_finite_difference(self):
        # Set phi first coordinate to 2*SiLU(2*t + .4) + .3.
        model = LearnedInterpolant(
            InterpolantConfig(2, 1, (1,), "silu"), device="cpu", dtype=torch.float64
        )
        with torch.no_grad():
            model.network[0].weight.zero_()
            model.network[0].weight[0, -1] = 2.0
            model.network[0].bias.fill_(0.4)
            model.network[-1].weight.copy_(torch.tensor([[2.0], [-1.0]], dtype=torch.float64))
            model.network[-1].bias.copy_(torch.tensor([0.3, -0.7], dtype=torch.float64))
        source = torch.tensor([-1.0, 2.0], dtype=torch.float64)
        target = source.new_tensor([3.0, 4.0])
        t = source.new_tensor([0.0, 0.15, 0.4, 0.85, 1.0])
        p, v = model.position_and_velocity(t, source, target)
        self.assertTrue(torch.equal(p[0], source))
        self.assertTrue(torch.equal(p[-1], target))
        x = 2 * t + 0.4
        sigmoid = torch.sigmoid(x)
        phi = (x * sigmoid)[:, None] * source.new_tensor([2.0, -1.0]) + source.new_tensor(
            [0.3, -0.7]
        )
        dphi = (2 * sigmoid * (1 + x * (1 - sigmoid)))[:, None] * source.new_tensor([2.0, -1.0])
        analytical = target - source + (1 - 2 * t[:, None]) * phi + (t * (1 - t))[:, None] * dphi
        torch.testing.assert_close(v, analytical, rtol=1e-12, atol=1e-12)
        h = 1e-6
        central = (
            model.position(t[1:-1] + h, source, target)
            - model.position(t[1:-1] - h, source, target)
        ) / (2 * h)
        torch.testing.assert_close(v[1:-1], central, rtol=1e-7, atol=1e-8)

    def test_batch_independence_and_input_validation(self):
        model = learned()
        with torch.no_grad():
            model.network[-1].weight.fill_(0.1)
        source = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        target = -source
        t = source.new_tensor([0.3, 0.7])
        batch = model.position_and_velocity(t, source, target)
        for index in range(len(t)):
            alone = model.position_and_velocity(t[index], source[index], target[index])
            for full, single in zip(batch, alone, strict=False):
                torch.testing.assert_close(full[index], single, atol=1e-12, rtol=1e-12)
        expanded = t[0].expand_as(t)
        for actual, expected in zip(
            model.position_and_velocity(expanded, source, target),
            model.position_and_velocity(t[0], source, target),
            strict=False,
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for bad_time in (
            source.new_tensor([1.01]),
            source.new_tensor([float("nan")]),
            source.new_zeros(3),
        ):
            with self.assertRaises(ValueError):
                model.position(bad_time, source, target)
        with self.assertRaisesRegex(TypeError, "dtype"):
            model.position(t.float(), source, target)
        with self.assertRaisesRegex(ValueError, "device"):
            model.position(t, source, target.to("meta"))
        with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "inference mode"):
            model.position_and_velocity(t, source, target)

    def test_integrated_euclidean_energy(self):
        source = torch.tensor([0.0, 0.0], dtype=torch.float64)
        target = source.new_tensor([2.0, 1.0])
        t = torch.linspace(0, 1, 1025, dtype=source.dtype)
        model = learned()
        # Constant phi=[0, 2] adds a known nonstraight deformation.
        with torch.no_grad():
            model.network[-1].bias.copy_(source.new_tensor([0.0, 2.0]))
            geom = EuclideanGeometry()
            energies = []
            for path in (LinearInterpolant(), model):
                p, v = path.position_and_velocity(t, source, target)
                energies.append(torch.trapezoid(geom.squared_norm(p, v), t).item())
        self.assertEqual(energies[0], 5.0)
        self.assertAlmostEqual(energies[1], 5 + 4 / 3, places=5)
        self.assertGreater(energies[1], energies[0])

    def test_best_state_restoration_and_geometry_parameter(self):
        class ScaledGeometry(EuclideanGeometry):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

            def squared_norm(self, z, v):
                return super().squared_norm(z, v) * self.scale

        model = learned()
        geometry = ScaledGeometry()
        source = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        target = source + 1.0
        coupling = DenseCoupling(source.new_tensor([[0.5, 0.0], [0.0, 0.5]]), mass_tolerance=1e-12)
        snapshots = {}
        fixed_times = []

        def validation(path, geometry, samples, batch_size, step):
            if path is model:
                fixed_times.append(samples[0])
                snapshots[step] = path.export_state()["parameters"]
            return [10.0, 9.0, 9.5, 11.0][step]

        cfg = config(
            batch_size=8,
            max_steps=10,
            validation_frequency=1,
            validation_samples=7,
            patience=2,
            min_improvement=0.1,
        )
        initial_scale = geometry.scale.detach().clone()
        with patch(
            "axolotl.conditional_interpolant.training._validation_energy", side_effect=validation
        ):
            report = fit_interpolant(
                model, source, target, geometry=geometry, coupling=coupling, config=cfg
            )
        self.assertEqual(report["stopping_reason"], "early_stopping")
        self.assertEqual(report["steps_completed"], 3)
        self.assertEqual(report["best_step"], 1)
        self.assertTrue(all(time is fixed_times[0] for time in fixed_times))
        self.assertTrue(
            any(not torch.equal(snapshots[1][k], snapshots[3][k]) for k in snapshots[1])
        )
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, snapshots[1][name]))
        self.assertTrue(torch.equal(geometry.scale, initial_scale))
        self.assertIsNone(geometry.scale.grad)
        self.assertFalse(model.training)

    def test_invalid_alignment_and_nonfinite_gradients(self):
        model = learned()
        source = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
        coupling = DenseCoupling(source.new_ones((1, 1)), mass_tolerance=1e-12)
        cfg = config(max_steps=1, validation_samples=2, batch_size=2)
        options = dict(geometry=EuclideanGeometry(), coupling=coupling, config=cfg)
        with self.assertRaisesRegex(ValueError, "source"):
            fit_interpolant(model, source[:, :1], source, **options)
        model.network[-1].bias.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        with self.assertRaisesRegex(FloatingPointError, "gradient.*step 1"):
            fit_interpolant(model, source, source, **options)


@unittest.skipUnless(
    find_spec("torch") and find_spec("sklearn"), "RBF test requires PyTorch and sklearn"
)
class SemicircleTrainingTests(unittest.TestCase):
    def test_rbf_gradients_fit_quadrature_reproducibility_and_serialization(self):
        source = torch.tensor([[-1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        target = source.detach().neg()
        angles = torch.linspace(0, torch.pi, 36, dtype=source.dtype)
        states = torch.stack((angles.cos(), angles.sin()), dim=-1)
        geometry = RBFGeometry.fit(
            states,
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
        coupling = DenseCoupling(source.new_ones((1, 1)), mass_tolerance=1e-12)
        originals = [
            value.clone()
            for value in (source.detach(), target, coupling.probabilities, *geometry.buffers())
        ]
        rng_before = torch.get_rng_state()
        model = learned()
        t = source.new_tensor([0.2, 0.35, 0.55])
        p, v = model.position_and_velocity(t, source, target)
        for loss in (
            geometry.squared_norm(p, v.detach()).mean(),
            geometry.squared_norm(p.detach(), v).mean(),
        ):
            (grad,) = torch.autograd.grad(loss, model.network[-1].weight, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0.0)
        cfg = config()
        options = dict(geometry=geometry, coupling=coupling, config=cfg)
        report = fit_interpolant(model, source, target, **options)
        repeated = learned()
        self.assertEqual(fit_interpolant(repeated, source, target, **options), report)
        for actual, expected in zip(model.parameters(), repeated.parameters(), strict=False):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
        self.assertIsNone(source.grad)
        for current, original in zip(
            (source.detach(), target, coupling.probabilities, *geometry.buffers()),
            originals,
            strict=False,
        ):
            self.assertTrue(torch.equal(current, original))
        self.assertEqual(
            report["linear_validation_energy"], report["validation_history"][0]["energy"]
        )
        self.assertLess(report["best_validation_energy"], report["linear_validation_energy"])

        def integrate(path, points):
            with torch.no_grad():
                time = torch.linspace(0, 1, points, dtype=source.dtype)
                pos, vel = path.position_and_velocity(time, source, target)
                return torch.trapezoid(geometry.squared_norm(pos, vel), time).item(), pos

        linear_energy, _ = integrate(LinearInterpolant(), 2049)
        learned_energy, pos = integrate(model, 2049)
        self.assertLess(learned_energy, linear_energy)
        self.assertAlmostEqual(learned_energy, integrate(model, 4097)[0], places=4)
        self.assertTrue(torch.equal(pos[0], source[0]))
        self.assertTrue(torch.equal(pos[-1], target[0]))
        # The top of the unit semicircle is closer to the learned midpoint.
        apex = source.new_tensor([0.0, 1.0])
        self.assertLess((pos[1024] - apex).norm().item(), 1.0)

        buffer = BytesIO()
        torch.save(model.export_state(), buffer)
        buffer.seek(0)
        restored = LearnedInterpolant.from_state_dict(torch.load(buffer, weights_only=True))
        self.assertEqual(restored.training_metadata, report)
        for actual, expected in zip(
            restored.position_and_velocity(t, source, target),
            model.position_and_velocity(t, source, target),
            strict=False,
        ):
            self.assertTrue(torch.equal(actual, expected))
