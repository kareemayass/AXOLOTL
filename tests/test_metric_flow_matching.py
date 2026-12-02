"""Metric Flow Matching software checks on deterministic synthetic fixtures."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from axolotl.conditional_interpolant import (
        Interpolant,
        InterpolantConfig,
        LearnedInterpolant,
        LinearInterpolant,
        fit_interpolant,
    )
    from axolotl.geometry import EuclideanGeometry, RBFConfig, RBFGeometry
    from axolotl.metric_flow_matching import (
        MLPVelocityField,
        TrainingConfig,
        VelocityFieldConfig,
        fit_velocity_field,
    )
    from axolotl.optimal_transport import DenseCoupling


def network(d=2, dtype=None, activation="silu"):
    return MLPVelocityField(
        VelocityFieldConfig(d, 31, (24, 24), activation), device="cpu", dtype=dtype or torch.float64
    )


def config(**overrides):
    return replace(TrainingConfig(32, 0.01, 300, 25, 129, None, 0.0, 41), **overrides)


def diagonal(source):
    n = len(source)
    return DenseCoupling(torch.eye(n, dtype=source.dtype) / n, mass_tolerance=1e-12)


@unittest.skipUnless(find_spec("torch"), "Velocity-field tests require PyTorch")
class FlowMatchingTests(unittest.TestCase):
    def test_network_contract_and_private_initialization(self):
        for dtype in (torch.float32, torch.float64):
            rng = torch.get_rng_state()
            model = network(dtype=dtype, activation="selu")
            duplicate = network(dtype=dtype, activation="selu")
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            for a, b in zip(model.parameters(), duplicate.parameters(), strict=False):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue((model.network[-1].weight != 0).any())
            z = torch.tensor([[1.0, 2.0], [-1.0, 0.0]], dtype=dtype)
            t = z.new_tensor([[0.1], [0.4], [0.9]])
            field = model(t, z)
            self.assertEqual(
                (field.shape, field.dtype, field.device.type), ((3, 2, 2), dtype, "cpu")
            )
            for i in range(3):
                for j in range(2):
                    torch.testing.assert_close(field[i, j], model(t[i, 0], z[j]))
            for invalid in (z.new_tensor(float("nan")), z.new_tensor(1.1), z.new_zeros(3)):
                with self.assertRaises(ValueError):
                    model(invalid, z)
            with self.assertRaisesRegex(ValueError, "device"):
                model(t, z.to("meta"))
            with self.assertRaisesRegex(TypeError, "dtype"):
                model(t, z.to(torch.float16))
            with self.assertRaisesRegex(ValueError, "coordinate"):
                model(t, z[:, :1])

    def test_analytical_objectives_and_euclidean_default(self):
        model = network()
        source = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
        target = source.clone()
        with torch.no_grad():
            for weight in model.parameters():
                weight.zero_()
            model.network[-1].bias.copy_(source.new_tensor([3.0, 4.0]))
        options = dict(
            interpolant=LinearInterpolant(),
            coupling=diagonal(source),
            config=config(max_steps=1, batch_size=3, validation_samples=4),
        )
        state = model.export_state()
        default = fit_velocity_field(model, source, target, **options)
        explicit = fit_velocity_field(
            MLPVelocityField.from_state_dict(state),
            source,
            target,
            geometry=EuclideanGeometry(),
            **options,
        )
        self.assertEqual(default, explicit)
        self.assertEqual(default["validation_history"][0]["loss"], 25.0)
        geom = RBFGeometry(
            source, source.new_ones(1), source.new_full((1,), 0.75), epsilon=source.new_tensor(0.5)
        )
        result = fit_velocity_field(
            MLPVelocityField.from_state_dict(state), source, target, geometry=geom, **options
        )
        self.assertEqual(result["validation_history"][0]["loss"], 20.0)

    def test_translation_and_reproducibility(self):
        source = torch.tensor(
            [[-1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [1.0, 2.0]], dtype=torch.float64
        )
        velocity = source.new_tensor([0.7, -0.4])
        target = source + velocity
        coupling = diagonal(source)
        options = dict(interpolant=LinearInterpolant(), coupling=coupling, config=config())
        model = network()
        rng = torch.get_rng_state()
        report = fit_velocity_field(model, source, target, **options)
        duplicate = network()
        self.assertEqual(report, fit_velocity_field(duplicate, source, target, **options))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        t = torch.linspace(0.01, 0.99, 101, dtype=source.dtype)[:, None]
        with torch.no_grad():
            prediction = model(t, source + t[..., None] * velocity)
        mse = (prediction - velocity).square().sum(-1).mean().item()
        self.assertLess(mse, 0.0005)
        self.assertLess(report["best_validation_loss"], report["validation_history"][0]["loss"])
        self.assertTrue(torch.equal(prediction, duplicate(t, source + t[..., None] * velocity)))
        print(
            f"synthetic translation: {report['validation_history'][0]['loss']:.9g} -> "
            f"{report['best_validation_loss']:.9g}, independent {mse:.9g}"
        )

    def test_default_selu_translation(self):
        source = torch.tensor(
            [[-1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [1.0, 2.0]], dtype=torch.float64
        )
        expected = source.new_tensor([0.7, -0.4])
        model = MLPVelocityField(
            VelocityFieldConfig(latent_dim=2, seed=31, hidden_dims=(24, 24)),
            device=source.device,
            dtype=source.dtype,
        )
        self.assertEqual(model.config.activation, "selu")
        self.assertIsInstance(model.network[1], torch.nn.SELU)
        report = fit_velocity_field(
            model,
            source,
            source + expected,
            interpolant=LinearInterpolant(),
            coupling=diagonal(source),
            config=config(),
        )
        initial = report["validation_history"][0]["loss"]
        best = report["best_validation_loss"]
        # Evaluate all paths on a deterministic time grid outside the sampling loop.
        times = torch.linspace(0.01, 0.99, 101, dtype=source.dtype)[:, None]
        with torch.no_grad():
            predicted = model(times, source + times[..., None] * expected)
        error = (predicted - expected).square().sum(dim=-1).mean().item()
        self.assertLess(best, initial * 0.01)
        self.assertLess(error, 0.0005)
        print(
            f"synthetic SELU translation: {initial:.9g} -> {best:.9g} "
            f"(best step {report['best_step']}), independent {error:.9g}"
        )

    def test_known_time_dependent_velocity(self):
        class QuadraticPath(Interpolant):
            def position(self, t, z_source, z_target):
                return z_source + t[..., None].square() * (z_target - z_source)

            def position_and_velocity(self, t, z_source, z_target):
                return self.position(t, z_source, z_target), 2 * t[..., None] * (
                    z_target - z_source
                )

        source = torch.tensor([[0.0], [0.5], [1.0], [1.5]], dtype=torch.float64)
        target = source + 1
        model = network(d=1)
        report = fit_velocity_field(
            model,
            source,
            target,
            interpolant=QuadraticPath(),
            coupling=diagonal(source),
            config=config(max_steps=450),
        )
        t = torch.linspace(0.015, 0.985, 101, dtype=source.dtype)[:, None]
        with torch.no_grad():
            mse = (
                (model(t, source + t[..., None].square()) - 2 * t[..., None]).square().mean().item()
            )
        self.assertLess(mse, 0.003)
        print(
            f"synthetic time dependence: {report['validation_history'][0]['loss']:.9g} -> "
            f"{report['best_validation_loss']:.9g}, independent {mse:.9g}"
        )

    def test_fixed_supervision_best_restore_and_frozen_state(self):
        class CountingPath(LinearInterpolant):
            def __init__(self):
                super().__init__()
                self.calls = 0
                self.velocity_scale = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))

            def position_and_velocity(self, *args):
                self.calls += 1
                assert not torch.is_grad_enabled() and not self.training
                z, u = super().position_and_velocity(*args)
                return z, u * self.velocity_scale

        class ScaledGeometry(EuclideanGeometry):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
                self.register_buffer("offset", torch.tensor(1.0, dtype=torch.float64))

            def squared_norm(self, z, v):
                return super().squared_norm(z, v) * (self.scale + self.offset)

        source = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
        target = source.detach() + 1.0
        coupling = diagonal(source)
        model, path, geom = network(), CountingPath(), ScaledGeometry()
        frozen = (
            source,
            target,
            coupling.probabilities,
            coupling.source_positions,
            coupling.target_positions,
            path.velocity_scale,
            geom.scale,
            geom.offset,
        )
        originals = [x.detach().clone() for x in frozen]
        snapshots, samples = [], []

        def validation(model, geometry, batch, batch_size):
            snapshots.append(model.export_state()["parameters"])
            samples.append(batch)
            return [2.0, 1.0, 1.5, 2.0][len(snapshots) - 1]

        with patch(
            "axolotl.metric_flow_matching.training._validation_loss", side_effect=validation
        ):
            report = fit_velocity_field(
                model,
                source,
                target,
                interpolant=path,
                coupling=coupling,
                geometry=geom,
                config=config(
                    batch_size=3,
                    validation_samples=8,
                    max_steps=10,
                    validation_frequency=1,
                    patience=2,
                    min_improvement=0.1,
                ),
            )
        self.assertEqual(
            (report["stopping_reason"], report["steps_completed"], report["best_step"]),
            ("early_stopping", 3, 1),
        )
        self.assertEqual(path.calls, 6)
        self.assertTrue(all(batch is samples[0] for batch in samples))
        self.assertTrue(
            any(not torch.equal(snapshots[1][k], snapshots[3][k]) for k in snapshots[1])
        )
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, snapshots[1][key]))
        for actual, original in zip(frozen, originals, strict=False):
            self.assertTrue(torch.equal(actual, original))
            self.assertIsNone(actual.grad)
        self.assertTrue(path.training and geom.training)

    def test_invalid_population_and_nonfinite_loss_or_gradient(self):
        model = network()
        source = torch.zeros((1, 2), dtype=torch.float64)
        options = dict(
            interpolant=LinearInterpolant(),
            coupling=diagonal(source),
            config=config(max_steps=1, validation_samples=3),
        )
        with self.assertRaisesRegex(ValueError, "latent_dim"):
            fit_velocity_field(model, source[:, :1], source, **options)
        with patch(
            "axolotl.metric_flow_matching.training._validation_loss", return_value=float("inf")
        ):
            with self.assertRaisesRegex(FloatingPointError, "validation loss at step 0"):
                fit_velocity_field(model, source, source, **options)
        model.network[-1].bias.register_hook(
            lambda gradient: torch.full_like(gradient, float("nan"))
        )
        with self.assertRaisesRegex(FloatingPointError, "gradient.*step 1"):
            fit_velocity_field(model, source, source, **options)


@unittest.skipUnless(
    find_spec("torch") and find_spec("sklearn"), "RBF fixture needs PyTorch and sklearn"
)
class GeometryAwareTests(unittest.TestCase):
    def test_geometry_aware_supervision_and_restored_inference(self):
        source = torch.tensor([[-1.0, 0.0]], dtype=torch.float64)
        target = -source
        angle = torch.linspace(0, torch.pi, 36, dtype=source.dtype)
        cloud = torch.stack((angle.cos(), angle.sin()), dim=-1)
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
        coupling = diagonal(source)
        path = LearnedInterpolant(
            InterpolantConfig(2, 73, (16, 16)), device="cpu", dtype=source.dtype
        )
        fit_interpolant(
            path,
            source,
            target,
            geometry=geometry,
            coupling=coupling,
            config=TrainingConfig(48, 0.01, 160, 10, 512, None, 0.0, 16),
        )
        frozen = path.export_state()["parameters"]
        model = network()
        report = fit_velocity_field(
            model, source, target, interpolant=path, coupling=coupling, config=config(max_steps=750)
        )
        for key, value in path.state_dict().items():
            self.assertTrue(torch.equal(frozen[key], value))
        self.assertTrue(all(p.grad is None for p in path.parameters()))
        self.assertEqual(report["geometry"], "EuclideanGeometry")
        t = torch.linspace(0.005, 0.995, 201, dtype=source.dtype)
        with torch.no_grad():
            position, target_velocity = path.position_and_velocity(t, source, target)
            prediction = model(t, position)
            mse = (prediction - target_velocity).square().sum(-1).mean().item()
        self.assertLess(report["best_validation_loss"], report["validation_history"][0]["loss"])
        self.assertLess(mse, 0.025)
        print(
            f"synthetic semicircle: {report['validation_history'][0]['loss']:.9g} -> "
            f"{report['best_validation_loss']:.9g}, independent {mse:.9g}"
        )

        buffer = BytesIO()
        torch.save(model.export_state(), buffer)
        buffer.seek(0)
        restored = MLPVelocityField.from_state_dict(torch.load(buffer, weights_only=True))
        self.assertEqual(restored.training_metadata, report)
        with torch.no_grad():
            self.assertTrue(torch.equal(prediction, restored(t, position)))
