"""ODE integration software tests using only deterministic synthetic fixtures."""

import unittest
from importlib.util import find_spec

if find_spec("torch") and find_spec("torchdiffeq"):
    import torch

    from axolotl.conditional_interpolant import (
        InterpolantConfig,
        LearnedInterpolant,
        fit_interpolant,
    )
    from axolotl.geometry import RBFConfig, RBFGeometry
    from axolotl.metric_flow_matching import (
        MLPVelocityField,
        TrainingConfig,
        VelocityFieldConfig,
        fit_velocity_field,
    )
    from axolotl.ode_integration import Dopri5Config, IntegrationError, RK4Config, integrate
    from axolotl.optimal_transport import DenseCoupling


HAS_BACKEND = bool(find_spec("torch") and find_spec("torchdiffeq"))


@unittest.skipUnless(HAS_BACKEND, "ODE integration requires PyTorch and torchdiffeq")
class IntegrationTests(unittest.TestCase):
    def test_analytical_solutions_on_nonuniform_grid(self):
        z = torch.tensor([[1.0, -2.0], [2.0, 3.0]], dtype=torch.float64)
        grid = z.new_tensor([0.0, 0.13, 0.33, 0.99, 1.0])
        t = grid[:, None, None]
        c = z.new_tensor([0.7, -0.3])
        for solver in (Dopri5Config(1e-9, 1e-11, 1000), RK4Config(0.01)):
            for case, field, expected, rk4_tolerance in (
                ("constant", lambda t, z: c.expand_as(z), z + t * c, 1e-11),
                ("time", lambda t, z: (2 * t * c).expand_as(z), z + t.square() * c, 2e-5),
                ("state", lambda t, z: 0.7 * z, z * (0.7 * t).exp(), 3e-5),
            ):
                with self.subTest(method=type(solver).__name__, case=case):
                    result = integrate(
                        vector_field=field, initial_states=z, times=grid, solver=solver
                    )
                    error = (result.states - expected).abs().max().item()
                    tolerance = rk4_tolerance if isinstance(solver, RK4Config) else 1e-8
                    self.assertLess(error, tolerance)
                    self.assertTrue(torch.equal(result.times, grid))
                    self.assertTrue(torch.equal(result.states[0], z))
                    print(
                        f"analytic {result.diagnostics.method} {case}: {error:.9g}, "
                        f"{result.diagnostics.total_evaluations} calls"
                    )

    def test_convergence_and_output_grid_independence(self):
        z = torch.tensor([[1.5], [-2.0]], dtype=torch.float64)
        grid = z.new_tensor([0.0, 0.079, 0.242, 0.67, 1.0])
        expected = z * (1.4 * grid[:, None, None]).exp()
        for coarse, fine in (
            (Dopri5Config(1e-3, 1e-5, 1000), Dopri5Config(1e-7, 1e-9, 1000)),
            (RK4Config(0.23), RK4Config(0.025)),
        ):

            def run(solver, times):
                return integrate(
                    vector_field=lambda t, z: 1.4 * z, initial_states=z, times=times, solver=solver
                )

            lo, hi = run(coarse, grid), run(fine, grid)
            lo_err = (lo.states - expected).abs().max().item()
            hi_err = (hi.states - expected).abs().max().item()
            self.assertLess(hi_err, lo_err)
            self.assertGreater(hi.diagnostics.total_evaluations, lo.diagnostics.total_evaluations)
            if isinstance(fine, RK4Config):
                sparse_grid = run(fine, grid[[0, -1]])
                self.assertEqual(
                    hi.diagnostics.total_evaluations, sparse_grid.diagnostics.total_evaluations
                )
                self.assertTrue(torch.equal(hi.states[-1], sparse_grid.states[-1]))
            print(
                f"convergence {hi.diagnostics.method}: {lo_err:.9g} -> {hi_err:.9g}, "
                f"{lo.diagnostics.total_evaluations} -> {hi.diagnostics.total_evaluations} calls"
            )

    def test_bounded_adaptive_probe_and_terminal_step_with_mlp(self):
        for dtype in (torch.float32, torch.float64):
            z = torch.tensor([[1.0], [2.0]], dtype=dtype)
            model = MLPVelocityField(VelocityFieldConfig(1, 17, (4,)), device=z.device, dtype=dtype)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.network[-1].bias.fill_(1e-4)
            for end in (0.17, 1.0):
                grid = z.new_tensor([0.0, 0.021, 0.12, end])
                seen = []

                def field(t, z, *, seen=seen, model=model):
                    seen.append(t.item())
                    return model(t, z)

                result = integrate(
                    vector_field=field,
                    initial_states=z,
                    times=grid,
                    solver=Dopri5Config(1e-5, 1e-7, 100),
                )
                self.assertEqual(len(seen), result.diagnostics.total_evaluations)
                self.assertGreater(max(seen), 0.99 * grid[-1].item())
                self.assertTrue(all(0 <= time <= grid[-1].item() for time in seen))
                torch.testing.assert_close(
                    result.states,
                    z + grid[:, None, None] * 1e-4,
                    # The float32 dense interpolant rounds its coefficients in state precision.
                    rtol=1e-5 if dtype == torch.float32 else 0,
                    atol=1e-7 if dtype == torch.float32 else 1e-12,
                )

    def test_terminal_boundary_after_adaptive_rejection(self):
        z = torch.tensor([[1.5], [-2.0]], dtype=torch.float64)
        times = z.new_tensor([0.0, 0.079, 0.242, 0.67, 0.93])
        seen = []

        def field(t, states):
            seen.append(t.item())
            return 1.4 * states

        result = integrate(
            vector_field=field, initial_states=z, times=times, solver=Dopri5Config(1e-7, 1e-9, 1000)
        )
        self.assertGreater(result.diagnostics.total_evaluations, 7)
        self.assertTrue(all(0 <= t <= times[-1].item() for t in seen))
        self.assertAlmostEqual(max(seen), times[-1].item(), places=14)

    def test_batch_order_partial_batch_and_counts(self):
        z = torch.tensor(
            [[0.1, 2.0], [1.0, 3.0], [-2.0, -4.0], [1.0, -3.0], [10.0, 1.0]], dtype=torch.float64
        )
        t = z.new_tensor([0.0, 0.04, 0.19, 0.81, 1.0])
        for solver in (Dopri5Config(1e-8, 1e-10, 1000), RK4Config(0.1)):
            reference = integrate(
                vector_field=lambda t, z: 0.7 * z, initial_states=z, times=t, solver=solver
            )
            for batch_size, effective in ((1, (1, 1, 1, 1, 1)), (2, (2, 2, 1))):
                actual = integrate(
                    vector_field=lambda t, z: 0.7 * z,
                    initial_states=z,
                    times=t,
                    solver=solver,
                    batch_size=batch_size,
                )
                diag = actual.diagnostics
                self.assertEqual(actual.states.shape, (5, 5, 2))
                self.assertEqual(diag.batch_sizes, effective)
                self.assertEqual(diag.total_evaluations, sum(diag.evaluations_per_batch))
                self.assertEqual(
                    diag.cell_evaluations,
                    sum(
                        n * calls
                        for n, calls in zip(effective, diag.evaluations_per_batch, strict=False)
                    ),
                )
                delta = (actual.states - reference.states).abs().max().item()
                self.assertLess(delta, 1e-6)
                print(f"batch {diag.method} size {batch_size}: max delta {delta:.9g}")

    def test_input_validation_and_failures(self):
        z = torch.ones((2, 2), dtype=torch.float64)
        args = dict(
            vector_field=lambda t, z: z,
            initial_states=z,
            times=z.new_tensor([0.0, 1.0]),
            solver=RK4Config(0.1),
        )
        for bad_times in (
            [0.1, 0.2],
            [0.0, 0.0],
            [0.0, -0.2],
            [0.0, 1.01],
            [0.0, float("nan")],
            [],
        ):
            with self.assertRaises(ValueError):
                integrate(**{**args, "times": z.new_tensor(bad_times)})
        for bad_states in (z[0], z[:, :0], z.float(), z * float("inf")):
            with self.assertRaises(ValueError):
                integrate(**{**args, "initial_states": bad_states})
        for field, message in (
            (lambda t, z: z[:, :1], "matching state"),
            (lambda t, z: z.float(), "matching state"),
            (lambda t, z: z.to("meta"), "matching state"),
            (lambda t, z: z * float("nan"), "nonfinite"),
        ):
            with self.assertRaisesRegex(IntegrationError, message):
                integrate(**{**args, "vector_field": field})
        for make in (
            lambda: Dopri5Config(0, 0.1, 10),
            lambda: Dopri5Config(0.1, 0.1, True),
            lambda: RK4Config(float("inf")),
            lambda: RK4Config(0),
        ):
            with self.assertRaises(ValueError):
                make()
        with self.assertRaisesRegex(IntegrationError, "max_(num_steps|internal_steps)"):
            integrate(**{**args, "solver": Dopri5Config(1e-11, 1e-12, 1)})
        zero = integrate(**{**args, "times": z.new_zeros(1), "batch_size": 1})
        self.assertEqual(zero.diagnostics.total_evaluations, 0)
        self.assertTrue(torch.equal(zero.states[0], z))

    def test_frozen_module_and_mode_restoration_on_failure(self):
        class Field(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.coefficient = torch.nn.Parameter(torch.tensor(0.1, dtype=torch.float64))
                self.dropout = torch.nn.Dropout(p=0.5)
                self.register_buffer("offset", torch.tensor(0.2, dtype=torch.float64))
                self.fail = False

            def forward(self, t, z):
                assert (
                    not torch.is_grad_enabled() and not self.training and not self.dropout.training
                )
                return (
                    z * float("nan")
                    if self.fail
                    else self.dropout(z) * self.coefficient + self.offset
                )

        field = Field()
        field.dropout.eval()
        field.coefficient.grad = torch.tensor(7.0, dtype=torch.float64)
        saved_gradient = field.coefficient.grad
        z = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        originals = [tensor.detach().clone() for tensor in (z, field.coefficient, field.offset)]
        args = dict(
            vector_field=field,
            initial_states=z,
            times=z.new_tensor([0.0, 1.0]),
            solver=RK4Config(0.1),
        )
        self.assertFalse(integrate(**args).states.requires_grad)
        field.fail = True
        with self.assertRaises(IntegrationError):
            integrate(**args)
        self.assertTrue(field.training)
        self.assertFalse(field.dropout.training)
        self.assertIs(field.coefficient.grad, saved_gradient)
        self.assertEqual(saved_gradient.item(), 7.0)
        self.assertIsNone(z.grad)
        for value, original in zip((z, field.coefficient, field.offset), originals, strict=False):
            self.assertTrue(torch.equal(value, original))


@unittest.skipUnless(
    HAS_BACKEND and find_spec("sklearn"),
    "Synthetic semicircle requires PyTorch, torchdiffeq and sklearn",
)
class SemicircleReconstructionTests(unittest.TestCase):
    def test_integrate_trained_population_field(self):
        source = torch.tensor([[-1.0, 0.0]], dtype=torch.float64)
        target = -source
        angles = torch.linspace(0, torch.pi, 36, dtype=source.dtype)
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
        coupling = DenseCoupling(source.new_ones((1, 1)), mass_tolerance=1e-12)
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
        field = MLPVelocityField(
            VelocityFieldConfig(2, 31, (24, 24), "silu"), device="cpu", dtype=source.dtype
        )
        fit_velocity_field(
            field,
            source,
            target,
            interpolant=path,
            coupling=coupling,
            config=TrainingConfig(32, 0.01, 750, 25, 129, None, 0.0, 41),
        )
        grid = torch.linspace(0, 1, 101, dtype=source.dtype)
        with torch.no_grad():
            reference = path.position(grid, source, target)[:, None, :]
        results = []
        for solver in (Dopri5Config(1e-8, 1e-10, 1000), RK4Config(0.005)):
            result = integrate(vector_field=field, initial_states=source, times=grid, solver=solver)
            error = (result.states - reference).norm(dim=-1)
            self.assertLess(error.max().item(), 0.03)
            self.assertLess((result.states[-1] - target).norm().item(), 0.03)
            diag = result.diagnostics
            print(
                f"semicircle {diag.method}: mean={error.mean().item():.9g}, "
                f"max={error.max().item():.9g}, endpoint={error[-1].item():.9g}, "
                f"calls={diag.total_evaluations}, seconds={diag.runtime_seconds:.6f}"
            )
            results.append(result.states)
        delta = (results[0] - results[1]).norm(dim=-1).max().item()
        self.assertLess(delta, 2e-5)
        print(f"semicircle solver agreement: maximum L2 difference {delta:.9g}")
