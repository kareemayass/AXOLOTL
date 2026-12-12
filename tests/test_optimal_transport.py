"""Optimal transport software checks on explicitly synthetic fixtures."""

import unittest
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from axolotl.optimal_transport import (
        Coupling,
        DenseCoupling,
        ExactOT,
        OTConvergenceError,
        SinkhornOT,
        SparseCoupling,
        global_coupling,
        minibatch_coupling,
        squared_euclidean_cost,
    )


def generator(seed=37):
    return torch.Generator(device="cpu").manual_seed(seed)


@unittest.skipUnless(find_spec("torch"), "Optimal transport requires PyTorch")
class CostAndSamplingTests(unittest.TestCase):
    def test_cost(self):
        for dtype in (torch.float32, torch.float64):
            source = torch.tensor([[1, 2], [3, 6]], dtype=dtype, requires_grad=True)
            target = torch.tensor([[1, 2], [2, 2], [5, 3]], dtype=dtype)
            cost = squared_euclidean_cost(source, target)
            torch.testing.assert_close(cost, cost.new_tensor([[0, 1, 17], [20, 17, 13]]))
            self.assertFalse(cost.requires_grad)
            # Nearby states with a large shared offset retain their distance.
            torch.testing.assert_close(squared_euclidean_cost(source + 1e6, target + 1e6), cost)

    def test_invalid_states_and_plans(self):
        with self.assertRaisesRegex(ValueError, "coordinate dimension"):
            squared_euclidean_cost(torch.ones(2, 3), torch.ones(2, 1))
        with self.assertRaisesRegex(TypeError, "share dtype"):
            squared_euclidean_cost(torch.ones(2, 3), torch.ones(2, 3).double())
        with self.assertRaisesRegex(ValueError, "finite"):
            squared_euclidean_cost(torch.ones(2, 1), torch.tensor([[float("nan")]]))
        for values in ([[0.7, 0.4]], [[1.1, -0.1]], [[1.0, float("nan")]]):
            with self.assertRaisesRegex(ValueError, "probabilities"):
                DenseCoupling(torch.tensor(values), mass_tolerance=1e-6)
        with self.assertRaisesRegex(ValueError, "unique"):
            SparseCoupling(
                torch.tensor([0.5, 0.5]),
                torch.tensor([0, 0]),
                torch.tensor([0, 0]),
                (1, 1),
                mass_tolerance=1e-6,
            )

    def test_sampling_reuse_reproducibility_and_empirical_frequencies(self):
        probabilities = torch.tensor([[0.0, 0.25], [0.5, 0.25]], dtype=torch.float64)
        dense = DenseCoupling(probabilities, mass_tolerance=1e-12)
        rows, cols = probabilities.nonzero(as_tuple=True)
        sparse = SparseCoupling(probabilities[rows, cols], rows, cols, (2, 2), mass_tolerance=1e-12)
        rng_state = torch.get_rng_state()
        source, target = dense.sample(20_000, generator=generator())
        repeated = dense.sample(20_000, generator=generator())
        alternate = sparse.sample(20_000, generator=generator())
        for axis, expected in enumerate((source, target)):
            self.assertTrue(torch.equal(repeated[axis], expected))
            self.assertTrue(torch.equal(alternate[axis], expected))
        counts = torch.bincount(source * 2 + target, minlength=4)
        self.assertEqual(counts[0].item(), 0)
        self.assertGreater(counts.max().item(), 1)
        torch.testing.assert_close(
            counts.double() / 20_000, probabilities.flatten(), atol=0.01, rtol=0
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
        self.assertEqual(dense.sample(0, generator=generator())[0].numel(), 0)
        with self.assertRaisesRegex(ValueError, "explicit CPU"):
            sparse.sample(1, generator=None)

    def test_coupling_state_shares_tensors_and_copies_metadata(self):
        probabilities = torch.tensor([[0.25, 0.75]], dtype=torch.float64)
        plan = DenseCoupling(probabilities, mass_tolerance=1e-12, metadata={"config": {"seed": 41}})
        state = plan.state_dict()
        self.assertEqual(state["probabilities"].data_ptr(), probabilities.data_ptr())
        self.assertEqual(state["target_positions"].data_ptr(), plan.target_positions.data_ptr())
        state["metadata"]["config"]["seed"] = 99
        self.assertEqual(plan.metadata["config"]["seed"], 41)
        original = plan.sample(64, generator=generator())
        state["probabilities"] = state["probabilities"].clone()
        state["probabilities"][0] = torch.tensor([1.0, 0.0])
        replacement = Coupling.from_state_dict(state)
        self.assertTrue((replacement.sample(64, generator=generator())[1] == 0).all())
        self.assertTrue(torch.equal(plan.sample(64, generator=generator())[1], original[1]))

    def test_both_representations_round_trip(self):
        dense = DenseCoupling(torch.tensor([[0.25, 0.75]]), mass_tolerance=1e-7)
        sparse = SparseCoupling(
            dense.probabilities[0],
            torch.tensor([0, 0]),
            torch.tensor([0, 1]),
            (1, 2),
            mass_tolerance=1e-7,
            source_positions=torch.tensor([11]),
            target_positions=torch.tensor([6, 4]),
            metadata={"strategy": "minibatch"},
        )
        for plan in (dense, sparse):
            artifact = BytesIO()
            torch.save(plan.state_dict(), artifact)
            artifact.seek(0)
            restored = Coupling.from_state_dict(torch.load(artifact, weights_only=True))
            self.assertIs(type(restored), type(plan))
            self.assertEqual(restored.metadata, plan.metadata)
            for original, actual in zip(
                plan.sample(20, generator=generator()),
                restored.sample(20, generator=generator()),
                strict=False,
            ):
                self.assertTrue(torch.equal(original, actual))


@unittest.skipUnless(find_spec("torch") and find_spec("ot"), "Solver tests require PyTorch and POT")
class SolverTests(unittest.TestCase):
    def setUp(self):
        self.exact = ExactOT(max_iterations=100, marginal_tolerance=1e-12, num_threads=1)

    def test_weighted_rectangular(self):
        x = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
        y = x.new_tensor([[0.0], [1.0], [2.0]])
        a = x.new_tensor([0.4, 0.6])
        b = x.new_tensor([0.2, 0.3, 0.5])
        plan = global_coupling(x, y, solver=self.exact, source_weights=a, target_weights=b)
        dense = x.new_zeros((2, 3))
        dense[plan.rows, plan.columns] = plan.probabilities
        torch.testing.assert_close(
            dense, x.new_tensor([[0.2, 0.2, 0], [0, 0.1, 0.5]]), atol=1e-12, rtol=0
        )
        for dtype, tol in ((torch.float32, 2e-7), (torch.float64, 1e-12)):
            # Constant cost gives the independent product law under entropy regularization.
            cost = dense.to(dtype).zero_()
            result = SinkhornOT(0.5, 100, tol, tol).solve(
                cost, source_weights=a.to(dtype), target_weights=b.to(dtype)
            )
            torch.testing.assert_close(
                result.probabilities, torch.outer(a, b).to(dtype), atol=tol, rtol=0
            )

    def test_zero_and_default_marginals(self):
        cost = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]], dtype=torch.float64)
        for solver in (self.exact, SinkhornOT(1.0, 500, 1e-13, 1e-12)):

            def dense(solver=solver, **kwargs):
                p = solver.solve(cost, **kwargs)
                if isinstance(p, DenseCoupling):
                    return p.probabilities
                matrix = torch.zeros_like(cost)
                matrix[p.rows, p.columns] = p.probabilities
                return matrix

            a = cost.new_tensor([0, 1])
            b = cost.new_tensor([0.25, 0, 0.75])
            torch.testing.assert_close(
                dense(source_weights=a, target_weights=b), torch.outer(a, b), atol=1e-12, rtol=0
            )
            torch.testing.assert_close(
                dense(target_weights=b).sum(1), cost.new_full((2,), 0.5), atol=1e-12, rtol=0
            )
            self.assertTrue(
                torch.equal(
                    dense(),
                    dense(
                        source_weights=cost.new_full((2,), 0.5),
                        target_weights=cost.new_full((3,), 1 / 3),
                    ),
                )
            )

    def test_invalid_marginals(self):
        cost = torch.ones((2, 3), dtype=torch.float64)
        for solver in (self.exact, SinkhornOT(1.0, 100, 1e-12, 1e-12)):
            for w in (
                [1.0],
                [[0.5, 0.5]],
                [-0.1, 1.1],
                [0, 0],
                [0.5, 0.6],
                [float("nan"), 0],
                [0, float("inf")],
            ):
                with self.assertRaises(ValueError):
                    solver.solve(cost, source_weights=cost.new_tensor(w))
            with self.assertRaises(ValueError):
                solver.solve(cost, target_weights=cost.new_tensor([0.5, 0.5]))
            with self.assertRaises(TypeError):
                solver.solve(cost, source_weights=torch.tensor([0.5, 0.5], dtype=torch.float32))

    def test_rejects_uniform_backend_plan_for_weighted_problem(self):
        import ot

        cost = torch.zeros((2, 2), dtype=torch.float64)
        a = cost.new_tensor([0.25, 0.75])
        wrong = cost.new_full((2, 2), 0.25).numpy()
        log = {"warning": None, "cost": 0.0, "result_code": 1}
        with (
            patch.object(ot, "emd", return_value=(wrong, log)),
            self.assertRaisesRegex(OTConvergenceError, "marginal"),
        ):
            self.exact.solve(cost, source_weights=a)
        with (
            patch.object(
                ot.bregman, "sinkhorn_log", return_value=(wrong, {"err": [0.0], "niter": 1})
            ),
            self.assertRaisesRegex(OTConvergenceError, "marginal"),
        ):
            SinkhornOT(1.0, 100, 1e-12, 1e-12).solve(cost, target_weights=a)

    def test_unequal_exact_solution(self):
        # Ordered points yield the unique monotone transport plan.
        source = torch.tensor([[0.0], [2.0]], dtype=torch.float64)
        target = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
        plan = global_coupling(source, target, solver=self.exact)
        expected = source.new_tensor([[1 / 3, 1 / 6, 0], [0, 1 / 6, 1 / 3]])
        actual = torch.zeros_like(expected)
        actual[plan.rows, plan.columns] = plan.probabilities
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
        self.assertAlmostEqual(plan.metadata["diagnostics"]["transport_cost"], 1 / 3)
        self.assertEqual(plan.metadata["strategy"], "global")

    def test_sinkhorn_analytic_entropy_and_residuals(self):
        # The plan is symmetric and its diagonal/off-diagonal ratio is exp(1/reg).
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 2e-7)):
            cost = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
            plan = SinkhornOT(0.5, 100, tol, tol).solve(cost)
            diag = 0.5 / (1 + torch.exp(cost.new_tensor(-2.0)).item())
            expected = cost.new_tensor([[diag, 0.5 - diag], [0.5 - diag, diag]])
            torch.testing.assert_close(plan.probabilities, expected, atol=tol, rtol=0)

        cost = torch.tensor([[0.0, 1.0, 4.0], [4.0, 1.0, 0.0]], dtype=torch.float64)
        plan = SinkhornOT(0.5, 100, 1e-12, 1e-12).solve(cost)
        for axis, expected in ((1, cost.new_full((2,), 0.5)), (0, cost.new_full((3,), 1 / 3))):
            torch.testing.assert_close(plan.probabilities.sum(axis), expected, atol=1e-12, rtol=0)
        self.assertTrue((plan.probabilities >= 0).all())
        self.assertAlmostEqual(plan.probabilities.sum().item(), 1.0)

    def test_invalid_costs_and_failed_status(self):
        cost = torch.tensor([[0.0, 1.0, 4.0], [2.0, 0.0, 5.0]], dtype=torch.float64)
        with self.assertRaisesRegex(TypeError, "float64"):
            self.exact.solve(cost.float())
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.exact.solve(cost - 1)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            self.exact.solve(cost[:, :0])
        with (
            self.assertWarnsRegex(UserWarning, "numItermax"),
            self.assertRaises(OTConvergenceError),
        ):
            ExactOT(1, 1e-12, 1).solve(cost)
        with self.assertWarnsRegex(UserWarning, "Sinkhorn"), self.assertRaises(OTConvergenceError):
            SinkhornOT(0.1, 1, 1e-12, 1e-12).solve(cost)

    def test_sparse_conversion_preserves_small_positive_entries(self):
        import ot

        cost = torch.ones((2, 2), dtype=torch.float64)
        small = 1e-16
        plan = cost.new_tensor([[0.5 - small, small], [small, 0.5 - small]])
        log = {"warning": None, "cost": 1.0, "result_code": 1}
        with patch.object(ot, "emd", return_value=(plan.numpy(), log)):
            sparse = self.exact.solve(cost)
        self.assertTrue(torch.equal(sparse.probabilities, plan.flatten()))
        self.assertEqual(sparse.probabilities.numel(), 4)

    def test_minibatch_round_trip_to_population_positions(self):
        source = torch.arange(7, dtype=torch.float64)[:, None]
        target = torch.arange(11, dtype=torch.float64)[:, None]
        expected_gen = generator()
        src = torch.randperm(7, generator=expected_gen)[:3]
        dst = torch.randperm(11, generator=expected_gen)[:4]
        state = torch.get_rng_state()
        plan = minibatch_coupling(
            source,
            target,
            solver=self.exact,
            source_size=3,
            target_size=4,
            generator=generator(),
        )
        self.assertTrue(torch.equal(plan.source_positions, src))
        self.assertTrue(torch.equal(plan.target_positions, dst))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        restored = Coupling.from_state_dict(plan.state_dict())
        full = self.exact.solve(squared_euclidean_cost(source[src], target[dst]))
        local_rows, local_cols = full.sample(40, generator=generator())
        actual_rows, actual_cols = restored.sample(40, generator=generator())
        self.assertTrue(torch.equal(actual_rows, src[local_rows]))
        self.assertTrue(torch.equal(actual_cols, dst[local_cols]))
        self.assertEqual(restored.metadata["population_sizes"], (7, 11))
