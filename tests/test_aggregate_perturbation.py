import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl.molecular.population import MolecularPopulation
    from axolotl.optimal_transport import ConditionalTransport, DenseCoupling, ExactOT
    from axolotl.perturbation_evaluation.aggregate import (
        aggregate_response,
        evaluate_aggregate,
        healthy_radius,
        molecular_residual,
    )


@unittest.skipUnless(find_spec("torch"), "requires torch")
class AggregateTests(unittest.TestCase):
    def test_common_contributors_and_residual(self):
        x = torch.tensor([[1.0, 3.0], [5.0, 2.0]], dtype=torch.float64)
        a = x.new_tensor([[2.0, 1.0], [0.0, 3.0]])
        g = ("a", "b")
        p = MolecularPopulation.encode(a @ x, torch.square, ("x", "y"), g)
        s = x.new_tensor([1.0, -1.0])
        r = aggregate_response(p, torch.square, genes=g, signature=s, strength=0.4)
        perturbed = a @ (x * (0.4 * s).exp())
        torch.testing.assert_close(r.molecular, perturbed - p.q)
        torch.testing.assert_close(r.latent, perturbed.square() - p.z)
        residual, before, after = molecular_residual(
            r.molecular, r.molecular, scale=x.new_tensor([1, 2])
        )
        self.assertEqual(after.sum() + residual.abs().sum(), 0)
        self.assertGreater(before.min(), 0)
        with self.assertRaises(ValueError):
            aggregate_response(p, torch.square, genes=g[::-1], signature=s, strength=0)

    def test_paired_cost_and_membership(self):
        q = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
        pop = MolecularPopulation.encode(q, lambda x: x, ("a", "b"), ("g",))
        target = MolecularPopulation.encode(q * 2, lambda x: x, ("c", "d"), ("g",))
        plan = DenseCoupling(q.new_tensor([[0.1, 0.15], [0.75, 0]]), mass_tolerance=1e-12)
        law = ConditionalTransport(pop, target, plan)
        for dose in (0.0, float(torch.log(q.new_tensor(2.0)))):
            r = aggregate_response(
                pop, lambda x: x, genes=("g",), signature=q.new_ones(1), strength=dose
            )
            m = evaluate_aggregate(
                law, r, radius=0, rematch_solver=ExactOT(10000, 1e-12, 1), coverage_tolerance=0.0
            )
            self.assertTrue(torch.isnan(m["fraction_closed"][1]))
            self.assertFalse(m["direction_defined"][1])
            self.assertEqual(m["projection"][1], 0)
            self.assertEqual(m["rematched_balanced_gain"].item(), 2.5 if dose else 0)
            self.assertEqual(m["new_inside"].tolist(), [bool(dose), False])
            self.assertAlmostEqual(
                m["paired_cost_gain"].item(), 0.1 + 0.15 * 5 - 0.75 * 4 if dose else 0
            )
        self.assertEqual(healthy_radius(target.z, 0.9), 2)
