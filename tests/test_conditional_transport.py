import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl.molecular.population import MolecularPopulation
    from axolotl.optimal_transport import DenseCoupling, ExactOT, squared_euclidean_cost
    from axolotl.optimal_transport.conditional import (
        ConditionalTransport,
        molecular_change,
        nearest_coupling,
    )


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class ConditionalTests(unittest.TestCase):
    def pop(self, values, ids):
        return MolecularPopulation.encode(
            torch.tensor(values, dtype=torch.float64)[:, None], lambda q: q.square(), ids, ("gene",)
        )

    def test_conditional_law_nonuniform_mass_and_original_positions(self):
        src = self.pop([1, 3], ("x", "y"))
        target = self.pop([0, 2, 5], ("a", "b", "c"))
        plan = DenseCoupling(
            torch.tensor([[0.1, 0.3], [0.6, 0]], dtype=torch.float64),
            source_positions=torch.tensor([1, 0]),
            target_positions=torch.tensor([2, 0]),
            mass_tolerance=1e-12,
        )
        law = ConditionalTransport(src, target, plan)
        pos, p = law.destinations(0)
        self.assertEqual(pos.tolist(), [2, 0])
        torch.testing.assert_close(p, p.new_tensor([0.25, 0.75]))
        obj = law.objectives()
        torch.testing.assert_close(obj.molecular_destination[:, 0], p.new_tensor([1.25, 5]))
        torch.testing.assert_close(obj.latent_displacement[:, 0], p.new_tensor([6.25 - 9, 25 - 1]))
        self.assertNotEqual(
            obj.latent_destination[0].item(), obj.molecular_destination[0].square().item()
        )

    def test_refit_and_fixed_decomposition(self):
        src = self.pop([0, 2], ("x", "y"))
        later = self.pop([2, 0], src.observations)
        target = self.pop([0, 2], ("a", "b"))

        def fit(s):
            return ConditionalTransport.fit(
                s, target, solver=ExactOT(10000, 1e-10, 1), cost_function=squared_euclidean_cost
            )

        original = fit(src)
        fresh = fit(later)
        fixed = original.with_fixed_correspondence(later)
        self.assertEqual(fresh.destinations(0)[0].tolist(), [1])
        self.assertEqual(fixed.destinations(0)[0].tolist(), [0])
        for law in (fresh, fixed):
            change = molecular_change(original, law)
            torch.testing.assert_close(
                change.total,
                law.objectives().molecular_displacement
                - original.objectives().molecular_displacement,
            )
        self.assertEqual(
            molecular_change(original, fixed).destination_movement.abs().max().item(), 0
        )
        with self.assertRaises(ValueError):
            original.with_fixed_correspondence(self.pop([0, 2], ("y", "x")))
        with self.assertRaises(ValueError):
            molecular_change(original, fit(self.pop([0, 2], ("y", "x"))))

    def test_entropic_rectangular_constant_cost(self):
        from axolotl.optimal_transport import SinkhornOT

        source = self.pop([2, 4], ("s", "t"))
        target = self.pop([1, 3, 5], ("a", "b", "c"))
        law = ConditionalTransport.fit(
            source,
            target,
            solver=SinkhornOT(1.0, 100, 1e-12, 1e-10),
            cost_function=lambda x, y: x.new_ones((len(x), len(y))),
        )
        expected = source.q.new_full((2, 1), 3.0)
        torch.testing.assert_close(law.objectives().molecular_destination, expected)
        for i in range(2):
            positions, weights = law.destinations(i)
            self.assertEqual(positions.tolist(), [0, 1, 2])
            torch.testing.assert_close(weights, weights.new_full((3,), 1 / 3))
        altered = self.pop([1, 3, 9], target.observations)
        with self.assertRaisesRegex(ValueError, "identical reference"):
            molecular_change(law, ConditionalTransport(source, altered, law.plan))

    def test_nearest_and_undefined_row(self):
        pop = self.pop([1, 3], ("x", "y"))
        cost = pop.q.new_tensor([[0, 0], [0, 1]])
        law = ConditionalTransport(
            pop, pop, nearest_coupling(cost, cost.new_tensor([0.2, 0.8]), mass_tolerance=1e-12)
        )
        for i in range(2):
            self.assertEqual(law.destinations(i)[0].tolist(), [0])
            self.assertEqual(law.destinations(i)[1].item(), 1)
        with self.assertRaisesRegex(ValueError, "positive mass"):
            ConditionalTransport(pop, pop, DenseCoupling(cost, mass_tolerance=1e-12))
