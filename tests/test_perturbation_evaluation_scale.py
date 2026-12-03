"""Representative-size software fixtures without biologically calibrated data."""

import math
import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl.perturbation_evaluation import (
        ExpressionPopulation,
        Intervention,
        ResponseMatrix,
        ResponseVector,
        evaluate_forward,
        signature_diagnostics,
        synthetic_recovery,
    )


@unittest.skipUnless(find_spec("torch"), "Perturbation evaluation tests require PyTorch")
class RepresentativeFidelityTests(unittest.TestCase):
    def test_5000_cells_1993_genes_118_targets_clipping_and_nonunique_recovery(self):
        cells, genes, targets = 5000, 1993, 118
        gene_ids = tuple(f"synthetic_gene_{g}" for g in range(genes))
        target_ids = gene_ids[:targets]
        # One quarter of cells express a given gene. Nonzero cells alternate
        # between 1/8 and 1/4, with exactly balanced support in each phase.
        x = torch.zeros((cells, genes), dtype=torch.float32)
        positive_rows = (torch.arange(cells // 4) % 2 + 1).float()[:, None] / 8
        for phase in range(4):
            x[phase::4, phase::4] = positive_rows
        self.assertEqual(int(torch.count_nonzero(x[:, 202])), cells // 4)
        pop = ExpressionPopulation(x, gene_ids)

        signatures = torch.zeros((genes, targets), dtype=x.dtype)
        coordinate = torch.arange(targets)
        signatures[200 + coordinate, coordinate] = 1
        signatures[:, 1] = signatures[:, 0]
        diagnostic = signature_diagnostics(ResponseMatrix(signatures, gene_ids, target_ids))
        self.assertAlmostEqual(diagnostic.mutual_coherence, 1)
        self.assertEqual(diagnostic.numerical_rank, 117)
        self.assertTrue(diagnostic.rank_deficient)
        expected_singular_values = torch.ones(targets, dtype=torch.float64)
        expected_singular_values[0] = math.sqrt(2)
        expected_singular_values[-1] = 0
        torch.testing.assert_close(diagnostic.singular_values, expected_singular_values)

        def fixture_forward(baseline, u):
            # A software fixture with clipping and a fixed baseline bias.
            return (baseline + signatures @ u).clamp_min_(0).add_(0.25)

        u = x.new_zeros(targets)
        u[0], u[2] = 0.125, -0.125
        true = Intervention(u, target_ids)
        wrong_values = x.new_zeros(targets)
        wrong_values[1], wrong_values[2] = 0.125, -0.125
        wrong = Intervention(wrong_values, target_ids)
        prediction = evaluate_forward(fixture_forward, pop, wrong)
        # The intended -1/8 edit is realized in 1/4 of the population only.
        # Neither the original target genes nor other features receive edits.
        expected = torch.zeros(genes, dtype=torch.float64)
        expected[200], expected[202] = 0.125, -0.03125
        torch.testing.assert_close(prediction.response.values, expected, atol=0, rtol=0)
        self.assertGreaterEqual(prediction.perturbed_prediction.values.min().item(), 0.25)
        self.assertEqual(prediction.baseline_prediction.values[0, 200].item(), 0.375)
        self.assertEqual(prediction.perturbed_prediction.values[0, 202].item(), 0.25)
        self.assertEqual(prediction.response.values[:targets].count_nonzero().item(), 0)
        self.assertEqual(x[0, 200].item(), 0.125)
        reference = ResponseVector(expected, gene_ids)
        result = synthetic_recovery(
            true,
            wrong,
            support_threshold=0,
            observed_response=reference,
            predicted_response=prediction.response,
            change_threshold=0.01,
        )
        self.assertEqual(result.support.f1, 0.5)
        self.assertEqual(result.direction_recovery, 0.5)
        self.assertEqual(result.response.all_genes.rmse, 0)
        self.assertEqual(result.response.responsive_genes.gene_count, 2)
