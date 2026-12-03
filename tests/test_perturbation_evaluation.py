"""Independent analytical and synthetic checks for Module 8."""

import math
import unittest
from dataclasses import replace
from importlib.util import find_spec

if find_spec("torch"):
    import torch
    from torch import nn

    from axolotl.perturbation_evaluation import (
        ExpressionPopulation,
        Intervention,
        MatchingConfig,
        RankedTargets,
        RankInterval,
        ResponseMatrix,
        ResponseVector,
        TargetUniverse,
        evaluate_comparisons,
        evaluate_forward,
        evaluate_inverse,
        intervened_gene_mask,
        no_intervention,
        probe_signatures,
        rank_by_expression_change,
        rank_by_network_degree,
        ranking_recovery,
        response_fidelity,
        reverse_directions,
        run_sensitivity,
        sample_matched_interventions,
        signature_diagnostics,
        synthetic_recovery,
        target_jaccard,
        target_set_recovery,
        target_support,
    )


@unittest.skipUnless(find_spec("torch"), "Perturbation evaluation tests require PyTorch")
class ResponseTests(unittest.TestCase):
    def test_perfect_opposite_and_wrong_magnitude(self):
        genes = ("a", "b", "c", "d")
        d = torch.tensor([1.0, -2.0, 0.0, 2.0], dtype=torch.float64)
        observed = ResponseVector(d, genes)
        for scale, sign, error, rmse, agreement in (
            (1, 1, 0, 0, 1),
            (-1, -1, 2, 3, 0.25),
            (2, 1, 1, 1.5, 1),
        ):
            with self.subTest(scale=scale):
                metrics = response_fidelity(
                    ResponseVector(d * scale, genes), observed, change_threshold=1
                ).all_genes
                for correlation in (metrics.pearson, metrics.spearman, metrics.cosine_similarity):
                    self.assertAlmostEqual(correlation, sign)
                self.assertAlmostEqual(metrics.rmse, rmse)
                self.assertAlmostEqual(metrics.relative_l2_error, error)
                self.assertAlmostEqual(metrics.magnitude_ratio, abs(scale))
                self.assertEqual(metrics.directional_agreement, agreement)
                self.assertEqual(metrics.undefined, {})

    def test_ranks_shared_mask_threshold_and_empty_subsets(self):
        genes = tuple("abcd")
        observed = ResponseVector(torch.tensor([1.0, 2.0, 2.0, 4.0]), genes)
        predicted = ResponseVector(torch.tensor([0.0, 4.0, 2.0, 1.0]), genes)
        result = response_fidelity(
            predicted,
            observed,
            change_threshold=2,
            shared_mask=torch.tensor([True, False, True, True]),
            intervened_mask=torch.tensor([False, True, False, False]),
        )
        # Average-tie ranks (1, 2.5, 2.5, 4) vs (1, 4, 3, 2).
        self.assertAlmostEqual(result.all_genes.spearman, 1.5 / math.sqrt(22.5))
        self.assertEqual(result.all_genes.gene_count, 4)
        self.assertEqual(result.shared_genes.gene_count, 3)
        self.assertEqual(result.responsive_genes.gene_count, 1)
        self.assertAlmostEqual(result.responsive_genes.relative_l2_error, 0.75)
        self.assertEqual(result.small_change_genes.gene_count, 2)
        self.assertEqual(result.intervened_genes.gene_count, 0)
        self.assertEqual(result.intervened_genes.undefined["rmse"], "empty_gene_subset")
        self.assertIsNone(result.intervened_genes.rmse)
        self.assertEqual(result.non_intervened_genes.gene_count, 3)
        self.assertIsNone(result.responsive_genes.pearson)

    def test_undefined_ratios_and_small_norms(self):
        genes = ("a", "b")
        zero = ResponseVector(torch.zeros(2), genes)
        p = ResponseVector(torch.tensor([0.0, 4.0]), genes)
        result = response_fidelity(p, zero, change_threshold=0)
        self.assertAlmostEqual(result.all_genes.rmse, math.sqrt(8))
        self.assertIsNone(result.all_genes.relative_l2_error)
        self.assertEqual(result.all_genes.undefined["magnitude_ratio"], "zero_observed_norm")
        self.assertEqual(result.all_genes.undefined["cosine_similarity"], "zero_norm_vector")
        self.assertIsNone(result.all_genes.pearson)
        self.assertEqual(result.all_genes.directional_agreement, 0.5)
        self.assertIsNone(result.intervened_genes.gene_count)
        tiny = ResponseVector(torch.tensor([1e-310, -1e-310], dtype=torch.float64), genes)
        comparable = response_fidelity(tiny, tiny, change_threshold=0).all_genes
        self.assertAlmostEqual(comparable.cosine_similarity, 1)
        self.assertEqual(comparable.magnitude_ratio, 1)

    def test_context_recipient_and_evaluation_are_separate(self):
        x = torch.tensor([[1.0, 0.0], [0.5, 2.0], [4.0, 1.0]], dtype=torch.float64)
        pop = ExpressionPopulation(x, ("g", "h"), ("a", "b", "c"))
        adjacency = x.new_tensor([[1, 0, 1], [2, 1, 0], [0, 1, 1]])
        u = Intervention(x.new_tensor([0.5]), ("target",))
        recipients = torch.tensor([True, False, False])
        evaluated = torch.tensor([False, True, False])
        calls = []

        def forward(states, values, *, recipient_mask):
            self.assertEqual(states.shape, (3, 2))
            self.assertTrue(torch.equal(recipient_mask, recipients))
            calls.append(values.clone())
            states[recipient_mask, 0] += values[0]
            recipient_mask.fill_(False)
            return ExpressionPopulation(adjacency @ states + 1, pop.gene_ids, pop.cell_ids)

        result = evaluate_forward(
            forward, pop, u, recipient_mask=recipients, evaluation_mask=evaluated
        )
        self.assertEqual([call.item() for call in calls], [0, 0.5])
        torch.testing.assert_close(result.baseline_prediction.values[1], x.new_tensor([3.5, 3.0]))
        torch.testing.assert_close(result.perturbed_prediction.values[1], x.new_tensor([4.5, 3.0]))
        torch.testing.assert_close(result.response.values, x.new_tensor([1.0, 0.0]))
        self.assertTrue(torch.equal(x, x.new_tensor([[1, 0], [0.5, 2], [4, 1]])))
        self.assertTrue(torch.equal(result.recipient_mask, recipients))
        zero = no_intervention(pop, universe=TargetUniverse(u.target_ids))
        no_change = evaluate_forward(
            forward, pop, zero, recipient_mask=recipients, evaluation_mask=evaluated
        )
        self.assertEqual(len(calls), 3)
        torch.testing.assert_close(no_change.response.values, x.new_zeros(2))
        self.assertFalse(torch.equal(no_change.baseline_prediction.values, x))

    def test_forward_mode_and_labeled_input_validation(self):
        x = torch.ones((2, 2), requires_grad=True)
        pop = ExpressionPopulation(x, ("g", "h"), ("first", "second"))
        intervention = Intervention(torch.tensor([1.0]), ("g",))

        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = nn.Dropout().eval()

            def forward(self, values, vector):
                if self.training or self.inner.training or torch.is_grad_enabled():
                    raise AssertionError("expected evaluation mode and no gradients")
                return values - 1 - vector[0]

        forward = Decoder()
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            evaluate_forward(forward, pop, intervention)
        self.assertTrue(forward.training)
        self.assertFalse(forward.inner.training)
        self.assertIsNone(x.grad)
        with self.assertRaisesRegex(ValueError, "forward gene"):
            evaluate_forward(
                lambda a, u: ExpressionPopulation(a, ("h", "g"), pop.cell_ids), pop, intervention
            )
        with self.assertRaisesRegex(ValueError, "forward cell"):
            evaluate_forward(
                lambda a, u: ExpressionPopulation(a, pop.gene_ids, ("second", "first")),
                pop,
                intervention,
            )
        with self.assertRaisesRegex(ValueError, "evaluation_mask"):
            evaluate_forward(
                lambda a, u: a, pop, intervention, evaluation_mask=torch.zeros(2, dtype=torch.bool)
            )
        with self.assertRaisesRegex(ValueError, "response gene"):
            response_fidelity(
                ResponseVector(x[0], ("g", "h")),
                ResponseVector(x[1], ("h", "g")),
                change_threshold=0,
            )
        with self.assertRaisesRegex(ValueError, "boolean vector"):
            response_fidelity(
                ResponseVector(x[0], pop.gene_ids),
                ResponseVector(x[1], pop.gene_ids),
                change_threshold=0,
                shared_mask=torch.ones(2),
            )
        with self.assertRaisesRegex(ValueError, "columns"):
            ExpressionPopulation(x, ("only_one",))
        with self.assertRaisesRegex(ValueError, "finite"):
            Intervention(torch.tensor([float("nan")]), ("g",))
        with self.assertRaisesRegex(ValueError, "duplicate|unique"):
            ResponseVector(x[0], ("g", "g"))


@unittest.skipUnless(find_spec("torch"), "Perturbation evaluation tests require PyTorch")
class RecoveryTests(unittest.TestCase):
    def test_sets_rank_ties_and_unrepresented_reference(self):
        universe = TargetUniverse(tuple("ABCDE"))
        reference = ("B", "D", "missing")
        sets = target_set_recovery(reference, ("B", "C"), universe=universe)
        self.assertEqual((sets.precision, sets.recall, sets.f1), (0.5, 0.5, 0.5))
        self.assertEqual((sets.coverage.reference_count, sets.coverage.represented_count), (3, 2))
        self.assertEqual(sets.coverage.missing_targets, ("missing",))
        self.assertAlmostEqual(sets.coverage.fraction, 2 / 3)

        ranking = RankedTargets(tuple("DBECA"), torch.tensor([2.0, 3.0, 1.0, 2.0, 3.0]))
        result = ranking_recovery(reference, ranking, universe=universe, cutoffs=(1, 2, 3))
        self.assertEqual(result.ranked_targets, tuple("ABCDE"))
        self.assertEqual(
            result.reference_ranks,
            {"B": RankInterval(1, 2), "D": RankInterval(3, 4), "missing": None},
        )
        self.assertEqual(result.at_k[1].hits, 0)
        self.assertEqual(result.at_k[2].recall, 0.5)
        self.assertEqual(result.at_k[2].enrichment, 1.25)
        self.assertAlmostEqual(result.at_k[3].precision, 1 / 3)
        self.assertEqual(result.average_precision, 0.5)
        # B wins two cases and ties one. D wins one, ties one and loses one.
        self.assertAlmostEqual(result.auroc, 4 / 6)

        partial = ranking_recovery(
            reference, RankedTargets(("B", "A")), universe=universe, cutoffs=(4,)
        )
        self.assertEqual(partial.at_k[4].precision, 0.25)
        self.assertEqual(partial.average_precision, 0.5)
        self.assertIsNone(partial.reference_ranks["D"])
        self.assertEqual(partial.undefined["auroc"], "incomplete_ranking")
        empty = target_set_recovery((), (), universe=universe)
        self.assertIsNone(empty.precision)
        self.assertIsNone(empty.recall)
        self.assertIsNone(empty.f1)
        self.assertIsNone(empty.coverage.fraction)

    def test_baselines_and_ranking_only_inverse(self):
        genes = ("g1", "g2", "g3")
        targets = ("t3", "t2", "t1")
        universe = TargetUniverse(targets, ("g3", "g2", "g1"))
        x = torch.full((2, 3), 0.5)
        pop = ExpressionPopulation(x, genes)
        d = ResponseVector(torch.tensor([-3.0, 1.0, 2.0]), genes)
        de = rank_by_expression_change(d, universe=universe)
        topology = rank_by_network_degree(
            Intervention(torch.tensor([0.0, 2.0, 4.0]), targets), universe=universe
        )
        self.assertEqual(de.target_ids, ("t1", "t3", "t2"))
        self.assertEqual(topology.target_ids, ("t1", "t2", "t3"))
        self.assertEqual(
            ranking_recovery(("t1",), de, universe=universe).ranked_targets, ("t1", "t3", "t2")
        )
        self.assertEqual(
            ranking_recovery(("t1",), topology, universe=universe).ranked_targets,
            ("t1", "t2", "t3"),
        )

        def inverse(baseline, response):
            self.assertTrue(torch.equal(baseline, x))
            self.assertTrue(torch.equal(response, d.values))
            baseline.fill_(99)
            response.fill_(99)
            return RankedTargets(("t2", "t1"))

        result = evaluate_inverse(
            inverse, pop, d, universe=universe, reference_targets=("t1",), cutoffs=(1, 2)
        )
        self.assertEqual(result.recovery.at_k[2].recall, 1)
        self.assertTrue(torch.equal(pop.values, torch.full((2, 3), 0.5)))
        self.assertTrue(torch.equal(d.values, torch.tensor([-3.0, 1.0, 2.0])))
        with self.assertRaisesRegex(ValueError, "inverse target"):
            evaluate_inverse(
                lambda a, b: Intervention(torch.ones(3), targets[::-1]),
                pop,
                d,
                universe=universe,
                reference_targets=("t1",),
                support_threshold=0,
            )
        with self.assertRaisesRegex(ValueError, "modeled gene"):
            rank_by_expression_change(d, universe=TargetUniverse(("t1",)))
        with self.assertRaisesRegex(ValueError, "eligible"):
            ranking_recovery(("t1",), RankedTargets(("not-a-target",)), universe=universe)

    def test_identical_signatures_wrong_target_perfect_response(self):
        genes = tuple("ABCG")
        targets = tuple("ABC")
        universe = TargetUniverse(targets)
        x = torch.tensor([[1.0, 0.5, 0.5, 2.0], [0.5, 1.0, 1.0, 1.0]], dtype=torch.float64)
        pop = ExpressionPopulation(x, genes)
        matrix = x.new_tensor([[0, 0, 0], [0, 0, 1], [1, 1, 0], [2, 2, 0]])

        def forward(base, u):
            return base + matrix @ u

        truth = Intervention(x.new_tensor([1.0, 0.0, 0.0]), targets)
        analytical = ResponseVector(x.new_tensor([0.0, 0.0, 1.0, 2.0]), genes)
        inverse_result = evaluate_inverse(
            lambda baseline, desired: x.new_tensor([0.0, 1.0, 0.0]),
            pop,
            analytical,
            universe=universe,
            reference_targets=("A",),
            support_threshold=0,
        )
        recovered = inverse_result.prediction
        response = evaluate_forward(forward, pop, recovered).response
        report = synthetic_recovery(
            truth,
            recovered,
            support_threshold=0,
            observed_response=analytical,
            predicted_response=response,
            change_threshold=0,
        )
        self.assertEqual(report.response.all_genes.relative_l2_error, 0)
        self.assertAlmostEqual(report.response.all_genes.cosine_similarity, 1)
        self.assertEqual(report.support.f1, 0)
        self.assertEqual(inverse_result.recovery.recovered_targets, ("B",))
        self.assertEqual(report.direction_recovery, 0)
        self.assertIsNone(report.direction_on_shared_support)
        self.assertAlmostEqual(report.magnitude_rmse, math.sqrt(2 / 3))
        self.assertEqual(response.values[genes.index("A")].item(), 0)

        calls = []

        def counted(base, u):
            calls.append(u.clone())
            return forward(base, u)

        probed = probe_signatures(
            counted, pop, Intervention(x.new_tensor([1.0, 1.0, -0.25]), targets)
        )
        self.assertEqual(len(calls), 4)
        expected = x.new_tensor([[0, 0, 0], [0, 0, -0.25], [1, 1, 0], [2, 2, 0]])
        torch.testing.assert_close(probed.values, expected)
        diagnostic = signature_diagnostics(probed)
        self.assertTrue(diagnostic.rank_deficient)
        self.assertEqual(diagnostic.numerical_rank, 2)
        self.assertAlmostEqual(diagnostic.mutual_coherence, 1)
        self.assertTrue(math.isinf(diagnostic.condition_number))

    def test_sparse_multitarget_with_noise_and_misspecified_forward(self):
        genes, targets = tuple("abc"), tuple("ABC")
        x = torch.ones((2, 3), dtype=torch.float64)
        pop = ExpressionPopulation(x, genes)
        truth = Intervention(x.new_tensor([0.5, -0.25, 0]), targets)
        alternative = Intervention(x.new_tensor([0.5, 0.25, 0.0625]), targets)
        matrix = x.new_tensor([[0, 0, 0], [1, 0, 0], [0, 2, 0]])
        # Observed [0, 0.5, -0.25] includes +0.25 noise in the last feature.
        observed = ResponseVector(x.new_tensor([0.0, 0.5, -0.25]), genes)
        result = evaluate_forward(lambda x, u: x + matrix @ u, pop, alternative)
        report = synthetic_recovery(
            truth,
            alternative,
            support_threshold=0.0625,
            observed_response=observed,
            predicted_response=result.response,
            change_threshold=0.25,
        )
        self.assertEqual(target_support(alternative, threshold=0.0625), ("A", "B"))
        self.assertEqual(report.support.f1, 1)
        self.assertEqual(report.direction_recovery, 0.5)
        self.assertAlmostEqual(report.magnitude_rmse, 0.0625 / math.sqrt(3))
        self.assertAlmostEqual(
            report.response.all_genes.relative_l2_error, 0.75 / math.sqrt(5 / 16)
        )
        self.assertIsNone(intervened_gene_mask(alternative, observed))
        mapped = TargetUniverse(targets, genes)
        self.assertTrue(intervened_gene_mask(alternative, observed, universe=mapped).all())

    def test_distinguishable_near_identical_and_zero_signatures(self):
        genes, targets = tuple("ab"), tuple("AB")
        r = torch.tensor([[2.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
        independent = signature_diagnostics(ResponseMatrix(r, genes, targets))
        self.assertEqual(independent.mutual_coherence, 0)
        self.assertEqual(independent.numerical_rank, 2)
        self.assertEqual(independent.condition_number, 2)
        torch.testing.assert_close(independent.singular_values, r.new_tensor([2, 1]))
        close = signature_diagnostics(
            ResponseMatrix(r.new_tensor([[1.0, 1.0], [0.0, 0.001]]), genes, targets)
        )
        self.assertEqual(close.numerical_rank, 2)
        self.assertAlmostEqual(close.mutual_coherence, 1 / math.sqrt(1.000001))
        self.assertGreater(close.condition_number, 2000)
        wide = signature_diagnostics(
            ResponseMatrix(r.new_tensor([[1, 0, 0], [0, 1, 0]]), genes, tuple("ABC"))
        )
        self.assertEqual(wide.zero_response_targets, ("C",))
        self.assertEqual(wide.numerical_rank, 2)
        self.assertTrue(wide.rank_deficient)
        self.assertTrue(math.isinf(wide.condition_number))
        self.assertTrue(torch.isnan(wide.cosine_similarity[2]).all())
        self.assertFalse(wide.defined_pairs[:, 2].any())
        zero = signature_diagnostics(ResponseMatrix(torch.zeros((2, 2)), genes, targets))
        self.assertEqual(zero.numerical_rank, 0)
        self.assertIsNone(zero.mutual_coherence)
        self.assertIsNone(zero.condition_number)
        opposed = signature_diagnostics(
            ResponseMatrix(r.new_tensor([[1, -1], [0, 0]]), genes, targets)
        )
        self.assertEqual(opposed.cosine_similarity[0, 1].item(), -1)
        self.assertEqual(opposed.absolute_similarity[0, 1].item(), 1)
        with self.assertRaisesRegex(ValueError, "axes"):
            ResponseMatrix(r, ("one",), targets)


@unittest.skipUnless(find_spec("torch"), "Perturbation evaluation tests require PyTorch")
class ComparisonTests(unittest.TestCase):
    def test_reproducible_sampling_when_multiple_alternatives_match(self):
        names = tuple("abcd")
        values = torch.full((2, 4), 0.25)
        pop = ExpressionPopulation(values, names)
        universe = TargetUniverse(names)
        source = Intervention(values.new_tensor([0.5, 0, 0, 0]), names)
        config = MatchingConfig(0, 0, repetitions=12, seed=892)

        def sample(config):
            result = sample_matched_interventions(
                pop, source, universe=universe, known_targets=(), config=config
            )
            return [s.matches[0].sampled for s in result.samples]

        assignments = sample(config)
        self.assertEqual(assignments, sample(config))
        self.assertGreater(len(set(assignments)), 1)
        self.assertNotEqual(assignments, sample(replace(config, seed=893)))

    def test_exact_matching_reassigns_targets_and_reports_joint_infeasibility(self):
        targets = tuple("ABCDE")
        pop = ExpressionPopulation(
            torch.tensor([[1.0, 1.7, 1.5, 0.4, 1.5]], dtype=torch.float64), targets
        )
        universe = TargetUniverse(targets)
        u = Intervention(pop.values.new_tensor([0.25, -0.125, 0, 0, 0]), targets)
        config = MatchingConfig(0.61, 0, repetitions=8, seed=11)
        prior_rng = torch.random.get_rng_state().clone()
        fixed = sample_matched_interventions(
            pop, u, universe=universe, known_targets=("E", "unrepresented"), config=config
        )
        repeat = sample_matched_interventions(
            pop, u, universe=universe, known_targets=("E",), config=config
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), prior_rng))
        self.assertIsNone(fixed.failure)
        self.assertEqual(fixed.candidate_counts, {"A": 2, "B": 1})
        self.assertEqual(fixed.eligible_pool, ("C", "D"))
        expected = pop.values.new_tensor([0, 0, -0.125, 0.25, 0])
        for a, b in zip(fixed.samples, repeat.samples, strict=True):
            self.assertTrue(torch.equal(a.intervention.values, expected))
            self.assertTrue(torch.equal(a.intervention.values, b.intervention.values))
            self.assertEqual(a.matches, b.matches)
            self.assertEqual([pair.sampled for pair in a.matches], ["D", "C"])
        randomized = sample_matched_interventions(
            pop,
            u,
            universe=universe,
            known_targets=("E",),
            config=replace(config, direction="randomized"),
        )
        for a, b in zip(fixed.samples, randomized.samples, strict=True):
            self.assertEqual(a.matches, b.matches)
            self.assertTrue(torch.equal(a.intervention.values.abs(), b.intervention.values.abs()))
        self.assertTrue(any(not torch.equal(expected, t.values) for t in randomized.interventions))
        self.assertTrue(torch.equal(reverse_directions(u).values, -u.values))

        failed = sample_matched_interventions(
            pop, u, universe=universe, known_targets=("D", "E"), config=config
        )
        self.assertEqual(failed.failure, "no_complete_matching")
        self.assertEqual(failed.maximum_matched_targets, 1)
        self.assertEqual(failed.candidate_counts, {"A": 1, "B": 1})
        self.assertEqual(failed.samples, ())
        self.assertEqual(len(failed.unmatched_targets), 1)

    def test_detection_degree_and_fair_comparison_replay(self):
        names = tuple("abcd")
        baseline = torch.tensor([[0.0, 1.0, 0.0, 0.0], [2.0, 1.0, 2.0, 2.0]])
        pop = ExpressionPopulation(baseline, names)
        universe = TargetUniverse(names)
        u = Intervention(torch.tensor([0.25, 0.0, 0.0, 0.0]), names)
        degree = Intervention(torch.tensor([1.0, 1.0, 2.0, 1.0]), names)
        config = MatchingConfig(0, 0, repetitions=3, seed=7, degree_atol=0)
        samples = sample_matched_interventions(
            pop, u, universe=universe, known_targets=(), config=config, degree=degree
        )
        self.assertEqual(samples.candidate_counts, {"a": 1})
        self.assertEqual(samples.samples[0].matches[0].sampled, "d")
        self.assertEqual(samples.samples[0].matches[0].degree_difference, 0)
        calls = {"first": [], "second": []}

        def recorder(name, multiplier):
            def forward(x, u):
                calls[name].append(u.clone())
                return x + multiplier * u

            return forward

        observed = ResponseVector(torch.tensor([0.0, 0.0, 0.0, 0.25]), names)
        result = evaluate_comparisons(
            {"first": recorder("first", 1), "second": recorder("second", 2)},
            pop,
            observed,
            samples.interventions,
            universe=universe,
            change_threshold=0,
            shared_mask=torch.tensor([False, True, True, True]),
        )
        self.assertEqual(len(calls["first"]), 4)
        self.assertTrue(torch.equal(calls["first"][0], torch.zeros(4)))
        self.assertEqual(len(result["second"]), 3)
        for a, b in zip(calls["first"], calls["second"], strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(result["first"][0].fidelity.shared_genes.relative_l2_error, 0)
        self.assertEqual(result["second"][0].fidelity.shared_genes.magnitude_ratio, 2)
        self.assertEqual(result["first"][0].fidelity.intervened_genes.gene_count, 1)

    def test_configuration_runs_and_empty_union(self):
        universe = TargetUniverse(tuple("ABCD"))
        configs = (
            {"magnitude": 1.0, "direction": "up", "population": "first", "noise": 0.0, "k": 2},
            {"magnitude": 0.5, "direction": "down", "population": "second", "noise": 0.1, "k": 2},
            {"magnitude": 0.0, "direction": "zero", "population": "first", "noise": 0.0, "k": 0},
        )
        expected = {1.0: ("A", "B"), 0.5: ("B", "C"), 0.0: ()}
        results = run_sensitivity(
            configs, lambda c: (expected[c["magnitude"]], c["noise"]), universe=universe
        )
        self.assertEqual(results.runs[1].configuration, configs[1])
        self.assertEqual(results.runs[1].result, 0.1)
        self.assertEqual(results.selection_frequency, {"A": 1 / 3, "B": 2 / 3, "C": 1 / 3, "D": 0})
        self.assertAlmostEqual(results.pairwise_jaccard[0, 1].item(), 1 / 3)
        self.assertEqual(results.pairwise_jaccard[0, 2].item(), 0)
        self.assertFalse(results.defined_pairs[2, 2].item())
        self.assertTrue(math.isnan(results.pairwise_jaccard[2, 2].item()))
        self.assertIsNone(target_jaccard((), ()))
