"""Characterization checks on deterministic synthetic CPU software fixtures."""

import math
import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch
    from torch import nn

    from axolotl.transcriptional_characterization import characterize_transcription


@unittest.skipUnless(find_spec("torch"), "Transcriptional characterization requires PyTorch")
class CharacterizationTests(unittest.TestCase):
    def test_nonlinear_decoder_outputs_analytic_boundary_and_paired_statistics(self):
        states = torch.tensor([[[0.0], [2.0]], [[1.0], [3.0]], [[2.0], [4.0]]], dtype=torch.float64)
        result = characterize_transcription(
            states, decoder=torch.square, pseudocount=1.0, change_threshold=0.0, batch_size=1
        )

        torch.testing.assert_close(
            result.mean_boundary_expression[:, 0], states.new_tensor([2, 5, 10])
        )
        self.assertFalse(torch.equal(result.mean_boundary_expression, states.mean(dim=1).square()))
        torch.testing.assert_close(
            result.boundary_expression_std[:, 0], states.new_tensor([2, 4, 6])
        )
        torch.testing.assert_close(result.mean_expression_change[:, 0], states.new_tensor([3, 5]))
        torch.testing.assert_close(result.expression_change_std[:, 0], states.new_tensor([2, 2]))
        torch.testing.assert_close(
            result.mean_expression_change, result.mean_boundary_expression.diff(dim=0)
        )
        self.assertIsNone(result.individual_expression)

        reversed_cells = states.clone()
        reversed_cells[1] = states[1].flip(dims=(0,))
        reversed_result = characterize_transcription(
            reversed_cells, decoder=torch.square, pseudocount=1.0, change_threshold=0.0
        )
        torch.testing.assert_close(
            reversed_result.mean_expression_change, result.mean_expression_change
        )
        torch.testing.assert_close(
            reversed_result.expression_change_std[:, 0], states.new_tensor([6, 10])
        )

    def test_heterogeneity_threshold_edges_and_agreement(self):
        changes = torch.tensor(
            [[2, 5, -5, 3, -3, 4], [2, 1, -1, 1, -1, -4], [2, 1, -1, 0, 0, 0], [2, 1, -1, 0, 0, 0]],
            dtype=torch.float64,
        )
        baseline = torch.full_like(changes, 5)
        for batch_size in (1, 3, None):
            with self.subTest(batch_size=batch_size):
                result = characterize_transcription(
                    torch.stack((baseline, baseline + changes)),
                    decoder=lambda states: states,
                    pseudocount=0.5,
                    change_threshold=1.0,
                    batch_size=batch_size,
                )
                torch.testing.assert_close(
                    result.mean_expression_change[0], changes.new_tensor([2, 2, -2, 1, -1, 0])
                )
                torch.testing.assert_close(
                    result.expression_change_std[0],
                    changes.new_tensor(
                        [
                            0,
                            math.sqrt(3),
                            math.sqrt(3),
                            math.sqrt(1.5),
                            math.sqrt(1.5),
                            math.sqrt(8),
                        ]
                    ),
                )
                torch.testing.assert_close(
                    result.increased_fraction[0], changes.new_tensor([1, 0.25, 0, 0.25, 0, 0.25])
                )
                torch.testing.assert_close(
                    result.decreased_fraction[0], changes.new_tensor([0, 0, 0.25, 0, 0.25, 0.25])
                )
                torch.testing.assert_close(
                    result.negligible_fraction[0],
                    changes.new_tensor([0, 0.75, 0.75, 0.75, 0.75, 0.5]),
                )
                torch.testing.assert_close(
                    result.directional_agreement[0],
                    changes.new_tensor([1, 0.25, 0.25, 0.75, 0.75, 0.5]),
                )
                torch.testing.assert_close(
                    result.increased_fraction
                    + result.decreased_fraction
                    + result.negligible_fraction,
                    torch.ones_like(result.directional_agreement),
                )
                self.assertEqual((result.pseudocount, result.change_threshold), (0.5, 1.0))

    def test_fold_change_uses_population_means_and_handles_zeros(self):
        states = torch.tensor(
            [[[0.0, 0.0], [0.0, 2.0]], [[2.0, 0.0], [0.0, 2.0]], [[0.0, 2.0], [2.0, 0.0]]],
            dtype=torch.float64,
        )
        result = characterize_transcription(
            states, decoder=torch.square, pseudocount=0.5, change_threshold=0.0
        )
        torch.testing.assert_close(
            result.log2_fold_change, states.new_tensor([[math.log2(5.0), 0.0], [0.0, 0.0]])
        )
        self.assertNotAlmostEqual(result.log2_fold_change[0, 0].item(), math.log2(9.0) / 2)

    def test_exact_mean_threshold_is_negligible_across_batch_sizes(self):
        baseline = torch.full((4, 2), 3, dtype=torch.float64)
        shifts = baseline.new_tensor([-3, -2, 3, -2])
        states = torch.stack((baseline, baseline + torch.stack((shifts, -shifts), dim=1)))
        for batch_size in (1, 2, 3, None):
            with self.subTest(batch_size=batch_size):
                result = characterize_transcription(
                    states,
                    decoder=lambda z: z,
                    pseudocount=1,
                    change_threshold=1,
                    batch_size=batch_size,
                )
                self.assertTrue(
                    torch.equal(result.mean_expression_change, baseline.new_tensor([[-1, 1]]))
                )
                self.assertTrue(
                    torch.equal(result.directional_agreement, result.negligible_fraction)
                )

    def test_single_cell_has_zero_population_deviation_and_finite_extreme_fold_change(self):
        states = torch.tensor([[[0.0, 1e308]], [[1e308, 0.0]]], dtype=torch.float64)
        for epsilon in (1e-308, 1e308):
            with self.subTest(epsilon=epsilon):
                result = characterize_transcription(
                    states, decoder=lambda states: states, pseudocount=epsilon, change_threshold=0.0
                )
                expected = (math.log(1e308) - math.log(epsilon)) / math.log(2) if epsilon < 1 else 1
                torch.testing.assert_close(
                    result.log2_fold_change, states.new_tensor([[expected, -expected]])
                )
                self.assertTrue(
                    torch.equal(result.boundary_expression_std, torch.zeros_like(states[:, 0]))
                )
                self.assertTrue(
                    torch.equal(result.expression_change_std, torch.zeros_like(states[:1, 0]))
                )
                torch.testing.assert_close(
                    result.mean_expression_change, states.new_tensor([[1e308, -1e308]])
                )

    def test_streamed_batches_and_retention_match_materialized_reference(self):
        for dtype in (torch.float32, torch.float64):
            # Channel 0 identifies each input row to check exactly one decoding per cell and boundary.
            states = torch.arange(84, dtype=dtype).reshape(4, 7, 3) / 8 - 4

            def decode(batch):
                return torch.stack(
                    (batch[:, 0].square(), (batch[:, 1] - batch[:, 2]).abs(), batch[:, 2].abs()),
                    dim=1,
                )

            profiles = torch.stack([decode(boundary) for boundary in states])
            expression = profiles.double()
            changes = expression.diff(dim=0)
            mean = expression.mean(dim=1)
            target = changes.mean(dim=1)
            threshold = 0.5
            up = (changes > threshold).double().mean(dim=1)
            down = (changes < -threshold).double().mean(dim=1)
            negligible = (changes.abs() <= threshold).double().mean(dim=1)
            expected = {
                "mean_boundary_expression": mean,
                "boundary_expression_std": expression.std(dim=1, correction=0),
                "mean_expression_change": target,
                "expression_change_std": changes.std(dim=1, correction=0),
                "log2_fold_change": ((mean[1:] + 0.25) / (mean[:-1] + 0.25)).log2(),
                "increased_fraction": up,
                "decreased_fraction": down,
                "negligible_fraction": negligible,
                "directional_agreement": torch.where(
                    target > threshold, up, torch.where(target < -threshold, down, negligible)
                ),
            }

            for batch_size in (1, 3, None):
                with self.subTest(dtype=dtype, batch_size=batch_size):
                    seen = []

                    def decoder(batch, seen=seen, decode=decode):
                        seen.append(batch[:, 0].clone())
                        return decode(batch)

                    arguments = dict(
                        pseudocount=0.25, change_threshold=threshold, batch_size=batch_size
                    )
                    streamed = characterize_transcription(states, decoder=decoder, **arguments)
                    self.assertIsNone(streamed.individual_expression)
                    limit = batch_size or 7
                    expected_sizes = [
                        min(limit, 7 - start) for start in range(0, 7, limit) for _ in range(4)
                    ]
                    self.assertEqual([len(batch) for batch in seen], expected_sizes)
                    self.assertTrue(
                        torch.equal(torch.cat(seen).sort().values, states[:, :, 0].flatten())
                    )

                    retained = characterize_transcription(
                        states, decoder=decode, retain_individual=True, **arguments
                    )
                    self.assertTrue(torch.equal(retained.individual_expression, profiles))
                    for name, reference in expected.items():
                        torch.testing.assert_close(getattr(streamed, name), reference.to(dtype))
                        self.assertTrue(
                            torch.equal(getattr(retained, name), getattr(streamed, name))
                        )

    def test_centered_moments_preserve_small_variation_at_large_offsets(self):
        for dtype, offset in ((torch.float32, 2.0**20), (torch.float64, 2.0**50)):
            baseline = torch.arange(7, dtype=dtype)
            shifts = baseline.new_tensor([0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 0.25])
            centered = torch.stack((baseline, baseline + shifts)).unsqueeze(-1)
            states = centered + offset
            for batch_size in (1, 3, None):
                with self.subTest(dtype=dtype, batch_size=batch_size):
                    result = characterize_transcription(
                        states,
                        decoder=lambda states: states,
                        pseudocount=1e-9,
                        change_threshold=0.0,
                        batch_size=batch_size,
                    )
                    torch.testing.assert_close(
                        result.boundary_expression_std,
                        centered.std(dim=1, correction=0),
                    )
                    torch.testing.assert_close(result.mean_expression_change[0, 0], shifts.mean())
                    torch.testing.assert_close(
                        result.expression_change_std[0, 0], shifts.std(correction=0)
                    )
                    self.assertTrue(torch.isfinite(result.log2_fold_change).all())

    def test_log_fold_change_retains_near_equality_at_large_offset(self):
        previous = 2.0**50
        states = torch.tensor([[[previous]], [[previous + 0.25]]], dtype=torch.float64)
        result = characterize_transcription(
            states, decoder=lambda states: states, pseudocount=1.0, change_threshold=0.0
        )
        self.assertTrue(
            math.isclose(
                result.log2_fold_change.item(),
                math.log1p(0.25 / (previous + 1.0)) / math.log(2),
                rel_tol=1e-14,
            )
        )

    def test_log_fold_change_with_subnormal_pseudocount(self):
        epsilon = math.ulp(0.0)
        states = torch.tensor([0, epsilon, 2 * epsilon, epsilon, 0], dtype=torch.float64)
        result = characterize_transcription(
            states[:, None, None],
            decoder=lambda states: states,
            pseudocount=epsilon,
            change_threshold=0.0,
        )
        expected = states.new_tensor([1, math.log2(1.5), -math.log2(1.5), -1])
        torch.testing.assert_close(result.log2_fold_change[:, 0], expected)

    def test_signed_mean_keeps_small_remainder_after_large_changes_cancel(self):
        states = torch.tensor([[[0.0], [1e16], [1.0]], [[1e16], [0.0], [0.5]]], dtype=torch.float64)
        for batch_size in (1, 2, None):
            with self.subTest(batch_size=batch_size):
                result = characterize_transcription(
                    states,
                    decoder=lambda states: states,
                    pseudocount=1,
                    change_threshold=0.0,
                    batch_size=batch_size,
                )
                torch.testing.assert_close(
                    result.mean_expression_change, states.new_tensor([[-1 / 6]])
                )
                torch.testing.assert_close(
                    result.directional_agreement, states.new_tensor([[2 / 3]])
                )

    def test_population_deviations_remain_finite_across_float64_scales(self):
        states = torch.tensor(
            [[[1e308, 0.0], [0.0, 4e-310]], [[0.0, 4e-310], [1e308, 0.0]]],
            dtype=torch.float64,
        )
        for batch_size in (1, None):
            with self.subTest(batch_size=batch_size):
                result = characterize_transcription(
                    states,
                    decoder=lambda states: states,
                    pseudocount=1e-310,
                    change_threshold=0.0,
                    batch_size=batch_size,
                )
                torch.testing.assert_close(
                    result.boundary_expression_std,
                    states.new_tensor([[5e307, 2e-310]]).expand(2, -1),
                    rtol=1e-12,
                    atol=0,
                )
                torch.testing.assert_close(
                    result.expression_change_std,
                    states.new_tensor([[1e308, 4e-310]]),
                    rtol=1e-12,
                    atol=0,
                )
                self.assertTrue(
                    torch.equal(result.mean_expression_change, torch.zeros_like(states[:1, 0]))
                )
                self.assertTrue(
                    torch.equal(result.log2_fold_change, torch.zeros_like(states[:1, 0]))
                )

    def test_module_modes_parameters_buffers_gradients_and_states_are_preserved(self):
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm1d(1)
                self.dropout = nn.Dropout()
                self.calls = []
                self.invalid = False

            def forward(self, states):
                self.calls.append(
                    (
                        self.training,
                        self.norm.training,
                        self.dropout.training,
                        torch.is_grad_enabled(),
                    )
                )
                states.add_(1)
                expression = self.dropout(self.norm(states)).square()
                return expression * float("nan") if self.invalid else expression

        decoder = Decoder().train()
        decoder.dropout.eval()
        for parameter in decoder.parameters():
            parameter.grad = torch.full_like(parameter, 2.0)
        initial = {name: value.clone() for name, value in decoder.state_dict().items()}
        gradients = [parameter.grad for parameter in decoder.parameters()]
        states = torch.ones((2, 2, 1), requires_grad=True)
        arguments = dict(
            decoder=decoder, pseudocount=1, change_threshold=0, batch_size=1, retain_individual=True
        )

        with torch.enable_grad():
            result = characterize_transcription(states, **arguments)
            self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(result.mean_expression_change.requires_grad)
        self.assertFalse(result.individual_expression.requires_grad)
        decoder.invalid = True
        with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
            characterize_transcription(states, **arguments)
        self.assertEqual(decoder.calls, [(False, False, False, False)] * 5)
        self.assertTrue(decoder.training)
        self.assertTrue(decoder.norm.training)
        self.assertFalse(decoder.dropout.training)
        self.assertTrue(torch.equal(states, torch.ones_like(states)))
        self.assertIsNone(states.grad)
        for name, value in decoder.state_dict().items():
            self.assertTrue(torch.equal(value, initial[name]))
        for parameter, original in zip(decoder.parameters(), gradients, strict=True):
            self.assertIs(parameter.grad, original)
            self.assertTrue(torch.equal(parameter.grad, torch.full_like(parameter, 2.0)))

    def test_invalid_states_and_options(self):
        states = torch.ones((2, 2, 1))
        options = dict(decoder=torch.square, pseudocount=1.0, change_threshold=0.0)
        for invalid in (None, states.to_sparse(), states.to(torch.int64), states.half()):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                characterize_transcription(invalid, **options)
        for invalid in (states[0], states[:1], states[:, :0], states[:, :, :0]):
            with self.subTest(shape=invalid.shape), self.assertRaisesRegex(ValueError, "shape"):
                characterize_transcription(invalid, **options)
        for value in (float("nan"), float("inf")):
            invalid = states.clone()
            invalid[1, 1, 0] = value
            with self.assertRaisesRegex(ValueError, "Nonfinite boundary_states"):
                characterize_transcription(invalid, **options)
        for name, values in (
            ("batch_size", (0, -1, True, 1.5)),
            ("pseudocount", (0, -1, float("nan"), float("inf"), True, "1")),
            ("change_threshold", (-1, float("nan"), float("inf"), True, "0")),
        ):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    characterize_transcription(states, **(options | {name: value}))
        for name, value in (("retain_individual", 1), ("decoder", None)):
            with self.assertRaisesRegex(TypeError, name):
                characterize_transcription(states, **(options | {name: value}))

    def test_invalid_decoder_outputs(self):
        states = torch.ones((3, 2, 1))
        for decoder in (
            lambda batch: None,
            lambda batch: batch[:, 0],
            lambda batch: batch.unsqueeze(-1),
            lambda batch: batch[:1],
            lambda batch: batch[:, :0],
            lambda batch: batch.to_sparse(),
            lambda batch: batch.double(),
            lambda batch: torch.empty_like(batch, device="meta"),
        ):
            with self.assertRaisesRegex(ValueError, "dense .* matching dtype and device"):
                characterize_transcription(
                    states, decoder=decoder, pseudocount=1, change_threshold=0
                )
        for value in (-0.25, float("nan"), float("inf")):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "finite and nonnegative"),
            ):
                characterize_transcription(
                    states,
                    decoder=lambda batch, value=value: torch.full_like(batch, value),
                    pseudocount=1,
                    change_threshold=0,
                )

        states[2] = 2
        with self.assertRaisesRegex(ValueError, "gene dimension"):
            characterize_transcription(
                states,
                decoder=lambda batch: batch.expand(-1, int(batch[0, 0].item())),
                pseudocount=1,
                change_threshold=0,
                batch_size=1,
            )


if __name__ == "__main__":
    unittest.main()
