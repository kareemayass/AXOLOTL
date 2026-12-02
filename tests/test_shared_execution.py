"""Regression tests for shared training contracts."""

import unittest
from importlib.util import find_spec

if find_spec("torch"):
    import torch

    from axolotl._module_modes import evaluation_mode
    from axolotl._training_inputs import training_streams
    from axolotl.conditional_interpolant import InterpolantConfig, LearnedInterpolant
    from axolotl.metric_flow_matching import MLPVelocityField, VelocityFieldConfig


@unittest.skipUnless(find_spec("torch"), "PyTorch is required")
class SharedExecutionTests(unittest.TestCase):
    def test_seed_mapping_and_draws_match_previous_construction(self):
        for seed in (41, 41 + 2**32, 2**63 - 2):
            expected_seeds = [(seed + offset) % 2**63 for offset in range(4)]
            before = torch.get_rng_state()
            seeds, streams = training_streams(seed, torch.device("cpu"))
            self.assertEqual(seeds, expected_seeds)
            for stream, expected in zip(streams, expected_seeds, strict=False):
                reference = torch.Generator(device="cpu").manual_seed(expected)
                for dtype in (torch.float64, torch.float32):
                    self.assertTrue(
                        torch.equal(
                            torch.rand(7, generator=stream, dtype=dtype),
                            torch.rand(7, generator=reference, dtype=dtype),
                        )
                    )
            self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_evaluation_restores_overlapping_modes_on_success_and_error(self):
        child = torch.nn.Sequential(torch.nn.Identity())
        parent = torch.nn.Sequential(child)
        child.eval()
        for error in (False, True):
            with self.subTest(error=error):
                try:
                    with torch.enable_grad(), evaluation_mode(child, parent, lambda: None):
                        self.assertTrue(torch.is_grad_enabled())
                        self.assertFalse(any(module.training for module in parent.modules()))
                        if error:
                            raise RuntimeError("synthetic failure")
                except RuntimeError as exc:
                    self.assertEqual(str(exc), "synthetic failure")
                self.assertTrue(parent.training)
                self.assertFalse(child.training)
                self.assertFalse(child[0].training)

    def test_model_exports_are_independent_snapshots(self):
        for cls, config in (
            (LearnedInterpolant, InterpolantConfig(2, 41, (4,))),
            (MLPVelocityField, VelocityFieldConfig(2, 41, (4,))),
        ):
            model = cls(config, device="cpu", dtype=torch.float64)
            model.training_metadata = {"history": [1.0]}
            exported = model.export_state()
            key = next(iter(exported["parameters"]))
            with torch.no_grad():
                exported["parameters"][key].zero_()
            self.assertFalse(torch.equal(model.state_dict()[key], exported["parameters"][key]))
            exported["training_metadata"]["history"].append(2.0)
            self.assertEqual(model.training_metadata, {"history": [1.0]})
            restored = cls.from_state_dict(model.export_state())
            self.assertTrue(torch.equal(restored.state_dict()[key], model.state_dict()[key]))
            self.assertNotEqual(
                restored.state_dict()[key].data_ptr(), model.state_dict()[key].data_ptr()
            )
