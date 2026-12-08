import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

if find_spec("torch"):
    import torch

    from axolotl.adapters.historical_unagi import aggregate_rows, load_encoder, released_latent
    from axolotl.molecular.population import MolecularPopulation


@unittest.skipUnless(find_spec("torch"), "requires PyTorch")
class HistoricalEncodingTests(unittest.TestCase):
    def test_sparse_context_and_axes(self):
        x = torch.tensor([[1.0, 2.0], [0.0, 3.0], [4.0, 0.0]], dtype=torch.float64)
        a = torch.tensor([[25.0, 1.0, 1.0], [1.0, 25.0, 0.0], [0.0, 1.0, 25.0]], dtype=x.dtype)
        obs = ("b", "c", "a")
        axes = dict(
            observations=obs, graph_observations=obs, genes=("x", "y"), expected_genes=("x", "y")
        )

        def aggregate():
            return aggregate_rows(x.to_sparse_csr(), a.to_sparse_csr(), [2, 0], **axes)

        q = aggregate()
        torch.testing.assert_close(q, (a @ x)[[2, 0]], rtol=0, atol=0)
        pop = MolecularPopulation.encode(
            q, lambda m: m.sum(1, keepdim=True), ("a", "b"), axes["genes"]
        )
        self.assertEqual(pop.observations, ("a", "b"))
        torch.testing.assert_close(pop.z, q.sum(1, keepdim=True))
        for key in ("graph_observations", "expected_genes"):
            axes[key] = axes[key][::-1]
            with self.assertRaises(ValueError):
                aggregate()
            axes[key] = axes[key][::-1]

    def test_historical_head_and_binding_rejection(self):
        class Encoder:
            test = staticmethod(lambda x: x)
            softplus = staticmethod(torch.nn.functional.softplus)
            fc21 = staticmethod(lambda h: h * 2)
            fc22 = staticmethod(lambda h: h - 6)

        q = torch.tensor([[-20.0, 1.0, 13.0]], dtype=torch.float64, requires_grad=True)
        actual = released_latent(Encoder(), q)
        h = torch.log1p(q.exp())
        torch.testing.assert_close(actual, 2 * h + (h - 6).clamp(-5, 5).exp())
        self.assertTrue(torch.isfinite(torch.autograd.grad(actual.sum(), q)[0]).all())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid"
            path.write_bytes(b"unverified")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_encoder(loader=path, source=path, checkpoint=path, inventory=path, lock=path)
