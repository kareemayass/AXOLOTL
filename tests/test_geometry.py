"""Local geometry software checks using only explicitly synthetic tensors."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO

if find_spec("torch") is not None:
    import torch

    from axolotl.geometry import EuclideanGeometry, RBFConfig, RBFGeometry


@unittest.skipUnless(find_spec("torch"), "PyTorch required for geometry")
class GeometryTests(unittest.TestCase):
    def rbf(self):
        return RBFGeometry(
            torch.tensor([[0.0, 0.0], [1.0, 2.0]], dtype=torch.float64),
            torch.tensor([1.0, 0.5], dtype=torch.float64),
            torch.tensor([0.8, 0.2], dtype=torch.float64),
            epsilon=torch.tensor(0.1, dtype=torch.float64),
        )

    def test_direct_inner_product_avoids_float32_cancellation(self):
        z = torch.zeros((2, 1, 1), dtype=torch.float32, requires_grad=True)
        u = torch.tensor([[[1e8], [2e8]]], dtype=z.dtype, requires_grad=True)
        v = torch.ones((1,), dtype=z.dtype, requires_grad=True)
        for geometry, denominator in (
            (EuclideanGeometry(), 1.0),
            (
                RBFGeometry(
                    z.new_zeros((1, 1)), z.new_ones(1), z.new_ones(1), epsilon=z.new_tensor(1.0)
                ),
                2.0,
            ),
        ):
            actual = geometry.inner_product(z, u, v)
            expected = (u.detach()[..., 0] / denominator).expand(2, 2)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            dz, du, dv = torch.autograd.grad(actual.sum(), (z, u, v))
            torch.testing.assert_close(dz, torch.zeros_like(z), rtol=0, atol=0)
            torch.testing.assert_close(du, torch.full_like(u, 2 / denominator), rtol=0, atol=0)
            torch.testing.assert_close(dv, (2 * u.detach().sum() / denominator).reshape(1))

    def test_rbf_direct_inner_product_matches_analytical_metric(self):
        geometry = self.rbf()
        z = torch.tensor([[0.3, -0.5]], dtype=torch.float64, requires_grad=True)
        u = torch.tensor([[1.0, 2.0], [-3.0, 0.1]], dtype=z.dtype, requires_grad=True)
        v = torch.tensor([0.4, 4.0], dtype=z.dtype, requires_grad=True)
        distance = (z[:, None] - geometry.centroids).square().sum(-1)
        metric = 1 / (
            (torch.exp(-0.5 * distance * geometry.precisions) * geometry.weights).sum(-1)
            + geometry.epsilon
        )
        expected = torch.einsum("ij,j->i", u, v) * metric
        torch.testing.assert_close(geometry.inner_product(z, u, v), expected)
        self.assertTrue(torch.autograd.gradcheck(geometry.inner_product, (z, u, v)))

    def test_rbf_rejected_state_load_preserves_buffers(self):
        model = self.rbf()
        parent = torch.nn.Sequential(model)
        keep = {name: value.clone() for name, value in model.named_buffers()}
        invalid = (
            ("epsilon", torch.tensor(-2.0, dtype=torch.float64)),
            ("weights", torch.tensor([-0.1, 0.2], dtype=torch.float64)),
            ("precisions", torch.tensor([0.0, 1.0], dtype=torch.float64)),
            ("centroids", torch.full((2, 2), float("nan"), dtype=torch.float64)),
        )
        for name, bad in invalid:
            with self.subTest(name=name):
                incoming = model.state_dict()
                incoming["weights"] = torch.tensor([0.4, 0.4], dtype=torch.float64)
                incoming[name] = bad
                with self.assertRaises((TypeError, ValueError)):
                    RBFGeometry.from_state_dict(incoming)
                with self.assertRaisesRegex(RuntimeError, "Invalid RBF"):
                    model.load_state_dict(incoming)
                with self.assertRaisesRegex(RuntimeError, r"0\."):
                    parent.load_state_dict({"0." + k: v for k, v in incoming.items()})
                for key, actual in model.named_buffers():
                    self.assertTrue(torch.equal(actual, keep[key]))

    def test_rbf_loading_validates_destination_precision(self):
        original = self.rbf()
        destination = self.rbf().float()
        destination.load_state_dict(original.state_dict())
        self.assertTrue(torch.equal(destination.epsilon, original.epsilon.float()))
        for epsilon in (1e-100, 1e100):
            incoming = original.state_dict()
            incoming["epsilon"] = torch.tensor(epsilon, dtype=torch.float64)
            keep = destination.epsilon.clone()
            with self.assertRaisesRegex(RuntimeError, "epsilon"):
                destination.load_state_dict(incoming)
            self.assertTrue(torch.equal(destination.epsilon, keep))

    def test_euclidean_shape_and_gradients(self):
        geometry = EuclideanGeometry()
        for dtype in (torch.float32, torch.float64):
            for dim in (1, 3, 7):
                z = torch.ones((2, 1, dim), dtype=dtype, requires_grad=True)
                v = torch.full((1, 4, dim), 2.0, dtype=dtype, requires_grad=True)
                q = geometry.squared_norm(z, v)
                torch.testing.assert_close(q, torch.full((2, 4), 4.0 * dim, dtype=dtype))
                dz, dv = torch.autograd.grad(q.sum(), (z, v))
                torch.testing.assert_close(dz, torch.zeros_like(z), atol=0, rtol=0)
                torch.testing.assert_close(dv, torch.full_like(v, 8.0), atol=0, rtol=0)
                self.assertEqual(geometry.squared_norm(z[0, 0], v[0, 0]).ndim, 0)

    def test_rbf_against_explicit_matrix(self):
        geometry = self.rbf()
        z = torch.tensor([[[0.0, 0.0]], [[1.0, 0.0]], [[8.0, 8.0]]], dtype=torch.float64)
        v = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, -3.0], [0.0, 0.0]]], dtype=torch.float64)
        q = geometry.squared_norm(z, v)
        coeff = []
        for state in z[:, 0]:
            distance = torch.linalg.vector_norm(state - geometry.centroids, dim=-1)
            phi = torch.exp(-0.5 * geometry.precisions * distance**2)
            coeff.append(1 / (geometry.weights.dot(phi) + geometry.epsilon))
        matrices = torch.stack(coeff)[:, None, None] * torch.eye(2, dtype=z.dtype)
        expected = torch.einsum("ti,bij,tj->bt", v[0], matrices, v[0])
        torch.testing.assert_close(q, expected, atol=1e-12, rtol=1e-12)
        self.assertTrue((q[:, :3] > 0).all())
        torch.testing.assert_close(q[:, 3], torch.zeros_like(q[:, 3]), atol=0, rtol=0)
        torch.testing.assert_close(q[:, 0], q[:, 1], atol=0, rtol=0)
        self.assertGreater(q[-1, 0].item(), q[0, 0].item())

    def test_local_identities(self):
        for geometry in (EuclideanGeometry(), self.rbf()):
            z = torch.tensor([1.0, 2.0], dtype=torch.float64)
            u = torch.tensor([1.0, -2.0], dtype=torch.float64)
            v = torch.tensor([2.0, 3.0], dtype=torch.float64)
            ip = geometry.inner_product
            q = geometry.squared_norm
            for actual, expected in (
                (ip(z, u, v), ip(z, v, u)),
                (ip(z, u + 2 * v, u), ip(z, u, u) + 2 * ip(z, v, u)),
                (q(z, -3 * v), 9 * q(z, v)),
                (geometry.norm(z, v).square(), q(z, v)),
                (ip(z, v, v), q(z, v)),
            ):
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def test_rbf_autograd_with_frozen_buffers(self):
        geometry = self.rbf()
        self.assertEqual(list(geometry.parameters()), [])
        self.assertTrue(all(not buffer.requires_grad for buffer in geometry.buffers()))
        # Includes position exactly at a kernel center.
        z = torch.tensor([[0.0, 0.0], [0.3, 1.2]], dtype=torch.float64, requires_grad=True)
        v = torch.tensor([[0.0, 0.0], [2.0, -1.0]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(geometry.squared_norm, (z, v), eps=1e-6, atol=1e-7, rtol=1e-5)
        )
        self.assertTrue(torch.autograd.gradgradcheck(geometry.squared_norm, (z, v)))

    def test_tensor_validation(self):
        geometry = EuclideanGeometry()
        x = torch.ones(2)
        for invalid, error in (
            (torch.ones(3), ValueError),
            (torch.ones(2, dtype=torch.int64), TypeError),
            (torch.ones(2, dtype=torch.float64), TypeError),
            (torch.ones(2, device="meta"), ValueError),
            (torch.tensor([1.0, float("nan")]), ValueError),
            (torch.ones(2).to_sparse(), TypeError),
        ):
            with self.subTest(error=error), self.assertRaises(error):
                geometry.squared_norm(x, invalid)
        with self.assertRaisesRegex(ValueError, "broadcast"):
            geometry.squared_norm(torch.ones(2, 2), torch.ones(3, 2))
        with self.assertRaisesRegex(ValueError, "coordinate"):
            geometry.inner_product(x, torch.ones(1), x)
        with self.assertRaisesRegex(TypeError, "fitted dtype"):
            self.rbf().squared_norm(x, x)
        with self.assertRaisesRegex(ValueError, "fitted centroids"):
            self.rbf().squared_norm(x[:1].double(), x[:1].double())


@unittest.skipUnless(
    find_spec("torch") and find_spec("sklearn"), "RBF fitting requires PyTorch and sklearn"
)
class RBFFitTests(unittest.TestCase):
    def fixture(self):
        # Synthetic samples on a semicircle. The center of the circle is off the curve.
        angles = torch.linspace(0, torch.pi, 36, dtype=torch.float64)
        states = torch.stack((angles.cos(), angles.sin()), dim=-1)
        config = RBFConfig(
            n_centroids=3,
            kappa=1.0,
            epsilon=0.05,
            learning_rate=0.05,
            max_epochs=80,
            batch_size=12,
            seed=17,
            min_weight=0.0,
        )
        return states, config

    def test_fit_parameterization_objective_and_reproducibility(self):
        from sklearn.cluster import KMeans

        states, config = self.fixture()
        original_states = states.clone()
        rng = torch.get_rng_state()
        geometry = RBFGeometry.fit(states, config=config)
        repeated = RBFGeometry.fit(states, config=config)
        torch.testing.assert_close(torch.get_rng_state(), rng, atol=0, rtol=0)
        torch.testing.assert_close(states, original_states, atol=0, rtol=0)
        for name, tensor in geometry.named_buffers():
            torch.testing.assert_close(tensor, dict(repeated.named_buffers())[name], atol=0, rtol=0)

        clustering = KMeans(n_clusters=3, n_init=10, random_state=17).fit(states.numpy())
        torch.testing.assert_close(
            geometry.centroids, torch.from_numpy(clustering.cluster_centers_)
        )
        expected = []
        for k, center in enumerate(geometry.centroids):
            coordinate_variance = (states[clustering.labels_ == k] - center).square().mean(0)
            sigma = coordinate_variance.mean().sqrt()
            expected.append(0.5 / (config.kappa * sigma) ** 2)
        torch.testing.assert_close(
            geometry.precisions, torch.stack(expected), atol=1e-12, rtol=1e-12
        )

        initial, final = (
            geometry.get_extra_state()[name] for name in ("initial_loss", "final_loss")
        )
        self.assertLess(final, initial)
        self.assertTrue((geometry.weights >= 0).all())
        v = torch.tensor([1.0, 0.0], dtype=states.dtype)
        on_curve = geometry.squared_norm(states, v).mean()
        off_curve = geometry.squared_norm(torch.zeros_like(v), v)
        self.assertGreater(off_curve.item(), on_curve.item())

    def test_fitting_early_stop_projection_and_serialization(self):
        states, config = self.fixture()
        config = replace(config, patience=1, min_delta=100.0, min_weight=2.0)
        geometry = RBFGeometry.fit(states.float(), config=config)
        self.assertEqual(geometry.get_extra_state()["epochs"], 2)
        self.assertTrue((geometry.weights >= config.min_weight).all())
        self.assertTrue((geometry.weights == config.min_weight).any())
        z = states[0].float().clone()
        del states
        artifact = BytesIO()
        torch.save(geometry.state_dict(), artifact)
        artifact.seek(0)
        restored = RBFGeometry.from_state_dict(torch.load(artifact, weights_only=True))
        self.assertEqual(restored.get_extra_state(), geometry.get_extra_state())
        torch.testing.assert_close(
            restored.squared_norm(z, z), geometry.squared_norm(z, z), atol=0, rtol=0
        )
        z.requires_grad_()
        torch.autograd.grad(restored.squared_norm(z, z), z)

    def test_degenerate_clusters(self):
        _, config = self.fixture()
        with self.assertRaisesRegex(ValueError, "zero or nonfinite bandwidth"):
            RBFGeometry.fit(torch.zeros(3, 2), config=replace(config, n_centroids=1))
        with self.assertRaisesRegex(ValueError, "singleton"):
            RBFGeometry.fit(torch.tensor([[0.0], [1.0]]), config=replace(config, n_centroids=2))
        from sklearn.exceptions import ConvergenceWarning

        with self.assertWarns(ConvergenceWarning), self.assertRaisesRegex(ValueError, "empty"):
            RBFGeometry.fit(torch.zeros(3, 2), config=replace(config, n_centroids=2))
        with self.assertRaisesRegex(ValueError, "epsilon"):
            RBFGeometry.fit(torch.ones(4, 2), config=replace(config, epsilon=1e-100))
        with self.assertRaisesRegex(ValueError, "epsilon"):
            replace(config, epsilon=0.0)
