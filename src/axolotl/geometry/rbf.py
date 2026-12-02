"""Matrix-free isotropic RBF geometry and independent fitting."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict

import torch
from torch import Tensor, nn

from .base import Geometry, validate_tensors
from .config import RBFConfig


def _rbf_features(z: Tensor, centroids: Tensor, precisions: Tensor) -> Tensor:
    dist_squared = (z.unsqueeze(-2) - centroids).square().sum(dim=-1)
    return (-0.5 * dist_squared * precisions).exp()


class RBFGeometry(Geometry):
    """Isotropic metric with fixed, caller-placed PyTorch buffers."""

    def __init__(
        self, centroids: Tensor, precisions: Tensor, weights: Tensor, *, epsilon: Tensor
    ) -> None:
        """Construct from centroids (K, d), precisions/weights (K,), scalar epsilon."""
        super().__init__()
        self._validate_parameters(centroids, precisions, weights, epsilon)

        self.register_buffer("centroids", centroids.detach().clone())
        self.register_buffer("precisions", precisions.detach().clone())
        self.register_buffer("weights", weights.detach().clone())
        self.register_buffer("epsilon", epsilon.detach().clone())
        self._fit_metadata: dict = {}

    @staticmethod
    def _validate_parameters(
        centroids: Tensor, precisions: Tensor, weights: Tensor, epsilon: Tensor
    ) -> None:
        validate_tensors(centroids)
        if centroids.ndim != 2 or centroids.shape[0] == 0:
            raise ValueError("Centroids must have shape (K, d) with K > 0")
        for name, buffer, shape in (
            ("precisions", precisions, centroids.shape[:1]),
            ("weights", weights, centroids.shape[:1]),
            ("epsilon", epsilon, ()),
        ):
            if not isinstance(buffer, Tensor) or buffer.layout != torch.strided:
                raise TypeError(f"{name} must be a dense PyTorch tensor")
            if buffer.shape != shape or buffer.device != centroids.device:
                raise ValueError(f"{name} must have shape {tuple(shape)} on the centroid device")
            if buffer.dtype != centroids.dtype:
                raise TypeError(f"{name} must match centroid dtype")
            if not torch.isfinite(buffer).all():
                raise ValueError(f"{name} must be finite")
        if not (precisions > 0).all() or not (weights >= 0).all():
            raise ValueError("RBF precisions must be positive and weights nonnegative")
        if not epsilon > 0 or not torch.isfinite(epsilon.reciprocal()):
            raise ValueError("epsilon and its reciprocal must be finite and positive")

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        # This hook also runs when an enclosing module loads a prefixed state.
        incoming = {}
        converted = {}
        for name in ("centroids", "precisions", "weights", "epsilon"):
            destination = getattr(self, name)
            value = state_dict.get(prefix + name, destination)
            if not isinstance(value, Tensor) or value.shape != destination.shape:
                error_msgs.append(
                    f"Invalid RBF buffer {prefix + name}: expected shape {destination.shape}"
                )
                return
            if value.layout != torch.strided or value.dtype not in (torch.float32, torch.float64):
                error_msgs.append(
                    f"Invalid RBF buffer {prefix + name}: expected a dense floating-point tensor"
                )
                return
            if name == "weights" and (value < 0).any():
                error_msgs.append(
                    f"Invalid RBF buffer {prefix + name}: weights must be nonnegative"
                )
                return
            incoming[name] = value
            converted[name] = value.detach().to(destination)
        try:
            if local_metadata.get("assign_to_params_buffers", False) or all(
                prefix + name in state_dict for name in incoming
            ):
                self._validate_parameters(**incoming)
            self._validate_parameters(**converted)
        except (TypeError, ValueError) as exc:
            error_msgs.append(f"Invalid RBF state at {prefix or '<root>'}: {exc}")
            return
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _denominator(self, z: Tensor) -> Tensor:
        if z.shape[-1] != self.centroids.shape[-1]:
            raise ValueError("Latent dimension must match the fitted centroids")
        if z.device != self.centroids.device:
            raise ValueError("Evaluation inputs must match the fitted device")
        if z.dtype != self.centroids.dtype:
            raise TypeError("Evaluation inputs must match the fitted dtype")
        h = (_rbf_features(z, self.centroids, self.precisions) * self.weights).sum(dim=-1)
        return h + self.epsilon

    def squared_norm(self, z: Tensor, v: Tensor) -> Tensor:
        """Return broadcast squared Euclidean norms divided by h(z) + epsilon."""
        validate_tensors(z, v)
        denominator = self._denominator(z)
        return v.square().sum(dim=-1) / denominator

    def inner_product(self, z: Tensor, u: Tensor, v: Tensor) -> Tensor:
        """Return the direct dot product divided by the local RBF denominator."""
        validate_tensors(z, u, v)
        denominator = self._denominator(z)
        return (u * v).sum(dim=-1) / denominator

    def get_extra_state(self) -> dict:
        """Return a copy of the fitting configuration and provenance."""
        return deepcopy(self._fit_metadata)

    def set_extra_state(self, state: dict) -> None:
        """Restore the fitting metadata from a trusted state dict."""
        self._fit_metadata = deepcopy(state)

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Tensor | dict]) -> "RBFGeometry":
        """Restore validated fitted buffers and metadata without refitting."""
        geometry = cls(
            state["centroids"],
            state["precisions"],
            state["weights"],
            epsilon=state["epsilon"],
        )
        geometry.set_extra_state(state["_extra_state"])
        geometry.eval()
        return geometry

    @classmethod
    def fit(cls, reference_states: Tensor, *, config: RBFConfig) -> "RBFGeometry":
        """Fit on a finite (N, d) cloud without changing it or global RNG state."""
        from sklearn import __version__ as sklearn_version
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_info

        validate_tensors(reference_states)
        if reference_states.ndim != 2 or reference_states.shape[0] < config.n_centroids:
            raise ValueError("Reference states must have shape (N, d) with N >= n_centroids")
        states = reference_states.detach()
        epsilon = states.new_tensor(config.epsilon)
        if not epsilon > 0 or not torch.isfinite(epsilon.reciprocal()):
            raise ValueError(
                "epsilon and its reciprocal must be finite and positive in input dtype"
            )

        clustering = KMeans(
            n_clusters=config.n_centroids,
            init="k-means++",
            n_init=10,
            max_iter=300,
            tol=1e-4,
            random_state=config.seed,
            copy_x=True,
            algorithm="lloyd",
        ).fit(states.cpu().numpy())
        centroids = torch.from_numpy(clustering.cluster_centers_).to(device=states.device)
        labels = torch.from_numpy(clustering.labels_).to(device=states.device)

        variances = []
        for k, center in enumerate(centroids):
            points = states[labels == k]
            if len(points) == 0:
                raise ValueError(f"Degenerate cluster {k} is empty")
            if len(points) == 1:
                raise ValueError(f"Degenerate cluster {k} is a singleton")
            variances.append((points - center).square().mean())
        variances = torch.stack(variances)
        if not torch.isfinite(variances).all() or not (variances > 0).all():
            raise ValueError("Degenerate cluster has zero or nonfinite bandwidth variance")
        precisions = 0.5 / (config.kappa * variances.sqrt()).square()
        if not torch.isfinite(precisions).all() or not (precisions > 0).all():
            raise ValueError("Cluster precisions must be finite and positive in input dtype")

        weights, diagnostics = _fit_weights(states, centroids, precisions, config)
        geometry = cls(centroids, precisions, weights, epsilon=epsilon)
        geometry.eval()
        geometry._fit_metadata = {
            "config": asdict(config),
            "torch_version": str(torch.__version__),
            "sklearn_version": sklearn_version,
            "input_shape": list(states.shape),
            "device": str(states.device),
            "dtype": str(states.dtype),
            "generator_device": str(states.device),
            "module_training": geometry.training,
            "deterministic_debug_mode": torch.get_deterministic_debug_mode(),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "threadpools": [
                {"internal_api": pool["internal_api"], "num_threads": pool["num_threads"]}
                for pool in threadpool_info()
            ],
            **diagnostics,
        }
        return geometry


def _mean_squared_error(
    states: Tensor, centroids: Tensor, precisions: Tensor, weights: Tensor, batch_size: int
) -> float:
    with torch.no_grad():
        total = states.new_zeros(())
        for batch in states.split(batch_size):
            residual = 1 - (_rbf_features(batch, centroids, precisions) * weights).sum(dim=-1)
            total += residual.square().sum()
        result = (total / len(states)).item()
    if not torch.isfinite(total):
        raise ValueError("RBF fitting objective became nonfinite")
    return result


@torch.enable_grad()
def _fit_weights(
    states: Tensor, centroids: Tensor, precisions: Tensor, config: RBFConfig
) -> tuple[Tensor, dict]:
    generator = torch.Generator(device=states.device).manual_seed(config.seed)
    weights = nn.Parameter(
        torch.rand(
            config.n_centroids, device=states.device, dtype=states.dtype, generator=generator
        )
        * config.weight_init_upper
    )
    optimizer = torch.optim.Adam([weights], lr=config.learning_rate)
    initial_loss = _mean_squared_error(states, centroids, precisions, weights, config.batch_size)
    best_loss = float("inf")
    stale_epochs = 0
    # After the loop, epoch records where the fit stopped.
    for epoch in range(1, config.max_epochs + 1):  # noqa: B007
        indices = torch.randperm(len(states), device=states.device, generator=generator)
        for batch in indices.split(config.batch_size):
            optimizer.zero_grad()
            features = _rbf_features(states[batch], centroids, precisions)
            loss = (1 - (features * weights).sum(dim=-1)).square().mean()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                weights.clamp_(min=config.min_weight)
        if config.patience is not None:
            current_loss = _mean_squared_error(
                states, centroids, precisions, weights, config.batch_size
            )
            if current_loss < best_loss - config.min_delta:
                best_loss = current_loss
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= config.patience:
                    break

    final_loss = _mean_squared_error(states, centroids, precisions, weights, config.batch_size)
    return weights.detach(), {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "epochs": epoch,
    }
