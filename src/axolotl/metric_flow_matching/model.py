"""Endpoint-independent time-conditioned velocity fields."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import sqrt

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class VelocityFieldConfig:
    """MLP widths, activation, latent dimension and initialization seed."""

    latent_dim: int
    seed: int
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    activation: str = "selu"

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(self.latent_dim) is not int or self.latent_dim <= 0:
            raise ValueError("latent_dim must be a positive integer")
        if (
            not isinstance(self.hidden_dims, tuple)
            or not self.hidden_dims
            or any(type(width) is not int or width <= 0 for width in self.hidden_dims)
        ):
            raise ValueError("hidden_dims must be a nonempty tuple of positive integers")
        if self.activation not in ("selu", "silu"):
            raise ValueError("activation must be selu or silu")


class VelocityField(nn.Module, ABC):
    """A vector field callable with normalized time and latent state."""

    @abstractmethod
    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        """Return velocities on the broadcast batch axes."""


class _Linear(nn.Linear):
    def reset_parameters(self) -> None:
        # The enclosing MLP initializes parameters using a private generator.
        pass


class MLPVelocityField(VelocityField):
    """Fully connected deterministic velocity network."""

    def __init__(
        self, config: VelocityFieldConfig, *, device: torch.device | str, dtype: torch.dtype
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("The network requires float32 or float64")
        self.config = config
        self.training_metadata: dict | None = None
        generator = torch.Generator(device=device).manual_seed(config.seed)
        widths = (config.latent_dim + 1, *config.hidden_dims, config.latent_dim)
        activation = nn.SELU if config.activation == "selu" else nn.SiLU
        layers: list[nn.Module] = []
        for index, (n_in, n_out) in enumerate(zip(widths, widths[1:], strict=False)):
            layer = _Linear(n_in, n_out, device=device, dtype=dtype)
            bound = 1 / sqrt(n_in)
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
            if index > 0:
                layers.append(activation())
            layers.append(layer)
        self.network = nn.Sequential(*layers)

    def forward(self, t: Tensor, z: Tensor) -> Tensor:
        """Evaluate at time shape (...) and state shape (..., latent_dim)."""
        weight = self.network[0].weight
        for tensor in (t, z):
            if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
                raise TypeError("Time and state must be dense tensors")
            if tensor.dtype not in (torch.float32, torch.float64) or tensor.dtype != weight.dtype:
                raise TypeError("Time and state must match the network's float32 or float64 dtype")
            if tensor.device != weight.device:
                raise ValueError("Time and state must match the network device")
            if not torch.isfinite(tensor).all():
                raise ValueError("Time and state must be finite")
        if not z.ndim or z.shape[-1] != self.config.latent_dim:
            raise ValueError("State's final coordinate dimension must match the network")
        if ((t < 0) | (t > 1)).any():
            raise ValueError("Time must be in [0, 1]")
        try:
            shape = torch.broadcast_shapes(t.shape, z.shape[:-1])
        except RuntimeError as exc:
            raise ValueError("Time and state batch shapes must broadcast") from exc
        return self.network(
            torch.cat((t.expand(shape).unsqueeze(-1), z.expand(*shape, z.shape[-1])), dim=-1)
        )

    def export_state(self) -> dict:
        """Return an independent snapshot of model settings, weights and metadata."""
        return {
            "version": 1,
            "config": asdict(self.config),
            "parameters": {key: value.clone() for key, value in self.state_dict().items()},
            "training_metadata": deepcopy(self.training_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping) -> "MLPVelocityField":
        """Restore exported state using the supplied parameter device and dtype."""
        if state["version"] != 1:
            raise ValueError("Unsupported velocity field state version")
        parameters = state["parameters"]
        weight = parameters["network.0.weight"]
        for tensor in parameters.values():
            if tensor.device != weight.device or tensor.dtype != weight.dtype:
                raise ValueError("Restored parameters must share dtype and device")
            if not torch.isfinite(tensor).all():
                raise ValueError("Restored parameters must be finite")
        model = cls(
            VelocityFieldConfig(**state["config"]), device=weight.device, dtype=weight.dtype
        )
        model.load_state_dict(parameters)
        model.training_metadata = deepcopy(state["training_metadata"])
        model.eval()
        return model
