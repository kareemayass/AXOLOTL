"""Deterministic endpoint-conditioned paths and time derivatives."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.func import jvp


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")


@dataclass(frozen=True)
class InterpolantConfig:
    """Network shape, activation and private initialization seed."""

    latent_dim: int
    seed: int
    hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    activation: str = "selu"

    def __post_init__(self) -> None:
        _validate_seed(self.seed)
        if type(self.latent_dim) is not int or self.latent_dim < 1:
            raise ValueError("latent_dim must be a positive integer")
        if (
            not isinstance(self.hidden_dims, tuple)
            or not self.hidden_dims
            or any(type(width) is not int or width < 1 for width in self.hidden_dims)
        ):
            raise ValueError("hidden_dims must be a nonempty tuple of positive integers")
        if self.activation not in ("selu", "silu"):
            raise ValueError("activation must be selu or silu")


def _validate_inputs(t: Tensor, z_source: Tensor, z_target: Tensor) -> torch.Size:
    for tensor in (t, z_source, z_target):
        if not isinstance(tensor, Tensor) or tensor.layout != torch.strided:
            raise TypeError("Time and endpoints must be dense tensors")
        if tensor.dtype not in (torch.float32, torch.float64) or tensor.dtype != t.dtype:
            raise TypeError("Time and endpoints must share float32 or float64 dtype")
        if tensor.device != t.device:
            raise ValueError("Time and endpoints must share a device")
        if not torch.isfinite(tensor).all():
            raise ValueError("Time and endpoints must be finite")
    if not z_source.ndim or not z_target.ndim or not z_source.shape[-1]:
        raise ValueError("Endpoints require a nonempty final coordinate axis")
    if z_source.shape[-1] != z_target.shape[-1]:
        raise ValueError("Endpoint coordinate dimensions must match")
    if ((t < 0) | (t > 1)).any():
        raise ValueError("Time must be in [0, 1]")
    try:
        return torch.broadcast_shapes(t.shape, z_source.shape[:-1], z_target.shape[:-1])
    except RuntimeError as exc:
        raise ValueError("Time and endpoint batch shapes must broadcast") from exc


def _linear(t: Tensor, source: Tensor, target: Tensor) -> Tensor:
    return (1 - t) * source + t * target


class Interpolant(nn.Module, ABC):
    """A conditional path over shared, broadcast batch axes."""

    @abstractmethod
    def position(self, t: Tensor, z_source: Tensor, z_target: Tensor) -> Tensor:
        """Return path coordinates at time t."""

    def velocity(self, t: Tensor, z_source: Tensor, z_target: Tensor) -> Tensor:
        """Return the derivative of path coordinates with respect to time."""
        return self.position_and_velocity(t, z_source, z_target)[1]

    @abstractmethod
    def position_and_velocity(
        self, t: Tensor, z_source: Tensor, z_target: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return path coordinates and time derivatives together."""


class LinearInterpolant(Interpolant):
    """Analytical linear interpolation between two latent endpoints."""

    def position(self, t: Tensor, z_source: Tensor, z_target: Tensor) -> Tensor:
        _validate_inputs(t, z_source, z_target)
        return _linear(t.unsqueeze(-1), z_source, z_target)

    def velocity(self, t: Tensor, z_source: Tensor, z_target: Tensor) -> Tensor:
        shape = _validate_inputs(t, z_source, z_target)
        return (z_target - z_source).expand(*shape, z_source.shape[-1])

    def position_and_velocity(
        self, t: Tensor, z_source: Tensor, z_target: Tensor
    ) -> tuple[Tensor, Tensor]:
        shape = _validate_inputs(t, z_source, z_target)
        return (
            _linear(t.unsqueeze(-1), z_source, z_target),
            (z_target - z_source).expand(*shape, z_source.shape[-1]),
        )


class _Linear(nn.Linear):
    def reset_parameters(self) -> None:
        # The enclosing MLP initializes with its private generator.
        pass


class LearnedInterpolant(Interpolant):
    """Endpoint-preserving MLP deformation of the linear path."""

    def __init__(
        self, config: InterpolantConfig, *, device: torch.device | str, dtype: torch.dtype
    ) -> None:
        super().__init__()
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("The network must use float32 or float64")
        self.config = config
        self.training_metadata: dict | None = None
        generator = torch.Generator(device=device).manual_seed(config.seed)
        dims = (2 * config.latent_dim + 1, *config.hidden_dims, config.latent_dim)
        activation = nn.SELU if config.activation == "selu" else nn.SiLU
        layers: list[nn.Module] = []
        for n_in, n_out in zip(dims[:-2], dims[1:-1], strict=False):
            layer = _Linear(n_in, n_out, device=device, dtype=dtype)
            bound = 1 / sqrt(n_in)
            with torch.no_grad():
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.uniform_(-bound, bound, generator=generator)
            layers.extend((layer, activation()))
        final = _Linear(dims[-2], dims[-1], device=device, dtype=dtype)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        self.network = nn.Sequential(*layers, final)

    def _endpoints(self, t: Tensor, source: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        shape = _validate_inputs(t, source, target)
        if source.shape[-1] != self.config.latent_dim:
            raise ValueError("Endpoint dimension must match the network")
        weight = self.network[0].weight
        if weight.device != t.device or weight.dtype != t.dtype:
            raise ValueError("Network and inputs must share device and dtype")
        return source.expand(*shape, self.config.latent_dim), target.expand(
            *shape, self.config.latent_dim
        )

    def _position(self, t: Tensor, source: Tensor, target: Tensor) -> Tensor:
        time = t.expand(source.shape[:-1]).unsqueeze(-1)
        displacement = self.network(torch.cat((source, target, time), dim=-1))
        return _linear(time, source, target) + time * (1 - time) * displacement

    def position(self, t: Tensor, z_source: Tensor, z_target: Tensor) -> Tensor:
        source, target = self._endpoints(t, z_source, z_target)
        return self._position(t, source, target)

    def position_and_velocity(
        self, t: Tensor, z_source: Tensor, z_target: Tensor
    ) -> tuple[Tensor, Tensor]:
        source, target = self._endpoints(t, z_source, z_target)
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Time JVP requires inference mode to be disabled")
        # Forward AD requires non-overlapping time storage (including expanded views).
        t = t.contiguous()
        return jvp(lambda time: self._position(time, source, target), (t,), (torch.ones_like(t),))

    def export_state(self) -> dict:
        """Return a caller-owned snapshot including optional fitted metadata."""
        return {
            "version": 1,
            "config": asdict(self.config),
            "parameters": {key: value.clone() for key, value in self.state_dict().items()},
            "training_metadata": deepcopy(self.training_metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping) -> "LearnedInterpolant":
        """Restore an exported mapping on the device and dtype of its tensors."""
        if state["version"] != 1:
            raise ValueError("Unsupported interpolant state version")
        parameters = state["parameters"]
        weight = parameters["network.0.weight"]
        for tensor in parameters.values():
            if tensor.dtype != weight.dtype or tensor.device != weight.device:
                raise ValueError("All restored parameters must share device and dtype")
            if not torch.isfinite(tensor).all():
                raise ValueError("Restored parameters must be finite")
        model = cls(InterpolantConfig(**state["config"]), device=weight.device, dtype=weight.dtype)
        model.load_state_dict(parameters)
        model.training_metadata = deepcopy(state["training_metadata"])
        model.eval()
        return model
