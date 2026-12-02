"""Stored transport plans and their common endpoint-sampling interface."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite

import numpy as np
import torch
from torch import Tensor


def validate_generator(generator: torch.Generator) -> None:
    if not isinstance(generator, torch.Generator) or generator.device.type != "cpu":
        raise ValueError("Supply an explicit CPU torch.Generator")


def _validate_indices(indices: Tensor, size: int) -> None:
    if (
        not isinstance(indices, Tensor)
        or indices.layout != torch.strided
        or indices.shape != (size,)
        or indices.dtype != torch.int64
        or indices.device.type != "cpu"
    ):
        raise ValueError("Index maps must be CPU int64 vectors matching the plan axes")
    if indices.min() < 0 or indices.unique().numel() != size:
        raise ValueError("Index maps must contain unique nonnegative positions")


class Coupling(ABC):
    """Joint probabilities with mappings back to the original populations.

    Treat stored tensors and state-dict tensor entries as read-only. The
    coupling shares their storage and caches its sampling distribution.
    """

    def __init__(
        self,
        probabilities: Tensor,
        shape: tuple[int, int],
        *,
        mass_tolerance: float,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
        metadata: Mapping | None = None,
    ) -> None:
        if not isfinite(mass_tolerance) or not 0 < mass_tolerance < 1:
            raise ValueError("mass_tolerance must be finite and between zero and one")
        if (
            probabilities.layout != torch.strided
            or probabilities.device.type != "cpu"
            or probabilities.dtype not in (torch.float32, torch.float64)
        ):
            raise ValueError("Probabilities must be dense CPU float32 or float64 tensors")
        if probabilities.numel() == 0:
            raise ValueError("A plan must contain probability mass")
        low, high = torch.aminmax(probabilities)
        mass = float(np.sum(probabilities.detach().numpy(), dtype=np.float64))
        if not torch.isfinite(high) or low < 0 or abs(mass - 1) > mass_tolerance:
            raise ValueError("Plan probabilities must be finite, nonnegative and sum to one")
        self.probabilities = probabilities.detach().contiguous()
        self.shape = shape
        self.mass_tolerance = mass_tolerance
        self.source_positions = self._positions(source_positions, shape[0])
        self.target_positions = self._positions(target_positions, shape[1])
        self.metadata = deepcopy(dict(metadata or {}))
        self._cdf = None

    @staticmethod
    def _positions(positions: Tensor | None, size: int) -> Tensor:
        if positions is None:
            return torch.arange(size, dtype=torch.int64, device="cpu")
        _validate_indices(positions, size)
        return positions

    def sample(self, n_pairs: int, *, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        """Draw paired CPU int64 positions with replacement from this plan."""
        validate_generator(generator)
        if type(n_pairs) is not int or n_pairs < 0:
            raise ValueError("n_pairs must be a nonnegative integer")
        draws = torch.rand(n_pairs, dtype=torch.float64, device="cpu", generator=generator)
        if n_pairs and self._cdf is None:
            # NumPy accumulates directly into the float64 cache without a cast
            # of the entire input matrix or an intermediate dense result.
            cdf = torch.from_numpy(np.cumsum(self.probabilities.numpy(), dtype=np.float64))
            cdf.div_(cdf[-1].item())
            self._cdf = cdf
        choices = (
            torch.searchsorted(self._cdf, draws, right=True) if n_pairs else draws.to(torch.int64)
        )
        rows, columns = self._coordinates(choices)
        return self.source_positions[rows], self.target_positions[columns]

    @abstractmethod
    def _coordinates(self, choices: Tensor) -> tuple[Tensor, Tensor]:
        """Map support offsets to local dense row and column indices."""

    def state_dict(self) -> dict:
        """Return shared read-only tensor storage and a copy of metadata.

        In-place probability edits would leave any prepared sampling CDF stale.
        Clone the tensor entries before editing them or constructing a new plan.
        """
        return {
            "version": 1,
            "representation": self.representation,
            "probabilities": self.probabilities,
            "shape": self.shape,
            "mass_tolerance": self.mass_tolerance,
            "source_positions": self.source_positions,
            "target_positions": self.target_positions,
            "metadata": deepcopy(self.metadata),
        }

    @staticmethod
    def from_state_dict(state: Mapping) -> "Coupling":
        """Restore a coupling from a trusted state mapping without solving."""
        if state["version"] != 1:
            raise ValueError("Unsupported coupling state version")
        options = dict(
            mass_tolerance=state["mass_tolerance"],
            source_positions=state["source_positions"],
            target_positions=state["target_positions"],
            metadata=state["metadata"],
        )
        if state["representation"] == "dense":
            if tuple(state["shape"]) != state["probabilities"].shape:
                raise ValueError("Dense state shape does not match its probabilities")
            return DenseCoupling(state["probabilities"], **options)
        if state["representation"] == "sparse":
            return SparseCoupling(
                state["probabilities"],
                state["rows"],
                state["columns"],
                tuple(state["shape"]),
                **options,
            )
        raise ValueError("Unknown coupling representation")


class DenseCoupling(Coupling):
    """Joint probability matrix with shape (n_source, n_target)."""

    representation = "dense"

    def __init__(
        self,
        probabilities: Tensor,
        *,
        mass_tolerance: float,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
        metadata: Mapping | None = None,
    ) -> None:
        if (
            not isinstance(probabilities, Tensor)
            or probabilities.ndim != 2
            or min(probabilities.shape) == 0
        ):
            raise ValueError("Dense probabilities require nonempty shape (n_source, n_target)")
        super().__init__(
            probabilities,
            tuple(probabilities.shape),
            mass_tolerance=mass_tolerance,
            source_positions=source_positions,
            target_positions=target_positions,
            metadata=metadata,
        )

    def _coordinates(self, choices: Tensor) -> tuple[Tensor, Tensor]:
        return choices // self.shape[1], choices % self.shape[1]


class SparseCoupling(Coupling):
    """Positive probabilities and their row-major, unique support coordinates."""

    representation = "sparse"

    def __init__(
        self,
        probabilities: Tensor,
        rows: Tensor,
        columns: Tensor,
        shape: tuple[int, int],
        *,
        mass_tolerance: float,
        source_positions: Tensor | None = None,
        target_positions: Tensor | None = None,
        metadata: Mapping | None = None,
    ) -> None:
        if len(shape) != 2 or any(type(size) is not int or size <= 0 for size in shape):
            raise ValueError("Sparse plan shape must contain two positive integers")
        if (
            not isinstance(probabilities, Tensor)
            or probabilities.ndim != 1
            or probabilities.numel() == 0
        ):
            raise ValueError("Sparse probabilities require a nonempty vector")
        for axis, size in zip((rows, columns), shape, strict=False):
            if (
                not isinstance(axis, Tensor)
                or axis.layout != torch.strided
                or axis.shape != probabilities.shape
                or axis.dtype != torch.int64
                or axis.device.type != "cpu"
            ):
                raise ValueError(
                    "Sparse coordinates must be CPU int64 vectors matching probabilities"
                )
            if axis.min() < 0 or axis.max() >= size:
                raise ValueError("Sparse coordinate is outside the plan shape")
        flat = rows * shape[1] + columns
        if (flat[1:] <= flat[:-1]).any() or (probabilities <= 0).any():
            raise ValueError("Sparse coordinates must be ordered and unique with positive mass")
        super().__init__(
            probabilities,
            shape,
            mass_tolerance=mass_tolerance,
            source_positions=source_positions,
            target_positions=target_positions,
            metadata=metadata,
        )
        self.rows = rows
        self.columns = columns

    def _coordinates(self, choices: Tensor) -> tuple[Tensor, Tensor]:
        return self.rows[choices], self.columns[choices]

    def state_dict(self) -> dict:
        """Include local row and column coordinates in the serialized state."""
        return {**super().state_dict(), "rows": self.rows, "columns": self.columns}
