"""Disk-backed raw expression with named axes and immutable run identity."""

import hashlib
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .optimal_transport.support import CouplingSupport
from .population import ordered_ids


@dataclass(frozen=True)
class Axes:
    """A full plan or an ordered panel of draws from that plan, including repeats."""

    support: CouplingSupport
    features: tuple[str, ...]
    progress: np.ndarray
    scale: np.ndarray
    draws: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", ordered_ids(self.features, len(self.features)))
        t = self.progress
        if (
            not self.features
            or t.ndim != 1
            or t.dtype != np.float64
            or len(t) < 2
            or t[0] != 0
            or t[-1] != 1
            or not (np.diff(t) > 0).all()
            or self.scale.shape != (len(self.features),)
            or self.scale.dtype != np.float64
            or not np.isfinite(self.scale).all()
            or not (self.scale > 0).all()
        ):
            raise ValueError("invalid progress or scale")
        if self.draws is not None:
            _indices(self.draws, len(self.support.mass))

    @property
    def weights(self) -> np.ndarray:
        """Joint masses on full support or equal probability per sampled occurrence."""
        if self.draws is None:
            return self.support.mass.numpy()
        return np.full(len(self.draws), 1 / len(self.draws))

    def _arrays(self) -> dict[str, np.ndarray]:
        p = self.support
        arrays = dict(
            source_ids=np.asarray(p.source_ids),
            target_ids=np.asarray(p.target_ids),
            source=p.source.numpy(),
            target=p.target.numpy(),
            mass=p.mass.numpy(),
            features=np.asarray(self.features),
            progress=self.progress,
            scale=self.scale,
        )
        if self.draws is not None:
            arrays["draws"] = self.draws
        return arrays

    def require_match(self, other: "Axes") -> None:
        """Reject changes in any ordered identity, sampling, scaling or progress."""
        a, b = self._arrays(), other._arrays()
        if a.keys() != b.keys() or any(not np.array_equal(v, b[k]) for k, v in a.items()):
            raise ValueError("different continuum axes")


def _indices(ix: np.ndarray, size: int) -> None:
    if (
        ix.ndim != 1
        or ix.dtype.kind not in "iu"
        or not ix.size
        or (ix < 0).any()
        or (ix >= size).any()
    ):
        raise ValueError("invalid positions")


def save(root: Path, axes: Axes, columns: Iterable[tuple[str, np.ndarray]]) -> None:
    """Stream named raw float64 columns (progress × full edge) into a fresh directory.

    Rows of each input matrix follow axes.progress and columns follow axes.support.
    Sampled panels gather only the requested edge occurrences before writing.
    """
    root.mkdir(parents=True, exist_ok=False)
    token = uuid4().hex
    n = len(axes.support.mass)
    shape = (len(axes.features), len(axes.progress), len(axes.weights))
    storage = np.lib.format.open_memmap(
        root / f"{token}.npy", mode="w+", dtype=np.float64, shape=shape
    )
    for j, (expected, (name, x)) in enumerate(zip(axes.features, columns, strict=True)):
        if (
            expected != name
            or x.shape != (len(axes.progress), n)
            or x.dtype != np.float64
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError("expected ordered finite nonnegative raw expression columns")
        storage[j] = x if axes.draws is None else x[:, axes.draws]
    storage.flush()
    np.savez(root / "axes.npz", **axes._arrays())
    digest = hashlib.sha256((root / "axes.npz").read_bytes()).hexdigest()
    (root / "complete").write_text(f"{token} {digest}")


class Continuum:
    """Read-only memory map. Endpoint states are the first and last retained raw knots."""

    def __init__(self, root: Path, *, expected: Axes | None = None):
        token, digest = (root / "complete").read_text().split()
        if (
            len(token) != 32
            or any(c not in "0123456789abcdef" for c in token)
            or hashlib.sha256((root / "axes.npz").read_bytes()).hexdigest() != digest
        ):
            raise ValueError("invalid continuum binding")
        with np.load(root / "axes.npz", allow_pickle=False) as data:
            support = CouplingSupport(
                tuple(data["source_ids"].tolist()),
                tuple(data["target_ids"].tolist()),
                *(torch.from_numpy(data[key]) for key in ("source", "target", "mass")),
            )
            self._axes = Axes(
                support,
                tuple(data["features"].tolist()),
                data["progress"],
                data["scale"],
                data.get("draws"),
            )
        if expected is not None:
            self._axes.require_match(expected)
        self.identity = token
        self._data = np.load(root / f"{token}.npy", mmap_mode="r", allow_pickle=False)
        if self._data.dtype != np.float64 or self._data.shape != (
            len(self._axes.features),
            len(self._axes.progress),
            len(self._axes.weights),
        ):
            raise ValueError("incompatible expression storage")

    @property
    def axes(self) -> Axes:
        """Return an independent metadata snapshot, including the support tensors."""
        return deepcopy(self._axes)

    def state(
        self,
        k: int,
        *,
        coordinates: str,
        rows: np.ndarray | None = None,
        features: tuple[str, ...] | None = None,
    ) -> np.ndarray:
        """Read a Cartesian selection in requested row and feature order."""
        if (
            not isinstance(k, (int, np.integer))
            or not 0 <= k < len(self._axes.progress)
            or coordinates not in ("raw", "standardized")
        ):
            raise ValueError("invalid progress index or coordinate system")
        matrix = self._data[:, k, :].T
        if rows is not None:
            _indices(rows, len(matrix))
        if features is None:
            scale = self._axes.scale
            x = matrix if rows is None else matrix[rows]
        else:
            names = ordered_ids(features, len(features))
            if not names:
                raise ValueError("empty feature selection")
            ix = np.array([self._axes.features.index(name) for name in names])
            scale = self._axes.scale[ix]
            x = matrix[:, ix] if rows is None else matrix[np.ix_(rows, ix)]
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("invalid stored expression")
        return x if coordinates == "raw" else x / scale

    def selection(
        self,
        *,
        coordinates: str,
        rows: np.ndarray | None = None,
        features: tuple[str, ...] | None = None,
    ) -> "Selection":
        """Bind downstream calculations to a specific run, ordered subset and units."""
        if coordinates not in ("raw", "standardized"):
            raise ValueError("invalid coordinate system")
        if rows is not None:
            _indices(rows, self._data.shape[2])
        names = self._axes.features if features is None else ordered_ids(features, len(features))
        if not names or not set(names).issubset(self._axes.features):
            raise ValueError("invalid features")
        return Selection(
            self.identity, coordinates, None if rows is None else tuple(rows.tolist()), names
        )


@dataclass(frozen=True)
class Selection:
    """Identity of a continuum subset, including order, multiplicity and coordinates."""

    identity: str
    coordinates: str
    rows: tuple[int, ...] | None
    features: tuple[str, ...]

    def read(self, data: Continuum, k: int) -> np.ndarray:
        """Read one retained knot, rejecting a different realization even on matching axes."""
        if self.identity != data.identity:
            raise ValueError("selection belongs to a different continuum")
        return data.state(
            k,
            coordinates=self.coordinates,
            rows=None if self.rows is None else np.asarray(self.rows),
            features=None if self.features == data._axes.features else self.features,
        )
