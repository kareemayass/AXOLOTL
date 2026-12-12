"""Explicit build and checked C ABI for the full triangular mixture."""

import ctypes
import hashlib
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("cdf.cpp")


def build(library: Path, *, fitting: bool = False) -> dict:
    """Compile into a caller-owned new path and return build provenance."""
    compiler = os.environ.get("CXX", "c++")
    if library.exists() or library.is_symlink():
        raise FileExistsError(library)
    sources = [SOURCE]
    if fitting:
        sources.extend(SOURCE.with_name(name) for name in ("smooth.cpp", "center_vjp.cpp"))
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        *map(str, sources),
        "-o",
        str(library),
    ]
    try:
        subprocess.run(command, check=True)
    except OSError as exc:
        raise RuntimeError(
            f"Cannot run {compiler!r}. Install a C++17 compiler or set CXX to its executable."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Native build failed with {compiler!r}. Check the compiler diagnostics, C++17 support and output directory."
        ) from exc
    return dict(
        command=command,
        sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        compiler=subprocess.check_output([compiler, "--version"], text=True),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
    )


def native_cdf(library: Path) -> Callable:
    """Load a trusted build. Return a checked full-edge CDF writing into a separate output."""
    function = ctypes.CDLL(str(library.resolve())).cdf
    ptr = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    function.argtypes = [ctypes.c_int, ptr, ptr, ptr, ctypes.c_double, ptr, ptr]
    function.restype = ctypes.c_double

    def evaluate(
        n: int,
        left: np.ndarray,
        right: np.ndarray,
        w: np.ndarray,
        s: float,
        query: np.ndarray,
        out: np.ndarray,
    ) -> float:
        inputs = (left, right, w, query)
        if (
            type(n) is not int
            or not 0 < n <= 2**29 // 6
            or not np.isfinite(s)
            or s <= 0
            or any(
                v.shape != (n,)
                or v.dtype != np.float64
                or not v.flags.c_contiguous
                or not v.flags.aligned
                for v in (*inputs, out)
            )
            or not out.flags.writeable
            or any(np.shares_memory(out, v) or not np.isfinite(v).all() for v in inputs)
            or np.any(w <= 0)
            or abs(w.sum() - 1) > 1e-12
            or np.any(left >= right)
            or np.any(left + s == left)
            or np.any(right + s == right)
            or not np.isfinite([left.min() - s, right.max() + s]).all()
        ):
            raise ValueError("invalid mixture, unresolved smoothing or incompatible buffers")
        mass = function(n, left, right, w, s, query, out)
        if not np.isfinite(mass) or not np.isfinite(out).all():
            raise ArithmeticError("nonfinite native result")
        return mass

    return evaluate


def _vectors(n: int, *arrays: np.ndarray) -> None:
    if not 0 < n <= 2**29 // 6 or any(
        a.shape != (n,)
        or a.dtype != np.float64
        or not a.flags.c_contiguous
        or not a.flags.aligned
        or not np.isfinite(a).all()
        for a in arrays
    ):
        raise ValueError("expected aligned contiguous finite float64 vectors")


def _mixture(a, b, w, s):
    _vectors(len(w), a, b, w)
    if (
        not np.isfinite(s)
        or s <= 0
        or (b <= a).any()
        or (w <= 0).any()
        or abs(w.sum() - 1) > 1e-12
        or (a + s == a).any()
        or (b + s == b).any()
    ):
        raise ValueError("invalid interval mixture")


class FittingKernels:
    """Checked forward, spatial energy and translation adjoint on one trusted build."""

    def __init__(self, library: Path):
        self.cdf = native_cdf(library)
        lib = ctypes.CDLL(str(library.resolve()))
        p = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        i = ctypes.c_int
        d = ctypes.c_double
        self._energy = lib.smooth
        self._energy.argtypes = [i, p, p, p, p, p, d, d, p, i]
        self._energy.restype = d
        self._vjp = lib.center_vjp
        self._vjp.argtypes = [
            i,
            i,
            p,
            p,
            p,
            d,
            p,
            np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
            p,
            p,
        ]
        self._vjp.restype = i

    def energy(
        self,
        a: np.ndarray,
        b: np.ndarray,
        da: np.ndarray,
        db: np.ndarray,
        w: np.ndarray,
        s: float,
        ds: float,
    ) -> tuple[float, np.ndarray]:
        """Return spatial energy and derivatives in a,b,da,db row order."""
        _mixture(a, b, w, s)
        _vectors(len(w), da, db)
        if not np.isfinite(ds):
            raise ValueError("invalid smoothing derivative")
        grad = np.zeros((4, len(w)))
        value = self._energy(len(w), a, b, da, db, w, s, ds, grad, 1)
        if not np.isfinite(value) or not np.isfinite(grad).all():
            raise ArithmeticError("nonfinite energy or gradient")
        return value, grad

    def translate(
        self,
        a: np.ndarray,
        b: np.ndarray,
        w: np.ndarray,
        s: float,
        x: np.ndarray,
        edges: np.ndarray,
        g: np.ndarray,
    ) -> np.ndarray:
        """Differentiate selected moving queries and every mixture contributor."""
        _mixture(a, b, w, s)
        _vectors(len(edges), x, g)
        if (
            edges.ndim != 1
            or edges.dtype.kind not in "iu"
            or (edges < 0).any()
            or (edges >= len(w)).any()
        ):
            raise ValueError("invalid query indices")
        out = np.empty_like(w)
        status = self._vjp(
            len(w),
            len(edges),
            a,
            b,
            w,
            s,
            x,
            np.require(edges, dtype=np.int32, requirements=["C", "A"]),
            g,
            out,
        )
        if status or not np.isfinite(out).all() or abs(out.sum()) > 1e-7 * max(1.0, abs(out).sum()):
            raise ArithmeticError("invalid translation adjoint")
        return out
