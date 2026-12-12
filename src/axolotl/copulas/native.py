"""Explicit build and checked C ABI for the full triangular mixture."""

import ctypes
import hashlib
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("cdf.cpp")


def build(library: Path) -> dict:
    """Compile into a caller-owned new path and return build provenance."""
    compiler = os.environ.get("CXX", "c++")
    if library.exists() or library.is_symlink():
        raise FileExistsError(library)
    command = [compiler, "-std=c++17", "-O3", "-fPIC", "-shared", str(SOURCE), "-o", str(library)]
    subprocess.run(command, check=True)
    return dict(
        command=command,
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
