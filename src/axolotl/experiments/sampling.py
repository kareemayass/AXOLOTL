"""Matched feature streams for the three frozen benchmark applications."""

import numpy as np

from ..auxiliary import sample_auxiliaries


def benchmark_draws(j: int, n_genes: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Use the benchmark's original feature order and PCG64 offsets."""
    old = list(np.linspace(0, n_genes - 1, 16, dtype=int))
    if j in old:
        rng = np.random.default_rng(20261210)
        rng.bit_generator.advance(old.index(j) * 33 * size)
    else:
        rng = np.random.default_rng([20261210, 1, j])
    return sample_auxiliaries(size, rng, np.random.default_rng([20261210, 4871, j]))


def forward_sources() -> dict[str, str]:
    """Fingerprint the shared numerical dependencies used by benchmark stages."""
    from hashlib import sha256
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    return {
        name: sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "experiments/sampling.py",
            "characterization/statistics.py",
            "characterization/evaluation.py",
            "characterization/dynamics.py",
            "auxiliary.py",
            "marginals.py",
            "copulas/native.py",
            "copulas/forward.py",
            "copulas/cdf.cpp",
        )
    }
