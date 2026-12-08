"""Adapter for the reviewed historical graph encoder and its released latent convention."""

import importlib.util
import platform
import re
from importlib.metadata import version
from pathlib import Path

import torch

from ..molecular.population import ordered_ids
from ..replay import verified_file

# Reviewed byte identities, independent of the provisional public UNAGI package pin.
PINS = {
    "loader": "4a188b8a0ee4eb96222c0202dab40ce64306ba452d446d3e145ff22b2fe261bb",
    "source": "e82a6c19a7f67f54f144c26b601a2269a33fc6a6f4c7ccb27739bff592ee2cc2",
    "checkpoint": "32744992dbc47b9ce357cf0f1bcd8e237650b285c4a66f3191358ebd1b32ccf6",
    "inventory": "1188dff58050a8a7a2f7bd3f7116cddbb163bb6f6ffb203ec4b4399072585b8f",
    "lock": "f5faf503d224711dd232e91c3eea867090891aa33d04656b484e3085f4b41221",
}


def load_encoder(*, loader: Path, source: Path, checkpoint: Path, inventory: Path, lock: Path):
    """Load frozen float64 CPU kernels only in the separately reviewed inference profile."""
    for key, path in dict(
        loader=loader, source=source, checkpoint=checkpoint, inventory=inventory, lock=lock
    ).items():
        verified_file(path, PINS[key])
    if (platform.system(), platform.machine(), platform.python_version()) != (
        "Darwin",
        "arm64",
        "3.11.18",
    ):
        raise RuntimeError("historical inference requires the reviewed native runtime")
    for package, pinned in re.findall(r"^([\w.-]+)==([^\s]+)", lock.read_text(), re.M):
        if version(package) != pinned:
            raise RuntimeError(f"historical inference version mismatch for {package}")
    spec = importlib.util.spec_from_file_location("verified_historical_inference", loader)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load verified historical inference adapter")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder, _, _ = module.load_verified_kernels(source, PINS["source"], checkpoint, inventory)
    return encoder.double().eval().requires_grad_(False)


def released_latent(encoder, q):
    """Compute the graph-bypassed historical μ + σ on pre-aggregated inputs."""
    h = encoder.softplus(encoder.test(q))
    return encoder.fc21(h) + encoder.fc22(h).clamp(-5, 5).exp()


def aggregate_rows(
    expression, adjacency, rows, *, observations, graph_observations, genes, expected_genes
):
    """Compute selected rows of A @ X using the full aligned CSR graph in float64.

    A is square with identical row and column observation order. No degree
    normalization or self-loop adjustment is performed. Only selected aggregate
    rows are densified. The returned matrix follows the supplied row sequence.
    """
    if any(
        t.layout != torch.sparse_csr
        or t.ndim != 2
        or t.device.type != "cpu"
        or t.dtype not in (torch.float32, torch.float64)
        for t in (expression, adjacency)
    ):
        raise ValueError("expected CPU floating CSR adjacency and expression")
    n, g = expression.shape
    if adjacency.shape != (n, n) or ordered_ids(observations, n) != ordered_ids(
        graph_observations, n
    ):
        raise ValueError("graph and expression observations must match in order")
    if ordered_ids(genes, g) != ordered_ids(expected_genes, g):
        raise ValueError("gene order differs from the bound reference")
    rows = torch.as_tensor(rows)
    if (
        rows.ndim != 1
        or not rows.numel()
        or rows.dtype not in (torch.int32, torch.int64)
        or rows.max() >= n
        or rows.min() < 0
    ):
        raise ValueError("invalid focal positions")
    ap, ac, av = adjacency.crow_indices(), adjacency.col_indices(), adjacency.values()
    xp, xc, xv = expression.crow_indices(), expression.col_indices(), expression.values()
    result = torch.zeros(len(rows), g, dtype=torch.float64)
    for out, row in zip(result, rows, strict=True):
        edges = slice(ap[row], ap[row + 1])
        for contributor, weight in zip(ac[edges], av[edges], strict=True):
            entries = slice(xp[contributor], xp[contributor + 1])
            if not weight.isfinite():
                raise ValueError("nonfinite graph weight")
            out.index_add_(0, xc[entries].long(), xv[entries].double() * weight.double())
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite aggregate")
    return result
