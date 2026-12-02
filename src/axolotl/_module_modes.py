"""Temporary evaluation mode for inference and frozen supervision."""

from collections.abc import Iterator
from contextlib import contextmanager

from torch import nn


@contextmanager
def evaluation_mode(*objects: object) -> Iterator[None]:
    """Preserve every unique module's original mode without changing grad mode."""
    modules = [obj for obj in objects if isinstance(obj, nn.Module)]
    modes = {child: child.training for module in modules for child in module.modules()}
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for child, mode in modes.items():
            child.training = mode
