"""Pairwise transport costs for ordered populations."""

import torch
from torch import Tensor


def squared_euclidean_cost(source: Tensor, target: Tensor) -> Tensor:
    """Return detached squared distances of shape (n_source, n_target).

    Inputs have shape (n_source, d) and (n_target, d) and share dtype and device.
    """
    for states in (source, target):
        if not isinstance(states, Tensor) or states.layout != torch.strided:
            raise TypeError("Population states must be dense tensors")
        if states.dtype not in (torch.float32, torch.float64):
            raise TypeError("Population states must use float32 or float64")
        if states.ndim != 2 or min(states.shape) == 0:
            raise ValueError("Population states must have nonempty shape (n, d)")
        if not torch.isfinite(states).all():
            raise ValueError("Population states must be finite")
    if source.shape[1] != target.shape[1] or source.device != target.device:
        raise ValueError("Population states must share coordinate dimension and device")
    if source.dtype != target.dtype:
        raise TypeError("Population states must share dtype")
    with torch.no_grad():
        cost = torch.cdist(source, target, compute_mode="donot_use_mm_for_euclid_dist").square_()
    if not torch.isfinite(cost.amax()):
        raise ValueError("Squared distances overflowed the input dtype")
    return cost
