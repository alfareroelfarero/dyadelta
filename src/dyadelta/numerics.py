"""Numerical primitives for the direct-address memory contract."""
from __future__ import annotations

import torch
from torch import Tensor


def normalize_address(values: Tensor) -> Tensor:
    """Compute x/max(||x||, dtype epsilon) without overflowing the norm.

    Scaling by the largest coordinate bounds the norm calculation. The floor
    remains identical in real arithmetic, including zero and sub-epsilon rows.
    No promotion to another storage dtype or trainable parameter is introduced.
    """
    if not values.is_floating_point():
        raise TypeError("addresses must be floating point")
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("addresses need a non-empty final axis")
    if not torch.isfinite(values).all():
        raise ValueError("addresses must be finite")
    eps = torch.finfo(values.dtype).eps
    scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scaled = values / scale
    denominator = torch.maximum(scaled.norm(dim=-1, keepdim=True), eps / scale)
    return scaled / denominator
