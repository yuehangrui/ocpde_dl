"""Constraint-preserving parameter maps for the hybrid Uzawa methods."""

from __future__ import annotations

import math
import torch


def inverse_sigmoid(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("inverse_sigmoid expects a value strictly between 0 and 1")
    return math.log(value / (1.0 - value))


def bounded_scalar(raw: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    if not lower < upper:
        raise ValueError("lower bound must be smaller than upper bound")
    return lower + (upper - lower) * torch.sigmoid(raw)


def raw_for_bounded(value: float, lower: float, upper: float) -> float:
    if not lower < value < upper:
        raise ValueError("initial value must lie strictly inside the bounds")
    return inverse_sigmoid((value - lower) / (upper - lower))


def elliptic_tensor(raw: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    """Map raw parameters to a uniformly elliptic symmetric 2x2 tensor."""
    gram = raw @ raw.T
    return lower * torch.eye(2, dtype=raw.dtype, device=raw.device) + (
        (upper - lower) * gram / (1.0 + torch.sum(raw.square()))
    )


def isotropic_raw(value: float, lower: float, upper: float, *, dtype, device) -> torch.Tensor:
    """Return diagonal raw data whose mapped tensor equals ``value * I``."""
    if not lower < value < upper:
        raise ValueError("isotropic value must lie strictly inside the bounds")
    target = (value - lower) / (upper - lower)
    # For raw=t*I, t^2/(1+2t^2)=target.  This requires target<1/2.
    if not target < 0.5:
        raise ValueError("isotropic value must lie below the midpoint of the bounds")
    t = math.sqrt(target / (1.0 - 2.0 * target))
    return torch.eye(2, dtype=dtype, device=device) * t
