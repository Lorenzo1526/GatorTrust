from __future__ import annotations

import torch


def empirical_cvar(values, alpha):
    """Exact fractional empirical upper-tail mean, including noninteger tails."""
    if not 0 < alpha < 1 or values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("CVaR requires N x S values and alpha in (0,1)")
    ordered, indices = torch.sort(values, dim=1, descending=True, stable=True)
    tail = values.shape[1] * (1 - alpha)
    weights = (
        tail - torch.arange(values.shape[1], device=values.device, dtype=values.dtype)
    ).clamp(0, 1) / tail
    return (ordered * weights).sum(1), indices, weights
