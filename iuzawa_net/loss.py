"""Relative/absolute Lp losses on uniform grids.

Used as the training loss (relative L2, summed over the batch).
"""

from __future__ import annotations

import torch


class LpLoss:
    """Per-sample Lp norms of ``x - y`` with each sample flattened.

    Parameters
    ----------
    d : int
        Domain dimension (used by :meth:`abs` for the h^{d/p} quadrature
        weight; assumes a uniform grid with size ``x.size(1)`` per axis).
    p : int
        Order of the norm.
    size_average : bool
        Mean over the batch if True, sum if False (when ``reduction``).
    reduction : bool
        Reduce over the batch; if False, return the per-sample values.
    """

    def __init__(self, d: int = 2, p: int = 2,
                 size_average: bool = True, reduction: bool = True):
        assert d > 0 and p > 0
        self.d = d
        self.p = p
        self.reduction = reduction
        self.size_average = size_average

    def abs(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Discrete L^p(Ω) norm of x - y: h^{d/p} · ||x - y||_p per sample."""
        num_examples = x.size()[0]
        h = 1.0 / (x.size()[1] - 1.0)
        all_norms = (h ** (self.d / self.p)) * torch.norm(
            x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1
        )
        if self.reduction:
            return torch.mean(all_norms) if self.size_average else torch.sum(all_norms)
        return all_norms

    def rel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Relative Lp error ||x - y||_p / ||y||_p per sample."""
        num_examples = x.size()[0]
        diff_norms = torch.norm(
            x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1
        )
        y_norms = torch.norm(y.reshape(num_examples, -1), self.p, 1).clamp_min(1e-30)
        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms / y_norms)
            return torch.sum(diff_norms / y_norms)
        return diff_norms / y_norms

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.rel(x, y)
