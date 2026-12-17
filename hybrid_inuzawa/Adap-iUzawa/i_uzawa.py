"""Adap-iUzawa: model-based finite-unrolling adaptive inexact Uzawa solver."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MG_TORCH.adaptive_solver import AdaptiveUzawaBase


class IterativeUzawa(AdaptiveUzawaBase):
    def __init__(self, MG, alpha, n_iter=6):
        super().__init__(MG, alpha, n_iter, variant="model")

    def __call__(self, yd, f, lower, upper, n_iter=None, **kwargs):
        if n_iter is None:
            return super().__call__(yd, f, lower, upper, **kwargs)
        previous = self.eval_iter
        self.eval_iter = n_iter
        try:
            return super().__call__(yd, f, lower, upper, **kwargs)
        finally:
            self.eval_iter = previous
