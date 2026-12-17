"""Adap-iUzawa-H2: learned stepsizes and constrained factor coefficients."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MG_TORCH.adaptive_solver import AdaptiveUzawaBase


class IterativeUzawa(AdaptiveUzawaBase):
    def __init__(self, MG, alpha, train_iter=6):
        super().__init__(MG, alpha, train_iter, variant="h2")
