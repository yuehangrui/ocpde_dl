"""Inference wrapper for Adap-iUzawa-H3."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MG_TORCH.adaptive_solver import AdaptiveUzawaBase


class Inference(AdaptiveUzawaBase):
    def __init__(self, MG, alpha, state_dict):
        super().__init__(MG, alpha, train_iter=6, variant="h3")
        self.load_state_dict(state_dict, strict=True)
        self.eval()

    @classmethod
    def from_checkpoint(cls, MG, alpha, checkpoint_path):
        state = torch.load(checkpoint_path, map_location=alpha.device, weights_only=True)
        return cls(MG, alpha, state)

    def __call__(self, *args, **kwargs):
        with torch.no_grad():
            return super().__call__(*args, **kwargs)
