"""iUzawa-H: hybrid inexact Uzawa solver with constraint-preserving parameters."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from MG_TORCH.vanilla_hybrid import VanillaHybridUzawa


class IterativeUzawa(VanillaHybridUzawa):
    pass
