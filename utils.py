"""Shared utilities.

Provides device selection, sparse diagonal extraction, smoother iteration counts,
MG dictionary extraction, and matrix symmetrization.
"""

import torch

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sparse_diag(S: torch.Tensor) -> torch.Tensor:
    """Extract diagonal of a sparse COO tensor."""
    indices = S.indices()
    values = S.values()
    n = S.shape[0]
    diag = torch.zeros(n, dtype=values.dtype, device=values.device)
    mask = indices[0] == indices[1]
    if mask.sum() > 0:
        diag.scatter_(0, indices[0][mask], values[mask])
    return diag


def _build_mui(level: int) -> list[int]:
    """Build smoother iteration counts: [3, 6, 12, 12, ...]."""
    mui = [3]
    for _ in range(1, level + 1):
        mui.append(min(mui[-1] * 2, 12))
    return mui


def _extract_mg_dict(mg_data):
    """Build a dict compatible with assembly functions from a MgTorch instance."""
    return {
        'elem': mg_data.elem,
        'J_inv': mg_data.J_inv,
        'det_J': mg_data.det_J,
        'freeDOF_op': mg_data.freeDOF_op,
    }


def _sym(M: torch.Tensor) -> torch.Tensor:
    """Symmetrize a matrix: 0.5 * (M + M^T)."""
    return 0.5 * (M + M.T)
