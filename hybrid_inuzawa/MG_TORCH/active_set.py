"""Exact multilevel treatment of sample-dependent diagonal active-set terms.

For a fine-grid diagonal ``D_b = diag(d_b)`` and cumulative prolongation
``C_j`` from level ``j`` to the fine grid, the exact Galerkin contribution is
``C_j.T @ D_b @ C_j``.  It is in general not diagonal on coarse levels.
"""

from __future__ import annotations

import torch


def cumulative_prolongations(prolongations: list[torch.Tensor]) -> list[torch.Tensor]:
    """Return ``[I, P0, P0@P1, ...]`` as sparse COO tensors."""
    if not prolongations:
        raise ValueError("at least one prolongation is required")
    n_fine = prolongations[0].shape[0]
    device = prolongations[0].device
    dtype = prolongations[0].dtype
    idx = torch.arange(n_fine, device=device)
    identity = torch.sparse_coo_tensor(
        torch.stack((idx, idx)), torch.ones(n_fine, dtype=dtype, device=device),
        (n_fine, n_fine), dtype=dtype, device=device,
    ).coalesce()
    result = [identity]
    current = identity
    for prolongation in prolongations:
        current = (current @ prolongation).coalesce()
        result.append(current)
    return result


def projected_diagonal(
    fine_diagonal: torch.Tensor,
    cumulative_prolongation: torch.Tensor,
) -> torch.Tensor:
    """Compute ``diag(C.T @ diag(d_b) @ C)`` for every batch sample."""
    C = cumulative_prolongation.coalesce()
    C_squared = torch.sparse_coo_tensor(
        C.indices(), C.values().square(), C.shape,
        dtype=C.dtype, device=C.device,
    ).coalesce()
    return fine_diagonal @ C_squared


def apply_projected_diagonal(
    x: torch.Tensor,
    fine_diagonal: torch.Tensor,
    cumulative_prolongation: torch.Tensor,
) -> torch.Tensor:
    """Apply the exact batched operators ``C.T @ diag(d_b) @ C``.

    Vectors are represented as row batches, so the returned expression is
    ``((x @ C.T) * d_b) @ C``.
    """
    C = cumulative_prolongation
    return ((x @ C.T) * fine_diagonal) @ C


def projected_dense_matrices(
    fine_diagonal: torch.Tensor,
    cumulative_prolongation: torch.Tensor,
) -> torch.Tensor:
    """Build exact dense coarse matrices, one per sample.

    Intended for the small coarsest level only; building one matrix per sample
    avoids materializing a ``batch x n_fine x n_coarse`` tensor.
    """
    C = cumulative_prolongation.coalesce()
    rows = C.indices()[0]
    matrices = []
    for diagonal in fine_diagonal:
        weighted_C = torch.sparse_coo_tensor(
            C.indices(), C.values() * diagonal[rows], C.shape,
            dtype=C.dtype, device=C.device,
        ).coalesce()
        matrices.append(torch.sparse.mm(C.T, weighted_C).to_dense())
    return torch.stack(matrices, dim=0)
