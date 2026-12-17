"""Node-level sparse matrix assembly and Galerkin projection.

All multigrid operators are node-level sparse COO tensors.
"""

import torch
import numpy as np

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')


def assemble_stiffness_from_Se(Se: torch.Tensor, MG: dict) -> torch.Tensor:
    """Assemble node-level sparse stiffness matrix from a 2x2 Se tensor.

    For each element e, the local stiffness is:
        K_e = Ge_ini^T @ J_inv_e^T @ Se @ J_inv_e @ Ge_ini * |det_J_e| / 2

    Args:
        Se: (2, 2) symmetric matrix -- continuous diffusion tensor
        MG: MG dictionary containing elem, J_inv, det_J, freeDOF_op

    Returns:
        S_free: (n_free, n_free) sparse COO stiffness matrix
    """
    elem_np = MG['elem'] - 1                 # 1-indexed -> 0-indexed, (n_elem, 3)
    J_inv = MG['J_inv']                      # (n_elem, 2, 2)
    det_J = MG['det_J']                      # (n_elem,)
    freeDOF_op = MG['freeDOF_op']            # (n_free, n_nodes) sparse
    n_elem = elem_np.shape[0]
    n_nodes = freeDOF_op.shape[1]

    target_device = Se.device
    elem = torch.from_numpy(elem_np).long().to(target_device)
    J_inv = J_inv.to(target_device)
    det_J = det_J.to(target_device)
    freeDOF_op = freeDOF_op.to(target_device)
    Ge_ini = torch.tensor(
        [[-1, 1, 0], [-1, 0, 1]], dtype=Se.dtype, device=target_device
    )  # (2, 3)

    # Element stiffness: B = J_inv @ Ge,  K_local = B^T @ Se @ B * |det_J| / 2
    B = torch.einsum('eij,jk->eik', J_inv, Ge_ini)               # (n_elem, 2, 3)
    B_T_Se = torch.einsum('eji,jk->eik', B, Se)                   # (n_elem, 3, 2)
    abs_det = det_J.abs()
    K_local = torch.einsum('eij,ejk->eik', B_T_Se, B) / 2.0       # (n_elem, 3, 3)
    K_local = torch.einsum('eij,e->eij', K_local, abs_det)        # scale by |det_J|

    rows = elem[:, :, None].expand(-1, -1, 3).reshape(-1)                # (n_elem * 9,)
    cols = elem[:, None, :].expand(-1, 3, -1).reshape(-1)                # (n_elem * 9,)
    data = K_local.reshape(-1)  # (n_elem * 9,)

    indices = torch.stack([rows, cols])
    K_full = torch.sparse_coo_tensor(indices, data,
                                     size=(n_nodes, n_nodes),
                                     dtype=Se.dtype, device=target_device).coalesce()

    # Apply Dirichlet BC: S_free = freeDOF @ K_full @ freeDOF.T
    S_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
    return S_free.coalesce()


def galerkin_project(A_fine: torch.Tensor, R_list: list) -> list:
    """Build coarse-grid operators by Galerkin projection.

    R_j maps fine -> coarse: R_j has shape (n_fine, n_coarse).
    Galerkin: A_{j+1} = R_j^T @ A_j @ R_j

    Args:
        A_fine: (n_free_fine, n_free_fine) sparse COO tensor
        R_list: list of restriction operators (fine -> coarse)

    Returns:
        [A_0, A_1, ..., A_L] where A_0 = A_fine and L = len(R_list)
    """
    A_levels = [A_fine]
    A_current = A_fine
    for R in R_list:
        R_T = R.T
        A_next = (R_T @ A_current).coalesce() @ R
        A_levels.append(A_next.coalesce())
        A_current = A_next
    return A_levels


def assemble_stiffness_per_elem(Se_per_elem: torch.Tensor, MG: dict) -> torch.Tensor:
    """Assemble node-level sparse stiffness from per-element Se.

    Args:
        Se_per_elem: (n_elem, 2, 2) symmetric per-element diffusion tensor
        MG: MG dictionary

    Returns:
        S_free: (n_free, n_free) sparse COO stiffness matrix
    """
    elem_np = MG['elem'] - 1
    J_inv = MG['J_inv']
    det_J = MG['det_J']
    freeDOF_op = MG['freeDOF_op']
    n_nodes = freeDOF_op.shape[1]

    target_device = Se_per_elem.device
    elem = torch.from_numpy(elem_np).long().to(target_device)
    J_inv = J_inv.to(target_device)
    det_J = det_J.to(target_device)
    freeDOF_op = freeDOF_op.to(target_device)
    Ge_ini = torch.tensor(
        [[-1, 1, 0], [-1, 0, 1]], dtype=Se_per_elem.dtype, device=target_device
    )
    abs_det = det_J.abs()

    B = torch.einsum('eij,jk->eik', J_inv, Ge_ini)  # (n_elem, 2, 3)
    B_T_Se = torch.einsum('eji,ejk->eik', B, Se_per_elem)               # (n_elem, 3, 2)
    K_local = torch.einsum('eij,ejk->eik', B_T_Se, B) / 2.0             # (n_elem, 3, 3)
    K_local = torch.einsum('eij,e->eij', K_local, abs_det)

    rows = elem[:, :, None].expand(-1, -1, 3).reshape(-1)
    cols = elem[:, None, :].expand(-1, 3, -1).reshape(-1)
    data = K_local.reshape(-1)
    indices = torch.stack([rows, cols])
    K_full = torch.sparse_coo_tensor(
        indices, data, size=(n_nodes, n_nodes),
        dtype=Se_per_elem.dtype, device=target_device).coalesce()
    S_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
    return S_free.coalesce()


def project_diag_to_coarse(diag_vec: torch.Tensor,
                           R_list: list) -> list:
    """Project a diagonal (lumped) mass vector to coarse levels."""
    result = [diag_vec]
    v = diag_vec
    for R in R_list:
        v = R @ v
        result.append(v)
    return result
