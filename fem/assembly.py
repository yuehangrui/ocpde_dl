"""Node-level sparse matrix assembly and Galerkin projection.

All multigrid operators are node-level sparse COO tensors.
"""

import torch
import numpy as np

if torch.cuda.is_available():
    _device = torch.device('cuda')
else:
    _device = torch.device('cpu')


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
    n_nodes = freeDOF_op.shape[1]
    target_device = J_inv.device
    target_dtype = J_inv.dtype

    elem = torch.from_numpy(elem_np).long().to(target_device)
    Se = Se.to(device=target_device, dtype=target_dtype)
    Ge_ini = torch.tensor([[-1, 1, 0], [-1, 0, 1]], dtype=target_dtype, device=target_device)

    # Element stiffness: B = J_inv @ Ge,  K_local = B^T @ Se @ B * |det_J| / 2
    B = torch.einsum('eij,jk->eik', J_inv, Ge_ini)               # (n_elem, 2, 3)
    B_T_Se = torch.einsum('eji,jk->eik', B, Se)                   # (n_elem, 3, 2)
    abs_det = det_J.abs()
    K_local = torch.einsum('eij,ejk->eik', B_T_Se, B) / 2.0       # (n_elem, 3, 3)
    K_local = torch.einsum('eij,e->eij', K_local, abs_det)

    rows = elem[:, :, None].expand(-1, -1, 3).reshape(-1)                # (n_elem * 9,)
    cols = elem[:, None, :].expand(-1, 3, -1).reshape(-1)                # (n_elem * 9,)
    data = K_local.reshape(-1)  # (n_elem * 9,)

    indices = torch.stack([rows, cols])
    K_full = torch.sparse_coo_tensor(indices, data,
                                     size=(n_nodes, n_nodes),
                                     dtype=target_dtype).coalesce()

    # Apply Dirichlet BC: S_free = freeDOF @ K_full @ freeDOF.T
    S_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
    return S_free.coalesce()


def assemble_stiffness_from_element_coefficients(
    kappa_e: torch.Tensor, MG: dict
) -> torch.Tensor:
    """Assemble stiffness with per-element scalar diffusion coefficient.

    K_local_e = kappa_e[e] * (B_e^T @ B_e) * |det_J_e| / 2

    Args:
        kappa_e: (n_elem,) per-element scalar diffusion coefficients.
        MG: MG dict with keys elem, J_inv, det_J, freeDOF_op.

    Returns:
        K_free: (n_free, n_free) sparse COO stiffness matrix.
    """
    elem_np = MG['elem'] - 1                 # 1-indexed -> 0-indexed
    J_inv = MG['J_inv']                      # (n_elem, 2, 2)
    det_J = MG['det_J']                      # (n_elem,)
    freeDOF_op = MG['freeDOF_op']            # (n_free, n_nodes) sparse
    n_nodes = freeDOF_op.shape[1]
    target_device = J_inv.device
    target_dtype = J_inv.dtype

    elem = torch.from_numpy(elem_np).long().to(target_device)
    kappa_e = kappa_e.to(device=target_device, dtype=target_dtype)
    Ge_ini = torch.tensor([[-1, 1, 0], [-1, 0, 1]], dtype=target_dtype, device=target_device)

    # B = J_inv @ Ge_ini: (n_elem, 2, 3)
    B = torch.einsum('eij,jk->eik', J_inv, Ge_ini)
    # B^T @ B: (n_elem, 3, 3)
    BTB = torch.einsum('eji,ejk->eik', B, B)
    # Scale by per-element kappa * |det_J| / 2
    abs_det = det_J.abs()
    K_local = torch.einsum('eij,e->eij', BTB, kappa_e * abs_det) / 2.0

    rows = elem[:, :, None].expand(-1, -1, 3).reshape(-1)
    cols = elem[:, None, :].expand(-1, 3, -1).reshape(-1)
    data = K_local.reshape(-1)

    indices = torch.stack([rows, cols])
    K_full = torch.sparse_coo_tensor(indices, data,
                                     size=(n_nodes, n_nodes),
                                     dtype=target_dtype).coalesce()

    K_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
    return K_free.coalesce()


def precompute_element_stiffness_cache(MG: dict) -> dict:
    """Pre-compute per-element stiffness factors, mass factors, and COO indices.

    The cache is reused across samples with different kappa_e.

    The element stiffness for element e is:
        K_e = kappa_e[e] * (B_e^T @ B_e) * |det_J_e| / 2

    The element mass for element e is:
        M_e = |det_J_e| / 2 * Me_ini   where Me_ini = [[2,1,1],[1,2,1],[1,1,2]]/12
    """
    elem_np = MG['elem'] - 1
    J_inv = MG['J_inv']
    det_J = MG['det_J']
    n_nodes = MG['freeDOF_op'].shape[1]
    target_device = J_inv.device
    target_dtype = J_inv.dtype

    Ge_ini = torch.tensor([[-1, 1, 0], [-1, 0, 1]], dtype=target_dtype, device=target_device)
    Me_ini = torch.tensor([[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=target_dtype, device=target_device) / 12.0

    # B = J_inv @ Ge_ini: (n_elem, 2, 3)
    B = torch.einsum('eij,jk->eik', J_inv, Ge_ini)
    # B^T @ B: (n_elem, 3, 3)
    BTB = torch.einsum('eji,ejk->eik', B, B)
    # Per-element geometric factor (without kappa)
    abs_det = det_J.abs()
    K_e_local = BTB * abs_det.unsqueeze(1).unsqueeze(2) / 2.0  # (n_elem, 3, 3)

    # Per-element mass matrix (sample-independent)
    M_e_local = abs_det.unsqueeze(1).unsqueeze(2) * Me_ini.unsqueeze(0) / 2.0

    # COO indices (same for all samples)
    elem = torch.from_numpy(elem_np).long().to(target_device)
    rows = elem[:, :, None].expand(-1, -1, 3).reshape(-1)
    cols = elem[:, None, :].expand(-1, 3, -1).reshape(-1)

    return {
        'K_e_local': K_e_local,          # (n_elem, 3, 3) float64
        'M_e_local': M_e_local,          # (n_elem, 3, 3) float64
        'rows': rows,                     # (n_elem*9,)  long
        'cols': cols,                     # (n_elem*9,)  long
        'n_nodes': n_nodes,
        'n_elem': elem_np.shape[0],
    }


def precompute_elem_to_free(freeDOF_op: torch.Tensor) -> torch.Tensor:
    """Build (n_elem, 3) mapping from element local nodes to free DOF indices.

    Boundary nodes (Dirichlet) map to -1.

    Args:
        freeDOF_op: (n_free, n_nodes) sparse COO tensor.

    Returns:
        elem_to_free: (n_elem, 3) LongTensor on CPU, -1 for boundary nodes.
    """
    # node_to_free[node_idx] = free_dof_idx, or -1 for boundary
    indices = freeDOF_op.coalesce().indices().cpu()  # (2, n_free)
    node_to_free = torch.full((freeDOF_op.shape[1],), -1, dtype=torch.long)
    node_to_free[indices[1]] = indices[0]

    raise ValueError(
        "precompute_elem_to_free also needs elem_np (mesh element-node table). "
        "Use precompute_matrix_free_cache(mg) instead."
    )


def precompute_matrix_free_cache(mg) -> dict:
    """One-stop precomputation for all matrix-free batched operations.

    Computes K_e_local, M_e_local, and the elem_to_free mapping from an
    MgTorch instance.  Call once and reuse across all samples.

    Args:
        mg: MgTorch instance with .elem, .J_inv, .det_J, .freeDOF_op.

    Returns:
        cache dict: K_e_local, M_e_local (n_elem, 3, 3) float64 on device;
        elem_to_free (n_elem, 3) int64 on CPU; n_free, n_elem, n_nodes.
    """
    mg_dict = {
        'elem': mg.elem,
        'J_inv': mg.J_inv,
        'det_J': mg.det_J,
        'freeDOF_op': mg.freeDOF_op,
    }
    base_cache = precompute_element_stiffness_cache(mg_dict)

    elem_np = mg.elem - 1  # (n_elem, 3) 0-indexed
    freeDOF_op = mg.freeDOF_op
    indices = freeDOF_op.coalesce().indices().cpu()  # (2, n_free)
    node_to_free = torch.full((freeDOF_op.shape[1],), -1, dtype=torch.long)
    node_to_free[indices[1]] = indices[0]
    elem_to_free_cpu = node_to_free[torch.from_numpy(elem_np).long()]  # (n_elem, 3)

    return {
        **base_cache,
        'elem_to_free': elem_to_free_cpu,   # (n_elem, 3) int64 CPU
        'n_free': mg.n_free,
    }


def batched_stiffness_matvec(
    kappa: torch.Tensor,            # (B, n_elem)
    v: torch.Tensor,                # (n_free, B)
    cache: dict,
) -> torch.Tensor:
    """Matrix-free K(kappa) @ v for all B samples simultaneously.

    For each sample b:  K_b @ v_b = Σ_e kappa[b,e] * K_e_local[e] @ v_b[local_dofs]

    Args:
        kappa: (B, n_elem) per-element diffusion coefficients.
        v: (n_free, B) vector(s).
        cache: from precompute_matrix_free_cache.

    Returns:
        Kv: (n_free, B)
    """
    K_e_local = cache['K_e_local']          # (n_elem, 3, 3)
    elem_to_free = cache['elem_to_free']     # (n_elem, 3), -1 for boundary
    n_elem = K_e_local.shape[0]
    B = kappa.shape[0]
    n_free = v.shape[0]
    target_device = v.device
    target_dtype = v.dtype

    K_loc = K_e_local.to(device=target_device, dtype=target_dtype)
    mask = (elem_to_free >= 0).to(target_device)       # (n_elem, 3)
    idx = elem_to_free.clamp(min=0).to(target_device)   # (n_elem, 3)
    kappa = kappa.to(device=target_device, dtype=target_dtype)

    # Gather v at element local nodes: (n_free, B) -> (n_elem, 3, B)
    v_e = v[idx]                                            # (n_elem, 3, B)
    v_e = v_e * mask.unsqueeze(-1).to(dtype=target_dtype)   # zero boundary entries

    # Kv_loc[b, e, i] = Σ_j K_loc[e,i,j] * v_e[e,j,b]
    v_et = v_e.permute(2, 0, 1)                             # (B, n_elem, 3)
    Kv_loc = torch.einsum('eij,bej->bei', K_loc, v_et)      # (B, n_elem, 3)

    Kv_loc = kappa.unsqueeze(-1) * Kv_loc                    # (B, n_elem, 3)

    # Scatter-add back to free DOFs
    Kv = torch.zeros(B, n_free, device=target_device, dtype=target_dtype)
    for loc in range(3):
        idx_loc = idx[:, loc]          # (n_elem,)
        valid = mask[:, loc]           # (n_elem,)
        if valid.any():
            Kv.index_add_(1, idx_loc[valid], Kv_loc[:, valid, loc])

    return Kv.T  # (n_free, B)


def batched_mass_matvec(
    v: torch.Tensor,                # (n_free, B)
    cache: dict,
) -> torch.Tensor:
    """Matrix-free M @ v for all B samples simultaneously.

    M is sample-independent (pure geometry).

    Args:
        v: (n_free, B) vector(s).
        cache: from precompute_matrix_free_cache.

    Returns:
        Mv: (n_free, B)
    """
    M_e_local = cache['M_e_local']          # (n_elem, 3, 3)
    elem_to_free = cache['elem_to_free']     # (n_elem, 3), -1 for boundary
    B = v.shape[1]
    n_free = v.shape[0]
    target_device = v.device
    target_dtype = v.dtype

    M_loc = M_e_local.to(device=target_device, dtype=target_dtype)
    mask = (elem_to_free >= 0).to(target_device)
    idx = elem_to_free.clamp(min=0).to(target_device)

    v_e = v[idx]                                             # (n_elem, 3, B)
    v_e = v_e * mask.unsqueeze(-1).to(dtype=target_dtype)

    v_et = v_e.permute(2, 0, 1)                              # (B, n_elem, 3)
    Mv_loc = torch.einsum('eij,bej->bei', M_loc, v_et)       # (B, n_elem, 3)

    Mv = torch.zeros(B, n_free, device=target_device, dtype=target_dtype)
    for loc in range(3):
        idx_loc = idx[:, loc]
        valid = mask[:, loc]
        if valid.any():
            Mv.index_add_(1, idx_loc[valid], Mv_loc[:, valid, loc])

    return Mv.T  # (n_free, B)


def batched_stiffness_diag(
    kappa: torch.Tensor,            # (B, n_elem)
    cache: dict,
) -> torch.Tensor:
    """Matrix-free diagonal of K(kappa) for all B samples.

    diag(K)[b, i] = Σ_{e:i∈elem[e]} kappa[b, e] * K_e_local[e, loc, loc]

    Used for Jacobi preconditioner in batched CG.

    Args:
        kappa: (B, n_elem) per-element diffusion coefficients.
        cache: from precompute_matrix_free_cache.

    Returns:
        diag_K: (B, n_free)
    """
    K_e_local = cache['K_e_local']          # (n_elem, 3, 3)
    elem_to_free = cache['elem_to_free']     # (n_elem, 3)
    B = kappa.shape[0]
    n_free = cache['n_free']
    target_device = kappa.device
    target_dtype = kappa.dtype

    K_loc = K_e_local.to(device=target_device, dtype=target_dtype)
    mask = (elem_to_free >= 0).to(target_device)
    idx = elem_to_free.clamp(min=0).to(target_device)

    # Per-element diagonal entries: K_e_local[e, loc, loc] -> (n_elem, 3)
    K_e_diag = torch.diagonal(K_loc, dim1=1, dim2=2)  # (n_elem, 3)

    # Scale by kappa: (B, n_elem) -> (B, n_elem, 3)
    scaled = kappa.unsqueeze(-1) * K_e_diag.unsqueeze(0)  # (B, n_elem, 3)

    # Scatter-add to free DOFs
    diag_K = torch.zeros(B, n_free, device=target_device, dtype=target_dtype)
    for loc in range(3):
        idx_loc = idx[:, loc]
        valid = mask[:, loc]
        if valid.any():
            diag_K.index_add_(1, idx_loc[valid], scaled[:, valid, loc])

    # Ensure positivity
    diag_K = diag_K.clamp(min=1e-15)

    return diag_K  # (B, n_free)


def assemble_stiffness_from_cached(
    kappa_e: torch.Tensor,       # (n_elem,) or (B, n_elem)
    cache: dict,
    freeDOF_op: torch.Tensor,    # (n_free, n_nodes) sparse
) -> torch.Tensor:
    """Assemble the stiffness from a pre-computed element cache.

    K_free = freeDOF @ K_full(kappa) @ freeDOF^T

    Supports batched kappa_e of shape (B, n_elem).
    """
    K_e_local = cache['K_e_local']         # (n_elem, 3, 3)
    rows = cache['rows']
    cols = cache['cols']
    n_nodes = cache['n_nodes']
    target_device = kappa_e.device
    target_dtype = kappa_e.dtype

    if kappa_e.ndim == 2:
        B = kappa_e.shape[0]
        # Batched: scale per-element stiffness by kappa[b, e]
        K_e_local = K_e_local.to(device=target_device, dtype=target_dtype)
        K_scaled = kappa_e.unsqueeze(2).unsqueeze(3) * K_e_local.unsqueeze(0)
        # (B, n_elem, 3, 3) -> (B, n_elem*9)
        data = K_scaled.reshape(B, -1)
    else:
        K_e_local = K_e_local.to(device=target_device, dtype=target_dtype)
        data = (kappa_e.unsqueeze(1).unsqueeze(2) * K_e_local).reshape(-1)

    K_free_list = []
    if kappa_e.ndim == 2:
        for b in range(B):
            K_full = torch.sparse_coo_tensor(
                torch.stack([rows, cols]), data[b],
                size=(n_nodes, n_nodes), dtype=target_dtype, device=target_device,
            ).coalesce()
            K_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
            K_free_list.append(K_free.coalesce())
        return K_free_list
    else:
        K_full = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), data,
            size=(n_nodes, n_nodes), dtype=target_dtype, device=target_device,
        ).coalesce()
        K_free = (freeDOF_op @ K_full).coalesce() @ freeDOF_op.T
        return K_free.coalesce()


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


