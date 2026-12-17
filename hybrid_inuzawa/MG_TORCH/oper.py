"""Sparse matrix operators for multigrid: restriction, Kronecker products,
Jacobian computation, and free-DOF extraction for 2D triangular meshes.
"""

import numpy as np
import scipy as scp
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def Res(old_mesh, new_mesh):
    """Build the restriction operator from new_mesh to old_mesh."""
    ii1 = np.arange(0, len(old_mesh.node))
    ii2 = np.arange(len(old_mesh.node), len(new_mesh.node))
    ii3 = np.arange(len(old_mesh.node), len(new_mesh.node))
    ii = np.hstack((ii1, ii2, ii3))
    jj1 = np.arange(0, len(old_mesh.node))
    jj2 = old_mesh.nd4ed[:, 0] - 1
    jj3 = old_mesh.nd4ed[:, 1] - 1
    jj = np.hstack((jj1, jj2, jj3))
    jj = np.hstack((jj1, jj2, jj3))
    ss1 = np.ones(len(old_mesh.node))
    ss2 = 0.5 * np.ones(len(new_mesh.node) - len(old_mesh.node))
    ss3 = 0.5 * np.ones(len(new_mesh.node) - len(old_mesh.node))
    ss = np.hstack((ss1, ss2, ss3))
    values = torch.tensor(ss, dtype=torch.float64).to(device)
    indices = torch.stack([
        torch.tensor(ii, dtype=torch.long),
        torch.tensor(jj, dtype=torch.long),
    ]).to(device)
    R = torch.sparse_coo_tensor(
        indices=indices, values=values,
        size=(len(new_mesh.node), len(old_mesh.node)),
    )
    return R


def build_sparse_kronecker(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Build the sparse column-wise Kronecker product T = P ⊗_col Q.

    For each column k, T[:, k] = vec(Q[:, k] @ P[:, k].T), i.e.
    the outer product of columns k of P and Q, vectorized.
    """
    assert P.is_sparse and Q.is_sparse, "Inputs must be sparse tensors"
    assert P.shape == Q.shape, "P and Q must have the same shape"

    P = P.coalesce()
    Q = Q.coalesce()

    m, n = P.shape

    P_idx = P.indices()
    P_val = P.values()
    Q_idx = Q.indices()
    Q_val = Q.values()

    P_i, P_k = P_idx[0], P_idx[1]
    Q_j, Q_k = Q_idx[0], Q_idx[1]

    # Build common column mask for P and Q
    k_in_P = torch.unique(P_k)
    k_in_Q = torch.unique(Q_k)

    max_k = max(
        k_in_P.max().item() if len(k_in_P) > 0 else 0,
        k_in_Q.max().item() if len(k_in_Q) > 0 else 0,
    ) + 1

    k_mask_P = torch.zeros(max_k, dtype=torch.bool, device=P_k.device)
    k_mask_Q = torch.zeros(max_k, dtype=torch.bool, device=Q_k.device)

    if len(k_in_P) > 0:
        k_mask_P[k_in_P] = True
    if len(k_in_Q) > 0:
        k_mask_Q[k_in_Q] = True

    common_k_mask = k_mask_P & k_mask_Q
    common_k = torch.where(common_k_mask)[0]

    if len(common_k) == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=P_idx.device),
            torch.empty((0,), dtype=P_val.dtype, device=P_val.device),
            (m * m, n),
        )

    total_nnz = 0
    for k in common_k:
        k = k.item()
        p_count = (P_k == k).sum().item()
        q_count = (Q_k == k).sum().item()
        total_nnz += p_count * q_count

    T_rows = torch.empty(total_nnz, dtype=torch.long, device=P_idx.device)
    T_cols = torch.empty(total_nnz, dtype=torch.long, device=P_idx.device)
    T_vals = torch.empty(total_nnz, dtype=P_val.dtype, device=P_val.device)

    current_idx = 0

    for k in common_k:
        k = k.item()

        P_mask = (P_k == k)
        Q_mask = (Q_k == k)

        P_i_k = P_i[P_mask]
        P_v_k = P_val[P_mask]
        Q_j_k = Q_j[Q_mask]
        Q_v_k = Q_val[Q_mask]

        p_count = len(P_i_k)
        q_count = len(Q_j_k)

        if p_count == 0 or q_count == 0:
            continue

        i_expanded = P_i_k.unsqueeze(1).expand(p_count, q_count)
        j_expanded = Q_j_k.unsqueeze(0).expand(p_count, q_count)
        v_expanded = P_v_k.unsqueeze(1) * Q_v_k.unsqueeze(0)

        rows = i_expanded + m * j_expanded
        chunk_size = p_count * q_count

        T_rows[current_idx:current_idx + chunk_size] = rows.reshape(-1)
        T_cols[current_idx:current_idx + chunk_size] = k
        T_vals[current_idx:current_idx + chunk_size] = v_expanded.reshape(-1)

        current_idx += chunk_size

    T_indices = torch.stack([T_rows, T_cols], dim=0)
    T = torch.sparse_coo_tensor(T_indices, T_vals, (m * m, n))
    return T.coalesce()


def build_sparse_T_efficient(P, Q):
    """Build sparse T = P ⊗_col Q by dictionary-based index lookup."""
    m, n = P.shape

    if not P.is_sparse or not Q.is_sparse:
        raise ValueError("P and Q must be sparse tensors")

    P_indices = P.indices()
    P_values = P.values()
    Q_indices = Q.indices()
    Q_values = Q.values()

    P_dict = {}
    for idx in range(P_indices.shape[1]):
        i = P_indices[0, idx].item()
        k = P_indices[1, idx].item()
        val = P_values[idx].item()
        if k not in P_dict:
            P_dict[k] = []
        P_dict[k].append((i, val))

    Q_dict = {}
    for idx in range(Q_indices.shape[1]):
        j = Q_indices[0, idx].item()
        k = Q_indices[1, idx].item()
        val = Q_values[idx].item()
        if k not in Q_dict:
            Q_dict[k] = []
        Q_dict[k].append((j, val))

    T_rows = []
    T_cols = []
    T_vals = []

    for k in range(n):
        if k in P_dict and k in Q_dict:
            for i, p_val in P_dict[k]:
                for j, q_val in Q_dict[k]:
                    row_idx = i + m * j
                    col_idx = k
                    value = p_val * q_val
                    T_rows.append(row_idx)
                    T_cols.append(col_idx)
                    T_vals.append(value)

    T_indices = torch.tensor([T_rows, T_cols], dtype=torch.double)
    T_values = torch.tensor(T_vals, dtype=torch.double)
    T = torch.sparse_coo_tensor(T_indices, T_values, (m * m, n))
    return T


def f2p_torch(mesh, freeDOF_op):
    """Build node-to-element mapping matrices."""
    n_nodes = len(mesh.node)
    n_elements = len(mesh.elem)

    f2p_list = []
    for i in range(3):
        f2p_coo = scp.sparse.coo_matrix(
            (np.ones(n_elements), (mesh.elem[:, i] - 1, np.arange(n_elements))),
            shape=(n_nodes, n_elements),
        )
        indices_f2p = torch.tensor(np.vstack((f2p_coo.row, f2p_coo.col)))
        values_f2p = torch.tensor(f2p_coo.data)
        f2p_torch = (
            torch.sparse_coo_tensor(
                indices_f2p, values_f2p, size=f2p_coo.shape,
            )
            .to(device)
            .coalesce()
            .T
        )
        f2p_list.append(f2p_torch @ freeDOF_op.T)

    return f2p_list


def jacobian_2d_p1(mesh):
    """Compute Jacobian matrices and derived quantities for P1 triangles."""
    node = mesh.node
    elem = mesh.elem - 1

    p0 = node[elem[:, 0]]
    p1 = node[elem[:, 1]]
    p2 = node[elem[:, 2]]

    J = np.stack([p1 - p0, p2 - p0], axis=2)

    det_J = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    if np.any(np.abs(det_J) < 1e-12):
        bad_elems = np.where(np.abs(det_J) < 1e-12)[0]
        raise ValueError(
            f"Elements with near-zero Jacobian determinant: {bad_elems}"
        )

    inv_det = 1.0 / det_J
    J_inv = np.zeros_like(J)

    J_inv[:, 0, 0] = J[:, 1, 1] * inv_det
    J_inv[:, 0, 1] = -J[:, 0, 1] * inv_det
    J_inv[:, 1, 0] = -J[:, 1, 0] * inv_det
    J_inv[:, 1, 1] = J[:, 0, 0] * inv_det

    J_inv_T = np.transpose(J_inv, (0, 2, 1))
    abs_det_J = np.abs(det_J)
    J_inv_J_inv_T_abs_det_J = np.einsum(
        "eij,ejk,e->eik", J_inv, J_inv_T, abs_det_J,
    )

    results = {
        "J": J,
        "J_inv": J_inv,
        "J_inv_T": J_inv_T,
        "det_J": det_J,
        "J_inv_J_inv_T_abs_det_J": J_inv_J_inv_T_abs_det_J,
    }
    return results


def get_freeDof(mesh):
    """Return indices of free (non-Dirichlet) degrees of freedom."""
    dof = np.array([1, 0, 0])
    dim = (
        dof[0] * mesh.node.shape[0]
        + dof[1] * mesh.nd4ed.shape[0]
        + dof[2] * mesh.elem.shape[0]
    )
    Nn = mesh.node.shape[0]
    Ne = mesh.nd4ed.shape[0]
    bd_ed = np.hstack(
        (mesh.dirichlet_ed.transpose()[0], mesh.neumann_ed)
    ).astype(int)
    free_base = np.hstack((
        np.kron(Nn * np.arange(dof[0]), np.ones((1, len(bd_ed)))),
        np.kron(
            Nn * dof[0] + Ne * np.arange(dof[1]),
            np.ones((1, len(bd_ed))),
        ),
    ))
    un_freedom = free_base + np.hstack((
        np.kron(np.ones((1, dof[0])), mesh.nd4ed[bd_ed - 1, 0]),
        np.kron(np.ones((1, dof[1])), bd_ed),
    ))
    un_freedom = un_freedom.astype(int)
    result = np.setdiff1d(np.arange(dim, dtype=int) + 1, un_freedom[0]) - 1
    return torch.from_numpy(result).to(device)


def freeDOF_op(mesh):
    """Build sparse operator that extracts free DOFs from the full system."""
    dof = np.array([1, 0, 0])
    dim = (
        dof[0] * mesh.node.shape[0]
        + dof[1] * mesh.nd4ed.shape[0]
        + dof[2] * mesh.elem.shape[0]
    )
    Nn = mesh.node.shape[0]
    Ne = mesh.nd4ed.shape[0]
    bd_ed = np.hstack(
        (mesh.dirichlet_ed.transpose()[0], mesh.neumann_ed)
    ).astype(int)
    free_base = np.hstack((
        np.kron(Nn * np.arange(dof[0]), np.ones((1, len(bd_ed)))),
        np.kron(
            Nn * dof[0] + Ne * np.arange(dof[1]),
            np.ones((1, len(bd_ed))),
        ),
    ))
    un_freedom = free_base + np.hstack((
        np.kron(np.ones((1, dof[0])), mesh.nd4ed[bd_ed - 1, 0]),
        np.kron(np.ones((1, dof[1])), bd_ed),
    ))
    un_freedom = un_freedom.astype(int)
    result = np.setdiff1d(np.arange(dim, dtype=int) + 1, un_freedom[0]) - 1

    freeDof_tensor = torch.from_numpy(result).to(device)
    ii = freeDof_tensor
    jj = torch.arange(len(freeDof_tensor)).to(device)
    indices = torch.stack([jj, ii])
    values = torch.ones(len(freeDof_tensor), dtype=torch.float64).to(device)
    full2free = torch.sparse_coo_tensor(
        indices, values,
        size=(len(freeDof_tensor), mesh.node.shape[0]),
        dtype=torch.float64,
    )
    return full2free
