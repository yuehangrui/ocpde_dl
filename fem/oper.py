"""Sparse matrix operators for multigrid: restriction, Jacobian computation,
and free-DOF extraction for 2D triangular meshes.
"""

import numpy as np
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
