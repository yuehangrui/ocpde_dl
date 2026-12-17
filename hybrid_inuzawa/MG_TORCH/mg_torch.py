"""Multigrid hierarchy construction for 2D triangular meshes."""

import torch
import numpy as np

from .mesh import refine_mesh_tri
from .oper import (
    Res,
    build_sparse_T_efficient,
    jacobian_2d_p1,
    freeDOF_op,
    f2p_torch,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MgTorch:
    """Build and store a multigrid hierarchy from an initial triangular mesh."""

    def __init__(self, mesh_ini, refinement_n):
        mesh_now, mesh_old = refine_mesh_tri(mesh_ini)
        R_free_list_aux = []
        freeDOF_now_op = freeDOF_op(mesh_now)
        freeDOF_list = [freeDOF_now_op]

        if refinement_n - 1 > 0:
            for i in range(refinement_n - 1):
                mesh_tuple = refine_mesh_tri(mesh_now)
                assert mesh_tuple is not None, (
                    "Mesh refinement failed. "
                    "Ensure the input mesh is a simplicial triangulation."
                )
                mesh_now, mesh_old = mesh_tuple
                freeDOF_c_op = freeDOF_now_op
                freeDOF_now_op = freeDOF_op(mesh_now)
                freeDOF_list.append(freeDOF_now_op)
                R = Res(mesh_old, mesh_now)
                R_free = (freeDOF_now_op @ R) @ freeDOF_c_op.T
                R_free_list_aux.append(R_free)

        self.R_free_list = []
        mu0 = 3
        smoothing_ratio = 1
        self.mui = [mu0]
        n_grid = len(R_free_list_aux)
        for i in range(n_grid):
            current_matrix = R_free_list_aux[n_grid - 1 - i]
            self.R_free_list.append(current_matrix)
            self.mui.append(self.mui[i] * smoothing_ratio)
            if current_matrix.shape[1] < 100:
                break

        freeDOF = freeDOF_now_op
        self.n_free = freeDOF.shape[0]
        self.level = len(self.R_free_list)
        self.node = mesh_now.node
        self.elem = mesh_now.elem

        J = jacobian_2d_p1(mesh_now)
        self.det_J = torch.from_numpy(J["det_J"]).to(device)
        self.J_inv_J_inv_T_abs_det_J = torch.from_numpy(
            J["J_inv_J_inv_T_abs_det_J"]
        ).to(device)
        self.J_inv = torch.from_numpy(J["J_inv"]).to(device)
        self.Ge_ini = torch.tensor(
            [[-1, 1, 0], [-1, 0, 1]], dtype=torch.float64
        ).to(device)
        self.Me_ini = torch.tensor(
            [[2, 1, 1], [1, 2, 1], [1, 1, 2]], dtype=torch.float64
        ).to(device) / 12.0

        S, M = self._get_stiffness(self.Ge_ini, self.Me_ini)
        self.S_free = (
            (freeDOF_now_op @ S).coalesce() @ freeDOF_now_op.T
        ).coalesce()
        self.M_free = (
            (freeDOF_now_op @ M).coalesce() @ freeDOF_now_op.T
        ).coalesce()
        self.lumped = self.M_free.sum(dim=1).to_dense().flatten()
        self.freeDOF_op = freeDOF_now_op

        # j2e chain: fine-to-element index mapping
        self.f2p_list = f2p_torch(mesh_now, freeDOF_now_op)
        self.j2e = [self.f2p_list]
        for j in range(len(self.R_free_list)):
            j2e_k = []
            for k in range(3):
                j2e_k.append(self.j2e[j][k] @ self.R_free_list[j])
            self.j2e.append(j2e_k)

        # K2c coarsening tensors
        self.K2c = []
        for d1 in range(3):
            k2c_d = []
            for d2 in range(3):
                k2c_d.append(
                    build_sparse_T_efficient(
                        (self.j2e[-1][d1]).T.coalesce(),
                        (self.j2e[-1][d2]).T.coalesce(),
                    )
                    .T.to(device)
                )
            self.K2c.append(k2c_d)

        self.get_smoother = []
        for k in range(self.level):
            get_smoother_k = []
            for d1 in range(3):
                get_smoother_k_i = []
                for d2 in range(3):
                    get_smoother_k_i.append(
                        (self.j2e[k][d1]).multiply(self.j2e[k][d2]) * 2
                    )
                get_smoother_k.append(get_smoother_k_i)
            self.get_smoother.append(get_smoother_k)

    def _get_stiffness(self, Ge, Me):
        """Assemble node-level sparse stiffness and mass matrices."""
        elem = self.elem - 1
        rows = torch.from_numpy(
            elem[:, :, np.newaxis].repeat(3, axis=2).ravel()
        )
        cols = torch.from_numpy(
            elem[:, np.newaxis, :].repeat(3, axis=1).ravel()
        )
        indices = torch.stack([rows, cols]).to(device)

        data = (
            (Ge.T @ self.J_inv_J_inv_T_abs_det_J.to(device) @ Ge).reshape(-1) / 2
        )
        data_M = torch.outer(
            self.det_J.to(device) / 2, Me.reshape(-1)
        ).reshape(-1)

        K = torch.sparse_coo_tensor(
            indices, data,
            size=(self.node.shape[0], self.node.shape[0]),
            dtype=torch.float64,
        )
        M = torch.sparse_coo_tensor(
            indices, data_M,
            size=(self.node.shape[0], self.node.shape[0]),
            dtype=torch.float64,
        )
        return K.coalesce().to(device), M.coalesce().to(device)
