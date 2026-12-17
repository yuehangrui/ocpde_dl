"""Gaussian source basis for the 49-source control."""

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch


def build_source_basis(
    mg, n_sources: int = 49, sigma: float = 0.08
) -> np.ndarray:
    """Build 49 Gaussian source functions on a 7x7 grid over [0,1]^2.

    f_i(x) = 1/(sigma * sqrt(2*pi)) * exp(-|x - x_i|^2 / (2*sigma^2))

    Sources are evaluated at FEM nodes, then mass-matrix projected
    and restricted to free DOFs.

    Returns
    -------
    source_fem : (n_sources, n_free) float32
    """
    grid_size = int(np.sqrt(n_sources))  # 7
    centers_x = np.linspace(0, 1, grid_size + 2)[1:-1]  # 7 interior points
    centers_y = np.linspace(0, 1, grid_size + 2)[1:-1]
    cx, cy = np.meshgrid(centers_x, centers_y)
    centers = np.stack([cx.ravel(), cy.ravel()], axis=1)  # (49, 2)

    nodes = mg.node  # (n_nodes, 2)
    n_nodes = nodes.shape[0]
    n_free = mg.n_free

    # Build full mass matrix
    elem_0 = mg.elem - 1
    rows = torch.from_numpy(elem_0[:, :, None].repeat(3, axis=2).ravel())
    cols = torch.from_numpy(elem_0[:, None, :].repeat(3, axis=1).ravel())
    dev = mg.det_J.device
    dtype = torch.float64
    data_M = torch.outer(
        mg.det_J.to(dev) / 2.0, mg.Me_ini.to(dev).reshape(-1)
    ).reshape(-1)
    M_full = torch.sparse_coo_tensor(
        torch.stack([rows.to(dev), cols.to(dev)]), data_M,
        size=(n_nodes, n_nodes), dtype=dtype, device=dev,
    ).coalesce()

    free_op = mg.freeDOF_op.cpu().to_dense().numpy()
    M_full_np = M_full.cpu().to_dense().numpy()
    norm_factor = 1.0 / (sigma * np.sqrt(2.0 * np.pi))

    source_fem = np.zeros((n_sources, n_free), dtype=np.float32)
    for i in range(n_sources):
        dx = nodes[:, 0] - centers[i, 0]
        dy = nodes[:, 1] - centers[i, 1]
        f_nodal = norm_factor * np.exp(-(dx ** 2 + dy ** 2) / (2.0 * sigma ** 2))
        fh = M_full_np @ f_nodal
        source_fem[i] = (free_op @ fh).astype(np.float32)

    return source_fem
