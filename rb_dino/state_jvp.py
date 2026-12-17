"""Analytical JVP for the state equation via CG.

State equation:  K·y + M·y³ = M·u + f_h
Linearized:     (K + 3M·(y²))·δy = M·(δu) + δf_h

Batch CG handles (N × r_U) directions simultaneously.
"""

from __future__ import annotations

import torch
import numpy as np

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from krylov.cg import CGBatch
from utils import _sparse_diag, _build_mui


def solve_state_batch(
    mg: MgTorch,
    u: torch.Tensor,      # (n_free, B)
    fh: torch.Tensor,     # (n_free, B)
    newton_max_iter: int = 15,
    cg_max_iter: int = 50,
    cg_tol: float = 1e-8,
) -> torch.Tensor:
    """Solve -Δy + y³ = u + f via Newton + CG + MG V-cycle.

    Returns y: (n_free, B).
    """
    dev = u.device; dtype = u.dtype
    B = u.shape[1]
    K_t = mg.S_free.to(dev); M_t = mg.M_free.to(dev)
    lumped = mg.lumped.to(dev)
    R_list = [R.to(dev) for R in mg.R_free_list]
    _lvl = mg.level
    mui = _build_mui(_lvl)

    def _K(x): return torch.sparse.mm(K_t, x)
    def _M(x): return torch.sparse.mm(M_t, x)

    # MG V-cycle on K
    K_lv = _galerkin_project(K_t, R_list)
    Kd = [_sparse_diag(K) for K in K_lv]
    invKc = torch.linalg.inv(K_lv[-1].to_dense().to(torch.float64))
    jac = [0.5 / Kd[j].clamp(min=1e-15) for j in range(_lvl + 1)]

    def _vcycle(r):
        ri = [r]; ei = []
        for j in range(_lvl):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ri[j] * ja.unsqueeze(1)
            for _ in range(mu - 1):
                e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei.append(e)
            ri.append(torch.sparse.mm(R_list[j].T, ri[j] - torch.sparse.mm(Kj, ei[j])))
        ei.append(invKc @ ri[-1])
        for j in reversed(range(_lvl)):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ei[j] + torch.sparse.mm(R_list[j], ei[j + 1])
            for _ in range(mu):
                e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei[j] = e
        return ei[0]

    class _Op:
        def __init__(s, z): s.zero = z
        def inner_product(s, a, b): return (a * b).sum(dim=0)
        def norm(s, a): return s.inner_product(a, a).sqrt()
        def add_vec(s, a, b): return a + b
        def vec_minus(s, a, b): return a - b
        def scalar_vec_mult(s, sc, a): return sc * a

    y = torch.zeros(mg.n_free, B, dtype=dtype, device=dev)
    for _ in range(newton_max_iter):
        y2 = y * y
        Fk = _K(y) + _M(y2 * y) - fh - _M(u)
        dy, _, _ = CGBatch(
            lambda dy: _K(dy) + 3.0 * _M(y2 * dy), -Fk,
            pre_fun=_vcycle, Op=_Op(torch.zeros_like(y)),
            tol=cg_tol, max_iter=cg_max_iter,
        ).solve()
        y = y + dy
    return y


def compute_state_jvp(
    mg: MgTorch,
    y: torch.Tensor,          # (n_free, B)  pre-computed state
    v_f: torch.Tensor,        # (n_free, N_dir)  perturbations in f
    v_u: torch.Tensor,        # (n_free, N_dir)  perturbations in u
    cg_max_iter: int = 50,
    cg_tol: float = 1e-6,
) -> torch.Tensor:
    """Compute JVP: δy = H⁻¹·M·(v_u + v_f)  where H = K + 3M(y²).

    All N_dir directions solved simultaneously via batched CG.

    Parameters
    ----------
    mg : MgTorch
    y : (n_free, B)  — reference state solutions
    v_f : (n_free, N_dir)  — perturbation directions for f
    v_u : (n_free, N_dir)  — perturbation directions for u
    cg_max_iter, cg_tol : CG parameters

    Returns
    -------
    δy : (n_free, N_dir)  — directional derivatives
    """
    dev = y.device; dtype = y.dtype
    B = y.shape[1]
    N_dir = v_f.shape[1]
    assert v_u.shape[1] == N_dir

    K_t = mg.S_free.to(dev); M_t = mg.M_free.to(dev)
    R_list = [R.to(dev) for R in mg.R_free_list]
    _lvl = mg.level
    mui = _build_mui(_lvl)

    y2 = y * y  # (n_free, B)

    rhs = torch.sparse.mm(M_t, v_u + v_f)  # (n_free, N_dir)

    # H(v) = K·v + 3·M·(y²·v); for B > 1, y² is averaged over the B states
    y2_avg = y2.mean(dim=1, keepdim=True)  # (n_free, 1) using sample-average

    def _H(v):
        Kv = torch.sparse.mm(K_t, v)
        M_y2v = torch.sparse.mm(M_t, y2_avg.expand(-1, v.shape[1]) * v)
        return Kv + 3.0 * M_y2v

    # The V-cycle on K preconditions K + 3·M·(y²_avg)
    K_lv = _galerkin_project(K_t, R_list)
    Kd = [_sparse_diag(K) for K in K_lv]
    invKc = torch.linalg.inv(K_lv[-1].to_dense().to(torch.float64))
    jac = [0.5 / Kd[j].clamp(min=1e-15) for j in range(_lvl + 1)]

    def _vcycle(r):
        ri = [r]; ei = []
        for j in range(_lvl):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ri[j] * ja.unsqueeze(1)
            for _ in range(mu - 1):
                e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei.append(e)
            ri.append(torch.sparse.mm(R_list[j].T, ri[j] - torch.sparse.mm(Kj, ei[j])))
        ei.append(invKc @ ri[-1])
        for j in reversed(range(_lvl)):
            Kj, ja, mu = K_lv[j], jac[j], mui[j]
            e = ei[j] + torch.sparse.mm(R_list[j], ei[j + 1])
            for _ in range(mu):
                e += (ri[j] - torch.sparse.mm(Kj, e)) * ja.unsqueeze(1)
            ei[j] = e
        return ei[0]

    class _Op:
        def __init__(s, z): s.zero = z
        def inner_product(s, a, b): return (a * b).sum(dim=0)
        def norm(s, a): return s.inner_product(a, a).sqrt()
        def add_vec(s, a, b): return a + b
        def vec_minus(s, a, b): return a - b
        def scalar_vec_mult(s, sc, a): return sc * a

    δy, _, _ = CGBatch(
        _H, rhs, pre_fun=_vcycle,
        Op=_Op(torch.zeros_like(rhs)),
        tol=cg_tol, max_iter=cg_max_iter,
    ).solve()
    return δy


def _galerkin_project(K, R_list):
    """Galerkin project stiffness K to all MG levels."""
    device = K.device
    K_lv = [K.coalesce().to(device)]
    for R in R_list:
        R_d = R.to(device)
        K_lv.append(
            torch.sparse.mm(torch.sparse.mm(R_d.T, K_lv[-1]), R_d).coalesce()
        )
    return K_lv


# Residual K*y + L*y**3 - load with the row-sum (lumped) mass L for the reaction;
# the state Jacobian K + 3*L*diag(y**2) is symmetric, so damped Newton uses PCG.
from scipy import sparse
from data_gen._semilinear_ncg import SemilinearFEM, scipy_sparse


class _Euclidean:
    def __init__(self, rhs):
        self.zero = torch.zeros_like(rhs)

    @staticmethod
    def inner_product(a, b):
        return (a * b).sum(dim=0)

    @staticmethod
    def norm(a):
        return torch.linalg.vector_norm(a, dim=0)

    @staticmethod
    def add_vec(a, b):
        return a + b

    @staticmethod
    def vec_minus(a, b):
        return a - b

    @staticmethod
    def scalar_vec_mult(scale, a):
        return scale * a


class LumpedReactionFEM(SemilinearFEM):
    """Use the hierarchy's row-sum mass for the reaction and its derivatives."""

    def __init__(self, hierarchy, device):
        super().__init__(scipy_sparse(hierarchy.S_free), scipy_sparse(hierarchy.M_free))
        weights = hierarchy.lumped.detach().cpu().numpy()
        if not np.all(np.isfinite(weights) & (weights > 0)):
            raise ValueError("Lumped reaction weights must be finite and positive")
        self.reaction_mass = sparse.diags(weights, format="csc")
        self.device = torch.device(device)
        self._stiffness = hierarchy.S_free.to(self.device, dtype=torch.float64).coalesce()
        self._weights = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
        self._diagonal = torch.as_tensor(
            self.stiffness.diagonal(), dtype=torch.float64, device=self.device
        )

    def solve_linearized(self, state, rhs, transpose=False):
        # The state Jacobian is symmetric, so state and adjoint use the same PCG solve.
        state = torch.as_tensor(state, dtype=torch.float64, device=self.device)
        rhs = torch.as_tensor(rhs, dtype=torch.float64, device=self.device)
        vector = rhs.ndim == 1
        if vector:
            rhs = rhs[:, None]
        reaction = 3 * self._weights * state.square()
        diagonal = (self._diagonal + reaction)[:, None]

        def matvec(x):
            return torch.sparse.mm(self._stiffness, x) + reaction[:, None] * x

        result, status, _ = CGBatch(
            matvec, rhs, _Euclidean(rhs), pre_fun=lambda x: x / diagonal,
            tol=1e-12, max_iter=4 * self.n_free,
        ).solve()
        residual = torch.linalg.vector_norm(matvec(result) - rhs, dim=0)
        scale = torch.linalg.vector_norm(rhs, dim=0)
        if status == 0 or not torch.all(residual <= 2e-12 * scale):
            raise RuntimeError("Lumped reaction PCG failed the linear residual check")
        return (result[:, 0] if vector else result).cpu().numpy()
