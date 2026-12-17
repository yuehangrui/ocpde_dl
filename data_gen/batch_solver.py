"""GPU-batched reference Uzawa solver for OCP data generation.

Problem:
    min  ½||y - yd||_M² + α/2 ||u||_M²
    s.t. K y = M (u + f),   a ≤ u(x) ≤ b
with f and yd given as nodal values at the free DOFs.

Algorithm: Inexact Uzawa with double V-cycle, n_iter steps, batched over the
sample dimension.
"""

from __future__ import annotations

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from fem.assembly import galerkin_project
from utils import _sparse_diag, _build_mui

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BatchedReferenceUzawa:
    """GPU-batched Inexact Uzawa for generating reference OCP solutions.

    Parameters
    ----------
    mg : MgTorch
        Pre-built multigrid hierarchy.
    alpha : float
        Regularization parameter.
    omega : float
        Smoother damping (default 0.5).
    """

    def __init__(self, mg, alpha=1e-3, omega=0.5):
        self.alpha = alpha
        self.omega = omega

        dev = _device
        dtype = torch.float64

        self.M_cons = mg.M_free.to(dev)
        self.K = mg.S_free.to(dev)
        self.lumped = mg.lumped.to(dev)
        self.R_list = [R.to(dev) for R in mg.R_free_list]
        self.level = mg.level
        self.n_free = mg.n_free
        self.inv_w = 1.0 / self.lumped
        self.mui = _build_mui(self.level)

        # Fixed preconditioner P = K + (1/√α)·diag(lumped)
        inv_sqrt = 1.0 / (alpha ** 0.5)
        n_fine = self.lumped.shape[0]
        idx = torch.arange(n_fine, device=dev)
        lumped_sp = torch.sparse_coo_tensor(
            torch.stack([idx, idx]), self.lumped,
            (n_fine, n_fine), dtype=dtype, device=dev,
        ).coalesce()
        P_fine = (self.K + inv_sqrt * lumped_sp).coalesce()
        self._P_lv = galerkin_project(P_fine, self.R_list)
        self._P_diag = [_sparse_diag(P) for P in self._P_lv]
        Pc_dense = self._P_lv[-1].to_dense()
        self._invPc = torch.linalg.inv(Pc_dense.to(dtype))

        # Jacobi smoothers per level: ω / diag(P_j)
        self._jacobi_lv = [
            omega / (self._P_diag[j] + 1e-15)
            for j in range(self.level + 1)
        ]

    def _V_fun(self, r):
        """V-cycle on P = K + (1/√α)·diag(lumped).

        Parameters
        ----------
        r : (n_free, B) — residual, batched over B samples.

        Returns
        -------
        e : (n_free, B) — correction.
        """
        n_lv = self.level
        ri = [r]
        ei = []

        # Downward sweep
        for j in range(n_lv):
            P_j = self._P_lv[j]
            jac = self._jacobi_lv[j]
            mu = self.mui[j]

            e = ri[j] * jac.unsqueeze(1)          # (n_free, B)
            for _ in range(mu - 1):
                Ap = torch.sparse.mm(P_j, e)
                e = e + (ri[j] - Ap) * jac.unsqueeze(1)
            ei.append(e)
            res = ri[j] - torch.sparse.mm(P_j, ei[j])
            # Restrict: R_j^T @ res,  R_j: (n_fine, n_coarse)
            ri.append(torch.sparse.mm(self.R_list[j].T, res))

        # Coarse solve
        ei.append(torch.mm(self._invPc, ri[-1]))

        # Upward sweep
        for idx_rev in reversed(range(n_lv)):
            P_j = self._P_lv[idx_rev]
            jac = self._jacobi_lv[idx_rev]
            mu = self.mui[idx_rev]

            # Prolongate: R_j @ ei[idx_rev+1]
            e = ei[idx_rev] + torch.sparse.mm(self.R_list[idx_rev], ei[idx_rev + 1])
            for _ in range(mu):
                Ap = torch.sparse.mm(P_j, e)
                e = e + (ri[idx_rev] - Ap) * jac.unsqueeze(1)
            ei[idx_rev] = e

        return ei[0]

    def _u_solver(self, u, r, a, b):
        """Projected Jacobi for control: u ← clip(u - (u+r)*M * inv_w, a, b)."""
        return torch.clamp(
            u - (torch.sparse.mm(self.M_cons, u.T).T +
                 torch.sparse.mm(self.M_cons, r.T).T) * self.inv_w,
            min=a, max=b,
        )

    def _y_solver(self, y, p, yd):
        """Single Jacobi step for state."""
        My = torch.sparse.mm(self.M_cons, y.T).T
        Mp = torch.sparse.mm(self.M_cons, p.T).T
        Myd = torch.sparse.mm(self.M_cons, yd.T).T
        Kt_p = torch.sparse.mm(self.K.T, p.T).T
        return y - (My - Kt_p - Myd) * self.inv_w

    @torch.no_grad()
    def solve(self, f, yd, a, b, n_iter=100, stepsize=2.0,
              verbose=True):
        """Solve OCP for all samples simultaneously.

        Parameters
        ----------
        f, yd : (B, n_free) float64 on GPU
            Source term and desired state.
        a, b : (B, n_free) or scalar
            Control bounds. If scalar, broadcast to all DOFs.
        n_iter : int
            Number of Uzawa iterations.
        stepsize : float
            Dual step size.
        verbose : bool

        Returns
        -------
        u, y, p : (B, n_free) float64 on GPU
        grad_rel : (B,) float64 on CPU — KKT gradient norm on the inactive set
        """
        B = f.shape[0]
        n_free = self.n_free
        dev = f.device
        dtype = f.dtype
        alpha = self.alpha

        if isinstance(a, (int, float)):
            a = torch.full((B, n_free), float(a), dtype=dtype, device=dev)
        if isinstance(b, (int, float)):
            b = torch.full((B, n_free), float(b), dtype=dtype, device=dev)

        u = torch.zeros(B, n_free, dtype=dtype, device=dev)
        y = torch.zeros(B, n_free, dtype=dtype, device=dev)
        p = torch.zeros(B, n_free, dtype=dtype, device=dev)

        ss = torch.tensor(stepsize, dtype=dtype, device=dev)

        if verbose:
            t0 = time.perf_counter()

        for k in range(n_iter):
            # u-update: 5 projected Jacobi sweeps
            for _ in range(5):
                u = self._u_solver(u, p / alpha, a, b)

            # y-update
            y = self._y_solver(y, p, yd)

            # p-update with double V-cycle
            # All vectors are (B, n_free) row vectors
            Mu = torch.sparse.mm(self.M_cons, u.T).T        # (B, n_free)
            Mf = torch.sparse.mm(self.M_cons, f.T).T        # (B, n_free)
            Ky = torch.sparse.mm(self.K, y.T).T             # (B, n_free)

            # Convert to column vectors (n_free, B) for V-cycle
            kr = (Mu + Mf - Ky).T                            # (n_free, B)
            kr = self._V_fun(kr)  # first V-cycle: (n_free, B)
            kr = torch.sparse.mm(self.M_cons, kr)
            kr = self._V_fun(kr)  # second V-cycle: (n_free, B)
            # Back to row vectors
            p = p + ss * kr.T

        # Final u projection
        for _ in range(5):
            u = self._u_solver(u, p / alpha, a, b)

        # KKT gradient residual
        g = alpha * u + p
        active = (u <= a + 1e-12) | (u >= b - 1e-12)
        g_clamped = torch.where(active, torch.zeros_like(g), g)
        grad_rel = g_clamped.norm(dim=1).cpu().numpy()

        if verbose:
            dt = time.perf_counter() - t0
            good = (grad_rel < 1e-2).sum()
            rate = B / dt
            print(f"  Batched solve: {B} samples × {n_iter} iters in {dt:.1f}s "
                  f"({rate:.1f} samp/s)")
            print(f"  KKT: {good}/{B} good, median grad_rel={np.median(grad_rel):.2e}")

        return u, y, p, grad_rel


def build_solver_from_mg(mg, alpha=1e-3, omega=0.5):
    """Create a BatchedReferenceUzawa from an MgTorch instance."""
    return BatchedReferenceUzawa(mg, alpha=alpha, omega=omega)
