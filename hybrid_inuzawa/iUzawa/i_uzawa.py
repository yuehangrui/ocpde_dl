"""Classical iUzawa solver with fixed parameters.

Fixed parameters:
  Se=I, ce1=1, ce2=0  →  operator A = K + M/√α
  stepsize = 1.0       →  unit dual relaxation
  omega = 0.5
  mui = [3, 6, 12, …]  →  smoothing steps per level
"""

import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

class IterativeUzawa:
    def __init__(self, MG, alpha):
        device = MG["M_free"].device
        self.alpha = alpha.detach().to(device).clone()
        self.M_cons = MG['M_free']
        self.K = MG['S_free']
        self.lumped = MG['lumped']
        self.R_list = MG['R_free_list']
        self.level = len(self.R_list)
        self._mg_data = MG

        self.mui = [3]
        for k in range(1, self.level + 1):
            self.mui.append(min(self.mui[-1] * 2, 12))

        inv_sqrt = 1.0 / torch.sqrt(self.alpha)
        self.ce1 = torch.tensor(1.0, dtype=torch.float64, device=device)
        self.ce2 = torch.tensor(0.0, dtype=torch.float64, device=device)
        self._ce1_is = self.ce1 * inv_sqrt
        self._ce2_is = self.ce2 * inv_sqrt

        self.stepsize = torch.full((6, 1), 1.0, dtype=torch.float64, device=device)
        self.omega = torch.tensor(0.5, dtype=torch.float64, device=device)

        # Inverse lumped mass (Jacobi weight for u,y updates)
        self.inv_w = 1.0 / self.lumped

        # Galerkin hierarchy of A = K + ce1/√α * M
        A_fine = self.K + self._ce1_is * self.M_cons
        A_now = A_fine.coalesce()
        self.A_lv = [A_now]
        for R in self.R_list:
            A_now = (R.T @ (A_now @ R)).coalesce()
            self.A_lv.append(A_now)

        # Diag(A) at each level
        self._A_diag = []
        for A_mat in self.A_lv:
            indices = A_mat.indices()
            values = A_mat.values()
            n = A_mat.shape[0]
            d = torch.zeros(n, dtype=values.dtype, device=values.device)
            mask = indices[0] == indices[1]
            if mask.sum() > 0:
                d.scatter_(0, indices[0][mask], values[mask])
            self._A_diag.append(d)

        # Jacobi smoother: omega / diag(A) at each level
        self._smoother = []
        for j in range(self.level + 1):
            self._smoother.append(self.omega / (self._A_diag[j] + 1e-15))

        # Coarse direct solver
        self._invAc = torch.linalg.inv(self.A_lv[-1].to_dense().to(torch.float64))


    # V-cycle on the fixed A_lv and smoother
    def V_fun(self, r):
        n_lv = self.level
        ri = [r]
        ei = []

        for j in range(n_lv):
            jac = self._smoother[j]
            mu = self.mui[j]

            e = ri[j] * jac
            for _ in range(mu - 1):
                e += (ri[j] - e @ self.A_lv[j]) * jac
            ei.append(e)
            ri.append((ri[j] - ei[j] @ self.A_lv[j]) @ self.R_list[j])

        ei.append(ri[-1] @ self._invAc)

        for idx in reversed(range(n_lv)):
            jac = self._smoother[idx]
            mu = self.mui[idx]

            e = ei[idx] + ei[idx + 1] @ self.R_list[idx].T
            for _ in range(mu):
                e += (ri[idx] - e @ self.A_lv[idx]) * jac
            ei[idx] = e

        return ei[0]

    # u-solver: projected Jacobi
    def u_solver(self, u, r, a, b, n_iter=1):
        for _ in range(n_iter):
            u = torch.clamp(u - ((u + r) @ self.M_cons) * self.inv_w, min=a, max=b)
        return u

    # y-solver: Jacobi
    def y_solver(self, y, p, yd, n_iter=1):
        for _ in range(n_iter):
            y = y - (y @ self.M_cons - p @ self.K - yd @ self.M_cons) * self.inv_w
        return y

    # One Uzawa iteration
    def single_layer(self, u, y, p, yd, f, a, b, i):
        if i >= len(self.stepsize):
            i = len(self.stepsize) - 1

        u = self.u_solver(u, p / self.alpha, a, b)
        y = self.y_solver(y, p, yd)

        # Residual + double V-cycle
        kr = (u + f) @ self.M_cons - y @ self.K
        kr = self.V_fun(kr)
        kr = kr @ self.M_cons
        kr = self.V_fun(kr)
        p = p + self.stepsize[i] * kr
        return u, y, p

    def forward(self, yd, f, a, b, n_iter=6):
        u = torch.zeros_like(f)
        y = torch.zeros_like(f)
        p = torch.zeros_like(f)

        for i in range(n_iter):
            u, y, p = self.single_layer(u, y, p, yd, f, a, b, i)

        # Rebuild u from p^kmax so the last dual relaxation affects u and its gradient
        u = self.u_solver(u, p / self.alpha, a, b)
        return u

    def __call__(self, yd, f, a, b, n_iter=6):
        return self.forward(yd, f, a, b, n_iter)
