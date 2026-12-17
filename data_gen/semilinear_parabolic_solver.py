"""GPU-batched reference solvers for the semilinear parabolic problem

    min  Σ_j dt·[ ½||y_j - yd_j||_M² + α/2 ||u_j||_M² + (e_z)_j^T M u_j ]
    s.t. ∂t y - Δy + R(y) = u + f,  y|∂Ω = 0,  y(0) = 0,  ua ≤ u ≤ ub,

with the Nemytskii operator R(y) = (y-c₁)(y-c₂)(y-c₃) (default
(c₁,c₂,c₃) = (0, 0.25, -1), i.e. R(y) = y(y-0.25)(y+1)).

P1 finite elements in space (mass M, stiffness K on the free DOFs) and
backward Euler in time with the rectangle rule. The Nemytskii term uses the
lumped-mass product approximation ∫ R(y) φ_i ≈ (m_L)_i R(y_i) with m_L = M𝟙
the lumped mass vector, so the state equation reads

    A y_j + dt·m_L ⊙ R(y_j) = M y_{j-1} + dt·M v_j,   A := M + dt·K,   (S)

for j = 1..mT with v = u + f. Lumping makes the Newton Jacobian

    B_j := A + dt·diag(m_L ⊙ R'(y_j))

symmetric (and positive definite: R' ≥ -7/16 while A ⪰ M): the Newton systems
are solved by CG preconditioned with the dense Cholesky factor of A, and the
discrete adjoint is exactly the transpose sweep

    B_j z_j = M z_{j+1} + dt·M p_j,  j = mT..1,  z_{mT+1} = 0,          (A)

i.e. the discretization of -∂t z - Δz + R'(y) z = p, z(T) = 0. With (A) the
identity ⟨S'(u)v, p⟩ = ⟨v, (S'(u))*p⟩ holds to solver precision on the
discrete level (see ``check_adjoint_identity``), as the primal-dual method
requires.

All sweeps are batched over problem instances on the GPU; fields are
(B, mT, n_free) float64 with the time slices t_1..t_mT (t_0 carries the
initial state, which is a datum and not part of the unknowns).
"""

from __future__ import annotations

import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BatchedSemilinearParabolic:
    """Batched state/adjoint/tangent solvers for the semilinear problem.

    Parameters
    ----------
    mg : MgTorch
        FEM hierarchy on Ω (only the finest-level M_free / S_free / lumped
        are used).
    mT : int
        Number of backward-Euler steps on [0, T].
    T : float
        Final time.
    roots : tuple of float
        Roots (c₁, c₂, c₃) of the cubic Nemytskii operator.
    alpha, ua, ub : float
        OCP parameters, used only by ``reduced_pg_solve``.
    newton_tol, newton_iter, cg_tol, cg_iter : solver tolerances.
    """

    def __init__(self, mg, mT=32, T=1.0, roots=(0.0, 0.25, -1.0),
                 alpha=1e-3, ua=-1.0, ub=1.0, device=None,
                 newton_tol=1e-11, newton_iter=25,
                 cg_tol=1e-12, cg_iter=200):
        self.mT = int(mT)
        self.T = float(T)
        self.dt = T / mT
        self.roots = tuple(float(r) for r in roots)
        self.alpha = float(alpha)
        self.ua, self.ub = ua, ub
        self.newton_tol, self.newton_iter = newton_tol, newton_iter
        self.cg_tol, self.cg_iter = cg_tol, cg_iter

        dev = torch.device(device) if device is not None else _device
        self.device, self.dtype = dev, torch.float64

        self.M = mg.M_free.to(dev)
        self.K = mg.S_free.to(dev)
        self.mL = mg.lumped.to(dev).to(self.dtype)
        self.n_free = mg.n_free

        A = (self.M + self.dt * self.K).coalesce().to_dense()
        self._cholA = torch.linalg.cholesky(A)

    def R(self, y):
        c1, c2, c3 = self.roots
        return (y - c1) * (y - c2) * (y - c3)

    def Rp(self, y):
        c1, c2, c3 = self.roots
        return ((y - c1) * (y - c2) + (y - c2) * (y - c3)
                + (y - c3) * (y - c1))

    # Spatial fields are (B, n_free).
    def _Mmul(self, v):
        return torch.sparse.mm(self.M, v.T).T

    def _Amul(self, v):
        return torch.sparse.mm(self.M, v.T).T + self.dt * torch.sparse.mm(self.K, v.T).T

    def _solveA(self, rhs):
        return torch.cholesky_solve(rhs.T, self._cholA).T

    def _solveB(self, rhs, d):
        """PCG for (A + diag(d)) x = rhs, preconditioned by A.

        rhs, d : (B, n_free); d = dt·m_L⊙R'(y) ≥ -dt·(7/16)·m_L, so the
        system matrix is SPD.
        """
        x = self._solveA(rhs)
        r = rhs - (self._Amul(x) + d * x)
        nrm0 = rhs.norm(dim=1, keepdim=True).clamp(min=1e-300)
        z = self._solveA(r)
        p = z.clone()
        rz = (r * z).sum(dim=1, keepdim=True)
        for _ in range(self.cg_iter):
            if float((r.norm(dim=1, keepdim=True) / nrm0).max()) < self.cg_tol:
                break
            Ap = self._Amul(p) + d * p
            a = rz / (p * Ap).sum(dim=1, keepdim=True).clamp(min=1e-300)
            x = x + a * p
            r = r - a * Ap
            z = self._solveA(r)
            rz_new = (r * z).sum(dim=1, keepdim=True)
            p = z + (rz_new / rz.clamp(min=1e-300)) * p
            rz = rz_new
        return x

    def _newton_step(self, rhs, y_init):
        """Solve A y + dt·m_L⊙R(y) = rhs by damped Newton (batched)."""
        y = y_init
        nrm0 = rhs.norm(dim=1, keepdim=True).clamp(min=1e-300)
        F = self._Amul(y) + self.dt * self.mL * self.R(y) - rhs
        for _ in range(self.newton_iter):
            res = F.norm(dim=1, keepdim=True) / nrm0
            if float(res.max()) < self.newton_tol:
                break
            d = self.dt * self.mL * self.Rp(y)
            dy = self._solveB(-F, d)
            # Backtracking on ||F||: the Jacobian is SPD, so the Newton
            # direction decreases ||F||². Accepted samples keep their step.
            nrmF = F.norm(dim=1, keepdim=True)
            step = torch.ones_like(res)
            for _ls in range(10):
                y_try = y + step * dy
                F_try = (self._Amul(y_try) + self.dt * self.mL * self.R(y_try)
                         - rhs)
                bad = F_try.norm(dim=1, keepdim=True) > nrmF
                if not bool(bad.any()):
                    break
                step = torch.where(bad, 0.5 * step, step)
            y, F = y_try, F_try
        return y, float((F.norm(dim=1) / nrm0.squeeze(1)).max())

    @torch.no_grad()
    def state_solve(self, v, y0=None):
        """Nonlinear forward sweep (S); v : (B, mT, n_free) -> (B, mT, n_free)."""
        B = v.shape[0]
        y = torch.empty(B, self.mT, self.n_free, dtype=self.dtype,
                        device=self.device)
        y_prev = (torch.zeros(B, self.n_free, dtype=self.dtype,
                              device=self.device) if y0 is None else
                  (y0.expand(B, self.n_free) if y0.ndim == 1 else y0))
        self.last_newton_res = 0.0
        for j in range(self.mT):
            rhs = self._Mmul(y_prev + self.dt * v[:, j])
            y_prev, res = self._newton_step(rhs, y_prev.clone())
            self.last_newton_res = max(self.last_newton_res, res)
            y[:, j] = y_prev
        return y

    @torch.no_grad()
    def tangent_solve(self, y, v):
        """Linearized forward sweep S'(u)v at the state y (B, mT, n_free)."""
        B = v.shape[0]
        w = torch.empty_like(v)
        w_prev = torch.zeros(B, self.n_free, dtype=self.dtype,
                             device=self.device)
        for j in range(self.mT):
            rhs = self._Mmul(w_prev + self.dt * v[:, j])
            w_prev = self._solveB(rhs, self.dt * self.mL * self.Rp(y[:, j]))
            w[:, j] = w_prev
        return w

    @torch.no_grad()
    def adjoint_solve(self, y, p):
        """Backward sweep (S'(u))*p at the state y; both (B, mT, n_free)."""
        B = p.shape[0]
        z = torch.empty_like(p)
        z_next = torch.zeros(B, self.n_free, dtype=self.dtype,
                             device=self.device)
        for j in reversed(range(self.mT)):
            rhs = self._Mmul(z_next + self.dt * p[:, j])
            z_next = self._solveB(rhs, self.dt * self.mL * self.Rp(y[:, j]))
            z[:, j] = z_next
        return z

    @torch.no_grad()
    def adjoint_at_t0(self, y0, z1, p0):
        """One more backward step to t = 0 (fills the t = 0 grid slice only)."""
        rhs = self._Mmul(z1 + self.dt * p0)
        return self._solveB(rhs, self.dt * self.mL * self.Rp(y0))

    def l2(self, v):
        """Discrete L²(0,T;L²(Ω)) norm of (B, mT, n_free) fields."""
        Mv = self._Mmul(v.reshape(-1, self.n_free)).reshape_as(v)
        return torch.sqrt((v * Mv).sum(dim=(1, 2)) * self.dt)

    def inner(self, a, b):
        Mb = self._Mmul(b.reshape(-1, self.n_free)).reshape_as(b)
        return (a * Mb).sum(dim=(1, 2)) * self.dt

    @torch.no_grad()
    def estimate_S_norm_sq(self, y, n_iter=40, seed=0):
        """||S'(u)||² at the state y by power iteration (M-weighted)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(1, self.mT, self.n_free, dtype=self.dtype,
                        generator=g).to(self.device)
        y1 = y[:1] if y.shape[0] > 1 else y
        lam = 0.0
        for _ in range(n_iter):
            v = v / self.l2(v).clamp(min=1e-300).reshape(-1, 1, 1)
            w = self.adjoint_solve(y1, self.tangent_solve(y1, v))
            lam = float(self.inner(v, w))
            v = w
        return lam

    @torch.no_grad()
    def check_adjoint_identity(self, y, seed=0):
        """Return the relative violation of ⟨S'v, p⟩ = ⟨v, (S')*p⟩."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        shape = (y.shape[0], self.mT, self.n_free)
        v = torch.randn(shape, dtype=self.dtype, generator=g).to(self.device)
        p = torch.randn(shape, dtype=self.dtype, generator=g).to(self.device)
        lhs = self.inner(self.tangent_solve(y, v), p)
        rhs = self.inner(v, self.adjoint_solve(y, p))
        return float(((lhs - rhs).abs() / lhs.abs().clamp(min=1e-300)).max())

    def _project(self, u):
        if self.ua is None and self.ub is None:
            return u
        return torch.clamp(u, min=self.ua, max=self.ub)

    @torch.no_grad()
    def objective(self, u, y, yd, ez=None):
        """J(u) = ½||y-yd||² + α/2||u||² + ⟨e_z, u⟩ (discrete L²(Ω_T))."""
        val = 0.5 * self.l2(y - yd) ** 2 + 0.5 * self.alpha * self.l2(u) ** 2
        if ez is not None:
            val = val + self.inner(ez, u)
        return val

    @torch.no_grad()
    def reduced_pg_solve(self, f, yd, ez=None, y0=None, n_iter=200,
                         step=None, verbose=True):
        """Solve min_u J(u) by projected gradient.

        The reduced problem is nonconvex; PG converges to a stationary
        point. The reduced gradient is ∇J(u) = αu + e_z + (S'(u))*(y - yd),
        so the returned KKT residual is
        ||u - P(u - ∇J(u))|| / max(||u||, 1).
        """
        B = f.shape[0]
        u = torch.zeros_like(f)
        y = self.state_solve(u + f, y0)
        if step is None:
            step = 1.0 / (self.alpha + self.estimate_S_norm_sq(y))
        t0 = time.perf_counter()
        for _ in range(n_iter):
            z = self.adjoint_solve(y, y - yd)
            grad = self.alpha * u + z + (0.0 if ez is None else ez)
            u = self._project(u - step * grad)
            y = self.state_solve(u + f, y0)
        z = self.adjoint_solve(y, y - yd)
        grad = self.alpha * u + z + (0.0 if ez is None else ez)
        kkt = (self.l2(u - self._project(u - grad))
               / self.l2(u).clamp(min=1.0)).cpu().numpy()
        if verbose:
            print(f"  reduced PG: {B} samples × {n_iter} iters in "
                  f"{time.perf_counter()-t0:.1f}s, step={step:.3e}, "
                  f"KKT residual median {np.median(kkt):.2e}, "
                  f"max {kkt.max():.2e}")
        return u, y, z, kkt
