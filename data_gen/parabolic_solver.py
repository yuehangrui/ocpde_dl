"""GPU-batched reference solver for parabolic control-constrained OCP:

    min  Σ_j dt·[ ½||y_j - yd_j||_M² + α/2 ||u_j||_M² ]
    s.t. (M + dt·K) y_j = M y_{j-1} + dt·M (u_j + f_j),   j = 1..mT,
         y_0 given,   ua ≤ u_j(x) ≤ ub   (either bound may be None)

i.e. backward-Euler discretization of  ∂t y - Δy = u + f,  y|∂Ω = 0,
y(0) = y_0  with the rectangle rule in time. The discrete adjoint is

    (M + dt·K) p_j = M p_{j+1} + dt·M (y_j - yd_j),   j = mT..1,  p_{mT+1} = 0,

and the reduced gradient in the M-inner product is  α u_j + p_j.

The iteration is projected gradient with step 1/L, L = α + ||S_h||² the
Lipschitz constant of the reduced gradient (||S_h|| by power iteration). All
samples are processed simultaneously on GPU with a dense Cholesky factorization
of (M + dt·K).
"""

from __future__ import annotations

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BatchedParabolicPG:
    """GPU-batched projected gradient for the parabolic constrained OCP.

    Parameters
    ----------
    mg : MgTorch
        FEM hierarchy on the spatial domain (only the finest-level M_free /
        S_free matrices are used).
    alpha : float
        Regularization parameter.
    mT : int
        Number of backward-Euler steps on [0, T].
    T : float
        Final time.
    ua, ub : float or None
        Constant control bounds; None means unbounded on that side.
    """

    def __init__(self, mg, alpha=0.05, mT=32, T=1.0, ua=None, ub=None):
        self.alpha = alpha
        self.mT = mT
        self.dt = T / mT
        self.ua = ua
        self.ub = ub

        dev = _device
        dtype = torch.float64
        self.device = dev
        self.dtype = dtype

        self.M = mg.M_free.to(dev)
        self.K = mg.S_free.to(dev)
        self.n_free = mg.n_free

        A = (self.M + self.dt * self.K).coalesce().to_dense()
        self._cholA = torch.linalg.cholesky(A)

        # L = α + ||S_h||², ||S_h||² = λ_max(S_h* S_h) by power iteration.
        self._lip = alpha + self._estimate_S_norm_sq()

    # All fields are (B, mT, n_free) float64.
    def _solveA(self, rhs):
        """(M + dt K)⁻¹ rhs for rhs of shape (B, n_free)."""
        return torch.cholesky_solve(rhs.T, self._cholA).T

    def _Mmul(self, v):
        """M v for v of shape (B, n_free)."""
        return torch.sparse.mm(self.M, v.T).T

    def _state(self, u, f, y0):
        """Forward sweep: y_j from (M + dt K) y_j = M(y_{j-1}) + dt M(u_j + f_j).

        u, f : (B, mT, n_free);  y0 : (n_free,) or (B, n_free).
        Returns y : (B, mT, n_free).
        """
        B = u.shape[0]
        y = torch.empty(B, self.mT, self.n_free, dtype=self.dtype, device=self.device)
        y_prev = y0.expand(B, self.n_free) if y0.ndim == 1 else y0
        for j in range(self.mT):
            rhs = self._Mmul(y_prev + self.dt * (u[:, j] + f[:, j]))
            y_prev = self._solveA(rhs)
            y[:, j] = y_prev
        return y

    def _adjoint(self, y, yd):
        """Backward sweep: p_j from (M + dt K) p_j = M p_{j+1} + dt M(y_j - yd_j).

        Returns p : (B, mT, n_free) for j = 1..mT (index 0 ↔ t_1).
        """
        B = y.shape[0]
        p = torch.empty(B, self.mT, self.n_free, dtype=self.dtype, device=self.device)
        p_next = torch.zeros(B, self.n_free, dtype=self.dtype, device=self.device)
        for j in reversed(range(self.mT)):
            rhs = self._Mmul(p_next + self.dt * (y[:, j] - yd[:, j]))
            p_next = self._solveA(rhs)
            p[:, j] = p_next
        return p

    def adjoint_at_t0(self, p, y0, yd0):
        """Extend the adjoint recursion one step to t = 0:
        (M + dt K) p_0 = M p_1 + dt M(y_0 - yd_0).  Used only to fill the
        t = 0 slice of grid datasets; p_0 does not enter the optimization.
        """
        B = p.shape[0]
        y0b = y0.expand(B, self.n_free) if y0.ndim == 1 else y0
        rhs = self._Mmul(p[:, 0] + self.dt * (y0b - yd0))
        return self._solveA(rhs)

    @torch.no_grad()
    def state_solve(self, v, y0=None):
        """Plain forward heat solve: (M + dt K) y_j = M y_{j-1} + dt M v_j.

        v : (B, mT, n_free) source at t_1..t_mT; y0 : (n_free,) or
        (B, n_free), defaults to zero. Returns y : (B, mT, n_free).
        """
        if y0 is None:
            y0 = torch.zeros(self.n_free, dtype=self.dtype, device=self.device)
        return self._state(v, torch.zeros_like(v), y0)

    @torch.no_grad()
    def adjoint_solve(self, w):
        """Plain backward solve: (M + dt K) q_j = M q_{j+1} + dt M w_j.

        w : (B, mT, n_free) source at t_1..t_mT. Returns the discrete
        adjoint of state_solve (zero terminal closure), q : (B, mT, n_free).
        """
        return self._adjoint(w, torch.zeros_like(w))

    def _project(self, u):
        if self.ua is None and self.ub is None:
            return u
        return torch.clamp(u, min=self.ua, max=self.ub)

    def _estimate_S_norm_sq(self, n_iter=30):
        """Power iteration for λ_max(S_h* S_h) in the M-weighted norm."""
        v = torch.randn(1, self.mT, self.n_free, dtype=self.dtype, device=self.device)
        y0 = torch.zeros(self.n_free, dtype=self.dtype, device=self.device)
        f0 = torch.zeros_like(v)
        lam = 0.0
        for _ in range(n_iter):
            nrm = torch.sqrt((v * self._Mmul(v.reshape(-1, self.n_free))
                              .reshape_as(v)).sum() * self.dt)
            v = v / nrm
            w = self._adjoint(self._state(v, f0, y0), torch.zeros_like(v))
            lam = (v * self._Mmul(w.reshape(-1, self.n_free)).reshape_as(v)).sum().item() * self.dt
            v = w
        return lam

    @torch.no_grad()
    def solve(self, f, yd, y0, n_iter=150, verbose=True):
        """Solve the OCP for all samples simultaneously.

        Parameters
        ----------
        f, yd : (B, mT, n_free) float64 on GPU
            Source and desired state at time slices t_1..t_mT.
        y0 : (n_free,) or (B, n_free) float64
            Initial state (fixed problem datum, not a control).
        n_iter : int
            Projected-gradient iterations.

        Returns
        -------
        u, y, p : (B, mT, n_free) float64 on GPU
        grad_rel : (B,) float64 on CPU — relative fixed-point residual
            ||u - P(-p/α)||_M / max(||u||_M, 1e-12), discrete L²(0,T;L²) norms.
        """
        B = f.shape[0]
        step = 1.0 / self._lip

        u = torch.zeros_like(f)
        if verbose:
            t0 = time.perf_counter()

        for _ in range(n_iter):
            y = self._state(u, f, y0)
            p = self._adjoint(y, yd)
            u = self._project(u - step * (self.alpha * u + p))

        y = self._state(u, f, y0)
        p = self._adjoint(y, yd)

        # Fixed-point residual of u = P(-p/α) in the discrete L²(0,T;L²(Ω)) norm.
        r = u - self._project(-p / self.alpha)
        def _l2(v):
            Mv = self._Mmul(v.reshape(-1, self.n_free)).reshape_as(v)
            return torch.sqrt((v * Mv).sum(dim=(1, 2)) * self.dt)
        grad_rel = (_l2(r) / _l2(u).clamp(min=1e-12)).cpu().numpy()

        if verbose:
            dtime = time.perf_counter() - t0
            good = (grad_rel < 1e-6).sum()
            print(f"  Batched parabolic solve: {B} samples × {n_iter} PG iters "
                  f"in {dtime:.1f}s ({B / dtime:.1f} samp/s)")
            print(f"  Fixed-point residual: {good}/{B} < 1e-6, "
                  f"median={np.median(grad_rel):.2e}")

        return u, y, p, grad_rel
