"""Primal-dual method with operator-learning surrogates for PDE-constrained OCP.

The method solves

    min_u  ½||y - y_d||² + α/2 ||u||² + I_[ua,ub](u),    y = S(u + f) + g,

with S the (linear) solution operator of the homogeneous-data state PDE and
g any fixed affine contribution (e.g. the evolution of a nonzero initial
state). Each iteration is

    q^k     = S* p^k                                   (adjoint solve)
    u^{k+1} = P_[ua,ub]((u^k - τ q^k) / (ατ + 1))      (control prox)
    ū^k     = 2 u^{k+1} - u^k                          (extrapolation)
    p^{k+1} = (p^k + σ (S(ū^k + f) + g - y_d))/(1 + σ) (state solve + dual prox)

optionally followed by the over-relaxation u/p ← prev + ρ(new - prev),
ρ ∈ (0, 2). The state and adjoint solves are supplied as callables, so the
same loop runs on pre-trained neural surrogates (PD-OL) or on exact discrete
solvers (PD-FEM). Any affine part g must be absorbed into ``state_op`` by the
caller.

Step sizes must satisfy τσ < 1/||S||² ("classic") or the enlarged bound
τσ < (4 + 2ατ)/(3 ||S||²) ("enlarged"); see ``step_sigma``.

Stopping: relative movement
max{||Δu||/max(1, ||u||), ||Δp||/max(1, ||p||)} ≤ tol in discrete L²
norms, checked after at least ``min_iter`` iterations. Iterations are
batched over problem instances; per-sample first-hit iteration counts are
returned and all samples keep iterating until every sample has converged or
``max_iter`` is reached.

``PrimalDualNonlinear`` is the same scheme for a nonlinear state operator;
its adjoint equation is parameterized by the linearization point as well as
the source, and the objective may carry a linear term ⟨e_z, u⟩.
"""

from __future__ import annotations

import torch


def step_sigma(alpha: float, tau: float, s_norm_sq: float,
               rule: str = "enlarged", safety: float = 0.9) -> float:
    """Return the dual step size σ from the primal step τ and ||S||².

    rule="classic":  τσ = safety · 1/||S||²
    rule="enlarged": τσ = safety · (4+2ατ)/(3||S||²)
    """
    if rule == "classic":
        bound = 1.0 / s_norm_sq
    elif rule == "enlarged":
        bound = (4.0 + 2.0 * alpha * tau) / (3.0 * s_norm_sq)
    else:
        raise ValueError(f"unknown step-size rule: {rule!r}")
    return safety * bound / tau


class PrimalDual:
    """Batched primal-dual iteration with pluggable state/adjoint operators.

    Parameters
    ----------
    state_op : callable
        v -> y, batched solution of the state equation with control-side
        source v = ū + f (a fixed affine contribution g must be included
        by the callable itself).
    adjoint_op : callable
        p -> S*p, batched solution of the adjoint equation with source p.
    alpha : float
        Regularization parameter of the OCP.
    tau, sigma : float
        Primal and dual step sizes.
    ua, ub : float or None
        Constant control bounds; None means unbounded on that side.
    rho : float
        Over-relaxation factor in (0, 2); 1.0 (default) disables it.
    quad_weight : float
        Quadrature weight of one grid cell (h² or hx²·ht) for the
        discrete-L² norms of the stopping test.
    """

    def __init__(self, state_op, adjoint_op, alpha, tau, sigma,
                 ua=None, ub=None, rho=1.0, quad_weight=1.0):
        self.state_op = state_op
        self.adjoint_op = adjoint_op
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.sigma = float(sigma)
        self.ua = ua
        self.ub = ub
        self.rho = float(rho)
        self.quad_weight = float(quad_weight)

    def _l2(self, v: torch.Tensor) -> torch.Tensor:
        return self.quad_weight ** 0.5 * v.reshape(v.shape[0], -1).norm(dim=1)

    def _project(self, u: torch.Tensor) -> torch.Tensor:
        if self.ua is None and self.ub is None:
            return u
        return torch.clamp(u, min=self.ua, max=self.ub)

    @torch.no_grad()
    def solve(self, f, yd, u0=None, p0=None, max_iter=500, tol=1e-5,
              min_iter=3, verbose=False):
        """Run the primal-dual iteration for a batch of instances.

        Parameters
        ----------
        f, yd : (B, *grid) tensors
            Source term and desired state per instance.
        u0, p0 : (B, *grid) tensors or None
            Initial iterates; defaults are u0 = P_[ua,ub](0) and p0 = 0.
        max_iter, tol, min_iter : stopping control (see module docstring).

        Returns
        -------
        u, p, y : (B, *grid) final control, dual and state (y = S(u+f)+g).
        iters : (B,) long — first iteration meeting the tolerance
            (= max_iter where never met).
        converged : (B,) bool
        """
        u = self._project(torch.zeros_like(f)) if u0 is None else u0.clone()
        p = torch.zeros_like(f) if p0 is None else p0.clone()

        B = f.shape[0]
        iters = torch.full((B,), max_iter, dtype=torch.long, device=f.device)
        converged = torch.zeros(B, dtype=torch.bool, device=f.device)

        for k in range(1, max_iter + 1):
            u_prev, p_prev = u, p
            q = self.adjoint_op(p_prev)
            u = self._project((u_prev - self.tau * q)
                              / (self.alpha * self.tau + 1.0))
            y_bar = self.state_op(2.0 * u - u_prev + f)
            p = (p_prev + self.sigma * (y_bar - yd)) / (1.0 + self.sigma)
            if self.rho != 1.0:
                u = u_prev + self.rho * (u - u_prev)
                p = p_prev + self.rho * (p - p_prev)

            du = self._l2(u - u_prev) / self._l2(u_prev).clamp(min=1.0)
            dp = self._l2(p - p_prev) / self._l2(p_prev).clamp(min=1.0)
            if k >= min_iter:
                newly = (torch.maximum(du, dp) <= tol) & ~converged
                iters = torch.where(newly, torch.full_like(iters, k), iters)
                converged |= newly
                if bool(converged.all()):
                    break
            if verbose and (k == 1 or k % 20 == 0):
                print(f"    it {k:4d}: max rel move "
                      f"{torch.maximum(du, dp).max().item():.3e}, "
                      f"converged {int(converged.sum())}/{B}", flush=True)

        y = self.state_op(u + f)
        return u, p, y, iters, converged


class PrimalDualNonlinear:
    """Primal-dual iteration for a nonlinear state operator S.

    Solves

        min_u  ½||y - y_d||² + α/2 ||u||² + ⟨e_z, u⟩ + I_[ua,ub](u),
        s.t.   y = S(u + f),

    with S the solution operator of a nonlinear state PDE (e.g.
    ∂t y - Δy + R(y) = u + f). One iteration is

        y^k     = S(u^k + f)                                (state solve)
        q^k     = A(y^k, p^k) = (S'(u^k))* p^k            (adjoint solve)
        u^{k+1} = P_[ua,ub]((u^k - τ(q^k + e_z)) / (ατ + 1))
        ȳ^k     = S(2u^{k+1} - u^k + f)                     (state solve)
        p^{k+1} = (p^k + σ(ȳ^k - y_d)) / (1 + σ)

    optionally followed by the over-relaxation u/p ← prev + ρ(new - prev).
    The prox of G(u) = α/2||u||² + ⟨e_z,u⟩ + I_[ua,ub](u) and of the dual
    F*(p) = ½||p||² + ⟨p, y_d⟩ are the closed forms above.

    The adjoint operator takes two arguments, the linearization point,
    passed as the state y^k rather than as u^k, and the source; hence two
    state evaluations per iteration.

    Callables:
      state_op(v) -> S(v)          v = u + f, batched (B, *grid)
      adjoint_op(y, p) -> (S'(u))* p, batched.

    All other parameters and the stopping rule are as in ``PrimalDual``.
    """

    def __init__(self, state_op, adjoint_op, alpha, tau, sigma,
                 ua=None, ub=None, rho=1.0, quad_weight=1.0):
        self.state_op = state_op
        self.adjoint_op = adjoint_op
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.sigma = float(sigma)
        self.ua = ua
        self.ub = ub
        self.rho = float(rho)
        self.quad_weight = float(quad_weight)

    _l2 = PrimalDual._l2
    _project = PrimalDual._project

    @torch.no_grad()
    def solve(self, f, yd, ez=None, u0=None, p0=None, max_iter=500, tol=1e-5,
              min_iter=3, verbose=False):
        """Run the iteration for a batch of instances; see ``PrimalDual``.

        ``ez`` is the linear objective term (a (B, *grid) tensor or None).
        Returns u, p, y = S(u + f), the per-sample first-hit iteration
        counts and the convergence flags.
        """
        u = self._project(torch.zeros_like(f)) if u0 is None else u0.clone()
        p = torch.zeros_like(f) if p0 is None else p0.clone()

        B = f.shape[0]
        iters = torch.full((B,), max_iter, dtype=torch.long, device=f.device)
        converged = torch.zeros(B, dtype=torch.bool, device=f.device)

        for k in range(1, max_iter + 1):
            u_prev, p_prev = u, p
            y_k = self.state_op(u_prev + f)
            q = self.adjoint_op(y_k, p_prev)
            if ez is not None:
                q = q + ez
            u = self._project((u_prev - self.tau * q)
                              / (self.alpha * self.tau + 1.0))
            y_bar = self.state_op(2.0 * u - u_prev + f)
            p = (p_prev + self.sigma * (y_bar - yd)) / (1.0 + self.sigma)
            if self.rho != 1.0:
                u = u_prev + self.rho * (u - u_prev)
                p = p_prev + self.rho * (p - p_prev)

            du = self._l2(u - u_prev) / self._l2(u_prev).clamp(min=1.0)
            dp = self._l2(p - p_prev) / self._l2(p_prev).clamp(min=1.0)
            if k >= min_iter:
                newly = (torch.maximum(du, dp) <= tol) & ~converged
                iters = torch.where(newly, torch.full_like(iters, k), iters)
                converged |= newly
                if bool(converged.all()):
                    break
            if verbose and (k == 1 or k % 20 == 0):
                print(f"    it {k:4d}: max rel move "
                      f"{torch.maximum(du, dp).max().item():.3e}, "
                      f"converged {int(converged.sum())}/{B}", flush=True)

        y = self.state_op(u + f)
        return u, p, y, iters, converged
