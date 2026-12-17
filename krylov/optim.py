"""Nonlinear CG and L-BFGS solvers with M-inner product support.

Interface:
  solver = NCGSolver(J_fun, grad_fun, Op, ...)
  x, flag, iters = solver.solve(x0)

Supports:
  - M-inner product via Op
  - Preconditioned directions (pre_fun applied to gradient)
  - Linearized exact step size (linstep_fun)
  - Armijo backtracking fallback
"""

import torch


class NCGSolver:
    """Nonlinear CG with Fletcher-Reeves beta, M-inner product.

    Parameters
    ----------
    J_fun : callable
        Cost function J(u) -> scalar tensor.
    grad_fun : callable
        Gradient function (u) -> (g, aux) where g is the M-gradient and
        aux contains problem-specific state (e.g., y, p).
    Op : object
        Vector operations with inner_product(u,v), norm(u), add_vec, etc.
        The inner_product defines the metric for CG conjugacy.
    pre_fun : callable, optional
        Preconditioner applied to gradient before forming search direction.
        d = -pre_fun(g).  Default: identity.
    linstep_fun : callable, optional
        Linearized step size function (u, g, d, aux) -> (alpha, aux_new).
        If None, uses Armijo backtracking.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance on gradient norm.
    """

    def __init__(self, J_fun, grad_fun, Op, pre_fun=None,
                 linstep_fun=None, max_iter=50, tol=1e-6, debug=False):
        self.J_fun = J_fun
        self.grad_fun = grad_fun
        self.Op = Op
        self.pre_fun = pre_fun if pre_fun is not None else lambda x: x
        self.linstep_fun = linstep_fun
        self.max_iter = max_iter
        self.tol = tol
        self.debug = debug

        self.inner_prod = Op.inner_product
        self.norm = Op.norm
        self.add_vec = Op.add_vec
        self.vec_minus = Op.vec_minus
        self.scalar_vec_mult = Op.scalar_vec_mult
        self.zero = Op.zero

    def solve(self, x0=None):
        if x0 is None:
            x = self.zero
        else:
            x = x0

        g, aux = self.grad_fun(x)
        g_n = self.norm(g)
        d = self.scalar_vec_mult(-1.0, self.pre_fun(g))
        cost = self.J_fun(x).item()

        for k in range(self.max_iter):
            if g_n.max().item() < self.tol:
                return x, 1, torch.tensor([k])

            if self.linstep_fun is not None:
                alpha, aux_new, cost_new = self.linstep_fun(x, g, d, aux, cost)
                if cost_new > cost + 1e-4 * alpha * self.inner_prod(g, d).max().item():
                    # Armijo fallback
                    for _ in range(10):
                        alpha *= 0.5
                        x_try = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                        g_try, aux_try = self.grad_fun(x_try)
                        cost_try = self.J_fun(x_try).item()
                        if cost_try <= cost + 1e-4 * alpha * self.inner_prod(g, d).max().item():
                            break
                    x_new, g_new, aux_new, cost_new = x_try, g_try, aux_try, cost_try
                else:
                    x_new = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                    g_new, aux_new = self.grad_fun(x_new)
            else:
                # Armijo backtracking
                dg0 = self.inner_prod(g, d).max().item()
                alpha = 1.0
                for _ in range(20):
                    x_try = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                    cost_try = self.J_fun(x_try).item()
                    if cost_try <= cost + 1e-4 * alpha * dg0:
                        break
                    alpha *= 0.5
                x_new, g_new, aux_new = x_try, *self.grad_fun(x_try)[:2]
                cost_new = cost_try

            g_n_new = self.norm(g_new)

            if self.debug:
                print(f"  NCG {k}: J={cost_new:.4e}, |g|={g_n_new.max().item():.3e}")

            # Fletcher-Reeves beta:  <g_new, P^{-1} g_new> / <g, P^{-1} g>
            pg_new = self.pre_fun(g_new)
            pg = self.pre_fun(g)
            beta = self.inner_prod(g_new, pg_new) / (self.inner_prod(g, pg) + 1e-30)

            # Direction update:  d = -pre_fun(g_new) + beta * d
            d = self.add_vec(
                self.scalar_vec_mult(-1.0, pg_new),
                self.scalar_vec_mult(beta, d)
            )

            x, g, aux, cost, g_n = x_new, g_new, aux_new, cost_new, g_n_new

        return x, 0, torch.tensor([self.max_iter])


class LBFGSSolver:
    """Limited-memory BFGS with M-inner product.

    Parameters
    ----------
    J_fun, grad_fun, Op, pre_fun, linstep_fun, max_iter, tol, debug
        Same as NCGSolver.
    memory : int
        Number of {s, y} pairs to store (default 5).
    """

    def __init__(self, J_fun, grad_fun, Op, pre_fun=None,
                 linstep_fun=None, memory=5, max_iter=50, tol=1e-6, debug=False):
        self.J_fun = J_fun
        self.grad_fun = grad_fun
        self.Op = Op
        self.pre_fun = pre_fun if pre_fun is not None else lambda x: x
        self.linstep_fun = linstep_fun
        self.memory = memory
        self.max_iter = max_iter
        self.tol = tol
        self.debug = debug

        self.inner_prod = Op.inner_product
        self.norm = Op.norm
        self.add_vec = Op.add_vec
        self.vec_minus = Op.vec_minus
        self.scalar_vec_mult = Op.scalar_vec_mult
        self.zero = Op.zero

    def _lbfgs_direction(self, g, s_list, y_list, rho_list, H0_scale):
        """Two-loop recursion for d = -H * g."""
        m = len(s_list)
        if m == 0:
            return self.scalar_vec_mult(-1.0, self.pre_fun(g))

        q = g
        alpha_list = []

        # First loop: q = q - α_i * y_i
        for i in range(m - 1, -1, -1):
            alpha_i = rho_list[i] * self.inner_prod(s_list[i], q)
            alpha_list.append(alpha_i)
            q = self.vec_minus(q, self.scalar_vec_mult(alpha_i, y_list[i]))

        # Initial Hessian: H0 * q
        r = self.scalar_vec_mult(H0_scale, self.pre_fun(q))

        # Second loop: r = r + s_i * (α_i - β)
        for i in range(m):
            beta_i = rho_list[i] * self.inner_prod(y_list[i], r)
            r = self.add_vec(r, self.scalar_vec_mult(
                alpha_list[m - 1 - i] - beta_i, s_list[i]))

        return self.scalar_vec_mult(-1.0, r)

    def solve(self, x0=None):
        if x0 is None:
            x = self.zero
        else:
            x = x0

        g, aux = self.grad_fun(x)
        g_n = self.norm(g)
        cost = self.J_fun(x).item()

        s_list, y_list, rho_list = [], [], []
        d = self.scalar_vec_mult(-1.0, self.pre_fun(g))

        for k in range(self.max_iter):
            if g_n.max().item() < self.tol:
                return x, 1, torch.tensor([k])

            if self.linstep_fun is not None:
                alpha, aux_new, cost_new = self.linstep_fun(x, g, d, aux, cost)
                if cost_new > cost + 1e-4 * alpha * self.inner_prod(g, d).max().item():
                    for _ in range(10):
                        alpha *= 0.5
                        x_try = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                        g_try, aux_try = self.grad_fun(x_try)
                        cost_try = self.J_fun(x_try).item()
                        if cost_try <= cost + 1e-4 * alpha * self.inner_prod(g, d).max().item():
                            break
                    x_new, g_new, aux_new, cost_new = x_try, g_try, aux_try, cost_try
                else:
                    x_new = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                    g_new, aux_new = self.grad_fun(x_new)
            else:
                dg0 = self.inner_prod(g, d).max().item()
                alpha = 1.0
                for _ in range(20):
                    x_try = self.add_vec(x, self.scalar_vec_mult(alpha, d))
                    cost_try = self.J_fun(x_try).item()
                    if cost_try <= cost + 1e-4 * alpha * dg0:
                        break
                    alpha *= 0.5
                x_new, g_new, aux_new = x_try, *self.grad_fun(x_try)[:2]
                cost_new = cost_try

            g_n_new = self.norm(g_new)

            if self.debug:
                print(f"  LBFGS {k}: J={cost_new:.4e}, |g|={g_n_new.max().item():.3e}")

            # Update L-BFGS memory
            s_k = self.vec_minus(x_new, x)
            y_k = self.vec_minus(g_new, g)
            sy = self.inner_prod(y_k, s_k)

            if sy.max().item() > 1e-15:
                rho = 1.0 / sy
                s_list.append(s_k)
                y_list.append(y_k)
                rho_list.append(rho)
                if len(s_list) > self.memory:
                    s_list.pop(0); y_list.pop(0); rho_list.pop(0)

            # H0 scaling
            yy = self.inner_prod(y_k, y_k)
            H0_scale = (sy / yy).max().item() if yy.max().item() > 1e-15 else 1.0

            d = self._lbfgs_direction(g_new, s_list, y_list, rho_list, H0_scale)

            x, g, aux, cost, g_n = x_new, g_new, aux_new, cost_new, g_n_new

        return x, 0, torch.tensor([self.max_iter])
