r"""Parabolic control-constrained benchmark.

Control-constrained parabolic OCP with upper bound :math:`u \le u_b`.

.. math::

    \min\ \frac12\int_0^T\!\!\int_\Omega (y-y_d)^2 dxdt
    + \frac{\alpha}{2}\int_0^T\!\!\int_\Omega u^2 dxdt

    \text{s.t.}\ \partial_t y - \Delta y = u + f,\quad
    y|_{\partial\Omega}=0,\ y(0)=y_0,\quad
    u(x,t) \le u_b\ \text{a.e. in}\ \Omega_T

Domain: :math:`\Omega = (-1,1)^d`, :math:`T=1`,
:math:`\alpha = 0.05`, :math:`u_b = 20` (upper bound only).

KKT convention
--------------
.. math::

    u = P_{(-\infty,u_b]}(-\tilde{p}) = \min(-\tilde{p},\ u_b),
    \qquad \tilde{p} := p/\alpha

Let :math:`C(x) = \prod_{k=1}^d \cos(\pi x_k/2)`.

Analytic optimal solutions
----------------------------
.. math::

    \tilde{p}^*(x,t) &= -u_b\,(e^T - e^t)\,C(x)  \\
    u^*(x,t)   &= \min\{u_b,\ u_b(e^T - e^t)C(x)\}  \\
    y^*(x,t)   &= \left(\frac{4}{d\pi^2\alpha}e^T
                   - \frac{4}{(4+d\pi^2)\alpha}e^t\right) C(x) \\
    f(x,t)     &= \max\{0,\ u_b(e^T - e^t)C(x) - u_b\}  \\
    y_d(x,t)   &= y^* + \alpha\partial_t\tilde{p}^*
                  + \alpha\Delta\tilde{p}^*
"""

import torch


class ParabolicCc:
    r"""Parabolic control-constrained OCP with analytic solution.

    Parameters
    ----------
    a, b, c, d : float
        Spatial domain boundaries: Ω = [a,b] × [c,d].  Default: (-1,1)².
    t0, t1 : float
        Time interval.  Default: (0, 1).
    alpha : float
        Regularisation parameter.  Default: 0.05.
    ub : float
        Upper control bound.  Default: 20.  (Lower bound = -∞.)
    dim : int
        Spatial dimension (2 or 3).  Default: 2.
    """

    def __init__(self, a=-1.0, b=1.0, c=-1.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=0.05, ub=20.0, dim=2):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha)
        self.ub = ub
        self.dim = dim
        self._T = torch.tensor(t1, dtype=torch.float32)

    def _C(self, x):
        r"""C(x) = ∏_{k=1}^d cos(π x_k / 2)."""
        result = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        for k in range(self.dim):
            result = result * torch.cos(torch.pi * x[:, k:k+1] / 2.0)
        return result

    def _w(self, x):
        r"""w(x,t) = u_b (e^T - e^t) C(x) — the unprojected quantity.

        This satisfies: :math:`u^* = P_{(-∞,u_b]}(w)`,  :math:`p̃^* = -w`.
        """
        t = x[:, -1:]
        return self.ub * (torch.exp(self._T) - torch.exp(t)) * self._C(x)

    def y_fun(self, x):
        r"""y*(x,t) = (4/(dπ²α) e^T - 4/((4+dπ²)α) e^t) C(x)."""
        t = x[:, -1:]
        d = self.dim
        A = 4.0 / (d * torch.pi ** 2 * self.alpha) * torch.exp(self._T)
        B = 4.0 / ((4.0 + d * torch.pi ** 2) * self.alpha)
        return (A - B * torch.exp(t)) * self._C(x)

    def u_fun(self, x):
        r"""u*(x,t) = min{u_b, u_b(e^T - e^t) C(x)}."""
        return torch.clamp(self._w(x), max=self.ub)

    def p_tilde_fun(self, x):
        r"""p̃*(x,t) = -u_b(e^T - e^t) C(x)."""
        return -self._w(x)

    def p_fun(self, x):
        r"""p*(x,t) = α p̃*(x,t)."""
        return self.alpha * self.p_tilde_fun(x)

    def f_fun(self, x):
        r"""f = (I - P)(w) = max{0, w - u_b}."""
        w = self._w(x)
        return torch.clamp(w - self.ub, min=0.0)

    def yd_fun(self, x):
        r"""y_d = y* + α ∂_t p̃* + α Δp̃*."""
        t = x[:, -1:]
        w = self._w(x)
        C = self._C(x)

        # ∂_t p̃* = u_b e^t C
        dp_dt = self.ub * torch.exp(t) * C

        # ΔC = -(d π²/4) C, so Δp̃* = (d π²/4) w
        lap_p = self._w(x) * (self.dim * torch.pi ** 2 / 4.0)

        return self.y_fun(x) + self.alpha * dp_dt + self.alpha * lap_p

    def y_ini_fun(self, x):
        r"""y₀(x) = y*(x, t₀) = (4/(dπ²α) e^T - 4/((4+dπ²)α)) C(x)."""
        d = self.dim
        A = 4.0 / (d * torch.pi ** 2 * self.alpha) * torch.exp(self._T)
        B = 4.0 / ((4.0 + d * torch.pi ** 2) * self.alpha)
        return (A - B) * self._C(x)

    def project_u(self, p_tilde):
        r"""P_{(-∞,u_b]}(-p̃) — reconstruct control from scaled adjoint."""
        return torch.clamp(-p_tilde, max=self.ub)
