r"""Semilinear parabolic benchmark.

Schlögl model with reaction term :math:`R(y)=y(y-0.25)(y+1)`.

.. math::

    \min\ \frac12\int_0^T\!\!\int_\Omega (y-y_d)^2\,dxdt
    + \frac{\alpha}{2}\int_0^T\!\!\int_\Omega u^2\,dxdt

    \text{s.t.}\ \partial_t y - \Delta y + R(y) = f + u,\quad
    y|_{\partial\Omega}=0,\ y(0)=0

Domain: :math:`\Omega = (0,1)^2`, :math:`T=1`, :math:`\alpha = 10^{-4}`.

KKT convention
--------------
.. math::

    \alpha u + p = 0 \;\Rightarrow\; u = -p/\alpha = -\tilde{p}

Reduced KKT residuals:

* State:   :math:`\partial_t y - \Delta y + R(y) - f + \tilde{p} = 0`
* Adjoint: :math:`\bigl(-\alpha\,\partial_t\tilde{p}
  - \alpha\,\Delta\tilde{p}
  + \alpha R'(y)\tilde{p} - y + y_d\bigr)/\sqrt{\alpha} = 0`,
  :math:`\tilde{p}(T)=0`

Analytic optimal solutions
--------------------------
Let :math:`S(x)=\sin(\pi x_1)\sin(\pi x_2)`,

.. math::

    y^*(x,t)   &= S(x)\,(a t^2 + b t),\qquad
    a = -\tfrac{2\pi^2+1}{2\pi^2+2},\ b=1  \\[2pt]
    u^*(x,t)   &= S(x)\,\bigl(2\pi^2 a t^2 + (2\pi^2 b + 2a)t + b\bigr)  \\[2pt]
    \tilde{p}^*(x,t) &= -u^*(x,t)
"""

import torch


class SemilinearParabolicUc:
    """Semilinear parabolic OCP with Schlogl reaction term."""

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=1e-4):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha)
        self._pi2 = torch.pi ** 2

        # y* coefficients: a t² + b t
        self._ca = -(2.0 * self._pi2 + 1.0) / (2.0 * self._pi2 + 2.0)
        self._cb = 1.0

        # p̃* coefficients:  p̃ = -S(x) · U(t)
        self._u_c0 = 2.0 * self._pi2 * self._ca
        self._u_c1 = 2.0 * self._pi2 * self._cb + 2.0 * self._ca
        self._u_c2 = self._cb

        # dU/dt coefficients
        self._dU_c0 = 2.0 * self._u_c0
        self._dU_c1 = self._u_c1

    def _S(self, x):
        """sin(π x₁) sin(π x₂)."""
        return torch.sin(torch.pi * x[:, 0:1]) * torch.sin(torch.pi * x[:, 1:2])

    def _T(self, t):
        """a t² + b t."""
        return self._ca * t ** 2 + self._cb * t

    def _U(self, t):
        """c0 t² + c1 t + c2."""
        return self._u_c0 * t ** 2 + self._u_c1 * t + self._u_c2

    def _dU(self, t):
        """2 c0 t + c1."""
        return self._dU_c0 * t + self._dU_c1

    @staticmethod
    def R(y):
        """R(y) = y (y - 0.25) (y + 1)."""
        return y * (y - 0.25) * (y + 1.0)

    @staticmethod
    def Rp(y):
        """R'(y) = 3 y² + 1.5 y - 0.25."""
        return 3.0 * y ** 2 + 1.5 * y - 0.25

    def y_fun(self, x):
        t = x[:, 2:3]
        return self._S(x) * self._T(t)

    def u_fun(self, x):
        t = x[:, 2:3]
        return self._S(x) * self._U(t)

    def p_fun(self, x):
        return -self.alpha * self.u_fun(x)

    def p_tilde_fun(self, x):
        return -self.u_fun(x)

    def f_fun(self, x):
        """f = R(y*), since ∂_t y* - Δy* = u* = -p̃*."""
        return self.R(self.y_fun(x))

    def y_ini_fun(self, x):
        """y₀ = 0  (homogeneous initial condition)."""
        return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)

    def yd_fun(self, x):
        """y_d = y* + α(∂_t p̃* + Δp̃* - R'(y*) p̃*)."""
        t = x[:, 2:3]
        S = self._S(x)
        U = self._U(t)
        dU = self._dU(t)
        y = self.y_fun(x)

        p_tilde = -S * U
        dp_tilde_dt = -S * dU
        lap_p_tilde = 2.0 * self._pi2 * S * U   # ΔS = -2π² S

        return y + self.alpha * (dp_tilde_dt + lap_p_tilde - self.Rp(y) * p_tilde)
