r"""Parabolic distributed-control benchmark.

.. math::

    \min\ \frac12\int_0^T\!\!\int_\Omega (y-y_d)^2\,dxdt
    + \frac{\alpha}{2}\int_0^T\!\!\int_\Omega u^2\,dxdt

    \text{s.t.}\ \partial_t y - \Delta y = u,\quad
    y|_{\partial\Omega}=0,\ y(0)=y_0

Domain: :math:`\Omega = (-1,1)^2`,  :math:`T=1`,  :math:`\alpha = 0.05`.

KKT convention
--------------
.. math::

    \alpha u + p = 0 \;\Rightarrow\; u = -p/\alpha = -\tilde{p}

Reduced KKT residuals (only :math:`y` and :math:`\tilde{p}` remain):

* State:   :math:`\partial_t y - \Delta y + \tilde{p} = 0`
* Adjoint: :math:`(-\alpha\,\partial_t\tilde{p}
  - \alpha\,\Delta\tilde{p} - y + y_d)/\sqrt{\alpha} = 0`,
  :math:`\tilde{p}(T)=0`

Analytic optimal solutions
--------------------------
Let :math:`C(x)=\cos(\pi x_1/2)\cos(\pi x_2/2)`,

.. math::

    y^*(x,t)   &= \bigl(\tfrac{40}{\pi^2}e
                  - \tfrac{40}{2+\pi^2}e^t\bigr)\,C(x)  \\[2pt]
    u^*(x,t)   &= 20\,(e - e^t)\,C(x)  \\[2pt]
    \tilde{p}^*(x,t) &= -u^*(x,t) = -20\,(e-e^t)\,C(x)
"""

import torch


class ParabolicUc:
    """Parabolic unconstrained OCP with analytic manufactured solution."""

    def __init__(self, a=-1.0, b=1.0, c=-1.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=0.05):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha)
        self._pi = torch.pi
        self._A = 40.0 / (self._pi ** 2)
        self._B = 40.0 / (2.0 + self._pi ** 2)
        self._D = self._pi ** 2 / 2.0

    def _spatial(self, x):
        """cos(π x₁/2) cos(π x₂/2)."""
        return (torch.cos(self._pi / 2.0 * x[:, 0:1])
                * torch.cos(self._pi / 2.0 * x[:, 1:2]))

    def y_fun(self, x):
        t = x[:, 2:3]
        return (self._A * torch.e - self._B * torch.exp(t)) * self._spatial(x)

    def u_fun(self, x):
        t = x[:, 2:3]
        return 20.0 * (torch.e - torch.exp(t)) * self._spatial(x)

    def p_fun(self, x):
        return -self.alpha * self.u_fun(x)

    def p_tilde_fun(self, x):
        """p̃ = p/α = -u."""
        return -self.u_fun(x)

    def f_fun(self, x):
        return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)

    def y_ini_fun(self, x):
        """y₀(x) = y*(x, 0)."""
        return (self._A * torch.e - self._B) * self._spatial(x)

    def yd_fun(self, x):
        """y_d = y + ∂_t p + Δp."""
        t = x[:, 2:3]
        C = self._spatial(x)
        return ((self._A + self._D) * torch.e
                + (1.0 - self._B - self._D) * torch.exp(t)) * C
