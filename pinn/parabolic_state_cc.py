r"""State-constrained parabolic OCP with bilateral bounds :math:`-2 \le y(x,t) \le 2`.

.. math::

    \min\ \frac12\int_0^T\!\!\!\int_\Omega (y-y_d)^2 dxdt
    + \frac{\alpha}{2}\int_0^T\!\!\!\int_\Omega u^2 dxdt

    \text{s.t.}\ \partial_t y - \Delta y + y = u,\quad
    y|_{\partial\Omega}=0,\ y(0)=y_0,\quad
    -2 \le y(x,t) \le 2\ \text{a.e. in}\ \Omega_T

Domain: :math:`\Omega = (0,1)^2`, :math:`T=1`.  No analytic solution is known.
"""

import torch
import math


class ParabolicStateCc:
    r"""Parabolic state-constrained OCP; defaults Ω = (0,1)², T = 1, α = 1e-7."""

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=1e-7, ya=-2.0, yb=2.0):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha, dtype=torch.float32)
        self.ya = ya; self.yb = yb

    def yd_fun(self, x):
        r"""yd(x,t) = exp(t) · sin(2π x₁) · sin(2π x₂)."""
        t = x[:, 2:3]
        return (torch.exp(t)
                * torch.sin(2.0 * math.pi * x[:, 0:1])
                * torch.sin(2.0 * math.pi * x[:, 1:2]))

    @staticmethod
    def f_fun(x):
        return torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)

    @staticmethod
    def y_ini_fun(x):
        r"""y₀(x) = sin(2π x₁) sin(2π x₂)."""
        return (torch.sin(2.0 * math.pi * x[:, 0:1])
                * torch.sin(2.0 * math.pi * x[:, 1:2]))
