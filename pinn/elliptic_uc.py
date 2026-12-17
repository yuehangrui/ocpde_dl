r"""Elliptic distributed-control benchmark.

.. math::

    \min\ \frac12\|y-y_d\|^2 + \frac{\alpha}{2}\|u\|^2
    \quad\text{s.t.}\quad -\Delta y = u + f,\ y|_{\partial\Omega}=0

Domain: :math:`\Omega = (0,1)^2`,  :math:`\alpha = 10^{-3}`.

KKT convention
--------------
.. math::

    \alpha u + p = 0 \;\Rightarrow\; u = -p/\alpha = -\tilde{p},
    \qquad \tilde{p} := p/\alpha

Reduced KKT residuals (only y and :math:`\tilde{p}` remain):

* State:   :math:`-\Delta y + \tilde{p} - f = 0`
* Adjoint: :math:`(-\alpha\Delta\tilde{p} - y + y_d)/\sqrt{\alpha} = 0`

Analytic optimal solutions
----------------------------
.. math::

    y^*(x)   &= \sin(\pi x_1)\sin(\pi x_2)  \\[2pt]
    u^*(x)   &= -\frac{1}{128\pi^2\alpha}\sin(8\pi x_1)\sin(8\pi x_2)  \\[2pt]
    p^*(x)   &= \frac{1}{128\pi^2}\sin(8\pi x_1)\sin(8\pi x_2) = -\alpha u^* \\[2pt]
    \tilde{p}^*(x) &= \frac{1}{128\pi^2\alpha}\sin(8\pi x_1)\sin(8\pi x_2) = -u^*
"""

import torch


class EllipticUc:
    """Elliptic unconstrained OCP with analytic manufactured solution."""

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0, alpha=1e-3):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.alpha = torch.tensor(alpha)

    def y_fun(self, node):
        """y*(x) = sin(π x₁) sin(π x₂)."""
        return torch.sin(torch.pi * node[:, 0:1]) * torch.sin(torch.pi * node[:, 1:2])

    def u_fun(self, node):
        """u*(x) = -1/(128 π² α) sin(8π x₁) sin(8π x₂)."""
        return (
            -1.0
            / (128.0 * torch.pi**2 * self.alpha)
            * torch.sin(8.0 * torch.pi * node[:, 0:1])
            * torch.sin(8.0 * torch.pi * node[:, 1:2])
        )

    def p_fun(self, node):
        """p*(x) = -α u*(x) = 1/(128 π²) sin(8π x₁) sin(8π x₂)."""
        return -self.alpha * self.u_fun(node)

    def p_tilde_fun(self, node):
        r"""p̃*(x) = p*/α = -u* = 1/(128 π² α) sin(8π x₁) sin(8π x₂)."""
        return -self.u_fun(node)

    def f_fun(self, node):
        """f = -Δy* - u* = 2π² y* - u*."""
        return 2.0 * torch.pi**2 * self.y_fun(node) - self.u_fun(node)

    def yd_fun(self, node):
        r"""y_d = y* + Δp* = y* - \sin(8\pi x_1)\sin(8\pi x_2)."""
        return self.y_fun(node) - torch.sin(8.0 * torch.pi * node[:, 0:1]) * torch.sin(
            8.0 * torch.pi * node[:, 1:2]
        )
