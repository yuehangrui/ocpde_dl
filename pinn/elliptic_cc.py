r"""Elliptic control-constrained benchmark.

Control-constrained version of the elliptic OCP with box constraints
:math:`u \in [u_a, u_b]`.

.. math::

    \min\ \frac12\|y-y_d\|^2 + \frac{\alpha}{2}\|u\|^2
    \quad\text{s.t.}\quad
    -\Delta y = u + f,\ y|_{\partial\Omega}=0,\quad
    u_a \leq u(x) \leq u_b\ \text{a.e. in}\ \Omega

Domain: :math:`\Omega = (0,1)^2`,  :math:`\alpha = 10^{-3}`,
:math:`u_a = 0.3`, :math:`u_b = 1`.

KKT convention
--------------
.. math::

    u = P_{[u_a,u_b]}(-p/\alpha) = P_{[u_a,u_b]}(-\tilde{p}),
    \qquad \tilde{p} := p/\alpha

Reduced KKT residuals (only :math:`y` and :math:`\tilde{p}` remain):

* State:   :math:`-\Delta y - P_{[u_a,u_b]}(-\tilde{p}) - f = 0`
* Adjoint: :math:`(-\alpha\Delta\tilde{p} - y + y_d)/\sqrt{\alpha} = 0`

Analytic optimal solutions
----------------------------
Let :math:`S(x) = \sin(\pi x_1)\sin(\pi x_2)`.

.. math::

    y^*(x)   &= \pi^2\alpha \, S(x)  \\[2pt]
    u^*(x)   &= \min\{1,\ \max\{0.3,\ 2\,S(x)\}\}
                = P_{[0.3,1]}(2\,S(x))  \\[2pt]
    \tilde{p}^*(x) &= -2\,S(x)
                \quad\text{(so that } u^* = P_{[0.3,1]}(-\tilde{p}^*)\text{)} \\[2pt]
    p^*(x)   &= \alpha\,\tilde{p}^*(x) = -2\alpha\,S(x)  \\[2pt]
    f(x)     &= 2\pi^4\alpha\,S(x) - u^*(x)  \\[2pt]
    y_d(x)   &= 5\pi^2\alpha\,S(x)
"""

import torch


class EllipticCc:
    """Elliptic control-constrained OCP with analytic manufactured solution.

    Parameters
    ----------
    a, b, c, d : float
        Domain boundaries: Ω = [a,b] × [c,d].  Default: (0,1)².
    alpha : float
        Regularisation parameter.  Default: 1e-3.
    ua, ub : float
        Box constraint bounds.  Default: ua=0.3, ub=1.0.
    """

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0,
                 alpha=1e-3, ua=0.3, ub=1.0):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.alpha = torch.tensor(alpha)
        self.ua = ua
        self.ub = ub

    @staticmethod
    def _S(node):
        """S(x) = sin(π x₁) sin(π x₂)."""
        return (torch.sin(torch.pi * node[:, 0:1]) *
                torch.sin(torch.pi * node[:, 1:2]))

    def y_fun(self, node):
        r"""y*(x) = π²α sin(π x₁) sin(π x₂)."""
        return torch.pi**2 * self.alpha * self._S(node)

    def u_fun(self, node):
        r"""u*(x) = min{1, max{0.3, 2 sin(π x₁) sin(π x₂)}}."""
        raw = 2.0 * self._S(node)
        return torch.clamp(raw, min=self.ua, max=self.ub)

    def p_tilde_fun(self, node):
        r"""p̃*(x) = -2 sin(π x₁) sin(π x₂)."""
        return -2.0 * self._S(node)

    def p_fun(self, node):
        r"""p*(x) = α p̃*(x) = -2α sin(π x₁) sin(π x₂)."""
        return self.alpha * self.p_tilde_fun(node)

    def f_fun(self, node):
        r"""f = -Δy* - u* = 2π⁴α S(x) - u*(x)."""
        return 2.0 * torch.pi**4 * self.alpha * self._S(node) - self.u_fun(node)

    def yd_fun(self, node):
        r"""y_d = y* + αΔp̃* = 5π²α sin(π x₁) sin(π x₂)."""
        return 5.0 * torch.pi**2 * self.alpha * self._S(node)

    def project_u(self, p_tilde):
        r"""P_{[u_a,u_b]}(-p̃) — reconstruct control from scaled adjoint."""
        return torch.clamp(-p_tilde, min=self.ua, max=self.ub)
