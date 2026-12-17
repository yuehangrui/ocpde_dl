r"""State-constrained parabolic OCP with a discontinuous desired state.

.. math::

    \min\ \frac12\int_0^T\!\!\!\int_\Omega (y-y_d)^2 dxdt
    + \frac{\alpha}{2}\int_0^T\!\!\!\int_\Omega u^2 dxdt

    \text{s.t.}\ \partial_t y - \Delta y = u,\quad
    y|_{\partial\Omega}=0,\ y(0)=0,\quad
    -2 \le y(x,t) \le 2

Domain: :math:`\Omega = (0,1)^2`, :math:`T=1`, :math:`\alpha=10^{-8}`.  The
desired state yd is non-zero only on the subdomain ω = (0.25, 0.75)².
"""

import math
import torch


class ParabolicStateCcEx2:
    r"""Parabolic state-constrained OCP with discontinuous yd.

    Parameters
    ----------
    alpha : float
        Tikhonov parameter.  Default: 1e-8.
    """

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=1e-8, ya=-2.0, yb=2.0):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha, dtype=torch.float32)
        self.ya = ya; self.yb = yb
        # Support ω = (0.25, 0.75)² of yd
        self._wx1 = (0.25, 0.75)
        self._wx2 = (0.25, 0.75)

    def _in_omega(self, x):
        """True if x ∈ ω = (0.25, 0.75)²."""
        x1, x2 = x[:, 0:1], x[:, 1:2]
        return ((x1 > self._wx1[0]) & (x1 < self._wx1[1]) &
                (x2 > self._wx2[0]) & (x2 < self._wx2[1])).float()

    def yd_fun(self, x):
        r"""yd = e^t·sin(2πx₁)sin(2πx₂) on ω=(0.25,0.75)², 0 elsewhere."""
        t = x[:, 2:3]
        val = (torch.exp(t)
               * torch.sin(2.0 * math.pi * x[:, 0:1])
               * torch.sin(2.0 * math.pi * x[:, 1:2]))
        mask = self._in_omega(x)
        return mask * val

    @staticmethod
    def f_fun(x):
        return torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)

    @staticmethod
    def y_ini_fun(x):
        return torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
