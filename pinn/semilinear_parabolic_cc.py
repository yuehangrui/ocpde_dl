r"""Semilinear parabolic control-constrained benchmark.

Schlögl model with bilateral box constraints :math:`u \in [-1, 1]` and an
additional linear term :math:`e_z u` in the objective.

.. math::

    \min\ \frac12\int_{\Omega_T}(y-y_d)^2
    + \frac{\alpha}{2}\int_{\Omega_T} u^2
    + \int_{\Omega_T} e_z u

    \text{s.t.}\ \partial_t y - \Delta y + R(y) = u + f,\quad
    y|_{\partial\Omega}=0,\ y(0)=0,\quad u \in [-1,1]

where :math:`R(y)=y(y-0.25)(y+1)`.

Domain: :math:`\Omega = (0,1)^2`, :math:`T=1`, :math:`\alpha = 10^{-3}`,
:math:`u_a = -1`, :math:`u_b = 1`.

KKT convention
--------------
.. math::

    u = P_{[-1,1]}\bigl(\tilde{p} - e_z/\alpha\bigr),
    \qquad \tilde{p} := p/\alpha

State residual:
    :math:`\partial_t y - \Delta y + R(y) - P_{[-1,1]}(\tilde{p} - e_z/\alpha) - f = 0`

Adjoint residual:
    :math:`\bigl(-\alpha\partial_t\tilde{p} - \alpha\Delta\tilde{p}
    + \alpha R'(y)\tilde{p} - y + y_d\bigr)/\sqrt{\alpha} = 0`

Active set geometry
--------------------
The active sets are prescribed geometrically in space (independent of t):

* Lower active: :math:`0 \le x_2 \le -x_1 + 1/2,\ 0 \le x_1 \le 1/2`
* Upper active: :math:`-x_1 + 3/2 \le x_2 \le 1,\ 1/2 \le x_1 \le 1`
* Interior: the remaining region
"""

import torch


class SemilinearParabolicCc:
    r"""Semilinear parabolic control-constrained OCP with analytic solution.

    Parameters
    ----------
    a, b, c, d : float
        Spatial domain: Ω = [a,b] × [c,d].  Default: (0,1)².
    t0, t1 : float
        Time interval.  Default: (0, 1).
    alpha : float
        Regularisation parameter.  Default: 1e-3.
    ua, ub : float
        Box constraint bounds.  Default: ua=-1, ub=1.
    """

    def __init__(self, a=0.0, b=1.0, c=0.0, d=1.0,
                 t0=0.0, t1=1.0, alpha=1e-3, ua=-1.0, ub=1.0):
        self.a = a; self.b = b; self.c = c; self.d = d
        self.t0 = t0; self.t1 = t1
        self.alpha = torch.tensor(alpha)
        self.ua = ua
        self.ub = ub
        self._pi2 = torch.pi ** 2

        # y* coefficients:  S(x) · (a_y t² + b_y t)
        self._ca = -(2.0 * self._pi2 + 1.0) / (2.0 * self._pi2 + 2.0)
        self._cb = 1.0

        # u*_unc = -p̃* coefficients:  S(x) · (c0 t² + c1 t + c2)
        self._u_c0 = 2.0 * self._pi2 * self._ca
        self._u_c1 = 2.0 * self._pi2 * self._cb + 2.0 * self._ca
        self._u_c2 = self._cb

        # dU/dt coefficients
        self._dU_c0 = 2.0 * self._u_c0
        self._dU_c1 = self._u_c1

    def _S(self, x):
        """sin(π x₁) sin(π x₂)."""
        return (torch.sin(torch.pi * x[:, 0:1]) *
                torch.sin(torch.pi * x[:, 1:2]))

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
        """R'(y) = 3y² + 1.5y - 0.25."""
        return 3.0 * y ** 2 + 1.5 * y - 0.25

    def _mask_lower(self, x):
        r"""Lower active set: 0 ≤ x₂ ≤ -x₁+1/2, 0 ≤ x₁ ≤ 1/2."""
        x1, x2 = x[:, 0:1], x[:, 1:2]
        return (
            (x1 >= 0.0) & (x1 <= 0.5) &
            (x2 >= 0.0) & (x2 <= -x1 + 0.5)
        ).squeeze(-1)

    def _mask_upper(self, x):
        r"""Upper active set: -x₁+3/2 ≤ x₂ ≤ 1, 1/2 ≤ x₁ ≤ 1."""
        x1, x2 = x[:, 0:1], x[:, 1:2]
        return (
            (x1 >= 0.5) & (x1 <= 1.0) &
            (x2 >= -x1 + 1.5) & (x2 <= 1.0)
        ).squeeze(-1)

    def _y_unc(self, x):
        """y*_unc = S(x) · T(t)."""
        t = x[:, 2:3]
        return self._S(x) * self._T(t)

    def _p_tilde_unc(self, x):
        """p̃*_unc = -S(x) · U(t)  (= -u*_unc)."""
        t = x[:, 2:3]
        return -self._S(x) * self._U(t)

    def _p_unc(self, x):
        """p*_unc = α p̃*_unc."""
        return self.alpha * self._p_tilde_unc(x)

    def y_fun(self, x):
        r"""y*(x,t) = S(x) · (a t² + b t)."""
        return self._y_unc(x)

    def u_fun(self, x):
        r"""u* = -1 (lower), 1 (upper), or clamp(-p̃*, -1,1) (interior)."""
        p_tilde_unc = self._p_tilde_unc(x)
        u_unc = -p_tilde_unc

        mask_l = self._mask_lower(x)
        mask_u = self._mask_upper(x)

        u = torch.clamp(u_unc, min=self.ua, max=self.ub)
        u[mask_l] = self.ua
        u[mask_u] = self.ub
        return u.view(-1, 1)

    def p_tilde_fun(self, x):
        r"""p̃*(x,t) = -S(x) · U(t)."""
        return self._p_tilde_unc(x)

    def p_fun(self, x):
        r"""p*(x,t) = α p̃*(x,t)."""
        return self.alpha * self.p_tilde_fun(x)

    def ez_fun(self, x):
        r"""e_z from KKT complementarity conditions.

        Lower active  (geometric):  e_z = \max\{0,\ p^* + \alpha\}
        Upper active  (geometric):  e_z = -\max\{0,\ \alpha - p^*\}
        Interior:                   e_z = p^* - \alpha u^*
        """
        p_tilde = self.p_tilde_fun(x)
        p_star = self.alpha.to(x.dtype) * p_tilde

        mask_l = self._mask_lower(x)
        mask_u = self._mask_upper(x)
        mask_i = ~(mask_l | mask_u)

        ez = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
        alpha_d = self.alpha.to(x.dtype)

        if mask_l.any():
            ez[mask_l] = torch.clamp(p_star[mask_l] + alpha_d, min=0.0)

        if mask_u.any():
            ez[mask_u] = -torch.clamp(alpha_d - p_star[mask_u], min=0.0)

        if mask_i.any():
            u_unc = -p_tilde[mask_i]
            u_int = torch.clamp(u_unc, min=self.ua, max=self.ub)
            ez[mask_i] = p_star[mask_i] - alpha_d * u_int

        return ez

    def f_fun(self, x):
        r"""f = ∂_t y* - Δy* + R(y*) - u*."""
        y_star = self.y_fun(x)
        t = x[:, 2:3]
        S = self._S(x)

        # ∂_t y* = S(x) · (2a t + b)
        dy_dt = S * (2.0 * self._ca * t + self._cb)

        # -Δy* = 2π² y*
        neg_lap_y = 2.0 * self._pi2 * y_star

        return dy_dt + neg_lap_y + self.R(y_star) - self.u_fun(x)

    def yd_fun(self, x):
        r"""y_d = y* + α∂_t p̃* + αΔp̃* - α R'(y*) p̃*."""
        y_star = self.y_fun(x)
        p_tilde_star = self.p_tilde_fun(x)
        t = x[:, 2:3]
        S = self._S(x)

        # ∂_t p̃* = -S(x) · dU/dt
        dp_dt = -S * (2.0 * self._u_c0 * t + self._u_c1)

        # Δp̃* = -2π² p̃* since ΔS = -2π² S
        lap_p = -2.0 * self._pi2 * p_tilde_star

        Rp_p = self.Rp(y_star) * p_tilde_star

        return y_star + self.alpha.to(x.dtype) * (dp_dt + lap_p - Rp_p)

    def y_ini_fun(self, x):
        """y₀ = 0 (homogeneous initial condition)."""
        return torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)

    def project_u(self, p_tilde, ez):
        r"""P_{[u_a,u_b]}(p̃ - e_z/α) — reconstruct control from adjoint + ez."""
        return torch.clamp(p_tilde - ez / self.alpha.to(ez.dtype),
                           min=self.ua, max=self.ub)
