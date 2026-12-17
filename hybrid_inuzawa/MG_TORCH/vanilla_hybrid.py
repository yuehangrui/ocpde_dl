"""Hybrid inexact Uzawa solver with constraint-preserving learned parameters."""

from __future__ import annotations

import torch

from .node_assembly import assemble_stiffness_from_Se, galerkin_project
from .parameterization import bounded_scalar, elliptic_tensor, isotropic_raw, raw_for_bounded


class VanillaHybridUzawa(torch.nn.Module):
    ELLIPTIC_BOUNDS = (0.25, 4.0)
    STEP_BOUNDS = (1.0e-4, 1.999)
    MASS_BOUNDS = (1.0e-4, 2.0)
    OMEGA_BOUNDS = (0.05, 0.95)

    def __init__(self, MG, alpha, train_iter=6):
        super().__init__()
        self.alpha = alpha.detach().clone()
        self.train_iter = train_iter
        self.eval_iter = None
        self.M_cons = MG["M_free"].coalesce()
        self.K_orig = MG["S_free"].coalesce()
        self.lumped = MG["lumped"]
        self.R_list = [R.coalesce() for R in MG["R_free_list"]]
        self._mg_data = MG
        self.inv_w = self.lumped.reciprocal()
        self.mui = [3]
        for _ in self.R_list:
            self.mui.append(min(self.mui[-1] * 2, 12))

        dtype, device = self.lumped.dtype, self.lumped.device
        self.raw_stepsize = torch.nn.Parameter(torch.full(
            (train_iter, 1), raw_for_bounded(1.0, *self.STEP_BOUNDS),
            dtype=dtype, device=device,
        ))
        self.raw_Se = torch.nn.Parameter(isotropic_raw(
            1.0, *self.ELLIPTIC_BOUNDS, dtype=dtype, device=device,
        ))
        self.raw_c_m = torch.nn.Parameter(torch.tensor(
            raw_for_bounded(1.0, *self.MASS_BOUNDS), dtype=dtype, device=device,
        ))
        self.raw_omega = torch.nn.Parameter(torch.tensor(
            raw_for_bounded(0.5, *self.OMEGA_BOUNDS), dtype=dtype, device=device,
        ))

    @property
    def Se(self):
        return elliptic_tensor(self.raw_Se, *self.ELLIPTIC_BOUNDS)

    @property
    def c_m(self):
        return bounded_scalar(self.raw_c_m, *self.MASS_BOUNDS)

    @property
    def stepsize(self):
        return bounded_scalar(self.raw_stepsize, *self.STEP_BOUNDS)

    @property
    def omega(self):
        return bounded_scalar(self.raw_omega, *self.OMEGA_BOUNDS)

    @staticmethod
    def _diag(matrix):
        matrix = matrix.coalesce(); indices = matrix.indices(); values = matrix.values()
        result = torch.zeros(matrix.shape[0], dtype=values.dtype, device=values.device)
        mask = indices[0] == indices[1]
        return result.scatter_add(0, indices[0, mask], values[mask])

    def _build_hierarchy(self):
        stiffness = assemble_stiffness_from_Se(self.Se, self._mg_data)
        fine = (stiffness + self.c_m * self.alpha.rsqrt() * self.M_cons).coalesce()
        operators = galerkin_project(fine, self.R_list)
        smoothers = [self.omega / self._diag(A).clamp_min(1.0e-15) for A in operators]
        return operators, smoothers

    def _vcycle(self, rhs, operators, smoothers):
        residuals = [rhs]; corrections = []
        for level, prolongation in enumerate(self.R_list):
            e = residuals[level] * smoothers[level]
            for _ in range(self.mui[level] - 1):
                e = e + (residuals[level] - e @ operators[level]) * smoothers[level]
            corrections.append(e)
            residuals.append((residuals[level] - e @ operators[level]) @ prolongation)
        coarse = operators[-1].to_dense()
        corrections.append(torch.linalg.solve(coarse, residuals[-1].T).T)
        for level in reversed(range(len(self.R_list))):
            e = corrections[level] + corrections[level + 1] @ self.R_list[level].T
            for _ in range(self.mui[level]):
                e = e + (residuals[level] - e @ operators[level]) * smoothers[level]
            corrections[level] = e
        return corrections[0]

    def u_solver(self, u, p_over_alpha, lower, upper, iterations=1):
        """Apply projected Jacobi sweeps to the control subproblem."""
        for _ in range(iterations):
            u = torch.clamp(
                u - ((u + p_over_alpha) @ self.M_cons) * self.inv_w,
                min=lower, max=upper,
            )
        return u

    def single_layer(
        self, u, y, p, yd, f, lower, upper, iteration,
        *, operators=None, smoothers=None,
    ):
        """Apply one outer step, reusing ``operators`` and ``smoothers`` if given."""
        if operators is None or smoothers is None:
            operators, smoothers = self._build_hierarchy()
        u = self.u_solver(u, p / self.alpha, lower, upper)
        y = y - (y @ self.M_cons - p @ self.K_orig - yd @ self.M_cons) * self.inv_w
        correction = (u + f) @ self.M_cons - y @ self.K_orig
        correction = self._vcycle(correction, operators, smoothers)
        correction = self._vcycle(correction @ self.M_cons, operators, smoothers)
        p = p + self.stepsize[min(iteration, self.train_iter - 1)] * correction
        return u, y, p

    def forward(self, yd, f, lower, upper, **_):
        operators, smoothers = self._build_hierarchy()
        count = self.train_iter if self.training or self.eval_iter is None else self.eval_iter
        u = torch.zeros_like(f); y = torch.zeros_like(f); p = torch.zeros_like(f)
        for iteration in range(count):
            u, y, p = self.single_layer(
                u, y, p, yd, f, lower, upper, iteration,
                operators=operators, smoothers=smoothers,
            )
        return self.u_solver(
            u, p / self.alpha, lower, upper,
        )
