"""Finite-unrolling adaptive inexact Uzawa solvers."""

from __future__ import annotations

from collections.abc import Callable
from timeit import default_timer as timer

import torch

from .active_set import (
    apply_projected_diagonal,
    cumulative_prolongations,
    projected_dense_matrices,
    projected_diagonal,
)
from .node_assembly import assemble_stiffness_from_Se, galerkin_project
from .parameterization import (
    bounded_scalar,
    elliptic_tensor,
    isotropic_raw,
    raw_for_bounded,
)


class AdaptiveUzawaBase(torch.nn.Module):
    """Adaptive Uzawa with exact sample-wise active-set Galerkin terms.

    ``variant`` is one of ``model``, ``h1``, ``h2`` or ``h3``.  The finite
    unrolling uses five PPA/PCG steps per outer iteration.
    """

    ELLIPTIC_BOUNDS = (0.25, 4.0)
    STEP_BOUNDS = (1.0e-4, 1.999)
    COEFF_BOUNDS = (1.0e-6, 2.0)
    OMEGA_BOUNDS = (0.05, 0.95)

    def __init__(self, MG: dict, alpha: torch.Tensor, train_iter: int = 6, *, variant: str):
        super().__init__()
        if variant not in {"model", "h1", "h2", "h3"}:
            raise ValueError(f"unknown adaptive variant: {variant}")
        self.variant = variant
        self.alpha = alpha.detach().clone()
        self.train_iter = train_iter
        self.eval_iter: int | None = None

        self.M_cons = MG["M_free"].coalesce()
        self.K_orig = MG["S_free"].coalesce()
        self.lumped = MG["lumped"]
        self.R_list = [R.coalesce() for R in MG["R_free_list"]]
        self.level = len(self.R_list)
        self._mg_data = MG
        self.inv_w = self.lumped.reciprocal()
        self.mui = [3]
        for _ in range(self.level):
            self.mui.append(min(self.mui[-1] * 2, 12))

        self._C_lv = cumulative_prolongations(self.R_list)
        n_fine = self.lumped.numel()
        idx = torch.arange(n_fine, device=self.lumped.device)
        W_fine = torch.sparse_coo_tensor(
            torch.stack((idx, idx)), self.lumped, (n_fine, n_fine),
            dtype=self.lumped.dtype, device=self.lumped.device,
        ).coalesce()
        self._W_lv = galerkin_project(W_fine, self.R_list)

        if variant in {"h1", "h2", "h3"}:
            raw_step = raw_for_bounded(1.0, *self.STEP_BOUNDS)
            self.raw_stepsize = torch.nn.Parameter(torch.full(
                (train_iter, 1), raw_step, dtype=self.lumped.dtype,
                device=self.lumped.device,
            ))
        if variant in {"h2", "h3"}:
            self.raw_Se = torch.nn.Parameter(isotropic_raw(
                1.0, *self.ELLIPTIC_BOUNDS,
                dtype=self.lumped.dtype, device=self.lumped.device,
            ))
            # chi0 = 0 is the model-based limit; the bounds require chi0 > 0.
            self.raw_chi0 = torch.nn.Parameter(torch.tensor(
                raw_for_bounded(1.0e-5, *self.COEFF_BOUNDS),
                dtype=self.lumped.dtype, device=self.lumped.device,
            ))
            self.raw_chi1 = torch.nn.Parameter(torch.tensor(
                raw_for_bounded(1.0, *self.COEFF_BOUNDS),
                dtype=self.lumped.dtype, device=self.lumped.device,
            ))
        if variant == "h3":
            self.raw_omega = torch.nn.Parameter(torch.tensor(
                raw_for_bounded(0.5, *self.OMEGA_BOUNDS),
                dtype=self.lumped.dtype, device=self.lumped.device,
            ))

    @property
    def Se(self) -> torch.Tensor:
        if self.variant in {"h2", "h3"}:
            return elliptic_tensor(self.raw_Se, *self.ELLIPTIC_BOUNDS)
        return torch.eye(2, dtype=self.lumped.dtype, device=self.lumped.device)

    @property
    def ce1(self) -> torch.Tensor:
        if self.variant in {"h2", "h3"}:
            return bounded_scalar(self.raw_chi0, *self.COEFF_BOUNDS)
        return torch.zeros((), dtype=self.lumped.dtype, device=self.lumped.device)

    @property
    def ce2(self) -> torch.Tensor:
        if self.variant in {"h2", "h3"}:
            return bounded_scalar(self.raw_chi1, *self.COEFF_BOUNDS)
        return torch.ones((), dtype=self.lumped.dtype, device=self.lumped.device)

    @property
    def stepsize(self) -> torch.Tensor:
        if self.variant in {"h1", "h2", "h3"}:
            return bounded_scalar(self.raw_stepsize, *self.STEP_BOUNDS)
        return torch.ones((self.train_iter, 1), dtype=self.lumped.dtype, device=self.lumped.device)

    @property
    def omega(self) -> torch.Tensor:
        if self.variant == "h3":
            return bounded_scalar(self.raw_omega, *self.OMEGA_BOUNDS)
        return torch.tensor(0.5, dtype=self.lumped.dtype, device=self.lumped.device)

    @staticmethod
    def _sparse_diag(matrix: torch.Tensor) -> torch.Tensor:
        matrix = matrix.coalesce()
        indices = matrix.indices()
        values = matrix.values()
        result = torch.zeros(matrix.shape[0], dtype=values.dtype, device=values.device)
        mask = indices[0] == indices[1]
        return result.scatter_add(0, indices[0, mask], values[mask])

    def _build_level_data(self, inactive: torch.Tensor):
        K_fine = assemble_stiffness_from_Se(self.Se, self._mg_data)
        K_lv = galerkin_project(K_fine, self.R_list)
        inv_sqrt_alpha = self.alpha.rsqrt()
        chi0 = self.ce1 * inv_sqrt_alpha
        active_fine = self.ce2 * inv_sqrt_alpha * inactive * self.lumped

        base_lv = [(K + chi0 * W).coalesce() for K, W in zip(K_lv, self._W_lv)]
        diag_lv = []
        for base, C in zip(base_lv, self._C_lv):
            diag_lv.append(self._sparse_diag(base) + projected_diagonal(active_fine, C))
        jacobi_lv = [self.omega / diagonal.clamp_min(1.0e-15) for diagonal in diag_lv]

        coarse_active = projected_dense_matrices(active_fine, self._C_lv[-1])
        coarse = base_lv[-1].to_dense().unsqueeze(0) + coarse_active
        return base_lv, active_fine, jacobi_lv, coarse

    def _apply_level(self, x, level, base_lv, active_fine):
        return x @ base_lv[level] + apply_projected_diagonal(
            x, active_fine, self._C_lv[level]
        )

    def V_fun(self, rhs, base_lv, active_fine, jacobi_lv, coarse):
        residuals = [rhs]
        corrections = []
        for level in range(self.level):
            jacobi = jacobi_lv[level]
            correction = residuals[level] * jacobi
            for _ in range(self.mui[level] - 1):
                correction = correction + (
                    residuals[level]
                    - self._apply_level(correction, level, base_lv, active_fine)
                ) * jacobi
            corrections.append(correction)
            fine_residual = residuals[level] - self._apply_level(
                correction, level, base_lv, active_fine
            )
            residuals.append(fine_residual @ self.R_list[level])

        coarse_rhs = residuals[-1].unsqueeze(-1)
        corrections.append(torch.linalg.solve(coarse, coarse_rhs).squeeze(-1))

        for level in reversed(range(self.level)):
            jacobi = jacobi_lv[level]
            correction = corrections[level] + corrections[level + 1] @ self.R_list[level].T
            for _ in range(self.mui[level]):
                correction = correction + (
                    residuals[level]
                    - self._apply_level(correction, level, base_lv, active_fine)
                ) * jacobi
            corrections[level] = correction
        return corrections[0]

    def u_solver(self, u, p_over_alpha, lower, upper, iterations: int = 5):
        for _ in range(iterations):
            residual = ((u + p_over_alpha) @ self.M_cons) * self.inv_w
            u = torch.clamp(u - residual, min=lower, max=upper)
        return u

    def pcg(self, rhs, x, iterations: int = 5):
        residual = rhs - x @ self.M_cons
        z = residual * self.inv_w
        direction = z
        rz = torch.sum(residual * z, dim=-1)
        eps = torch.finfo(rhs.dtype).eps
        for _ in range(iterations):
            Ad = direction @ self.M_cons
            denom = torch.sum(direction * Ad, dim=-1).clamp_min(eps)
            step = rz / denom
            x = x + step.unsqueeze(-1) * direction
            residual = residual - step.unsqueeze(-1) * Ad
            z = residual * self.inv_w
            rz_new = torch.sum(residual * z, dim=-1)
            beta = rz_new / rz.clamp_min(eps)
            direction = z + beta.unsqueeze(-1) * direction
            rz = rz_new
        return x

    def fixed_point_residuals(self, u, y, p, yd, lower, upper):
        """Return the projected-control and state fixed-point residuals."""
        p_over_alpha = p / self.alpha
        residual_u = ((u + p_over_alpha) @ self.M_cons) * self.inv_w
        mapped_u = torch.clamp(u - residual_u, min=lower, max=upper)
        rhs_y = p @ self.K_orig.T + yd @ self.M_cons
        residual_y = (rhs_y - y @ self.M_cons) * self.inv_w
        return mapped_u - u, residual_y

    def residual_stopped_primal(
        self, u, y, p, yd, lower, upper, *, sigma: float, max_inner: int,
    ):
        """Advance PPA and PCG per sample until the relative residual test holds.

        The test is ``norm <= sigma * initial_norm``.  Samples that meet it are
        frozen, so the returned counts are per-sample numbers of paired inner
        iterations; ``u_hat`` and ``y_hat`` apply one more fixed-point map.
        """
        if not 0.0 < sigma < 1.0:
            raise ValueError("sigma must lie strictly between zero and one")
        if max_inner < 1:
            raise ValueError("max_inner must be positive")

        residual_u0, residual_y0 = self.fixed_point_residuals(
            u, y, p, yd, lower, upper
        )
        initial_norm = torch.sqrt(
            self.alpha * torch.sum(self.lumped * residual_u0.square(), dim=-1)
            + torch.sum(self.lumped * residual_y0.square(), dim=-1)
        )
        target = sigma * initial_norm
        eps = torch.finfo(u.dtype).eps
        active = initial_norm > eps
        counts = torch.zeros(u.shape[0], dtype=torch.int64, device=u.device)

        rhs_y = p @ self.K_orig.T + yd @ self.M_cons
        cg_residual = rhs_y - y @ self.M_cons
        cg_z = cg_residual * self.inv_w
        cg_direction = cg_z.clone()
        cg_rz = torch.sum(cg_residual * cg_z, dim=-1)

        for inner in range(1, max_inner + 1):
            if not bool(active.any()):
                break
            mask = active.unsqueeze(-1)

            ppa_residual = ((u + p / self.alpha) @ self.M_cons) * self.inv_w
            u_candidate = torch.clamp(u - ppa_residual, min=lower, max=upper)
            u = torch.where(mask, u_candidate, u)

            Ad = cg_direction @ self.M_cons
            denominator = torch.sum(cg_direction * Ad, dim=-1)
            cg_valid = active & (cg_rz.abs() > eps) & (denominator.abs() > eps)
            cg_step = torch.zeros_like(cg_rz)
            cg_step[cg_valid] = cg_rz[cg_valid] / denominator[cg_valid]
            y_candidate = y + cg_step.unsqueeze(-1) * cg_direction
            next_residual = cg_residual - cg_step.unsqueeze(-1) * Ad
            next_z = next_residual * self.inv_w
            next_rz = torch.sum(next_residual * next_z, dim=-1)
            cg_beta = torch.zeros_like(cg_rz)
            cg_beta[cg_valid] = next_rz[cg_valid] / cg_rz[cg_valid]
            next_direction = next_z + cg_beta.unsqueeze(-1) * cg_direction
            y = torch.where(mask, y_candidate, y)
            cg_residual = torch.where(mask, next_residual, cg_residual)
            cg_z = torch.where(mask, next_z, cg_z)
            cg_direction = torch.where(mask, next_direction, cg_direction)
            cg_rz = torch.where(active, next_rz, cg_rz)

            residual_u, residual_y = self.fixed_point_residuals(
                u, y, p, yd, lower, upper
            )
            current_norm = torch.sqrt(
                self.alpha * torch.sum(self.lumped * residual_u.square(), dim=-1)
                + torch.sum(self.lumped * residual_y.square(), dim=-1)
            )
            converged = active & (current_norm <= target)
            counts[converged] = inner
            active = active & ~converged

        counts[active] = max_inner
        residual_u, residual_y = self.fixed_point_residuals(
            u, y, p, yd, lower, upper
        )
        final_norm = torch.sqrt(
            self.alpha * torch.sum(self.lumped * residual_u.square(), dim=-1)
            + torch.sum(self.lumped * residual_y.square(), dim=-1)
        )
        attained = final_norm <= target + 10.0 * eps
        return u + residual_u, y + residual_y, counts, attained

    def residual_stopped_layer(
        self, u, y, p, yd, f, lower, upper, iteration, *, sigma, max_inner,
    ):
        """Apply one outer iteration with residual-stopped inner solves."""
        step_index = min(iteration, self.train_iter - 1)
        u_hat, y_hat, counts, attained = self.residual_stopped_primal(
            u, y, p, yd, lower, upper, sigma=sigma, max_inner=max_inner
        )
        inactive = self._inactive_mask(u_hat, p, lower, upper).to(u.dtype)
        base_lv, active_fine, jacobi_lv, coarse = self._build_level_data(inactive)
        correction = (u_hat + f) @ self.M_cons - y_hat @ self.K_orig
        correction = self.V_fun(correction, base_lv, active_fine, jacobi_lv, coarse)
        correction = correction @ self.M_cons
        correction = self.V_fun(correction, base_lv, active_fine, jacobi_lv, coarse)
        p = p + self.stepsize[step_index] * correction
        return u_hat, y_hat, p, counts, attained

    def residual_stopped_forward(
        self, yd, f, lower, upper, *, outer_iterations=6, sigma=0.5,
        max_inner=100,
    ):
        """Run the residual-stopped iteration; return control and inner-work stats."""
        u = torch.zeros_like(f)
        y = torch.zeros_like(f)
        p = torch.zeros_like(f)
        counts = []
        attained = []
        for iteration in range(outer_iterations):
            u, y, p, inner_counts, inner_attained = self.residual_stopped_layer(
                u, y, p, yd, f, lower, upper, iteration,
                sigma=sigma, max_inner=max_inner,
            )
            counts.append(inner_counts)
            attained.append(inner_attained)
        final_u = self.u_solver(u, p / self.alpha, lower, upper)
        return final_u, torch.stack(counts, dim=1), torch.stack(attained, dim=1)

    def _inactive_mask(self, u, p, lower, upper):
        eta = -(self.alpha * u + p) @ self.M_cons
        active_lower = eta + (u - lower) < 0
        active_upper = eta + (u - upper) > 0
        return ~(active_lower | active_upper)

    def single_layer(self, u, y, p, yd, f, lower, upper, iteration):
        step_index = min(iteration, self.train_iter - 1)
        u = self.u_solver(u, p / self.alpha, lower, upper)
        y = self.pcg(p @ self.K_orig.T + yd @ self.M_cons, y)
        inactive = self._inactive_mask(u, p, lower, upper).to(u.dtype)
        base_lv, active_fine, jacobi_lv, coarse = self._build_level_data(inactive)
        correction = (u + f) @ self.M_cons - y @ self.K_orig
        correction = self.V_fun(correction, base_lv, active_fine, jacobi_lv, coarse)
        correction = correction @ self.M_cons
        correction = self.V_fun(correction, base_lv, active_fine, jacobi_lv, coarse)
        p = p + self.stepsize[step_index] * correction
        return u, y, p

    def forward(
        self, yd, f, lower, upper,
        ref_sol_free: torch.Tensor | None = None,
        norm_M: Callable | None = None,
        timeit: bool = False,
    ):
        iterations = self.train_iter if self.training or self.eval_iter is None else self.eval_iter
        u = torch.zeros_like(f)
        y = torch.zeros_like(f)
        p = torch.zeros_like(f)
        if ref_sol_free is None or norm_M is None:
            for iteration in range(iterations):
                u, y, p = self.single_layer(u, y, p, yd, f, lower, upper, iteration)
            return self.u_solver(u, p / self.alpha, lower, upper)

        relative = torch.zeros(iterations, dtype=f.dtype, device=f.device)
        absolute = torch.zeros_like(relative)
        elapsed = torch.zeros_like(relative) if timeit else None
        start = timer()
        for iteration in range(iterations):
            u, y, p = self.single_layer(u, y, p, yd, f, lower, upper, iteration)
            reconstructed = self.u_solver(u, p / self.alpha, lower, upper)
            absolute[iteration] = norm_M(reconstructed - ref_sol_free).mean()
            relative[iteration] = (
                norm_M(reconstructed - ref_sol_free) / norm_M(ref_sol_free).clamp_min(1.0e-15)
            ).mean()
            if elapsed is not None:
                elapsed[iteration] = timer() - start
        if elapsed is not None:
            return reconstructed, relative, absolute, elapsed
        return self.u_solver(u, p / self.alpha, lower, upper), relative, absolute
