"""Reduced objectives of the semilinear OCP in the source coefficients z."""

import numpy as np
import torch

from data_gen._semilinear_ncg import SemilinearFEM
from rb_dino.state_jvp import LumpedReactionFEM


class GoldOCPSolver:
    """Discrete reference objective for f + sum_i z_i*source_i.

    ``f_fem`` and rows of ``source_fem`` are nodal values. Their mass projection
    is applied exactly once here.
    """

    def __init__(self, mg, f_fem, yd_fem, source_fem, device="cuda", *, lumped_reaction_cg=False, alpha=0.0):
        self.mg = mg
        self.device = torch.device(device)
        self.dtype = torch.float64
        self.n_free = mg.n_free
        self.alpha = float(alpha)
        self.source_fem = np.asarray(source_fem, dtype=np.float64)
        self.f_fem = np.asarray(f_fem, dtype=np.float64)
        self.yd_fem = np.asarray(yd_fem, dtype=np.float64)
        self.n_sources = self.source_fem.shape[0]
        self.solver = (
            LumpedReactionFEM(mg, self.device) if lumped_reaction_cg
            else SemilinearFEM.from_hierarchy(mg)
        )
        self.forcing_load = self.solver.mass @ self.f_fem
        self.f_t = torch.as_tensor(self.f_fem, device=self.device, dtype=self.dtype)
        self.yd_t = torch.as_tensor(self.yd_fem, device=self.device, dtype=self.dtype)
        self.src_t = torch.as_tensor(
            self.source_fem, device=self.device, dtype=self.dtype
        )
        self.K_sp = mg.S_free.to(self.device)
        self.M_sp = mg.M_free.to(self.device)

    def solve_state(self, z_np):
        control = np.asarray(z_np, dtype=np.float64) @ self.source_fem
        return self.solver.solve_state(self.forcing_load, control)

    def solve_adjoint(self, y_t):
        state = y_t.detach().cpu().numpy().reshape(-1)
        adjoint = self.solver.solve_adjoint(state, self.yd_fem)
        return torch.as_tensor(adjoint, device=self.device, dtype=self.dtype).reshape(
            -1, 1
        )

    def objective(self, z_np):
        """Return the objective plus (α/2)||z||² and its exact discrete gradient."""
        state = self.solve_state(z_np)
        error = state - self.yd_fem
        objective = 0.5 * error @ (self.solver.mass @ error)
        adjoint = self.solver.solve_adjoint(state, self.yd_fem)
        gradient = self.source_fem @ (self.solver.mass @ adjoint)
        z = np.asarray(z_np, dtype=np.float64)
        return float(objective) + 0.5 * self.alpha * float(z @ z), gradient + self.alpha * z


class SurrogateOCPSolver:
    """RB-DINO state objective plus (α/2)||z||² and its gradient in z."""

    def __init__(self, model, f_fem, yd_fem, M_free, device="cuda", *, alpha=0.0):
        self.model = model
        self.device = torch.device(device)
        self.dtype = next(model.parameters()).dtype
        self.alpha = float(alpha)
        self.f_t = torch.as_tensor(f_fem, device=self.device, dtype=self.dtype)
        self.yd_t = torch.as_tensor(yd_fem, device=self.device, dtype=self.dtype)
        self.mass = M_free.to(device=self.device, dtype=self.dtype)
        self.n_sources = model.D_in - self.f_t.numel()
        if self.n_sources < 1 or model.D_out != self.yd_t.numel():
            raise ValueError(
                "Expected a state operator (f,z)->y with compatible dimensions"
            )

    def objective(self, z_np):
        coefficients = torch.as_tensor(
            z_np, device=self.device, dtype=self.dtype
        ).requires_grad_(True)
        inputs = torch.cat([self.f_t, coefficients]).unsqueeze(0)
        state = self.model(inputs).squeeze(0)
        error = (state - self.yd_t).unsqueeze(1)
        objective = 0.5 * (error * torch.sparse.mm(self.mass, error)).sum()
        gradient = torch.autograd.grad(objective, coefficients)[0]
        z = np.asarray(z_np, dtype=np.float64)
        return float(objective.detach()) + 0.5 * self.alpha * float(z @ z), gradient.detach().cpu().numpy().astype(
            np.float64
        ) + self.alpha * z
