"""RB-DINO: Reduced Basis Derivative-Informed Neural Operator.

Architecture:
    G_θ = Φ ∘ φ_r ∘ Ψ^T

where:
  - Ψ ∈ ℝ^{D_in × r_U} : fixed input basis (encoder)
  - φ_r : ℝ^{r_U} → ℝ^{r_Y} : small trainable MLP in latent space
  - Φ ∈ ℝ^{D_out × r_Y} : fixed output basis (decoder)

For the (f, yd) → (y, p̃) operator, D_in = D_out = 2·n_free.
"""

from __future__ import annotations

import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np


class RB_DINO(nn.Module):
    """Reduced Basis DINO for the semilinear problem.

    Maps (f, yd) → (y, p̃) or (f, z) → y through a low-dimensional latent
    space. The first/last layers are fixed bases; only the inner MLP is trained.

    Parameters
    ----------
    Psi : (D_in, r_U) np.ndarray or Tensor
        Input basis.
    Phi : (D_out, r_Y) np.ndarray or Tensor
        Output basis.
    hidden_dim : int or list[int]
        Hidden layer sizes for the latent MLP.
    activation : str
        'gelu', 'relu', 'softplus' or 'tanh'.
    """

    def __init__(self, Psi, Phi, hidden_dim=256, activation='gelu'):
        super().__init__()
        if activation not in {'gelu', 'relu', 'softplus', 'tanh'}:
            raise ValueError(f'Unsupported activation: {activation}')

        Psi_t = torch.as_tensor(Psi, dtype=torch.float32)
        Phi_t = torch.as_tensor(Phi, dtype=torch.float32)
        self.register_buffer('Psi', Psi_t)  # (D_in, r_U)
        self.register_buffer('Phi', Phi_t)  # (D_out, r_Y)

        self.D_in = Psi_t.shape[0]
        self.D_out = Phi_t.shape[0]
        self.r_U = Psi_t.shape[1]
        self.r_Y = Phi_t.shape[1]

        if isinstance(hidden_dim, int):
            hidden_dims = [hidden_dim] * 3
        else:
            hidden_dims = list(hidden_dim)

        layers = []
        prev = self.r_U
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if activation == 'gelu':
                layers.append(nn.GELU())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'softplus':
                layers.append(nn.Softplus())
            else:
                layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, self.r_Y))
        self.latent_net = nn.Sequential(*layers)

        # Centering means, set by set_means
        self.register_buffer('input_mean', torch.zeros(1, self.D_in))
        self.register_buffer('output_mean', torch.zeros(1, self.D_out))

    def set_means(self, input_mean, output_mean):
        """Set centering means from training data."""
        self.input_mean = torch.as_tensor(input_mean, dtype=self.input_mean.dtype,
                                          device=self.input_mean.device).reshape(1, -1)
        self.output_mean = torch.as_tensor(output_mean, dtype=self.output_mean.dtype,
                                           device=self.output_mean.device).reshape(1, -1)

    def encode(self, x):
        """Project input → latent: z = Ψ^T (x - μ_in)."""
        x_centered = x - self.input_mean.to(x.device)
        return x_centered @ self.Psi.to(x.device)  # (B, r_U)

    def decode(self, z):
        """Reconstruct from latent: x̂ = Φ z + μ_out."""
        return z @ self.Phi.T.to(z.device) + self.output_mean.to(z.device)  # (B, D_out)

    def forward(self, x):
        """Apply x → encode → MLP → decode → x̂.

        Parameters
        ----------
        x : (B, D_in) — flattened (f, yd) in FEM free-DOF space

        Returns
        -------
        x̂ : (B, D_out) — flattened (y, p̃) in FEM free-DOF space
        """
        z = self.encode(x)             # (B, r_U)
        z = self.latent_net(z)         # (B, r_Y)
        return self.decode(z)          # (B, D_out)

    def forward_grid(self, f_grid, yd_grid, free_gi, free_gj):
        """Apply the model on grids: grid → FEM → latent → FEM → grid.

        Parameters
        ----------
        f_grid, yd_grid : (B, 33, 33)
        free_gi, free_gj : (n_free,)

        Returns
        -------
        y_grid, pt_grid : (B, 33, 33)
        """
        n_free = len(free_gi)
        if self.D_in != 2 * n_free or self.D_out != 2 * n_free:
            raise ValueError('forward_grid is only for (f,y_d)->(y,p_scaled) models; '
                             'use forward for source49 state operators')
        B, H, W = f_grid.shape
        # Grid interior → FEM flat (free_gi, free_gj are 0-based grid indices)
        f_fem = f_grid[:, free_gi, free_gj].reshape(B, -1)
        yd_fem = yd_grid[:, free_gi, free_gj].reshape(B, -1)
        x = torch.cat([f_fem, yd_fem], dim=1).to(dtype=self.Psi.dtype)  # (B, D_in)
        x̂ = self.forward(x)  # (B, D_out)
        n_free = self.D_out // 2
        y_fem = x̂[:, :n_free]
        pt_fem = x̂[:, n_free:]
        # FEM → grid
        y_grid = torch.zeros(B, H, W, dtype=x.dtype, device=x.device)
        pt_grid = torch.zeros(B, H, W, dtype=x.dtype, device=x.device)
        y_grid[:, free_gi, free_gj] = y_fem
        pt_grid[:, free_gi, free_gj] = pt_fem
        return y_grid, pt_grid

    def compute_latent_jacobian(self, x):
        """Compute Jacobian of the latent mapping.

        Returns ∂φ_r(z)/∂z at z = Ψ^T(x - μ_in), shape (B, r_Y, r_U).
        """
        from torch.func import vmap, jacfwd
        z = self.encode(x)  # (B, r_U)
        jac = vmap(jacfwd(self.latent_net))(z)  # (B, r_Y, r_U)
        return jac

    def compute_full_jacobian(self, x):
        """Compute the full Jacobian ∂G_θ/∂x = Φ · J_latent · Ψ^T, (B, D_out, D_in)."""
        J_latent = self.compute_latent_jacobian(x)  # (B, r_Y, r_U)
        Phi = self.Phi.to(x.device)  # (D_out, r_Y)
        Psi = self.Psi.to(x.device)  # (D_in, r_U)
        # Φ @ J_latent @ Ψ^T → (D_out, r_Y) @ (B, r_Y, r_U) @ (r_U, D_in)
        J = torch.einsum('or,bru,iu->boi', Phi, J_latent, Psi)
        return J

    def reduced_jacobian_loss(self, x, J_rr_ref, lambda_jac=0.01):
        """Return the reduced Jacobian matching loss.

        L_jac = λ * (1/N) Σ_i ||J_latent(x_i) - J_rr(x_i)||²_F

        with ||·||²_F the sum of squared entries, not divided by the matrix size.

        Parameters
        ----------
        x : (B, D_in)
        J_rr_ref : (B, r_Y, r_U) — pre-computed reference reduced Jacobians
        lambda_jac : float — weight λ

        Returns
        -------
        loss : scalar — (1/B) Σ_i ||J_diff_i||²_F, scaled by λ
        """
        J_latent = self.compute_latent_jacobian(x)  # (B, r_Y, r_U)
        diff = J_latent - J_rr_ref.to(x.device)
        # Frobenius norm squared per sample: sum over all (j,k)
        per_sample_frob2 = diff.pow(2).sum(dim=(1, 2))  # (B,)
        return lambda_jac * per_sample_frob2.mean()
