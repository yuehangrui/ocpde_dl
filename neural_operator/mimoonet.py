"""MIMOONet: Multi-Input Multi-Output Operator Network for OCP.

Maps problem data (f, yd) → KKT solution (y, p̃) of the unconstrained OCP:
  - y(x)  = Σ_k branch_yf(f)_k · branch_yd(yd)_k · m_k(x)
  - p̃(x) = Σ_k branch_pf(f)_k · branch_pd(yd)_k · m_k(x)
  - m_k(x): one trunk shared by y and p̃; u = -p̃/√α
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn

from neural_operator.deeponet import _Branch, _Trunk, _FourierEmbedding, _FEDONetTrunk


class MIMOONet(nn.Module):
    """MIMOONet for unconstrained elliptic OCP: (f, yd) → (y, p̃).

    Parameters
    ----------
    n_sensors : int
        Number of sensor points (grid points or FEM DOFs).
    latent_dim : int
        Latent dimension q (number of trunk basis functions).
    branch_hidden : list[int]
        Hidden layer sizes for the branch nets.
    trunk_hidden : list[int]
        Hidden layer sizes for the shared trunk net.
    alpha : float
        Regularization parameter.
    branch_mode : {"independent", "shared_split"}
        "independent": 4 branch nets (f/y_d for the y and p coefficients);
        "shared_split": one f and one y_d encoder, each split into two groups.
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, branch_mode="independent"):
        super().__init__()
        q = latent_dim
        self._build_branches(n_sensors, branch_hidden, q, branch_mode)

        # 1 shared trunk: m_k(x), k=1..q  (same basis for y and p)
        self.trunk = _Trunk(trunk_hidden, q, out_dim=1)
        self.alpha = alpha

    def _build_branches(self, n_sensors, branch_hidden, q, branch_mode):
        if branch_mode not in ("independent", "shared_split"):
            raise ValueError("branch_mode must be 'independent' or 'shared_split'")
        self.branch_mode = branch_mode
        self.latent_dim = q
        if branch_mode == "shared_split":
            # Two encoders; the 2q outputs split into y- and p-coefficient groups
            self.branch_f = _Branch(n_sensors, branch_hidden, 2 * q)
            self.branch_y_d = _Branch(n_sensors, branch_hidden, 2 * q)
        else:
            self.branch_yf = _Branch(n_sensors, branch_hidden, q)   # f  → y-coeff
            self.branch_yd = _Branch(n_sensors, branch_hidden, q)   # yd → y-coeff
            self.branch_pf = _Branch(n_sensors, branch_hidden, q)   # f  → p-coeff
            self.branch_pd = _Branch(n_sensors, branch_hidden, q)   # yd → p-coeff

    def _coefficients(self, f_s, yd_s):
        """Multiplicative branch fusion → (b_y, b_p), each (B, q)."""
        if self.branch_mode == "shared_split":
            c = (self.branch_f(f_s).reshape(-1, 2, self.latent_dim)
                 * self.branch_y_d(yd_s).reshape(-1, 2, self.latent_dim))
            return c[:, 0], c[:, 1]
        return (self.branch_yf(f_s) * self.branch_yd(yd_s),
                self.branch_pf(f_s) * self.branch_pd(yd_s))

    def forward(self, f_s, yd_s, x):
        """Evaluate MIMOONet at spatial coordinates x.

        Parameters
        ----------
        f_s : (B, n_sensors)
            Source term values at sensor points.
        yd_s : (B, n_sensors)
            Desired state values at sensor points.
        x : (M, 2)
            Query coordinates on [0,1]².

        Returns
        -------
        out : (B, M, 2)
            Channel 0 = state y, Channel 1 = scaled adjoint p̃ = p/√α.
        """
        # Multiplicative branch fusion
        b_y, b_p = self._coefficients(f_s, yd_s)   # (B, q) each

        # Shared trunk basis: (M, 1, q) → (M, q)
        t = self.trunk(x).squeeze(1)  # (M, q)

        # Tensor product: Σ_k b_k · m_k(x)  → (B, M)
        y_out = torch.einsum('bq,mq->bm', b_y, t)
        p_out = torch.einsum('bq,mq->bm', b_p, t)

        out = torch.stack([y_out, p_out], dim=-1)  # (B, M, 2)

        # Hard Dirichlet BC for state y
        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16

        return out

    def pde_residuals(self, f_sub, yd_sub, x_sub, max_chunk=128):
        """Compute KKT PDE residuals for physics-informed loss.

        Semilinear case on [0,1]² with zero Dirichlet BC:
          R_state = -Δy + y³ + p̃/√α - f
          R_adj   = -Δp̃ + 3y²p̃ - (y - yd)/√α

        Parameters
        ----------
        f_sub : (B, M)
        yd_sub : (B, M)
        x_sub : (M, 2)

        Returns
        -------
        r_state, r_adj : (B, M) each
        """
        B, M = f_sub.shape[0], x_sub.shape[0]
        device = f_sub.device
        sa = np.sqrt(self.alpha) if isinstance(self.alpha, float) else self.alpha.sqrt()

        # Pre-compute branch coefficients (independent of x)
        b_y, b_p = self._coefficients(f_sub, yd_sub)  # (B, q) each

        lap_y = torch.zeros(B, M, device=device, dtype=f_sub.dtype)
        lap_ps = torch.zeros(B, M, device=device, dtype=f_sub.dtype)

        for i in range(0, M, max_chunk):
            end = min(i + max_chunk, M)
            xc = x_sub[i:end].requires_grad_(True)

            t_chunk = self.trunk(xc).squeeze(1)  # (chunk, q)
            y_chunk = torch.einsum('bq,mq->bm', b_y, t_chunk)  # (B, chunk)
            p_chunk = torch.einsum('bq,mq->bm', b_p, t_chunk)

            # Dirichlet BC on y
            bc = (xc[:, 0] * (1 - xc[:, 0]) * xc[:, 1] * (1 - xc[:, 1])) * 16
            y_chunk = y_chunk * bc.unsqueeze(0)

            # Laplacian via autograd
            xf = xc.repeat(B, 1)
            for ch, (val_fn, lap_out) in enumerate([
                (lambda: y_chunk, lap_y),
                (lambda: p_chunk, lap_ps),
            ]):
                v = val_fn()
                v_flat = v.reshape(-1)
                d1 = torch.autograd.grad(v_flat, xf, torch.ones_like(v_flat),
                                         create_graph=True)[0]
                dxx = torch.autograd.grad(d1[:, 0], xf, torch.ones_like(d1[:, 0]),
                                          create_graph=True)[0][:, 0]
                dyy = torch.autograd.grad(d1[:, 1], xf, torch.ones_like(d1[:, 1]),
                                          create_graph=True)[0][:, 1]
                lap_out[:, i:end] = (dxx + dyy).reshape(B, -1)

        # Full forward for residual evaluation (no grad needed here)
        with torch.no_grad():
            pred = self.forward(f_sub, yd_sub, x_sub)
            y_pred = pred[:, :, 0]
            pt_pred = pred[:, :, 1]

        inv_sa = 1.0 / sa
        r_state = -lap_y + y_pred**3 + pt_pred * inv_sa - f_sub
        r_adj = -lap_ps + 3.0 * y_pred**2 * pt_pred - (y_pred - yd_sub) * inv_sa

        return r_state, r_adj


class MIMOFEDONet(MIMOONet):
    """MIMO-FEDONet: MIMOONet whose shared trunk applies random Fourier features
    to the coordinates.

    Parameters
    ----------
    n_sensors : int
    latent_dim : int
    branch_hidden : list[int]
    trunk_hidden : list[int]
    alpha : float
    n_freq : int
        Number of Fourier frequencies (default 64).
    sigma : float
        Std of Gaussian frequency matrix (default 1.0).
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, n_freq=64, sigma=1.0, branch_mode="independent"):
        # Skip MIMOONet.__init__, build manually
        nn.Module.__init__(self)
        q = latent_dim
        self._build_branches(n_sensors, branch_hidden, q, branch_mode)

        # Fourier-embedded shared trunk (out_dim=1: shared basis)
        self.trunk = _FEDONetTrunk(trunk_hidden, q, out_dim=1,
                                   n_freq=n_freq, sigma=sigma)
        self.alpha = alpha


def _smoke_test():
    """Verify forward pass shapes and gradient flow."""
    print("MIMOONet smoke test...")
    B, M, q = 4, 1089, 56
    n_sensors = M  # 33×33 grid

    model = MIMOONet(n_sensors, latent_dim=q,
                     branch_hidden=[128, 128],
                     trunk_hidden=[128, 128], alpha=1e-3)

    f_s = torch.randn(B, n_sensors)
    yd_s = torch.randn(B, n_sensors)
    x = torch.rand(M, 2)

    out = model(f_s, yd_s, x)
    assert out.shape == (B, M, 2), f"Expected (4, 1089, 2), got {out.shape}"
    print(f"  forward shape: {out.shape} ✓")

    loss = out.sum()
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    n_grads = sum(p.grad is not None for p in model.parameters())
    print(f"  params: {n_params:,},  grad_params: {n_grads} ✓")

    model_fe = MIMOFEDONet(n_sensors, latent_dim=q,
                           branch_hidden=[128, 128],
                           trunk_hidden=[128, 128], alpha=1e-3)
    out2 = model_fe(f_s, yd_s, x)
    assert out2.shape == (B, M, 2), f"Expected (4, 1089, 2), got {out2.shape}"
    print(f"  MIMO-FEDONet forward shape: {out2.shape} ✓")
    print("All tests passed!\n")


if __name__ == "__main__":
    _smoke_test()
