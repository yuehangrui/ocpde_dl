"""DeepONet for semi-linear elliptic optimal control.

Maps (f, yd) on sensor points → (y, u, p) on the same points using a
branch-trunk architecture.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn


class _Branch(nn.Module):
    def __init__(self, n_in, hidden, latent):
        super().__init__()
        layers = []
        p = n_in
        for h in hidden:
            layers.extend([nn.Linear(p, h), nn.Tanh()])
            p = h
        layers.append(nn.Linear(p, latent))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _Trunk(nn.Module):
    def __init__(self, hidden, latent, out_dim=1):
        super().__init__()
        layers = []
        p = 2
        for h in hidden:
            layers.extend([nn.Linear(p, h), nn.Tanh()])
            p = h
        layers.append(nn.Linear(p, latent * out_dim))
        self.net = nn.Sequential(*layers)
        self.latent_dim = latent
        self.out_dim = out_dim

    def forward(self, x):
        return self.net(x).reshape(-1, self.out_dim, self.latent_dim)


class _FourierEmbedding(nn.Module):
    """Random Fourier feature embedding for trunk coordinates.

    phi(x) = [sin(2π B x), cos(2π B x)]  where B_{ij} ~ N(0, σ²).

    Parameters
    ----------
    in_dim : int
        Input spatial dimension (2 for 2D).
    n_freq : int
        Number of Fourier frequencies M.
    sigma : float
        Standard deviation of Gaussian frequency matrix.
    """

    def __init__(self, in_dim=2, n_freq=64, sigma=1.0):
        super().__init__()
        B = torch.randn(n_freq, in_dim) * sigma
        self.register_buffer("B", B)
        self.out_dim = 2 * n_freq  # sin + cos for each frequency

    def forward(self, x):
        proj = 2.0 * np.pi * (x @ self.B.T)  # (N, n_freq)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class _FEDONetTrunk(nn.Module):
    """Trunk network with Fourier feature pre-embedding.

    Input x (2D) → FourierEmbedding → MLP → (out_dim, latent).
    """

    def __init__(self, hidden, latent, out_dim=1, n_freq=64, sigma=1.0):
        super().__init__()
        self.embed = _FourierEmbedding(in_dim=2, n_freq=n_freq, sigma=sigma)
        layers = []
        p = self.embed.out_dim  # 2 * n_freq
        for h in hidden:
            layers.extend([nn.Linear(p, h), nn.Tanh()])
            p = h
        layers.append(nn.Linear(p, latent * out_dim))
        self.net = nn.Sequential(*layers)
        self.latent_dim = latent
        self.out_dim = out_dim

    def forward(self, x):
        xf = self.embed(x)
        return self.net(xf).reshape(-1, self.out_dim, self.latent_dim)


class DeepONet(nn.Module):
    """Deep Operator Network for elliptic OCP: (f, yd) → (y, u, p_scaled).

    Parameters
    ----------
    n_sensors : int
        Number of sensor points (FEM free DOFs or grid points).
    latent_dim : int
        Latent (branch/trunk) dimension.
    branch_hidden : list[int]
        Hidden layer sizes for branch net.
    trunk_hidden : list[int]
        Hidden layer sizes for trunk net.
    alpha : float
        Regularization parameter for PDE scaling.
    branch_mode : {"additive", "joint"}
        "additive": separate f and y_d branches whose latents are summed;
        "joint": one branch on the concatenated sensors [f, y_d].
    out_dim : int
        Number of output channels of the trunk (3: y, u, p_scaled; 2: y, p_scaled).
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, branch_mode="additive", out_dim=3):
        super().__init__()
        p = latent_dim
        if branch_mode not in ("additive", "joint"):
            raise ValueError("branch_mode must be 'additive' or 'joint'")
        self.branch_mode = branch_mode
        if branch_mode == "joint":
            self.branch = _Branch(2 * n_sensors, branch_hidden, p)
        else:
            self.branch_f = _Branch(n_sensors, branch_hidden, p)
            self.branch_yd = _Branch(n_sensors, branch_hidden, p)
        self.trunk = _Trunk(trunk_hidden, p, out_dim=out_dim)
        self.alpha = alpha

    def latent(self, f_s, yd_s):
        if self.branch_mode == "joint":
            return self.branch(torch.cat([f_s, yd_s], dim=-1))
        return self.branch_f(f_s) + self.branch_yd(yd_s)

    def forward(self, f_s, yd_s, x):
        """Evaluate at spatial coordinates x.

        Parameters
        ----------
        f_s : (B, n_sensors)
        yd_s : (B, n_sensors)
        x : (M, 2)

        Returns
        -------
        out : (B, M, out_dim)
        """
        b = self.latent(f_s, yd_s)
        t = self.trunk(x)  # (M, out_dim, latent)
        out = torch.einsum('bp,nop->bno', b, t)
        # Hard Dirichlet BC for y
        xc, yc = x[:, 0], x[:, 1]
        out[:, :, 0] *= (xc * (1 - xc) * yc * (1 - yc)) * 16
        return out

    def pde_residuals(self, latent_b, f_sub, yd_sub, x_sub, max_chunk=128):
        """Compute PDE residuals at a subset of sensor points."""
        B, M = f_sub.shape[0], x_sub.shape[0]
        b = latent_b
        device = f_sub.device
        alpha = self.alpha

        lap_y = torch.zeros(B, M, device=device, dtype=f_sub.dtype)
        lap_ps = torch.zeros(B, M, device=device, dtype=f_sub.dtype)

        for i in range(0, M, max_chunk):
            end = min(i + max_chunk, M)
            xc = x_sub[i:end].requires_grad_(True)
            b_rep = b.unsqueeze(1).expand(-1, xc.shape[0], -1).reshape(-1, b.shape[-1])
            xf = xc.repeat(B, 1)
            t = self.trunk(xf)
            out = torch.einsum('bp,bop->bo', b_rep, t)
            bc = (xc[:, 0] * (1 - xc[:, 0]) * xc[:, 1] * (1 - xc[:, 1])) * 16
            out[:, 0] *= bc.repeat(B)

            for ch, lap_out in [(0, lap_y), (2, lap_ps)]:
                val = out[:, ch]
                d1 = torch.autograd.grad(val, xf, torch.ones_like(val), create_graph=True)[0]
                dxx = torch.autograd.grad(d1[:, 0], xf, torch.ones_like(d1[:, 0]), create_graph=True)[0][:, 0]
                dyy = torch.autograd.grad(d1[:, 1], xf, torch.ones_like(d1[:, 1]), create_graph=True)[0][:, 1]
                lap_out[:, i:end] = (dxx + dyy).reshape(B, -1)

        t_full = self.trunk(x_sub)
        out_full = torch.einsum('bp,nop->bno', b, t_full)
        bc = (x_sub[:, 0] * (1 - x_sub[:, 0]) * x_sub[:, 1] * (1 - x_sub[:, 1])) * 16
        out_full[:, :, 0] *= bc.unsqueeze(0)
        y_pred, u_pred, ps_pred = out_full[:, :, 0], out_full[:, :, 1], out_full[:, :, 2]

        sa = np.sqrt(alpha)
        r_state = -lap_y + y_pred**3 - f_sub + ps_pred
        r_adj = sa * (-lap_ps + 3 * y_pred**2 * ps_pred) + (-y_pred + yd_sub) / sa
        r_grad = u_pred + ps_pred
        return r_state, r_adj, r_grad


class FEDONet(DeepONet):
    """FEDONet: DeepONet whose trunk maps coordinates through random Fourier
    (sin/cos) features before the MLP.

    Parameters
    ----------
    n_sensors : int
        Number of sensor points.
    latent_dim : int
        Latent (branch/trunk) dimension.
    branch_hidden : list[int]
        Hidden layer sizes for branch net.
    trunk_hidden : list[int]
        Hidden layer sizes for trunk net (after Fourier embedding).
    alpha : float
        Regularization parameter.
    n_freq : int
        Number of Fourier frequencies (default 64).
    sigma : float
        Std of Gaussian frequency matrix (default 1.0).
    """

    def __init__(self, n_sensors, latent_dim=100,
                 branch_hidden=(128, 128, 128), trunk_hidden=(128, 128, 128),
                 alpha=1e-3, n_freq=64, sigma=1.0, branch_mode="additive", out_dim=3):
        super().__init__(n_sensors, latent_dim, branch_hidden, trunk_hidden, alpha,
                         branch_mode=branch_mode, out_dim=out_dim)
        self.trunk = _FEDONetTrunk(trunk_hidden, latent_dim, out_dim=out_dim,
                                    n_freq=n_freq, sigma=sigma)
