"""Dimension reduction bases for DINO training.

Provides three basis types for reduced Jacobian matching:

- ``OutputPCABasis`` — PCA on (y, p̃) samples
- ``InputPCABasis``  — PCA on (f, yd) samples
- ``InputDISBasis``  — Derivative-informed subspace via randomized SVD of
                        finite-difference Jacobian actions of a model

All classes operate on flattened interior-grid vectors (31×31 = 961 points
per channel for the default 33×33 grid).
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np


def _flatten_grid(x: torch.Tensor) -> torch.Tensor:
    """Convert grid tensor to (B, C*H*W).

    Accepts (B, C, H, W), (B, H, W), or (B, n_interior).
    If H=W=33, interior-only extraction yields (B, C*961) by stripping
    the Dirichlet boundary.  Otherwise flattens the full grid.
    """
    if x.ndim == 2:
        return x  # already flat (B, D)
    if x.ndim == 3:
        # (B, H, W) → add channel dim
        x = x.unsqueeze(1)  # (B, 1, H, W)
    B, C, H, W = x.shape
    if H == 33 and W == 33:
        return x[:, :, 1:-1, 1:-1].reshape(B, C * 31 * 31)
    return x.reshape(B, C * H * W)


def _unflatten_grid(x: torch.Tensor, H=33, W=33) -> torch.Tensor:
    """Inverse of _flatten_grid: (B, C*961) → (B, C, H, W) with zero boundary."""
    if x.ndim >= 4:
        return x
    B, D = x.shape
    interior_H = H - 2 if H == 33 else H
    interior_W = W - 2 if W == 33 else W
    C = D // (interior_H * interior_W)
    out = torch.zeros(B, C, H, W, dtype=x.dtype, device=x.device)
    if H == 33:
        out[:, :, 1:-1, 1:-1] = x.reshape(B, C, interior_H, interior_W)
    else:
        out = x.reshape(B, C, H, W)
    return out


class OutputPCABasis:
    """PCA on stacked (y, p̃) training samples.

    Builds a joint basis Φ ∈ ℝ^{(2·n_interior) × r_Y} that captures the
    dominant modes of the output distribution.

    Parameters
    ----------
    y_samples : (N, H, W) or (N, n_interior) np.ndarray or Tensor
        Reference state samples.
    pt_samples : (N, H, W) or (N, n_interior) np.ndarray or Tensor
        Reference scaled-adjoint samples (p̃ = p/α).
    r_Y : int
        Number of output basis vectors to retain (default 30).
    """

    def __init__(self, y_samples, pt_samples, r_Y=30):
        y_t = torch.as_tensor(y_samples, dtype=torch.float64)
        pt_t = torch.as_tensor(pt_samples, dtype=torch.float64)

        y_flat = _flatten_grid(y_t)   # (N, n_interior)
        pt_flat = _flatten_grid(pt_t)  # (N, n_interior)
        N, n_int = y_flat.shape

        # Stack columns [y | p̃] → (N, 2*n_int) for joint PCA
        X = torch.cat([y_flat, pt_flat], dim=1)  # (N, 2*n_int)

        self.mean = X.mean(dim=0, keepdim=True)  # (1, 2*n_int)
        Xc = X - self.mean

        U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
        # Vt: (min(N, 2*n_int), 2*n_int)

        self.r_Y = min(r_Y, Vt.shape[0])
        self.Phi = Vt[:self.r_Y, :].T  # (2*n_int, r_Y)
        self.singular_values = S[:self.r_Y].cpu().numpy()
        self.n_interior = n_int

        # Variance explained
        total_var = (S ** 2).sum().item()
        retained_var = (S[:self.r_Y] ** 2).sum().item()
        self.variance_explained = retained_var / (total_var + 1e-30)

    def encode(self, y, pt):
        """Project (y, p̃) → reduced coordinates z ∈ ℝ^{r_Y}.

        Parameters
        ----------
        y, pt : (B, H, W) or (B, n_interior)
        """
        y_f = _flatten_grid(torch.as_tensor(y, dtype=torch.float64))
        pt_f = _flatten_grid(torch.as_tensor(pt, dtype=torch.float64))
        n_int = y_f.shape[1]

        # Stack columns → subtract joint mean → project
        stacked = torch.cat([y_f, pt_f], dim=1)  # (B, 2*n_int)
        centered = stacked - self.mean.to(stacked.device)
        return centered @ self.Phi.to(stacked.device)  # (B, r_Y)

    def decode(self, z, H=33, W=33):
        """Reconstruct (y, p̃) from reduced coordinates z."""
        rec = z @ self.Phi.T.to(z.device) + self.mean.to(z.device)  # (B, 2*n_int)
        n_int = self.n_interior
        y_rec = _unflatten_grid(rec[:, :n_int], H, W)
        pt_rec = _unflatten_grid(rec[:, n_int:], H, W)
        return y_rec, pt_rec

    def to(self, device):
        """Move tensors to device."""
        self.mean = self.mean.to(device)
        self.Phi = self.Phi.to(device)
        return self


class InputPCABasis:
    """PCA on stacked (f, yd) training samples.

    Builds a joint basis Ψ ∈ ℝ^{(2·n_interior) × r_U} for the input space.

    Parameters
    ----------
    f_samples : (N, H, W) or (N, n_interior)
    yd_samples : (N, H, W) or (N, n_interior)
    r_U : int
    """

    def __init__(self, f_samples, yd_samples, r_U=30):
        f_t = torch.as_tensor(f_samples, dtype=torch.float64)
        yd_t = torch.as_tensor(yd_samples, dtype=torch.float64)

        f_flat = _flatten_grid(f_t)
        yd_flat = _flatten_grid(yd_t)
        N, n_int = f_flat.shape

        # Stack columns [f | yd] → (N, 2*n_int) for joint PCA
        X = torch.cat([f_flat, yd_flat], dim=1)  # (N, 2*n_int)
        self.mean = X.mean(dim=0, keepdim=True)
        Xc = X - self.mean

        U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)

        self.r_U = min(r_U, Vt.shape[0])
        self.Psi = Vt[:self.r_U, :].T  # (2*n_int, r_U)
        self.singular_values = S[:self.r_U].cpu().numpy()
        self.n_interior = n_int

        total_var = (S ** 2).sum().item()
        retained_var = (S[:self.r_U] ** 2).sum().item()
        self.variance_explained = retained_var / (total_var + 1e-30)

    def encode(self, f, yd):
        """Project (f, yd) → reduced input coordinates."""
        f_f = _flatten_grid(torch.as_tensor(f, dtype=torch.float64))
        yd_f = _flatten_grid(torch.as_tensor(yd, dtype=torch.float64))
        stacked = torch.cat([f_f, yd_f], dim=1)  # (B, 2*n_int)
        centered = stacked - self.mean.to(stacked.device)
        return centered @ self.Psi.to(stacked.device)  # (B, r_U)

    def decode(self, z, H=33, W=33):
        """Reconstruct (f, yd) from reduced coordinates."""
        rec = z @ self.Psi.T.to(z.device) + self.mean.to(z.device)  # (B, 2*n_int)
        n_int = self.n_interior
        f_rec = _unflatten_grid(rec[:, :n_int], H, W)
        yd_rec = _unflatten_grid(rec[:, n_int:], H, W)
        return f_rec, yd_rec

    def to(self, device):
        self.mean = self.mean.to(device)
        self.Psi = self.Psi.to(device)
        return self


class InputDISBasis:
    """Derivative-informed input basis via randomized SVD of Jacobian actions.

    Computes Ψ_{r_U} by randomized SVD on the linearized forward map
    J = ∂(y,p̃)/∂(f,yd).  The action J·v is approximated by central finite
    differences through a (pre-trained) FNO model.

    Parameters
    ----------
    model : nn.Module
        Pre-trained FNO model (used only for J·v actions).  Must accept
        (B, 2, H, W) input and return (B, 2, H, W) output.
    f_samples : (N, H, W) or (N, n_interior)
    yd_samples : (N, H, W) or (N, n_interior)
    r_U : int
        Target rank for DIS basis (default 20).
    n_random : int
        Number of random probe vectors for randomized SVD (default 50).
    eps : float
        Finite-difference step size (default 1e-4).
    """

    def __init__(self, model, f_samples, yd_samples, r_U=20, n_random=50,
                 eps=1e-4):
        device = next(model.parameters()).device
        dtype = torch.float64

        f_t = torch.as_tensor(f_samples, dtype=dtype, device=device)
        yd_t = torch.as_tensor(yd_samples, dtype=dtype, device=device)

        # Ensure 4D grid format (B, 1, H, W) → stack to (B, 2, H, W)
        if f_t.ndim == 3:
            f_t = f_t.unsqueeze(1)     # (N, H, W) → (N, 1, H, W)
        if yd_t.ndim == 3:
            yd_t = yd_t.unsqueeze(1)

        N = f_t.shape[0]
        H, W = f_t.shape[2], f_t.shape[3]
        n_interior = (H - 2) * (W - 2) if H == 33 else H * W
        D = 2 * n_interior  # total input dim

        self.n_interior = n_interior
        self.H, self.W = H, W

        # Randomized SVD: Y = J @ Omega, Omega ~ N(0, I) with unit columns
        n_random = min(n_random, D)
        Omega = torch.randn(D, n_random, dtype=dtype, device=device)
        Omega = Omega / torch.linalg.norm(Omega, dim=0, keepdim=True)

        Y = torch.zeros(D, n_random, dtype=dtype, device=device)

        model.eval()
        sample_idx = torch.randint(0, N, (n_random,), device=device)

        with torch.no_grad():
            for j in range(n_random):
                idx = sample_idx[j]
                v = Omega[:, j]  # (D,)
                Y[:, j] = self._jvp(model, f_t[idx:idx+1], yd_t[idx:idx+1],
                                    v, eps)

        Q, _ = torch.linalg.qr(Y)  # (D, n_random)

        # B = Q^T @ J @ Omega2 with fresh probes Omega2
        n_oversample = min(n_random + 10, D)
        Omega2 = torch.randn(D, n_oversample, dtype=dtype, device=device)
        Omega2 = Omega2 / torch.linalg.norm(Omega2, dim=0, keepdim=True)

        Y2 = torch.zeros(D, n_oversample, dtype=dtype, device=device)
        sample_idx2 = torch.randint(0, N, (n_oversample,), device=device)
        for j in range(n_oversample):
            idx = sample_idx2[j]
            v = Omega2[:, j]
            Y2[:, j] = self._jvp(model, f_t[idx:idx+1], yd_t[idx:idx+1],
                                 v, eps)

        B = Q.T @ Y2  # (n_random, n_oversample)
        Ub, Sb, Vtb = torch.linalg.svd(B, full_matrices=False)

        self.r_U = min(r_U, Sb.shape[0])
        self.Psi = (Q @ Ub[:, :self.r_U])  # (D, r_U)
        self.singular_values = Sb[:self.r_U].cpu().numpy()

        total_s = (Sb ** 2).sum().item()
        retained_s = (Sb[:self.r_U] ** 2).sum().item()
        self.singular_value_ratio = retained_s / (total_s + 1e-30)

        self._mask = None

    def _jvp(self, model, f_in, yd_in, v, eps):
        """Jacobian-vector product via central finite differences.

        v ∈ ℝ^{D} with D = 2*n_interior.
        """
        B = f_in.shape[0]
        H, W = self.H, self.W
        n_int = self.n_interior
        device = f_in.device
        dtype = f_in.dtype

        # v → grid perturbation [dv_f, dv_yd] each (1, 1, 31, 31) with zero bc
        v_f = v[:n_int].reshape(1, 1, H-2, W-2)
        v_yd = v[n_int:].reshape(1, 1, H-2, W-2)

        dv_f = torch.zeros(1, 1, H, W, dtype=dtype, device=device)
        dv_yd = torch.zeros(1, 1, H, W, dtype=dtype, device=device)
        dv_f[:, :, 1:-1, 1:-1] = v_f.to(dtype=dtype)
        dv_yd[:, :, 1:-1, 1:-1] = v_yd.to(dtype=dtype)

        perturb = torch.cat([dv_f, dv_yd], dim=1)  # (1, 2, H, W)

        inp_plus = torch.cat([f_in, yd_in], dim=1) + eps * perturb
        inp_minus = torch.cat([f_in, yd_in], dim=1) - eps * perturb

        out_plus = model(inp_plus)
        out_minus = model(inp_minus)

        diff = (out_plus - out_minus) / (2.0 * eps)  # (1, 2, H, W)

        # Flatten interior
        diff_f = diff[:, :, 1:-1, 1:-1].reshape(-1)
        return diff_f.to(dtype=torch.float64)

    def encode(self, f, yd):
        """Project (f, yd) to reduced DIS coordinates."""
        f_f = _flatten_grid(torch.as_tensor(f, dtype=torch.float64))
        yd_f = _flatten_grid(torch.as_tensor(yd, dtype=torch.float64))
        stacked = torch.cat([f_f, yd_f], dim=1)  # (B, 2*n_int)
        return stacked @ self.Psi.to(stacked.device)  # (B, r_U)

    def to(self, device):
        self.Psi = self.Psi.to(device)
        return self
