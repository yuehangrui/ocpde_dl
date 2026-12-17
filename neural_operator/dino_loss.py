"""Physics-informed and Jacobian-matching losses for DINO training.

Provides two loss modules for training FNO-based DINO surrogates
on semilinear unconstrained OCP:

- ``GridKKTLoss`` — KKT optimality residuals via conv-based Laplacian
- ``ReducedJacobianLoss`` — reduced-basis Jacobian matching
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_laplacian_kernel(h: float, dtype=torch.float32):
    """Return the (1, 1, 3, 3) conv2d kernel of the 5-point stencil of -Δ, spacing h."""
    w = torch.tensor([[[[0., -1., 0.],
                        [-1., 4., -1.],
                        [0., -1., 0.]]]], dtype=dtype) / (h * h)
    return w


class GridKKTLoss(nn.Module):
    """KKT optimality residual loss for semilinear unconstrained OCP on a grid.

    Residuals are evaluated at interior points only; the Laplacian is a
    5-point-stencil conv2d.

    Parameters
    ----------
    alpha : float
        Regularization parameter.
    h : float
        Grid spacing (default 1/32 for a 33×33 grid on [0,1]²).
    """

    def __init__(self, alpha: float = 1e-3, h: float = 1.0 / 32.0):
        super().__init__()
        self.alpha = alpha
        self.h = h
        kernel = _make_laplacian_kernel(h, dtype=torch.float32)
        self.register_buffer("lap_kernel", kernel)

    def _neg_laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """Compute -Δu on all grid points via conv2d.

        Parameters
        ----------
        u : (B, C, H, W)

        Returns
        -------
        lap : (B, C, H, W)  — same shape, boundary rows/cols are polluted
        """
        # Group conv: each channel independently
        B, C, H, W = u.shape
        u_flat = u.reshape(B * C, 1, H, W)
        lap_flat = F.conv2d(u_flat, self.lap_kernel, padding=1)
        return lap_flat.reshape(B, C, H, W)

    def _interior(self, u: torch.Tensor) -> torch.Tensor:
        """Extract interior points (strip Dirichlet boundary)."""
        return u[:, :, 1:-1, 1:-1]

    def forward(self, y_pred, pt_pred, f, yd):
        """Compute KKT residual loss.

        Uses the FNO convention: p̃ = p / √α, so u = -p̃ / √α = -p/α.

        KKT residuals:
          R_state   = -Δy + y³ + p̃/√α - f
          R_adjoint = -Δp̃ + 3y²p̃ - (y - yd)/√α

        Parameters
        ----------
        y_pred : (B, C_y, H, W) or (B, 1, H, W)
            Predicted state.
        pt_pred : (B, C_pt, H, W) or (B, 1, H, W)
            Predicted scaled adjoint p̃ = p/√α.
        f : (B, C_f, H, W) or (B, 1, H, W)
            Source term.
        yd : (B, C_yd, H, W) or (B, 1, H, W)
            Desired state.

        Returns
        -------
        loss : scalar Tensor
            Mean squared KKT residual (averaged over batch & interior).
        """
        inv_sqrt_alpha = 1.0 / (self.alpha ** 0.5)

        # Ensure single-channel
        if y_pred.shape[1] > 1:
            y_pred = y_pred[:, 0:1]
        if pt_pred.shape[1] > 1:
            pt_pred = pt_pred[:, 1:2] if pt_pred.shape[1] >= 2 else pt_pred[:, 0:1]
        if f.shape[1] > 1:
            f = f[:, 0:1]
        if yd.shape[1] > 1:
            yd = yd[:, 1:2] if yd.shape[1] >= 2 else yd[:, 0:1]

        # Interior
        y_int = self._interior(y_pred)
        pt_int = self._interior(pt_pred)
        f_int = self._interior(f)
        yd_int = self._interior(yd)

        # Laplacian (full grid → extract interior)
        lap_y = self._interior(self._neg_laplacian(y_pred))
        lap_pt = self._interior(self._neg_laplacian(pt_pred))

        R_state = lap_y + y_int ** 3 + pt_int * inv_sqrt_alpha - f_int
        R_adj = lap_pt + 3.0 * y_int ** 2 * pt_int - (y_int - yd_int) * inv_sqrt_alpha

        return R_state.pow(2).mean() + R_adj.pow(2).mean()

    @torch.no_grad()
    def residuals(self, y_pred, pt_pred, f, yd):
        """Return raw residual norms for diagnostics (no grad)."""
        inv_sqrt_alpha = 1.0 / (self.alpha ** 0.5)
        if y_pred.shape[1] > 1:
            y_pred = y_pred[:, 0:1]
        if pt_pred.shape[1] > 1:
            pt_pred = pt_pred[:, 1:2] if pt_pred.shape[1] >= 2 else pt_pred[:, 0:1]
        if f.shape[1] > 1:
            f = f[:, 0:1]
        if yd.shape[1] > 1:
            yd = yd[:, 1:2] if yd.shape[1] >= 2 else yd[:, 0:1]

        y_int = self._interior(y_pred)
        pt_int = self._interior(pt_pred)
        f_int = self._interior(f)
        yd_int = self._interior(yd)
        lap_y = self._interior(self._neg_laplacian(y_pred))
        lap_pt = self._interior(self._neg_laplacian(pt_pred))

        R_state = lap_y + y_int ** 3 + pt_int * inv_sqrt_alpha - f_int
        R_adj = lap_pt + 3.0 * y_int ** 2 * pt_int - (y_int - yd_int) * inv_sqrt_alpha

        return (
            R_state.pow(2).mean().item(),
            R_adj.pow(2).mean().item(),
        )


class ReducedJacobianLoss(nn.Module):
    """Reduced-basis Jacobian matching loss.

    Projects model derivatives along r_U random unit input directions onto Φ
    and compares autograd with central differences of the same model.

    Parameters
    ----------
    output_basis : OutputPCABasis
        Pre-computed output PCA basis Φ ∈ ℝ^{n_int × r_Y}.
    input_basis : InputPCABasis or InputDISBasis
        Input PCA/DIS basis; only its rank r_U is used.
    lambda_jac : float
        Weight for the Jacobian term in the combined loss.
    eps : float
        Finite-difference step for reference JVP computation.
    """

    def __init__(self, output_basis, input_basis, lambda_jac=0.1, eps=1e-3):
        super().__init__()
        self.output_basis = output_basis
        self.input_basis = input_basis
        self.lambda_jac = lambda_jac
        self.eps = eps

    def _grid_to_flat(self, x):
        """(B, C, H, W) → (B, C*n_interior), interior only."""
        B, C, H, W = x.shape
        return x[:, :, 1:-1, 1:-1].reshape(B, C * (H - 2) * (W - 2))

    def _flat_to_grid(self, x_flat, H=33, W=33):
        """(B, C*n_interior) → (B, C, H, W) with zero boundary."""
        B, D = x_flat.shape
        n_int = (H - 2) * (W - 2)
        C = D // n_int
        out = torch.zeros(B, C, H, W, dtype=x_flat.dtype, device=x_flat.device)
        out[:, :, 1:-1, 1:-1] = x_flat.reshape(B, C, H - 2, W - 2)
        return out

    def _jvp_model(self, model, inp, v_flat):
        """Jacobian-vector product of model w.r.t. input, via autodiff.

        inp: (B, 2, H, W) input
        v_flat: (B, D) direction in flattened interior space
        Returns: (B, D_out) J·v in flattened interior space
        """
        B, _, H, W = inp.shape
        D = v_flat.shape[1]
        n_int = (H - 2) * (W - 2)
        C_out = D // n_int  # should be 2

        # Build grid perturbation
        v_grid = torch.zeros(B, 2, H, W, dtype=inp.dtype, device=inp.device)
        v_f = v_flat[:, :n_int].reshape(B, 1, H - 2, W - 2)
        v_yd = v_flat[:, n_int:].reshape(B, 1, H - 2, W - 2)
        v_grid[:, 0:1, 1:-1, 1:-1] = v_f
        v_grid[:, 1:2, 1:-1, 1:-1] = v_yd

        inp_sep = inp.detach().requires_grad_(True)
        out = model(inp_sep)  # (B, 2, H, W)
        out_flat = self._grid_to_flat(out)  # (B, 2*n_int)

        grad_outputs = v_grid
        jvp, = torch.autograd.grad(
            outputs=out,
            inputs=inp_sep,
            grad_outputs=v_grid,
            create_graph=False,
            retain_graph=False,
        )
        return self._grid_to_flat(jvp)  # (B, 2*n_int)

    def forward(self, model, f_in, yd_in, f_ref, yd_ref, y_ref, pt_ref):
        """Compute reduced Jacobian matching loss.

        Parameters
        ----------
        model : nn.Module
            FNO model (callable).
        f_in, yd_in : (B, 1, H, W)
            Current batch inputs.
        f_ref, yd_ref, y_ref, pt_ref : (B, 1, H, W)
            Unused; the reference is a central difference of ``model``.
        """
        B = f_in.shape[0]
        device = f_in.device
        dtype = f_in.dtype
        H, W = f_in.shape[2], f_in.shape[3]
        n_int = (H - 2) * (W - 2)
        D_in = 2 * n_int
        D_out = 2 * n_int

        Phi = self.output_basis.Phi.to(device=device, dtype=torch.float64)
        Psi = self.input_basis.Psi.to(device=device, dtype=torch.float64)
        r_Y = Phi.shape[1]
        r_U = Psi.shape[1]

        # r_U random probe directions per sample
        Omega = torch.randn(B, r_U, D_in, dtype=torch.float64, device=device)
        Omega = Omega / (torch.linalg.norm(Omega, dim=2, keepdim=True) + 1e-30)

        inp = torch.cat([f_in, yd_in], dim=1).to(dtype=dtype)  # (B, 2, H, W)

        J_pred = torch.zeros(B, r_Y, r_U, dtype=torch.float64, device=device)

        for j in range(r_U):
            v_flat = Omega[:, j, :]  # (B, D_in)
            jvp = self._jvp_model(model, inp, v_flat)  # (B, D_out) in float32
            # Project: Phi^T @ jvp = (r_Y, B)
            jvp_proj = (jvp.to(torch.float64) @ Phi).T  # (r_Y, B)
            J_pred[:, :, j] = jvp_proj.T  # (B, r_Y)

        # Reference: central differences of the same model
        J_ref = torch.zeros(B, r_Y, r_U, dtype=torch.float64, device=device)
        eps = self.eps

        with torch.no_grad():
            for j in range(r_U):
                v_flat = Omega[:, j, :]
                v_grid = torch.zeros(B, 2, H, W, dtype=dtype, device=device)
                v_f = v_flat[:, :n_int].reshape(B, 1, H - 2, W - 2)
                v_yd = v_flat[:, n_int:].reshape(B, 1, H - 2, W - 2)
                v_grid[:, 0:1, 1:-1, 1:-1] = v_f
                v_grid[:, 1:2, 1:-1, 1:-1] = v_yd

                inp_p = (inp + eps * v_grid.to(dtype=dtype)).to(dtype=dtype)
                inp_m = (inp - eps * v_grid.to(dtype=dtype)).to(dtype=dtype)

                out_p = model(inp_p)
                out_m = model(inp_m)
                diff = (self._grid_to_flat(out_p) - self._grid_to_flat(out_m)) / (2.0 * eps)
                jvp_ref_proj = (diff.to(torch.float64) @ Phi).T  # (r_Y, B)
                J_ref[:, :, j] = jvp_ref_proj.T

        # Frobenius norm on reduced matrices
        diff = J_pred - J_ref  # (B, r_Y, r_U)
        loss_jac = (diff ** 2).sum(dim=(1, 2)).mean() / (r_Y * r_U)

        return self.lambda_jac * loss_jac
