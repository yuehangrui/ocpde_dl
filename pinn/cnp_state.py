r"""CNP: constrained neural parameterization for state-constrained OCPs.

The state is parametrized by an ansatz that is feasible by construction, and
the control is reconstructed from the PDE::

    u = G(y) = ∂_t y − Δy + a₀·y   [parabolic]

The training loss is the objective J(y, u) on the collocation set; there are
no KKT residuals, multipliers or penalty parameters.  Bilateral bounds
ya ≤ y ≤ yb are enforced by an STE hard clamp with exact BC/IC.
"""

from __future__ import annotations

import time
import torch
from torch import nn


def _mlp(in_dim, hidden_dim=64, n_layers=6, out_dim=1):
    layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
    for _ in range(n_layers - 1):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class CNPParabolicState(nn.Module):
    r"""CNP for parabolic state-constrained OCP on Ω = (a,b)² × (0,T).

    State constraint:  ya ≤ y(x,t) ≤ yb   (bilateral).

    Ansatz (STE clamp, exact BC/IC)::

        y₀(x,t) = w(x)·N(x,t;θ)·(t−t₀) + y_ini(x)   ← satisfies BC + IC
        y(x,t)  = clamp(y₀, ya, yb)                   ← STE hard clamp

    The PDE is ∂_t y − Δy + a₀·y = u with a₀ ∈ {0, 1}.
    """

    def __init__(self, Ex, hidden_dim=64, n_layers=6, reaction=True):
        super().__init__()
        self.y_net = _mlp(3, hidden_dim, n_layers, 1)
        self.Ex = Ex
        self._reaction = reaction    # a₀=1 for Ex1, 0 for Ex2
        self._ya = Ex.ya
        self._yb = Ex.yb
        self._w = lambda x: (
            (x[:, :1] - Ex.a) * (Ex.b - x[:, :1])
            * (x[:, 1:2] - Ex.c) * (Ex.d - x[:, 1:2])
        ) * 16.0

    def y_raw(self, x):
        """Return the unclamped state with hard BC and IC."""
        w = self._w(x)
        N = self.y_net(x)
        y_ini = self.Ex.y_ini_fun(x).reshape(-1, 1)
        return w * N * (x[:, 2:3] - self.Ex.t0) * 2.0 + y_ini

    def forward(self, x):
        """y(x,t) ∈ [ya, yb], y|∂Ω = 0, y(t₀) = y₀.

        Hard clamp in the forward pass, straight-through (identity) gradient.
        """
        y0 = self.y_raw(x)
        ya = self._ya
        yb = self._yb
        y_clamped = torch.clamp(y0, min=ya, max=yb)
        return y0 + (y_clamped - y0).detach()

    def laplace_partial_t(self, f, x):
        """Return (Δf, ∂f/∂t) via double autograd."""
        df = torch.autograd.grad(
            f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]
        d2f_x1 = torch.autograd.grad(
            df[:, :1], x, grad_outputs=torch.ones_like(df[:, :1]),
            create_graph=True)[0][:, :1]
        d2f_x2 = torch.autograd.grad(
            df[:, 1:2], x, grad_outputs=torch.ones_like(df[:, 1:2]),
            create_graph=True)[0][:, 1:2]
        laplace = d2f_x1 + d2f_x2
        partial_t = df[:, 2:3]
        return laplace, partial_t

    def control(self, x):
        """u = ∂_t y − Δy + a₀·y  (a₀=1 for Ex1, 0 for Ex2)."""
        y_val = self.forward(x)
        lap_y, dy_dt = self.laplace_partial_t(y_val, x)
        u = dy_dt - lap_y
        if self._reaction:
            u = u + y_val
        return u

    def loss(self, x):
        """J = ½‖y − yd‖² + α/2·‖u‖²."""
        y_val = self.forward(x)
        u_val = self.control(x)
        yd = self.Ex.yd_fun(x).reshape(-1, 1)
        alpha = self.Ex.alpha.to(dtype=x.dtype)
        j_data = 0.5 * ((y_val - yd) ** 2).mean()
        j_reg = 0.5 * alpha * (u_val ** 2).mean()
        return j_data + j_reg


def train_cnp(model, x_full, Ex,
              n_adam=10000, n_bfgs=1000,
              adam_batch=None, bfgs_batch=None,
              quiet=False, verbose=True,
              warmup_lr=1e-4, n_warmup=500):
    r"""Train CNP by direct minimisation of J(y, u).

    Stages: Adam warmup at ``warmup_lr``, Adam at lr 1e-3 with gradient
    clipping, then L-BFGS.
    """
    n_total = x_full.shape[0]
    device = x_full.device
    use_full_adam = (adam_batch is None or adam_batch >= n_total)
    use_full_bfgs = (bfgs_batch is None or bfgs_batch >= n_total)
    history = []

    def _mk_batch(full):
        if full:
            return x_full.detach().requires_grad_(True)
        idx = torch.randint(0, n_total, (adam_batch,), device=device)
        return x_full[idx].detach().requires_grad_(True)

    if n_warmup > 0:
        opt_w = torch.optim.Adam(model.parameters(), lr=warmup_lr)
        for t in range(n_warmup):
            opt_w.zero_grad()
            xb = _mk_batch(use_full_adam)
            loss = model.loss(xb)
            loss.backward()
            opt_w.step()
            history.append(loss.item())
        if verbose and not quiet:
            print(f"  Warmup {n_warmup} (lr={warmup_lr}): J={history[-1]:.6e}")

    opt_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    for t in range(n_adam):
        opt_adam.zero_grad()
        xb = _mk_batch(use_full_adam)
        loss = model.loss(xb)
        if torch.isnan(loss) or loss > 1e6:
            if verbose: print(f"  Adam {t+1:5d}/{n_adam}: J=NaN, skipping step")
            history.append(float('nan'))
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt_adam.step()
        history.append(loss.item())
        if verbose and not quiet and (t + 1) % max(1, n_adam // 10) == 0:
            print(f"  Adam {t+1:5d}/{n_adam}: J={loss.item():.6e}")

    torch.manual_seed(42)
    if use_full_bfgs:
        x_bfgs = x_full.detach().requires_grad_(True)
    else:
        idx_bfgs = torch.randint(0, n_total, (bfgs_batch,), device=device)
        x_bfgs = x_full[idx_bfgs].detach().requires_grad_(True)

    opt_bfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=n_bfgs,
        tolerance_grad=1e-9, tolerance_change=1e-9,
        history_size=100, line_search_fn="strong_wolfe")

    def closure():
        opt_bfgs.zero_grad()
        loss_val = model.loss(x_bfgs)
        loss_val.backward()
        return loss_val

    opt_bfgs.step(closure)
    final_loss = model.loss(x_bfgs).detach()
    if verbose:
        print(f"  BFGS complete.  Final J: {final_loss.item():.6e}")

    return history


