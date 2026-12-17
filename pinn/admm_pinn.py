r"""ADMM-PINN: alternating direction method of multipliers with PINNs.

At each ADMM outer iteration the u-subproblem (an unconstrained OCP) is solved
by training a PINN on its KKT conditions, warm-started from the previous
iteration's weights.

ADMM decoupling
---------------
The control-constrained OCP is reformulated with an auxiliary variable z::

    min  J(y, u) + I_{U_ad}(z)   s.t.   PDE(y, u) = 0,   u = z

Augmented Lagrangian::

    L_β(u, z, λ) = J(y, u) + I_{U_ad}(z) - ⟨λ, u−z⟩ + (β/2)‖u−z‖²

ADMM three-step iteration:

1. **u-subproblem** (unconstrained OCP → PINN):
   u^{k+1} = argmin_u L_β(u, z^k, λ^k)  s.t. PDE(y, u)=0

2. **z-update** (closed-form projection):
   z^{k+1} = P_{U_ad}(u^{k+1} − λ^k/β)

3. **λ-update** (dual ascent):
   λ^{k+1} = λ^k − β(u^{k+1} − z^{k+1})

The u-subproblem KKT gradient condition gives the u-reconstruction::

    u = (β z^k + λ^k − α p̃) / (α + β)          [elliptic / parabolic]
    u = (β z^k + λ^k + α p̃ − e_z) / (α + β)    [semilinear, code convention]
"""

from __future__ import annotations

import math
import time
import torch
from torch import nn


def admm_error_elliptic(model, Ex, z_loc, lam_loc, beta):
    r"""Build the error_fun(xb, Ex) of the elliptic ADMM u-subproblem.

    ADMM u-reconstruction::

        u = (β z + λ − α p̃) / (α + β)

    State residual:   −Δy − u − f = 0
    Adjoint residual: (−α Δp̃ − y + y_d) / √α = 0
    """
    alpha = Ex.alpha

    def error_fun(xb, _Ex):
        y_val = model.y(xb)
        p_tilde = model.p(xb)

        u_admm = (beta * z_loc + lam_loc - alpha * p_tilde) / (alpha + beta)

        state_err = (
            -model.laplace(y_val, xb)
            - Ex.f_fun(xb).reshape(-1, 1)
            - u_admm
        )

        # Adjoint (gradient-balanced)
        sqrt_alpha = torch.sqrt(alpha)
        adjoint_err = (
            -alpha * model.laplace(p_tilde, xb)
            - y_val
            + Ex.yd_fun(xb).reshape(-1, 1)
        ) / sqrt_alpha

        return torch.cat((state_err, adjoint_err), dim=0)

    return error_fun


def admm_error_parabolic(model, Ex, z_loc, lam_loc, beta):
    r"""Build the error_fun(xb, Ex) of the parabolic ADMM u-subproblem.

    ADMM u-reconstruction::

        u = (β z + λ − α p̃) / (α + β)

    State residual:   ∂_t y − Δy − u − f = 0
    Adjoint residual: (−α ∂_t p̃ − α Δp̃ − y + y_d) / √α = 0
    """
    alpha = Ex.alpha

    def error_fun(xb, _Ex):
        y_val = model.y(xb)
        p_tilde = model.p(xb)

        y_xx, y_t = model.laplace_partial_t(y_val, xb)
        p_tilde_xx, p_tilde_t = model.laplace_partial_t(p_tilde, xb)

        u_admm = (beta * z_loc + lam_loc - alpha * p_tilde) / (alpha + beta)

        state_err = (
            y_t - y_xx
            - Ex.f_fun(xb).reshape(-1, 1)
            - u_admm
        )

        # Adjoint (gradient-balanced)
        sqrt_alpha = torch.sqrt(alpha)
        adjoint_err = (
            -alpha * p_tilde_t - alpha * p_tilde_xx
            - y_val
            + Ex.yd_fun(xb).reshape(-1, 1)
        ) / sqrt_alpha

        return torch.cat((state_err, adjoint_err), dim=0)

    return error_fun


def admm_error_semilinear(model, Ex, z_loc, lam_loc, beta,
                          ez_loc=None, state_weight=10.0):
    r"""Build the error_fun(xb, Ex) of the semilinear ADMM u-subproblem.

    ADMM u-reconstruction (code convention, same sign as u = p̃ − e_z/α)::

        u = (β z + λ + α p̃ − e_z) / (α + β)

    State residual:   ∂_t y − Δy + R(y) − u − f = 0   (× state_weight)
    Adjoint residual: (−α ∂_t p̃ − α Δp̃ + α R'(y)p̃ − y + y_d) / √α = 0
    """
    alpha = Ex.alpha

    def error_fun(xb, _Ex):
        y_val = model.y(xb)
        p_tilde = model.p(xb)

        y_xx, y_t = model.laplace_partial_t(y_val, xb)
        p_tilde_xx, p_tilde_t = model.laplace_partial_t(p_tilde, xb)

        Ry = y_val * (y_val - 0.25) * (y_val + 1.0)
        Rpy = (3.0 * y_val ** 2 + 1.5 * y_val - 0.25) * p_tilde

        u_admm = (
            beta * z_loc + lam_loc + alpha * p_tilde - ez_loc
        ) / (alpha + beta)

        sw = torch.tensor(state_weight, device=xb.device, dtype=xb.dtype)
        state_err = sw * (
            y_t - y_xx + Ry
            - Ex.f_fun(xb).reshape(-1, 1)
            - u_admm
        )

        # Adjoint (gradient-balanced)
        sqrt_alpha = torch.sqrt(alpha)
        adjoint_err = (
            -alpha * p_tilde_t - alpha * p_tilde_xx + alpha * Rpy
            - y_val
            + Ex.yd_fun(xb).reshape(-1, 1)
        ) / sqrt_alpha

        return torch.cat((state_err, adjoint_err), dim=0)

    return error_fun


def train_admm_inner(model, x_full, Ex, z_full, lam_full, beta,
                     error_factory,
                     n_adam=2000, n_bfgs=500,
                     adam_batch=None, bfgs_batch=None,
                     ez_full=None, state_weight=10.0,
                     quiet=False):
    r"""Train PINN for one ADMM u-subproblem (warm-start from current weights).

    Parameters
    ----------
    model : nn.Module
        PINN model.  Trained in-place; weights persist after return.
    x_full : Tensor (N, d)
        Full collocation grid.
    Ex : problem object
    z_full, lam_full : Tensor (N, 1)
        Current z^k and λ^k on the full collocation grid.
    beta : float or Tensor
        ADMM penalty parameter.
    error_factory : callable
        One of ``admm_error_elliptic``, ``admm_error_parabolic``,
        ``admm_error_semilinear``.
    n_adam, n_bfgs : int
        Adam epochs and BFGS max_iter for this inner solve.
    adam_batch, bfgs_batch : int or None
        Mini-batch sizes.  None → full batch.
    ez_full : Tensor (N, 1) or None
        Precomputed e_z field (semilinear only).
    state_weight : float
        State:adjoint loss weight (semilinear only).
    quiet : bool
        Suppress per-epoch logging.
    """
    n_total = x_full.shape[0]
    device = x_full.device
    loss_fn = nn.MSELoss()

    opt_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    use_full_adam = (adam_batch is None or adam_batch >= n_total)

    for t in range(n_adam):
        opt_adam.zero_grad()

        if use_full_adam:
            xb = x_full.detach().requires_grad_(True)
            kwargs = dict(model=model, Ex=Ex, z_loc=z_full,
                          lam_loc=lam_full, beta=beta)
        else:
            idx = torch.randint(0, n_total, (adam_batch,), device=device)
            xb = x_full[idx].detach().requires_grad_(True)
            kwargs = dict(model=model, Ex=Ex, z_loc=z_full[idx],
                          lam_loc=lam_full[idx], beta=beta)

        if ez_full is not None:
            kwargs['ez_loc'] = (ez_full if use_full_adam
                                else ez_full[idx])
            kwargs['state_weight'] = state_weight

        ef = error_factory(**kwargs)
        error = ef(xb, Ex)
        loss = loss_fn(error, torch.zeros_like(error))
        loss.backward()
        opt_adam.step()

        if not quiet and (t + 1) % max(1, n_adam // 10) == 0:
            print(f"    Adam {t + 1:5d}/{n_adam}: loss={loss.item():.6e}")

    gen = torch.Generator(device=device).manual_seed(42)
    use_full_bfgs = (bfgs_batch is None or bfgs_batch >= n_total)

    if use_full_bfgs:
        x_bfgs = x_full.detach().requires_grad_(True)
        kwargs_bfgs = dict(model=model, Ex=Ex, z_loc=z_full,
                           lam_loc=lam_full, beta=beta)
    else:
        idx_bfgs = torch.randint(0, n_total, (bfgs_batch,), device=device, generator=gen)
        x_bfgs = x_full[idx_bfgs].detach().requires_grad_(True)
        kwargs_bfgs = dict(model=model, Ex=Ex, z_loc=z_full[idx_bfgs],
                           lam_loc=lam_full[idx_bfgs], beta=beta)

    if ez_full is not None:
        kwargs_bfgs['ez_loc'] = (ez_full if use_full_bfgs
                                 else ez_full[idx_bfgs])
        kwargs_bfgs['state_weight'] = state_weight

    ef_bfgs = error_factory(**kwargs_bfgs)

    opt_bfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=n_bfgs,
        tolerance_grad=1e-9,
        tolerance_change=1e-9,
        history_size=100,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt_bfgs.zero_grad()
        err = ef_bfgs(x_bfgs, Ex)
        loss = loss_fn(err, torch.zeros_like(err))
        loss.backward()
        return loss

    opt_bfgs.step(closure)

    final_error = ef_bfgs(x_bfgs, Ex)
    final_mse = (final_error ** 2).mean().detach()
    print(f"    BFGS complete.  Final MSE: {final_mse.item():.6e}")


def train_admm_outer(model, x_full, Ex,
                     beta,
                     n_outer=25,
                     n_adam=2000, n_bfgs=500,
                     adam_batch=None, bfgs_batch=None,
                     problem_type='elliptic',
                     state_weight=10.0,
                     eval_x=None,
                     verbose=True):
    r"""Run the ADMM-PINN training loop.

    Parameters
    ----------
    model : nn.Module
        PINN model.  After return contains the final trained weights.
    x_full : Tensor (N, d)
        Full collocation grid.
    Ex : problem object
        Must provide: alpha, ua, ub, f_fun, yd_fun, (for semilinear: ez_fun).
    beta : float
        ADMM penalty parameter (fixed).
    n_outer : int
        Maximum ADMM outer iterations.
    n_adam, n_bfgs : int
        Adam/BFGS steps per inner solve.
    adam_batch, bfgs_batch : int or None
        Mini-batch sizes.
    problem_type : str
        One of ``'elliptic'``, ``'parabolic'``, ``'semilinear'``.
    state_weight : float
        State:adjoint weighting (semilinear only).
    eval_x : Tensor or None
        Evaluation grid for error reporting.  If None, uses x_full.
    verbose : bool
        Print per-iteration diagnostics.

    Returns
    -------
    history : list[dict]
        Per-outer-iteration diagnostics.  The last entry also holds the
        final ADMM variables z and λ on ``x_full`` ('_z_full', '_lam_full').
    """
    device = x_full.device
    n_full = x_full.shape[0]
    alpha = Ex.alpha

    if problem_type == 'elliptic':
        error_factory = admm_error_elliptic
        _z_update = lambda u, lam: torch.clamp(
            u - lam / beta, min=Ex.ua, max=Ex.ub)
        _ez_full = None
    elif problem_type == 'parabolic':
        error_factory = admm_error_parabolic
        _z_update = lambda u, lam: torch.clamp(
            u - lam / beta, max=Ex.ub)
        _ez_full = None
    elif problem_type == 'semilinear':
        error_factory = admm_error_semilinear
        _z_update = lambda u, lam: torch.clamp(
            u - lam / beta, min=Ex.ua, max=Ex.ub)
        # Precompute e_z on the full collocation grid (depends only on x)
        _ez_full = Ex.ez_fun(x_full).detach().to(device)
    else:
        raise ValueError(f"Unknown problem_type: {problem_type}")

    if eval_x is None:
        eval_x = x_full
    eval_x.requires_grad_(True)

    z_k = torch.zeros(n_full, 1, dtype=torch.float32, device=device)
    lam_k = torch.zeros(n_full, 1, dtype=torch.float32, device=device)

    history = []
    r_primal_best = float('inf')

    print(f"\n{'='*60}")
    print(f"ADMM-PINN  |  {problem_type}  |  β={beta}  |  "
          f"n_outer={n_outer}  |  Adam={n_adam}  BFGS={n_bfgs}")
    print(f"Collocation: {n_full} points")
    print(f"{'='*60}")

    t_start_total = time.perf_counter()

    print(f"\n[k=0/{n_outer}] Initial solve (random init)")

    train_admm_inner(
        model, x_full, Ex, z_k, lam_k, beta=beta,
        error_factory=error_factory,
        n_adam=n_adam, n_bfgs=n_bfgs,
        adam_batch=adam_batch, bfgs_batch=bfgs_batch,
        ez_full=_ez_full, state_weight=state_weight,
        quiet=not verbose,
    )

    model.eval()
    diag = _diagnostics(model, eval_x, Ex, z_k, lam_k, beta,
                        problem_type, _ez_full, state_weight)
    diag['k'] = 0
    diag['time'] = time.perf_counter() - t_start_total
    history.append(diag)
    if verbose:
        _print_diag(diag)

    for k in range(1, n_outer + 1):
        t_iter = time.perf_counter()

        with torch.no_grad():
            # Reconstruct on the full grid for consistent z, λ dims
            u_k = _reconstruct_u(model, x_full, Ex, z_k, lam_k, beta,
                                 problem_type, _ez_full)
        z_k = _z_update(u_k, lam_k)

        lam_k = lam_k - beta * (u_k - z_k)

        print(f"\n[k={k}/{n_outer}] Warm-start inner training")
        model.train()

        train_admm_inner(
            model, x_full, Ex, z_k, lam_k, beta=beta,
            error_factory=error_factory,
            n_adam=n_adam, n_bfgs=n_bfgs,
            adam_batch=adam_batch, bfgs_batch=bfgs_batch,
            ez_full=_ez_full, state_weight=state_weight,
            quiet=not verbose,
        )

        model.eval()
        diag = _diagnostics(model, eval_x, Ex, z_k, lam_k, beta,
                            problem_type, _ez_full, state_weight)
        diag['k'] = k
        diag['time'] = time.perf_counter() - t_iter
        diag['total_time'] = time.perf_counter() - t_start_total
        history.append(diag)
        if verbose:
            _print_diag(diag)

        if diag['r_primal'] < r_primal_best:
            r_primal_best = diag['r_primal']

    history[-1]['_z_full'] = z_k
    history[-1]['_lam_full'] = lam_k

    total_time = time.perf_counter() - t_start_total
    print(f"\n{'='*60}")
    print(f"ADMM-PINN complete.  "
          f"Total time: {total_time:.1f}s  "
          f"Best r_primal: {r_primal_best:.6e}")
    print(f"{'='*60}")

    return history


def _reconstruct_u(model, x, Ex, z, lam, beta, problem_type, ez_full):
    """Reconstruct control u from model output + ADMM variables."""
    with torch.no_grad():
        p_tilde = model.p(x)
        alpha = Ex.alpha
        if problem_type == 'semilinear':
            u = (beta * z + lam + alpha * p_tilde - ez_full) / (alpha + beta)
        else:
            u = (beta * z + lam - alpha * p_tilde) / (alpha + beta)
    return u


def _diagnostics(model, x, Ex, z, lam, beta, problem_type, ez_full,
                 state_weight=10.0):
    """Compute per-iteration diagnostics on the evaluation grid.

    The KKT residual MSE needs autograd for the Laplacian, so it uses a random
    subset to limit memory.
    """
    alpha = Ex.alpha

    with torch.no_grad():
        y_val = model.y(x)
        p_tilde = model.p(x)

        if problem_type == 'semilinear':
            u_val = (beta * z + lam + alpha * p_tilde - ez_full) / (alpha + beta)
        else:
            u_val = (beta * z + lam - alpha * p_tilde) / (alpha + beta)

        # primal residual  ‖u − z‖ / ‖u‖
        r_primal = (torch.norm(u_val - z) / max(torch.norm(u_val),
                    torch.tensor(1e-16, device=x.device))).item()
        r_dual = float('nan')

        diag = {'r_primal': r_primal, 'r_dual': r_dual}

        # relative L² errors (if analytic reference available)
        try:
            y_ref = Ex.y_fun(x).reshape(-1, 1)
            u_ref = Ex.u_fun(x).reshape(-1, 1)
            p_ref = Ex.p_tilde_fun(x).reshape(-1, 1)

            diag['err_y'] = (torch.norm(y_val - y_ref)
                             / max(torch.norm(y_ref),
                                   torch.tensor(1e-16, device=x.device))).item()
            diag['err_u'] = (torch.norm(u_val - u_ref)
                             / max(torch.norm(u_ref),
                                   torch.tensor(1e-16, device=x.device))).item()
            diag['err_p'] = (torch.norm(p_tilde - p_ref)
                             / max(torch.norm(p_ref),
                                   torch.tensor(1e-16, device=x.device))).item()
        except (AttributeError, TypeError):
            diag['err_y'] = float('nan')
            diag['err_u'] = float('nan')
            diag['err_p'] = float('nan')

        if x.shape[0] == z.shape[0]:
            diag['_u_full'] = u_val.detach()

    n_eval = min(x.shape[0], 5000)
    if n_eval < x.shape[0]:
        idx_eval = torch.randperm(x.shape[0], device=x.device)[:n_eval]
        xe = x[idx_eval].detach().requires_grad_(True)
        ze = z[idx_eval]
        lame = lam[idx_eval]
        eze = ez_full[idx_eval] if ez_full is not None else None
    else:
        xe = x.detach().requires_grad_(True)
        ze = z
        lame = lam
        eze = ez_full

    if problem_type == 'elliptic':
        ef = admm_error_elliptic(model, Ex, ze, lame, beta)
    elif problem_type == 'parabolic':
        ef = admm_error_parabolic(model, Ex, ze, lame, beta)
    else:
        ef = admm_error_semilinear(model, Ex, ze, lame, beta,
                                   ez_loc=eze, state_weight=state_weight)

    error = ef(xe, Ex)
    diag['mse_kkt'] = (error ** 2).mean().detach().item()

    return diag


def _print_diag(d):
    """Print one ADMM iteration's diagnostics."""
    parts = [f"k={d['k']}"]
    rp = d.get('r_primal', float('nan'))
    if not math.isnan(rp):
        parts.append(f"r_primal={rp:.4e}")
    ey = d.get('err_y', float('nan'))
    if not math.isnan(ey):
        parts.append(f"err_y={ey:.4e}")
    eu = d.get('err_u', float('nan'))
    if not math.isnan(eu):
        parts.append(f"err_u={eu:.4e}")
    parts.append(f"MSE(KKT)={d['mse_kkt']:.4e}")
    parts.append(f"t={d.get('time', 0):.1f}s")
    print("  " + "  ".join(parts))
