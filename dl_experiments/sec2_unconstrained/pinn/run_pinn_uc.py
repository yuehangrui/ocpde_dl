#!/usr/bin/env python3
"""Experiment runner for PINN-based unconstrained OCP.

Runs KKT-PINN, Direct-PINN, and ALM-hPINN on the three benchmark problems
(elliptic / parabolic / semilinear), with support for α-sweeps and smoke tests.

Usage::

    # Smoke test (reduced grid & iterations)
    python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \\
        --problem elliptic --methods kkt --smoke

    # Single benchmark run
    python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \\
        --problem parabolic --methods kkt

    # α-sweep (all three methods)
    python dl_experiments/sec2_unconstrained/pinn/run_pinn_uc.py \\
        --problem elliptic --mode sweep --axis alpha \\
        --values 1e-4,1e-3,1e-2,1e-1,1 --methods kkt,direct,alm
"""


from __future__ import annotations


import sys, os as _os
_FILE = _os.path.abspath(__file__)
_PROJECT_ROOT = _os.path.dirname(_FILE)
while not _os.path.exists(_os.path.join(_PROJECT_ROOT, 'fem')) and _PROJECT_ROOT != '/':
    _PROJECT_ROOT = _os.path.dirname(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_DL_EXP = _os.path.join(_PROJECT_ROOT, 'dl_experiments')
if _DL_EXP not in sys.path:
    sys.path.insert(0, _DL_EXP)

import argparse, json, os, sys, time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

# Project root on sys.path so that ``pinn`` imports resolve.
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"
os.environ["CUDA_MODULE_LOADING"] = "EAGER"

import torch
from torch import nn

from pinn.domain import Space2d, Space2dxTime
from pinn.func_net import (
    Space2dNN, Space2dxTimeNN,
    Space2dNN_Direct, Space2dxTimeNN_Direct,
)
from pinn.train import ADAM_UPDATES, LBFGS_ITERATIONS, TrainPINN
from pinn.alm_pinn import ALMhPINN2d, ALMhPINN3d, train_alm, train_alm_sobol
from pinn.elliptic_uc import EllipticUc
from pinn.parabolic_uc import ParabolicUc
from pinn.semilinear_parabolic_uc import SemilinearParabolicUc

_PROBLEM_CLASSES = {
    "elliptic": EllipticUc,
    "parabolic": ParabolicUc,
    "semilinear": SemilinearParabolicUc,
}
_IS_SPACETIME = {"parabolic", "semilinear"}


def _make_problem(name: str, alpha: float):
    cls = _PROBLEM_CLASSES[name]
    return cls(alpha=alpha)


def _build_kkt_elliptic(Ex, device, nx):
    x = (
        Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
        .uniform_points(nx)
        .requires_grad_(True)
        .to(device)
    )
    model = Space2dNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    def error_fun(x, Ex):
        y_val = model.y(x)
        p_tilde = model.p(x)
        sqrt_alpha = torch.sqrt(Ex.alpha)
        state_err = (
            -model.laplace(y_val, x) - Ex.f_fun(x).reshape(-1, 1) + p_tilde
        )
        adjoint_err = (
            -Ex.alpha * model.laplace(p_tilde, x)
            - y_val + Ex.yd_fun(x).reshape(-1, 1)
        ) / sqrt_alpha
        return torch.cat((state_err, adjoint_err), dim=0)

    return x, model, error_fun


def _build_kkt_para(Ex, device, nx, nt):
    """KKT-PINN for parabolic and semilinear problems."""
    spacedomain = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = (
        Space2dxTime(spacedomain, Ex.t0, Ex.t1)
        .uniform_points(nx, nt)
        .requires_grad_(True)
        .to(device)
    )
    model = Space2dxTimeNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    is_semilinear = hasattr(Ex, '_is_semilinear')  # set by run_one

    def error_fun(x, Ex):
        y_val = model.y(x)
        p_tilde = model.p(x)
        y_xx, y_t = model.laplace_partial_t(y_val, x)
        p_xx, p_t = model.laplace_partial_t(p_tilde, x)

        if is_semilinear:
            # Semilinear:  R(y)=y(y-0.25)(y+1),  R'(y)=3y²+1.5y-0.25
            Ry = y_val * (y_val - 0.25) * (y_val + 1.0)
            Rpy = 3.0 * y_val ** 2 + 1.5 * y_val - 0.25
            state_err = (
                y_t - y_xx + Ry - Ex.f_fun(x).reshape(-1, 1) + p_tilde
            )
            sqrt_alpha = torch.sqrt(Ex.alpha)
            adjoint_err = (
                -Ex.alpha * p_t - Ex.alpha * p_xx
                + Ex.alpha * Rpy * p_tilde
                - y_val + Ex.yd_fun(x).reshape(-1, 1)
            ) / sqrt_alpha
        else:
            # Linear parabolic: f = 0
            state_err = y_t - y_xx + p_tilde
            sqrt_alpha = torch.sqrt(Ex.alpha)
            adjoint_err = (
                -Ex.alpha * p_t - Ex.alpha * p_xx
                - y_val + Ex.yd_fun(x).reshape(-1, 1)
            ) / sqrt_alpha

        return torch.cat((state_err, adjoint_err), dim=0)

    return x, model, error_fun


def _build_direct_elliptic(Ex, device, nx, w_pde=1.0, w_obj=1.0):
    x = (
        Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
        .uniform_points(nx)
        .requires_grad_(True)
        .to(device)
    )
    model = Space2dNN_Direct(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    wp = torch.tensor(w_pde, device=device)
    wo = torch.tensor(w_obj, device=device)
    sqrt_alpha = torch.sqrt(Ex.alpha)

    def error_fun(x, Ex):
        y_val = model.y(x)
        u_val = model.u(x)
        r_pde = -model.laplace(y_val, x) - u_val - Ex.f_fun(x).reshape(-1, 1)
        yd_val = Ex.yd_fun(x).reshape(-1, 1)
        dy = y_val - yd_val
        return torch.cat((
            torch.sqrt(0.5 * wp) * r_pde,
            torch.sqrt(wo / 2.0) * dy,
            torch.sqrt(wo / 2.0) * sqrt_alpha * u_val,
        ), dim=0)

    return x, model, error_fun


def _build_direct_para(Ex, device, nx, nt, w_pde=1.0, w_obj=1.0):
    """Direct PINN for parabolic and semilinear problems."""
    spacedomain = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = (
        Space2dxTime(spacedomain, Ex.t0, Ex.t1)
        .uniform_points(nx, nt)
        .requires_grad_(True)
        .to(device)
    )
    model = Space2dxTimeNN_Direct(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    wp = torch.tensor(w_pde, device=device)
    wo = torch.tensor(w_obj, device=device)
    sqrt_alpha = torch.sqrt(Ex.alpha)
    is_semilinear = hasattr(Ex, '_is_semilinear')

    def error_fun(x, Ex):
        y_val = model.y(x)
        u_val = model.u(x)
        y_xx, y_t = model.laplace_partial_t(y_val, x)
        if is_semilinear:
            Ry = y_val * (y_val - 0.25) * (y_val + 1.0)
            r_pde = y_t - y_xx + Ry - Ex.f_fun(x).reshape(-1, 1) - u_val
        else:
            r_pde = y_t - y_xx - u_val - Ex.f_fun(x).reshape(-1, 1)
        yd_val = Ex.yd_fun(x).reshape(-1, 1)
        dy = y_val - yd_val
        return torch.cat((
            torch.sqrt(0.5 * wp) * r_pde,
            torch.sqrt(wo / 2.0) * dy,
            torch.sqrt(wo / 2.0) * sqrt_alpha * u_val,
        ), dim=0)

    return x, model, error_fun


def _build_alm(Ex, device, problem: str):
    """Build ALM-hPINN model.  Training uses :func:`train_alm` directly."""
    is_nonlinear = (problem == "semilinear")
    if problem == "elliptic":
        model = ALMhPINN2d(
            hidden_dim=64, n_layers=6, alpha=Ex.alpha.item(), nonlinear=False,
        ).to(device)
    else:
        model = ALMhPINN3d(
            hidden_dim=64, n_layers=6, alpha=Ex.alpha.item(),
            nonlinear=is_nonlinear,
        ).to(device)
    return model


def _eval_kkt(model, x, Ex, problem: str) -> dict:
    """Evaluate KKT-PINN: relative L² errors + KKT residual MSE."""
    x_eval = x.clone().detach().requires_grad_(True)

    with torch.no_grad():
        yh = model.y(x_eval).detach()
        uh = -model.p(x_eval).detach()                 # u = -p̃
        y_ref = Ex.y_fun(x).reshape(-1, 1)
        u_ref = Ex.u_fun(x).reshape(-1, 1)

        err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
        err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

        ph = Ex.alpha * model.p(x_eval).detach()
        p_ref = Ex.p_fun(x).reshape(-1, 1)
        err_p = (torch.norm(ph - p_ref) / torch.norm(p_ref)).item()

    if x_eval.shape[0] > 5000:
        idx = torch.randperm(x_eval.shape[0], device=x_eval.device)[:5000]
        x_sub = x_eval[idx].clone().detach().requires_grad_(True)
    else:
        x_sub = x_eval.clone().detach().requires_grad_(True)

    sqrt_alpha = torch.sqrt(Ex.alpha)
    y_val = model.y(x_sub)
    p_tilde = model.p(x_sub)

    if problem == "elliptic":
        state_err = (
            -model.laplace(y_val, x_sub)
            - Ex.f_fun(x_sub).reshape(-1, 1) + p_tilde
        )
        adjoint_err = (
            -Ex.alpha * model.laplace(p_tilde, x_sub)
            - y_val + Ex.yd_fun(x_sub).reshape(-1, 1)
        ) / sqrt_alpha
    else:
        y_xx, y_t = model.laplace_partial_t(y_val, x_sub)
        p_xx, p_t = model.laplace_partial_t(p_tilde, x_sub)
        if problem == "semilinear":
            Ry = y_val * (y_val - 0.25) * (y_val + 1.0)
            Rpy = 3.0 * y_val ** 2 + 1.5 * y_val - 0.25
            state_err = (
                y_t - y_xx + Ry - Ex.f_fun(x_sub).reshape(-1, 1) + p_tilde
            )
            adjoint_err = (
                -Ex.alpha * p_t - Ex.alpha * p_xx
                + Ex.alpha * Rpy * p_tilde
                - y_val + Ex.yd_fun(x_sub).reshape(-1, 1)
            ) / sqrt_alpha
        else:
            state_err = y_t - y_xx + p_tilde
            adjoint_err = (
                -Ex.alpha * p_t - Ex.alpha * p_xx
                - y_val + Ex.yd_fun(x_sub).reshape(-1, 1)
            ) / sqrt_alpha

    mse = (torch.cat((state_err, adjoint_err), dim=0) ** 2).mean().item()

    return {"err_y": err_y, "err_u": err_u, "err_p": err_p, "mse_kkt": mse}


def _eval_direct(model, x, Ex, problem: str) -> dict:
    """Evaluate Direct PINN: y and u are direct outputs."""
    x_eval = x.clone().detach().requires_grad_(True)

    with torch.no_grad():
        yh = model.y(x_eval).detach()
        uh = model.u(x_eval).detach()
        y_ref = Ex.y_fun(x).reshape(-1, 1)
        u_ref = Ex.u_fun(x).reshape(-1, 1)

        err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
        err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

    n = x_eval.shape[0]
    if n > 5000:
        idx = torch.randperm(n, device=x_eval.device)[:5000]
        x_sub = x_eval[idx].clone().detach().requires_grad_(True)
    else:
        x_sub = x_eval.clone().detach().requires_grad_(True)

    y_sub = model.y(x_sub)
    u_sub = model.u(x_sub)
    f_sub = Ex.f_fun(x_sub).reshape(-1, 1).to(x_sub.device)

    if problem == "elliptic":
        r_pde = -model.laplace(y_sub, x_sub) - u_sub - f_sub
    else:
        y_xx, y_t = model.laplace_partial_t(y_sub, x_sub)
        if problem == "semilinear":
            Ry = y_sub * (y_sub - 0.25) * (y_sub + 1.0)
            r_pde = y_t - y_xx + Ry - f_sub - u_sub
        else:
            r_pde = y_t - y_xx - u_sub - f_sub

    mse_pde = (r_pde ** 2).mean().item()

    with torch.no_grad():
        yd = Ex.yd_fun(x).reshape(-1, 1).to(x.device)
        J_val = (
            0.5 * ((yh - yd) ** 2).mean() + 0.5 * Ex.alpha * (uh ** 2).mean()
        ).item()

    return {
        "err_y": err_y, "err_u": err_u, "err_p": float("nan"),
        "mse_pde": mse_pde, "J": J_val,
    }


def _eval_alm(model, x, Ex, problem: str) -> dict:
    """Evaluate ALM-hPINN.  Uses a subset for 3D problems to avoid OOM."""
    with torch.no_grad():
        yh = model.y(x).detach()
        uh = model.u_net(x).detach()
        y_ref = Ex.y_fun(x).reshape(-1, 1)
        u_ref = Ex.u_fun(x).reshape(-1, 1)

        err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
        err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()

    n_eval = x.shape[0]
    if n_eval > 5000:
        idx = torch.randperm(n_eval, device=x.device)[:5000]
        x_t = x[idx].clone().detach().requires_grad_(True)
    else:
        x_t = x.clone().detach().requires_grad_(True)
    diag = model.diagnostics(x_t, Ex.f_fun(x_t), Ex.yd_fun(x_t))

    return {
        "err_y": err_y, "err_u": err_u, "err_p": float("nan"),
        "pde_rms": diag["pde_rms"], "pde_max": diag["pde_max"],
        "obj": diag["obj"],
    }


def _train_kkt_direct(model, x, Ex, error_fun,
                      smoke: bool, adam_batch=None, bfgs_batch=None,
                      quiet: bool = False) -> dict:
    """Train a KKT or Direct PINN; return timing and step counts."""
    trainer = TrainPINN(model, quiet=quiet, unified_lbfgs=True)
    if smoke:
        trainer.epochs_Adam = 500
        trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200

    t0 = time.perf_counter()
    trainer.train(x, Ex, error_fun, adam_batch=adam_batch, bfgs_batch=bfgs_batch)
    elapsed = time.perf_counter() - t0

    return {
        "training_time_s": elapsed,
        "adam_budget": trainer.epochs_Adam,
        "lbfgs_budget": trainer.optimizer_BFGS.param_groups[0]["max_iter"],
        **trainer.training_counts,
    }


def _train_alm_model(model, Ex, problem: str,
                     smoke: bool, device,
                     mu_init: float = 0.01,
                     beta_growth: float = 1.0,
                     mu_max: float | None = None,
                     lr_adam: float = 1e-3,
                     ) -> dict:
    """Train ALM-hPINN; return timing, step counts and final diagnostics."""
    t0 = time.perf_counter()
    n_outer = 3 if smoke else 15
    n_inner = 500 if smoke else 0
    inner_records = []
    smoke_sampling = {"n_colloc": 400, "n_test": 200} if smoke else {}

    def _f_fun(x):
        return Ex.f_fun(x)

    def _yd_fun(x):
        return Ex.yd_fun(x)

    history = train_alm(
        model, _f_fun, _yd_fun, Ex,
        n_outer=n_outer, n_inner=n_inner,
        mu_init=mu_init, beta_growth=beta_growth, mu_max=mu_max,
        tol_pde=1e-4, verbose=not smoke,
        lr_adam=lr_adam,
        record_callback=inner_records.append,
        unified_budget=not smoke,
        **smoke_sampling,
    )
    elapsed = time.perf_counter() - t0
    final = history[-1] if history else {}
    return {
        "training_time_s": elapsed,
        "alm_outer_iters": len(history),
        "adam_budget": (n_outer + 1) * (n_inner if smoke else ADAM_UPDATES),
        "adam_budget_per_inner_solve": n_inner if smoke else ADAM_UPDATES,
        "lbfgs_budget": 0 if smoke else (n_outer + 1) * LBFGS_ITERATIONS,
        "lbfgs_budget_per_inner_solve": 0 if smoke else LBFGS_ITERATIONS,
        "actual_adam_updates": sum(row["actual_adam_updates"] for row in inner_records),
        "actual_lbfgs_iterations": sum(row["actual_lbfgs_iterations"] for row in inner_records),
        "actual_lbfgs_function_evaluations": sum(
            row["actual_lbfgs_function_evaluations"] for row in inner_records),
        "final_pde_rms": final.get("pde_rms", float("nan")),
        "final_obj": final.get("obj", float("nan")),
    }


def _run_semilinear_sobol_alm(alpha, seed, device, smoke, output_dir, mu_init):
    sample_count = 64 if smoke else 32768
    adam_steps = 2 if smoke else 2000
    lbfgs_steps = 2 if smoke else 300
    temporary = TemporaryDirectory() if output_dir is None else nullcontext(output_dir)
    old_dtype = torch.get_default_dtype()
    try:
        with temporary as directory:
            options = argparse.Namespace(
                output_dir=Path(directory),
                device=device,
                cpu=device.type == "cpu",
                dtype="float64",
                n_colloc=sample_count,
                chunk_size=sample_count,
                validation_points=64 if smoke else 4096,
                adam_steps=adam_steps,
                adam_lr=1e-3,
                outer_steps=1 if smoke else 15,
                lbfgs_steps=lbfgs_steps,
                lbfgs_chunk_steps=2 if smoke else 100,
                gradient_tolerance=1e-7,
                mu_factor=100.0 if mu_init is None else mu_init / alpha,
            )
            result = train_alm_sobol(options, alpha, seed)
            history = options.output_dir / f"alpha_{alpha:g}" / f"seed_{seed}" / "history.jsonl"
            actual_lbfgs_iterations = sum(
                json.loads(line)["lbfgs_iterations"]
                for line in history.read_text().splitlines()
            )
    finally:
        torch.set_default_dtype(old_dtype)
    return {
        **result,
        "problem": "semilinear",
        "method": "alm",
        "grid_nx": 100,
        "grid_nt": 100,
        "device": str(device),
        "smoke": smoke,
        "alm_mu_init": options.mu_factor * alpha,
        "alm_outer_iters": result["outer_updates_completed"],
        "actual_adam_updates": adam_steps,
        "actual_lbfgs_iterations": actual_lbfgs_iterations,
        "training_time_s": result["training_seconds"],
    }


def _alm_mu_default(problem: str, alpha: float) -> float:
    """Default ALM penalty mu = 100*alpha (multiplying mean(F**2))."""
    return 100.0 * alpha


def _direct_w_pde_default(problem: str, alpha: float) -> float:
    """Default Direct PINN PDE weight w_pde = 10*alpha; loss (w_pde/2)*mean(F**2)."""
    return 10.0 * alpha


def run_one(problem: str, method: str, alpha: float,
            nx: int, nt: int | None = None,
            smoke: bool = False, device=None,
            w_pde: float | None = None, w_obj: float = 1.0,
            seed: int = 42,
            alm_mu_init: float | None = None,
            alm_beta: float = 1.0,
            alm_mu_max: float | None = None,
            output_dir: Path | None = None,
            ) -> dict:
    """Run one (problem, method, alpha) configuration.

    Returns a flat dict of results (ready for JSON serialisation).
    Semilinear ALM runs the Sobol-ALM protocol (pinn.alm_pinn.train_alm_sobol).
    """
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if problem == "semilinear" and method == "alm":
        if alm_beta != 1.0 or alm_mu_max is not None:
            raise ValueError("Sobol-ALM has a fixed penalty: no growth factor or cap")
        if alpha <= 0 or (alm_mu_init is not None and alm_mu_init <= 0):
            raise ValueError("ALM requires positive alpha and penalty coefficients")
        if not smoke and (nx != 100 or nt not in (None, 100)):
            raise ValueError("Sobol-ALM evaluation uses the 100^3 grid")
        return _run_semilinear_sobol_alm(alpha, seed, device, smoke, output_dir, alm_mu_init)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    Ex = _make_problem(problem, alpha)
    if w_pde is None:
        w_pde = _direct_w_pde_default(problem, alpha)
    # Tag semilinear problems so the error_fun closures can branch
    if problem == "semilinear":
        Ex._is_semilinear = True  # type: ignore[attr-defined]

    is_st = problem in _IS_SPACETIME
    if nt is None:
        nt = 20 if smoke else 100

    if method == "kkt":
        if is_st:
            x, model, error_fun = _build_kkt_para(Ex, device, nx, nt)
        else:
            x, model, error_fun = _build_kkt_elliptic(Ex, device, nx)
    elif method == "direct":
        if is_st:
            x, model, error_fun = _build_direct_para(Ex, device, nx, nt, w_pde, w_obj)
        else:
            x, model, error_fun = _build_direct_elliptic(Ex, device, nx, w_pde, w_obj)
    elif method == "alm":
        model = _build_alm(Ex, device, problem)
        # ALM samples its own collocation points; x is the evaluation grid.
        if is_st:
            sd = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
            x = (
                Space2dxTime(sd, Ex.t0, Ex.t1)
                .uniform_points(nx, nt)
                .requires_grad_(True)
                .to(device)
            )
        else:
            x = (
                Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
                .uniform_points(nx)
                .requires_grad_(True)
                .to(device)
            )
    else:
        raise ValueError(f"Unknown method: {method}")

    n_params = sum(p.numel() for p in model.parameters())

    if method in ("kkt", "direct"):
        is_st_problem = problem in _IS_SPACETIME
        if smoke:
            ab = 200 if not is_st_problem else 400
            bb = 400 if not is_st_problem else 1000
        else:
            ab = None if not is_st_problem else 5000
            bb = None if not is_st_problem else 20000
        train_info = _train_kkt_direct(model, x, Ex, error_fun, smoke,
                                       adam_batch=ab, bfgs_batch=bb)
    else:  # alm
        mu0 = _alm_mu_default(problem, alpha) if alm_mu_init is None else alm_mu_init
        train_info = _train_alm_model(model, Ex, problem, smoke, device,
                                      mu_init=mu0,
                                      beta_growth=alm_beta,
                                      mu_max=alm_mu_max)

    model.eval()
    if method == "kkt":
        eval_info = _eval_kkt(model, x, Ex, problem)
    elif method == "direct":
        eval_info = _eval_direct(model, x, Ex, problem)
    else:
        eval_info = _eval_alm(model, x, Ex, problem)

    result = {
        "problem": problem,
        "method": method,
        "alpha": alpha,
        "grid_nx": nx,
        "grid_nt": nt,
        "n_params": n_params,
        "device": str(device),
        "smoke": smoke,
    }
    if method == "direct":
        result.update({"w_pde": w_pde, "w_obj": w_obj,
                       "penalty_definition": "(w_pde/2)*mean(F**2)"})
    elif method == "alm":
        result.update({"alm_mu_init": mu0, "alm_beta": alm_beta,
                       "penalty_definition": "mu*mean(F**2); alm_beta is the growth factor"})
    result.update(train_info)
    result.update(eval_info)

    return result


def _parse_alphas(s: str) -> list[float]:
    return [float(v.strip()) for v in s.split(",")]


def _parse_methods(s: str) -> list[str]:
    return [m.strip() for m in s.split(",")]


def main():
    parser = argparse.ArgumentParser(
        description="PINN numerical experiments for unconstrained OCP")
    parser.add_argument("--problem", required=True,
                        choices=["elliptic", "parabolic", "semilinear"])
    parser.add_argument("--methods", type=_parse_methods, default=["kkt"],
                        help="Comma-separated: kkt,direct,alm (default: kkt)")
    parser.add_argument("--mode", choices=["single", "sweep"], default="single")
    parser.add_argument("--axis", choices=["alpha"], default="alpha",
                        help="Sweep axis (only 'alpha' supported)")
    parser.add_argument("--values", type=_parse_alphas,
                        help="Sweep values, comma-separated")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Single alpha value (uses problem default if unset)")
    parser.add_argument("--nx", type=int, default=None,
                        help="Spatial grid resolution (default: 100, or 20 if --smoke)")
    parser.add_argument("--nt", type=int, default=None,
                        help="Temporal resolution (default: 100, or 20 if --smoke)")
    parser.add_argument("--smoke", action="store_true",
                        help="Reduced grid & iterations for quick test")
    parser.add_argument("--w-pde", type=float, default=None,
                        help="PDE weight w_pde for Direct PINN; loss term "
                             "(w_pde/2)*mean(F**2) (default: 10*alpha)")
    parser.add_argument("--w-obj", type=float, default=1.0,
                        help="Objective weight for Direct PINN (default: 1.0)")
    parser.add_argument("--alm-mu-init", type=float, default=None,
                        help="Initial ALM penalty mu (default: 100*alpha)")
    parser.add_argument("--alm-beta", "--alm-growth-factor", dest="alm_beta",
                        type=float, default=1.0,
                        help="ALM penalty growth factor (default: 1.0, mu held fixed)")
    parser.add_argument("--alm-mu-max", type=float, default=None,
                        help="Cap on the ALM penalty mu (default: None)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Results directory (default: results/ beside this script)")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU training")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    args = parser.parse_args()

    if args.cpu:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    if args.output_dir:
        out_dir = Path(args.output_dir)
    else:
        out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    nx = args.nx or (20 if args.smoke else 100)
    nt = args.nt or (20 if args.smoke else 100)

    if args.mode == "sweep":
        if not args.values:
            parser.error("--values required in sweep mode")
        alphas = args.values
    else:
        if args.alpha is not None:
            alphas = [args.alpha]
        else:
            default_alphas = {"elliptic": 1e-3, "parabolic": 0.05, "semilinear": 1e-4}
            alphas = [default_alphas[args.problem]]

    all_results = []
    for alpha in alphas:
        for method in args.methods:
            tag = f"{args.problem} | {method} | α={alpha:.0e}"
            if args.smoke:
                tag += " [smoke]"
            print(f"\n{'='*55}\n  {tag}\n{'='*55}")

            result = run_one(
                problem=args.problem, method=method, alpha=alpha,
                nx=nx, nt=nt, smoke=args.smoke, device=device,
                w_pde=args.w_pde, w_obj=args.w_obj, seed=args.seed,
                alm_mu_init=args.alm_mu_init, alm_beta=args.alm_beta,
                alm_mu_max=args.alm_mu_max, output_dir=out_dir / "sobol_alm",
            )
            all_results.append(result)

            print(f"  err_y  = {result.get('err_y', 'N/A'):.6e}"
                  if isinstance(result.get('err_y'), float) else f"  err_y  = {result.get('err_y')}")
            if isinstance(result.get('err_u'), float):
                print(f"  err_u  = {result['err_u']:.6e}")
            if isinstance(result.get('err_p'), float) and not (isinstance(result.get('err_p'), float) and result['err_p'] != result['err_p']):
                print(f"  err_p  = {result['err_p']:.6e}" if not (isinstance(result['err_p'], float)) or result['err_p'] == result['err_p'] else "  err_p  = N/A")
            if result.get('mse_kkt') is not None:
                print(f"  mse_kkt= {result['mse_kkt']:.6e}")
            print(f"  time   = {result.get('training_time_s', 0):.1f}s")

    if args.mode == "sweep":
        out_path = out_dir / f"{args.problem}_sweep_{args.axis}.json"
    else:
        method_str = "_".join(args.methods)
        a_str = f"_alpha{str(alphas[0]).replace('.','p')}"
        out_path = out_dir / f"{args.problem}_{method_str}{a_str}.json"

    # Convert non-serializable values
    def _sanitize(obj):
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, (torch.Tensor,)):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        if isinstance(obj, float) and obj != obj:  # NaN
            return None
        return obj

    with open(out_path, "w") as f:
        json.dump(_sanitize(all_results), f, indent=2, default=str)
    print(f"\n[save] {out_path}")
    print(f"[save] {len(all_results)} result(s)")


if __name__ == "__main__":
    main()
