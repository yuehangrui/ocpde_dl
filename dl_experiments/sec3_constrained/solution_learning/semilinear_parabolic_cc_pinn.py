#!/usr/bin/env python3
"""OSNN for semilinear parabolic control-constrained OCP.

Schlögl model with bilateral bounds u ∈ [-1, 1] and e_z term.

Usage:
    cd dl_experiments/sec3_constrained/solution_learning
    python semilinear_parabolic_cc_pinn.py [--smoke]
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

import argparse

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
    "garbage_collection_threshold:0.6,max_split_size_mb:128"
)
os.environ["CUDA_MODULE_LOADING"] = "EAGER"

import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

from pinn.domain import Space2d, Space2dxTime
from pinn.func_net import Space2dxTimeNN
from pinn.train import TrainPINN
from pinn.semilinear_parabolic_cc import SemilinearParabolicCc


parser = argparse.ArgumentParser(
    description="OSNN for semilinear parabolic CC OCP")
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
if __name__ == "__main__":

    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda:0")
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] CPU")

    Ex = SemilinearParabolicCc()   # α=1e-3, Ω=(0,1)², T=1, ua=-1, ub=1
    alpha = Ex.alpha.to(dtype=torch.float32)
    sqrt_alpha = torch.sqrt(alpha)
    print(f"[problem] α={alpha.item():.0e}, u∈[{Ex.ua},{Ex.ub}], "
          f"Ω=({Ex.a},{Ex.b})×({Ex.c},{Ex.d}), T={Ex.t1}")

    nx = 20 if args.smoke else 100
    nt = 20 if args.smoke else 100
    spacedomain = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = (
        Space2dxTime(spacedomain, Ex.t0, Ex.t1)
        .uniform_points(nx, nt)
        .requires_grad_(True)
        .to(device)
    )
    print(f"[collocation] {x.shape[0]} points ({nx}×{nx}×{nt})")

    model = Space2dxTimeNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters (6×64)")

    def error_fun(x, Ex, ez_on=True, projection_on=True):
        y_val = model.y(x)
        p_tilde = model.p(x)
        y_xx, y_t = model.laplace_partial_t(y_val, x)
        p_tilde_xx, p_tilde_t = model.laplace_partial_t(p_tilde, x)

        Ry = y_val * (y_val - 0.25) * (y_val + 1.0)
        Rpy = (3.0 * y_val ** 2 + 1.5 * y_val - 0.25) * p_tilde

        f_val = Ex.f_fun(x)
        yd_val = Ex.yd_fun(x)

        state_weight = torch.tensor(10.0, device=x.device, dtype=x.dtype)

        if projection_on:
            if ez_on:
                ez_val = Ex.ez_fun(x)
                u_proj = torch.clamp(p_tilde - ez_val / alpha, min=Ex.ua, max=Ex.ub)
            else:
                u_proj = p_tilde
        else:
            u_proj = p_tilde

        state_err = state_weight * (y_t - y_xx + Ry - u_proj - f_val)

        if projection_on and ez_on:
            adjoint_err = (
                -alpha * p_tilde_t - alpha * p_tilde_xx + alpha * Rpy
                - y_val + yd_val
            ) / sqrt_alpha
        else:
            adjoint_err = (
                -alpha * p_tilde_t - alpha * p_tilde_xx + alpha * Rpy
                - y_val + yd_val
            ) / sqrt_alpha

        return torch.cat((state_err, adjoint_err), dim=0)

    if args.smoke:
        print("[train] SMOKE mode")
        trainer = TrainPINN(model)
        trainer.epochs_Adam = 500
        trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200
        trainer.train(x, Ex, lambda xb, Ex: error_fun(xb, Ex, ez_on=True, projection_on=True),
                      adam_batch=400, bfgs_batch=1000)
    else:
        print("\n[Phase 1/3] Warm-up: no ez, no projection (5k Adam)")
        trainer = TrainPINN(model)
        trainer.epochs_Adam = 5000
        trainer.train(x, Ex, lambda xb, Ex: error_fun(xb, Ex, ez_on=False, projection_on=False),
                      adam_batch=400, bfgs_batch=800)

        print("\n[Phase 2/3] Add ez term (5k Adam)")
        trainer2 = TrainPINN(model, quiet=True)
        trainer2.epochs_Adam = 5000
        trainer2.train(x, Ex, lambda xb, Ex: error_fun(xb, Ex, ez_on=True, projection_on=False),
                       adam_batch=400, bfgs_batch=800)

        print("\n[Phase 3/3] Full OSNN with projection (10k Adam + BFGS)")
        trainer3 = TrainPINN(model)
        trainer3.epochs_Adam = 10000
        trainer3.optimizer_BFGS.param_groups[0]["max_iter"] = 2000
        trainer3.train(x, Ex, lambda xb, Ex: error_fun(xb, Ex, ez_on=True, projection_on=True),
                       adam_batch=400, bfgs_batch=800)

    save_path = _PROJECT_ROOT / "checkpoints" / "semilinear_parabolic_cc_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")

    model.eval()
    uh = torch.clamp(model.p(x).detach() - Ex.ez_fun(x) / alpha, min=Ex.ua, max=Ex.ub)
    yh = model.y(x).detach()
    p_tilde_h = model.p(x).detach()

    y_ref = Ex.y_fun(x).reshape(-1, 1)
    u_ref = Ex.u_fun(x).reshape(-1, 1)
    p_tilde_ref = Ex.p_tilde_fun(x).reshape(-1, 1)

    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()
    err_pt = (torch.norm(p_tilde_h - p_tilde_ref) / torch.norm(p_tilde_ref)).item()

    with torch.no_grad():
        eps = 1e-10
        m_l = (u_ref <= Ex.ua + eps); m_u = (u_ref >= Ex.ub - eps)
        m_i = ~(m_l | m_u)
        def _re(p, r, m):
            return (torch.norm(p[m]-r[m])/max(torch.norm(r[m]),1e-16)).item() if m.sum()>0 else float('nan')
        err_l = _re(uh, u_ref, m_l); err_u_r = _re(uh, u_ref, m_u)
        err_i = _re(uh, u_ref, m_i)

    xe = x[:5000].detach().requires_grad_(True)
    yv = model.y(xe); pt = model.p(xe)
    yxx, yt = model.laplace_partial_t(yv, xe)
    pxx, ptt = model.laplace_partial_t(pt, xe)
    Ry_e = yv*(yv-0.25)*(yv+1.0)
    Rpy_e = (3.0*yv**2+1.5*yv-0.25)*pt
    ue = torch.clamp(pt - Ex.ez_fun(xe)/alpha, Ex.ua, Ex.ub)
    se = yt - yxx + Ry_e - ue - Ex.f_fun(xe)
    ae = (-alpha*ptt - alpha*pxx + alpha*Rpy_e - yv + Ex.yd_fun(xe))/sqrt_alpha
    mse = torch.cat((se, ae), dim=0).pow(2).mean().item()

    print(f"\n{'='*60}")
    print(f"  Relative L² errors (full domain)")
    print(f"    y        : {err_y:.6e}")
    print(f"    u        : {err_u:.6e}")
    print(f"    p̃        : {err_pt:.6e}")
    print(f"  Control error by region")
    print(f"    u (lower active,  {m_l.float().mean().item():.2%}): {err_l:.6e}")
    print(f"    u (upper active,  {m_u.float().mean().item():.2%}): {err_u_r:.6e}")
    print(f"    u (inactive,      {m_i.float().mean().item():.2%}): {err_i:.6e}")
    print(f"  MSE(residuals)      : {mse:.6e}")
    print(f"{'='*60}")
