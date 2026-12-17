#!/usr/bin/env python3
"""ALM-hPINN for parabolic optimal control.

Usage:
    python dl_experiments/sec2_unconstrained/pinn/alm_parabolic_uc.py \
        [--cpu] [--smoke]
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[3]

import argparse
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"
os.environ["CUDA_MODULE_LOADING"] = "EAGER"

import torch
from pinn.domain import Space2d, Space2dxTime
from pinn.alm_pinn import ALMhPINN3d, train_alm
from pinn.parabolic_uc import ParabolicUc

parser = argparse.ArgumentParser(
    description="ALM-hPINN for parabolic OCP")
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
if __name__ == "__main__":
    
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[device] {device}")
    
    # α = 0.05, Ω = (-1,1)², T = 1
    Ex = ParabolicUc()
    print(f"[problem] parabolic, α={Ex.alpha.item():.2e}")
    
    model = ALMhPINN3d(hidden_dim=64, n_layers=6, alpha=Ex.alpha.item(),
                       nonlinear=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters")
    
    if args.smoke:
        print("[train] SMOKE mode")
        history = train_alm(model, Ex.f_fun, Ex.yd_fun, Ex,
                            n_colloc=500, n_test=200,
                            mu_init=100.0 * float(Ex.alpha),
                            n_outer=3, n_inner=200,
                            verbose=True)
    else:
        history = train_alm(model, Ex.f_fun, Ex.yd_fun, Ex,
                            n_colloc=5000, n_test=2000,
                            mu_init=100.0 * float(Ex.alpha),
                            verbose=True)
    
    save_path = _PROJECT_ROOT / "checkpoints" / "alm_parabolic_uc_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")
    
    model.eval()
    spacedom = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x_eval = (
        Space2dxTime(spacedom, Ex.t0, Ex.t1)
        .uniform_points(100, 100)
        .requires_grad_(True)
        .to(device)
    )
    
    yh, uh = model.predict(x_eval)
    yh, uh = yh.detach(), uh.detach()
    y_ref = Ex.y_fun(x_eval).reshape(-1, 1)
    u_ref = Ex.u_fun(x_eval).reshape(-1, 1)
    
    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()
    
    # PDE residual (subset)
    x_sub = x_eval[:5000].detach().requires_grad_(True)
    F = model.pde_residual(x_sub, Ex.f_fun(x_sub))
    mse_pde = F.pow(2).mean().item()
    
    print(f"\n{'='*50}")
    print(f"  y  rel L2 : {err_y:.6e}")
    print(f"  u  rel L2 : {err_u:.6e}")
    print(f"  MSE(PDE)  : {mse_pde:.6e}")
    print(f"{'='*50}")
