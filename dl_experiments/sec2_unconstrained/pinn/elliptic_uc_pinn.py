#!/usr/bin/env python3
"""PINN for elliptic optimal control.

Uses scaled adjoint p̃ = p/α so that u = -p̃.

State equation:    -Δy = u + f      →  -Δy + p̃ - f = 0      (u = -p̃)
Adjoint equation:  -α Δp̃ = y - yd   →  (-α Δp̃ - y + yd) / √α = 0
Gradient eq:        αu + p = 0      →   u = -p/α = -p̃

Usage:
    python dl_experiments/sec2_unconstrained/pinn/elliptic_uc_pinn.py \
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

from pinn.domain import Space2d
from pinn.func_net import Space2dNN
from pinn.train import TrainPINN
from pinn.elliptic_uc import EllipticUc


parser = argparse.ArgumentParser(
    description="PINN for elliptic OCP")
parser.add_argument("--cpu", action="store_true", help="Force CPU training")
parser.add_argument("--smoke", action="store_true", help="reduced grid and iterations")
args = parser.parse_args()
if __name__ == "__main__":
    
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda:0")
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] CPU")
    
    Ex = EllipticUc()                       # α = 1e-3, Ω = (0,1)²
    
    # Uniform collocation grid, boundary included
    nx = 20 if args.smoke else 100
    x = (
        Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
        .uniform_points(nx)
        .requires_grad_(True)
        .to(device)
    )
    print(f"[collocation] {x.shape[0]} points  ({nx}×{nx} grid)")
    
    # model.p(x) returns p̃ = p/α
    model = Space2dNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters")
    
    def error_fun(x, Ex):
        """Return the concatenated [state; adjoint] residuals."""
        y_val = model.y(x)
        p_tilde = model.p(x)
    
        # State:   -Δy + p̃ - f = 0
        state_err = -model.laplace(y_val, x) - Ex.f_fun(x).reshape(-1, 1) + p_tilde
    
        # Adjoint: (-α Δp̃ - y + y_d) / √α = 0
        sqrt_alpha = torch.sqrt(Ex.alpha)
        adjoint_err = (
            -Ex.alpha * model.laplace(p_tilde, x) - y_val + Ex.yd_fun(x).reshape(-1, 1)
        ) / sqrt_alpha
    
        return torch.cat((state_err, adjoint_err), dim=0)
    
    
    if args.smoke:
        print("[train] SMOKE mode — reduced iterations")
        trainer = TrainPINN(model, unified_lbfgs=True)
        trainer.epochs_Adam = 500
        trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200  # type: ignore[index]
        trainer.train(x, Ex, error_fun, adam_batch=200, bfgs_batch=400)
    else:
        trainer = TrainPINN(model, unified_lbfgs=True)
        trainer.train(x, Ex, error_fun)  # full batch
    
    save_path = _PROJECT_ROOT / "checkpoints" / "elliptic_uc_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")
    
    model.eval()
    yh = model.y(x).detach()
    uh = -model.p(x).detach()                # u = -p̃
    
    y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
    u_ref = Ex.u_fun(x).reshape(-1, 1).detach()
    
    err_y = torch.norm(yh - y_ref) / torch.norm(y_ref)
    err_u = torch.norm(uh - u_ref) / torch.norm(u_ref)
    
    # PDE residual check (needs the autograd graph)
    error = error_fun(x, Ex)
    mse = (error ** 2).mean().detach()
    
    print(f"\n{'='*50}")
    print(f"  Relative L² error  y : {err_y.item():.6e}")
    print(f"  Relative L² error  u : {err_u.item():.6e}")
    print(f"  MSE(residuals)       : {mse.item():.6e}")
    print(f"{'='*50}")
