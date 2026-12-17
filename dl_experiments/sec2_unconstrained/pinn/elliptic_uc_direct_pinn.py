#!/usr/bin/env python3
"""Direct PINN for elliptic optimal control.

Parametrises (y, u) directly.  Loss ∝ (w_pde/2)·MSE(PDE) + w_obj·J(y, u).
The PDE is enforced softly through the residual penalty; no adjoint is computed.

Usage:
    python dl_experiments/sec2_unconstrained/pinn/elliptic_uc_direct_pinn.py \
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
from pinn.func_net import Space2dNN_Direct
from pinn.train import TrainPINN
from pinn.elliptic_uc import EllipticUc


parser = argparse.ArgumentParser(
    description="Direct PINN for elliptic OCP")
parser.add_argument("--cpu", action="store_true", help="Force CPU training")
parser.add_argument("--smoke", action="store_true",
                    help="Reduced grid & iters for quick test")
parser.add_argument("--w-pde", type=float, default=None,
                    help="weight in (w_pde/2)*mean(F**2) (default: 10*alpha)")
parser.add_argument("--w-obj", type=float, default=1.0,
                    help="Weight on objective J(y,u) (default: 1.0)")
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

    model = Space2dNN_Direct(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters  (Direct PINN: y, u)")

    # MSE of [√(w_pde/2)·r_pde | √(w_obj/2)·(y−y_d) | √(w_obj·α/2)·u]
    # ∝ (w_pde/2)·mean(r_pde²) + w_obj·J(y, u), J = ½‖y−y_d‖² + (α/2)‖u‖².
    def error_fun(x, Ex):
        y_val = model.y(x)
        u_val = model.u(x)

        # PDE residual:  -Δy − u − f = 0
        r_pde = -model.laplace(y_val, x) - u_val - Ex.f_fun(x).reshape(-1, 1)

        yd_val = Ex.yd_fun(x).reshape(-1, 1)
        dy = y_val - yd_val

        wp = torch.tensor(10.0 * float(Ex.alpha) if args.w_pde is None else args.w_pde,
                          device=x.device, dtype=x.dtype)
        wo = torch.tensor(args.w_obj, device=x.device)
        sqrt_alpha = torch.sqrt(Ex.alpha)

        return torch.cat((
            torch.sqrt(0.5 * wp) * r_pde,
            torch.sqrt(wo / 2.0) * dy,
            torch.sqrt(wo / 2.0) * sqrt_alpha * u_val,
        ), dim=0)

    if args.smoke:
        print("[train] SMOKE mode — reduced iterations")
        trainer = TrainPINN(model, unified_lbfgs=True)
        trainer.epochs_Adam = 500
        trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200  # type: ignore[index]
        trainer.train(x, Ex, error_fun, adam_batch=200, bfgs_batch=400)
    else:
        trainer = TrainPINN(model, unified_lbfgs=True)
        trainer.train(x, Ex, error_fun)  # full batch

    save_path = _PROJECT_ROOT / "checkpoints" / "elliptic_uc_direct_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")

    model.eval()
    x_eval = x.clone().detach().requires_grad_(True)
    yh = model.y(x_eval).detach()
    uh = model.u(x_eval).detach()

    y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
    u_ref = Ex.u_fun(x).reshape(-1, 1).detach()

    err_y = torch.norm(yh - y_ref) / torch.norm(y_ref)
    err_u = torch.norm(uh - u_ref) / torch.norm(u_ref)

    # PDE residual check
    y_for_pde = model.y(x_eval)
    u_for_pde = model.u(x_eval)
    r_pde_eval = (-model.laplace(y_for_pde, x_eval) - u_for_pde
                  - Ex.f_fun(x_eval).reshape(-1, 1).to(device))
    mse_pde = (r_pde_eval ** 2).mean().detach()

    yd_eval = Ex.yd_fun(x_eval).reshape(-1, 1).to(device)
    J_val = (0.5 * ((yh - yd_eval) ** 2).mean()
             + 0.5 * Ex.alpha * (uh ** 2).mean()).detach()

    print(f"\n{'='*50}")
    print(f"  Relative L² error  y : {err_y.item():.6e}")
    print(f"  Relative L² error  u : {err_u.item():.6e}")
    print(f"  MSE(PDE residual)    : {mse_pde.item():.6e}")
    print(f"  J(y, u)              : {J_val.item():.6e}")
    print(f"{'='*50}")
