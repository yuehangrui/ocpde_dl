#!/usr/bin/env python3
"""Direct PINN for semilinear parabolic optimal control.

Parametrises (y, u) directly.  Loss ∝ (w_pde/2)·MSE(PDE) + w_obj·J(y, u).

R(y) = y(y − 0.25)(y + 1)

The state equation, including R(y), is enforced softly through the residual
penalty; no adjoint is computed.

Usage:
    cd dl_experiments/sec2_unconstrained/pinn
    python semilinear_parabolic_uc_direct_pinn.py [--cpu] [--smoke]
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
from pinn.func_net import Space2dxTimeNN_Direct
from pinn.train import TrainPINN
from pinn.semilinear_parabolic_uc import SemilinearParabolicUc


parser = argparse.ArgumentParser(
    description="Direct PINN for semilinear parabolic OCP")
parser.add_argument("--cpu", action="store_true", help="Force CPU training")
parser.add_argument("--smoke", action="store_true",
                    help="Reduced grid & iters for quick test")
parser.add_argument("--w-pde", type=float, default=None,
                    help="Weight on PDE residual loss (default: 10*alpha)")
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

    Ex = SemilinearParabolicUc()           # α = 1e-4, Ω = (0,1)², T = 1
    w_pde = 10.0 * Ex.alpha.item() if args.w_pde is None else args.w_pde
    print(f"[loss] w_pde = {w_pde:.3e}, w_obj = {args.w_obj:.3e}")

    nx = 20 if args.smoke else 100
    nt = 20 if args.smoke else 100
    spacedomain = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = (
        Space2dxTime(spacedomain, Ex.t0, Ex.t1)
        .uniform_points(nx, nt)
        .requires_grad_(True)
        .to(device)
    )
    print(f"[collocation] {x.shape[0]} points  ({nx}×{nx}×{nt} grid)")

    model = Space2dxTimeNN_Direct(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters  (Direct PINN: y, u)")

    def R(y):
        """R(y) = y (y − 0.25) (y + 1)."""
        return y * (y - 0.25) * (y + 1.0)

    def error_fun(x, Ex):
        y_val = model.y(x)
        u_val = model.u(x)

        y_xx, y_t = model.laplace_partial_t(y_val, x)

        # PDE residual:  ∂_t y − Δy + R(y) − f − u = 0
        r_pde = (
            y_t - y_xx + R(y_val)
            - Ex.f_fun(x).reshape(-1, 1) - u_val
        )

        yd_val = Ex.yd_fun(x).reshape(-1, 1)
        dy = y_val - yd_val

        wp = torch.tensor(w_pde, device=x.device)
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
        trainer.train(x, Ex, error_fun, adam_batch=400, bfgs_batch=1000)
    else:
        trainer = TrainPINN(model, unified_lbfgs=True)
        trainer.train(x, Ex, error_fun, adam_batch=5000, bfgs_batch=20000)

    save_path = _PROJECT_ROOT / "checkpoints" / "semilinear_parabolic_uc_direct_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")

    model.eval()
    yh = model.y(x).detach()
    uh = model.u(x).detach()

    y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
    u_ref = Ex.u_fun(x).reshape(-1, 1).detach()

    err_y = torch.norm(yh - y_ref) / torch.norm(y_ref)
    err_u = torch.norm(uh - u_ref) / torch.norm(u_ref)

    # PDE residual check (subset to avoid OOM)
    x_eval = x[:5000].detach().requires_grad_(True)
    ye = model.y(x_eval)
    ue = model.u(x_eval)
    ye_xx, ye_t = model.laplace_partial_t(ye, x_eval)
    r_pde_eval = (
        ye_t - ye_xx + R(ye)
        - Ex.f_fun(x_eval).reshape(-1, 1).to(device) - ue
    )
    mse_pde = (r_pde_eval ** 2).mean().detach()

    # Objective on the eval subset
    ye_d = ye.detach(); ue_d = ue.detach()
    yd_eval = Ex.yd_fun(x_eval).reshape(-1, 1).to(device)
    J_val = (0.5 * ((ye_d - yd_eval) ** 2).mean()
             + 0.5 * Ex.alpha.to(device) * (ue_d ** 2).mean()).detach()

    print(f"\n{'='*50}")
    print(f"  Relative L² error  y : {err_y.item():.6e}")
    print(f"  Relative L² error  u : {err_u.item():.6e}")
    print(f"  MSE(PDE residual)    : {mse_pde.item():.6e}")
    print(f"  J(y, u)              : {J_val.item():.6e}")
    print(f"{'='*50}")
