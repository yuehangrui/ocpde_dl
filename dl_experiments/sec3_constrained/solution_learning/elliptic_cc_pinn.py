#!/usr/bin/env python3
"""OSNN for elliptic control-constrained optimal control.

The control constraint :math:`u \\in [u_a, u_b]` is enforced through the
projection :math:`u = P_{[u_a,u_b]}(-\\tilde{p})` in the state residual.

Uses scaled adjoint :math:`\\tilde{p} = p/\\alpha`.

State equation:    :math:`-\\Delta y - P_{[u_a,u_b]}(-\\tilde{p}) - f = 0`
Adjoint equation:  :math:`(-\\alpha\\Delta\\tilde{p} - y + y_d)/\\sqrt{\\alpha} = 0`

Usage:
    python dl_experiments/sec3_constrained/solution_learning/elliptic_cc_pinn.py \
        [--cpu] [--smoke]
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

from pinn.domain import Space2d
from pinn.func_net import Space2dNN
from pinn.train import TrainPINN
from pinn.elliptic_cc import EllipticCc


parser = argparse.ArgumentParser(
    description="OSNN for elliptic control-constrained OCP"
)
parser.add_argument("--cpu", action="store_true", help="Force CPU training")
parser.add_argument("--smoke", action="store_true",
                    help="Reduced grid & iters for quick test")
args = parser.parse_args()
if __name__ == "__main__":
    
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda:0")
        print(f"[device] GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[device] CPU")
    
    Ex = EllipticCc()                       # α = 1e-3, Ω = (0,1)², ua=0.3, ub=1
    print(f"[problem] α={Ex.alpha.item():.0e}, "
          f"ua={Ex.ua}, ub={Ex.ub}, Ω=({Ex.a},{Ex.b})×({Ex.c},{Ex.d})")
    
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
        r"""Return the concatenated [state; adjoint] residuals."""
        y_val = model.y(x)
        p_tilde = model.p(x)
    
        u_proj = torch.clamp(-p_tilde, min=Ex.ua, max=Ex.ub)
    
        # State:  -Δy - u - f = 0
        state_err = (
            -model.laplace(y_val, x)
            - Ex.f_fun(x).reshape(-1, 1)
            - u_proj
        )
    
        # Adjoint:  (-α Δp̃ - y + y_d) / √α = 0
        sqrt_alpha = torch.sqrt(Ex.alpha)
        adjoint_err = (
            -Ex.alpha * model.laplace(p_tilde, x)
            - y_val
            + Ex.yd_fun(x).reshape(-1, 1)
        ) / sqrt_alpha
    
        return torch.cat((state_err, adjoint_err), dim=0)
    
    
    if args.smoke:
        print("[train] SMOKE mode — reduced iterations")
        trainer = TrainPINN(model)
        trainer.epochs_Adam = 500
        trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200  # type: ignore[index]
        trainer.train(x, Ex, error_fun, adam_batch=200, bfgs_batch=400)
    else:
        trainer = TrainPINN(model)
        trainer.train(x, Ex, error_fun)  # full batch
    
    save_path = _PROJECT_ROOT / "checkpoints" / "elliptic_cc_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")
    
    model.eval()
    
    yh = model.y(x).detach()
    p_tilde_h = model.p(x).detach()
    uh = torch.clamp(-p_tilde_h, min=Ex.ua, max=Ex.ub)
    
    y_ref = Ex.y_fun(x).reshape(-1, 1)
    u_ref = Ex.u_fun(x).reshape(-1, 1)
    p_tilde_ref = Ex.p_tilde_fun(x).reshape(-1, 1)
    
    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref)).item()
    err_p_tilde = (torch.norm(p_tilde_h - p_tilde_ref) / torch.norm(p_tilde_ref)).item()
    
    with torch.no_grad():
        eps = 1e-12
        mask_lower = (u_ref <= Ex.ua + eps)
        mask_upper = (u_ref >= Ex.ub - eps)
        mask_interior = ~(mask_lower | mask_upper)
    
        def _rel_err(pred, ref, mask):
            if mask.sum() == 0:
                return float("nan")
            return (torch.norm(pred[mask] - ref[mask]) /
                    max(torch.norm(ref[mask]), 1e-16)).item()
    
        err_u_lower = _rel_err(uh, u_ref, mask_lower)
        err_u_upper = _rel_err(uh, u_ref, mask_upper)
        err_u_interior = _rel_err(uh, u_ref, mask_interior)
    
        frac_lower = mask_lower.float().mean().item()
        frac_upper = mask_upper.float().mean().item()
        frac_interior = mask_interior.float().mean().item()
    
    error = error_fun(x, Ex)
    mse = (error ** 2).mean().detach().item()
    
    print(f"\n{'='*60}")
    print(f"  Relative L² errors (full domain)")
    print(f"    y        : {err_y:.6e}")
    print(f"    u        : {err_u:.6e}")
    print(f"    p̃        : {err_p_tilde:.6e}")
    print(f"  Control error by region")
    print(f"    u (lower active,  {frac_lower:.2%}): {err_u_lower:.6e}")
    print(f"    u (upper active,  {frac_upper:.2%}): {err_u_upper:.6e}")
    print(f"    u (inactive,      {frac_interior:.2%}): {err_u_interior:.6e}")
    print(f"  MSE(residuals)      : {mse:.6e}")
    print(f"{'='*60}")
