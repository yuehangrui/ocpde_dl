#!/usr/bin/env python3
"""ADMM-PINN for elliptic control-constrained optimal control.

Elliptic OCP with bilateral box constraints :math:`u \\in [0.3, 1]`.

ADMM decouples the constrained OCP into:
  1. **u-subproblem**: unconstrained OCP, solved by warm-started PINN
  2. **z-update**:     projection onto [0.3, 1]
  3. **λ-update**:     dual ascent

The u-subproblem KKT gradient condition gives the ADMM u-reconstruction::

    u = (β z + λ − α p̃) / (α + β)

Usage:
    python dl_experiments/sec3_constrained/solution_learning/admm_elliptic_cc_pinn.py \
        [--cpu] [--smoke]
"""

import sys
import os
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
from pinn.elliptic_cc import EllipticCc
from pinn.admm_pinn import train_admm_outer

parser = argparse.ArgumentParser(
    description="ADMM-PINN for elliptic control-constrained OCP"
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

    Ex = EllipticCc()   # α=1e-3, Ω=(0,1)², ua=0.3, ub=1
    print(f"[problem] α={Ex.alpha.item():.0e}, "
          f"u∈[{Ex.ua},{Ex.ub}], Ω=({Ex.a},{Ex.b})×({Ex.c},{Ex.d})")

    nx = 20 if args.smoke else 100
    x = (
        Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
        .uniform_points(nx)
        .requires_grad_(True)
        .to(device)
    )
    print(f"[collocation] {x.shape[0]} points  ({nx}×{nx} grid)")

    model = Space2dNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} parameters")

    if args.smoke:
        print("[train] SMOKE mode — reduced iterations")
        history = train_admm_outer(
            model, x, Ex,
            beta=1e-3,
            n_outer=5,
            n_adam=200, n_bfgs=100,
            adam_batch=200, bfgs_batch=400,
            problem_type='elliptic',
            verbose=True,
        )
    else:
        history = train_admm_outer(
            model, x, Ex,
            beta=1e-3,
            n_outer=30,
            n_adam=2000, n_bfgs=500,
            adam_batch=None, bfgs_batch=None,
            problem_type='elliptic',
            verbose=True,
        )

    save_path = _PROJECT_ROOT / "checkpoints" / "admm_elliptic_cc_pinn.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")

    model.eval()

    with torch.no_grad():
        yh = model.y(x)
        p_tilde_h = model.p(x)

    y_ref = Ex.y_fun(x).reshape(-1, 1)
    u_ref = Ex.u_fun(x).reshape(-1, 1)
    p_tilde_ref = Ex.p_tilde_fun(x).reshape(-1, 1)

    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref)).item()
    err_p_tilde = (torch.norm(p_tilde_h - p_tilde_ref)
                    / torch.norm(p_tilde_ref)).item()

    last = history[-1]
    alpha = Ex.alpha
    beta = 1e-3
    # Reconstruct u via projection for error reporting
    uh_proj = torch.clamp(-p_tilde_h, min=Ex.ua, max=Ex.ub)
    err_u_proj = (torch.norm(uh_proj - u_ref) / torch.norm(u_ref)).item()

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

        err_u_lower = _rel_err(uh_proj, u_ref, mask_lower)
        err_u_upper = _rel_err(uh_proj, u_ref, mask_upper)
        err_u_interior = _rel_err(uh_proj, u_ref, mask_interior)

        frac_lower = mask_lower.float().mean().item()
        frac_upper = mask_upper.float().mean().item()
        frac_interior = mask_interior.float().mean().item()

    rp_hist = [d['r_primal'] for d in history]

    print(f"\n{'='*60}")
    print(f"  ADMM-PINN Final Results — Elliptic CC")
    print(f"  Relative L² errors (full domain)")
    print(f"    y        : {err_y:.6e}")
    print(f"    u (proj) : {err_u_proj:.6e}")
    print(f"    p̃        : {err_p_tilde:.6e}")
    print(f"  Control error by region")
    print(f"    u (lower active,  {frac_lower:.2%}): {err_u_lower:.6e}")
    print(f"    u (upper active,  {frac_upper:.2%}): {err_u_upper:.6e}")
    print(f"    u (inactive,      {frac_interior:.2%}): {err_u_interior:.6e}")
    print(f"  Primal residual  r_0={rp_hist[0]:.4e}  "
          f"r_final={rp_hist[-1]:.4e}")
    print(f"{'='*60}")
