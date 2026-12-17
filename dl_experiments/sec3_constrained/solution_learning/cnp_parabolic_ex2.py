#!/usr/bin/env python3
"""CNP for the parabolic state-constrained OCP Ex2.

Ω = (0,1)², T=1, α=1e-8.  PDE: ∂_t y − Δy = u (heat eq., no reaction).
State constraint: −2 ≤ y ≤ 2  (STE clamp).
Desired state yd is discontinuous (non-zero only on ω=(0.25,0.75)²).

Usage:
    python dl_experiments/sec3_constrained/solution_learning/cnp_parabolic_ex2.py \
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

from pinn.domain import Space2d, Space2dxTime
from pinn.parabolic_state_ex2 import ParabolicStateCcEx2
from pinn.cnp_state import CNPParabolicState, train_cnp


parser = argparse.ArgumentParser(
    description="CNP for parabolic state-constrained OCP Ex2")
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

    Ex = ParabolicStateCcEx2(alpha=1e-8)
    print(f"[problem] Ex2: α={Ex.alpha.item():.1e}, y∈[{Ex.ya},{Ex.yb}], "
          f"Ω=({Ex.a},{Ex.b})×({Ex.c},{Ex.d}), T={Ex.t1}, yd discontinuous on ω")

    nx = 20 if args.smoke else 80
    nt = 20 if args.smoke else 80
    sp = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = Space2dxTime(sp, Ex.t0, Ex.t1).uniform_points(nx, nt).requires_grad_(True).to(device)
    print(f"[collocation] {x.shape[0]} points ({nx}×{nx}×{nt})")

    model = CNPParabolicState(Ex, reaction=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params:,} params (STE clamp, heat eq.)")

    if args.smoke:
        print("[train] SMOKE mode")
        train_cnp(model, x, Ex, n_adam=500, n_bfgs=200,
                  adam_batch=400, bfgs_batch=1000, verbose=True)
    else:
        train_cnp(model, x, Ex, n_adam=10000, n_bfgs=1000,
                  adam_batch=5000, bfgs_batch=20000, verbose=True)

    save_path = _PROJECT_ROOT / "checkpoints" / "cnp_parabolic_ex2.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    print(f"[save] {save_path}")

    # Evaluate on a subset: u needs double autograd
    n_eval = min(x.shape[0], 10000)
    idx = torch.randperm(x.shape[0], device=device)[:n_eval]
    x_eval = x[idx].detach().requires_grad_(True)
    model.eval()
    with torch.no_grad():
        yh = model.forward(x_eval)
    uh = model.control(x_eval)
    yd = Ex.yd_fun(x_eval).reshape(-1, 1)

    # Relative error (only on ω where yd ≠ 0)
    mask_w = Ex._in_omega(x_eval).bool().squeeze()
    if mask_w.sum() > 0:
        rel_yd_w = (torch.norm(yh[mask_w] - yd[mask_w]) /
                     max(torch.norm(yd[mask_w]), torch.tensor(1e-16, device=device)))
    else:
        rel_yd_w = torch.tensor(float('nan'))

    viol_l = torch.clamp(Ex.ya - yh, min=0)
    viol_u = torch.clamp(yh - Ex.yb, min=0)
    j_val = model.loss(x_eval).item()

    print(f"\n{'='*60}")
    print(f"  CNP — Ex2 (α={Ex.alpha.item():.1e})")
    print(f"  y range   : [{yh.min():.4f}, {yh.max():.4f}]  bounds: [{Ex.ya},{Ex.yb}]")
    print(f"  u range   : [{uh.min():.2f}, {uh.max():.2f}]")
    print(f"  ‖y−yd‖/‖yd‖ (on ω): {rel_yd_w.item():.4e}")
    print(f"  max(ya−y) : {viol_l.max().item():.2e}")
    print(f"  max(y−yb) : {viol_u.max().item():.2e}")
    print(f"  J         : {j_val:.6e}")
    print(f"{'='*60}")
