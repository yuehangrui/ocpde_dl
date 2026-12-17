#!/usr/bin/env python3
"""ADMM-PINN for semilinear parabolic control-constrained OCP.

Schlögl model with bilateral bounds :math:`u \\in [-1, 1]` and :math:`e_z`
linear term in the objective.  ADMM decouples the constraint, and the
u-subproblem is solved by a warm-started PINN.

ADMM u-reconstruction (code convention, same sign as ``u = p̃ − e_z/α``)::

    u = (β z + λ + α p̃ − e_z) / (α + β)

z-update:   z = clamp(u − λ/β, −1, 1)
λ-update:   λ = λ − β(u − z)

Usage:
    cd dl_experiments/sec3_constrained/solution_learning
    python admm_semilinear_parabolic_cc_pinn.py [--smoke]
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

from pinn.domain import Space2d, Space2dxTime
from pinn.func_net import Space2dxTimeNN
from pinn.semilinear_parabolic_cc import SemilinearParabolicCc
from pinn.admm_pinn import train_admm_outer

parser = argparse.ArgumentParser(
    description="ADMM-PINN for semilinear parabolic CC OCP"
)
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

    Ex = SemilinearParabolicCc()   # α=1e-3, Ω=(0,1)², T=1, u∈[-1,1]
    alpha = Ex.alpha.to(dtype=torch.float32)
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
    print(f"[model] {n_params:,} parameters")

    if args.smoke:
        print("[train] SMOKE mode — reduced iterations")
        history = train_admm_outer(
            model, x, Ex,
            beta=1e-3,
            n_outer=5,
            n_adam=200, n_bfgs=100,
            adam_batch=200, bfgs_batch=400,
            problem_type='semilinear',
            state_weight=10.0,
            verbose=True,
        )
    else:
        history = train_admm_outer(
            model, x, Ex,
            beta=1e-3,
            n_outer=25,
            n_adam=2000, n_bfgs=500,
            adam_batch=400, bfgs_batch=800,
            problem_type='semilinear',
            state_weight=10.0,
            verbose=True,
        )

    save_path = _PROJECT_ROOT / "checkpoints" / "admm_semilinear_parabolic_cc_pinn.pth"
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

    # Reconstruct u via projection for error reporting
    ez_val = Ex.ez_fun(x)
    uh_proj = torch.clamp(p_tilde_h - ez_val / alpha, min=Ex.ua, max=Ex.ub)
    err_u_proj = (torch.norm(uh_proj - u_ref) / torch.norm(u_ref)).item()

    with torch.no_grad():
        eps = 1e-10
        m_l = (u_ref <= Ex.ua + eps)
        m_u = (u_ref >= Ex.ub - eps)
        m_i = ~(m_l | m_u)

        def _re(pred, ref, mask):
            if mask.sum() == 0:
                return float('nan')
            return (torch.norm(pred[mask] - ref[mask]) /
                    max(torch.norm(ref[mask]), 1e-16)).item()

        err_l = _re(uh_proj, u_ref, m_l)
        err_u_r = _re(uh_proj, u_ref, m_u)
        err_i = _re(uh_proj, u_ref, m_i)

    rp_hist = [d['r_primal'] for d in history]

    print(f"\n{'='*60}")
    print(f"  ADMM-PINN Final Results — Semilinear Parabolic CC")
    print(f"  Relative L² errors (full domain)")
    print(f"    y        : {err_y:.6e}")
    print(f"    u (proj) : {err_u_proj:.6e}")
    print(f"    p̃        : {err_p_tilde:.6e}")
    print(f"  Control error by region")
    print(f"    u (lower active,  {m_l.float().mean().item():.2%}): {err_l:.6e}")
    print(f"    u (upper active,  {m_u.float().mean().item():.2%}): {err_u_r:.6e}")
    print(f"    u (inactive,      {m_i.float().mean().item():.2%}): {err_i:.6e}")
    print(f"  Primal residual  r_0={rp_hist[0]:.4e}  "
          f"r_final={rp_hist[-1]:.4e}")
    print(f"{'='*60}")
