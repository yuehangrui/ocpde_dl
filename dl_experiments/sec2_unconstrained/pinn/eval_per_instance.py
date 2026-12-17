#!/usr/bin/env python3
"""Per-instance evaluation: PINN & ALM-PINN checkpoint assessment.

Evaluates trained PINN models against analytical reference solutions.
Reports relative L2 errors and KKT residuals.

Usage:
    python dl_experiments/sec2_unconstrained/pinn/eval_per_instance.py
    python dl_experiments/sec2_unconstrained/pinn/eval_per_instance.py \
        --checkpoint-dir checkpoints
"""

import sys, os, argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
from pathlib import Path

import torch
import numpy as np

from eval.metrics import relative_l2_error, batch_statistics


def evaluate_elliptic_uc(ckpt_dir, device="cuda"):
    """Evaluate elliptic unconstrained PINN."""
    print("\n" + "=" * 60)
    print("  Elliptic Unconstrained PINN")
    print("=" * 60)

    from pinn.domain import Space2d
    from pinn.func_net import Space2dNN
    from pinn.elliptic_uc import EllipticUc

    Ex = EllipticUc()
    nx = 100
    x = Space2d(Ex.a, Ex.b, Ex.c, Ex.d).uniform_points(nx).requires_grad_(True).to(device)

    model = Space2dNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    ckpt_path = ckpt_dir / "elliptic_uc_pinn.pth"
    if not ckpt_path.exists():
        print(f"  SKIP: {ckpt_path} not found")
        return None

    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        yh = model.y(x).detach()
        uh = -model.p(x).detach()
        y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
        u_ref = Ex.u_fun(x).reshape(-1, 1).detach()

    results = {
        "model": "elliptic_uc_pinn",
        "rel_L2_y": relative_l2_error(yh, y_ref),
        "rel_L2_u": relative_l2_error(uh, u_ref),
    }

    # KKT residual (needs grad)
    x.requires_grad_(True)
    y_val = model.y(x)
    p_tilde = model.p(x)
    state_err = -model.laplace(y_val, x) - Ex.f_fun(x).reshape(-1,1) + p_tilde
    adjoint_err = (-Ex.alpha * model.laplace(p_tilde, x) - y_val +
                   Ex.yd_fun(x).reshape(-1,1)) / torch.sqrt(Ex.alpha)
    results["MSE_KKT"] = torch.cat([state_err, adjoint_err]).pow(2).mean().item()

    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6e}")
    return results


def evaluate_parabolic_uc(ckpt_dir, device="cuda"):
    """Evaluate parabolic unconstrained PINN."""
    print("\n" + "=" * 60)
    print("  Parabolic Unconstrained PINN")
    print("=" * 60)

    from pinn.domain import Space2d, Space2dxTime
    from pinn.func_net import Space2dxTimeNN
    from pinn.parabolic_uc import ParabolicUc

    Ex = ParabolicUc()
    spacedom = Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
    x = Space2dxTime(spacedom, Ex.t0, Ex.t1).uniform_points(100, 100)
    x = x.requires_grad_(True).to(device)

    model = Space2dxTimeNN(hidden_dim=64, n_layers=6).to(device)
    model.hard_constraint(Ex)

    ckpt_path = ckpt_dir / "parabolic_uc_pinn.pth"
    if not ckpt_path.exists():
        print(f"  SKIP: {ckpt_path} not found")
        return None

    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        yh = model.y(x).detach()
        uh = -model.p(x).detach()
        y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
        u_ref = Ex.u_fun(x).reshape(-1, 1).detach()

    results = {
        "model": "parabolic_uc_pinn",
        "rel_L2_y": relative_l2_error(yh, y_ref),
        "rel_L2_u": relative_l2_error(uh, u_ref),
    }

    x_eval = x[:5000].detach().requires_grad_(True)
    y_val = model.y(x_eval)
    p_tilde = model.p(x_eval)
    y_xx, y_t = model.laplace_partial_t(y_val, x_eval)
    p_xx, p_t = model.laplace_partial_t(p_tilde, x_eval)
    state_err = y_t - y_xx + p_tilde
    adjoint_err = (-Ex.alpha * p_t - Ex.alpha * p_xx - y_val +
                   Ex.yd_fun(x_eval).reshape(-1,1)) / torch.sqrt(Ex.alpha)
    results["MSE_KKT"] = torch.cat([state_err, adjoint_err]).pow(2).mean().item()

    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6e}")
    return results


def evaluate_alm_elliptic(ckpt_dir, device="cuda"):
    """Evaluate ALM-hPINN elliptic checkpoint."""
    print("\n" + "=" * 60)
    print("  ALM-hPINN Elliptic Unconstrained")
    print("=" * 60)

    from pinn.domain import Space2d
    from pinn.alm_pinn import ALMhPINN2d
    from pinn.elliptic_uc import EllipticUc

    Ex = EllipticUc()
    nx = 100
    x = Space2d(Ex.a, Ex.b, Ex.c, Ex.d).uniform_points(nx).requires_grad_(True).to(device)

    model = ALMhPINN2d(hidden_dim=64, n_layers=6, alpha=Ex.alpha).to(device)
    model.hard_constraint(Ex)

    ckpt_path = ckpt_dir / "alm_elliptic_uc_pinn.pth"
    if not ckpt_path.exists():
        print(f"  SKIP: {ckpt_path} not found")
        return None

    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        yh, uh = model.predict(x)
        y_ref = Ex.y_fun(x).reshape(-1, 1).detach()
        u_ref = Ex.u_fun(x).reshape(-1, 1).detach()

    results = {
        "model": "alm_elliptic_uc_pinn",
        "rel_L2_y": relative_l2_error(yh, y_ref),
        "rel_L2_u": relative_l2_error(uh, u_ref),
    }

    # PDE residual
    diag = model.diagnostics(x, Ex.f_fun(x), Ex.yd_fun(x))
    results["PDE_rms"] = diag["pde_rms"]
    results["PDE_max"] = diag["pde_max"]

    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6e}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Per-instance PINN evaluation")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Directory with PINN checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    print(f"[device] {device}")

    if args.checkpoint_dir:
        ckpt_dir = Path(args.checkpoint_dir)
    else:
        # Auto-detect: project-root checkpoints/ or pinn/checkpoints/
        proj_root = Path(__file__).resolve().parents[3]
        ckpt_root = proj_root / "checkpoints"
        ckpt_local = proj_root / "pinn" / "checkpoints"
        ckpt_dir = ckpt_root if (ckpt_root.exists() and any(ckpt_root.iterdir())) else ckpt_local

    print(f"[checkpoints] {ckpt_dir}")
    os.makedirs(str(ckpt_dir), exist_ok=True)

    all_results = []

    for fn in [evaluate_elliptic_uc, evaluate_parabolic_uc, evaluate_alm_elliptic]:
        r = fn(ckpt_dir, device)
        if r is not None:
            all_results.append(r)

    if all_results:
        print("\n" + "=" * 60)
        print("  SUMMARY")
        print("=" * 60)
        for r in all_results:
            print(f"  {r['model']}: y={r.get('rel_L2_y', '?'):.4e} "
                  f"u={r.get('rel_L2_u', '?'):.4e}")
    else:
        print("\n  No checkpoints found to evaluate.")

    print("Done.")


if __name__ == "__main__":
    main()
