#!/usr/bin/env python3
"""Compare OSNN and ADMM-PINN on the control-constrained elliptic OCP EllipticCc.

  - OSNN: embed the projection u = P[ua,ub](-p̃) in the KKT residuals; one
    PINN training with Adam + L-BFGS.
  - ADMM-PINN: decouple by ADMM; each u-subproblem is an unconstrained OCP
    solved by warm-started PINN training.

Both use the Space2dNN architecture on the same collocation grid.

Usage:
    PYTHONPATH=. python \
        dl_experiments/sec3_constrained/solution_learning/run_osnn_vs_admm.py [--smoke]
"""


from __future__ import annotations

import sys, os, time, argparse

_PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

from pinn.domain import Space2d
from pinn.func_net import Space2dNN
from pinn.train import TrainPINN
from pinn.admm_pinn import train_admm_outer
from pinn.elliptic_cc import EllipticCc

CFG = {
    "nx": 100,           # collocation grid size (100×100)
    "n_adam": 10000,     # Adam epochs (OSNN)
    "n_bfgs": 1000,      # BFGS max_iter (OSNN)
    # ADMM-PINN
    "beta": 1e-3,        # ADMM penalty
    "n_outer": 30,       # ADMM outer iterations
    "n_adam_admm": 2000, # Adam per ADMM inner solve
    "n_bfgs_admm": 500,  # BFGS per ADMM inner solve
}


@torch.no_grad()
def compute_metrics(model, x, Ex, method="osnn", z_full=None, lam_full=None, beta=None):
    """Compute relative L2 errors and per-region control errors."""
    model.eval()

    yh = model.y(x).detach()
    p_tilde_h = model.p(x).detach()

    if method == "osnn":
        uh = torch.clamp(-p_tilde_h, min=Ex.ua, max=Ex.ub)
    else:  # admm
        alpha = Ex.alpha
        uh = (beta * z_full + lam_full - alpha * p_tilde_h) / (alpha + beta)

    y_ref = Ex.y_fun(x).reshape(-1, 1)
    u_ref = Ex.u_fun(x).reshape(-1, 1)
    p_tilde_ref = Ex.p_tilde_fun(x).reshape(-1, 1)

    err_y = (torch.norm(yh - y_ref) / torch.norm(y_ref).clamp_min(1e-30)).item()
    err_u = (torch.norm(uh - u_ref) / torch.norm(u_ref).clamp_min(1e-30)).item()
    err_p = (torch.norm(p_tilde_h - p_tilde_ref) / torch.norm(p_tilde_ref).clamp_min(1e-30)).item()

    eps = 1e-12
    mask_lower = (u_ref <= Ex.ua + eps)
    mask_upper = (u_ref >= Ex.ub - eps)
    mask_interior = ~(mask_lower | mask_upper)

    def _rel_err(pred, ref, mask):
        if mask.sum() == 0:
            return float("nan")
        return (torch.norm(pred[mask] - ref[mask]) /
                max(torch.norm(ref[mask]), 1e-16)).item()

    frac_lower = mask_lower.float().mean().item()
    frac_upper = mask_upper.float().mean().item()
    frac_interior = mask_interior.float().mean().item()

    return {
        "err_y": err_y, "err_u": err_u, "err_p": err_p,
        "err_u_lower": _rel_err(uh, u_ref, mask_lower),
        "err_u_upper": _rel_err(uh, u_ref, mask_upper),
        "err_u_interior": _rel_err(uh, u_ref, mask_interior),
        "frac_lower": frac_lower, "frac_upper": frac_upper,
        "frac_interior": frac_interior,
    }


def compute_kkt_mse(model, x, Ex, u=None):
    """Compute KKT residual MSE on evaluation grid (needs autograd).

    ``u`` is the control on ``x`` used in the state residual; None means
    the OSNN control P[ua,ub](-p̃).
    """
    model.eval()
    xe = x.detach().clone().requires_grad_(True)
    y_val = model.y(xe)
    p_tilde = model.p(xe)
    u_proj = torch.clamp(-p_tilde, min=Ex.ua, max=Ex.ub) if u is None else u.detach()

    # State: -Δy - u - f
    state_err = (
        -model.laplace(y_val, xe)
        - Ex.f_fun(xe).reshape(-1, 1)
        - u_proj
    )
    # Adjoint: (-αΔp̃ - y + y_d) / √α
    sqrt_alpha = torch.sqrt(Ex.alpha)
    adjoint_err = (
        -Ex.alpha * model.laplace(p_tilde, xe)
        - y_val
        + Ex.yd_fun(xe).reshape(-1, 1)
    ) / sqrt_alpha

    return (state_err ** 2 + adjoint_err ** 2).mean().item()


def _make_osnn_error_fun(model, Ex):
    def error_fun(x, _Ex):
        y_val = model.y(x)
        p_tilde = model.p(x)
        u_proj = torch.clamp(-p_tilde, min=Ex.ua, max=Ex.ub)
        state_err = (
            -model.laplace(y_val, x)
            - Ex.f_fun(x).reshape(-1, 1)
            - u_proj
        )
        sqrt_alpha = torch.sqrt(Ex.alpha)
        adjoint_err = (
            -Ex.alpha * model.laplace(p_tilde, x)
            - y_val
            + Ex.yd_fun(x).reshape(-1, 1)
        ) / sqrt_alpha
        return torch.cat((state_err, adjoint_err), dim=0)
    return error_fun


def main():
    parser = argparse.ArgumentParser(
        description="OSNN vs ADMM-PINN")
    parser.add_argument("--smoke", action="store_true",
                        help="Reduced grid & iters for quick test")
    parser.add_argument("--method", default="both",
                        choices=["osnn", "admm", "both"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results"))
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(42)
    np.random.seed(42)

    Ex = EllipticCc()
    print("=" * 60)
    print("Experiment C7: OSNN vs ADMM-PINN — Elliptic CC")
    print(f"  α={Ex.alpha.item():.0e}, u∈[{Ex.ua},{Ex.ub}], Ω=(0,1)²")

    nx = 20 if args.smoke else CFG["nx"]
    x = (Space2d(Ex.a, Ex.b, Ex.c, Ex.d)
         .uniform_points(nx)
         .requires_grad_(True)
         .to(device))
    print(f"  Collocation: {x.shape[0]} points ({nx}×{nx})")

    results = {}
    saved = {"config": CFG, "smoke": args.smoke, "x": x.detach().cpu()}

    if args.method in ("osnn", "both"):
        print(f"\n{'='*40}")
        print("  OSNN Training")
        print(f"{'='*40}")

        model_osnn = Space2dNN(hidden_dim=64, n_layers=6).to(device)
        model_osnn.hard_constraint(Ex)
        n_params = sum(p.numel() for p in model_osnn.parameters())
        print(f"  Params: {n_params:,}")

        error_fun = _make_osnn_error_fun(model_osnn, Ex)

        if args.smoke:
            trainer = TrainPINN(model_osnn)
            trainer.epochs_Adam = 500
            trainer.optimizer_BFGS.param_groups[0]["max_iter"] = 200
            t0 = time.perf_counter()
            trainer.train(x, Ex, error_fun, adam_batch=200, bfgs_batch=400)
            t_train = time.perf_counter() - t0
        else:
            trainer = TrainPINN(model_osnn)
            t0 = time.perf_counter()
            trainer.train(x, Ex, error_fun)
            t_train = time.perf_counter() - t0

        metrics_osnn = compute_metrics(model_osnn, x, Ex, method="osnn")
        kkt_osnn = compute_kkt_mse(model_osnn, x, Ex)
        results["OSNN"] = {**metrics_osnn, "kkt_mse": kkt_osnn,
                           "time": t_train, "params": n_params}
        with torch.no_grad():
            saved["OSNN"] = {
                "state_dict": {k: v.cpu() for k, v in model_osnn.state_dict().items()},
                "u": torch.clamp(-model_osnn.p(x), min=Ex.ua, max=Ex.ub).cpu(),
                "metrics": results["OSNN"],
            }
        print(f"  Time: {t_train:.1f}s")
        print(f"  err_y={metrics_osnn['err_y']:.4e}  "
              f"err_u={metrics_osnn['err_u']:.4e}  "
              f"err_p̃={metrics_osnn['err_p']:.4e}  "
              f"MSE(KKT)={kkt_osnn:.4e}")
        print(f"  u-error by region: "
              f"lower({metrics_osnn['frac_lower']:.1%})={metrics_osnn['err_u_lower']:.4e}  "
              f"upper({metrics_osnn['frac_upper']:.1%})={metrics_osnn['err_u_upper']:.4e}  "
              f"interior({metrics_osnn['frac_interior']:.1%})={metrics_osnn['err_u_interior']:.4e}")

    if args.method in ("admm", "both"):
        print(f"\n{'='*40}")
        print("  ADMM-PINN Training")
        print(f"{'='*40}")

        torch.manual_seed(42)
        model_admm = Space2dNN(hidden_dim=64, n_layers=6).to(device)
        model_admm.hard_constraint(Ex)
        n_params = sum(p.numel() for p in model_admm.parameters())
        print(f"  Params: {n_params:,}")

        if args.smoke:
            t0 = time.perf_counter()
            history = train_admm_outer(
                model_admm, x, Ex,
                beta=CFG["beta"],
                n_outer=5,
                n_adam=200, n_bfgs=100,
                adam_batch=200, bfgs_batch=400,
                problem_type="elliptic",
                verbose=False,
            )
            t_train = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            history = train_admm_outer(
                model_admm, x, Ex,
                beta=CFG["beta"],
                n_outer=CFG["n_outer"],
                n_adam=CFG["n_adam_admm"],
                n_bfgs=CFG["n_bfgs_admm"],
                adam_batch=None, bfgs_batch=None,
                problem_type="elliptic",
                verbose=False,
            )
            t_train = time.perf_counter() - t0

        # Control of the last u-subproblem: u = (β z + λ − α p̃) / (α + β)
        last = history[-1]
        z_k = last["_z_full"]
        lam_k = last["_lam_full"]
        beta = CFG["beta"]
        with torch.no_grad():
            p_tilde_final = model_admm.p(x)
            u_final = (beta * z_k + lam_k - Ex.alpha * p_tilde_final) / (Ex.alpha + beta)

        metrics_admm = compute_metrics(model_admm, x, Ex, method="admm",
                                       z_full=z_k, lam_full=lam_k, beta=beta)
        kkt_admm = compute_kkt_mse(model_admm, x, Ex, u=u_final)

        r_primal_final = last.get("r_primal", float("nan"))

        results["ADMM-PINN"] = {**metrics_admm, "kkt_mse": kkt_admm,
                                "time": t_train, "params": n_params,
                                "r_primal": r_primal_final}
        saved["ADMM-PINN"] = {
            "state_dict": {k: v.cpu() for k, v in model_admm.state_dict().items()},
            "u": u_final.cpu(), "z": z_k.cpu(), "lam": lam_k.cpu(), "beta": beta,
            "history": [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in h.items()}
                        for h in history],
            "metrics": results["ADMM-PINN"],
        }
        print(f"  Time: {t_train:.1f}s")
        print(f"  err_y={metrics_admm['err_y']:.4e}  "
              f"err_u={metrics_admm['err_u']:.4e}  "
              f"err_p̃={metrics_admm['err_p']:.4e}  "
              f"MSE(KKT)={kkt_admm:.4e}  r_primal={r_primal_final:.4e}")

    if len(results) == 2:
        print(f"\n{'='*60}")
        print("COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Metric':<20} {'OSNN':<14} {'ADMM-PINN':<14}")
        print(f"  {'-'*20} {'-'*14} {'-'*14}")
        for key in ["err_y", "err_u", "err_p", "kkt_mse"]:
            v1 = results["OSNN"][key]
            v2 = results["ADMM-PINN"][key]
            better = "<-" if v1 < v2 else "->"
            arrow = better if v1 != v2 else "=="
            print(f"  {key:<20} {v1:<14.4e} {v2:<14.4e} {arrow}")
        print(f"  {'time (s)':<20} {results['OSNN']['time']:<14.1f} "
              f"{results['ADMM-PINN']['time']:<14.1f}")
        print(f"  {'params':<20} {results['OSNN']['params']:<14,} "
              f"{results['ADMM-PINN']['params']:<14,}")
        print(f"\n  Per-region u-error:")
        print(f"  {'Region':<20} {'OSNN':<14} {'ADMM-PINN':<14}")
        for region in ["err_u_lower", "err_u_interior", "err_u_upper"]:
            v1 = results["OSNN"][region]
            v2 = results["ADMM-PINN"][region]
            print(f"  {region:<20} {v1:<14.4e} {v2:<14.4e}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(
        args.out_dir, f"c7_{args.method}{'_smoke' if args.smoke else ''}.pt")
    torch.save(saved, out_path)
    print(f"\nSaved: {out_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
