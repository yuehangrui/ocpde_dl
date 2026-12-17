#!/usr/bin/env python3
"""Evaluate trained iUzawa-Nets on the elliptic and parabolic problems.

For each trained checkpoint this reports eps_rel / eps_abs (discrete L²
norms):

  1. Test-set statistics (mean ± sd over the GRF test split).
  2. The manufactured exact-solution instance at the training resolution,
     compared against both the analytic optimal control and the discrete
     reference solution (which isolates network error from discretization
     error), and at double resolution (zero-shot super-resolution) against
     the analytic control.

Prints a LaTeX table body at the end.

Usage:
    python dl_experiments/sec3_constrained/iuzawa_net/eval_exact.py
    python dl_experiments/sec3_constrained/iuzawa_net/eval_exact.py \
        --problem elliptic --variant full --smoke
"""

import sys, os as _os
_FILE = _os.path.abspath(__file__)
_PROJECT_ROOT = _os.path.dirname(_FILE)
while not _os.path.exists(_os.path.join(_PROJECT_ROOT, 'fem')) and _PROJECT_ROOT != '/':
    _PROJECT_ROOT = _os.path.dirname(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
_DL_EXP = _os.path.join(_PROJECT_ROOT, 'dl_experiments')
if _DL_EXP not in sys.path:
    sys.path.insert(0, _DL_EXP)

import argparse

import numpy as np
import torch

from data_gen.batch_solver import BatchedReferenceUzawa
from data_gen.parabolic_solver import BatchedParabolicPG
from sec3_constrained.iuzawa_net.problems import (
    CFGS, CKPT_DIR, DATA_DIR, N_LAYERS, build_mg, build_model, ckpt_path,
    elliptic_exact_grids, grid_maps, nodal_to_grid, parabolic_exact_grids,
)


def discrete_l2(v: np.ndarray, problem: str) -> float:
    """Discrete L²(Ω) / L²(Ω_T) norm of a single grid field."""
    if problem == "elliptic":
        h = 1.0 / (v.shape[0] - 1)
        w = h * h
    else:
        hx = 2.0 / (v.shape[0] - 1)
        ht = 1.0 / (v.shape[-1] - 1)
        w = hx * hx * ht
    return float(np.sqrt(w) * np.linalg.norm(v))


def rel_abs_err(pred: np.ndarray, ref: np.ndarray, problem: str):
    e = discrete_l2(pred - ref, problem)
    return e / max(discrete_l2(ref, problem), 1e-30), e


@torch.no_grad()
def net_forward(model, yd, f, problem, device):
    """Forward a (B, ...) grid batch through the net; return numpy (B, ...)."""
    cfg = CFGS[problem]
    yd_t = torch.tensor(yd, dtype=torch.float32, device=device).unsqueeze(-1)
    f_t = torch.tensor(f, dtype=torch.float32, device=device).unsqueeze(-1)
    if problem == "elliptic":
        ua = torch.full_like(yd_t, cfg["ua"])
        ub = torch.full_like(yd_t, cfg["ub"])
    else:
        ua, ub = None, None
    return model(yd_t, f_t, ua, ub).squeeze(-1).cpu().numpy()


@torch.no_grad()
def eval_test_set(model, problem, data_dir, device, n_max, batch=64):
    path = _os.path.join(data_dir, f"{problem}_test.npz")
    if not _os.path.exists(path):
        print(f"  (no test set at {path} — skipping test statistics)")
        return None
    d = np.load(path)
    yd, f, u = d["yd"], d["f"], d["u"]
    if n_max is not None:
        yd, f, u = yd[:n_max], f[:n_max], u[:n_max]
    rels, abss = [], []
    for i0 in range(0, yd.shape[0], batch):
        out = net_forward(model, yd[i0:i0 + batch], f[i0:i0 + batch],
                          problem, device)
        for k in range(out.shape[0]):
            r, a = rel_abs_err(out[k], u[i0 + k], problem)
            rels.append(r)
            abss.append(a)
    return (np.mean(rels), np.std(rels), np.mean(abss), np.std(abss))


def elliptic_discrete_reference():
    """Reference FEM solve of the exact elliptic instance on the 65×65 mesh."""
    cfg = CFGS["elliptic"]
    mg = build_mg("elliptic")
    free_idx, gi, gj = grid_maps(mg, cfg)
    ex = elliptic_exact_grids(cfg["grid_size"])
    solver = BatchedReferenceUzawa(mg, alpha=cfg["alpha"], omega=cfg["omega"])
    dev = solver.lumped.device
    f_free = torch.from_numpy(ex["f"][None][:, gi, gj][:, free_idx]).to(dev)
    yd_free = torch.from_numpy(ex["yd"][None][:, gi, gj][:, free_idx]).to(dev)
    _, _, p_g, _ = solver.solve(f_free, yd_free, cfg["ua"], cfg["ub"],
                                n_iter=300, stepsize=cfg["stepsize"],
                                verbose=False)
    p_full = np.zeros((1, mg.node.shape[0]))
    p_full[:, free_idx] = p_g.cpu().numpy()
    u_full = np.clip(-p_full / cfg["alpha"], cfg["ua"], cfg["ub"])
    return nodal_to_grid(u_full, gi, gj, cfg["grid_size"])[0]


def parabolic_discrete_reference():
    """Reference solve of the exact parabolic instance on the 33³ grid."""
    cfg = CFGS["parabolic"]
    mg = build_mg("parabolic")
    free_idx, gi, gj = grid_maps(mg, cfg)
    gs, mT = cfg["grid_size"], cfg["mT"]
    ex = parabolic_exact_grids(gs, gs)
    solver = BatchedParabolicPG(mg, alpha=cfg["alpha"], mT=mT, T=cfg["T"],
                                ua=None, ub=cfg["ub"])
    dev = solver.device
    y0_free = torch.from_numpy(ex["y0"][gi, gj][free_idx]).to(dev)
    f_nod = np.transpose(ex["f"][None][:, gi, gj], (0, 2, 1))
    yd_nod = np.transpose(ex["yd"][None][:, gi, gj], (0, 2, 1))
    f_free = torch.from_numpy(f_nod[:, 1:, free_idx]).to(dev)
    yd_free = torch.from_numpy(yd_nod[:, 1:, free_idx]).to(dev)
    _, _, p_g, _ = solver.solve(f_free, yd_free, y0_free, n_iter=150,
                                verbose=False)
    yd0_free = torch.from_numpy(yd_nod[:, 0, free_idx]).to(dev)
    p0 = solver.adjoint_at_t0(p_g, y0_free, yd0_free)
    p_all = torch.cat([p0.unsqueeze(1), p_g], dim=1)
    u_all = torch.clamp(-p_all / cfg["alpha"], max=cfg["ub"]).cpu().numpy()
    u_full = np.zeros((1, mT + 1, mg.node.shape[0]))
    u_full[:, :, free_idx] = u_all
    return nodal_to_grid(np.transpose(u_full, (0, 2, 1)), gi, gj, gs)[0]


def evaluate_model(problem, variant, device, data_dir, ckpt_dir, n_max):
    path = ckpt_path(problem, variant) if ckpt_dir == CKPT_DIR else \
        _os.path.join(ckpt_dir, f"iuzawa_{problem}_{variant}.pt")
    if not _os.path.exists(path):
        print(f"\n[{problem}/{variant}] no checkpoint at {path} — skipping")
        return None
    label = f"iUzawa-Net-{'F' if variant == 'full' else 'S'}"
    print(f"\n[{problem}/{variant}] {label} "
          f"(L={N_LAYERS[problem][variant]}) — {path}")
    model = build_model(problem, variant, device)
    model.load_state_dict(torch.load(path, weights_only=True,
                                     map_location=device))
    model.eval()

    row = {"problem": problem, "label": label}

    test = eval_test_set(model, problem, data_dir, device, n_max)
    if test is not None:
        row["test"] = test
        print(f"  test set:      eps_rel {test[0]:.3e} ± {test[1]:.3e}   "
              f"eps_abs {test[2]:.3e} ± {test[3]:.3e}")

    cfg = CFGS[problem]
    gs = cfg["grid_size"]
    if problem == "elliptic":
        ex = elliptic_exact_grids(gs)
        ex2 = elliptic_exact_grids(2 * gs - 1)
        u_disc = elliptic_discrete_reference()
        out = net_forward(model, ex["yd"][None], ex["f"][None],
                          problem, device)[0]
        out2 = net_forward(model, ex2["yd"][None], ex2["f"][None],
                           problem, device)[0]
    else:
        ex = parabolic_exact_grids(gs, gs)
        ex2 = parabolic_exact_grids(2 * gs - 1, 2 * gs - 1)
        u_disc = parabolic_discrete_reference()
        out = net_forward(model, ex["yd"][None], ex["f"][None],
                          problem, device)[0]
        out2 = net_forward(model, ex2["yd"][None], ex2["f"][None],
                           problem, device)[0]

    rel_an, _ = rel_abs_err(out, ex["u"], problem)
    rel_disc, _ = rel_abs_err(out, u_disc, problem)
    rel_an2, _ = rel_abs_err(out2, ex2["u"], problem)
    rel_ctx, _ = rel_abs_err(u_disc, ex["u"], problem)
    row["exact"] = (rel_an, rel_disc, rel_an2, rel_ctx)
    print(f"  exact instance @ {gs}: rel vs analytic {rel_an:.3e}, "
          f"vs discrete ref {rel_disc:.3e} "
          f"(discretization error of ref: {rel_ctx:.3e})")
    print(f"  exact instance @ {2*gs-1} (zero-shot): rel vs analytic {rel_an2:.3e}")
    return row


def print_latex(rows):
    print("\n% ---- C10 iUzawa-Net: Section-3 benchmarks (LaTeX body) ----")
    print(r"% problem & model & test $\varepsilon_{\mathrm{rel}}$ "
          r"& test $\varepsilon_{\mathrm{abs}}$ "
          r"& exact$_{\mathrm{rel}}$ (native) & exact$_{\mathrm{rel}}$ (2$\times$) \\")
    for r in rows:
        t = r.get("test")
        te = (f"${t[0]:.2e} \\pm {t[1]:.2e}$ & ${t[2]:.2e} \\pm {t[3]:.2e}$"
              if t else "--- & ---")
        e = r["exact"]
        print(f"\\texttt{{{r['problem']}}} & \\texttt{{{r['label']}}} & {te} & "
              f"${e[0]:.2e}$ & ${e[2]:.2e}$ \\\\")


def main():
    parser = argparse.ArgumentParser(description="Evaluate iUzawa-Net")
    parser.add_argument("--problem", choices=["elliptic", "parabolic", "both"],
                        default="both")
    parser.add_argument("--variant", choices=["full", "shared", "both"],
                        default="both")
    parser.add_argument("--smoke", action="store_true",
                        help="cap the test set at 128 samples")
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--ckpt-dir", default=CKPT_DIR)
    args = parser.parse_args()

    n_max = args.n_test or (128 if args.smoke else None)
    dev = torch.device(args.device)

    print("=" * 60)
    print("iUzawa-Net evaluation")
    print("=" * 60)

    problems = ["elliptic", "parabolic"] if args.problem == "both" else [args.problem]
    variants = ["full", "shared"] if args.variant == "both" else [args.variant]

    rows = []
    for problem in problems:
        for variant in variants:
            row = evaluate_model(problem, variant, dev, args.data_dir,
                                 args.ckpt_dir, n_max)
            if row is not None:
                rows.append(row)

    if rows:
        print_latex(rows)
    print("\nDone.")


if __name__ == "__main__":
    main()
