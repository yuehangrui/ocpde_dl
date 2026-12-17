#!/usr/bin/env python3
"""Evaluate all trained operator learning models on semilinear test data.

train_*.py checkpoints (the refined checkpoint is used for branch/trunk networks
when present): per-instance relative M-norm errors (mean ± population sd) of
y, u, p̃ and, on CUDA, the inference time per sample = median of 10
synchronized passes over the 500 GPU-resident test inputs (batch 128, 3 warm-up
passes). RB-DINO (if its checkpoint exists): relative L2 errors of y, u, p̃ on
the 33×33 grid.

Usage:
    python dl_experiments/sec2_unconstrained/operator_learning/evaluate_models.py \
        --data-dir neural_operator/data --ckpt-dir RUN
"""


import sys, os
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(_PROJECT_ROOT, "fem")) and _PROJECT_ROOT != "/":
    _PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

import argparse, time
import numpy as np
import torch
import torch.nn as nn
from neural_operator.unconstrained import (
    DeepONet, FEDONet, FNO2d, RB_DINO,
    SurveyOperator, evaluate_test, load_fields,
)

CFG = {
    "de": {  # DeepONet / FEDONet
        "latent_dim": 56,
        "branch_hidden": [300, 300, 300],
        "trunk_hidden": [300, 300, 300],
        "n_freq": 64, "sigma": 1.0,
    },
    "fno": {
        "modes": 12, "width": 32, "n_layers": 4,
    },
    "rb_dino": {
        "r_U": 30, "r_Y": 30, "hidden_dim": 256,
    },
    "alpha": 1e-3,
    "sqrt_alpha": 0.0316227766,
    "gs": 33,
    "batch_size": 256,
    "survey_batch_size": 128,
}


def build_grid_coords(gs=33):
    """Regular grid coordinates on [0,1]² → (gs*gs, 2)."""
    gx = np.linspace(0, 1, gs)
    xx, yy = np.meshgrid(gx, gx, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def load_grid_data(tag, device, gs=33, prefix="grid_semilinear", data_dir="data"):
    """Load grid test data."""
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    d = np.load(path)
    sa = CFG["sqrt_alpha"]

    f_t = torch.from_numpy(
        d["f"].reshape(-1, gs * gs).astype(np.float32)).to(device)
    yd_t = torch.from_numpy(
        d["yd"].reshape(-1, gs * gs).astype(np.float32)).to(device)
    tgt = torch.from_numpy(np.stack([
        d["y"].reshape(-1, gs * gs),
        d["p"].reshape(-1, gs * gs) / sa,
    ], axis=-1).astype(np.float32)).to(device)

    inp_grid = torch.from_numpy(np.stack([
        d["f"].astype(np.float32), d["yd"].astype(np.float32)], axis=1)).to(device)
    tgt_grid = torch.from_numpy(np.stack([
        d["y"].astype(np.float32), d["p"].astype(np.float32) / sa], axis=1)).to(device)

    return f_t, yd_t, tgt, inp_grid, tgt_grid


SURVEY_MODELS = [("DeepONet", "deeponet"), ("FEDONet", "fedonet"), ("FNO", "fno"),
                 ("MIMOONet", "mimoonet"), ("MIMO-FEDONet", "mimofedonet")]


def build_survey_model(name, ckpt_path, dev):
    """Load a train_*.py checkpoint; refined branch/trunk runs are float64."""
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = SurveyOperator(name, config["input_scale"], config["output_scale"]).to(dev)
    if config.get("dtype") == "float64":
        if name == "fno":
            raise ValueError("No float64 FNO protocol")
        model.double()
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def build_rb_dino(dev, free_gi, free_gj):
    """Build RB-DINO with pre-computed bases."""
    import json
    dino_dir = os.path.join(os.path.dirname(__file__), "..", "..",
                            "src", "ocpde", "learning", "data_files", "dino")
    bases = np.load(os.path.join(dino_dir, "dino_bases.npz"))
    meta  = json.load(open(os.path.join(dino_dir, "dino_metadata.json")))

    Psi = bases["Psi"]  # (D_in, r_U)
    Phi = bases["Phi"]  # (D_out, r_Y)
    model = RB_DINO(Psi, Phi,
                    hidden_dim=CFG["rb_dino"]["hidden_dim"],
                    activation='gelu')
    model.free_gi = free_gi
    model.free_gj = free_gj
    return model.float().to(dev)


def _build_fem_grid_mapping():
    """Return free_gi, free_gj: grid indices of the FEM free DOFs (for RB-DINO)."""
    from fem.mesh import CoarsePartition, Mesh, initial_mesh
    from fem.mg import MgTorch

    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=5)
    free_idx = mg.freeDOF_op.coalesce().indices()[1].unique().cpu().numpy()
    free_xy = mg.node[free_idx, :]

    gs = 33
    h = 1.0 / (gs - 1)
    free_gi = np.round(free_xy[:, 1] / h).astype(int)  # row index
    free_gj = np.round(free_xy[:, 0] / h).astype(int)  # col index
    return free_gi, free_gj


@torch.no_grad()
def compute_errors_grid(pred, tgt, sqrt_alpha):
    """Relative L2 errors (pred, tgt in (N, 2, H, W) or flattened)."""
    if pred.dim() == 4:  # (N, C, H, W)
        y_p  = pred[:, 0].reshape(-1)
        pt_p = pred[:, 1].reshape(-1)
        y_t  = tgt[:, 0].reshape(-1)
        pt_t = tgt[:, 1].reshape(-1)
    else:  # (N, M, C) flattened
        y_p  = pred[..., 0].reshape(-1)
        pt_p = pred[..., 1].reshape(-1)
        y_t  = tgt[..., 0].reshape(-1)
        pt_t = tgt[..., 1].reshape(-1)

    ry = (torch.norm(y_p - y_t) / torch.norm(y_t)).item()
    rp = (torch.norm(pt_p - pt_t) / torch.norm(pt_t)).item()

    up = -pt_p / sqrt_alpha
    ut = -pt_t / sqrt_alpha
    ru = (torch.norm(up - ut) / torch.norm(ut)).item()
    return ry, ru, rp


@torch.no_grad()
@torch.no_grad()
def eval_survey_model(model, data_dir, dev, prefix):
    """Return per-instance M-norm errors, parameter counts and the inference timing."""
    bs = CFG["survey_batch_size"]
    metrics = evaluate_test(model, data_dir, dev, bs, prefix=prefix)
    n_p = sum(p.numel() for p in model.parameters())
    n_real = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
    t_ms = float("nan")
    if dev.type == "cuda":
        inputs, _ = load_fields(data_dir, "test", dev, next(model.parameters()).dtype, prefix)
        if len(inputs) != 500:
            raise RuntimeError("The timing protocol requires 500 test inputs")

        def forward_test_set():
            for part in inputs.split(bs):
                model(part)

        for _ in range(3):
            forward_test_set()
        torch.cuda.synchronize()
        elapsed = []
        for _ in range(10):
            torch.cuda.synchronize()
            start = time.perf_counter()
            forward_test_set()
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
        t_ms = 1000 * float(np.median(elapsed)) / 500
    return metrics, t_ms, n_p, n_real


@torch.no_grad()
def eval_rb_dino(model, inp_grid, tgt_grid, bs, sa):
    """Evaluate RB-DINO: grid → forward_grid → grid."""
    model.eval()
    N = inp_grid.shape[0]
    H, W = inp_grid.shape[2], inp_grid.shape[3]
    fi = model.free_gi
    fj = model.free_gj
    preds = []
    t0 = time.perf_counter()
    for i in range(0, N, bs):
        ii = slice(i, min(i + bs, N))
        f_g  = inp_grid[ii, 0]  # (B, H, W)
        yd_g = inp_grid[ii, 1]
        y_g, pt_g = model.forward_grid(f_g, yd_g, fi, fj)
        preds.append(torch.stack([y_g, pt_g], dim=1))  # (B, 2, H, W)
    t_inf = time.perf_counter() - t0
    pred_all = torch.cat(preds, dim=0)
    ry, ru, rp = compute_errors_grid(pred_all, tgt_grid, sa)
    n_p = sum(p.numel() for p in model.parameters())
    return ry, ru, rp, t_inf, n_p


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate all operator learning models")
    parser.add_argument("--data-prefix", default="grid_semilinear")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dev = torch.device(args.device)
    gs = CFG["gs"]
    sa = CFG["sqrt_alpha"]
    bs = CFG["batch_size"]

    print(f"\n{'='*70}")
    print(f"Operator Learning Model Evaluation")
    print(f"  Data: {args.data_prefix}  |  Grid: {gs}×{gs}  |  α={CFG['alpha']}")
    print(f"  Device: {dev}")
    print(f"{'='*70}")

    print("\nLoading test data...")
    coords = torch.from_numpy(build_grid_coords(gs)).to(dev)
    f_te, yd_te, tgt_te, inp_grid, tgt_grid = load_grid_data(
        "test", dev, gs, args.data_prefix, args.data_dir)
    N_TE = len(f_te)
    print(f"  Test samples: {N_TE}")

    free_gi = free_gj = None
    try:
        free_gi, free_gj = _build_fem_grid_mapping()
        print(f"  FEM mapping: {len(free_gi)} free DOFs → grid indices")
    except Exception as e:
        print(f"  FEM mapping skipped: {e}")

    results = {}

    for label, name in SURVEY_MODELS:
        ckpt = os.path.join(args.ckpt_dir, f"{name}_grid_refined.pt")
        if name == "fno" or not os.path.exists(ckpt):
            ckpt = os.path.join(args.ckpt_dir, f"{name}_grid.pt")
        print(f"\n{'─'*60}\n[{label}]")
        if not os.path.exists(ckpt):
            print(f"  ✗ checkpoint not found: {ckpt}")
            continue

        model = build_survey_model(name, ckpt, dev)
        metrics, t_ms, n_p, n_real = eval_survey_model(
            model, args.data_dir, dev, args.data_prefix)
        r = {"ry": metrics["y"]["mean_relative_M_error"], "ry_sd": metrics["y"]["std_population"],
             "ru": metrics["u"]["mean_relative_M_error"], "ru_sd": metrics["u"]["std_population"],
             "rp": metrics["p"]["mean_relative_M_error"], "rp_sd": metrics["p"]["std_population"],
             "time": t_ms, "time_unit": "ms/sample", "params": n_p, "real_params": n_real}
        results[label] = r
        print(f"  y={r['ry']:.4e}±{r['ry_sd']:.2e}  u={r['ru']:.4e}±{r['ru_sd']:.2e}  "
              f"p={r['rp']:.4e}±{r['rp_sd']:.2e}  t={t_ms:.4f} ms/sample  "
              f"params={n_p:,}  [{os.path.basename(ckpt)}]")

    ckpt = os.path.join(args.ckpt_dir, "rb_dino_mr_n6_800x800.pt")
    if not os.path.exists(ckpt):
        alt = os.path.join(os.path.dirname(__file__), "..", "..",
                           "src", "ocpde", "learning", "checkpoints",
                           "rb_dino_mr_n6_800x800.pt")
        if os.path.exists(alt):
            ckpt = alt
    name = "RB-DINO (grid)"
    print(f"\n{'─'*60}\n[{name}]")
    if os.path.exists(ckpt) and free_gi is not None:
        try:
            model = build_rb_dino(dev, free_gi, free_gj)
            state = torch.load(ckpt, map_location=dev, weights_only=True)
            model.load_state_dict(state)
            ry, ru, rp, t_inf, n_p = eval_rb_dino(
                model, inp_grid, tgt_grid, bs, sa)
            results[name] = {"ry": ry, "ru": ru, "rp": rp,
                             "time": t_inf, "params": n_p}
            print(f"  y={ry:.4e}  u={ru:.4e}  p̃={rp:.4e}  "
                  f"t={t_inf:.2f}s  params={n_p:,}")
        except RuntimeError as e:
            print(f"  ✗ checkpoint mismatch: {str(e)[:80]}...")
    else:
        print(f"  ✗ checkpoint not found: {ckpt}")

    if not results:
        print("\nNo models to evaluate.")
        return

    print(f"\n{'='*70}")
    print(f"Summary  |  {args.data_prefix}  |  N_test={N_TE}")
    print(f"{'='*70}")
    print(f"  {'Model':<20} {'y err':>10} {'u err':>10} {'p̃ err':>10} "
          f"{'Time(s)':>8} {'Params':>10}")
    print(f"  {'─'*60}")

    for name, r in results.items():
        print(f"  {name:<20} {r['ry']:>10.4e} {r['ru']:>10.4e} "
              f"{r['rp']:>10.4e} {r['time']:>8.4f} {r['params']:>10,}  "
              f"({r.get('time_unit', 's total')})")

    if len(results) >= 2:
        print(f"\n  Best per metric:")
        for k, label in [("ry", "y (state)"), ("ru", "u (control)"),
                         ("rp", "p̃ (adjoint)")]:
            best_name = min(results, key=lambda n: results[n][k])
            print(f"    {label:<14}: {best_name} ({results[best_name][k]:.4e})")

    print()


if __name__ == "__main__":
    main()
