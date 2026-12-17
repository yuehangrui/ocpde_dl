#!/usr/bin/env python3
"""Evaluate the five operator learning models on constrained OCP data.

All models learn (f, yd) -> (y, p̃), with u = clamp(-p̃/√α, a, b).

Usage:
    PYTHONPATH=. python \
        dl_experiments/sec3_constrained/operator_learning/eval_operators.py --smoke
"""

from __future__ import annotations

import sys, os, time, argparse

import numpy as np
import torch
import torch.nn as nn

from neural_operator.deeponet import DeepONet, FEDONet
from neural_operator.mimoonet import MIMOONet, MIMOFEDONet
from iuzawa_net import FNO

CFG = {
    "gs": 33, "alpha": 1e-3, "sqrt_alpha": 0.0316227766,
    "a_bound": -5.0, "b_bound": 5.0,
    "latent_dim": 56, "branch_hidden": [300, 300, 300],
    "trunk_hidden": [300, 300, 300], "n_freq": 64, "sigma": 1.0,
}

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CKPT_DIR = os.path.join(_ROOT, "constrained_operator", "checkpoints")
DATA_DIR = os.path.join(_ROOT, "constrained_operator", "data")
TABLES_DIR = os.path.join(_ROOT, "tables")


def patch_trunk(model, out_dim):
    model.trunk.out_dim = out_dim
    old = list(model.trunk.net.children())
    model.trunk.net = nn.Sequential(
        *old[:-1], nn.Linear(old[-1].in_features, model.trunk.latent_dim * out_dim))
    return model


def build_grid_coords(gs=33):
    gx = np.linspace(0, 1, gs)
    xx, yy = np.meshgrid(gx, gx, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def build_deeponet(n_sensors, cfg, dev):
    m = DeepONet(n_sensors, latent_dim=cfg["latent_dim"],
                 branch_hidden=cfg["branch_hidden"],
                 trunk_hidden=cfg["trunk_hidden"], alpha=cfg["alpha"])
    return patch_trunk(m, 2).float().to(dev)


def build_fedonet(n_sensors, cfg, dev):
    m = FEDONet(n_sensors, latent_dim=cfg["latent_dim"],
                branch_hidden=cfg["branch_hidden"],
                trunk_hidden=cfg["trunk_hidden"], alpha=cfg["alpha"],
                n_freq=cfg["n_freq"], sigma=cfg["sigma"])
    return patch_trunk(m, 2).float().to(dev)


def build_fno(cfg, dev):
    gs = cfg["gs"]
    return FNO(domain_dim=2, input_channels=2, output_channels=2, layers=4,
               modes=(12, 12), width=32, width_pre_proj=128,
               train_res=(gs, gs), padding=(3, 3)).float().to(dev)


def build_mimoonet(n_sensors, cfg, dev):
    return MIMOONet(n_sensors, latent_dim=cfg["latent_dim"],
                    branch_hidden=cfg["branch_hidden"],
                    trunk_hidden=cfg["trunk_hidden"], alpha=cfg["alpha"]).float().to(dev)


def build_mimofedonet(n_sensors, cfg, dev):
    return MIMOFEDONet(n_sensors, latent_dim=cfg["latent_dim"],
                       branch_hidden=cfg["branch_hidden"],
                       trunk_hidden=cfg["trunk_hidden"], alpha=cfg["alpha"],
                       n_freq=cfg["n_freq"], sigma=cfg["sigma"]).float().to(dev)


def load_test_data(data_dir, prefix="grid_constrained", gs=33):
    path = os.path.join(data_dir, f"{prefix}_test.npz")
    d = np.load(path, allow_pickle=True)
    return (torch.from_numpy(d["f"].astype(np.float32)),
            torch.from_numpy(d["yd"].astype(np.float32)),
            torch.from_numpy(d["y"].astype(np.float32)),
            torch.from_numpy(d["u"].astype(np.float32)),
            torch.from_numpy(d["p"].astype(np.float32)))


@torch.no_grad()
def evaluate_model(model, f_test, yd_test, y_ref, u_ref, p_ref,
                   grid_coords, cfg, dev, mode="deeponet"):
    sa = cfg["sqrt_alpha"]; a_val = cfg["a_bound"]; b_val = cfg["b_bound"]
    batch_size = 256; n_test = f_test.shape[0]
    rel_err_y, rel_err_u, rel_err_p = [], [], []

    for start in range(0, n_test, batch_size):
        end = min(start + batch_size, n_test)
        f_batch = f_test[start:end].to(dev)
        yd_batch = yd_test[start:end].to(dev)

        if mode == "fno":
            inp = torch.stack([f_batch, yd_batch], dim=-1)
            pred = model(inp)
            y_pred = pred[..., 0].reshape(end - start, -1)
            pt_pred = pred[..., 1].reshape(end - start, -1)
        else:
            f_flat = f_batch.reshape(end - start, -1)
            yd_flat = yd_batch.reshape(end - start, -1)
            coords = grid_coords.to(dev)
            pred = model(f_flat, yd_flat, coords)
            y_pred = pred[:, :, 0]; pt_pred = pred[:, :, 1]

        u_pred = torch.clamp(-pt_pred / sa, a_val, b_val)
        y_t = y_ref[start:end].reshape(end - start, -1).to(dev)
        u_t = u_ref[start:end].reshape(end - start, -1).to(dev)
        p_t = p_ref[start:end].reshape(end - start, -1).to(dev)

        for j in range(end - start):
            rel_err_y.append((torch.norm(y_pred[j] - y_t[j]) / torch.norm(y_t[j]).clamp_min(1e-30)).item())
            rel_err_u.append((torch.norm(u_pred[j] - u_t[j]) / torch.norm(u_t[j]).clamp_min(1e-30)).item())
            rel_err_p.append((torch.norm(pt_pred[j] - p_t[j] / sa) / torch.norm(p_t[j] / sa).clamp_min(1e-30)).item())

    ea = np.array
    return {"y_mean": ea(rel_err_y).mean(), "y_std": ea(rel_err_y).std(),
            "u_mean": ea(rel_err_u).mean(), "u_std": ea(rel_err_u).std(),
            "p_mean": ea(rel_err_p).mean(), "p_std": ea(rel_err_p).std()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    dev = torch.device(args.device); gs = CFG["gs"]; n_sensors = gs * gs

    print("=" * 60)
    print("Experiment C8: Operator Learning — Constrained OCP")
    print(f"  alpha={CFG['alpha']:.0e}, u in [{CFG['a_bound']},{CFG['b_bound']}]")
    f_test, yd_test, y_ref, u_ref, p_ref = load_test_data(DATA_DIR, gs=gs)
    n_test = min(len(f_test), 50 if args.smoke else len(f_test))
    f_test = f_test[:n_test]; yd_test = yd_test[:n_test]
    y_ref = y_ref[:n_test]; u_ref = u_ref[:n_test]; p_ref = p_ref[:n_test]
    print(f"  {n_test} test samples"); grid_coords = torch.from_numpy(build_grid_coords(gs)).to(dev)

    models_to_eval = [
        ("FNO", "fno_constrained.pt", "fno", build_fno, {}),
        ("FEDONet", "fedonet_constrained.pt", "deeponet", build_fedonet, {"n_sensors": n_sensors}),
        ("MIMO-FEDONet", "mimofedonet_constrained.pt", "deeponet", build_mimofedonet, {"n_sensors": n_sensors}),
        ("MIMOONet", "mimoonet_constrained.pt", "deeponet", build_mimoonet, {"n_sensors": n_sensors}),
        ("DeepONet", "deeponet_constrained.pt", "deeponet", build_deeponet, {"n_sensors": n_sensors}),
    ]

    results = {}
    print(f"\n[2] Evaluating {len(models_to_eval)} models...")
    for name, ckpt_name, mode, builder, kwargs in models_to_eval:
        ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
        if not os.path.exists(ckpt_path):
            print(f"  SKIP {name}: checkpoint not found"); continue
        print(f"  Loading {name}...", end=" ", flush=True)
        model = builder(cfg=CFG, dev=dev, **kwargs)
        model.load_state_dict(torch.load(ckpt_path, map_location=dev, weights_only=True))
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        warmup = 3
        for _ in range(warmup):
            if mode == "fno": _ = model(torch.randn(1, gs, gs, 2, device=dev))
            else: _ = model(torch.randn(1, n_sensors, device=dev), torch.randn(1, n_sensors, device=dev), grid_coords)
        if dev.type == "cuda": torch.cuda.synchronize()
        n_timing = 100; t0 = time.perf_counter()
        for _ in range(n_timing):
            if mode == "fno": _ = model(torch.randn(1, gs, gs, 2, device=dev))
            else: _ = model(torch.randn(1, n_sensors, device=dev), torch.randn(1, n_sensors, device=dev), grid_coords)
        if dev.type == "cuda": torch.cuda.synchronize()
        t_inf = (time.perf_counter() - t0) / n_timing * 1000
        print(f"params={n_params:,} t_inf={t_inf:.3f}ms", flush=True)
        err = evaluate_model(model, f_test, yd_test, y_ref, u_ref, p_ref, grid_coords, CFG, dev, mode=mode)
        results[name] = {**err, "params": n_params, "t_inf": t_inf}

    print(f"\n[3] LaTeX table...")
    os.makedirs(TABLES_DIR, exist_ok=True)
    table_path = os.path.join(TABLES_DIR, "e8_operator_accuracy.tex")
    ordered = sorted(results.items(), key=lambda kv: kv[1]["u_mean"])

    def _fmt(v):
        if v == 0: return "0"
        e = int(np.floor(np.log10(abs(v)))); m = v / 10**e
        return f"{m:.2f}{{\\times}}10^{{{e}}}"

    lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
             "Model & $\\|y_h-y^*\\|/\\|y^*\\|$ & $\\|u_h-u^*\\|/\\|u^*\\|$ & $t_{\\text{inf}}$ (ms) & Params \\\\", "\\midrule"]
    for i, (name, r) in enumerate(ordered):
        if i > 0: lines.append("\\addlinespace")
        params_str = f"{r['params']/1e6:.2f}M".replace(".", ".")
        lines.append(f"{name} & ${_fmt(r['y_mean'])}$ & ${_fmt(r['u_mean'])}$ & ${r['t_inf']:.3f}$ & {params_str} \\\\")
        lines.append(f" & \\raisebox{{2pt}}{{$\\scriptscriptstyle\\pm {_fmt(r['y_std'])}$}} & \\raisebox{{2pt}}{{$\\scriptscriptstyle\\pm {_fmt(r['u_std'])}$}} & & \\\\")
    lines.append("\\bottomrule"); lines.append("\\end{tabular}")
    with open(table_path, "w") as f: f.write("\n".join(lines) + "\n")
    print(f"  Saved: {table_path}\nDone.")

if __name__ == "__main__":
    main()
