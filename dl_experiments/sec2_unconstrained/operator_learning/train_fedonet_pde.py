#!/usr/bin/env python3
"""Train the FEDONet state operator (f, u) → y for the semilinear OCP.

FEDONet with Fourier trunk. Branch takes flattened grid values.
Inference: LBFGS + autodiff through network for optimal control.

Usage:
    python dl_experiments/sec2_unconstrained/operator_learning/train_fedonet_pde.py
"""


import sys, os

import argparse, time
import numpy as np
import torch
import torch.nn as nn
from neural_operator.unconstrained import FEDONet

CFG = {
    "latent_dim": 56, "branch_hidden": [300, 300, 300],
    "trunk_hidden": [300, 300, 300],
    "batch_size": 1024, "lr": 5e-4, "epochs": 1600,
    "alpha": 1e-3, "sqrt_alpha": 0.0316227766,
    "grad_clip": 1.0, "weight_decay": 1e-5,
    "n_freq": 64, "sigma": 1.0, "gs": 33,
}
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = _MODULE_DIR
while not os.path.exists(os.path.join(_PROJECT_ROOT, 'fem')) and _PROJECT_ROOT != '/':
    _PROJECT_ROOT = os.path.dirname(_PROJECT_ROOT)
DATA_DIR = os.path.join(_PROJECT_ROOT, "neural_operator", "data")
OUT_DIR = os.path.join(_PROJECT_ROOT, "neural_operator", "checkpoints")


def build_grid_coords(gs=33):
    gx = np.linspace(0, 1, gs)
    xx, yy = np.meshgrid(gx, gx, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def load_data(tag, device, gs=33, prefix="grid_semilinear", data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    d = np.load(path)
    f_t  = torch.from_numpy(d["f"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    u_t  = torch.from_numpy(d["u"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    y_t  = torch.from_numpy(d["y"].reshape(-1, gs*gs).astype(np.float32)[:, :, None]).to(device)
    print(f"  {tag}: f={list(f_t.shape)}, y={list(y_t.shape)}")
    return f_t, u_t, y_t


def build_model(n_sensors, cfg, dev):
    latent = cfg["latent_dim"]
    model = FEDONet(n_sensors, latent_dim=latent,
                    branch_hidden=cfg["branch_hidden"],
                    trunk_hidden=cfg["trunk_hidden"],
                    alpha=cfg["alpha"], n_freq=cfg["n_freq"], sigma=cfg["sigma"])
    model.trunk.out_dim = 1
    old = list(model.trunk.net.children())
    new_last = nn.Linear(old[-1].in_features, latent * 1)
    model.trunk.net = nn.Sequential(*old[:-1], new_last).to(dev)
    return model.float().to(dev)


@torch.no_grad()
def compute_errors(pred, tgt):
    return (torch.norm(pred.reshape(-1) - tgt.reshape(-1)) / torch.norm(tgt.reshape(-1))).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-prefix", default="grid_semilinear")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = CFG; dev = torch.device(args.device)
    if args.smoke: cfg["epochs"] = 200
    gs = cfg["gs"]; n_sensors = gs * gs

    print(f"FEDONet state (f,u)→y: latent={cfg['latent_dim']}, epochs={cfg['epochs']}")

    print("\n[1/3] Loading data...")
    coords = torch.from_numpy(build_grid_coords(gs)).to(dev)
    f_tr, u_tr, y_tr = load_data("train", dev, gs, args.data_prefix, args.data_dir)
    f_va, u_va, y_va = load_data("val", dev, gs, args.data_prefix, args.data_dir)
    N_TR = len(f_tr)

    print("\n[2/3] Building model...")
    model = build_model(n_sensors, cfg, dev)
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[3/3] Training ({cfg['epochs']} epochs)...")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()
    bs, gc = cfg["batch_size"], cfg["grad_clip"]
    best_va, t0 = float('inf'), time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        model.train(); perm = torch.randperm(N_TR); tr_loss = 0.0
        for i in range(0, N_TR, bs):
            idx = perm[i:i + bs]
            # Branch takes (f, u) separately; sum latents
            b = model.branch_f(f_tr[idx]) + model.branch_yd(u_tr[idx])
            t = model.trunk(coords)
            pred = torch.einsum('bp,nop->bno', b, t)
            pred[:, :, 0] *= (coords[:, 0]*(1-coords[:, 0]) * coords[:, 1]*(1-coords[:, 1])) * 16
            loss = loss_fn(pred, y_tr[idx])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gc)
            opt.step(); tr_loss += loss.item() * len(idx)
        tr_loss /= N_TR

        model.eval(); va_loss = 0.0
        with torch.no_grad():
            for i in range(0, len(f_va), bs * 2):
                ii = slice(i, min(i + bs * 2, len(f_va)))
                b = model.branch_f(f_va[ii]) + model.branch_yd(u_va[ii])
                t = model.trunk(coords)
                pred = torch.einsum('bp,nop->bno', b, t)
                pred[:, :, 0] *= (coords[:, 0]*(1-coords[:, 0]) * coords[:, 1]*(1-coords[:, 1])) * 16
                va_loss += loss_fn(pred, y_va[ii]).item() * (ii.stop - ii.start)
        va_loss /= len(f_va); sch.step()

        if va_loss < best_va:
            best_va = va_loss
            os.makedirs(args.out_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out_dir, "fedonet_pde.pt"))

        if ep % max(1, cfg["epochs"] // 5) == 0 or ep == 1:
            with torch.no_grad():
                b = model.branch_f(f_va) + model.branch_yd(u_va)
                pred = torch.einsum('bp,nop->bno', b, model.trunk(coords))
                pred[:, :, 0] *= (coords[:, 0]*(1-coords[:, 0]) * coords[:, 1]*(1-coords[:, 1])) * 16
                ry = compute_errors(pred, y_va)
            print(f"  ep {ep:4d}  tr={tr_loss:.6e}  va={va_loss:.6e}  ry={ry:.4e}  "
                  f"{time.perf_counter()-t0:.0f}s")

    ckpt = os.path.join(args.out_dir, "fedonet_pde.pt")
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    f_te, u_te, y_te = load_data("test", dev, gs, args.data_prefix, args.data_dir)
    with torch.no_grad():
        b = model.branch_f(f_te) + model.branch_yd(u_te)
        pred = torch.einsum('bp,nop->bno', b, model.trunk(coords))
        pred[:, :, 0] *= (coords[:, 0]*(1-coords[:, 0]) * coords[:, 1]*(1-coords[:, 1])) * 16
        ry = compute_errors(pred, y_te)
    print(f"\nTest: y rel L2 = {ry:.4e}")


if __name__ == "__main__":
    main()
