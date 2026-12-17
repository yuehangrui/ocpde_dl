#!/usr/bin/env python3
"""Train variable-bound operator learning models on constrained OCP data.

Models learn (f, yd, ua, ub) → (y, p̃), then u = clamp(-p̃/√α, ua, ub).

Usage:
    python dl_experiments/sec3_constrained/operator_learning/train_var.py \
        --model deeponet --smoke
    python dl_experiments/sec3_constrained/operator_learning/train_var.py --model fno
"""

import sys, os
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, _ROOT)

import argparse, time
import numpy as np
import torch
import torch.nn as nn

from constrained_operator.models_var import VarDeepONet, VarFEDONet, VarMIMOONet, VarMIMOFEDONet
from neural_operator.fno import FNO2d

CFG = {
    "latent_dim":     56,
    "branch_hidden":  [300, 300, 300],
    "trunk_hidden":   [300, 300, 300],
    "batch_size":     1024,
    "lr":             5e-4,
    "epochs":         1600,
    "alpha":          1e-3,
    "sqrt_alpha":     0.0316227766,
    "grad_clip":      1.0,
    "weight_decay":   1e-5,
    "n_freq":         64,
    "sigma":          1.0,
    "gs":             33,
}
FNO_CFG = {"batch_size": 32, "lr": 1e-3, "epochs": 1600,
           "alpha": 1e-3, "sqrt_alpha": 0.0316227766, "gs": 33}

DATA_DIR = os.path.join(_ROOT, "constrained_operator", "data")
OUT_DIR  = os.path.join(_ROOT, "constrained_operator", "checkpoints")
DATA_PREFIX = "grid_constrained_var"


def build_grid_coords(gs=33):
    gx = np.linspace(0, 1, gs)
    xx, yy = np.meshgrid(gx, gx, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def load_grid_data_var(tag, device, gs=33, prefix=DATA_PREFIX, data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    d = np.load(path)
    sa = CFG["sqrt_alpha"]
    f_t  = torch.from_numpy(d["f"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    yd_t = torch.from_numpy(d["yd"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    ua_t = torch.from_numpy(d["ua"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    ub_t = torch.from_numpy(d["ub"].reshape(-1, gs*gs).astype(np.float32)).to(device)
    tgt  = torch.from_numpy(np.stack([
        d["y"].reshape(-1, gs*gs), d["p"].reshape(-1, gs*gs) / sa,
    ], axis=-1).astype(np.float32)).to(device)
    print(f"  {tag}: f={list(f_t.shape)}, tgt(y,p̃)={list(tgt.shape)}")
    return f_t, yd_t, ua_t, ub_t, tgt


def load_grid_data_fno_var(tag, device, prefix=DATA_PREFIX, data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    d = np.load(path)
    sa = CFG["sqrt_alpha"]
    inp = torch.from_numpy(np.stack([
        d["f"].astype(np.float32), d["yd"].astype(np.float32),
        d["ua"].astype(np.float32), d["ub"].astype(np.float32),
    ], axis=1)).to(device)
    tgt = torch.from_numpy(np.stack([
        d["y"].astype(np.float32), d["p"].astype(np.float32) / sa,
    ], axis=1)).to(device)
    print(f"  {tag}: inp={list(inp.shape)}, tgt={list(tgt.shape)}")
    return inp, tgt


@torch.no_grad()
def compute_errors_var(pred, tgt, sqrt_alpha, ua, ub):
    """Relative L2 errors with per-sample constraint bounds."""
    y_p, pt_p = pred[..., 0].reshape(-1), pred[..., 1].reshape(-1)
    y_t, pt_t = tgt[..., 0].reshape(-1), tgt[..., 1].reshape(-1)
    ua_f = ua.reshape(-1); ub_f = ub.reshape(-1)

    ry = (torch.norm(y_p - y_t) / torch.norm(y_t)).item()
    rp = (torch.norm(pt_p - pt_t) / torch.norm(pt_t)).item()

    up = torch.clamp(-pt_p / sqrt_alpha, ua_f, ub_f)
    ut = torch.clamp(-pt_t / sqrt_alpha, ua_f, ub_f)
    ru = (torch.norm(up - ut) / torch.norm(ut)).item()

    viol = ((up < ua_f - 1e-12) | (up > ub_f + 1e-12)).sum().item()
    return ry, ru, rp, viol


def build_var_deeponet(n_sensors, cfg, dev):
    return VarDeepONet(n_sensors, latent_dim=cfg["latent_dim"],
                       branch_hidden=cfg["branch_hidden"],
                       trunk_hidden=cfg["trunk_hidden"],
                       alpha=cfg["alpha"]).float().to(dev)

def build_var_fedonet(n_sensors, cfg, dev):
    return VarFEDONet(n_sensors, latent_dim=cfg["latent_dim"],
                      branch_hidden=cfg["branch_hidden"],
                      trunk_hidden=cfg["trunk_hidden"],
                      alpha=cfg["alpha"], n_freq=cfg["n_freq"],
                      sigma=cfg["sigma"]).float().to(dev)

def build_var_mimoonet(n_sensors, cfg, dev):
    return VarMIMOONet(n_sensors, latent_dim=cfg["latent_dim"],
                       branch_hidden=cfg["branch_hidden"],
                       trunk_hidden=cfg["trunk_hidden"],
                       alpha=cfg["alpha"]).float().to(dev)

def build_var_mimofedonet(n_sensors, cfg, dev):
    return VarMIMOFEDONet(n_sensors, latent_dim=cfg["latent_dim"],
                          branch_hidden=cfg["branch_hidden"],
                          trunk_hidden=cfg["trunk_hidden"],
                          alpha=cfg["alpha"], n_freq=cfg["n_freq"],
                          sigma=cfg["sigma"]).float().to(dev)

def build_var_fno(cfg, dev):
    return FNO2d(modes=12, width=32, n_layers=4,
                 in_channels=4, out_channels=2).float().to(dev)


def train_de_style(model, f_tr, yd_tr, ua_tr, ub_tr, tgt_tr,
                    f_va, yd_va, ua_va, ub_va, tgt_va,
                    grid_coords, cfg, dev, ckpt_path):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()
    bs = cfg["batch_size"]; gc = cfg.get("grad_clip")
    sa = cfg["sqrt_alpha"]
    N_TR, N_VA = len(f_tr), len(f_va)
    best_va, best_ep = float('inf'), 0
    t0 = time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        model.train(); perm = torch.randperm(N_TR); tr_loss = 0.0
        for i in range(0, N_TR, bs):
            idx = perm[i:i + bs]
            pred = model(f_tr[idx], yd_tr[idx], ua_tr[idx], ub_tr[idx], grid_coords)
            loss = loss_fn(pred, tgt_tr[idx])
            opt.zero_grad(); loss.backward()
            if gc: torch.nn.utils.clip_grad_norm_(model.parameters(), gc)
            opt.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= N_TR

        model.eval(); va_loss = 0.0
        with torch.no_grad():
            for i in range(0, N_VA, bs * 2):
                ii = slice(i, min(i + bs * 2, N_VA))
                pred = model(f_va[ii], yd_va[ii], ua_va[ii], ub_va[ii], grid_coords)
                va_loss += loss_fn(pred, tgt_va[ii]).item() * (ii.stop - ii.start)
        va_loss /= N_VA; sch.step()

        if va_loss < best_va:
            best_va, best_ep = va_loss, ep
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        if ep % max(1, cfg["epochs"] // 5) == 0 or ep == 1:
            with torch.no_grad():
                pred = model(f_va, yd_va, ua_va, ub_va, grid_coords)
                ry, ru, rp, viol = compute_errors_var(
                    pred, tgt_va, sa, ua_va, ub_va)
            print(f"  ep {ep:4d}/{cfg['epochs']}  tr={tr_loss:.6f} va={va_loss:.6f}  "
                  f"ry={ry:.4f} ru={ru:.4f} rp={rp:.4f} viol={viol}  "
                  f"{time.perf_counter()-t0:.0f}s")
    return best_ep


def train_fno_style(model, inp_tr, tgt_tr, inp_va, tgt_va,
                     ua_va, ub_va, cfg, dev, ckpt_path):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=30, factor=0.5)
    loss_fn = nn.MSELoss()
    bs = cfg["batch_size"]; sa = cfg["sqrt_alpha"]
    N_TR, N_VA = inp_tr.shape[0], inp_va.shape[0]
    best_va, best_ep = float('inf'), 0
    t0 = time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        model.train(); perm = torch.randperm(N_TR); tr_loss = 0.0
        for i in range(0, N_TR, bs):
            idx = perm[i:i + bs]
            loss = loss_fn(model(inp_tr[idx]), tgt_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= N_TR

        model.eval(); va_loss = 0.0
        with torch.no_grad():
            for i in range(0, N_VA, bs * 4):
                ii = slice(i, min(i + bs * 4, N_VA))
                va_loss += loss_fn(model(inp_va[ii]), tgt_va[ii]).item() * (ii.stop - ii.start)
        va_loss /= N_VA; sch.step(va_loss)

        if va_loss < best_va:
            best_va, best_ep = va_loss, ep
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        if ep % max(1, cfg["epochs"] // 5) == 0 or ep == 1:
            with torch.no_grad():
                pred = model(inp_va)
                ry, ru, rp, viol = compute_errors_var(
                    pred.permute(0, 2, 3, 1),
                    tgt_va.permute(0, 2, 3, 1), sa,
                    ua_va.reshape(-1, 33*33), ub_va.reshape(-1, 33*33))
            print(f"  ep {ep:4d}/{cfg['epochs']}  tr={tr_loss:.6f} va={va_loss:.6f}  "
                  f"ry={ry:.4f} ru={ru:.4f} rp={rp:.4f} viol={viol}  "
                  f"{time.perf_counter()-t0:.0f}s")
    return best_ep


MODELS = {
    "deeponet": ("VarDeepONet", "vardeeponet_constrained.pt", "de", build_var_deeponet),
    "fedonet":  ("VarFEDONet",  "varfedonet_constrained.pt",  "de", build_var_fedonet),
    "fno":      ("VarFNO",      "varfno_constrained.pt",      "fno", build_var_fno),
    "mimoonet": ("VarMIMOONet", "varmimoonet_constrained.pt", "de", build_var_mimoonet),
    "mimofedonet": ("VarMIMO-FEDONet", "varmimofedonet_constrained.pt", "de", build_var_mimofedonet),
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deeponet", choices=list(MODELS.keys()))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    name, ckpt_name, mode, builder = MODELS[args.model]
    dev = torch.device(args.device)
    cfg = CFG if mode == "de" else FNO_CFG
    if args.smoke: cfg["epochs"] = 200
    gs = cfg["gs"]; n_sensors = gs * gs; sa = cfg["sqrt_alpha"]

    print(f"{name} — variable-bound constrained OCP: u ∈ [ua(x), ub(x)]")
    print(f"  epochs={cfg['epochs']}, lr={cfg['lr']}")

    print(f"\n[1/3] Loading data ({args.data_dir}/{DATA_PREFIX}_*...)")
    grid_coords = torch.from_numpy(build_grid_coords(gs)).to(dev)

    if mode == "fno":
        inp_tr, tgt_tr = load_grid_data_fno_var("train", dev, DATA_PREFIX, args.data_dir)
        inp_va, tgt_va = load_grid_data_fno_var("val", dev, DATA_PREFIX, args.data_dir)
        _, _, ua_va, ub_va, _ = load_grid_data_var("val", dev, gs, DATA_PREFIX, args.data_dir)
    else:
        f_tr, yd_tr, ua_tr, ub_tr, tgt_tr = load_grid_data_var("train", dev, gs, DATA_PREFIX, args.data_dir)
        f_va, yd_va, ua_va, ub_va, tgt_va = load_grid_data_var("val", dev, gs, DATA_PREFIX, args.data_dir)

    print(f"\n[2/3] Building {name}...")
    if mode == "fno":
        model = builder(cfg, dev)
    else:
        model = builder(n_sensors, cfg, dev)
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[3/3] Training ({cfg['epochs']} epochs)...")
    ckpt_path = os.path.join(args.out_dir, ckpt_name)

    if mode == "fno":
        best_ep = train_fno_style(model, inp_tr, tgt_tr, inp_va, tgt_va,
                                   ua_va, ub_va, cfg, dev, ckpt_path)
    else:
        best_ep = train_de_style(model, f_tr, yd_tr, ua_tr, ub_tr, tgt_tr,
                                  f_va, yd_va, ua_va, ub_va, tgt_va,
                                  grid_coords, cfg, dev, ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    print(f"\n{'='*50}\nTest Results (best @ ep {best_ep})\n{'='*50}")

    if mode == "fno":
        inp_te, tgt_te = load_grid_data_fno_var("test", dev, DATA_PREFIX, args.data_dir)
        _, _, ua_te, ub_te, tgt_flat = load_grid_data_var("test", dev, gs, DATA_PREFIX, args.data_dir)
        with torch.no_grad():
            pred = model(inp_te).permute(0, 2, 3, 1)
            ry, ru, rp, viol = compute_errors_var(pred, tgt_te.permute(0, 2, 3, 1), sa, ua_te, ub_te)
    else:
        f_te, yd_te, ua_te, ub_te, tgt_te = load_grid_data_var("test", dev, gs, DATA_PREFIX, args.data_dir)
        with torch.no_grad():
            pred = model(f_te, yd_te, ua_te, ub_te, grid_coords)
            ry, ru, rp, viol = compute_errors_var(pred, tgt_te, sa, ua_te, ub_te)

    print(f"  y:  rel L2 = {ry:.4e}")
    print(f"  u:  rel L2 = {ru:.4e}")
    print(f"  p̃:  rel L2 = {rp:.4e}")
    print(f"  violations: {viol} / {pred.shape[0]*pred.shape[1]}")
    print(f"\nDone. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
