#!/usr/bin/env python3
"""Train 5 operator learning models on constrained OCP data.

Models: DeepONet, FEDONet, MIMOONet, MIMO-FEDONet (neural_operator) and the
FNO of iuzawa_net (coordinate channels, zero domain padding).
All trained on (f, yd) → (y, p̃) with u = clamp(-p̃/√α, a, b) for inference.

Usage:
    python dl_experiments/sec3_constrained/operator_learning/train_all.py \
        --model deeponet --smoke
    python dl_experiments/sec3_constrained/operator_learning/train_all.py --model fno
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

import sys, os
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse, time
import numpy as np
import torch
import torch.nn as nn

from neural_operator.deeponet import DeepONet, FEDONet
from neural_operator.mimoonet import MIMOONet, MIMOFEDONet
from iuzawa_net import FNO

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
    # Constraint bounds (matching data generation)
    "a_bound":        -5.0,
    "b_bound":         5.0,
}
# FNO: Adam, no gradient clipping or weight decay
FNO_CFG = {**CFG, "lr": 1e-3}
FNO_CFG.pop("grad_clip", None)
FNO_CFG.pop("weight_decay", None)
FNO_ARCH = dict(layers=4, modes=(12, 12), width=32, width_pre_proj=128, padding=(3, 3))

DATA_DIR = os.path.join(_PROJECT_ROOT, "constrained_operator", "data")
OUT_DIR = os.path.join(_PROJECT_ROOT, "constrained_operator", "checkpoints")
DATA_PREFIX = "grid_constrained"


def build_grid_coords(gs=33):
    gx = np.linspace(0, 1, gs)
    xx, yy = np.meshgrid(gx, gx, indexing='ij')
    return np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)


def load_grid_data(tag, device, gs=33, prefix=DATA_PREFIX, data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found — run gen_cc_linear_grid.py first")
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

    print(f"  {tag}: f={list(f_t.shape)}, tgt(y,p̃)={list(tgt.shape)}")
    return f_t, yd_t, tgt


def load_grid_data_fno(tag, device, prefix=DATA_PREFIX, data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    d = np.load(path)
    sa = CFG["sqrt_alpha"]
    inp = torch.from_numpy(np.stack([
        d["f"].astype(np.float32), d["yd"].astype(np.float32),
    ], axis=-1)).to(device)
    tgt = torch.from_numpy(np.stack([
        d["y"].astype(np.float32), d["p"].astype(np.float32) / sa,
    ], axis=-1)).to(device)
    print(f"  {tag}: inp={list(inp.shape)}, tgt={list(tgt.shape)}")
    return inp, tgt


@torch.no_grad()
def compute_errors_constrained(pred, tgt, sqrt_alpha, a_val, b_val):
    """Relative L2 errors with constrained control."""
    y_p  = pred[..., 0].reshape(-1)
    pt_p = pred[..., 1].reshape(-1)
    y_t  = tgt[..., 0].reshape(-1)
    pt_t = tgt[..., 1].reshape(-1)

    ry = (torch.norm(y_p - y_t) / torch.norm(y_t).clamp_min(1e-30)).item()
    rp = (torch.norm(pt_p - pt_t) / torch.norm(pt_t).clamp_min(1e-30)).item()

    up = torch.clamp(-pt_p / sqrt_alpha, a_val, b_val)
    # Reference control from the target adjoint
    ut = torch.clamp(-pt_t / sqrt_alpha, a_val, b_val)
    ru = (torch.norm(up - ut) / torch.norm(ut).clamp_min(1e-30)).item()

    viol_low = (up < a_val).sum().item()
    viol_high = (up > b_val).sum().item()
    active_ref = ((ut <= a_val + 1e-6) | (ut >= b_val - 1e-6)).sum().item()

    return ry, ru, rp, viol_low, viol_high, active_ref


def patch_trunk(model, out_dim):
    model.trunk.out_dim = out_dim
    old = list(model.trunk.net.children())
    model.trunk.net = nn.Sequential(
        *old[:-1], nn.Linear(old[-1].in_features, model.trunk.latent_dim * out_dim))
    return model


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
    return FNO(domain_dim=2, input_channels=2, output_channels=2,
               train_res=(gs, gs), **FNO_ARCH).float().to(dev)


def build_mimoonet(n_sensors, cfg, dev):
    return MIMOONet(n_sensors, latent_dim=cfg["latent_dim"],
                    branch_hidden=cfg["branch_hidden"],
                    trunk_hidden=cfg["trunk_hidden"],
                    alpha=cfg["alpha"]).float().to(dev)


def build_mimofedonet(n_sensors, cfg, dev):
    return MIMOFEDONet(n_sensors, latent_dim=cfg["latent_dim"],
                       branch_hidden=cfg["branch_hidden"],
                       trunk_hidden=cfg["trunk_hidden"],
                       alpha=cfg["alpha"],
                       n_freq=cfg["n_freq"], sigma=cfg["sigma"]).float().to(dev)


def train_deeponet_style(model, f_tr, yd_tr, tgt_tr, f_va, yd_va, tgt_va,
                          grid_coords, cfg, dev, ckpt_path):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()
    bs = cfg["batch_size"]
    gc = cfg.get("grad_clip", None)
    sa = cfg["sqrt_alpha"]
    a_val, b_val = cfg["a_bound"], cfg["b_bound"]
    N_TR, N_VA = len(f_tr), len(f_va)
    best_va, best_ep = float('inf'), 0
    t0 = time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(N_TR)
        tr_loss = 0.0
        for i in range(0, N_TR, bs):
            idx = perm[i:i + bs]
            pred = model(f_tr[idx], yd_tr[idx], grid_coords)
            loss = loss_fn(pred, tgt_tr[idx])
            opt.zero_grad(); loss.backward()
            if gc: torch.nn.utils.clip_grad_norm_(model.parameters(), gc)
            opt.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= N_TR

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for i in range(0, N_VA, bs * 2):
                ii = slice(i, min(i + bs * 2, N_VA))
                va_loss += loss_fn(
                    model(f_va[ii], yd_va[ii], grid_coords),
                    tgt_va[ii]).item() * (ii.stop - ii.start)
        va_loss /= N_VA; sch.step()

        if va_loss < best_va:
            best_va, best_ep = va_loss, ep
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        if ep % max(1, cfg["epochs"] // 5) == 0 or ep == 1:
            with torch.no_grad():
                pred = model(f_va, yd_va, grid_coords)
                ry, ru, rp, vl, vh, act = compute_errors_constrained(
                    pred, tgt_va, sa, a_val, b_val)
            print(f"  ep {ep:4d}/{cfg['epochs']}  "
                  f"tr={tr_loss:.6f}  va={va_loss:.6f}  "
                  f"ry={ry:.4f} ru={ru:.4f} rp={rp:.4f}  "
                  f"viol=[{vl},{vh}] active={act}  "
                  f"{time.perf_counter()-t0:.0f}s")
    return best_ep


def train_fno_style(model, inp_tr, tgt_tr, inp_va, tgt_va, cfg, dev, ckpt_path):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=30, factor=0.5)
    loss_fn = nn.MSELoss()
    bs = cfg["batch_size"]
    sa = cfg["sqrt_alpha"]
    a_val, b_val = cfg["a_bound"], cfg["b_bound"]
    N_TR, N_VA = inp_tr.shape[0], inp_va.shape[0]
    best_va, best_ep = float('inf'), 0
    t0 = time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        perm = torch.randperm(N_TR)
        tr_loss = 0.0
        for i in range(0, N_TR, bs):
            idx = perm[i:i + bs]
            loss = loss_fn(model(inp_tr[idx]), tgt_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * len(idx)
        tr_loss /= N_TR

        model.eval()
        va_loss = 0.0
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
                ry_val, ru_val, rp_val, vl, vh, act = compute_errors_constrained(
                    pred, tgt_va, sa, a_val, b_val)
            print(f"  ep {ep:4d}/{cfg['epochs']}  "
                  f"tr={tr_loss:.6f}  va={va_loss:.6f}  "
                  f"ry={ry_val:.4f} ru={ru_val:.4f} rp={rp_val:.4f}  "
                  f"viol=[{vl},{vh}] active={act}  "
                  f"{time.perf_counter()-t0:.0f}s")
    return best_ep


MODELS = {
    "deeponet":     ("DeepONet",            "deeponet_constrained.pt",     "de"),
    "fedonet":      ("FEDONet",             "fedonet_constrained.pt",      "de"),
    "fno":          ("FNO",                 "fno_constrained.pt",          "fno"),
    "mimoonet":     ("MIMOONet",            "mimoonet_constrained.pt",     "de"),
    "mimofedonet":  ("MIMO-FEDONet",        "mimofedonet_constrained.pt",  "de"),
}

BUILDERS = {
    "deeponet": build_deeponet, "fedonet": build_fedonet,
    "mimoonet": build_mimoonet, "mimofedonet": build_mimofedonet,
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deeponet", choices=list(MODELS.keys()))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    name, ckpt_name, mode = MODELS[args.model]
    dev = torch.device(args.device)
    cfg = CFG if mode == "de" else FNO_CFG
    if args.smoke: cfg["epochs"] = 200
    gs = cfg["gs"]; n_sensors = gs * gs
    sa = cfg["sqrt_alpha"]
    a_val, b_val = cfg["a_bound"], cfg["b_bound"]

    print(f"{name} — constrained OCP: u ∈ [{a_val}, {b_val}]")
    print(f"  epochs={cfg['epochs']}, lr={cfg['lr']}")

    print(f"\n[1/3] Loading data ({args.data_dir}/{DATA_PREFIX}_*...)")
    grid_coords = torch.from_numpy(build_grid_coords(gs)).to(dev)

    if mode == "fno":
        inp_tr, tgt_tr = load_grid_data_fno("train", dev, DATA_PREFIX, args.data_dir)
        inp_va, tgt_va = load_grid_data_fno("val", dev, DATA_PREFIX, args.data_dir)
    else:
        f_tr, yd_tr, tgt_tr = load_grid_data("train", dev, gs, DATA_PREFIX, args.data_dir)
        f_va, yd_va, tgt_va = load_grid_data("val", dev, gs, DATA_PREFIX, args.data_dir)

    print(f"\n[2/3] Building {name}...")
    if mode == "fno":
        model = build_fno(cfg, dev)
    else:
        model = BUILDERS[args.model](n_sensors, cfg, dev)
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[3/3] Training ({cfg['epochs']} epochs)...")
    ckpt_path = os.path.join(args.out_dir, ckpt_name)

    if mode == "fno":
        best_ep = train_fno_style(model, inp_tr, tgt_tr, inp_va, tgt_va,
                                   cfg, dev, ckpt_path)
    else:
        best_ep = train_deeponet_style(model, f_tr, yd_tr, tgt_tr,
                                        f_va, yd_va, tgt_va,
                                        grid_coords, cfg, dev, ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    print(f"\n{'='*50}\nTest Results (best @ ep {best_ep})\n{'='*50}")

    if mode == "fno":
        inp_te, tgt_te = load_grid_data_fno("test", dev, DATA_PREFIX, args.data_dir)
        with torch.no_grad():
            pred = model(inp_te)
            ry, ru, rp, vl, vh, act = compute_errors_constrained(
                pred, tgt_te, sa, a_val, b_val)
    else:
        f_te, yd_te, tgt_te = load_grid_data("test", dev, gs, DATA_PREFIX, args.data_dir)
        with torch.no_grad():
            pred = model(f_te, yd_te, grid_coords)
            ry, ru, rp, vl, vh, act = compute_errors_constrained(
                pred, tgt_te, sa, a_val, b_val)

    print(f"  y:  rel L2 = {ry:.4e}")
    print(f"  u:  rel L2 = {ru:.4e}  (u = clamp(-p̃/√α, [{a_val}, {b_val}]))")
    print(f"  p̃:  rel L2 = {rp:.4e}")
    print(f"  constraint violations: [lo={vl}, hi={vh}] / {pred.shape[0]*pred.shape[1]} "
          f"(active in ref: {act})")
    print(f"\nDone. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
