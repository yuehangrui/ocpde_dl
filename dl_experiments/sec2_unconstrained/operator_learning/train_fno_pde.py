#!/usr/bin/env python3
"""Train the FNO state operator (f, u) → y for the semilinear OCP.

FNO with 2 input channels (f, u) → 1 output channel (y).
Inference: LBFGS + autodiff through network for optimal control.

Usage:
    python dl_experiments/sec2_unconstrained/operator_learning/train_fno_pde.py
"""


import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from neural_operator.fno import FNO2d

CFG = {
    "modes": 12, "width": 32, "n_layers": 4,
    "batch_size": 32, "lr": 1e-3, "epochs": 1600,
    "gs": 33,
}
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ = _MODULE_DIR
while not os.path.exists(os.path.join(_PROJ, 'fem')) and _PROJ != '/':
    _PROJ = os.path.dirname(_PROJ)
DATA_DIR = os.path.join(_PROJ, "neural_operator", "data")
OUT_DIR = os.path.join(_PROJ, "neural_operator", "checkpoints")


def load_data(tag, device, prefix="grid_semilinear", data_dir=DATA_DIR):
    path = os.path.join(data_dir, f"{prefix}_{tag}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")
    d = np.load(path)
    inp = torch.from_numpy(np.stack([
        d["f"].astype(np.float32), d["u"].astype(np.float32)], axis=1)).to(device)
    tgt = torch.from_numpy(d["y"].astype(np.float32)[:, None, :, :]).to(device)
    print(f"  {tag}: inp={list(inp.shape)}, tgt={list(tgt.shape)}")
    return inp, tgt


def compute_errors(pred, tgt):
    y_p, y_t = pred.reshape(-1), tgt.reshape(-1)
    return (torch.norm(y_p - y_t) / torch.norm(y_t)).item()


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

    print(f"FNO state operator (f,u)→y: modes={cfg['modes']}, epochs={cfg['epochs']}")

    print("\n[1/3] Loading data...")
    inp_tr, tgt_tr = load_data("train", dev, args.data_prefix, args.data_dir)
    inp_va, tgt_va = load_data("val", dev, args.data_prefix, args.data_dir)
    N_TR = inp_tr.shape[0]

    print("\n[2/3] Building model (2→1 channels)...")
    model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=cfg["n_layers"],
                  in_channels=2, out_channels=1).float().to(dev)
    print(f"  params: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\n[3/3] Training ({cfg['epochs']} epochs)...")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=30, factor=0.5)
    loss_fn = nn.MSELoss()
    bs = cfg["batch_size"]
    best_va, t0 = float('inf'), time.perf_counter()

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
            for i in range(0, len(inp_va), bs * 4):
                ii = slice(i, min(i + bs * 4, len(inp_va)))
                va_loss += loss_fn(model(inp_va[ii]), tgt_va[ii]).item() * (ii.stop - ii.start)
        va_loss /= len(inp_va); sch.step(va_loss)

        if va_loss < best_va:
            best_va = va_loss
            os.makedirs(args.out_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out_dir, "fno_pde.pt"))

        if ep % max(1, cfg["epochs"] // 5) == 0 or ep == 1:
            with torch.no_grad():
                ry = compute_errors(model(inp_va), tgt_va)
            print(f"  ep {ep:4d}  tr={tr_loss:.6e}  va={va_loss:.6e}  ry={ry:.4e}  "
                  f"{time.perf_counter()-t0:.0f}s")

    ckpt = os.path.join(args.out_dir, "fno_pde.pt")
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    inp_te, tgt_te = load_data("test", dev, args.data_prefix, args.data_dir)
    with torch.no_grad(): ry = compute_errors(model(inp_te), tgt_te)
    print(f"\nTest: y rel L2 = {ry:.4e}")
    print(f"Done. Checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
