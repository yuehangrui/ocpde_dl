#!/usr/bin/env python3
"""Train iUzawa-Net on the elliptic and parabolic problems.

Trains either variant (-F: independent layer weights, -S: weight-tied) on the
GRF datasets produced by generate_data.py, minimizing the batch-summed
relative L2 loss against the reference optimal controls (AdamW + StepLR,
settings in CFG). The best-validation state dict is saved to
checkpoints/iuzawa_{problem}_{variant}.pt.

Usage:
    python dl_experiments/sec3_constrained/iuzawa_net/train.py \
        --problem elliptic --variant full --smoke
    python dl_experiments/sec3_constrained/iuzawa_net/train.py \
        --problem parabolic --variant shared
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
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from iuzawa_net import LpLoss
from sec3_constrained.iuzawa_net.problems import (
    CFGS, CKPT_DIR, DATA_DIR, N_LAYERS, build_model, ckpt_path,
)

CFG = {
    "elliptic": {"batch": 64, "lr": 1e-3, "seed_shared": 0},
    "parabolic": {"batch": 32, "lr": 5e-4},
    "epochs": 300,
    "sched_step": 30, "sched_gamma": 0.6,
    "weight_decay": 1e-4,
    "seed": 42,
}


def load_split(problem, mode, data_dir, n_max=None):
    """Load (yd, f, u) as channels-last float32 CPU tensors."""
    path = _os.path.join(data_dir, f"{problem}_{mode}.npz")
    if not _os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run generate_data.py --problem {problem} first.")
    d = np.load(path)
    yd = torch.tensor(d["yd"], dtype=torch.float32)
    f = torch.tensor(d["f"], dtype=torch.float32)
    u = torch.tensor(d["u"], dtype=torch.float32)
    if n_max is not None:
        yd, f, u = yd[:n_max], f[:n_max], u[:n_max]
    return yd.unsqueeze(-1), f.unsqueeze(-1), u.unsqueeze(-1)


def make_bounds(problem, like: torch.Tensor):
    """Constant bound tensors for the prox input (elliptic only)."""
    if problem != "elliptic":
        return None, None
    cfg = CFGS[problem]
    return torch.full_like(like, cfg["ua"]), torch.full_like(like, cfg["ub"])


@torch.no_grad()
def evaluate(model, loader, device, problem):
    model.eval()
    loss_fn = LpLoss(size_average=False, reduction=True)
    total, n = 0.0, 0
    for yd, f, u in loader:
        yd, f, u = yd.to(device), f.to(device), u.to(device)
        ua, ub = make_bounds(problem, yd)
        out = model(yd, f, ua, ub)
        total += loss_fn.rel(out.reshape(out.shape[0], -1),
                             u.reshape(u.shape[0], -1)).item()
        n += yd.shape[0]
    model.train()
    return total / n


def main():
    parser = argparse.ArgumentParser(description="Train iUzawa-Net")
    parser.add_argument("--problem", choices=["elliptic", "parabolic"],
                        required=True)
    parser.add_argument("--variant", choices=["full", "shared"], default="full")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=CKPT_DIR)
    args = parser.parse_args()

    seed = CFG[args.problem].get(f"seed_{args.variant}", CFG["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(args.device)

    epochs = args.epochs or (3 if args.smoke else CFG["epochs"])
    batch = args.batch or CFG[args.problem]["batch"]
    lr = args.lr or CFG[args.problem]["lr"]
    n_train = args.n_train or (192 if args.smoke else None)
    n_val = 64 if args.smoke else None

    print("=" * 60)
    print(f"iUzawa-Net-{'F' if args.variant == 'full' else 'S'} "
          f"({args.problem}, L={N_LAYERS[args.problem][args.variant]})")
    print("=" * 60)

    print("\n[1/3] Loading data...")
    yd_tr, f_tr, u_tr = load_split(args.problem, "train", args.data_dir, n_train)
    yd_va, f_va, u_va = load_split(args.problem, "val", args.data_dir, n_val)
    print(f"  train {yd_tr.shape[0]}, val {yd_va.shape[0]}, "
          f"field shape {tuple(yd_tr.shape[1:])}")

    train_loader = DataLoader(TensorDataset(yd_tr, f_tr, u_tr),
                              batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(yd_va, f_va, u_va),
                            batch_size=batch, shuffle=False)

    print("\n[2/3] Building model...")
    model = build_model(args.problem, args.variant, dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable parameters: {n_params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=CFG["sched_step"], gamma=CFG["sched_gamma"])
    loss_fn = LpLoss(size_average=False, reduction=True)

    print(f"\n[3/3] Training ({epochs} epochs, batch={batch}, lr={lr})...")
    _os.makedirs(args.out_dir, exist_ok=True)
    ckpt = ckpt_path(args.problem, args.variant) if args.out_dir == CKPT_DIR \
        else _os.path.join(args.out_dir, f"iuzawa_{args.problem}_{args.variant}.pt")
    best_va, best_ep = float("inf"), -1
    t0 = time.perf_counter()
    model.train()

    for ep in range(1, epochs + 1):
        tr_loss, n_seen = 0.0, 0
        for yd, f, u in train_loader:
            yd, f, u = yd.to(dev), f.to(dev), u.to(dev)
            ua, ub = make_bounds(args.problem, yd)
            optimizer.zero_grad()
            out = model(yd, f, ua, ub)
            loss = loss_fn.rel(out.reshape(out.shape[0], -1),
                               u.reshape(u.shape[0], -1))
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
            n_seen += yd.shape[0]
        scheduler.step()
        tr_loss /= n_seen

        va_loss = evaluate(model, val_loader, dev, args.problem)
        if va_loss < best_va:
            best_va, best_ep = va_loss, ep
            torch.save(model.state_dict(), ckpt)
        print(f"  ep {ep:4d}/{epochs}  tr={tr_loss:.6f}  va={va_loss:.6f}  "
              f"best={best_va:.6f} @ {best_ep}  "
              f"{time.perf_counter()-t0:.0f}s", flush=True)

    print(f"\nDone. Best val rel-L2: {best_va:.6f} (epoch {best_ep})")
    print(f"Checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
