#!/usr/bin/env python3
"""Train the PDOL surrogate FNOs.

Trains one FNO per (problem, role) on the operator pairs produced by
generate_data.py — role "state" learns v -> S v, role "adjoint" learns
w -> S* w — minimizing the batch-summed relative L2 loss (AdamW + StepLR,
settings in CFG). The best-validation state dict is saved to
checkpoints/pdol_{problem}_{role}.pt.

Usage:
    python dl_experiments/sec3_constrained/pdol/train.py \
        --problem elliptic --role state --smoke
    python dl_experiments/sec3_constrained/pdol/train.py \
        --problem parabolic --role adjoint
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
from sec3_constrained.pdol.problems import (
    CKPT_DIR, DATA_DIR, build_model, ckpt_path, hom_channel, hom_scale,
    input_keys,
)

CFG = {
    "elliptic": {"batch": 64, "lr": 1e-3},
    "parabolic": {"batch": 16, "lr": 5e-4},
    "semilinear": {"batch": 16, "lr": 5e-4},
    "epochs": 300,
    "sched_step": 30, "sched_gamma": 0.6,
    "weight_decay": 1e-4,
    "seed": 42,
}


def load_split(problem, role, mode, data_dir, n_max=None):
    """Load (input, target) as channels-last float32 CPU tensors.

    The semilinear adjoint surrogate A(y, p) has two input fields, which
    are stacked along the trailing channel axis (order given by
    ``input_keys``). Where the operator is homogeneous in one channel
    (``hom_channel``), that channel is normalized to unit rms and the
    target scaled by the same factor, identically at evaluation time.
    """
    path = _os.path.join(data_dir, f"{problem}_{role}_{mode}.npz")
    if not _os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run generate_data.py --problem {problem} "
            f"--role {role} first.")
    d = np.load(path)
    k_in = input_keys(problem, role)
    k_out = "y" if role == "state" else "q"
    x = torch.stack([torch.tensor(d[k], dtype=torch.float32) for k in k_in],
                    dim=-1)
    y = torch.tensor(d[k_out], dtype=torch.float32).unsqueeze(-1)
    if n_max is not None:
        x, y = x[:n_max], y[:n_max]
    hom = hom_channel(problem, role)
    if hom is not None:
        s = hom_scale(x[..., hom])
        x[..., hom] = x[..., hom] / s
        y = y / s.unsqueeze(-1)
    return x, y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_fn = LpLoss(size_average=False, reduction=True)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total += loss_fn.rel(out.reshape(out.shape[0], -1),
                             y.reshape(y.shape[0], -1)).item()
        n += x.shape[0]
    model.train()
    return total / n


def main():
    parser = argparse.ArgumentParser(description="Train PDOL surrogates")
    parser.add_argument("--problem",
                        choices=["elliptic", "parabolic", "semilinear"],
                        required=True)
    parser.add_argument("--role", choices=["state", "adjoint"],
                        required=True)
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

    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    dev = torch.device(args.device)

    epochs = args.epochs or (3 if args.smoke else CFG["epochs"])
    batch = args.batch or CFG[args.problem]["batch"]
    lr = args.lr or CFG[args.problem]["lr"]
    n_train = args.n_train or (192 if args.smoke else None)
    n_val = 64 if args.smoke else None

    print("=" * 60)
    print(f"PDOL surrogate ({args.problem}/{args.role})")
    print("=" * 60)

    print("\n[1/3] Loading data...")
    x_tr, y_tr = load_split(args.problem, args.role, "train",
                            args.data_dir, n_train)
    x_va, y_va = load_split(args.problem, args.role, "val",
                            args.data_dir, n_val)
    print(f"  train {x_tr.shape[0]}, val {x_va.shape[0]}, "
          f"field shape {tuple(x_tr.shape[1:])}")

    train_loader = DataLoader(TensorDataset(x_tr, y_tr),
                              batch_size=batch, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_va, y_va),
                            batch_size=batch, shuffle=False)

    print("\n[2/3] Building model...")
    model = build_model(args.problem, dev, args.role)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable parameters: {n_params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=CFG["sched_step"], gamma=CFG["sched_gamma"])
    loss_fn = LpLoss(size_average=False, reduction=True)

    print(f"\n[3/3] Training ({epochs} epochs, batch={batch}, lr={lr})...")
    _os.makedirs(args.out_dir, exist_ok=True)
    ckpt = ckpt_path(args.problem, args.role) if args.out_dir == CKPT_DIR \
        else _os.path.join(args.out_dir,
                           f"pdol_{args.problem}_{args.role}.pt")
    best_va, best_ep = float("inf"), -1
    t0 = time.perf_counter()
    model.train()

    for ep in range(1, epochs + 1):
        tr_loss, n_seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn.rel(out.reshape(out.shape[0], -1),
                               y.reshape(y.shape[0], -1))
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
            n_seen += x.shape[0]
        scheduler.step()
        tr_loss /= n_seen

        va_loss = evaluate(model, val_loader, dev)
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
