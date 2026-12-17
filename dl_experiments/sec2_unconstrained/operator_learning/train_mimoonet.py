#!/usr/bin/env python3
"""Train MIMOONet / MIMO-FEDONet from semilinear grid data (33×33 regular grid).

MIMOONet / MIMO-FEDONet with two encoders (f, y_d), each split into the y and
p groups, maps (f, y_d) → (y, p̃) on the same grid, p̃ = p/√α, u = -p̃/√α.

Inputs and outputs are divided by their per-channel training RMS
(SurveyOperator). Adam with cosine annealing minimizes the MSE of the normalized
outputs; the checkpoint with the minimum normalized validation MSE (epoch 1,
every 10 epochs, last epoch) gets per-instance relative M-norm test errors.
--refine-from continues a checkpoint with float64 full-batch L-BFGS.

Usage:
    python dl_experiments/sec2_unconstrained/operator_learning/train_mimoonet.py \
        --model mimoonet --out-dir RUN --seed 42
    python dl_experiments/sec2_unconstrained/operator_learning/train_mimoonet.py \
        --model mimoonet --out-dir RUN_refined --refine-from RUN/mimoonet_grid.pt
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
import json
from neural_operator.unconstrained import (
    SurveyOperator, evaluate_test, load_fields, predict, refine_survey_operator, relative_channels, seed_everything,
)

CFG = {
    "batch_size":     1024,
    "lr":             1e-3,
    "eta_min":        1e-6,
    "epochs":         1600,
    "alpha":          1e-3,
    "sqrt_alpha":     0.0316227766,
}
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ = _MODULE_DIR
while not os.path.exists(os.path.join(_PROJ, "fem")) and _PROJ != "/":
    _PROJ = os.path.dirname(_PROJ)
DATA_DIR = os.path.join(_PROJ, "neural_operator", "data")
OUT_DIR = os.path.join(_PROJ, "neural_operator", "checkpoints")


def load_grid_data(tag, device, prefix="grid_semilinear", data_dir=DATA_DIR):
    """Return inputs (N, 2, 33, 33) = (f, y_d) and targets (N, 2, 33, 33) = (y, p̃)."""
    inputs, target = load_fields(data_dir, tag, device, prefix=prefix)
    print(f"  {tag}: inputs={list(inputs.shape)}, tgt(y,p̃)={list(target.shape)}")
    return inputs, target


def build_model(name, input_scale, output_scale, dev):
    """Build the network with per-channel RMS normalization."""
    return SurveyOperator(name, input_scale, output_scale).to(dev)


def train(args, cfg, dev, ckpt_path):
    """Train with Adam, select the checkpoint by validation and report test metrics."""
    print("\n[1/3] Loading grid data...")
    training = load_grid_data("train", dev, args.data_prefix, args.data_dir)
    validation = load_grid_data("val", dev, args.data_prefix, args.data_dir)
    if args.smoke:
        training = [x[:32] for x in training]
        validation = [x[:8] for x in validation]
    input_scale = training[0].square().mean((0, 2, 3)).sqrt().clamp_min(1e-12)
    output_scale = training[1].square().mean((0, 2, 3)).sqrt().clamp_min(1e-12)

    print("\n[2/3] Building model...")
    model = build_model(args.model, input_scale, output_scale, dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  params: {n_params:,}")
    config = {**cfg, "model": args.model, "seed": args.seed, "input_scale": input_scale.tolist(),
              "output_scale": output_scale.tolist(), "training_samples": len(training[0]),
              "validation_samples": len(validation[0]), "parameter_count": n_params}

    print(f"\n[3/3] Training ({cfg['epochs']} epochs)...")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=cfg["eta_min"])
    bs = cfg["batch_size"]
    best_va = float("inf")
    best_row = None
    training_seconds = 0.0
    t0 = time.perf_counter()

    for ep in range(1, cfg["epochs"] + 1):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t_ep = time.perf_counter()
        model.train()
        order = torch.randperm(len(training[0]), device=dev)
        total = torch.zeros((), device=dev)
        for idx in order.split(bs):
            pred = model(training[0][idx])
            loss = ((pred - training[1][idx]) / model.output_scale).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        sch.step()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        training_seconds += time.perf_counter() - t_ep

        if ep == 1 or ep % 10 == 0 or ep == cfg["epochs"]:
            model.eval()
            pred = predict(model, validation[0], bs)
            va_loss = ((pred - validation[1]) / model.output_scale).square().mean().item()
            row = {"epoch": ep, "training_normalized_mse": total.item() / len(training[0]),
                   "validation_normalized_mse": va_loss,
                   "validation_relative_y_u": relative_channels(pred, validation[1]),
                   "lr": opt.param_groups[0]["lr"], "training_seconds": training_seconds}
            if va_loss < best_va:
                best_va, best_row = va_loss, row
                torch.save({"model": model.state_dict(), "config": config, "epoch": ep,
                            "validation": row}, ckpt_path)
            if ep % 100 == 0 or ep == 1 or ep == cfg["epochs"]:
                ry, rp = row["validation_relative_y_u"]
                print(f"  ep {ep:4d}/{cfg['epochs']}  tr={row['training_normalized_mse']:.6f}  "
                      f"va={va_loss:.6f}  best={best_va:.6f} @ {best_row['epoch']}  "
                      f"ry={ry:.4f} rp={rp:.4f}  {time.perf_counter()-t0:.0f}s")

    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"\n{'='*50}\nTest Results (best model @ ep {checkpoint['epoch']})\n{'='*50}")
    metrics = evaluate_test(model, args.data_dir, dev, bs, output_dir=args.out_dir,
                            prefix=args.data_prefix)
    for key in ("y", "u", "p"):
        print(f"  {key}:  rel M-norm = {metrics[key]['mean_relative_M_error']:.4e} "
              f"± {metrics[key]['std_population']:.4e}")
    ry, rp = checkpoint["validation"]["validation_relative_y_u"]
    result = {"status": "completed", "model": args.model, "seed": args.seed, "config": config,
              "selected_epoch": checkpoint["epoch"], "validation": checkpoint["validation"],
              "validation_targets_met": ry <= 0.005 and rp <= 0.01, "test": metrics,
              "training_seconds": training_seconds}
    with open(ckpt_path.replace(".pt", ".json"), "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nDone. Checkpoint: {ckpt_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train MIMOONet / MIMO-FEDONet from grid data")
    parser.add_argument("--model", default="mimoonet", choices=["mimoonet", "mimofedonet"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data-prefix", default="grid_semilinear")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--out-dir", default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine-from", default=None,
                        help="skip Adam; refine this checkpoint by float64 L-BFGS")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = dict(CFG); dev = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.refine_from:
        out_path = os.path.join(args.out_dir, f"{args.model}_grid_refined.pt")
        if os.path.exists(out_path):
            raise FileExistsError(f"{out_path} exists; choose a fresh --out-dir")
        result = refine_survey_operator(args.refine_from, args.data_dir, out_path, dev,
                                        args.smoke, args.data_prefix)
        with open(out_path.replace(".pt", ".json"), "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"Refined: {out_path}  ({result['stopping_reason']}, "
              f"{result['actual_lbfgs_iterations']} L-BFGS iterations)")
        return
    ckpt_path = os.path.join(args.out_dir, f"{args.model}_grid.pt")
    if os.path.exists(ckpt_path):
        raise FileExistsError(f"{ckpt_path} exists; choose a fresh --out-dir")
    seed_everything(args.seed)
    if args.smoke:
        cfg["epochs"] = 2
    print(f"{args.model}: epochs={cfg['epochs']}, batch={cfg['batch_size']}, seed={args.seed}")
    train(args, cfg, dev, ckpt_path)


if __name__ == "__main__":
    main()
