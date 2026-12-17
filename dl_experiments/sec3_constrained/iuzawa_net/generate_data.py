#!/usr/bin/env python3
"""Generate GRF training data for the iUzawa-Net experiments.

Samples (y_d, f) from the distribution in problems.py, computes reference
optimal controls (BatchedReferenceUzawa for the elliptic problem,
BatchedParabolicPG for the parabolic one), and saves grid-format npz files:

    data/elliptic_{train,val,test}.npz   — f, yd, y, u, p: (N, 65, 65) float32
                                           + grad_rel: (N,)
    data/parabolic_{train,val,test}.npz  — f, yd, u: (N, 33, 33, 33) float32
                                           + y0: (33, 33), grad_rel: (N,)

Grid conventions: grid[i, j] holds the value at (x = lo + j·h, y = lo + i·h);
the parabolic arrays have the time axis last with slice 0 at t = 0. Controls
are stored as u = P_[ua,ub](-p/α) evaluated at all nodes (so the elliptic u
equals ua on the boundary). The parabolic state/adjoint grids are not saved.

After generating the train split, the script reports where the manufactured
exact-solution instance of each benchmark falls within the sampled
distribution (norm percentiles, active-set statistics).

Usage:
    python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py --smoke
    python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py \
        --problem elliptic
    python dl_experiments/sec3_constrained/iuzawa_net/generate_data.py \
        --problem both --calibrate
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

from data_gen.random_fields import generate_dirichlet_neumann_fields
from data_gen.batch_solver import BatchedReferenceUzawa
from data_gen.parabolic_solver import BatchedParabolicPG
from data_gen._convergence import check_convergence

from sec3_constrained.iuzawa_net.problems import (
    CFGS, DATA_DIR, SEED, SEED_OFFSET, SPLITS,
    build_mg, elliptic_exact_grids, grid_maps, nodal_to_grid,
    parabolic_exact_grids,
)

torch.set_default_dtype(torch.float64)


def sample_datum(n, cfg, key, d):
    """Draw c + s_D G_D + s_N G_N for the datum ``key`` (see problems.py).

    G_D, G_N are independent fields on the problem's domain (d = 2: the
    square Ω; d = 3: the box Ω × (0, T), time last, with the Dirichlet
    conditions of G_D on the lateral faces only) and c ~ U(-a, a) per
    sample, with (a, s_D, s_N) = cfg["data_grf"][key].
    """
    spec = cfg["data_grf"]
    a, s_D, s_N = spec[key]
    lo, hi = cfg["domain"]
    lengths = (hi - lo,) * 2 + ((cfg["T"],) if d == 3 else ())
    g = generate_dirichlet_neumann_fields(
        n, cfg["m"], cfg["s_fourier"], d, spec["alpha"], spec["beta"],
        s_D, s_N, lengths=lengths, dirichlet_axes=(0, 1))
    g += np.random.uniform(-a, a, size=(n,) + (1,) * d)
    return g


def sample_elliptic_fields(n, cfg):
    """Draw (yd, f) grids from the GRF distribution (see problems.py)."""
    yd = sample_datum(n, cfg, "yd", 2)
    f = sample_datum(n, cfg, "f", 2)
    return yd, f


def gen_elliptic_split(mg, solver, maps, n, seed, cfg):
    np.random.seed(seed)
    torch.manual_seed(seed)
    free_idx, gi, gj = maps
    gs = cfg["grid_size"]
    dev = solver.lumped.device
    n_nodes = mg.node.shape[0]

    yd_grid, f_grid = sample_elliptic_fields(n, cfg)

    y_out = np.zeros((n, gs, gs), dtype=np.float32)
    u_out = np.zeros((n, gs, gs), dtype=np.float32)
    p_out = np.zeros((n, gs, gs), dtype=np.float32)
    grad_rel = np.zeros(n)

    chunk = cfg["chunk"]
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        f_nod = f_grid[i0:i1][:, gi, gj]
        yd_nod = yd_grid[i0:i1][:, gi, gj]
        f_free = torch.from_numpy(f_nod[:, free_idx]).to(dev)
        yd_free = torch.from_numpy(yd_nod[:, free_idx]).to(dev)

        u_g, y_g, p_g, gr = solver.solve(
            f_free, yd_free, cfg["ua"], cfg["ub"],
            n_iter=cfg["n_iter_ref"], stepsize=cfg["stepsize"], verbose=False)

        # Scatter free DOFs to all nodes (zero on ∂Ω for y, p); the control
        # is reconstructed pointwise everywhere from the adjoint.
        p_full = np.zeros((i1 - i0, n_nodes))
        y_full = np.zeros((i1 - i0, n_nodes))
        p_full[:, free_idx] = p_g.cpu().numpy()
        y_full[:, free_idx] = y_g.cpu().numpy()
        u_full = np.clip(-p_full / cfg["alpha"], cfg["ua"], cfg["ub"])

        y_out[i0:i1] = nodal_to_grid(y_full, gi, gj, gs).astype(np.float32)
        u_out[i0:i1] = nodal_to_grid(u_full, gi, gj, gs).astype(np.float32)
        p_out[i0:i1] = nodal_to_grid(p_full, gi, gj, gs).astype(np.float32)
        grad_rel[i0:i1] = gr
        print(f"    solved {i1}/{n}", flush=True)

    return dict(f=f_grid.astype(np.float32), yd=yd_grid.astype(np.float32),
                y=y_out, u=u_out, p=p_out, grad_rel=grad_rel)


def sample_parabolic_fields(n, cfg):
    """Draw (yd, f) space-time grids from the GRF distribution."""
    yd = sample_datum(n, cfg, "yd", 3)
    f = sample_datum(n, cfg, "f", 3)
    return yd, f


def gen_parabolic_split(mg, solver, maps, y0_free, n, seed, cfg):
    np.random.seed(seed)
    torch.manual_seed(seed)
    free_idx, gi, gj = maps
    gs, mT = cfg["grid_size"], cfg["mT"]
    dev = solver.device
    n_nodes = mg.node.shape[0]

    yd_grid, f_grid = sample_parabolic_fields(n, cfg)

    u_out = np.zeros((n, gs, gs, gs), dtype=np.float32)
    grad_rel = np.zeros(n)

    chunk = cfg["chunk"]
    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        B = i1 - i0
        # (B, n_nodes, gs) -> (B, gs, n_nodes) -> free DOFs, slices 1..mT
        f_nod = np.transpose(f_grid[i0:i1][:, gi, gj], (0, 2, 1))
        yd_nod = np.transpose(yd_grid[i0:i1][:, gi, gj], (0, 2, 1))
        f_free = torch.from_numpy(f_nod[:, 1:, free_idx]).to(dev)
        yd_free = torch.from_numpy(yd_nod[:, 1:, free_idx]).to(dev)

        u_g, y_g, p_g, gr = solver.solve(
            f_free, yd_free, y0_free, n_iter=cfg["n_iter_ref"], verbose=False)

        # Adjoint extended to t = 0 for the grid's first time slice.
        yd0_free = torch.from_numpy(yd_nod[:, 0, free_idx]).to(dev)
        p0 = solver.adjoint_at_t0(p_g, y0_free, yd0_free)
        p_all = torch.cat([p0.unsqueeze(1), p_g], dim=1)          # (B, mT+1, n_free)
        u_all = torch.clamp(-p_all / cfg["alpha"], max=cfg["ub"]).cpu().numpy()

        u_full = np.zeros((B, mT + 1, n_nodes))
        u_full[:, :, free_idx] = u_all
        # (B, mT+1, n_nodes) -> (B, n_nodes, mT+1) -> grid (B, gs, gs, mT+1)
        u_out[i0:i1] = nodal_to_grid(
            np.transpose(u_full, (0, 2, 1)), gi, gj, gs).astype(np.float32)
        grad_rel[i0:i1] = gr
        print(f"    solved {i1}/{n}", flush=True)

    y0_full = np.zeros((1, n_nodes))
    y0_full[0, free_idx] = y0_free.cpu().numpy()
    y0_grid = nodal_to_grid(y0_full, gi, gj, gs)[0].astype(np.float32)

    return dict(f=f_grid.astype(np.float32), yd=yd_grid.astype(np.float32),
                u=u_out, y0=y0_grid, grad_rel=grad_rel)


def _pct(samples, value):
    return 100.0 * float((samples < value).mean())


def report_exact_instance(problem, data, cfg):
    """Report where the manufactured exact instance sits in the sampled data."""
    print(f"\n  [{problem}] exact-instance calibration report")
    if problem == "elliptic":
        ex = elliptic_exact_grids(cfg["grid_size"])
        tol = 1e-6
        act_up = (data["u"] >= cfg["ub"] - tol).mean(axis=(1, 2))
        act_lo = (data["u"] <= cfg["ua"] + tol).mean(axis=(1, 2))
        ex_up = float((ex["u"] >= cfg["ub"] - tol).mean())
        ex_lo = float((ex["u"] <= cfg["ua"] + tol).mean())
        pairs = [("yd", ex["yd"]), ("f", ex["f"]), ("u", ex["u"])]
    else:
        ex = parabolic_exact_grids(cfg["grid_size"], cfg["grid_size"])
        tol = 1e-6
        act_up = (data["u"] >= cfg["ub"] - tol).mean(axis=(1, 2, 3))
        act_lo = None
        ex_up = float((ex["u"] >= cfg["ub"] - tol).mean())
        pairs = [("yd", ex["yd"]), ("f", ex["f"]), ("u", ex["u"])]

    for name, ex_field in pairs:
        nr = np.linalg.norm(data[name].reshape(data[name].shape[0], -1), axis=1)
        ex_nr = np.linalg.norm(ex_field)
        print(f"    ||{name}||: samples {nr.mean():8.3f} ± {nr.std():7.3f}   "
              f"exact {ex_nr:8.3f}  -> percentile {_pct(nr, ex_nr):5.1f}%")
    print(f"    active |u=ub|/|Ω|: samples {act_up.mean():.3f} ± {act_up.std():.3f} "
          f"(exact {ex_up:.3f}, percentile {_pct(act_up, ex_up):.1f}%)")
    if act_lo is not None:
        print(f"    active |u=ua|/|Ω|: samples {act_lo.mean():.3f} ± {act_lo.std():.3f} "
              f"(exact {ex_lo:.3f}, percentile {_pct(act_lo, ex_lo):.1f}%)")


def run_problem(problem, splits, calibrate_only):
    cfg = CFGS[problem]
    print(f"\n[{problem}] building FEM hierarchy (refine={cfg['refine']})...")
    t0 = time.perf_counter()
    mg = build_mg(problem)
    maps = grid_maps(mg, cfg)
    if problem == "elliptic":
        solver = BatchedReferenceUzawa(mg, alpha=cfg["alpha"], omega=cfg["omega"])
        gen = lambda n, seed: gen_elliptic_split(mg, solver, maps, n, seed, cfg)
        conv_threshold = 1e-2
    else:
        solver = BatchedParabolicPG(mg, alpha=cfg["alpha"], mT=cfg["mT"],
                                    T=cfg["T"], ua=None, ub=cfg["ub"])
        free_idx = maps[0]
        ex = parabolic_exact_grids(cfg["grid_size"], cfg["grid_size"])
        y0_nod = ex["y0"][maps[1], maps[2]]        # nodal values of y₀
        y0_free = torch.from_numpy(y0_nod[free_idx]).to(solver.device)
        gen = lambda n, seed: gen_parabolic_split(mg, solver, maps, y0_free,
                                                  n, seed, cfg)
        conv_threshold = 1e-6
    print(f"  n_free={mg.n_free}, {time.perf_counter()-t0:.1f}s")

    if calibrate_only:
        n = 256
        print(f"  [calibrate] {n} samples (seed=999)")
        data = gen(n, 999)
        check_convergence(data["grad_rel"], conv_threshold, label="calibrate",
                          strict=False)
        report_exact_instance(problem, data, cfg)
        return

    _os.makedirs(DATA_DIR, exist_ok=True)
    for mode, n in splits.items():
        seed = SEED + SEED_OFFSET[mode]
        print(f"  [{mode}] {n} samples (seed={seed})")
        t0 = time.perf_counter()
        data = gen(n, seed)
        check_convergence(data["grad_rel"], conv_threshold, label=mode,
                          strict=False)
        if mode == "train":
            report_exact_instance(problem, data, cfg)
        path = _os.path.join(DATA_DIR, f"{problem}_{mode}.npz")
        np.savez(path, **data)
        mb = _os.path.getsize(path) / (1024 * 1024)
        print(f"  Saved: {path} ({mb:.1f} MB, {time.perf_counter()-t0:.0f}s)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate GRF data for iUzawa-Net")
    parser.add_argument("--problem", choices=["elliptic", "parabolic", "both"],
                        default="both")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibrate", action="store_true",
                        help="Generate 256 samples, print the in-distribution "
                             "report, save nothing")
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    args = parser.parse_args()

    if args.smoke:
        splits = {"train": 256, "val": 64, "test": 64}
        print("=== iUzawa-Net DATA GEN — SMOKE ===")
    else:
        splits = {k: v for k, v in [
            ("train", SPLITS["train"] if args.n_train is None else args.n_train),
            ("val",   SPLITS["val"]   if args.n_val   is None else args.n_val),
            ("test",  SPLITS["test"]  if args.n_test  is None else args.n_test),
        ] if v > 0}
        print(f"=== iUzawa-Net DATA GEN ===\n  {splits}")

    problems = ["elliptic", "parabolic"] if args.problem == "both" else [args.problem]
    for problem in problems:
        run_problem(problem, splits, args.calibrate)

    print("\nDone.")


if __name__ == "__main__":
    main()
