#!/usr/bin/env python3
"""Generate 33×33 grid training data for constrained operator learning.

Problem:
    min  ½||y - yd||_M² + α/2 ||u||_M²
    s.t. K y = M (u + f),   a ≤ u(x) ≤ b   (or ua(x) ≤ u(x) ≤ ub(x))
with f, yd, ua, ub passed to the solver as nodal values at the free DOFs.

Data (fixed bounds), with G_D, G_N the independent Dirichlet/Neumann fields
GR(0, (-Δ + αI)^(-β)) on (0,1)² of generate_dirichlet_neumann_fields:
    f, yd = s_D G_D + s_N G_N,   (s_D, s_N) per field in CFG["data_grf"]

Output:
    grid_constrained_{train,val,test}.npz       — (f, yd, y, u, p) on 33×33 grid
    grid_constrained_var_{train,val,test}.npz   — same + ua, ub (if --var-bounds)

Usage:
    python dl_experiments/data_generation/gen_cc_linear_grid.py --smoke
    python dl_experiments/data_generation/gen_cc_linear_grid.py
    python dl_experiments/data_generation/gen_cc_linear_grid.py --var-bounds
"""

import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import torch

from fem.mesh import CoarsePartition, Mesh, initial_mesh
from fem.mg import MgTorch
from data_gen.random_fields import generate_dirichlet_neumann_fields, generate_constrained_data
from data_gen.batch_solver import BatchedReferenceUzawa
from data_gen._convergence import check_convergence, THRESHOLDS

CFG = {
    "discret_level": 5,        # → 961 free DOFs, matches 33×33 grid
    "s_fourier": 128,
    "alpha_reg": 1e-3,
    "data_grf": {"alpha": 10, "beta": 3, "f": (0.2, 0.02), "yd": (100, 10)},
    "seed": 42,
    "a_bound": -5.0, "b_bound": 5.0,
    "n_iter_ref": 100, "omega": 0.5, "stepsize": 2.0,
    "chunk_size": 2048,
    "grid_size": 33,
}
SPLITS = {"train": 10000, "val": 1000, "test": 500}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(PROJECT_ROOT, "constrained_operator", "data")


def build_fem_and_mapping():
    print(f"[FEM] Building hierarchy (level={CFG['discret_level']})...")
    t0 = time.perf_counter()
    mesh0 = initial_mesh(CoarsePartition(), Mesh())
    mg = MgTorch(mesh0, refinement_n=CFG["discret_level"])
    gs = CFG["grid_size"]

    free_dof_op = mg.freeDOF_op.coalesce()
    free_idx = free_dof_op.indices()[1].unique().cpu().numpy()
    free_xy = mg.node[free_idx, :]
    h = 1.0 / (gs - 1)
    free_gi = np.round(free_xy[:, 1] / h).astype(int)
    free_gj = np.round(free_xy[:, 0] / h).astype(int)

    print(f"  n_free={mg.n_free}, levels={mg.level}, {time.perf_counter()-t0:.1f}s")
    return mg, free_idx, free_gi, free_gj


def _bilinear_interpolate(grid_data, nodes_xy):
    gs = CFG["grid_size"]
    n_samples, n_nodes = grid_data.shape[0], nodes_xy.shape[0]
    gx = np.linspace(0, 1, gs); gy = np.linspace(0, 1, gs)
    h = 1.0 / (gs - 1)
    ix = np.clip(np.searchsorted(gx, nodes_xy[:, 0]) - 1, 0, gs - 2)
    iy = np.clip(np.searchsorted(gy, nodes_xy[:, 1]) - 1, 0, gs - 2)
    dx = (nodes_xy[:, 0] - gx[ix]) / h
    dy = (nodes_xy[:, 1] - gy[iy]) / h
    w00, w10, w01, w11 = (1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy
    out = np.zeros((n_samples, n_nodes), dtype=np.float64)
    for k in range(n_samples):
        g = grid_data[k]
        out[k] = (w00*g[iy,ix] + w10*g[iy,ix+1] + w01*g[iy+1,ix] + w11*g[iy+1,ix+1])
    return out


def grid_to_fem_state(grid_data, mg, free_idx):
    """Extract free-DOF values from nodal data (for f, yd, ua, ub)."""
    nodal = _bilinear_interpolate(grid_data, mg.node)
    return np.array([nodal[k, free_idx] for k in range(grid_data.shape[0])],
                    dtype=np.float64)


def fem_to_grid(fem_data, free_gi, free_gj):
    gs = CFG["grid_size"]
    result = np.zeros((fem_data.shape[0], gs, gs), dtype=np.float32)
    for i in range(fem_data.shape[0]):
        result[i, free_gi, free_gj] = fem_data[i]
    return result


def generate_split(mg, solver, free_idx, free_gi, free_gj,
                   n_samples, mode, a_val, b_val, var_bounds, seed, strict=False):
    print(f"  [{mode}] {n_samples} samples (seed={seed})")
    np.random.seed(seed)
    t0 = time.perf_counter()
    gs, m, s = CFG["grid_size"], CFG["grid_size"]-1, CFG["s_fourier"]
    device = solver.lumped.device

    if var_bounds:
        f_grid, yd_grid, ua_grid, ub_grid = generate_constrained_data(
            n_samples, m, s, ua_range=(-10.0, -1.0), ub_range=(1.0, 10.0),
            alpha_spec=3, tau=3)
    else:
        spec = CFG["data_grf"]
        f_grid, yd_grid = [generate_dirichlet_neumann_fields(
                               n_samples, m, s, 2, spec["alpha"], spec["beta"], *spec[k])
                           for k in ("f", "yd")]

    f_free  = grid_to_fem_state(f_grid, mg, free_idx)
    yd_free = grid_to_fem_state(yd_grid, mg, free_idx)

    if var_bounds:
        ua_free = grid_to_fem_state(ua_grid, mg, free_idx)
        ub_free = grid_to_fem_state(ub_grid, mg, free_idx)
        a_solve = torch.from_numpy(ua_free).to(device)
        b_solve = torch.from_numpy(ub_free).to(device)
    else:
        a_solve, b_solve = float(a_val), float(b_val)

    u_gpu, y_gpu, p_gpu, grad_rel = solver.solve(
        torch.from_numpy(f_free).to(device),
        torch.from_numpy(yd_free).to(device),
        a_solve, b_solve,
        n_iter=CFG["n_iter_ref"], stepsize=CFG["stepsize"], verbose=False)

    y_fem = y_gpu.cpu().numpy()
    u_fem = u_gpu.cpu().numpy()
    p_fem = p_gpu.cpu().numpy()

    passed, conv_summary = check_convergence(
        grad_rel, THRESHOLDS["linear_uzawa"], label=f"{mode}", strict=strict)

    if strict:
        mask = passed
        n_orig = len(f_grid)
        f_grid, yd_grid = f_grid[mask], yd_grid[mask]
        y_fem, u_fem, p_fem = y_fem[mask], u_fem[mask], p_fem[mask]
        grad_rel = grad_rel[mask]
        if var_bounds:
            ua_grid, ub_grid = ua_grid[mask], ub_grid[mask]
        print(f"    Kept {mask.sum()}/{n_orig} samples")

    data = dict(
        f=f_grid.astype(np.float32),
        yd=yd_grid.astype(np.float32),
        y=fem_to_grid(y_fem.astype(np.float32), free_gi, free_gj),
        u=fem_to_grid(u_fem.astype(np.float32), free_gi, free_gj),
        p=fem_to_grid(p_fem.astype(np.float32), free_gi, free_gj),
        grad_rel=grad_rel,
        convergence=conv_summary,
    )
    if var_bounds:
        data["ua"] = ua_grid.astype(np.float32)
        data["ub"] = ub_grid.astype(np.float32)

    return data


def main():
    parser = argparse.ArgumentParser(description="Generate grid-space data")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-train", type=int, default=None)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--n-test", type=int, default=None)
    parser.add_argument("--var-bounds", action="store_true")
    parser.add_argument("--a-bound", type=float, default=CFG["a_bound"])
    parser.add_argument("--b-bound", type=float, default=CFG["b_bound"])
    parser.add_argument("--strict", action="store_true",
                        help="Exclude non-converged samples from output")
    args = parser.parse_args()

    var = args.var_bounds
    prefix = "grid_constrained_var" if var else "grid_constrained"
    a_val, b_val = args.a_bound, args.b_bound

    if args.smoke:
        splits = {"train": 200, "val": 50}
        print(f"=== GRID DATA GEN — SMOKE (var_bounds={var}) ===")
    else:
        splits = {k: v for k, v in [
            ("train", args.n_train or SPLITS["train"]),
            ("val",   args.n_val   or SPLITS["val"]),
            ("test",  args.n_test  or SPLITS["test"]),
        ] if v > 0}
        print(f"=== GRID DATA GEN (var_bounds={var}) ===\n  {splits}")

    os.makedirs(OUT_DIR, exist_ok=True)

    mg, free_idx, free_gi, free_gj = build_fem_and_mapping()
    solver = BatchedReferenceUzawa(mg, alpha=CFG["alpha_reg"], omega=CFG["omega"])

    for mode, n in splits.items():
        seed = CFG["seed"] + {"train": 0, "val": 1, "test": 2}[mode]
        data = generate_split(mg, solver, free_idx, free_gi, free_gj,
                              n, mode, a_val, b_val, var_bounds=var,
                              seed=seed, strict=args.strict)

        path = os.path.join(OUT_DIR, f"{prefix}_{mode}.npz")
        np.savez(path, **data)
        mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  Saved: {path} ({mb:.1f} MB)")

    print("Done.")


if __name__ == "__main__":
    main()
