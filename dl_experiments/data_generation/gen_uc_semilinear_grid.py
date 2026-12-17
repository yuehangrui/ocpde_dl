#!/usr/bin/env python3
"""Generate semilinear OCP data on regular 33×33 grid.

Pipeline:
  1. DST/DCT random fields → f, yd on 33×33 grid
  2. Interpolate to FEM nodes → weak-form projection → free DOFs
  3. Sparse KKT Newton solve (float64, Hᵀ adjoint) → y, u, p at free DOFs (961,)
  4. Map back to 33×33 grid (boundary=0)
  5. Save as grid_semilinear_{mode}.npz

Usage:
    python dl_experiments/data_generation/gen_uc_semilinear_grid.py --smoke
    python dl_experiments/data_generation/gen_uc_semilinear_grid.py --mode train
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

import argparse, os, time, sys
import numpy as np
from scipy.fft import idstn, idctn
import torch

from data_gen._semilinear_ncg import (
    _build_grid_to_fem_mapping,
    generate_semilinear_chunk as _generate_semilinear_chunk,
)

CFG = {
    "discret_level": 5,       # 33×33 grid, 961 free DOFs
    "s_fourier": 128,         # Fourier resolution (4×m)
    "alpha_reg": 1e-3,
    "alpha_spec": 3,          # spectral decay
    "tau": 3,                 # length scale
    "seed": 42,
    # ncg_max_iter caps the KKT Newton iterations; the other solver keys are unused
    "ncg_max_iter": 30,
    "newton_max_iter": 15,
    "cg_max_iter": 50,
    "cg_tol": 1e-8,
    "batch_size": 2048,       # samples per solver call
}
SPLITS = {"train": 10000, "val": 1000, "test": 500}
OUT_DIR = os.path.join(_PROJECT_ROOT,
                       "neural_operator", "data")


def generate_grid_fields(n_samples, s_fourier=128, alpha_spec=3, tau=3, seed=42,
                         verbose=True):
    """Generate f, yd on 33×33 grid using DST/DCT.

    Returns f, yd: each (n_samples, 33, 33) float32.
    """
    m = 32  # grid_size = m+1 = 33
    s = s_fourier

    k1, k2 = np.meshgrid(range(s + 1), range(s + 1))
    coef = np.sqrt(2.0) * (4.0 * np.pi**2 * (k1**2 + k2**2) + tau**2) ** (-0.5 * alpha_spec)

    rng = np.random.default_rng(seed)
    f_data = np.zeros((n_samples, m + 1, m + 1), dtype=np.float32)
    yd_data = np.zeros((n_samples, m + 1, m + 1), dtype=np.float32)

    if verbose:
        print(f"DST/DCT: generating {n_samples} fields (s={s}, m={m})...")
    t0 = time.perf_counter()

    for i in range(n_samples):
        # f: mixed DST+DCT (Neumann-like)
        xi = rng.standard_normal((s + 1, s + 1))
        L = s**2 * coef * xi
        L[0, 0] = 0
        f_fine = (idstn(L, norm="ortho") + idctn(L, norm="ortho")) / np.sqrt(2.0)
        f_data[i] = f_fine[::4, ::4].astype(np.float32)

        # yd: DST only (zero Dirichlet BC)
        xi = rng.standard_normal((s + 1, s + 1))
        L = s**2 * coef * xi
        L[0, 0] = 0
        yd_fine = idstn(L, norm="ortho")
        yd_data[i] = yd_fine[::4, ::4].astype(np.float32)

        if verbose and (i + 1) % max(1, n_samples // 5) == 0:
            rate = (i + 1) / (time.perf_counter() - t0)
            print(f"  {i+1}/{n_samples} ({rate:.0f} samp/s)")

    if verbose:
        print(f"  Done: {time.perf_counter() - t0:.1f}s")
        print(f"  f:  min={f_data.min():.4f}, max={f_data.max():.4f}, std={f_data.std():.4f}")
        print(f"  yd: min={yd_data.min():.4f}, max={yd_data.max():.4f}, std={yd_data.std():.4f}")
    return f_data, yd_data


def project_to_fem(f_grid, yd_grid, mapping, device='cpu'):
    """Project grid f, yd to FEM free DOFs (weak form for f, direct for yd).

    Args:
      f_grid:  (N, 33, 33) float32
      yd_grid: (N, 33, 33) float32
      mapping: from _build_grid_to_fem_mapping()

    Returns:
      f_free:  (N, 961) float64
      yd_free: (N, 961) float64
    """
    nodes, free_dof_idx, free_xy, free_gi, free_gj, M_full, free_dof_op = mapping

    N = f_grid.shape[0]
    grid_size = 33
    h = 1.0 / (grid_size - 1)

    # Bilinear interpolation: grid values → FEM nodes
    node_x = nodes[:, 0]  # (1089,)
    node_y = nodes[:, 1]

    gx = np.linspace(0, 1, grid_size)
    gy = np.linspace(0, 1, grid_size)

    # Find surrounding grid indices for each FEM node
    ix = np.searchsorted(gx, node_x) - 1  # left grid index
    iy = np.searchsorted(gy, node_y) - 1
    ix = np.clip(ix, 0, grid_size - 2)
    iy = np.clip(iy, 0, grid_size - 2)

    dx = (node_x - gx[ix]) / h
    dy = (node_y - gy[iy]) / h

    w00 = (1 - dx) * (1 - dy)
    w10 = dx * (1 - dy)
    w01 = (1 - dx) * dy
    w11 = dx * dy

    n_nodes = len(nodes)
    f_nodal = np.zeros((N, n_nodes), dtype=np.float64)
    yd_nodal = np.zeros((N, n_nodes), dtype=np.float64)

    for k in range(N):
        f_k = f_grid[k]
        yd_k = yd_grid[k]
        f_nodal[k] = (w00 * f_k[iy, ix] + w10 * f_k[iy, ix + 1] +
                       w01 * f_k[iy + 1, ix] + w11 * f_k[iy + 1, ix + 1])
        yd_nodal[k] = (w00 * yd_k[iy, ix] + w10 * yd_k[iy, ix + 1] +
                        w01 * yd_k[iy + 1, ix] + w11 * yd_k[iy + 1, ix + 1])

    # Weak-form projection for f: M_full @ f_nodal → restrict to free DOFs
    M_full_np = M_full.cpu().to_dense().numpy()
    free_dof_op_np = free_dof_op.cpu().to_dense().numpy()
    f_free = np.zeros((N, len(free_dof_idx)), dtype=np.float64)
    yd_free = np.zeros((N, len(free_dof_idx)), dtype=np.float64)

    for k in range(N):
        fh_full = M_full_np @ f_nodal[k]
        f_free[k] = free_dof_op_np @ fh_full
        yd_free[k] = yd_nodal[k, free_dof_idx]

    return f_free, yd_free


def solve_and_map_to_grid(f_free, yd_free, mapping, verbose=True):
    """Solve OCPs and map solutions back to 33×33 grid.

    Returns:
      y_grid, u_grid, p_grid: each (N, 33, 33) float64
      grad_rels: (N,) float64 — gradient residuals per sample
    """
    free_gi, free_gj = mapping[3], mapping[4]
    n_samples = f_free.shape[0]
    grid_size = 33

    chunk_size = CFG["batch_size"]
    n_chunks = (n_samples + chunk_size - 1) // chunk_size

    y_all = np.zeros((n_samples, grid_size, grid_size), dtype=np.float64)
    u_all = np.zeros((n_samples, grid_size, grid_size), dtype=np.float64)
    p_all = np.zeros((n_samples, grid_size, grid_size), dtype=np.float64)
    grad_rels = np.zeros(n_samples, dtype=np.float64)

    offset = 0
    t0 = time.perf_counter()

    for ci in range(0, n_samples, chunk_size):
        bs = min(chunk_size, n_samples - ci)
        if verbose and n_chunks > 1:
            print(f"  Chunk {ci//chunk_size+1}/{n_chunks}: {bs} samples...", end=" ")

        result = _generate_semilinear_chunk(
            f_data=f_free[ci:ci+bs], yd_data=yd_free[ci:ci+bs],
            discret_level=CFG["discret_level"], alpha_reg=CFG["alpha_reg"],
            ncg_max_iter=CFG["ncg_max_iter"],
            newton_max_iter=CFG["newton_max_iter"],
            cg_max_iter=CFG["cg_max_iter"], cg_tol=CFG["cg_tol"],
            device='cuda', verbose=False)

        y_fem = result['y']  # (bs, 961)
        u_fem = result['u']
        p_fem = result['p']

        for j in range(bs):
            idx = ci + j
            # y: Dirichlet BC (0 on boundary)
            y_all[idx, free_gi, free_gj] = y_fem[j]
            u_all[idx, free_gi, free_gj] = u_fem[j]
            p_all[idx, free_gi, free_gj] = p_fem[j]
        grad_rels[ci:ci+bs] = result['grad_rel']

        if verbose and n_chunks > 1:
            elapsed = time.perf_counter() - t0
            done = ci + bs
            rate = done / elapsed
            eta = (n_samples - done) / rate if rate > 0 else 0
            print(f"grad_rel={result['grad_rel'].mean():.2e}, "
                  f"{rate:.1f} samp/s, ETA {eta:.0f}s")
        elif verbose and n_chunks == 1:
            print(f"  grad_rel mean={result['grad_rel'].mean():.2e}, "
                  f"max={result['grad_rel'].max():.2e}")

    elapsed = time.perf_counter() - t0
    if verbose:
        good = (grad_rels < 1e-2).sum()
        print(f"  Done: {elapsed:.1f}s ({elapsed/max(1,n_samples):.2f}s/sample)")
        print(f"  KKT: {good}/{n_samples} good (grad_rel < 0.01), "
              f"median grad_rel={np.median(grad_rels):.2e}")

    return y_all, u_all, p_all, grad_rels


def main():
    parser = argparse.ArgumentParser(
        description="Generate semilinear OCP data on 33×33 grid")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 200 train + 50 val")
    parser.add_argument("--mode", choices=["train", "val", "test"], default="train",
                        help="Data split")
    parser.add_argument("--n-samples", type=int, default=None,
                        help="Override sample count")
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()

    if args.smoke:
        n_train, n_val = 200, 50
        print(f"[SMOKE TEST] train={n_train}, val={n_val}")

        print("Building FEM mapping...")
        mapping = _build_grid_to_fem_mapping(CFG["discret_level"])

        for mode, n in [("train", n_train), ("val", n_val)]:
            seed = CFG["seed"] + {"train": 0, "val": 1, "test": 2}[mode]
            print(f"\n{'='*50}")
            print(f"Generating {mode}: {n} samples (seed={seed})")
            print(f"{'='*50}")

            f_grid, yd_grid = generate_grid_fields(n, CFG["s_fourier"],
                                                    CFG["alpha_spec"], CFG["tau"],
                                                    seed, verbose=True)
            f_free, yd_free = project_to_fem(f_grid, yd_grid, mapping)
            y_grid, u_grid, p_grid, grad_rels = solve_and_map_to_grid(
                f_free, yd_free, mapping[:5], verbose=True)

            out_path = os.path.join(args.out_dir, f"grid_semilinear_{mode}.npz")
            np.savez(out_path, f=f_grid, yd=yd_grid,
                     y=y_grid, u=u_grid, p=p_grid,
                     grad_rel=grad_rels)
            size_mb = os.path.getsize(out_path) / (1024 * 1024)
            print(f"Saved: {out_path} ({size_mb:.1f} MB)")
    else:
        cfg = CFG
        n = args.n_samples or SPLITS[args.mode]
        mode = args.mode
        seed = CFG["seed"] + {"train": 0, "val": 1, "test": 2}[mode]

        print(f"Generating {mode}: {n} samples (seed={seed})")
        mapping = _build_grid_to_fem_mapping(CFG["discret_level"])

        f_grid, yd_grid = generate_grid_fields(n, CFG["s_fourier"],
                                                CFG["alpha_spec"], CFG["tau"],
                                                seed, verbose=True)
        f_free, yd_free = project_to_fem(f_grid, yd_grid, mapping)
        y_grid, u_grid, p_grid, grad_rels = solve_and_map_to_grid(
            f_free, yd_free, mapping[:5], verbose=True)

        out_path = os.path.join(args.out_dir, f"grid_semilinear_{mode}.npz")
        np.savez(out_path, f=f_grid, yd=yd_grid,
                 y=y_grid, u=u_grid, p=p_grid,
                 grad_rel=grad_rels)
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Saved: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
